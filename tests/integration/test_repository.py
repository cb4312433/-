"""Integration tests for the data-plane Repository (TDD).

Every test runs against the session's real PostgreSQL 16 + pgvector instance.
Tables are truncated before each test.
"""
from __future__ import annotations

import asyncio
import json
import uuid

import pytest
from cryptography.fernet import Fernet, InvalidToken
from psycopg.rows import dict_row

from backend.app.db.crypto import FernetCipher
from backend.app.db.database import Database
from backend.app.db.repository import (
    ClaimConflict,
    ClaimNotFound,
    DemoGuardError,
    Repository,
)
from backend.app.services.embeddings import HashingEmbedding
from backend.app.services.tokenizer import tokenize, tokens_str

_TEST_KEY = Fernet.generate_key().decode("ascii")

PUBLIC_ITEM_KEYS = {
    "id",
    "owner_demo_id",
    "post_type",
    "status",
    "raw_text",
    "image_path",
    "structured_attrs",
    "verification_question",
    "has_secret_clue",
    "dataset_tag",
    "created_at",
}


class RecordingLLM:
    """Fake LLMClient: records every prompt, returns a fixed reply."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[dict[str, str]] = []

    async def chat_text(self, *, system: str, user: str) -> str:
        self.calls.append({"system": system, "user": user})
        return self.reply


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture
async def clean_tables(database: Database):
    async with database.connection() as conn:
        await conn.execute("TRUNCATE TABLE match_claims, items")
    yield


@pytest.fixture
def cipher() -> FernetCipher:
    return FernetCipher(key=_TEST_KEY)


@pytest.fixture
def embedder() -> HashingEmbedding:
    return HashingEmbedding(dimension=1024)


@pytest.fixture
async def repository(database, clean_tables, cipher, embedder) -> Repository:
    return Repository(database, cipher, embedder)


async def _fetch_all(database: Database, sql: str, params=()) -> list[dict]:
    async with database.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, params)
            return await cur.fetchall()


async def _fetch_one(database: Database, sql: str, params=()) -> dict | None:
    async with database.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, params)
            return await cur.fetchone()


async def _persist(
    repository: Repository,
    *,
    post_type: str = "found",
    raw_text: str = "捡到一个蓝色保温杯",
    attrs: dict | None = None,
    contact_info: str = "contact-13800138000",
    secret_clue: str | None = None,
    image_path: str | None = None,
    owner_demo_id: str = "demo",
    dataset_tag: str = "live",
    item_id: str | None = None,
    visual_caption: str | None = None,
) -> dict:
    return await repository.persist_item_post(
        post_type=post_type,
        raw_text=raw_text,
        attrs=attrs or {},
        contact_info=contact_info,
        secret_clue=secret_clue,
        image_path=image_path,
        owner_demo_id=owner_demo_id,
        dataset_tag=dataset_tag,
        item_id=item_id,
        visual_caption=visual_caption,
    )


# ---------------------------------------------------------------------------
# Persistence, encryption, public projection
# ---------------------------------------------------------------------------


async def test_persist_encrypts_contact_and_public_views_hide_secrets(
    repository: Repository, database: Database, cipher: FernetCipher
):
    contact = "13800138000 / 微信 wxid_abc"
    clue = "水杯底部贴着一张蓝色小猫贴纸"

    posted = await _persist(
        repository,
        raw_text="捡到一个蓝色保温杯",
        attrs={
            "category": "生活用品",
            "color": "蓝色",
            "distinctive_features": "杯底有贴纸",
        },
        contact_info=contact,
        secret_clue=clue,
        image_path="uploads/cup.jpg",
        owner_demo_id="finder_a",
    )

    assert set(posted) == {
        "item_id",
        "verification_question",
        "has_secret_clue",
        "search_summary",
    }
    item_id = posted["item_id"]
    assert posted["has_secret_clue"] is True
    assert posted["verification_question"]
    assert posted["search_summary"]
    assert set(tokenize(posted["verification_question"])) & set(tokenize(clue)) == set()

    row = await _fetch_one(
        database,
        """
        SELECT contact_info_enc, secret_clue, search_tokens,
               embedding IS NOT NULL AS has_embedding, dataset_tag, owner_demo_id,
               structured_attrs
        FROM items WHERE id = %s
        """,
        (item_id,),
    )
    assert row is not None
    assert row["contact_info_enc"] != contact
    assert contact not in row["contact_info_enc"]
    assert cipher.decrypt(row["contact_info_enc"]) == contact
    assert row["secret_clue"] == clue
    assert row["search_tokens"] == tokens_str(posted["search_summary"])
    assert row["has_embedding"] is True
    assert row["dataset_tag"] == "live"
    assert row["owner_demo_id"] == "finder_a"
    assert row["structured_attrs"] == {
        "category": "生活用品",
        "color": "蓝色",
        "distinctive_features": "杯底有贴纸",
    }

    detail = await repository.get_item_public_detail(item_id)
    assert detail is not None
    assert set(detail) == PUBLIC_ITEM_KEYS
    dumped = json.dumps(detail, ensure_ascii=False, default=str)
    assert "secret_clue" not in detail
    assert "contact_info_enc" not in detail
    assert clue not in dumped
    assert contact not in dumped
    assert detail["id"] == item_id
    assert detail["post_type"] == "found"
    assert detail["status"] == "open"
    assert detail["image_path"] == "uploads/cup.jpg"
    assert detail["has_secret_clue"] is True
    assert detail["verification_question"] == posted["verification_question"]
    assert detail["created_at"] is not None

    listed = await repository.list_public_items()
    assert [row["id"] for row in listed] == [item_id]
    assert set(listed[0]) == PUBLIC_ITEM_KEYS
    dumped_list = json.dumps(listed, ensure_ascii=False, default=str)
    assert clue not in dumped_list
    assert contact not in dumped_list


async def test_verification_question_only_for_found_with_nonempty_clue(
    repository: Repository, database: Database
):
    no_clue = await _persist(repository, raw_text="黑色雨伞", contact_info="c-none")
    blank_clue = await _persist(
        repository, raw_text="黑色雨伞", contact_info="c-blank", secret_clue="   "
    )
    with_clue = await _persist(
        repository,
        raw_text="蓝色保温杯",
        contact_info="c-clue",
        secret_clue="杯子里贴着蓝色小猫贴纸",
    )
    lost_with_clue = await _persist(
        repository,
        post_type="lost",
        raw_text="丢了蓝色水杯",
        contact_info="c-lost",
        secret_clue="不应生成问题",
    )

    for posted in (no_clue, blank_clue, lost_with_clue):
        assert posted["verification_question"] is None
        assert posted["has_secret_clue"] is False
    assert with_clue["verification_question"] is not None
    assert with_clue["has_secret_clue"] is True

    async with database.connection() as conn:
        for posted in (no_clue, blank_clue, with_clue, lost_with_clue):
            result = await conn.execute(
                "SELECT verification_question, secret_clue FROM items WHERE id = %s",
                (posted["item_id"],),
            )
            row = await result.fetchone()
            if posted is lost_with_clue:
                assert row[0] is None
                assert row[1] is None  # secret clues are found-post only
            elif posted is with_clue:
                assert row[0] is not None
                assert row[1] == "杯子里贴着蓝色小猫贴纸"
            else:
                assert row[0] is None

    detail = await repository.get_item_public_detail(lost_with_clue["item_id"])
    assert detail is not None
    assert detail["verification_question"] is None
    assert detail["has_secret_clue"] is False


async def test_search_summary_tokens_and_optional_item_id(
    repository: Repository, database: Database
):
    item_id = str(uuid.uuid4())
    attrs = {
        "category": "电子数码",
        "brand": None,
        "model": "WH-1000XM5",
        "color": "黑色",
        "distinctive_features": "右耳有划痕",
        "location_norm": "教学楼B栋-3楼",
        "time_hint": "周一",
    }

    posted = await _persist(
        repository,
        post_type="lost",
        raw_text="  Sony   耳机   丢了 ",
        attrs=attrs,
        contact_info="contact",
        item_id=item_id,
        dataset_tag="eval",
        owner_demo_id="student_x",
    )

    expected = "电子数码 WH-1000XM5 黑色 教学楼B栋-3楼 右耳有划痕 Sony 耳机 丢了"
    assert posted["item_id"] == item_id
    assert posted["search_summary"] == expected
    assert posted["verification_question"] is None
    assert posted["has_secret_clue"] is False

    row = await _fetch_one(
        database,
        """
        SELECT search_tokens, dataset_tag, structured_attrs, owner_demo_id
        FROM items WHERE id = %s
        """,
        (item_id,),
    )
    assert row is not None
    assert row["search_tokens"] == tokens_str(expected)
    assert row["dataset_tag"] == "eval"
    assert row["structured_attrs"] == attrs
    assert row["owner_demo_id"] == "student_x"

    detail = await repository.get_item_public_detail(item_id)
    assert detail is not None
    assert detail["dataset_tag"] == "eval"
    assert detail["owner_demo_id"] == "student_x"


async def test_visual_caption_is_stored_and_ordered_into_the_search_summary(
    repository: Repository, database: Database
):
    caption = "银色耳机盒，盒盖内侧贴着一张星星贴纸"
    attrs = {
        "category": "电子数码",
        "brand": "索尼",
        "model": "WH-1000XM5",
        "color": "银色",
        "location_norm": "教学楼B栋-3楼",
        "distinctive_features": "右耳有划痕",
    }

    posted = await _persist(
        repository,
        raw_text="捡到索尼耳机",
        attrs=attrs,
        contact_info="contact-caption",
        visual_caption=caption,
    )

    # Order must be category brand model color location_norm
    # distinctive_features visual_caption raw_text.
    assert posted["search_summary"] == (
        "电子数码 索尼 WH-1000XM5 银色 教学楼B栋-3楼 右耳有划痕 "
        f"{caption} 捡到索尼耳机"
    )
    assert caption in posted["search_summary"]

    row = await _fetch_one(
        database,
        "SELECT search_tokens, structured_attrs FROM items WHERE id = %s",
        (posted["item_id"],),
    )
    assert row is not None
    assert row["search_tokens"] == tokens_str(posted["search_summary"])
    # The caption lives inside structured_attrs without dropping existing keys.
    assert row["structured_attrs"] == {**attrs, "visual_caption": caption}

    # No caption: the summary and attrs stay exactly as before this feature.
    plain = await _persist(
        repository,
        raw_text="捡到黑色雨伞",
        attrs={"category": "生活用品", "color": "黑色"},
        contact_info="contact-plain",
    )
    assert "visual_caption" not in plain["search_summary"]
    plain_row = await _fetch_one(
        database,
        "SELECT structured_attrs FROM items WHERE id = %s",
        (plain["item_id"],),
    )
    assert plain_row is not None
    assert plain_row["structured_attrs"] == {"category": "生活用品", "color": "黑色"}


async def test_persist_same_item_id_is_idempotent(
    repository: Repository, database: Database
):
    item_id = str(uuid.uuid4())
    first = await _persist(
        repository,
        raw_text="第一次：黑色耳机",
        attrs={"category": "电子数码", "color": "黑色"},
        contact_info="first-contact",
        secret_clue="第一次的暗语",
        item_id=item_id,
    )
    second = await _persist(
        repository,
        raw_text="第二次：完全不同的描述",
        attrs={"category": "生活用品", "color": "蓝色"},
        contact_info="second-contact",
        secret_clue="第二次的暗语",
        item_id=item_id,
    )

    assert first["item_id"] == second["item_id"] == item_id
    # Replay returns the committed row's summary, not the retry's payload.
    assert second == first

    rows = await _fetch_all(
        database,
        """
        SELECT raw_text, search_summary, secret_clue, contact_info_enc
        FROM items WHERE id = %s
        """,
        (item_id,),
    )
    assert len(rows) == 1
    assert rows[0]["raw_text"] == "第一次：黑色耳机"
    assert rows[0]["search_summary"] == first["search_summary"]
    assert rows[0]["secret_clue"] == "第一次的暗语"
    assert rows[0]["contact_info_enc"] != "first-contact"


async def test_get_item_public_detail_returns_none_for_missing_or_bad_ids(
    repository: Repository,
):
    assert await repository.get_item_public_detail(str(uuid.uuid4())) is None
    assert await repository.get_item_public_detail("not-a-uuid") is None


# ---------------------------------------------------------------------------
# Recall primitives
# ---------------------------------------------------------------------------


async def test_vector_recall_orders_by_cosine_distance_and_filters_pool(
    repository: Repository, database: Database, embedder: HashingEmbedding
):
    query_text = "蓝色保温杯 小猫贴纸"
    close = await _persist(
        repository,
        raw_text=query_text,
        contact_info="c-close",
        image_path="uploads/close.jpg",
    )
    mid = await _persist(repository, raw_text="蓝色保温杯", contact_info="c-mid")
    far = await _persist(repository, raw_text="黑色雨伞", contact_info="c-far")
    opposite = await _persist(
        repository, post_type="lost", raw_text=query_text, contact_info="c-lost"
    )
    nulled = await _persist(repository, raw_text=query_text, contact_info="c-null")
    resolved = await _persist(repository, raw_text=query_text, contact_info="c-resolved")

    async with database.connection() as conn:
        await conn.execute(
            "UPDATE items SET embedding = NULL WHERE id = %s", (nulled["item_id"],)
        )
        await conn.execute(
            "UPDATE items SET status = 'resolved' WHERE id = %s",
            (resolved["item_id"],),
        )

    query_vector = await embedder.embed_one(query_text)
    results = await repository.vector_recall(
        target_post_type="found", query_vector=query_vector, top_k=10
    )

    assert [row["id"] for row in results] == [close["item_id"], mid["item_id"], far["item_id"]]
    assert set(results[0]) == {"id", "distance", "summary", "attrs", "image_path"}
    assert results[0]["distance"] == pytest.approx(0.0, abs=1e-5)
    assert results[0]["summary"] == query_text
    assert results[0]["image_path"] == "uploads/close.jpg"
    assert results[0]["distance"] <= results[1]["distance"] < results[2]["distance"]
    assert {row["id"] for row in results}.isdisjoint(
        {opposite["item_id"], nulled["item_id"], resolved["item_id"]}
    )

    without_self = await repository.vector_recall(
        target_post_type="found",
        query_vector=query_vector,
        exclude_id=close["item_id"],
        top_k=10,
    )
    assert [row["id"] for row in without_self] == [mid["item_id"], far["item_id"]]

    limited = await repository.vector_recall(
        target_post_type="found", query_vector=query_vector, top_k=1
    )
    assert [row["id"] for row in limited] == [close["item_id"]]


async def test_keyword_recall_mixed_language_sanitizes_and_filters(
    repository: Repository, database: Database
):
    mixed_item = await _persist(
        repository,
        raw_text="蓝色 AirPods 左耳 教学楼B栋",
        contact_info="c-a",
    )
    english_item = await _persist(
        repository,
        raw_text="AirPods 图书馆",
        contact_info="c-b",
    )
    chinese_item = await _persist(
        repository,
        raw_text="白色 iPad 图书馆",
        contact_info="c-c",
    )
    opposite = await _persist(
        repository,
        post_type="lost",
        raw_text="蓝色 AirPods 左耳",
        contact_info="c-lost",
    )
    resolved = await _persist(
        repository,
        raw_text="蓝色 AirPods 左耳",
        contact_info="c-resolved",
    )
    async with database.connection() as conn:
        await conn.execute(
            "UPDATE items SET status = 'resolved' WHERE id = %s",
            (resolved["item_id"],),
        )

    mixed = await repository.keyword_recall(
        target_post_type="found",
        tokens_str=tokens_str("AirPods 图书馆"),
        top_k=10,
    )
    assert [row["id"] for row in mixed] == [english_item["item_id"]]
    assert set(mixed[0]) == {"id", "rank", "summary", "attrs", "image_path"}

    chinese_english = await repository.keyword_recall(
        target_post_type="found",
        tokens_str=tokens_str("AirPods 蓝色"),
        top_k=10,
    )
    assert [row["id"] for row in chinese_english] == [mixed_item["item_id"]]
    assert chinese_english[0]["summary"] == "蓝色 AirPods 左耳 教学楼B栋"

    # Raw TSQuery operators are sanitized before reaching plainto_tsquery.
    sanitized = await repository.keyword_recall(
        target_post_type="found", tokens_str="airpods & | 蓝色", top_k=10
    )
    assert [row["id"] for row in sanitized] == [mixed_item["item_id"]]

    for empty_tokens in ("", "   ", "！！！ & | ( ) 😭🎧"):
        assert (
            await repository.keyword_recall(
                target_post_type="found", tokens_str=empty_tokens
            )
            == []
        )

    excluded = await repository.keyword_recall(
        target_post_type="found",
        tokens_str="airpods",
        exclude_id=mixed_item["item_id"],
        top_k=10,
    )
    assert mixed_item["item_id"] not in {row["id"] for row in excluded}
    assert english_item["item_id"] in {row["id"] for row in excluded}
    ranks = [row["rank"] for row in excluded]
    assert ranks == sorted(ranks, reverse=True)


async def test_keyword_recall_long_sentence_uses_or_fallback(
    repository: Repository,
):
    mouse = await _persist(
        repository,
        raw_text="第一食堂拾获黑色罗技鼠标，滚轮旁贴着小星星",
        attrs={"category": "数码配件", "brand": "罗技", "color": "黑色", "location_norm": "第一食堂"},
        contact_info="c-mouse",
    )
    umbrella = await _persist(
        repository,
        raw_text="教学楼C栋拾获红色雨伞",
        attrs={"category": "生活用品", "color": "红色", "location_norm": "教学楼C栋"},
        contact_info="c-umbrella",
    )

    long_query_tokens = tokens_str(
        "昨天下午我在一食堂不小心弄丢了一只黑色罗技无线鼠标，滚轮旁有贴纸"
    )
    rows = await repository.keyword_recall(
        target_post_type="found",
        tokens_str=long_query_tokens,
        top_k=10,
    )
    ids = [row["id"] for row in rows]
    assert ids[0] == mouse["item_id"]
    assert umbrella["item_id"] not in ids


async def test_recall_and_public_list_isolate_live_from_eval(
    repository: Repository, embedder: HashingEmbedding
):
    shared_text = "蓝色保温杯 图书馆 贴纸"
    live = await _persist(
        repository,
        raw_text=shared_text,
        contact_info="c-live",
        dataset_tag="live",
    )
    eval_item = await _persist(
        repository,
        raw_text=shared_text,
        contact_info="c-eval",
        dataset_tag="eval",
    )
    query_vector = await embedder.embed_one(shared_text)

    live_vectors = await repository.vector_recall(
        target_post_type="found", query_vector=query_vector, top_k=10
    )
    eval_vectors = await repository.vector_recall(
        target_post_type="found",
        query_vector=query_vector,
        top_k=10,
        dataset_tag="eval",
    )
    assert [row["id"] for row in live_vectors] == [live["item_id"]]
    assert [row["id"] for row in eval_vectors] == [eval_item["item_id"]]

    live_keywords = await repository.keyword_recall(
        target_post_type="found", tokens_str=tokens_str(shared_text), top_k=10
    )
    eval_keywords = await repository.keyword_recall(
        target_post_type="found",
        tokens_str=tokens_str(shared_text),
        top_k=10,
        dataset_tag="eval",
    )
    assert [row["id"] for row in live_keywords] == [live["item_id"]]
    assert [row["id"] for row in eval_keywords] == [eval_item["item_id"]]

    # Live list is the default; eval rows are only visible when asked for.
    listed = await repository.list_public_items()
    assert [row["id"] for row in listed] == [live["item_id"]]
    eval_listed = await repository.list_public_items(dataset_tag="eval")
    assert [row["id"] for row in eval_listed] == [eval_item["item_id"]]
    everything = await repository.list_public_items(dataset_tag=None)
    assert {row["id"] for row in everything} == {live["item_id"], eval_item["item_id"]}

    # Claims may only target live rows: the eval item is invisible to create_claim.
    with pytest.raises(ClaimNotFound):
        await repository.create_claim(
            target_item_id=eval_item["item_id"], claimant_demo_id="student_a"
        )
    live_claim = await repository.create_claim(
        target_item_id=live["item_id"], claimant_demo_id="student_a"
    )
    assert live_claim["target_item_id"] == live["item_id"]


async def test_eval_cleanup_deletes_only_eval_rows_and_their_claims(
    repository: Repository, database: Database
):
    from eval.run_eval import _cleanup_eval_rows

    live = await _persist(repository, raw_text="live 蓝色保温杯", contact_info="c-live")
    eval_item = await _persist(
        repository, raw_text="eval 蓝色保温杯", contact_info="c-eval", dataset_tag="eval"
    )
    # ``create_claim`` only targets live rows (§9.1), so a leftover eval claim
    # (e.g. from an older eval run) is crafted directly to prove cleanup removes
    # eval claims while preserving live ones.
    leftover_claim_id = str(uuid.uuid4())
    async with database.connection() as conn:
        await conn.execute(
            """
            INSERT INTO match_claims (
                id, target_item_id, claimant_demo_id, thread_id
            )
            VALUES (%s, %s, %s, %s)
            """,
            (
                leftover_claim_id,
                eval_item["item_id"],
                "student_a",
                f"claim:{leftover_claim_id}",
            ),
        )
    live_claim = await repository.create_claim(
        target_item_id=live["item_id"], claimant_demo_id="student_b"
    )

    await _cleanup_eval_rows(database)

    items = await _fetch_all(
        database, "SELECT id::text AS id, dataset_tag FROM items ORDER BY id"
    )
    assert [(row["id"], row["dataset_tag"]) for row in items] == [
        (live["item_id"], "live")
    ]
    claims = await _fetch_all(
        database, "SELECT id::text AS id FROM match_claims ORDER BY id"
    )
    assert [row["id"] for row in claims] == [live_claim["claim_id"]]

    # A rerun is clean: the same eval id can be seeded again.
    reseeded = await _persist(
        repository,
        raw_text="eval 蓝色保温杯",
        contact_info="c-eval",
        dataset_tag="eval",
        item_id=eval_item["item_id"],
    )
    assert reseeded["item_id"] == eval_item["item_id"]


# ---------------------------------------------------------------------------
# Claims: optimistic lock, get_claim
# ---------------------------------------------------------------------------


async def test_create_claim_optimistic_lock(repository: Repository, database: Database):
    target = await _persist(repository, raw_text="蓝色保温杯", contact_info="c-target")
    first, second = await asyncio.gather(
        repository.create_claim(
            target_item_id=target["item_id"], claimant_demo_id="student_a"
        ),
        repository.create_claim(
            target_item_id=target["item_id"], claimant_demo_id="student_b"
        ),
        return_exceptions=True,
    )

    successes = [result for result in (first, second) if isinstance(result, dict)]
    failures = [result for result in (first, second) if isinstance(result, BaseException)]
    assert len(successes) == 1
    assert len(failures) == 1
    assert isinstance(failures[0], ClaimConflict)

    winner = successes[0]
    assert set(winner) == {"claim_id", "thread_id", "target_item_id"}
    assert winner["target_item_id"] == target["item_id"]
    assert winner["thread_id"] == f"claim:{winner['claim_id']}"

    item = await _fetch_one(
        database, "SELECT status::text AS status FROM items WHERE id = %s",
        (target["item_id"],),
    )
    assert item is not None and item["status"] == "pending_claim"
    claims = await _fetch_all(
        database,
        "SELECT id::text AS id FROM match_claims WHERE target_item_id = %s",
        (target["item_id"],),
    )
    assert len(claims) == 1

    with pytest.raises(ClaimConflict):
        await repository.create_claim(
            target_item_id=target["item_id"], claimant_demo_id="student_c"
        )

    with pytest.raises(ClaimNotFound):
        await repository.create_claim(
            target_item_id=str(uuid.uuid4()), claimant_demo_id="student_c"
        )
    with pytest.raises(ClaimNotFound):
        await repository.create_claim(
            target_item_id="not-a-uuid", claimant_demo_id="student_c"
        )

    lost = await _persist(
        repository, post_type="lost", raw_text="丢了蓝色保温杯", contact_info="c-lost"
    )
    with pytest.raises(ClaimConflict):
        await repository.create_claim(
            target_item_id=lost["item_id"], claimant_demo_id="student_c"
        )


async def test_abort_claim_start_rejects_claim_and_reopens_item(
    repository: Repository, database: Database
):
    target = await _persist(repository, raw_text="蓝色保温杯", contact_info="c-target")
    claim = await repository.create_claim(
        target_item_id=target["item_id"], claimant_demo_id="student_a"
    )

    assert await repository.abort_claim_start(claim["claim_id"]) is True
    stored = await repository.get_claim(claim["claim_id"])
    assert stored is not None and stored["verification_status"] == "rejected"
    item = await _fetch_one(
        database,
        "SELECT status::text AS status FROM items WHERE id = %s",
        (target["item_id"],),
    )
    assert item is not None and item["status"] == "open"

    # Repeated/unknown compensation calls are harmless.
    assert await repository.abort_claim_start(claim["claim_id"]) is True
    assert await repository.abort_claim_start(str(uuid.uuid4())) is False
    assert await repository.abort_claim_start("not-a-uuid") is False


async def test_abort_claim_start_never_reopens_item_after_a_passed_claim(
    repository: Repository, database: Database
):
    target = await _persist(repository, raw_text="蓝色保温杯", contact_info="c-target")
    claim = await repository.create_claim(
        target_item_id=target["item_id"], claimant_demo_id="student_a"
    )
    # Simulate a claim that passed while the item update is still pending:
    # compensation must not bounce a passed target back to ``open``.
    async with database.connection() as conn:
        await conn.execute(
            "UPDATE match_claims SET verification_status = 'passed' WHERE id = %s",
            (claim["claim_id"],),
        )

    assert await repository.abort_claim_start(claim["claim_id"]) is True
    item = await _fetch_one(
        database,
        "SELECT status::text AS status FROM items WHERE id = %s",
        (target["item_id"],),
    )
    assert item is not None and item["status"] == "pending_claim"


async def test_get_claim_returns_claim_fields_without_contact(
    repository: Repository, database: Database
):
    target = await _persist(repository, raw_text="蓝色保温杯", contact_info="c-target")
    source = await _persist(
        repository, post_type="lost", raw_text="丢了蓝色保温杯", contact_info="c-source"
    )
    claim = await repository.create_claim(
        target_item_id=target["item_id"],
        claimant_demo_id="student_a",
        source_item_id=source["item_id"],
        match_score=0.91,
        match_reason="rrf+rerank",
    )

    stored = await repository.get_claim(claim["claim_id"])
    assert stored is not None
    assert stored["id"] == claim["claim_id"]
    assert stored["target_item_id"] == target["item_id"]
    assert stored["source_item_id"] == source["item_id"]
    assert stored["claimant_demo_id"] == "student_a"
    assert stored["thread_id"] == claim["thread_id"]
    assert stored["match_score"] == pytest.approx(0.91)
    assert stored["match_reason"] == "rrf+rerank"
    assert stored["verification_status"] == "pending"
    assert stored["retry_count"] == 0
    dumped = json.dumps(stored, ensure_ascii=False, default=str)
    assert "contact_info" not in stored
    assert "contact_info_enc" not in stored
    assert "secret_clue" not in stored
    assert "c-target" not in dumped
    assert "c-source" not in dumped

    assert await repository.get_claim(str(uuid.uuid4())) is None
    assert await repository.get_claim("not-a-uuid") is None


# ---------------------------------------------------------------------------
# Verification: exact / keyword / llm / manual + retries + stale calls
# ---------------------------------------------------------------------------


async def test_verify_exact_unlocks_contact_and_resolves_both_items(
    repository: Repository, database: Database
):
    contact = "13800138000 李同学"
    clue = "304 柜子里蓝色保温杯"
    target = await _persist(
        repository,
        raw_text="捡到蓝色保温杯",
        contact_info=contact,
        secret_clue=clue,
    )
    source = await _persist(
        repository, post_type="lost", raw_text="丢了蓝色保温杯", contact_info="c-source"
    )
    claim = await repository.create_claim(
        target_item_id=target["item_id"],
        claimant_demo_id="student_a",
        source_item_id=source["item_id"],
    )

    other_id = str(uuid.uuid4())
    async with database.connection() as conn:
        await conn.execute(
            """
            INSERT INTO match_claims (id, target_item_id, claimant_demo_id, thread_id)
            VALUES (%s, %s, 'other-claimant', %s)
            """,
            (other_id, target["item_id"], f"claim:{other_id}"),
        )

    result = await repository.verify_and_unlock_claim(
        claim_id=claim["claim_id"],
        claimant_answer="304，柜子里 蓝色保温杯！",
    )

    assert set(result) == {
        "passed",
        "verification_status",
        "verification_method",
        "retry_count",
        "contact_info",
        "reason",
        "has_secret_clue",
        "verification_question",
    }
    assert result["passed"] is True
    assert result["verification_status"] == "passed"
    assert result["verification_method"] == "exact"
    assert result["retry_count"] == 0
    assert result["contact_info"] == contact
    assert result["has_secret_clue"] is True
    detail = await repository.get_item_public_detail(target["item_id"])
    assert detail is not None
    assert result["verification_question"] == detail["verification_question"]
    assert clue not in json.dumps(result, ensure_ascii=False, default=str)

    items = await _fetch_all(
        database,
        "SELECT id::text AS id, status::text AS status FROM items ORDER BY id",
    )
    statuses = {row["id"]: row["status"] for row in items}
    assert statuses[target["item_id"]] == "resolved"
    assert statuses[source["item_id"]] == "resolved"

    claims = await _fetch_all(
        database,
        """
        SELECT id::text AS id, verification_status::text AS status,
               verification_method::text AS method, claim_answer
        FROM match_claims ORDER BY id
        """,
    )
    rows = {row["id"]: row for row in claims}
    assert rows[claim["claim_id"]]["status"] == "passed"
    assert rows[claim["claim_id"]]["method"] == "exact"
    assert rows[claim["claim_id"]]["claim_answer"] == "304，柜子里 蓝色保温杯！"
    assert rows[other_id]["status"] == "rejected"

    repeat = await repository.verify_and_unlock_claim(
        claim_id=claim["claim_id"],
        claimant_answer="304，柜子里 蓝色保温杯！",
    )
    assert repeat["passed"] is False
    assert repeat["verification_status"] == "passed"
    assert repeat["contact_info"] is None
    assert repeat["reason"]
    assert contact not in json.dumps(repeat, ensure_ascii=False, default=str)

    stored = await repository.get_claim(claim["claim_id"])
    assert stored is not None
    assert stored["verification_status"] == "passed"
    assert stored["verification_method"] == "exact"


async def test_verify_keyword_method(repository: Repository):
    contact = "13900001111 王同学"
    target = await _persist(
        repository,
        raw_text="捡到蓝色保温杯",
        contact_info=contact,
        secret_clue="蓝色保温杯贴纸",
    )
    claim = await repository.create_claim(
        target_item_id=target["item_id"], claimant_demo_id="student_a"
    )

    result = await repository.verify_and_unlock_claim(
        claim_id=claim["claim_id"], claimant_answer="蓝色保温杯"
    )

    assert result["passed"] is True
    assert result["verification_status"] == "passed"
    assert result["verification_method"] == "keyword"
    assert result["contact_info"] == contact


async def test_verify_wrong_answers_retry_then_reopen_item(
    repository: Repository, database: Database
):
    contact = "13700002222 赵同学"
    target = await _persist(
        repository,
        raw_text="捡到蓝色保温杯",
        contact_info=contact,
        secret_clue="蓝色保温杯内侧贴着小猫贴纸",
    )
    claim = await repository.create_claim(
        target_item_id=target["item_id"], claimant_demo_id="student_a"
    )

    first = await repository.verify_and_unlock_claim(
        claim_id=claim["claim_id"], claimant_answer="黑色雨伞"
    )
    assert first["passed"] is False
    assert first["verification_status"] == "pending"
    assert first["verification_method"] is None
    assert first["retry_count"] == 1
    assert first["contact_info"] is None
    assert first["reason"]
    assert contact not in json.dumps(first, ensure_ascii=False, default=str)

    item = await _fetch_one(
        database, "SELECT status::text AS status FROM items WHERE id = %s",
        (target["item_id"],),
    )
    assert item is not None and item["status"] == "pending_claim"
    stored = await repository.get_claim(claim["claim_id"])
    assert stored is not None
    assert stored["verification_status"] == "pending"
    assert stored["retry_count"] == 1

    second = await repository.verify_and_unlock_claim(
        claim_id=claim["claim_id"], claimant_answer="黑色雨伞"
    )
    assert second["passed"] is False
    assert second["verification_status"] == "rejected"
    assert second["retry_count"] == 2
    assert second["contact_info"] is None

    item = await _fetch_one(
        database, "SELECT status::text AS status FROM items WHERE id = %s",
        (target["item_id"],),
    )
    assert item is not None and item["status"] == "open"
    stored = await repository.get_claim(claim["claim_id"])
    assert stored is not None
    assert stored["verification_status"] == "rejected"
    assert stored["retry_count"] == 2

    third = await repository.verify_and_unlock_claim(
        claim_id=claim["claim_id"], claimant_answer="黑色雨伞"
    )
    assert third["passed"] is False
    assert third["verification_status"] == "rejected"
    assert third["contact_info"] is None
    assert contact not in json.dumps(third, ensure_ascii=False, default=str)

    new_claim = await repository.create_claim(
        target_item_id=target["item_id"], claimant_demo_id="student_b"
    )
    assert new_claim["claim_id"] != claim["claim_id"]


async def test_manual_approve_requires_demo_mode(repository: Repository, database: Database):
    contact = "13600003333 孙同学"
    target = await _persist(repository, raw_text="捡到黑色雨伞", contact_info=contact)
    claim = await repository.create_claim(
        target_item_id=target["item_id"], claimant_demo_id="student_a"
    )

    with pytest.raises(DemoGuardError):
        await repository.verify_and_unlock_claim(
            claim_id=claim["claim_id"],
            claimant_answer="",
            manual_approve=True,
            demo_mode=False,
        )

    item = await _fetch_one(
        database, "SELECT status::text AS status FROM items WHERE id = %s",
        (target["item_id"],),
    )
    assert item is not None and item["status"] == "pending_claim"
    stored = await repository.get_claim(claim["claim_id"])
    assert stored is not None and stored["verification_status"] == "pending"

    result = await repository.verify_and_unlock_claim(
        claim_id=claim["claim_id"],
        claimant_answer="",
        manual_approve=True,
        demo_mode=True,
    )
    assert result["passed"] is True
    assert result["verification_status"] == "passed"
    assert result["verification_method"] == "manual_demo"
    assert result["contact_info"] == contact
    assert result["has_secret_clue"] is False
    assert result["verification_question"] is None

    item = await _fetch_one(
        database, "SELECT status::text AS status FROM items WHERE id = %s",
        (target["item_id"],),
    )
    assert item is not None and item["status"] == "resolved"


async def test_nondemo_regular_verification_still_passes(repository: Repository):
    target = await _persist(
        repository,
        raw_text="捡到蓝色保温杯",
        contact_info="c-nondemo",
        secret_clue="蓝色保温杯内侧贴着小猫贴纸",
    )
    claim = await repository.create_claim(
        target_item_id=target["item_id"], claimant_demo_id="student_a"
    )

    result = await repository.verify_and_unlock_claim(
        claim_id=claim["claim_id"],
        claimant_answer="蓝色保温杯内侧贴着小猫贴纸",
        demo_mode=False,
    )

    assert result["passed"] is True
    assert result["verification_method"] == "exact"
    assert result["contact_info"] == "c-nondemo"


async def test_verify_llm_level_sends_only_claimant_answer(
    repository: Repository,
    database: Database,
    cipher: FernetCipher,
    embedder: HashingEmbedding,
):
    clue = "蓝色保温杯内侧贴着小猫贴纸"
    raw_text = "捡到蓝色保温杯，里面贴着东西"
    contact = "13500004444 周同学"
    fake_llm = RecordingLLM("蓝色 保温杯 内侧 小猫 贴纸")
    llm_repository = Repository(database, cipher, embedder, llm=fake_llm)

    target = await _persist(
        llm_repository,
        raw_text=raw_text,
        contact_info=contact,
        secret_clue=clue,
    )
    claim = await llm_repository.create_claim(
        target_item_id=target["item_id"], claimant_demo_id="student_a"
    )

    result = await llm_repository.verify_and_unlock_claim(
        claim_id=claim["claim_id"], claimant_answer="蓝色保温杯"
    )

    assert result["passed"] is True
    assert result["verification_status"] == "passed"
    assert result["verification_method"] == "llm"
    assert result["contact_info"] == contact
    assert len(fake_llm.calls) == 1
    recorded = fake_llm.calls[0]
    combined = recorded["system"] + "\n" + recorded["user"]
    assert clue not in combined
    assert raw_text not in combined
    assert contact not in combined
    assert recorded["user"] == "蓝色保温杯"

    stored = await llm_repository.get_claim(claim["claim_id"])
    assert stored is not None
    assert stored["verification_status"] == "passed"
    assert stored["verification_method"] == "llm"


async def test_verify_unknown_claim_returns_rejected_result(repository: Repository):
    result = await repository.verify_and_unlock_claim(
        claim_id="not-a-uuid", claimant_answer="anything"
    )

    assert result["passed"] is False
    assert result["verification_status"] == "rejected"
    assert result["verification_method"] is None
    assert result["retry_count"] == 0
    assert result["contact_info"] is None
    assert result["reason"] == "claim_not_found"
    assert result["has_secret_clue"] is False
    assert result["verification_question"] is None


async def test_pass_rolls_back_when_contact_ciphertext_is_unreadable(
    repository: Repository, database: Database
):
    target_id = str(uuid.uuid4())
    async with database.connection() as conn:
        await conn.execute(
            """
            INSERT INTO items (
                id, post_type, raw_text, contact_info_enc, search_summary,
                secret_clue, verification_question
            )
            VALUES (%s, 'found', '蓝色保温杯', 'not-a-valid-fernet-token', '蓝色保温杯',
                    '蓝色保温杯内侧贴着小猫贴纸', '请描述一个只有失主知道的隐藏特征。')
            """,
            (target_id,),
        )
    claim = await repository.create_claim(
        target_item_id=target_id, claimant_demo_id="student_a"
    )

    with pytest.raises(InvalidToken):
        await repository.verify_and_unlock_claim(
            claim_id=claim["claim_id"],
            claimant_answer="蓝色保温杯内侧贴着小猫贴纸",
        )

    item = await _fetch_one(
        database, "SELECT status::text AS status FROM items WHERE id = %s",
        (target_id,),
    )
    assert item is not None and item["status"] == "pending_claim"
    stored = await repository.get_claim(claim["claim_id"])
    assert stored is not None
    assert stored["verification_status"] == "pending"
    assert stored["verification_method"] is None


async def test_concurrent_verify_unlocks_exactly_once(
    repository: Repository, database: Database
):
    contact = "13400005555 吴同学"
    target = await _persist(
        repository,
        raw_text="捡到蓝色保温杯",
        contact_info=contact,
        secret_clue="304 柜子里蓝色保温杯",
    )
    claim = await repository.create_claim(
        target_item_id=target["item_id"], claimant_demo_id="student_a"
    )

    first, second = await asyncio.gather(
        repository.verify_and_unlock_claim(
            claim_id=claim["claim_id"],
            claimant_answer="304，柜子里 蓝色保温杯！",
        ),
        repository.verify_and_unlock_claim(
            claim_id=claim["claim_id"],
            claimant_answer="304，柜子里 蓝色保温杯！",
        ),
    )

    assert sum(1 for result in (first, second) if result["passed"]) == 1
    assert sum(
        1 for result in (first, second) if result["contact_info"] is not None
    ) == 1
    loser = first if not first["passed"] else second
    assert loser["contact_info"] is None
    assert loser["verification_status"] == "passed"

    item = await _fetch_one(
        database, "SELECT status::text AS status FROM items WHERE id = %s",
        (target["item_id"],),
    )
    assert item is not None and item["status"] == "resolved"


# ---------------------------------------------------------------------------
# Listing + re-embed
# ---------------------------------------------------------------------------


async def test_list_public_items_filters_and_limit(repository: Repository):
    found_open = await _persist(
        repository,
        raw_text="捡到蓝色保温杯",
        contact_info="c-found",
        secret_clue="杯底贴着蓝色小猫贴纸",
    )
    lost_open = await _persist(
        repository, post_type="lost", raw_text="丢了黑色雨伞", contact_info="c-lost"
    )
    found_claimed = await _persist(
        repository, raw_text="捡到白色 iPad", contact_info="c-ipad"
    )
    await repository.create_claim(
        target_item_id=found_claimed["item_id"], claimant_demo_id="student_a"
    )

    everything = await repository.list_public_items()
    assert {row["id"] for row in everything} == {
        found_open["item_id"],
        lost_open["item_id"],
        found_claimed["item_id"],
    }
    for row in everything:
        assert set(row) == PUBLIC_ITEM_KEYS
        assert "secret_clue" not in row
        assert "contact_info_enc" not in row
    dumped = json.dumps(everything, ensure_ascii=False, default=str)
    assert "c-found" not in dumped
    assert "杯底贴着蓝色小猫贴纸" not in dumped

    only_found = await repository.list_public_items(post_type="found")
    assert {row["id"] for row in only_found} == {
        found_open["item_id"],
        found_claimed["item_id"],
    }
    only_lost = await repository.list_public_items(post_type="lost")
    assert [row["id"] for row in only_lost] == [lost_open["item_id"]]
    only_pending = await repository.list_public_items(status="pending_claim")
    assert [row["id"] for row in only_pending] == [found_claimed["item_id"]]
    limited = await repository.list_public_items(limit=2)
    assert len(limited) == 2
    assert await repository.list_public_items(limit=0) == []


async def test_list_public_items_search_and_category_never_match_secrets(
    repository: Repository,
):
    cup = await _persist(
        repository,
        raw_text="图书馆三楼捡到蓝色保温杯",
        attrs={"category": "生活用品", "color": "蓝色", "location_norm": "图书馆-3楼"},
        contact_info="secret_contact_9988",
        secret_clue="杯底刻字XYZ777",
    )
    earbuds = await _persist(
        repository,
        raw_text="教学楼捡到黑色 Sony 耳机 100%_正品",
        attrs={"category": "电子数码", "brand": "Sony", "color": "黑色"},
        contact_info="c-sony",
    )

    by_multi_kw = await repository.list_public_items(
        post_type="found", status="open", q="蓝色 图书馆"
    )
    assert [row["id"] for row in by_multi_kw] == [cup["item_id"]]

    by_case_insensitive = await repository.list_public_items(
        post_type="found", status="open", q="sony"
    )
    assert [row["id"] for row in by_case_insensitive] == [earbuds["item_id"]]

    by_category = await repository.list_public_items(
        post_type="found", status="open", category="电子数码"
    )
    assert [row["id"] for row in by_category] == [earbuds["item_id"]]

    by_literal_percent = await repository.list_public_items(
        post_type="found", status="open", q="100%_"
    )
    assert [row["id"] for row in by_literal_percent] == [earbuds["item_id"]]

    # Security boundary: search must never match secret_clue or contact_info.
    assert await repository.list_public_items(q="XYZ777") == []
    assert await repository.list_public_items(q="secret_contact_9988") == []


async def test_reembed_all_recomputes_every_row(
    repository: Repository, database: Database, embedder: HashingEmbedding
):
    assert await repository.reembed_all() == 0

    first = await _persist(repository, raw_text="蓝色保温杯", contact_info="c-1")
    second = await _persist(
        repository, post_type="lost", raw_text="黑色雨伞", contact_info="c-2"
    )
    assert await repository.reembed_all() == 2

    async with database.connection() as conn:
        await conn.execute("UPDATE items SET embedding = NULL")
    assert await repository.reembed_all() == 2

    rows = await _fetch_all(
        database,
        "SELECT id::text AS id, search_summary, embedding IS NOT NULL AS ok FROM items",
    )
    assert len(rows) == 2
    assert all(row["ok"] for row in rows)
    for posted in (first, second):
        vector = await embedder.embed_one(posted["search_summary"])
        literal = "[" + ",".join(map(str, vector)) + "]"
        distance = await _fetch_one(
            database,
            "SELECT embedding <=> %s::vector AS distance FROM items WHERE id = %s",
            (literal, posted["item_id"]),
        )
        assert distance is not None
        assert distance["distance"] == pytest.approx(0.0, abs=1e-5)

    # Rows inserted without an embedding are included too.
    direct_id = str(uuid.uuid4())
    async with database.connection() as conn:
        await conn.execute(
            """
            INSERT INTO items (id, post_type, raw_text, contact_info_enc, search_summary)
            VALUES (%s, 'found', '直接插入', 'placeholder-ciphertext', '自定义摘要')
            """,
            (direct_id,),
        )
    assert await repository.reembed_all() == 3
    direct = await _fetch_one(
        database,
        "SELECT embedding IS NOT NULL AS ok FROM items WHERE id = %s",
        (direct_id,),
    )
    assert direct is not None and direct["ok"] is True
