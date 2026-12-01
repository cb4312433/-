"""Unit tests for verification-question generation + 3-level answer decision (TDD).

These tests pin the privacy boundary of the third (LLM) level: the LLM may only
receive the claimant's answer, never the hidden ``secret_clue``.
"""
from __future__ import annotations

import pytest

from backend.app.db.repository import (
    AnswerVerdict,
    build_verification_question,
    evaluate_claim_answer,
)
from backend.app.services.llm_client import LLMError
from backend.app.services.tokenizer import normalize_text, tokenize


class RecordingLLM:
    """Fake LLMClient that records prompts and returns a fixed reply."""

    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.calls: list[dict[str, str]] = []

    async def chat_text(self, *, system: str, user: str) -> str:
        self.calls.append({"system": system, "user": user})
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


# ---------------------------------------------------------------------------
# build_verification_question
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("secret_clue", [None, "", "   ", "\n\t "])
def test_question_is_none_without_secret_clue(secret_clue):
    assert build_verification_question(secret_clue) is None


@pytest.mark.parametrize(
    ("secret_clue", "marker"),
    [
        ("书包侧袋里塞着一张蓝色贴纸", "记号"),
        ("白色耳机盒外壳有一道划痕", "痕迹"),
        ("黑色水杯盖子上有个红色标记", "外观"),
        ("钥匙上挂着一只黄色小熊挂件", "配件"),
        ("钱包夹层里藏着一张字条", "隐藏特征"),
    ],
)
def test_question_uses_keyword_template_for_clue_category(secret_clue, marker):
    question = build_verification_question(secret_clue)

    assert question is not None
    assert marker in question


@pytest.mark.parametrize(
    "secret_clue",
    [
        "水杯底部贴着一张蓝色小猫贴纸",
        "白色耳机盒外壳有一道划痕",
        "黑色水杯盖子上有个红色标记",
        "钥匙上挂着一只黄色小熊挂件",
        "钱包夹层里藏着一张字条",
        "位置在右下角的贴纸",
        "右下角的蓝色贴纸",
        "只有失主知道隐藏特征",
        "物件表面的小标记",
        "的",
    ],
)
def test_question_never_echoes_clue_text_or_tokens(secret_clue):
    question = build_verification_question(secret_clue)

    assert question is not None, secret_clue
    assert set(tokenize(secret_clue)) & set(tokenize(question)) == set(), (
        secret_clue,
        question,
        tokenize(secret_clue),
        tokenize(question),
    )
    assert normalize_text(secret_clue) not in normalize_text(question)


def test_question_avoids_leaking_clue_when_category_template_collides():
    # "位置" collides with the sticker template, so a safe variant is chosen.
    question = build_verification_question("位置在右下角的贴纸")

    assert question is not None
    assert "位置" not in question
    assert set(tokenize(question)) & set(tokenize("位置在右下角的贴纸")) == set()


# ---------------------------------------------------------------------------
# evaluate_claim_answer: level 1 (exact) / level 2 (keyword) / level 3 (llm)
# ---------------------------------------------------------------------------


async def test_exact_level_ignores_case_punctuation_and_spaces():
    clue = "AirPods Pro 白色"
    answer = "airpods   pro，白色！！！"

    verdict = await evaluate_claim_answer(claimant_answer=answer, secret_clue=clue)

    assert isinstance(verdict, AnswerVerdict)
    assert verdict.passed is True
    assert verdict.verification_method == "exact"


async def test_keyword_level_passes_at_sixty_percent_token_coverage():
    clue = "蓝色保温杯贴纸"

    verdict = await evaluate_claim_answer(
        claimant_answer="蓝色保温杯", secret_clue=clue
    )

    assert verdict.passed is True
    assert verdict.verification_method == "keyword"
    assert verdict.coverage == pytest.approx(2 / 3)


async def test_gray_zone_uses_llm_and_llm_sees_only_claimant_answer():
    clue = "蓝色保温杯内侧贴着小猫贴纸"
    answer = "蓝色保温杯"
    fake_llm = RecordingLLM("蓝色 保温杯 内侧 小猫 贴纸")

    verdict = await evaluate_claim_answer(
        claimant_answer=answer, secret_clue=clue, llm=fake_llm
    )

    assert verdict.passed is True
    assert verdict.verification_method == "llm"
    assert len(fake_llm.calls) == 1
    recorded = fake_llm.calls[0]
    # Hard privacy boundary: only the claimant answer may be sent.
    assert recorded["user"] == answer
    assert clue not in recorded["system"]
    assert clue not in recorded["user"]


async def test_gray_zone_without_llm_is_rejected():
    verdict = await evaluate_claim_answer(
        claimant_answer="蓝色保温杯",
        secret_clue="蓝色保温杯内侧贴着小猫贴纸",
        llm=None,
    )

    assert verdict.passed is False
    assert verdict.verification_method is None
    assert verdict.reason == "llm_unavailable"


async def test_low_coverage_is_rejected_without_calling_the_llm():
    fake_llm = RecordingLLM("黑色 雨伞")

    verdict = await evaluate_claim_answer(
        claimant_answer="黑色雨伞",
        secret_clue="蓝色保温杯内侧贴着小猫贴纸",
        llm=fake_llm,
    )

    assert verdict.passed is False
    assert verdict.verification_method is None
    assert fake_llm.calls == []


async def test_llm_expansion_that_still_misses_the_clue_is_rejected():
    fake_llm = RecordingLLM("蓝色 保温杯")

    verdict = await evaluate_claim_answer(
        claimant_answer="蓝色保温杯",
        secret_clue="蓝色保温杯内侧贴着小猫贴纸",
        llm=fake_llm,
    )

    assert verdict.passed is False
    assert verdict.verification_method is None
    assert len(fake_llm.calls) == 1


async def test_llm_failure_degrades_to_rejection():
    fake_llm = RecordingLLM(LLMError("provider exploded"))

    verdict = await evaluate_claim_answer(
        claimant_answer="蓝色保温杯",
        secret_clue="蓝色保温杯内侧贴着小猫贴纸",
        llm=fake_llm,
    )

    assert verdict.passed is False
    assert verdict.verification_method is None
    assert len(fake_llm.calls) == 1


async def test_keyword_level_removes_chinese_stopwords_before_coverage():
    # Without stopword filtering this answer only covers 3/6 == 0.5 (gray zone).
    clue = "蓝色保温杯里有一个贴纸"
    answer = "蓝色保温杯贴纸"

    verdict = await evaluate_claim_answer(claimant_answer=answer, secret_clue=clue)

    assert verdict.passed is True
    assert verdict.verification_method == "keyword"
    assert verdict.coverage == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("clue", "answer"),
    [
        ("尾号1234的蓝色保温杯", "尾号蓝色保温杯"),
        ("WH-1000XM5 黑色耳机", "wh 黑色耳机"),
        ("3楼301教室的蓝色保温杯", "3楼蓝色保温杯"),
    ],
)
async def test_all_numeric_and_english_code_tokens_must_be_present(clue, answer):
    # Coverage is high enough for the keyword gate (>= 0.60), but a code is
    # missing, so the answer must be rejected with the dedicated reason.
    verdict = await evaluate_claim_answer(claimant_answer=answer, secret_clue=clue)

    assert verdict.passed is False
    assert verdict.verification_method is None
    assert verdict.reason == "missing_required_code"
    assert verdict.coverage >= 0.60


async def test_numeric_code_present_allows_the_keyword_level():
    verdict = await evaluate_claim_answer(
        claimant_answer="尾号1234 蓝色保温杯",
        secret_clue="尾号1234的蓝色保温杯",
    )

    assert verdict.passed is True
    assert verdict.verification_method == "keyword"


async def test_coverage_at_exactly_sixty_percent_passes_keyword():
    clue = "蓝色保温杯内侧贴纸小猫"
    answer = "蓝色保温杯内侧"

    verdict = await evaluate_claim_answer(claimant_answer=answer, secret_clue=clue)

    assert verdict.passed is True
    assert verdict.verification_method == "keyword"
    assert verdict.coverage == pytest.approx(0.60)


async def test_coverage_between_thirty_and_sixty_percent_is_the_llm_gray_zone():
    clue = "蓝色保温杯内侧贴纸小猫划痕"
    answer = "蓝色保温杯内侧"
    fake_llm = RecordingLLM("蓝色 保温杯 内侧 贴纸 小猫 划痕")

    verdict = await evaluate_claim_answer(
        claimant_answer=answer, secret_clue=clue, llm=fake_llm
    )

    assert verdict.passed is True
    assert verdict.verification_method == "llm"
    # Coverage is matched clue tokens / clue tokens: 3 of 6 here (0.50).  The
    # previous 0.30 expectation was a copy/paste from the 10-token case below
    # and contradicted design §5.3's token-coverage definition.
    assert verdict.coverage == pytest.approx(0.50)  # initial gray-zone coverage
    assert len(fake_llm.calls) == 1
    assert fake_llm.calls[0]["user"] == answer


async def test_coverage_at_exactly_thirty_percent_is_accepted_into_the_llm_level():
    clue = "蓝色保温杯内侧贴纸小猫划痕挂件钥匙食堂图书馆"
    answer = "蓝色保温杯内侧"
    fake_llm = RecordingLLM("蓝色 保温杯 内侧 贴纸 小猫 划痕 挂件 钥匙 食堂 图书馆")

    verdict = await evaluate_claim_answer(
        claimant_answer=answer, secret_clue=clue, llm=fake_llm
    )

    assert verdict.passed is True
    assert verdict.verification_method == "llm"
    assert len(fake_llm.calls) == 1


async def test_coverage_just_below_thirty_percent_rejects_without_the_llm():
    clue = "蓝色保温杯内侧贴纸小猫划痕挂件钥匙食堂图书馆"
    answer = "蓝色保温杯"
    fake_llm = RecordingLLM("蓝色 保温杯 内侧 贴纸 小猫 划痕 挂件 钥匙 食堂 图书馆")

    verdict = await evaluate_claim_answer(
        claimant_answer=answer, secret_clue=clue, llm=fake_llm
    )

    assert verdict.passed is False
    assert verdict.reason == "coverage_below_threshold"
    assert verdict.coverage == pytest.approx(0.20)
    assert fake_llm.calls == []


async def test_llm_expansion_still_requires_all_code_tokens():
    clue = "尾号1234的蓝色保温杯"
    answer = "蓝色保温杯"
    fake_llm = RecordingLLM("蓝色 保温杯 尾号 蓝色")

    verdict = await evaluate_claim_answer(
        claimant_answer=answer, secret_clue=clue, llm=fake_llm
    )

    assert verdict.passed is False
    assert verdict.reason == "missing_required_code"
    assert len(fake_llm.calls) == 1


async def test_empty_clue_or_empty_answer_never_passes():
    empty_clue = await evaluate_claim_answer(
        claimant_answer="", secret_clue="   "
    )
    empty_answer = await evaluate_claim_answer(
        claimant_answer="", secret_clue="蓝色保温杯"
    )

    for verdict in (empty_clue, empty_answer):
        assert verdict.passed is False
        assert verdict.verification_method is None
