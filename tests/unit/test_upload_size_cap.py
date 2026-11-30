"""Upload cap must reject on metadata before reading the whole body."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from backend.app.api import routes as api_routes
from backend.app.config import Settings


class _OversizeUpload:
    filename = "big.png"
    content_type = "image/png"
    size = api_routes.MAX_UPLOAD_BYTES + 1

    def __init__(self) -> None:
        self.read_calls: list[Any] = []

    async def read(self, *args: Any, **kwargs: Any) -> bytes:
        self.read_calls.append((args, kwargs))
        raise AssertionError("route must not read an oversize upload")


def _request() -> Any:
    return SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(settings=Settings(_env_file=None))),
        headers={},
    )


async def test_uploads_rejects_declared_oversize_before_reading():
    file = _OversizeUpload()

    with pytest.raises(api_routes.HTTPException) as excinfo:
        await api_routes.uploads(_request(), file)

    assert excinfo.value.status_code == 413
    assert file.read_calls == []


async def test_uploads_rejects_oversize_content_length_before_reading():
    file = _OversizeUpload()
    file.size = None  # type: ignore[assignment]
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(settings=Settings(_env_file=None))),
        headers={
            "content-length": str(api_routes.MAX_UPLOAD_BYTES + 1024 * 1024)
        },
    )

    with pytest.raises(api_routes.HTTPException) as excinfo:
        await api_routes.uploads(request, file)

    assert excinfo.value.status_code == 413
    assert file.read_calls == []
