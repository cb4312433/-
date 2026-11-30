"""校园失物招领 Agent · 服务入口（M0 兼容入口 + M1-M5 网关）.

启动：
    python -m uvicorn backend.app.main:app --port 8100
或：
    python -m backend.app.run_api

M0 的 ``/agent/extract`` / ``/agent/dict`` 仍然完全使用规则抽取，且不依赖
M1-M5 的 lifespan；``app`` 是 ``create_app()`` 的模块级实例，供 TestClient 使用。
"""

from .api import create_app
from .loop import install_selector_event_loop_policy

# Every entrypoint must install the selector policy before any loop exists;
# uvicorn's CLI imports this module before creating its loop.
install_selector_event_loop_policy()

app = create_app()

__all__ = ["app", "create_app"]
