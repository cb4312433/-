"""校园失物招领 Agent · 服务入口（M0 兼容入口 + M1-M5 网关）.

支持的启动方式（**Windows 必须用 run_api**，它会在创建 loop 之前安装 selector
event-loop policy，psycopg 的异步连接不能在 ProactorEventLoop 上运行）：

    python -m backend.app.run_api          # 推荐，跨平台
    python -m uvicorn backend.app.main:app --port 8100
        # 仅 POSIX 可用：uvicorn 在导入本模块前就创建默认 loop，
        # 模块导入时再装 policy 已经太晚，Windows 上会因 Proactor 失败。

M0 的 ``/agent/extract`` / ``/agent/dict`` 仍然完全使用规则抽取，且不依赖
M1-M5 的 lifespan；``app`` 是 ``create_app()`` 的模块级实例，供 TestClient 使用。
"""

from .api import create_app
from .loop import install_selector_event_loop_policy

# Best-effort for in-process imports (e.g. ``TestClient(app)``); the uvicorn
# CLI on Windows needs ``run_api`` because its loop already exists by then.
install_selector_event_loop_policy()

app = create_app()

__all__ = ["app", "create_app"]
