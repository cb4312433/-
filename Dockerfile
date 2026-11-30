FROM python:3.12-slim

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Application code only (no .git/.venv/.localpg/uploads, see .dockerignore).
# One COPY per source tree is REQUIRED: a multi-source COPY like
# `COPY backend/ frontend/ ... ./` flattens each tree into /app.
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY data/ ./data/
COPY eval/ ./eval/
COPY scripts/ ./scripts/

RUN mkdir -p /app/uploads /app/logs

EXPOSE 8100 8200 8501

# Compose overrides the command per service; standalone default is the MCP server.
CMD ["python", "-m", "backend.app.mcp_server.server"]
