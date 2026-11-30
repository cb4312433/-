FROM python:3.12-slim

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Application code only (no .git/.venv/.localpg/uploads, see .dockerignore).
COPY backend/ frontend/ data/ eval/ scripts/ ./

RUN mkdir -p /app/uploads /app/logs

EXPOSE 8100 8200 8501

# Compose overrides the command per service; standalone default is the MCP server.
CMD ["python", "-m", "backend.app.mcp_server.server"]
