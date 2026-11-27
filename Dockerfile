FROM ghcr.io/astral-sh/uv:0.12.15 AS uv
FROM python:3.11-slim-bookworm

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

USER 1001:1001
CMD ["/app/.venv/bin/uvicorn", "chronos.api:app_from_env", "--factory", "--host", "0.0.0.0", "--port", "8000", "--limit-concurrency", "4"]
