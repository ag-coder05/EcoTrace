FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY src/ ./src/
COPY packs/ ./packs/

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "uvicorn", "--app-dir", "src", "ecotrace.api.main:app", "--host", "0.0.0.0", "--port", "8000"]