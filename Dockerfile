# syntax=docker/dockerfile:1
# One file, two images: `api` (search models + PyTorch CPU) and `ui` (Streamlit only).

FROM python:3.12-slim AS base
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"
# Run as a normal user, not root.
RUN useradd --create-home --uid 1000 app
WORKDIR /app


FROM base AS api
# Dependencies first, so this slow layer is reused until pyproject.toml or uv.lock change.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY data/manifest.yaml ./data/manifest.yaml
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev
# Folders the volumes mount over; owned by `app` so the volumes are writable.
RUN mkdir -p data/raw index /home/app/.cache/huggingface \
    && chown -R app:app data index /home/app/.cache
USER app
EXPOSE 8000
# First start: download the PDFs and build the chunks if the index volume is empty.
CMD ["sh", "-c", "[ -f index/chunks.jsonl ] || python -m policy_rag.ingest.build; exec uvicorn policy_rag.api.main:app --host 0.0.0.0 --port 8000"]


FROM base AS ui
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --only-group ui --no-install-project
COPY ui ./ui
COPY data/manifest.yaml ./data/manifest.yaml
USER app
EXPOSE 8501
CMD ["streamlit", "run", "ui/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
