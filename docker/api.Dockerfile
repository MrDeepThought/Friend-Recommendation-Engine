# CPU image of the friend-recommendation API (spec 08).
# The serving bundle is mounted at /bundle when the container runs: the image holds no data.
#
#   docker build -f docker/api.Dockerfile -t fblp-api .
#   docker run --rm -p 8000:8000 -v "$(pwd)/artifacts/serving/<run_id>:/bundle:ro" fblp-api

FROM python:3.12-slim

# The same uv version the lock file was written with.
COPY --from=ghcr.io/astral-sh/uv:0.7.6 /uv /bin/uv

# XGBoost needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never

# Dependencies first, so that a change in src/ doesn't download them again.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra serve --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev --extra serve

RUN useradd --create-home --uid 10001 api
USER api

ENV PATH="/app/.venv/bin:$PATH" \
    FBLP_BUNDLE_DIR=/bundle \
    FBLP_TORCH_THREADS=2
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "fblp.serve.api:app", "--host", "0.0.0.0", "--port", "8000"]
