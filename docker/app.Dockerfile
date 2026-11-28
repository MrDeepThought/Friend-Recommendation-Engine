# CPU image of the Streamlit demo (spec 09): local mode (the model in this container, as on a
# Hugging Face Space) or api mode (docker compose). No bundle or data is built in.
#
#   docker build -f docker/app.Dockerfile -t fblp-app .
#   docker run --rm -p 127.0.0.1:7860:7860 -e FBLP_BUNDLE_DIR=/bundle \
#       -v "$(pwd)/artifacts/serving/<run_id>:/bundle:ro" fblp-app

FROM python:3.12-slim

# The same uv version the lock file was written with.
COPY --from=ghcr.io/astral-sh/uv:0.7.6 /uv /bin/uv

# XGBoost needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# User ID 1000, which Hugging Face Spaces runs containers with. Its home holds downloads.
RUN useradd --create-home --uid 1000 app

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never

# Dependencies first, so that a change in the code doesn't download them again.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra serve --extra demo --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev --extra serve --extra demo

COPY app ./app
COPY results ./results
COPY .streamlit/config.toml ./.streamlit/config.toml

USER app

ENV PATH="/app/.venv/bin:$PATH" \
    HOME=/home/app \
    FBLP_BACKEND=local \
    FBLP_RESULTS_DIR=/app/results \
    FBLP_TORCH_THREADS=2
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/_stcore/health', timeout=4)"]
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0"]
