FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Optional extras to install. "embed" (default) adds FlagEmbedding + torch so the default
# RAG_EMBEDDER=bge-m3 / RAG_RERANKER=bge-reranker work. Build with EXTRAS="" for a slim image
# that only runs with RAG_EMBEDDER=fake / RAG_RERANKER=fake (CI does this).
ARG EXTRAS=embed
# CPU-only torch wheels: a fraction of the size of the default CUDA build.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

WORKDIR /app

COPY pyproject.toml ./
COPY app ./app
COPY evals ./evals
COPY scripts ./scripts
RUN pip install --extra-index-url "${TORCH_INDEX_URL}" ".${EXTRAS:+[${EXTRAS}]}"

COPY configs ./configs

# The Hugging Face cache dir exists (owned by appuser) so a named volume mounted there
# inherits that ownership and downloaded models survive container rebuilds.
RUN useradd --create-home appuser \
    && mkdir -p /app/logs /home/appuser/.cache/huggingface \
    && chown appuser /app/logs \
    && chown -R appuser /home/appuser/.cache
USER appuser

EXPOSE 8000

# /ready, not /health: the container is healthy only when it can answer (Qdrant + collection,
# Redis, and the embedder/reranker loaded). The first start downloads the models, hence the
# long start period.
HEALTHCHECK --interval=15s --timeout=3s --start-period=10m --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
