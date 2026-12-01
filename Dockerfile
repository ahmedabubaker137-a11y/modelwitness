FROM node:22-bookworm-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/pnpm-lock.yaml ./
RUN corepack enable && corepack prepare pnpm@11.25.0 --activate && pnpm install --frozen-lockfile
COPY frontend/ ./
RUN pnpm build

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MODELWITNESS_STATE=/data MPLCONFIGDIR=/tmp/matplotlib XDG_CACHE_HOME=/tmp/cache
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY modelwitness/ modelwitness/
RUN apt-get update && apt-get install --no-install-recommends -y libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir '.[web,reports,parquet,interchange,explain,advanced,public-data]' && useradd --uid 10001 --create-home auditor && mkdir /data && chown auditor /data
COPY --from=frontend /frontend/out /app/frontend/out
USER auditor
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["uvicorn", "modelwitness.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
