FROM python:3.12-slim AS builder

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

FROM python:3.12-slim

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/hf \
    NUMBA_CACHE_DIR=/tmp/numba_cache

COPY --from=builder /opt/venv /opt/venv

RUN useradd -m -u 10001 app \
    && mkdir -p /data/market /data/personal /data/state /hf \
    && chown -R app:app /data /hf

WORKDIR /app

COPY config ./config
COPY sql ./sql
COPY src ./src
COPY tests ./tests

USER app
