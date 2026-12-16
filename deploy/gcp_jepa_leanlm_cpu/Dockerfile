# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
# CPU-Only JEPA-LeanLM (Ollama + FastAPI /v2/jepa/* + /v1/chat/completions) for GCP Cloud Run
# Enforces scale-to-zero (minScale=0, request-based CPU billing, 0 MiB GPU VRAM).

FROM python:3.12-slim@sha256:4840d514c583a4d3d8cad3940e68dee6f0f6f3635c12fcd0a3d74c21a5b93a54

ARG OLLAMA_VERSION=v0.40.22
ARG OLLAMA_HF_MODEL=hf.co/callensxavier/jepa-leanlm-v3-1.5b-gguf

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CUDA_VISIBLE_DEVICES="" \
    OLLAMA_HOST="127.0.0.1:11434" \
    OLLAMA_NUM_GPU="0" \
    OLLAMA_MODELS="/opt/ollama_models" \
    HIVEMIND_JEPA_HF_MODEL="${OLLAMA_HF_MODEL}" \
    HOME="/home/app" \
    PORT="8080"

RUN apt-get update -qq && \
    apt-get install -y --no-install-recommends ca-certificates curl zstd && \
    curl -fSL "https://github.com/ollama/ollama/releases/download/${OLLAMA_VERSION}/ollama-linux-amd64.tar.zst" \
      -o /tmp/ollama.tar.zst && \
    tar --use-compress-program=unzstd -xf /tmp/ollama.tar.zst -C /usr/local && \
    rm -f /tmp/ollama.tar.zst && \
    apt-get purge -y zstd && \
    apt-get autoremove -y && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install --no-cache-dir fastapi uvicorn[standard] pydantic numpy

COPY src /app/src
COPY lean4 /app/lean4
COPY scripts/run_jepa_leanlm_endpoint.py /app/scripts/run_jepa_leanlm_endpoint.py
COPY deploy/gcp_jepa_leanlm_cpu/entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh && mkdir -p /opt/ollama_models

# Pre-bake the quantized GGUF model into the image so Cloud Run 0 -> 1 cold starts never pull from HF.
RUN (OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NUM_GPU=0 ollama serve >/tmp/ollama_build.log 2>&1 &) && \
    for i in $(seq 1 30); do curl -sf http://127.0.0.1:11434/api/tags >/dev/null && break; sleep 0.5; done && \
    ollama pull "${OLLAMA_HF_MODEL}" && \
    ollama cp "${OLLAMA_HF_MODEL}" jepa-leanlm:v2 && \
    ollama cp "${OLLAMA_HF_MODEL}" jepa-leanlm:v3 && \
    ollama cp "${OLLAMA_HF_MODEL}" jepa-leanlm:latest && \
    pkill -f "ollama serve" || true

RUN useradd --system --uid 10001 --create-home --home-dir /home/app app && \
    chown -R app:app /app /opt/ollama_models /home/app
USER app

EXPOSE 8080
ENTRYPOINT ["/app/entrypoint.sh"]
