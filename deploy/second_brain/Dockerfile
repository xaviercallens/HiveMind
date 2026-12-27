# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
FROM python:3.12-slim@sha256:4840d514c583a4d3d8cad3940e68dee6f0f6f3635c12fcd0a3d74c21a5b93a54

WORKDIR /app

RUN apt-get update -qq && \
    apt-get install -y --no-install-recommends curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Install lightweight runtime dependencies for Option 2 Phase 1 API + MCP + Bi-Temporal Graph + HippoRAG 2 PPR
RUN pip install --no-cache-dir \
    "fastapi==0.115.6" \
    "uvicorn[standard]==0.32.1" \
    "httpx==0.28.1" \
    "pydantic==2.10.4" \
    "numpy==2.1.3" \
    "pyyaml==6.0.2" \
    "neo4j==5.26.0" \
    "qdrant-client==1.13.2"

COPY src/hivemind/__init__.py /app/src/hivemind/__init__.py
COPY src/hivemind/second_brain /app/src/hivemind/second_brain

ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1

RUN useradd --system --uid 10001 --no-create-home app && chown -R app /app
USER app

EXPOSE 8088

CMD ["python3", "-m", "hivemind.second_brain.server"]
