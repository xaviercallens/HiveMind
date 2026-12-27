FROM python:3.12-slim

WORKDIR /app

RUN apt-get update -qq && \
    apt-get install -y --no-install-recommends curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Install lightweight runtime dependencies for Option 2 Phase 1 API + MCP + Bi-Temporal Graph + HippoRAG 2 PPR
RUN pip install --no-cache-dir \
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.32.0" \
    "httpx>=0.27.0" \
    "pydantic>=2.9.0" \
    "numpy>=1.26.0,<2.5.0" \
    "pyyaml>=6.0.2" \
    "neo4j>=5.26.0" \
    "qdrant-client>=1.13.0"

COPY src/hivemind/__init__.py /app/src/hivemind/__init__.py
COPY src/hivemind/second_brain /app/src/hivemind/second_brain

ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1

EXPOSE 8088

CMD ["python3", "-m", "hivemind.second_brain.server"]
