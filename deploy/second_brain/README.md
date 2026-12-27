# Option 2 Phase 1 Deployment — Bi-Temporal Dual-Graph Second Brain (GCP Spot VM)

## Live Architecture
- **VM:** `agora-second-brain-opt2` (`e2-standard-4`, SPOT, `us-east4-b`, `100 GB pd-standard`, ephemeral IP)
- **Stores (127.0.0.1 loopback only):**
  - **Neo4j 5.26.4 Community** (`127.0.0.1:7474`, `127.0.0.1:7687`, `2G` heap + `2G` pagecache, APOC)
  - **Qdrant 1.13.4** (`127.0.0.1:6333`, `127.0.0.1:6334`, INT8 quantization, 5 collections)
- **Unified API + MCP + Bi-Temporal Graph Explorer:** `127.0.0.1:8088` behind Caddy TLS (`https://<ext-ip-dashes>.sslip.io`)
- **GCP T4 GPU First-Priority Target:** `socreateai-agora-hermes-node1` (`10.150.0.6`, same zone `us-east4-b`, `$0` VPC egress)

## Operations (No Secrets in Repo or Guest Attributes)

### 1. Check Status Without SSH
```bash
gcloud compute instances get-guest-attributes agora-second-brain-opt2 \
  --zone=us-east4-b --query-path="secondbrain/" \
  --project=gen-lang-client-0625573011 --billing-project=gen-lang-client-0625573011 --quiet
```

### 2. Retrieve Your On-Host Bearer Token (Over IAP SSH)
```bash
gcloud compute ssh agora-second-brain-opt2 --zone=us-east4-b --tunnel-through-iap \
  --project=gen-lang-client-0625573011 --command="sudo cat /var/lib/agora-second-brain/secrets/api_token"
```

### 3. Activate Leased GCP T4 vLLM Pooling Worker (On `socreateai-agora-hermes-node1`, Daytime `07:00-16:59 UTC`)
```bash
bash deploy/second_brain/t4_vllm_pooling_worker.sh
```
*(Acquires `gpu_lease.py`, verifies `>= 4,300 MiB` free VRAM headroom, runs `--runner pooling --dtype float16 --enforce-eager` on `10.150.0.6:8099`, and releases the lease on exit.)*

### 4. Local Linux Dev Box Pairing (Formal Lean 4 + Python/Rust AST MCPs)
Keep compilation and `.olean` caches local alongside the remote Option 2 MCP endpoint:
- `lean-lsp-mcp` (`uvx lean-lsp-mcp`) + `LeanExplore`
- `cocoindex-code` (`pipx install cocoindex-code`)
- Remote Option 2 Second Brain MCP: `POST https://<ext-ip-dashes>.sslip.io/mcp` with `Authorization: Bearer <token>`
