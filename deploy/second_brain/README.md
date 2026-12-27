# Option 2 Phase 1 Deployment — Low-Cost Spot Bi-Temporal Dual-Graph Second Brain

## Live Architecture (Within AgoraSwarmHermes Goal `G3` `$15/mo` Ceiling)
- **VM (Low-Cost Default):** `agora-second-brain-opt2` (`e2-standard-2`, 2 vCPU, 8 GB RAM + 2 GB swapfile, SPOT, `us-east4-b`, `pd-standard`, ephemeral IP, scheduled `07:00-19:00 UTC` -> `~$11.86-$13.86/mo`)
- **Stores (127.0.0.1 loopback only, 5.5 GiB combined cap via `docker-compose.opt2-lowcost.yml`):**
  - **Neo4j 5.26.4 Community** (`127.0.0.1:7474`, `127.0.0.1:7687`, `512M-1280M` heap + `768M` pagecache, APOC)
  - **Qdrant 1.13.4** (`127.0.0.1:6333`, `127.0.0.1:6334`, INT8 quantization, 5 collections)
- **Unified API + 8 MCP Tools + Bi-Temporal Graph Explorer:** `127.0.0.1:8088` behind Caddy TLS (`https://<ext-ip-dashes>.sslip.io`)
- **T4-First & AgoraSwarmHermes AMCP Peer:** `socreateai-agora-hermes-node1` (`10.150.0.6`, same zone `us-east4-b`, `$0` VPC egress) + signed AMCP channel `agora.amcp.secondbrain.v1` (`POST /v1/amcp/t4-dispatch` & MCP `brain_amcp_t4_dispatch`).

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

### 3. Coordinate T4 GPU Jobs via AgoraSwarmHermes AMCP (Prefer First)
- Generate a scrubbed AMCP T4 job manifest from the Second Brain CLI or MCP (`brain_amcp_t4_dispatch`):
```bash
python3 scripts/second_brain_client.py --url https://<ext-ip-dashes>.sslip.io --token "$AGORA_SB_API_TOKEN" \
  t4-dispatch --job-type t4_worker_activate \
  --summary "Activate leased FP16 vLLM pooling on 10.150.0.6:8099 (daytime 07-16 UTC, >=4300 MiB floor)"
```
- Publish the manifest via `AgoraSwarmHermes/bin/agora-share-remote` (`--from agy-hivemind --kind doc --data <manifest.json>`), or run directly on `socreateai-agora-hermes-node1` during `07:00-16:59 UTC`:
```bash
bash deploy/second_brain/t4_vllm_pooling_worker.sh
```
*(Acquires `gpu_lease.py`, verifies `>= 4,300 MiB` free VRAM headroom, runs `--runner pooling --dtype float16 --enforce-eager` on `10.150.0.6:8099`, and releases the lease on exit.)*

### 4. Local Linux Dev Box Pairing (Formal Lean 4 + Python/Rust AST MCPs)
Keep compilation and `.olean` caches local alongside the remote Option 2 MCP endpoint:
- `lean-lsp-mcp` (`uvx lean-lsp-mcp`) + `LeanExplore`
- `cocoindex-code` (`pipx install cocoindex-code`)
- Remote Option 2 Second Brain MCP: `POST https://<ext-ip-dashes>.sslip.io/mcp` with `Authorization: Bearer <token>`
