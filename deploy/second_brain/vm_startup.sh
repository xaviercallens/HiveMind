#!/usr/bin/env bash
# GCE Startup Script for Option 2 Phase 1: Bi-Temporal Dual-Graph Second Brain Spot VM
# (Neo4j 5.26 Community + Qdrant 1.13+ + HippoRAG 2 PPR + Knowledge Triage Compactor + MCP/Explorer).
#
# Follows HiveMind hm-fed-master conventions:
#   - Idempotent across Spot preemptions & reboots
#   - Zero secrets printed or written to Guest Attributes
#   - Strict host UFW firewall + loopback DB binding (Neo4j/Qdrant never exposed publicly)
#   - Automatic HTTPS TLS via Caddy + <external-ip>.sslip.io (Bearer-token gated)
#   - Publishes non-sensitive health/status to GCE Guest Attributes (secondbrain/*)
set -uo pipefail

md() { curl -fsS -H 'Metadata-Flavor: Google' "http://metadata.google.internal/computeMetadata/v1/instance/$1" 2>/dev/null || true; }
attr() { md "attributes/$1"; }
put() { curl -fsS -X PUT --data "$2" -H 'Metadata-Flavor: Google' "http://metadata.google.internal/computeMetadata/v1/instance/guest-attributes/secondbrain/$1" >/dev/null 2>&1 || true; }

BASE="/var/lib/agora-second-brain"
REPO_DIR="/opt/agora-second-brain/HiveMind"
BRANCH="$(attr sb-branch)"
BRANCH="${BRANCH:-agora/agy/second-brain-option2-phase1}"
T4_HOST="$(attr sb-t4-host)"
T4_HOST="${T4_HOST:-10.150.0.6}"
AMCP_GCS="$(attr sb-amcp-gcs)"
AMCP_GCS="${AMCP_GCS:-gs://gen-lang-client-0625573011-agora-checkpoints/agora_swarm}"

mkdir -p "$BASE/qdrant" "$BASE/neo4j/data" "$BASE/neo4j/logs" "$BASE/episodes_raw" "$BASE/distillation_exports" "$BASE/amcp_outbox" "$BASE/secrets" /opt/agora-second-brain
chmod 700 "$BASE/secrets"
chown -R 10001:10001 "$BASE/episodes_raw" "$BASE/distillation_exports" "$BASE/amcp_outbox"

put status "bootstrapping"

# 0. Idempotent 2 GiB swapfile for low-cost e2-standard-2 (8 GiB RAM) OOM safety
if [ ! -f /swapfile ] && [ ! -s /swapfile ]; then
  fallocate -l 2G /swapfile 2>/dev/null || dd if=/dev/zero of=/swapfile bs=1M count=2048 status=none
  chmod 600 /swapfile
  mkswap /swapfile >/dev/null 2>&1 || true
fi
swapon /swapfile 2>/dev/null || true
grep -q '^/swapfile ' /etc/fstab 2>/dev/null || echo '/swapfile none swap sw 0 0' >> /etc/fstab

# 1. Base packages: Docker, Compose, Caddy, UFW, WireGuard tools, jq
if [ ! -f "$BASE/.deps_ok" ]; then
  put status "installing_deps"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq ca-certificates curl gnupg git jq ufw wireguard-tools docker.io docker-compose-v2 caddy python3-venv > "$BASE/apt.log" 2>&1
  systemctl enable --now docker
  touch "$BASE/.deps_ok"
fi

# 2. Host UFW Lockdown (defense-in-depth against project-wide firewall rules)
ufw --force reset >/dev/null 2>&1 || true
ufw default deny incoming >/dev/null 2>&1 || true
ufw default allow outgoing >/dev/null 2>&1 || true
ufw allow 22/tcp >/dev/null 2>&1 || true
ufw allow 80/tcp >/dev/null 2>&1 || true
ufw allow 443/tcp >/dev/null 2>&1 || true
ufw allow 51820/udp >/dev/null 2>&1 || true
ufw allow from 10.150.0.0/20 >/dev/null 2>&1 || true
ufw allow from 10.77.0.0/24 >/dev/null 2>&1 || true
ufw allow from 35.235.240.0/20 to any port 8088 proto tcp >/dev/null 2>&1 || true
ufw --force enable >/dev/null 2>&1 || true

# 3. Generate/load persistent local secrets (chmod 600, never logged)
if [ ! -s "$BASE/secrets/neo4j_password" ]; then
  umask 077
  python3 -c 'import secrets; print(secrets.token_urlsafe(24))' > "$BASE/secrets/neo4j_password"
fi
if [ ! -s "$BASE/secrets/api_token" ]; then
  umask 077
  python3 -c 'import secrets; print("asb_" + secrets.token_urlsafe(32))' > "$BASE/secrets/api_token"
fi
NEO4J_PW="$(cat "$BASE/secrets/neo4j_password")"
API_TOKEN="$(cat "$BASE/secrets/api_token")"

# 4. Clone or fast-forward HiveMind branch
if [ ! -d "$REPO_DIR/.git" ]; then
  put status "cloning_repo"
  git clone -q --depth 1 --branch "$BRANCH" https://github.com/xaviercallens/HiveMind.git "$REPO_DIR"
else
  git -C "$REPO_DIR" fetch -q origin "$BRANCH" && git -C "$REPO_DIR" reset -q --hard "origin/$BRANCH"
fi
put commit "$(git -C "$REPO_DIR" log -1 --format=%H)"

# 5. Select low-cost (<=10 GiB RAM) vs standard Docker Compose profile and start Option 2 stack
put status "starting_containers"
SB_PROFILE="$(attr sb-profile)"
HOST_MEM_MB="$(awk '/MemTotal/{print int($2/1024)}' /proc/meminfo 2>/dev/null || echo 8192)"
if [ "$SB_PROFILE" = "lowcost" ] || { [ "$SB_PROFILE" != "standard" ] && [ "$HOST_MEM_MB" -le 10240 ]; }; then
  COMPOSE_FILE="$REPO_DIR/deploy/second_brain/docker-compose.opt2-lowcost.yml"
  ACTIVE_PROFILE="lowcost"
else
  COMPOSE_FILE="$REPO_DIR/deploy/second_brain/docker-compose.opt2.yml"
  ACTIVE_PROFILE="standard"
fi
put vm-profile "${ACTIVE_PROFILE}-${HOST_MEM_MB}MiB"

umask 077
cat > "$BASE/secrets/compose.env" <<EOF
AGORA_SB_NEO4J_PASSWORD=${NEO4J_PW}
AGORA_SB_API_TOKEN=${API_TOKEN}
AGORA_SB_T4_VPC_HOST=${T4_HOST}
AGORA_SB_AMCP_GCS_PREFIX=${AMCP_GCS}
AGORA_SB_VM_PROFILE=${ACTIVE_PROFILE}
EOF

docker compose --env-file "$BASE/secrets/compose.env" \
  -f "$COMPOSE_FILE" \
  up -d --build > "$BASE/compose.log" 2>&1

# 6. Configure Caddy HTTPS reverse proxy on <external-ip>.sslip.io -> 127.0.0.1:8088
EXT_IP="$(md network-interfaces/0/access-configs/0/external-ip)"
INT_IP="$(md network-interfaces/0/ip)"
HOST_SSLIP="${EXT_IP//./-}.sslip.io"
cat > /etc/caddy/Caddyfile <<EOF
${HOST_SSLIP} {
    reverse_proxy 127.0.0.1:8088
}
EOF
systemctl enable --now caddy
systemctl reload caddy || systemctl restart caddy

put internal-ip "${INT_IP}"
put public-url "https://${HOST_SSLIP}"
put explorer-url "https://${HOST_SSLIP}/explorer"
put mcp-url "https://${HOST_SSLIP}/mcp"

# 7. Wait for local API health (up to 180s for Neo4j 5.26 cold start)
put status "waiting_health"
READY=0
for _ in $(seq 1 36); do
  if curl -fsS http://127.0.0.1:8088/health > "$BASE/last_health.json" 2>/dev/null; then
    if jq -e '.qdrant.ok == true and .neo4j.ok == true' "$BASE/last_health.json" >/dev/null 2>&1; then
      READY=1
      break
    fi
  fi
  sleep 5
done

if [ "$READY" -ne 1 ]; then
  put status "degraded_health_timeout"
  exit 1
fi

# 8. Seed initial verified architecture docs, bi-temporal facts & delta-filtered AMCP GCS events (idempotent)
put status "seeding_phase1"
python3 - <<'PYEOF' "$BASE" "$REPO_DIR"
import json, pathlib, sys, urllib.parse, urllib.request

base = pathlib.Path(sys.argv[1])
repo = pathlib.Path(sys.argv[2])
token = (base / "secrets" / "api_token").read_text(encoding="utf-8").strip()
headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}

def post(path, payload, timeout=30):
    req = urllib.request.Request(
        f"http://127.0.0.1:8088{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

# Seed Option 1, Option 2, and Literature Review architecture docs
for fname, title in (
    ("SECOND_BRAIN_OPTION1_COGNEE_QDRANT_FALKORDB.md", "Second Brain Option 1 Architecture (Cognee + Qdrant + FalkorDB)"),
    ("SECOND_BRAIN_OPTION2_BITEMPORAL_DUAL_GRAPH.md", "Second Brain Option 2 Architecture (Bi-Temporal Dual-Graph Phase 1)"),
    ("SECOND_BRAIN_OPTIONS_COMPARISON_AND_LIT_REVIEW.md", "Second Brain Literature Review & 3-Option Decision Matrix"),
):
    p = repo / "docs" / "architecture" / fname
    if p.exists():
        post("/v1/documents/ingest", {
            "doc_id": f"arch:{fname}",
            "collection": "agora_docs_papers",
            "title": title,
            "text": p.read_text(encoding="utf-8")[:12000],
            "repo": "HiveMind",
            "domain": "architecture",
            "epistemic_tier": "C",
            "source_uri": f"github://xaviercallens/HiveMind/docs/architecture/{fname}",
            "allow_t4_gpu": True,
        })

# Seed bi-temporal facts demonstrating real supersession chains from AgoraSwarmHermes & HiveMind
post("/v1/graph/fact", {
    "subject": "JEPA-X2-Judge",
    "predicate": "CALIBRATION_STATUS",
    "obj": "RANKING_ONLY_BENCHMARK_NEAR_MISSES",
    "valid_at": "2026-12-24T00:00:00+00:00",
    "epistemic_tier": "X",
    "repo": "AgoraSwarmHermes",
    "summary": "Initial Loop-1 assumption prior to sealed replay.",
})
post("/v1/graph/supersede", {
    "subject": "JEPA-X2-Judge",
    "predicate": "CALIBRATION_STATUS",
    "new_obj": "NOT_MET_INVERTED_AUROC_0.271_LENGTH_BIASED",
    "valid_at": "2026-12-27T11:12:37+00:00",
    "epistemic_tier": "X",
    "repo": "AgoraSwarmHermes",
    "source_event_id": "PR#57",
    "summary": "Sealed Loop-1 replay (4,828 pairs): AUROC 0.271 vs length-only 0.722; requires length-matched DPO.",
})
post("/v1/graph/fact", {
    "subject": "SecondBrain",
    "predicate": "ACTIVE_PHASE1_ARCHITECTURE",
    "obj": "OPTION2_BITEMPORAL_NEO4J526_QDRANT_HIPPORAG2_PPR",
    "valid_at": "2026-12-27T13:30:00+00:00",
    "epistemic_tier": "C",
    "repo": "HiveMind",
    "summary": "Owner approved Option 2 Phase 1 on dedicated GCP Spot VM using GCP T4 GPU first.",
})
post("/v1/graph/fact", {
    "subject": "Tesla-T4-Node1",
    "predicate": "VRAM_FLOOR_INVARIANT",
    "obj": "MIN_FREE_4300_MIB_SINGLE_MODEL_RESIDENCY",
    "valid_at": "2026-12-27T12:07:10+00:00",
    "epistemic_tier": "X",
    "repo": "AgoraSwarmHermes",
    "source_event_id": "amcp-561c9613de144ffd",
    "summary": "Live Dec 27 T4 micro-slots confirmed single resident Ollama model and >=4300 MiB floor.",
})

# Pull up to 80 recent real AMCP events from private GCS via GCE metadata token (read-only)
try:
    tok_req = urllib.request.Request(
        "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
        headers={"Metadata-Flavor": "Google"},
    )
    with urllib.request.urlopen(tok_req, timeout=5) as r:
        gcs_token = json.loads(r.read().decode("utf-8"))["access_token"]
    bucket = "gen-lang-client-0625573011-agora-checkpoints"
    list_url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?prefix=agora_swarm/events/&maxResults=1000"
    lreq = urllib.request.Request(list_url, headers={"Authorization": f"Bearer {gcs_token}"})
    with urllib.request.urlopen(lreq, timeout=15) as r:
        items = [it["name"] for it in json.loads(r.read().decode("utf-8")).get("items", []) if it.get("name", "").endswith(".json")]
    events = []
    for name in sorted(items)[-80:]:
        enc = urllib.parse.quote(name, safe="")
        dl_url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{enc}?alt=media"
        dreq = urllib.request.Request(dl_url, headers={"Authorization": f"Bearer {gcs_token}"})
        try:
            with urllib.request.urlopen(dreq, timeout=10) as dr:
                obj = json.loads(dr.read().decode("utf-8"))
                if isinstance(obj, dict) and "event_id" in obj:
                    events.append(obj)
        except Exception:
            continue
    if events:
        rep = post("/v1/amcp/sync", {"events": events, "fetch_from_gcs": False, "allow_t4_gpu": True}, timeout=60)
        (base / "last_amcp_sync.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
except Exception as exc:
    (base / "last_amcp_sync.json").write_text(json.dumps({"error": str(exc)}), encoding="utf-8")
PYEOF

# 9. Publish live health summary (non-sensitive) to Guest Attributes
curl -fsS http://127.0.0.1:8088/health > "$BASE/last_health.json" 2>/dev/null || true
put health-summary "$(jq -c '{status,qdrant,neo4j,t4_gpu:{vpc_host:.t4_gpu.vpc_host,in_daytime_window:.t4_gpu.in_daytime_window,vllm_pooling_ok:.t4_gpu.vllm_pooling_ok,jepa_embed_ok:.t4_gpu.jepa_embed_ok,ollama_ok:.t4_gpu.ollama_ok,active_embed_backend:.t4_gpu.active_embed_backend}}' "$BASE/last_health.json" 2>/dev/null || echo '{}')"
if [ -f "$BASE/last_amcp_sync.json" ]; then
  put amcp-sync "$(jq -c . "$BASE/last_amcp_sync.json" 2>/dev/null || echo '{}')"
fi
put status "READY"
