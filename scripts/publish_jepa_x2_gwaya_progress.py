#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Stage and optionally publish honest JEPA-X^2 & GWAYA progress snapshots to Zenodo and Hugging Face.

Defaults to **stage-only dry-run** (zero network calls, zero GPU cost, writes strictly into
`artifacts/releases/jepa_x2_gwaya_<version>/`). Before uploading anything, enforces the full
honesty gate (mandatory disclosure of negative/null results & limits), privacy/secret leak scan,
and SHA-256 verification.

Zenodo safety:
  - By default, `--publish-zenodo` creates or updates a **draft** only. Passing
    `--finalize-zenodo-publish` is required to mint a permanent, irreversible DOI, and is
    refused unless 100% of uploaded file MD5 checksums match Zenodo's response.
  - Defaults to a dedicated lightweight progress-ledger series (`--zenodo-new-version-of 0`,
    linked via `isSupplementTo` to `10.5281/zenodo.24794365` and `10.5281/zenodo.23121787`) so
    the 688 MB JEPA-X Suite v2.0.0 weight archive (`10.5281/zenodo.24868986`) is never replaced
    by a tiny report snapshot. Pass `--zenodo-new-version-of <LEDGER_DEP_ID>` on subsequent runs.
  - Never prints or logs `ZENODO_TOKEN` or `HF_TOKEN`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hivemind.jepa.honest_publication_bundle import (  # noqa: E402
    DEFAULT_HF_PROGRESS_REPO,
    PUBLICATION_RECEIPT_SCHEMA,
    guard_path,
    md5_file,
    sha256_bytes,
    sha256_file,
    stage_publication_bundle,
    verify_staged_bundle,
)

ALLOWED_ZENODO_HOSTS: frozenset[str] = frozenset({"zenodo.org", "sandbox.zenodo.org"})
DEFAULT_CASCADE_LOG = ROOT / "artifacts" / "telemetry" / "openweight_cascade_events.jsonl"
DEFAULT_DREAM_LOG = ROOT / "artifacts" / "telemetry" / "dream_distillation_runs.jsonl"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _git_head_short() -> str:
    res = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    return res.stdout.strip() if res.returncode == 0 else ""


def _read_zenodo_token() -> str:
    for env_key in ("ZENODO_TOKEN", "ZENODO_ACCESS_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    cfg = Path.home() / ".config" / "zenodo" / "token"
    if cfg.is_file():
        return cfg.read_text(encoding="utf-8").strip()
    return ""


def _read_hf_token() -> str:
    for env_key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    cfg = Path.home() / ".cache" / "huggingface" / "token"
    if cfg.is_file():
        return cfg.read_text(encoding="utf-8").strip()
    return ""


def _validate_zenodo_url(url: str) -> tuple[str, str]:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.netloc not in ALLOWED_ZENODO_HOSTS:
        raise ValueError(f"REFUSED: Zenodo URL host not allowlisted ({parsed.scheme}://{parsed.netloc})")
    target = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    return parsed.netloc, target


def _zenodo_request_json(method: str, url: str, token: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    host, target = _validate_zenodo_url(url)
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
        "User-Agent": "HiveMind-Honest-Publisher/1.0",
    }
    body_bytes: bytes | None = None
    if payload is not None:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    conn = http.client.HTTPSConnection(host, timeout=90)
    try:
        conn.request(method, target, body=body_bytes, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()
    if resp.status >= 400:
        raise RuntimeError(f"Zenodo {method} {target} -> HTTP {resp.status}: {raw[:500]}")
    return json.loads(raw) if raw.strip() else {}


def _zenodo_put_file(bucket_url: str, path: Path, remote_name: str, token: str) -> dict[str, Any]:
    host, target = _validate_zenodo_url(f"{bucket_url.rstrip('/')}/{remote_name}")
    size = path.stat().st_size
    conn = http.client.HTTPSConnection(host, timeout=300)
    try:
        conn.putrequest("PUT", target)
        conn.putheader("Authorization", f"Bearer {token}")
        conn.putheader("Content-Type", "application/octet-stream")
        conn.putheader("Content-Length", str(size))
        conn.putheader("User-Agent", "HiveMind-Honest-Publisher/1.0")
        conn.endheaders()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                conn.send(chunk)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()
    if resp.status >= 400:
        raise RuntimeError(f"Zenodo PUT {remote_name} -> HTTP {resp.status}: {raw[:500]}")
    return json.loads(raw) if raw.strip() else {}


def _build_receipts_tarball(bundle_dir: Path, version: str) -> Path:
    tar_path = bundle_dir / f"jepa_x2_gwaya_receipts_v{version}.tar.gz"
    receipts_dir = bundle_dir / "receipts"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(receipts_dir.glob("*.json")):
            tf.add(p, arcname=f"receipts/{p.name}")
    return tar_path


def _build_papers_tarball(bundle_dir: Path, version: str) -> Path | None:
    excluded = {
        "README.md",
        f"HONEST_PROGRESS_REPORT_v{version}.md",
        "GWAYA_VERSION_AUDIT_2026_12_17.md",
    }
    paper_files = sorted(
        p
        for p in bundle_dir.iterdir()
        if p.is_file() and p.suffix in {".tex", ".md"} and p.name not in excluded
    )
    if not paper_files:
        return None
    tar_path = bundle_dir / f"jepa_x2_gwaya_papers_and_preregistrations_v{version}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in paper_files:
            tf.add(p, arcname=f"papers/{p.name}")
    return tar_path


def _publish_to_zenodo(
    bundle_dir: Path,
    version: str,
    *,
    sandbox: bool,
    new_version_of: int,
    deposition_id: int,
    finalize: bool,
) -> dict[str, Any]:
    token = _read_zenodo_token()
    if not token:
        raise RuntimeError("ZENODO_TOKEN not found in environment or ~/.config/zenodo/token.")
    base = "https://sandbox.zenodo.org/api" if sandbox else "https://zenodo.org/api"
    if deposition_id > 0:
        draft = _zenodo_request_json("GET", f"{base}/deposit/depositions/{deposition_id}", token)
    elif new_version_of > 0:
        nv = _zenodo_request_json("POST", f"{base}/deposit/depositions/{new_version_of}/actions/newversion", token)
        latest_draft = str((nv.get("links") or {}).get("latest_draft") or "")
        draft = _zenodo_request_json("GET", latest_draft, token) if latest_draft else nv
    else:
        draft = _zenodo_request_json("POST", f"{base}/deposit/depositions", token, payload={})

    dep_id = int(draft["id"])
    bucket_url = str((draft.get("links") or {})["bucket"])
    meta = json.loads((bundle_dir / "ZENODO_METADATA.json").read_text(encoding="utf-8"))
    _zenodo_request_json("PUT", f"{base}/deposit/depositions/{dep_id}", token, payload=meta)

    tar_path = _build_receipts_tarball(bundle_dir, version)
    papers_tar = _build_papers_tarball(bundle_dir, version)
    upload_list = [
        bundle_dir / f"HONEST_PROGRESS_REPORT_v{version}.md",
        bundle_dir / f"PROGRESS_SNAPSHOT_v{version}.json",
        bundle_dir / "GWAYA_VERSION_AUDIT_2026_12_17.md",
        bundle_dir / "MANIFEST.json",
        bundle_dir / "SHA256SUMS.txt",
        tar_path,
    ]
    if papers_tar is not None:
        upload_list.append(papers_tar)
    uploaded: list[dict[str, Any]] = []
    mismatches: list[str] = []
    for fp in upload_list:
        if not fp.is_file():
            continue
        local_md5 = md5_file(fp)
        local_sha = sha256_file(fp)
        res = _zenodo_put_file(bucket_url, fp, fp.name, token)
        remote_checksum = str(res.get("checksum") or "").removeprefix("md5:")
        ok = remote_checksum == local_md5
        if not ok:
            mismatches.append(fp.name)
        uploaded.append({"filename": fp.name, "md5": local_md5, "sha256": local_sha, "md5_match": ok, "size_bytes": fp.stat().st_size})

    if mismatches:
        raise RuntimeError(f"Zenodo MD5 checksum mismatch on: {mismatches}; refusing to finalize.")

    stage = "draft"
    if finalize:
        draft = _zenodo_request_json("POST", f"{base}/deposit/depositions/{dep_id}/actions/publish", token)
        stage = "published"

    doi = str((draft.get("metadata") or {}).get("doi") or (draft.get("metadata") or {}).get("prereserve_doi", {}).get("doi") or "")
    return {
        "sandbox": sandbox,
        "stage": stage,
        "deposition_id": dep_id,
        "doi": doi,
        "conceptdoi": draft.get("conceptdoi"),
        "html_url": (draft.get("links") or {}).get("latest_html") or (draft.get("links") or {}).get("html"),
        "files_uploaded": uploaded,
        "verified_100pct_md5": True,
    }


def _publish_to_hf(bundle_dir: Path, version: str, *, repo_id: str, private: bool) -> dict[str, Any]:
    token = _read_hf_token()
    if not token:
        raise RuntimeError("HF_TOKEN not found in environment or ~/.cache/huggingface/token.")
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    snap_commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(bundle_dir),
        path_in_repo=f"snapshots/v{version}",
        commit_message=f"Add honest JEPA-X2 & GWAYA progress snapshot v{version}",
    )
    for root_file in ("README.md", "LATEST.json", "MANIFEST.json", "SHA256SUMS.txt"):
        fp = bundle_dir / root_file
        if fp.is_file():
            api.upload_file(
                repo_id=repo_id,
                repo_type="dataset",
                path_or_fileobj=str(fp),
                path_in_repo=root_file,
                commit_message=f"Update {root_file} for v{version}",
            )
    return {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "private": private,
        "snapshot_path": f"snapshots/v{version}",
        "commit_url": getattr(snap_commit, "commit_url", None),
        "repo_url": f"https://huggingface.co/datasets/{repo_id}",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", default=datetime.now(timezone.utc).strftime("%Y.%m.%d"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--cascade-log", type=Path, default=DEFAULT_CASCADE_LOG)
    ap.add_argument("--dream-log", type=Path, default=DEFAULT_DREAM_LOG)
    ap.add_argument("--publish-zenodo", action="store_true", help="upload staged bundle to Zenodo (draft by default)")
    ap.add_argument("--finalize-zenodo-publish", action="store_true", help="mint permanent DOI after 100% MD5 check")
    ap.add_argument("--zenodo-sandbox", action="store_true", help="target sandbox.zenodo.org instead of zenodo.org")
    ap.add_argument("--zenodo-new-version-of", type=int, default=0, help="existing ledger deposition id to version (0=new record)")
    ap.add_argument("--zenodo-deposition-id", type=int, default=0, help="reuse existing unsubmitted draft id")
    ap.add_argument("--publish-hf", action="store_true", help="upload staged bundle to Hugging Face dataset repo")
    ap.add_argument("--hf-repo", default=DEFAULT_HF_PROGRESS_REPO)
    ap.add_argument("--hf-private", action="store_true")
    ap.add_argument("--receipt-out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.finalize_zenodo_publish and not args.publish_zenodo:
        print("REFUSED: --finalize-zenodo-publish requires --publish-zenodo.", file=sys.stderr)
        return 2

    out_dir = args.out_dir or (ROOT / "artifacts" / "releases" / f"jepa_x2_gwaya_v{args.version}")
    try:
        safe_out = guard_path(out_dir)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    try:
        manifest = stage_publication_bundle(
            repo_root=ROOT,
            out_dir=safe_out,
            version=str(args.version),
            cascade_log=args.cascade_log,
            dream_log=args.dream_log,
            commit_sha=_git_head_short(),
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    verify_errs = verify_staged_bundle(safe_out)
    if verify_errs:
        print("REFUSED: staged bundle failed verification: " + "; ".join(verify_errs), file=sys.stderr)
        return 2

    result: dict[str, Any] = {
        "schema": PUBLICATION_RECEIPT_SCHEMA,
        "version": str(args.version),
        "recorded_at_utc": _utc_now(),
        "stage_dir": str(safe_out),
        "manifest_sha256": manifest["manifest_sha256"],
        "snapshot_sha256": manifest["snapshot_sha256"],
        "files_count": manifest["files_count"],
        "total_bytes": manifest["total_bytes"],
        "zenodo": None,
        "huggingface": None,
    }

    try:
        if args.publish_zenodo:
            result["zenodo"] = _publish_to_zenodo(
                safe_out,
                str(args.version),
                sandbox=bool(args.zenodo_sandbox),
                new_version_of=int(args.zenodo_new_version_of),
                deposition_id=int(args.zenodo_deposition_id),
                finalize=bool(args.finalize_zenodo_publish),
            )
        if args.publish_hf:
            result["huggingface"] = _publish_to_hf(
                safe_out,
                str(args.version),
                repo_id=str(args.hf_repo),
                private=bool(args.hf_private),
            )
    except RuntimeError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2

    result["receipt_sha256"] = sha256_bytes(json.dumps(result, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    if args.publish_zenodo or args.publish_hf:
        rec_path = args.receipt_out or (ROOT / "artifacts" / "experiments" / f"PUBLISH_JEPA_X2_GWAYA_RECEIPT_v{args.version}.json")
        guard_path(rec_path).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
