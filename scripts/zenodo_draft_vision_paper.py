#!/usr/bin/env python3
"""Create a Zenodo DRAFT deposition (never published) for the GWAYA vision paper: the .tex and the .pdf.

This script has no publish option. Publishing gives a permanent DOI and is done by the owner, from the Zenodo web page of the draft.
The token comes from ``ZENODO_TOKEN`` or ``~/.config/zenodo/token`` and is never printed. Re-running updates the same draft when
``--deposition-id`` is given (files with the same name are replaced).

  python scripts/zenodo_draft_vision_paper.py --tex PAPER.tex --pdf PAPER.pdf [--deposition-id N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ZENODO = "https://zenodo.org/api"
TITLE = "A GWAYA-centred vision for nesting JEPA-X\u00b2, X\u00b3 and X\u2074 (draft, prospective, not peer reviewed)"
DESCRIPTION = (
    "<p><b>Draft, prospective vision paper. Not peer reviewed. Nothing in it is a result unless a receipt is cited.</b></p>"
    "<p>It describes GWAYA, the fail-closed verification layer of Project HiveMind, and how three layers that do not all exist yet "
    "(JEPA-X&sup2; specialists, JEPA-X&sup3; good-view representations, JEPA-X&#8308; router and latent critic) could be nested under it, "
    "with falsifiable milestones, kill criteria, the negative results so far, and a short formal part (Lean 4, kernel-checked statements only). "
    "It includes an appendix in plain words for a general audience, in French and English.</p>"
    "<p>Source code and receipts: https://github.com/xaviercallens/HiveMind. Files: the LaTeX source and the PDF.</p>"
)


def token() -> str:
    t = os.environ.get("ZENODO_TOKEN", "").strip()
    if not t:
        p = Path.home() / ".config" / "zenodo" / "token"
        t = p.read_text().strip() if p.is_file() else ""
    if not t:
        raise SystemExit("no Zenodo token (ZENODO_TOKEN or ~/.config/zenodo/token)")
    return t


def call(method: str, url: str, tok: str, data: bytes | None = None, ctype: str = "application/json") -> Any:
    req = urllib.request.Request(url, data=data, method=method, headers={"Authorization": f"Bearer {tok}", "Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310
            body = r.read()
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"{method} {url.split('?')[0]}: HTTP {exc.code} {exc.read()[:300].decode('utf-8', 'replace')}") from None
    return json.loads(body) if body.strip() else {}


def metadata() -> dict[str, Any]:
    return {"metadata": {
        "title": TITLE, "upload_type": "publication", "publication_type": "preprint", "description": DESCRIPTION,
        "creators": [{"name": "Callens, Xavier", "affiliation": "Project HiveMind / AutoevolveAI"}],
        "keywords": ["GWAYA", "JEPA", "verification", "fail-closed", "mixture-of-experts", "Lean 4", "vision paper", "draft"],
        "license": "cc-by-4.0", "version": "draft-0.1",
        "related_identifiers": [{"identifier": "https://github.com/xaviercallens/HiveMind", "relation": "isSupplementTo", "scheme": "url"}],
        "notes": "Draft created by Claude Code at the owner's request; publication left to the owner.",
    }}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tex", type=Path, required=True)
    ap.add_argument("--pdf", type=Path, required=True)
    ap.add_argument("--deposition-id", type=int, default=None)
    a = ap.parse_args(argv)
    for p in (a.tex, a.pdf):
        if not p.is_file():
            raise SystemExit(f"missing file: {p}")
    tok = token()
    if a.deposition_id:
        dep = call("GET", f"{ZENODO}/deposit/depositions/{a.deposition_id}", tok)
        if dep.get("submitted"):
            raise SystemExit("this deposition is already published; refusing to touch it")
    else:
        dep = call("POST", f"{ZENODO}/deposit/depositions", tok, b"{}")
    dep_id = dep["id"]
    call("PUT", f"{ZENODO}/deposit/depositions/{dep_id}", tok, json.dumps(metadata()).encode())
    existing = {f["filename"]: f["id"] for f in call("GET", f"{ZENODO}/deposit/depositions/{dep_id}/files", tok)}
    bucket = dep["links"]["bucket"]
    for p in (a.tex, a.pdf):
        if p.name in existing:
            call("DELETE", f"{ZENODO}/deposit/depositions/{dep_id}/files/{existing[p.name]}", tok)
        call("PUT", f"{bucket}/{p.name}", tok, p.read_bytes(), "application/octet-stream")
    files = call("GET", f"{ZENODO}/deposit/depositions/{dep_id}/files", tok)
    local = {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in (a.tex, a.pdf)}  # noqa: S324 (Zenodo reports MD5)
    bad = [f["filename"] for f in files if local.get(f["filename"]) != f.get("checksum")]
    if bad or {f["filename"] for f in files} != set(local):
        raise SystemExit(f"uploaded files do not match the local ones: {bad or 'file list differs'}")
    final = call("GET", f"{ZENODO}/deposit/depositions/{dep_id}", tok)
    print(json.dumps({"deposition_id": dep_id, "state": final.get("state"), "submitted": final.get("submitted"),
                      "prereserved_doi": (final.get("metadata", {}).get("prereserve_doi") or {}).get("doi"),
                      "edit_url": final.get("links", {}).get("html"), "files": sorted(local)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
