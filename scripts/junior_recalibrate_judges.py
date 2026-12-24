"""Re-derive the junior judges' thresholds from the SEALED inner-validation scores of a junior_t4_measure run, at a new target
precision, per domain, on CPU (no model, no GPU). Owner decisions of 2026-12-23: target precision 0.60, each domain separately
(Amendment 2); then quantum 0.80 and bio 0.70 (Amendment 4). Each call writes both domains at one target; the runner picks
one file per domain (``--calibration-tag quantum=p080,bio=p070``).

Usage: python scripts/junior_recalibrate_judges.py RUN_DIR --target 0.80
Writes RUN_DIR/junior_judge_calibration_<domain>_p<target>.json (sealed); refuses to overwrite."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hivemind.jepa.junior_companion_t4 import calibrate_threshold  # noqa: E402

#: the owner decision recorded in each receipt, by target (a sealed receipt must not carry another target's text)
OWNER_DECISIONS = {
    0.60: "2026-12-23: target precision 0.60, each domain separately (Amendment 2)",
    0.80: "2026-12-23 ~20:50 UTC: 'augmente le juge a 80 % pour les prochains' (Amendment 4; used for quantum)",
    0.70: "2026-12-23 ~21:00 UTC: 0.80 is too high for the bio judge, bio at 0.70 (Amendment 4; used for bio)",
}


def seal(payload: dict) -> dict:
    out = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    out["receipt_sha256"] = hashlib.sha256(json.dumps(out, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--target", type=float, required=True)
    ap.add_argument("--owner-decision", default=None, help="text recorded in the receipts (default: OWNER_DECISIONS[target])")
    a = ap.parse_args(argv)
    decision = a.owner_decision or OWNER_DECISIONS.get(round(a.target, 2))
    if not decision:
        raise SystemExit(f"no owner decision recorded for target {a.target}; pass --owner-decision")
    for domain in ("quantum", "bio"):
        src = a.run_dir / f"junior_judge_calibration_{domain}.json"
        d = json.loads(src.read_text())
        chk = seal(d)["receipt_sha256"]
        if chk != d.get("receipt_sha256"):
            raise SystemExit(f"{src}: seal mismatch, refusing")
        items = [r for r in d["item_scores"] if r.get("ok")]
        cal = calibrate_threshold([r["score"] for r in items], [r["label"] for r in items], [r["cluster"] for r in items],
                                  source="inner_val", target_precision=a.target)
        base_rate = sum(r["label"] for r in items) / len(items)
        out = {"schema": "hivemind.junior_companion_t4.judge_recalibration/1", "domain": domain, "source": "inner_val",
               "from_receipt": str(src.name), "from_receipt_sha256": d["receipt_sha256"], "target_precision": a.target,
               "owner_decision": decision,
               "n_items": len(items), "positive_rate": base_rate,
               "status": "CALIBRATED" if cal else "UNCALIBRATED",
               "calibration": None if cal is None else {k: getattr(cal, k) for k in
                   ("threshold", "target_precision", "achieved_precision", "n_items", "n_clusters", "n_accepted", "items_sha256")}}
        dst = a.run_dir / f"junior_judge_calibration_{domain}_p{int(round(a.target * 100)):03d}.json"
        if dst.exists():
            raise SystemExit(f"{dst} exists: refusing to overwrite")
        dst.write_text(json.dumps(seal(out), indent=1))
        print(json.dumps({k: out[k] for k in ("domain", "status", "positive_rate", "calibration")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
