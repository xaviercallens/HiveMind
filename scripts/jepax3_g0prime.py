#!/usr/bin/env python3
"""E17 / JEPA-X3: gate G0' of Amendment 1 (docs/E_JEPAX3_GOOD_VIEWS_PREREGISTRATION.md), on the X3-1 data.

Order fixed by the amendment: A3 (Qwen2.5-Coder tokenizer, renderings > 512 tokens excluded, classes with < 2 renderings dropped),
A4 (test family instance of the val/test core collision dropped), then G0' on the train rendering graph:
(a) >= 64 components of size >= 2; (b) delta' = mu_(c+1) - mu_c >= 0.05, c = number of components, normalized Laplacian ascending.
The original delta (k = 16) is reported too. CPU only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jepax3_x31_goodviews import DELTA_MIN, K, MIN_COMPONENTS, laplacian_eigenvalues  # noqa: E402

MAX_TOKENS = 512
MIN_EVAL_CLASSES = 96
COLLISION_CORES = ("stabilizer-2-v6", "stabilizer-2-v7")  # found by X3-1 after its G0; one is val, one is test


def g0_prime(groups: dict[str, list[str]]) -> dict:
    """groups: component key -> class label of each node (components share no edge)."""
    spectra = {key: laplacian_eigenvalues(labels) for key, labels in sorted(groups.items())}
    eig = np.sort(np.concatenate(list(spectra.values())))
    c = len(groups)
    sizes = [len(v) for v in groups.values()]
    fiedler = {key: float(np.sort(e)[1]) for key, e in spectra.items() if len(e) >= 2}
    delta_prime = float(eig[c] - eig[c - 1])
    out = {
        "nodes": int(sum(sizes)), "components": c, "components_size_ge_2": sum(s >= 2 for s in sizes),
        "zero_eigenvalue_multiplicity": int((np.abs(eig) < 1e-8).sum()),
        "mu_c": float(eig[c - 1]), "mu_c_plus_1": float(eig[c]), "delta_prime": delta_prime,
        "min_component_fiedler": min(fiedler.values()), "min_fiedler_component": min(fiedler, key=fiedler.get),
        "original_delta_k16": float(abs(eig[K - 1] - eig[K])),
    }
    out["gate"] = {"components_ok": out["components_size_ge_2"] >= MIN_COMPONENTS, "delta_prime_ok": delta_prime >= DELTA_MIN}
    out["gate"]["pass"] = all(out["gate"].values())
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="X3-1 output directory (views.jsonl)")
    ap.add_argument("--tokenizer", type=Path, required=True, help="Qwen2.5-Coder tokenizer.json")
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args(argv)
    from tokenizers import Tokenizer  # noqa: PLC0415

    tok = Tokenizer.from_file(str(a.tokenizer))
    views = [json.loads(line) for line in (a.data / "views.jsonl").open()]
    lengths = [len(e.ids) for e in tok.encode_batch([v["text"] for v in views], add_special_tokens=False)]
    kept = [v for v, n in zip(views, lengths) if n <= MAX_TOKENS]
    per_class = Counter(v["class_id"] for v in kept)
    kept = [v for v in kept if per_class[v["class_id"]] >= 2]
    test_collision = sorted({v["family"] for v in kept if v["split"] == "test" and v["family"] in COLLISION_CORES})
    kept = [v for v in kept if not (v["split"] == "test" and v["family"] in COLLISION_CORES)]

    splits = {}
    for s in ("train", "val", "test"):
        before = [v for v in views if v["split"] == s]
        after = [v for v in kept if v["split"] == s]
        splits[s] = {"renderings_before": len(before), "renderings_after": len(after),
                     "classes_before": len({v["class_id"] for v in before}), "classes_after": len({v["class_id"] for v in after}),
                     "families_after": len({v["family"] for v in after})}
    groups: dict[str, list[str]] = defaultdict(list)
    for v in kept:
        if v["split"] == "train":
            groups[v["family"]].append(v["class_id"])
    report = {
        "schema": "hivemind.e17.x3_1.g0_prime.v1", "amendment": "Amendment 1 (2026-12-20)",
        "views_sha256": hashlib.sha256((a.data / "views.jsonl").read_bytes()).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(a.tokenizer.read_bytes()).hexdigest(),
        "a3": {"max_tokens": MAX_TOKENS, "excluded_over_limit": sum(n > MAX_TOKENS for n in lengths),
               "token_p50_p95_max": [int(np.percentile(lengths, 50)), int(np.percentile(lengths, 95)), int(max(lengths))]},
        "a4": {"test_family_dropped": test_collision}, "splits": splits, "g0_prime": g0_prime(groups),
    }
    eval_ok = all(splits[s]["classes_after"] >= MIN_EVAL_CLASSES for s in ("val", "test"))
    report["eval_classes_ok"] = eval_ok
    report["verdict"] = "G0_PRIME_PASS" if report["g0_prime"]["gate"]["pass"] and eval_ok else "NOT_RUN"
    body = json.dumps(report, sort_keys=True).encode()
    report["receipt_sha256"] = hashlib.sha256(body).hexdigest()
    a.report.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in ("verdict", "a3", "a4", "splits", "eval_classes_ok")} | {"g0_prime": report["g0_prime"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
