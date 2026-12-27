"""Data of trial X3R-2, with the unmodified X3-1 generator, oracle and seed (needs qiskit and stim; CPU).

Core variants 0-6 are those of the earlier trials; 9-16 (test) and 20-43 are new. jepax3_x3r2.py moves 40-43 from train to validation.
The test rows go to their own folder. Only counts are printed: no score, baseline or pair is computed here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SEED = 20261220
VARIANTS = {"train": (*range(6), *range(20, 44)), "val": (6,), "test": tuple(range(9, 17))}


def core_collisions(x31, evaluated: tuple[int, ...], references: tuple[int, ...]) -> list[list[str]]:
    """[evaluated core, reference core] with equal unitaries up to global phase, same n, any kind."""
    def cores(variants, n):
        return {f"{k}-{n}-v{v}": x31.unitary(x31.to_qiskit(n, x31.core_circuit(k, n, v, SEED))) for v in variants for k in x31.KINDS}
    return [[a, b] for n in range(2, 6) for a, u in cores(evaluated, n).items() for b, w in cores(references, n).items() if a != b and x31.equivalent(u, w)]


def main(argv: list[str] | None = None) -> int:
    import jepax3_x31_goodviews as x31  # qiskit, stim
    from jepax3_x3r2 import VARIANTS as FINAL
    from jepax3_x32_trainer import sha256_file
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--earlier", type=Path, help="views.jsonl of X3R-1, to list the validation families that differ from it")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    start = time.time()
    (a.out / "test_sealed").mkdir(parents=True, exist_ok=False)
    classes, _ = x31.generate_classes(SEED, VARIANTS)
    with get_context("spawn").Pool(a.workers) as pool:
        built = pool.map(x31.build_class, classes, chunksize=16)
    stats, rows = Counter(), defaultdict(list)
    for kept, s in built:
        stats += s
        if len({v["circuit"] for v in kept}) < 2:
            stats["classes_dropped_lt2_views"] += 1
            continue
        for v in kept:
            rows[v["split"]].append(v)
    paths = {"train": a.out / "train.jsonl", "val": a.out / "val.jsonl", "test": a.out / "test_sealed" / "test.jsonl"}
    for s, path in paths.items():
        x31.write_jsonl(path, rows[s])
    changed = None
    if a.earlier:  # a class whose circuit also comes out of a new train core is drawn again
        old, new = ([x for x in p.open() if json.loads(x)["split"] == "val"] for p in (a.earlier, paths["val"]))
        changed = sorted({json.loads(x)["family"] for x in set(old) ^ set(new)})
    report = {"seed": SEED, "variants": {k: list(v) for k, v in VARIANTS.items()}, "classes": {s: len({v["class_id"] for v in r}) for s, r in rows.items()},
              "renderings": {s: len(r) for s, r in rows.items()}, "oracle": dict(stats), "val_families_changed_since_x3r": changed,
              "core_collisions": {"test": core_collisions(x31, FINAL["test"], FINAL["train"] + FINAL["val"]),
                                  "val": core_collisions(x31, FINAL["val"], FINAL["train"])},
              "sha256": {s: sha256_file(path) for s, path in paths.items()}, "wall_s": round(time.time() - start, 1)}
    (a.out / "generation.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
