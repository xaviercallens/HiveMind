"""E17-R / JEPA-X3R, phase X3R-0 with the fresh v8 test split (sections 2.3, 3, 6 and 7 of the pre-registration). CPU only.

  1. generate the data with the unmodified X3-1 generator, test variant 8 instead of 7, same seed;
  2. identity: the train and val lines of views.jsonl must be byte-identical to the X3-1 export;
  3. core collisions: every v8 core against every train and val core of the same n; a colliding v8 family is dropped from test (A4 rule);
  4. G0''' on VALIDATION, and the train/val counts, compared with the registered receipt of 23 December;
  5. the supply of arm C' over every surface-hard train pair, and the designated val and test pairs, written into the receipt.
No baseline, score or R@1 is computed on test. scripts/jepax3_x3r0_surface_hard.py cannot run on this data as it stands: its main()
is bound to the G0'' receipt of the old views file (it exits 3) and writes a profile of the test pairs. Its functions are used unchanged.
Generation needs qiskit and stim (the versions of the X3-1 receipt); it is skipped when the data folder already holds generation.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jepax3_x3r0_surface_hard as sh
import jepax3_x3r_trainer as tr

SEED = 20261220  # as X3-1
VARIANTS = {"train": tuple(range(6)), "val": (6,), "test": (8,)}


def split_line_hashes(path: Path) -> dict:
    """SHA-256 of the raw bytes of the lines of each split, in file order."""
    h, n = {s: hashlib.sha256() for s in VARIANTS}, dict.fromkeys(VARIANTS, 0)
    with path.open("rb") as f:
        for line in f:
            s = json.loads(line)["split"]
            h[s].update(line)
            n[s] += 1
    return {s: {"lines": n[s], "sha256": h[s].hexdigest()} for s in VARIANTS}


def identity(old: Path, new: Path) -> dict:
    a, b = split_line_hashes(old / "views.jsonl"), split_line_hashes(new / "views.jsonl")
    pairs = [tr.sha256_file(d / "arm_c_pairs.jsonl") for d in (old, new)]
    return {"x3_1_export": {s: a[s] for s in ("train", "val")}, "new_data": {s: b[s] for s in ("train", "val")},
            "arm_c_pairs_file_identical": pairs[0] == pairs[1], "x3_1_views_sha256": tr.sha256_file(old / "views.jsonl"),
            "pass": all(a[s] == b[s] for s in ("train", "val")) and pairs[0] == pairs[1]}


def core_collisions(x31, evaluated: tuple[int, ...], references: tuple[int, ...]) -> list[list[str]]:
    """[evaluated core, reference core] with equal unitaries up to global phase, same n, any kind."""
    def cores(variants, n):
        return {f"{k}-{n}-v{v}": x31.unitary(x31.to_qiskit(n, x31.core_circuit(k, n, v, SEED))) for v in variants for k in x31.KINDS}
    return [[a, b] for n in range(2, 6) for a, u in cores(evaluated, n).items() for b, w in cores(references, n).items()
            if a != b and x31.equivalent(u, w)]


def generate(out: Path, workers: int) -> dict:
    import jepax3_x31_goodviews as x31  # qiskit, stim
    report = x31.run(out, SEED, workers, variants=VARIANTS)
    train_val = VARIANTS["train"] + VARIANTS["val"]
    collisions = {"v8_against_train_and_val": core_collisions(x31, VARIANTS["test"], train_val),
                  "control_v7_against_train_and_val": core_collisions(x31, (7,), train_val),  # A4 found stabilizer-2 v6/v7
                  "information_v8_against_retired_v7": core_collisions(x31, VARIANTS["test"], (7,))}
    collisions["test_families_dropped"] = sorted({a for a, _ in collisions["v8_against_train_and_val"]})
    collisions["control_ok"] = collisions["control_v7_against_train_and_val"] == [["stabilizer-2-v7", "stabilizer-2-v6"]]
    report = {"splits": report["splits"], "oracle": report["oracle"], "generator": report["generator"], "data_sha256": report["data_sha256"],
              "split_text_overlap": report["split_text_overlap"], "core_collisions": collisions}
    tr.write_json(out / "generation.json", report)
    return report


def differences(a, b, path: str = "") -> list[str]:
    """Paths at which two JSON values differ (floats: absolute tolerance 1e-9)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) for d in differences(a.get(k), b.get(k), f"{path}/{k}")]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{path}/{i}")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return [] if math.isclose(a, b, rel_tol=0, abs_tol=1e-9) else [path]
    return [] if a == b else [path]


def analyse(kept: list[dict], registered: dict) -> dict:
    """Everything after the A3/A4 filter. For test: only the pair list and the number of classes that have one."""
    split = {s: [v for v in kept if v["split"] == s] for s in VARIANTS}
    gm = {s: sh.vectorise([sh.canonical_multiset(v["lang"], v["text"]) for v in vs]) for s, vs in split.items()}
    pairs = {s: sh.designated_pairs(vs, gm[s], list(range(len(vs)))) for s, vs in split.items()}
    counts = {"positive_supply": {}, "designated_pairs": {}}
    for s in ("train", "val"):
        idx, queries = list(range(len(split[s]))), [q for ij in pairs[s].values() for q in ij]
        counts["positive_supply"][s] = sh.positive_supply(split[s], gm[s], idx)
        counts["designated_pairs"][s] = sh.pair_profile(split[s], gm[s], pairs[s])
        counts[f"hard_negatives_{s}_designated_queries"] = sh.hard_negative_counts(split[s], gm[s], queries, idx)
    counts["arm_c_prime_supply_train"] = sh.cprime_supply(split["train"], gm["train"], list(range(len(split["train"]))), pairs["train"])
    ref = tr.surface_ref(split["train"])
    base = tr.surface_baselines(split["val"], pairs["val"], ref)
    for r in base.values():
        r.pop("per_class_r1")
    cond = sh.condition(base, len(pairs["val"]), len(pairs["test"]))
    diff = differences(base, registered["g0_triple_prime"]["baselines"], "baselines")
    diff += differences(ref["edges"], registered["length_quartile_edges_train"], "length_quartile_edges_train")
    for k, v in counts.items():
        want = registered["counts"][k]
        diff += differences(v, {s: want[s] for s in v} if k in ("positive_supply", "designated_pairs") else want, k)
    return {"splits": tr.split_counts(kept), "counts_train_val": counts, "arm_supply_train": tr.TrainPairs(split["train"]).supply(),
            "g0_triple_prime": {"split": "val", "baselines": base, "condition": cond},
            "reproduces_registered": {"pass": not diff, "differences": diff, "registered_receipt_sha256": registered["receipt_sha256"]},
            "designated_pairs": {s: {c: [split[s][i]["line"], split[s][j]["line"]] for c, (i, j) in pairs[s].items()} for s in ("val", "test")},
            "test_split_surface_baselines": "not computed (test is scored once, in X3R-1, after the checkpoints are frozen)"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="new data folder; generated if views.jsonl is not there")
    ap.add_argument("--x31-data", type=Path, required=True, help="X3-1 export (read only)")
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--registered", type=Path, required=True, help="E_JEPAX3_X3R0_SURFACE_HARD_2026-12-23.json")
    ap.add_argument("--report", type=Path, required=True, help="receipt path; never overwritten")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if a.report.exists():
        print(f"refusing to overwrite {a.report.name}", file=sys.stderr)
        return 4
    started, t0 = tr.now(), time.time()
    done = a.data / "generation.json"
    gen = json.loads(done.read_text()) if done.exists() else generate(a.data, a.workers)
    views_path = a.data / "views.jsonl"
    if gen["data_sha256"]["views.jsonl"] != tr.sha256_file(views_path):
        print("views.jsonl changed since its generation", file=sys.stderr)
        return 3
    same = identity(a.x31_data, a.data)
    registered = json.loads(a.registered.read_text())
    same["pass"] = same["pass"] and same["x3_1_views_sha256"] == registered["views_sha256"]
    collisions = gen["core_collisions"]
    if not same["pass"] or not collisions["control_ok"]:
        print(json.dumps({"identity": same, "core_collisions": collisions}, indent=1), file=sys.stderr)
        return 3
    views = tr.x32.read_jsonl(views_path)
    kept = tr.keep_rules(views, tr.x32.tokenize_qwen(a.tokenizer, [v["text"] for v in views]), collisions["test_families_dropped"])
    tr.x32.check_splits(kept)
    res = analyse(kept, registered)
    counts_ok = all(res["splits"][s] == registered["splits"][s] for s in ("train", "val"))
    ok = res["g0_triple_prime"]["condition"]["pass"] and res["reproduces_registered"]["pass"] and counts_ok
    report = {"schema": tr.X3R0_SCHEMA, "started": started, "finished": tr.now(), "wall_s": round(time.time() - t0, 1), "device": "cpu",
              **tr.git_state(), "plan_sha256": tr.sha256_file(tr.REPO / tr.PLAN), "views_sha256": tr.sha256_file(views_path),
              "tokenizer_sha256": tr.sha256_file(a.tokenizer), "seed": SEED, "variants": VARIANTS,
              "code_sha256": {c: tr.sha256_file(tr.REPO / "scripts" / c) for c in (Path(__file__).name, "jepax3_x31_goodviews.py", *tr.CODE)},
              "generation": {k: v for k, v in gen.items() if k != "core_collisions"}, "core_collisions": collisions, "identity": same,
              "split_counts_train_val_match": counts_ok, **res, "verdict": "G0PPP_PASS" if ok else "NOT_RUN"}
    report = json.loads(json.dumps(report))
    report["receipt_sha256"] = tr.digest(report, "receipt_sha256")
    a.report.write_text("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v, sort_keys=True)}" for k, v in sorted(report.items())) + "\n}\n")
    print(json.dumps({"verdict": report["verdict"], "identity": same["pass"], "test_families_dropped": collisions["test_families_dropped"],
                      "test_classes_with_pair": len(res["designated_pairs"]["test"]), "reproduces": res["reproduces_registered"],
                      "r1_val": {k: v["r1"] for k, v in res["g0_triple_prime"]["baselines"].items()},
                      "arm_supply": res["arm_supply_train"]}, indent=1))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
