#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""JEPA-X² near-miss candidates v3: length-neutral train / inner-val / held-out files (CPU only, no model, no oracle run).

Inputs (read only, never modified): ``candidates_v2/<domain>_train_candidates.jsonl`` and
``wave2_heldout_candidates/<domain>.json``. Output: ``candidates_v3/`` (refused if it exists) plus a manifest.

What v3 changes (see ``docs/E_JEPAX2_DPO_V4_PREREGISTRATION.md``):

1. **Length-neutral clusters.** After the trainer's GWAYA Stage-0 filter, each cluster keeps ``k`` positives and ``k``
   negatives whose character lengths all lie in one window ``[L, L / 0.9]``, so every within-cluster pair the trainer can
   form differs by at most 10 % of the longer code. Equal class counts per cluster cancel the cross-cluster length terms
   of the pooled AUROC; among the windows with the largest ``k``, the subset whose within-cluster Mann-Whitney count
   brings the split's running balance closest to ``k^2 / 2`` (clusters in sorted order) is kept.
2. **Fixed allocation rule (written before any AUROC was computed).** Every usable wave-2 cluster stays held out (they
   are evaluation-split tasks of the banks). ``candidates_v2`` clusters whose oracle is ``exec_harness`` are moved to the
   held-out set in seeded hash order while the held-out set has fewer than ``HELDOUT_TARGET`` clusters AND the
   train + inner-val pool keeps at least ``TRAIN_FLOOR + VAL_MIN_CLUSTERS`` clusters. ``pinned_io_differential``
   clusters (weaker oracle) never go to the held-out set. The inner validation is the trainer's own
   ``split_clusters_disjoint`` (seed ``SPLIT_SEED``) with the smallest ``n_val >= VAL_MIN_CLUSTERS`` whose positives
   reach ``VAL_TARGET_POS``, as long as train keeps ``TRAIN_FLOOR`` clusters. The trainer reproduces it exactly from
   ``<domain>_trainval_candidates.jsonl`` with the recorded ``--split-seed / --val-fraction / --min-val-clusters``.
3. **Every trainer pair is used.** Train / inner-val clusters keep ``k <= 4`` per class, so ``k * k <= 16`` pairs
   (the trainer's cap): every kept candidate appears in some pair, and the inner-val positives the sweep sees equal the
   positives in the file. Held-out clusters keep ``k <= 8``.
4. **Leakage.** Clusters are linked when they share a function name, an exact candidate string, a prompt with char-5-gram
   Jaccard >= 0.70, or a reference / wrong code with Jaccard >= 0.70 (the v2 thresholds). Linked groups go to one split;
   a train / val straddle fails closed. Every file is re-checked after writing (cluster ids, raw text, links).

Rust/Verus is not built: its only local material is the 32 wave-2 held-out clusters (the ``rust_dpo_prompted`` pairs use
``verus_test_*`` clusters that are themselves wave-2 clusters), so there is no training side without new oracle runs.

Deterministic: no timestamps in data files, sorted iteration, seeded hash orders. ``CUDA_VISIBLE_DEVICES`` is never set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DATA_ROOT = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa")
DEFAULT_V2_DIR = DATA_ROOT / "candidates_v2"
DEFAULT_HELDOUT_DIR = DATA_ROOT / "wave2_heldout_candidates"
DEFAULT_OUT_DIR = DATA_ROOT / "candidates_v3"
DEFAULT_MANIFEST = REPO_ROOT / "artifacts" / "experiments" / "E_JEPAX2_CANDIDATES_V3_2026-12-22.json"
PROTECTED_T4_PREFIX = "/opt/hivemind/t4"

DOMAINS = ("quantum", "bio")
EXCLUDED_DOMAINS = {
    "rust_verus": "no training material: the only local rust/verus candidates are the 32 wave-2 held-out clusters, and the "
                  "rust_dpo_prompted_20261220 / wave2_rust_nearmiss_dpo pairs use verus_test_* clusters that are wave-2 "
                  "clusters themselves; a train side needs a new oracle (Verus) candidate build, not done here",
}
SCHEMA = "hivemind.jepa_x2.candidates_v3/1"
MANIFEST_SCHEMA = "hivemind.jepa_x2.candidates_v3_manifest/1"

SPLIT_SEED = 20261222
LEN_WINDOW = 0.90  # every kept candidate of a cluster has length >= 0.90 * the longest kept one
K_TRAIN = 4  # per class, train and inner-val clusters (4 x 4 = 16 = trainer pair cap)
K_HELDOUT = 8  # per class, held-out clusters
TRAINER_MAX_PAIRS = 16
TRAINER_VAL_FRACTION = 0.01  # round(N * 0.01) = 0 for N < 50, so --min-val-clusters alone sets n_val
HELDOUT_TARGET = 48
VAL_MIN_CLUSTERS = 12
VAL_TARGET_POS = 60
TRAIN_FLOOR = 20
LINK_JACCARD = 0.70
AUROC_BAND = (0.40, 0.60)  # owner decision 2026-12-22 ~22:00 UTC (was [0.45, 0.55])
AUROC_BAND_DECISION = "owner decision 2026-12-22: band relaxed from [0.45, 0.55] to [0.40, 0.60]"
LANGUAGE = "python"


class Refused(RuntimeError):
    """A builder rule forbids this action (leak, overwrite, protected path)."""


# --------------------------------------------------------------------------------------------------- small helpers


def shingles(text: str, k: int = 5) -> set[str]:
    """Char k-grams after whitespace collapse (same definition as ``build_jepa_x2_oracle_candidates.shingles``)."""
    s = re.sub(r"\s+", " ", text)
    return {s[i : i + k] for i in range(max(1, len(s) - k + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


def fn_names_of(text: str) -> set[str]:
    names = set(re.findall(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", text))
    return {n for n in names if n not in {"main"}}


def label_of(row: Mapping[str, Any]) -> int:
    if "label" in row:
        return 1 if int(row["label"]) == 1 else 0
    return 1 if bool(row.get("passed")) else 0


def code_of(row: Mapping[str, Any]) -> str:
    return str(row.get("code") or row.get("body") or "")


def hash_order(keys: Iterable[str], seed: int, salt: str) -> list[str]:
    return sorted(set(keys), key=lambda c: hashlib.sha256(f"{seed}:{salt}:{c}".encode()).hexdigest())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def guard_out(path: Path) -> None:
    resolved = str(Path(path).expanduser().resolve())
    if resolved == PROTECTED_T4_PREFIX or resolved.startswith(PROTECTED_T4_PREFIX + "/"):
        raise Refused(f"output path {resolved} touches protected {PROTECTED_T4_PREFIX}/")
    if Path(resolved).name in {"candidates_v2", "wave2_heldout_candidates"}:
        raise Refused(f"refusing to write into an existing input directory {resolved}")


# --------------------------------------------------------------------------------------------------- loading


def load_pool(domain: str, v2_dir: Path, heldout_dir: Path,
              prompt_loader: Callable[[str], Mapping[str, str]] | None = None) -> list[dict[str, Any]]:
    """All candidate rows of ``domain`` from both inputs, normalised; ``origin`` is ``v2`` or ``wave2``.

    Wave-2 rows carry no prompt; it is filled from the domain's task bank (``prompt_loader``) and the build fails if any
    stays empty. Rows are de-duplicated on (cluster, code); a code with two labels in one cluster fails the build.
    """
    v2_file = Path(v2_dir) / f"{domain}_train_candidates.jsonl"
    ho_file = Path(heldout_dir) / f"{domain}.json"
    v2_rows = [json.loads(ln) for ln in v2_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ho_obj = json.loads(ho_file.read_text(encoding="utf-8"))
    ho_rows = [dict(r) for r in (ho_obj["rows"] if isinstance(ho_obj, dict) else ho_obj)]
    if any(not str(r.get("prompt") or "").strip() for r in ho_rows):
        if prompt_loader is None:
            from hivemind.jepa import heldout_adapter_gate as gate

            prompt_loader = gate.load_task_prompts
        prompts = prompt_loader(domain)
        for r in ho_rows:
            if not str(r.get("prompt") or "").strip():
                r["prompt"] = prompts.get(str(r.get("task_id") or r.get("cluster") or ""), "")
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for origin, rows in (("v2", v2_rows), ("wave2", ho_rows)):
        counters: dict[str, int] = {}
        for r in rows:
            cluster = str(r.get("cluster") or r.get("task_id") or "").strip()
            code = code_of(r)
            if not cluster:
                raise Refused(f"{origin} row without cluster/task_id")
            if not str(r.get("prompt") or "").strip():
                raise Refused(f"empty prompt for {origin} cluster {cluster!r}")
            if not code.strip():
                continue
            n = counters[cluster] = counters.get(cluster, -1) + 1
            kind = str(r.get("kind") or "")
            row = {
                "id": str(r.get("id") or f"{cluster}::w{n:02d}_{kind or 'row'}"),
                "task_id": str(r.get("task_id") or cluster), "cluster": cluster, "domain": domain,
                "prompt": str(r["prompt"]), "code": code, "body": code, "label": label_of(r),
                "passed": bool(label_of(r)), "kind": kind, "family": str(r.get("family") or kind),
                "source": str(r.get("source") or f"wave2_heldout:{domain}"), "oracle": str(r.get("oracle") or "exec_harness"),
                "oracle_stage": str(r.get("oracle_stage") or ""), "language": LANGUAGE, "len_chars": len(code),
                "origin": origin,
            }
            key = (cluster, code)
            if key in out:
                if out[key]["label"] != row["label"]:
                    raise Refused(f"conflicting labels for one candidate of cluster {cluster!r}")
                continue
            out[key] = row
    return [out[k] for k in sorted(out)]


def gwaya_clean(rows: Sequence[dict[str, Any]], language: str = LANGUAGE) -> tuple[list[dict[str, Any]], int]:
    """The trainer's Stage-0 placeholder filter, applied up front so that counts are the trainer's counts."""
    from hivemind.jepa.gwaya_jepa_x2_bridge import evaluate_gwaya_stage0_gate

    kept, dropped = [], 0
    for r in rows:
        if evaluate_gwaya_stage0_gate(r["code"], language, oracle_passed=bool(r["label"])).is_ast_clean:
            kept.append(r)
        else:
            dropped += 1
    return kept, dropped


# --------------------------------------------------------------------------------------------------- length windows


def _u_minus_half(pos: Sequence[int], neg: Sequence[int]) -> float:
    """Mann-Whitney count of (pos longer than neg) minus k^2/2 (ties count 1/2)."""
    u = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return u - len(pos) * len(neg) / 2.0


def choose_window(pos: Sequence[dict[str, Any]], neg: Sequence[dict[str, Any]], k_max: int,
                  running: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    """``k`` positives and ``k`` negatives in one length window, ``k`` as large as possible (<= ``k_max``).

    Among the subsets with the largest ``k`` (contiguous in length order inside a window), keep the one whose
    ``U - k^2/2`` brings the split's running balance closest to 0; ties -> smaller ``|U - k^2/2|`` -> lexicographic ids.
    Returns ``([], [], 0.0)`` when no window holds one item of each class.
    """
    P = sorted(pos, key=lambda r: (len(r["code"]), r["id"]))
    N = sorted(neg, key=lambda r: (len(r["code"]), r["id"]))
    best: tuple[Any, ...] | None = None
    for low in sorted({len(r["code"]) for r in P + N}):
        high = low / LEN_WINDOW
        pw = [r for r in P if low <= len(r["code"]) <= high]
        nw = [r for r in N if low <= len(r["code"]) <= high]
        k = min(len(pw), len(nw), k_max)
        if k == 0:
            continue
        for i in range(len(pw) - k + 1):
            for j in range(len(nw) - k + 1):
                ps, ns = pw[i : i + k], nw[j : j + k]
                d = _u_minus_half([len(r["code"]) for r in ps], [len(r["code"]) for r in ns])
                key = (-k, round(abs(running + d), 9), round(abs(d), 9), [r["id"] for r in ps], [r["id"] for r in ns])
                if best is None or key < best[0]:
                    best = (key, ps, ns, d)
    if best is None:
        return [], [], 0.0
    return list(best[1]), list(best[2]), float(best[3])


def balance_split(rows_by_cluster: Mapping[str, Sequence[dict[str, Any]]], clusters: Iterable[str],
                  k_max: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Length-windowed, class-balanced rows of ``clusters`` (sorted order, one running balance per split)."""
    out: list[dict[str, Any]] = []
    ks: dict[str, int] = {}
    running = 0.0
    for c in sorted(clusters):
        rows = rows_by_cluster[c]
        ps, ns, d = choose_window([r for r in rows if r["label"] == 1], [r for r in rows if r["label"] == 0], k_max, running)
        running += d
        ks[c] = len(ps)
        out += [dict(r) for r in sorted(ps + ns, key=lambda r: r["id"])]
    return out, ks


def usable_k(rows_by_cluster: Mapping[str, Sequence[dict[str, Any]]], k_max: int) -> dict[str, int]:
    """Largest window ``k`` per cluster (0 = no length-matched positive/negative pair exists)."""
    return {c: len(choose_window([r for r in rows if r["label"] == 1], [r for r in rows if r["label"] == 0], k_max, 0.0)[0])
            for c, rows in sorted(rows_by_cluster.items())}


# --------------------------------------------------------------------------------------------------- leakage graph


def cluster_links(rows: Sequence[Mapping[str, Any]], threshold: float = LINK_JACCARD) -> list[tuple[str, str, list[str]]]:
    """Pairs of clusters that must not be split: shared function name, shared exact code, prompt or key-code Jaccard."""
    info: dict[str, dict[str, Any]] = {}
    for r in rows:
        code = code_of(r)
        d = info.setdefault(str(r["cluster"]), {"prompt": str(r["prompt"]), "codes": set(), "keys": [], "fns": set()})
        d["codes"].add(code.strip())
        d["fns"] |= fn_names_of(code)
        if r.get("kind") in {"reference", "wrong", "wrong_body"}:
            d["keys"].append(code)
    sh = {c: [shingles(x) for x in sorted(d["keys"])] for c, d in info.items()}
    ps = {c: shingles(d["prompt"]) for c, d in info.items()}
    cl = sorted(info)
    links = []
    for a_i, a in enumerate(cl):
        for b in cl[a_i + 1 :]:
            why = []
            shared_fn = info[a]["fns"] & info[b]["fns"]
            if shared_fn:
                why.append("fn:" + ",".join(sorted(shared_fn)))
            if info[a]["codes"] & info[b]["codes"]:
                why.append("exact_code")
            if jaccard(ps[a], ps[b]) >= threshold:
                why.append("prompt_jaccard")
            if any(jaccard(x, y) >= threshold for x in sh[a] for y in sh[b]):
                why.append("code_jaccard")
            if why:
                links.append((a, b, why))
    return links


def link_groups(clusters: Iterable[str], links: Iterable[tuple[str, str, list[str]]]) -> dict[str, str]:
    """Union-find: cluster -> representative (smallest id of its group)."""
    parent = {c: c for c in sorted(set(clusters))}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _ in links:
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    return {c: find(c) for c in parent}


# --------------------------------------------------------------------------------------------------- allocation


def trainer_val_clusters(clusters: Iterable[str], n_val: int, seed: int = SPLIT_SEED) -> list[str]:
    """The trainer's own ``split_clusters_disjoint`` val set (``--min-val-clusters n_val``, tiny ``--val-fraction``)."""
    from hivemind.jepa.nearmiss_dpo_objective import split_clusters_disjoint

    items = [{"cluster": c} for c in sorted(set(clusters))]
    _, val, _ = split_clusters_disjoint(items, val_fraction=TRAINER_VAL_FRACTION, min_val_clusters=n_val, seed=seed)
    return sorted({v["cluster"] for v in val})


def allocate(origin: Mapping[str, str], oracle: Mapping[str, str], groups: Mapping[str, str], k_train: Mapping[str, int],
             *, seed: int = SPLIT_SEED, heldout_target: int = HELDOUT_TARGET, val_min: int = VAL_MIN_CLUSTERS,
             val_target_pos: int = VAL_TARGET_POS, train_floor: int = TRAIN_FLOOR) -> dict[str, Any]:
    """The fixed allocation rule (module docstring, point 2). Clusters must already be usable (k >= 1)."""
    clusters = sorted(origin)
    group_members: dict[str, list[str]] = {}
    for c in clusters:
        group_members.setdefault(groups[c], []).append(c)
    held: set[str] = set()
    for c in clusters:  # every wave-2 cluster, and its whole group, stays held out
        if origin[c] == "wave2":
            held |= set(group_members[groups[c]])
    trace = [f"wave-2 groups -> held-out: {len(held)} clusters"]
    pool = [c for c in clusters if c not in held]
    movable_groups = [g for g in hash_order({groups[c] for c in pool}, seed, "heldout")
                      if all(oracle[m] == "exec_harness" for m in group_members[g])]
    for g in movable_groups:
        members = group_members[g]
        if len(held) >= heldout_target:
            break
        if len(pool) - len(members) < train_floor + val_min:
            trace.append(f"stop moving v2 clusters to held-out: the train + inner-val pool would fall below "
                         f"{train_floor} + {val_min}")
            break
        held |= set(members)
        pool = [c for c in pool if c not in members]
    trace.append(f"held-out after v2 moves: {len(held)} clusters (target {heldout_target})")
    n_val = val_min
    val = trainer_val_clusters(pool, n_val, seed)
    while sum(k_train[c] for c in val) < val_target_pos and len(pool) - (n_val + 1) >= train_floor:
        n_val += 1
        val = trainer_val_clusters(pool, n_val, seed)
    trace.append(f"inner-val: {n_val} clusters, {sum(k_train[c] for c in val)} positives (target {val_target_pos}), "
                 f"train keeps {len(pool) - n_val} clusters (floor {train_floor})")
    train = sorted(set(pool) - set(val))
    straddle = sorted({groups[c] for c in train} & {groups[c] for c in val})
    if straddle:
        raise Refused(f"linked clusters straddle train/inner-val: groups {straddle[:5]}")
    return {"train": train, "val": sorted(val), "heldout": sorted(held), "n_val": n_val, "trace": trace}


# --------------------------------------------------------------------------------------------------- metrics


def split_metrics(rows: Sequence[dict[str, Any]], *, as_pairs: bool) -> dict[str, Any]:
    """Counts and length controls computed with the trainer's and the gate's own functions."""
    import train_jepa_x2_nearmiss_dpo_t4 as trainer

    from hivemind.jepa import heldout_adapter_gate as gate
    from hivemind.jepa.nearmiss_dpo_objective import (
        build_within_cluster_preference_pairs,
    )

    items = gate.heldout_items(rows)
    lo = trainer.length_only_auroc(items)
    raw = trainer.auroc_of(items, [float(len(i["code"])) for i in items])
    matched = [items[k] for k in gate.length_matched_subset(items)]
    out: dict[str, Any] = {
        "candidates": len(rows), "items": len(items), "positives": sum(i["label"] for i in items),
        "negatives": sum(1 - i["label"] for i in items), "clusters": len({i["cluster"] for i in items}),
        "mixed_clusters": len(gate._mixed_clusters(items)),
        "length_only_auroc": round(lo["auroc"], 6), "length_only_raw_auroc": round(raw, 6),
        "length_only_direction": lo["direction"],
        "length_only_in_band": AUROC_BAND[0] <= lo["auroc"] <= AUROC_BAND[1],
        "length_matched_subset": {"items": len(matched), "mixed_clusters": len(gate._mixed_clusters(matched))},
    }
    if as_pairs:
        pairs, stats = build_within_cluster_preference_pairs(rows, max_pairs_per_cluster=TRAINER_MAX_PAIRS, language=LANGUAGE)
        seen = gate.heldout_items([p.to_dict() for p in pairs])
        out["trainer_pairs"] = {"pairs": len(pairs), "stats": stats,
                                "length_matched_10pct": len(trainer.filter_length_matched_pairs(pairs, 0.10)),
                                "unique_items_in_pairs": len(seen), "positives_in_pairs": sum(i["label"] for i in seen),
                                "length_only_auroc_items_in_pairs": round(trainer.length_only_auroc(seen)["auroc"], 6)}
    return out


# --------------------------------------------------------------------------------------------------- build


def _jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def build_domain(domain: str, *, v2_dir: Path, heldout_dir: Path, seed: int = SPLIT_SEED,
                 prompt_loader: Callable[[str], Mapping[str, str]] | None = None,
                 **rule: int) -> tuple[dict[str, bytes], dict[str, Any]]:
    """``(file name -> bytes, manifest section)`` for one domain. Pure: writes nothing."""
    pool = load_pool(domain, v2_dir, heldout_dir, prompt_loader)
    clean, dropped_gwaya = gwaya_clean(pool)
    by_cluster: dict[str, list[dict[str, Any]]] = {}
    for r in clean:
        by_cluster.setdefault(r["cluster"], []).append(r)
    for c, rows in by_cluster.items():
        if len({r["origin"] for r in rows}) != 1:
            raise Refused(f"cluster {c!r} appears in both candidates_v2 and wave-2")
    origin_of = {c: rows[0]["origin"] for c, rows in by_cluster.items()}
    k_held = usable_k(by_cluster, K_HELDOUT)
    k_tr = usable_k(by_cluster, K_TRAIN)
    unusable = sorted(c for c in by_cluster if k_held[c] == 0)
    usable = {c: rows for c, rows in sorted(by_cluster.items()) if k_held[c] > 0}
    links = cluster_links([r for rows in usable.values() for r in rows])
    groups = link_groups(usable, links)
    alloc = allocate({c: origin_of[c] for c in usable}, {c: usable[c][0]["oracle"] for c in usable}, groups,
                     {c: k_tr[c] for c in usable}, seed=seed, **rule)
    train_rows, _ = balance_split(usable, alloc["train"], K_TRAIN)
    val_rows, _ = balance_split(usable, alloc["val"], K_TRAIN)
    held_rows, _ = balance_split(usable, alloc["heldout"], K_HELDOUT)
    for name, rows in (("train", train_rows), ("val", val_rows), ("heldout", held_rows)):
        for r in rows:
            r["split"] = name
    files = {
        f"{domain}_train_candidates.jsonl": _jsonl_bytes(train_rows),
        f"{domain}_val_candidates.jsonl": _jsonl_bytes(val_rows),
        f"{domain}_trainval_candidates.jsonl": _jsonl_bytes(sorted(train_rows + val_rows, key=lambda r: (r["cluster"], r["id"]))),
        f"{domain}_heldout_candidates.json": (json.dumps({"schema": SCHEMA, "domain": domain, "split": "heldout",
                                                          "rows": held_rows}, sort_keys=True, ensure_ascii=False, indent=1)
                                              + "\n").encode("utf-8"),
    }
    audit = audit_splits(train_rows, val_rows, held_rows)
    section = {
        "inputs": {"candidates_v2_sha256": file_sha256(Path(v2_dir) / f"{domain}_train_candidates.jsonl"),
                   "wave2_heldout_sha256": file_sha256(Path(heldout_dir) / f"{domain}.json")},
        "pool": {"rows": len(pool), "gwaya_dropped": dropped_gwaya, "clusters": len(by_cluster),
                 "clusters_by_origin": {o: sum(1 for c in by_cluster if origin_of[c] == o) for o in ("v2", "wave2")},
                 "clusters_without_length_window": unusable, "link_groups_multi": _multi_groups(groups),
                 "links": [[a, b, w] for a, b, w in links]},
        "allocation": {"trace": alloc["trace"], "heldout_from_v2": sorted(c for c in alloc["heldout"] if origin_of[c] == "v2"),
                       "heldout_from_wave2": sum(1 for c in alloc["heldout"] if origin_of[c] == "wave2"),
                       "val_clusters": alloc["val"]},
        "trainer_reproduction": {"file": f"{domain}_trainval_candidates.jsonl", "split_seed": seed,
                                 "val_fraction": TRAINER_VAL_FRACTION, "min_val_clusters": alloc["n_val"],
                                 "max_pairs_per_cluster": TRAINER_MAX_PAIRS},
        "splits": {"train": split_metrics(train_rows, as_pairs=True), "inner_val": split_metrics(val_rows, as_pairs=True),
                   "heldout": split_metrics(held_rows, as_pairs=False)},
        "overlaps": audit,
        "files": {name: sha256_bytes(data) for name, data in sorted(files.items())},
    }
    s = section["splits"]
    section["criterion_length_only_in_band_every_split"] = all(s[k]["length_only_in_band"] for k in s)
    section["length_direction_train_heldout"] = [s["train"]["length_only_direction"], s["heldout"]["length_only_direction"]]
    section["no_sign_flip_train_heldout"] = no_sign_flip(s["train"]["length_only_raw_auroc"], s["heldout"]["length_only_raw_auroc"])
    section["criterion_data_step_met"] = (section["criterion_length_only_in_band_every_split"]
                                          and section["no_sign_flip_train_heldout"])
    section["heldout_clusters_target_met"] = s["heldout"]["mixed_clusters"] >= HELDOUT_TARGET
    section["inner_val_positives_target_met"] = s["inner_val"]["positives"] >= VAL_TARGET_POS
    return files, section


def no_sign_flip(raw_train: float, raw_heldout: float) -> bool:
    """True unless the raw length-only AUROC points opposite ways on train and held-out (0.5 exactly counts as no sign)."""
    return (raw_train - 0.5) * (raw_heldout - 0.5) >= 0.0


def _multi_groups(groups: Mapping[str, str]) -> list[list[str]]:
    by: dict[str, list[str]] = {}
    for c, g in sorted(groups.items()):
        by.setdefault(g, []).append(c)
    return [m for _, m in sorted(by.items()) if len(m) > 1]


def audit_splits(train: Sequence[Mapping[str, Any]], val: Sequence[Mapping[str, Any]],
                 held: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Zero overlaps of cluster ids, raw code, raw prompts across splits, and no link from train/val to held-out.

    Raises ``Refused`` on any hit; returns the (all-zero) counts for the manifest.
    """
    sides = {"train": train, "val": val, "heldout": held}
    clusters = {k: {str(r["cluster"]) for r in v} for k, v in sides.items()}
    codes = {k: {code_of(r).strip() for r in v} for k, v in sides.items()}
    prompts = {k: {str(r["prompt"]).strip() for r in v} for k, v in sides.items()}
    out: dict[str, int] = {}
    for a, b in (("train", "val"), ("train", "heldout"), ("val", "heldout")):
        out[f"clusters_{a}_{b}"] = len(clusters[a] & clusters[b])
        out[f"code_{a}_{b}"] = len(codes[a] & codes[b])
        out[f"prompt_{a}_{b}"] = len(prompts[a] & prompts[b])
    links = cluster_links(list(train) + list(val) + list(held))
    held_c = clusters["heldout"]
    out["links_trainside_heldout"] = sum(1 for a, b, _ in links if (a in held_c) != (b in held_c))
    bad = {k: v for k, v in out.items() if v}
    if bad:
        raise Refused(f"held-out leakage or split overlap: {bad}")
    return out


def build(out_dir: Path, *, v2_dir: Path = DEFAULT_V2_DIR, heldout_dir: Path = DEFAULT_HELDOUT_DIR,
          domains: Sequence[str] = DOMAINS, seed: int = SPLIT_SEED,
          prompt_loader: Callable[[str], Mapping[str, str]] | None = None, refresh_manifest: bool = False,
          **rule: int) -> dict[str, Any]:
    """Build every domain, write ``out_dir`` (must not exist), re-read and re-audit, return the manifest.

    ``refresh_manifest``: ``out_dir`` must exist and every data file must be byte-identical to a fresh build; only
    ``manifest.json`` is rewritten (used when a reporting threshold changes, never to change data).
    """
    out_dir = Path(out_dir)
    guard_out(out_dir)
    if out_dir.exists() and not refresh_manifest:
        raise Refused(f"{out_dir} exists; v3 files are frozen and never overwritten")
    if refresh_manifest and not out_dir.is_dir():
        raise Refused(f"--refresh-manifest needs the frozen directory {out_dir}")
    all_files: dict[str, bytes] = {}
    sections: dict[str, Any] = {}
    for d in domains:
        if d in EXCLUDED_DOMAINS:
            sections[d] = {"status": "EXCLUDED", "reason": EXCLUDED_DOMAINS[d]}
            continue
        files, sec = build_domain(d, v2_dir=v2_dir, heldout_dir=heldout_dir, seed=seed, prompt_loader=prompt_loader, **rule)
        sections[d] = {"status": "BUILT", **sec}
        all_files.update(files)
    for d, reason in sorted(EXCLUDED_DOMAINS.items()):
        sections.setdefault(d, {"status": "EXCLUDED", "reason": reason})
    if refresh_manifest:
        for name, data in sorted(all_files.items()):
            if not (out_dir / name).is_file() or (out_dir / name).read_bytes() != data:
                raise Refused(f"frozen file {name} differs from a fresh build; refusing to refresh the manifest")
    else:
        out_dir.mkdir(parents=True)
        for name, data in sorted(all_files.items()):
            (out_dir / name).write_bytes(data)
    verify_written(out_dir, sections)
    manifest = {
        "schema": MANIFEST_SCHEMA, "builder": "scripts/build_jepa_x2_candidates_v3.py", "data_dir": str(out_dir),
        "rule": {"split_seed": seed, "len_window": LEN_WINDOW, "k_train_val": K_TRAIN, "k_heldout": K_HELDOUT,
                 "heldout_target": rule.get("heldout_target", HELDOUT_TARGET),
                 "val_min_clusters": rule.get("val_min", VAL_MIN_CLUSTERS),
                 "val_target_positives": rule.get("val_target_pos", VAL_TARGET_POS),
                 "train_floor_clusters": rule.get("train_floor", TRAIN_FLOOR), "link_jaccard": LINK_JACCARD,
                 "auroc_band": list(AUROC_BAND), "auroc_band_decision": AUROC_BAND_DECISION, "auroc_convention": "length-only, oriented at its better direction "
                 "(gate convention, never below 0.5), on unique (cluster, code) items"},
        "domains": sections,
    }
    manifest["manifest_sha256"] = sha256_bytes(json.dumps(manifest, sort_keys=True).encode())
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_written(out_dir: Path, sections: Mapping[str, Any]) -> None:
    """Re-read the written files with the trainer loader: hashes, overlaps and trainer split reproduction."""
    import train_jepa_x2_nearmiss_dpo_t4 as trainer

    from hivemind.jepa.nearmiss_dpo_objective import (
        build_within_cluster_preference_pairs,
        split_clusters_disjoint,
    )

    for d, sec in sorted(sections.items()):
        if sec.get("status") != "BUILT":
            continue
        for name, sha in sec["files"].items():
            if file_sha256(out_dir / name) != sha:
                raise Refused(f"written file {name} does not match its hash")
        tr = trainer._load_candidates(out_dir / f"{d}_train_candidates.jsonl")
        va = trainer._load_candidates(out_dir / f"{d}_val_candidates.jsonl")
        ho = trainer._load_candidates(out_dir / f"{d}_heldout_candidates.json")
        audit_splits(tr, va, ho)
        rep = sec["trainer_reproduction"]
        tv = trainer._load_candidates(out_dir / rep["file"])
        pairs, _ = build_within_cluster_preference_pairs(tv, max_pairs_per_cluster=TRAINER_MAX_PAIRS, language=LANGUAGE)
        _, vp, _ = split_clusters_disjoint(pairs, val_fraction=rep["val_fraction"], min_val_clusters=rep["min_val_clusters"],
                                           seed=rep["split_seed"])
        if sorted({p.cluster for p in vp}) != sorted({r["cluster"] for r in va}):
            raise Refused(f"{d}: the trainer's split of {rep['file']} does not reproduce the inner-val file")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--v2-dir", type=Path, default=DEFAULT_V2_DIR)
    ap.add_argument("--heldout-dir", type=Path, default=DEFAULT_HELDOUT_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="committed copy of the manifest")
    ap.add_argument("--domains", nargs="*", default=list(DOMAINS))
    ap.add_argument("--refresh-manifest", action="store_true",
                    help="rewrite only manifest.json of an existing frozen directory (data files must be byte-identical)")
    args = ap.parse_args(argv)
    manifest = build(args.out_dir, v2_dir=args.v2_dir, heldout_dir=args.heldout_dir, domains=args.domains,
                     refresh_manifest=args.refresh_manifest)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for d, sec in sorted(manifest["domains"].items()):
        if sec["status"] != "BUILT":
            print(f"{d}: {sec['status']} ({sec['reason'][:80]}...)")
            continue
        for name, s in sec["splits"].items():
            print(f"{d:8s} {name:9s} clusters {s['mixed_clusters']:3d} items {s['items']:4d} pos {s['positives']:4d} "
                  f"length-only {s['length_only_auroc']:.3f} ({s['length_only_direction']}, raw {s['length_only_raw_auroc']:.3f})"
                  f" in band {s['length_only_in_band']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
