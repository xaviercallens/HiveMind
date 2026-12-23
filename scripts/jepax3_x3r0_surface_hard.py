#!/usr/bin/env python3
"""E17-R / JEPA-X3R, phase X3R-0 on the EXISTING X3-1 data: surface-hard views, supply counts and gate G0'''. CPU only, numpy only.

Draft pre-registration: docs/E_JEPAX3_X3R_SURFACE_HARD_PREREGISTRATION.md. No model, no GPU, no training. The rules below were
written into this file and committed BEFORE G0''' was computed; the positive-pair supply counts (how many classes have a pair with
gate-multiset cosine <= 0.5) were seen on train, val and test before the rules were fixed. No surface-baseline R@1 is computed on test.

Definitions (fixed here):
  * Canonical gate multiset of a rendering: gate names parsed as in scripts/jepax3_g0pp.py, then u3 -> u and cu1 -> cp (the QASM and
    Python spellings of one gate), counted, L2-normalised. Gate-multiset cosine = cosine of these vectors. The literal (uncanonicalised)
    variant of G0'' is computed too; the canonical one is the stronger baseline.
  * Surface-hard positive pair: two renderings of ONE unitary class (oracle-verified by X3-1) with canonical gate-multiset cosine
    <= POS_COS_MAX.
  * Designated evaluation pair of a class (val, test): among its surface-hard pairs, the one with the smallest |ln(tokens_a/tokens_b)|,
    then the smallest cosine, then the smallest sha256 of the two (class_id, circuit, lang) keys. Classes without one are dropped from
    evaluation.
  * Evaluation (per-query gallery): each of the two designated renderings queries; its gallery is its partner plus EVERY kept rendering
    of every OTHER class of the split (same-family siblings included). Other renderings of the query's own class are neither positives
    nor negatives (removed). Hit = partner ranked first; ties scored as the expected hit under random tie-breaking. R@1 per class is
    the mean of its two queries; the split value is the mean over classes. Trained arms and baselines must use this same function.
  * Hard negative of a query: a rendering of another class (hence a non-equivalent unitary: the X3-1 generator resamples any class whose
    unitary equals an earlier class of the same n up to global phase) with canonical gate-multiset cosine >= HARD_NEG_COS_MIN and token
    length within +/- HARD_NEG_LEN_TOL (relative) of the query.
  * Surface baselines (all from the text, no oracle):
      B1 TF-IDF char 3-5 grams (as G0''), B2 gate multiset canonical, B2-literal (as G0''), B3 nuisance one-hot (language, n,
      token-length quartile of train; as G0''), B4 structural counts (n, #1q, #2q, #3q gates, depth, tokens; z-scored on train;
      score = -Euclidean distance), B5 interaction multiset (n plus the multiset of unordered qubit pairs/triples acted on by
      multi-qubit gates, L2-normalised; transpilation keeps which qubits interact more often than which gates are used).
  * G0''' (on VAL only): max R@1 of B1, B2, B2-literal, B4, B5 <= SURFACE_MAX and R@1 of B3 <= NUISANCE_MAX, and at least
    MIN_EVAL_CLASSES classes with a designated pair in val AND in test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jepax3_g0pp import length_bucket, parse_gate_names, tfidf_cosine  # noqa: E402

SCHEMA = "hivemind.e17r.x3r_0.surface_hard.v1"
PREREG = "docs/E_JEPAX3_X3R_SURFACE_HARD_PREREGISTRATION.md (draft, 2026-12-23)"
# --- rules fixed before G0''' is computed
POS_COS_MAX = 0.5          # surface-hard positive: canonical gate-multiset cosine <= 0.5
HARD_NEG_COS_MIN = 0.95    # hard negative: cosine >= 0.95 ...
HARD_NEG_LEN_TOL = 0.10    # ... and token length within +/- 10 % of the query
SURFACE_MAX = 0.30         # G0''': every surface baseline R@1 <= 0.30 on val
NUISANCE_MAX = 0.10        # G0''': nuisance R@1 <= 0.10 on val
MIN_EVAL_CLASSES = 96      # floor carried over from the E17 pre-registration (section 4.4, A3)
CPRIME_LEN_TOL = math.log(1.25)  # arm C' partner: |ln(tokens_b'/tokens_b)| <= ln 1.25
# --- carried over from E17 Amendment 1 (A3, A4); duplicated here so that this script needs no qiskit/stim
MAX_TOKENS = 512
COLLISION_CORES = ("stabilizer-2-v6", "stabilizer-2-v7")
CANON = {"u3": "u", "cu1": "cp"}
TWO_Q = {"cx", "cz", "cp", "swap"}
THREE_Q = {"ccx"}
TIE_TOL = 1e-9
_QASM_ARG = re.compile(r"\[(\d+)\]")


# --------------------------------------------------------------------------- features from text
def canonical_multiset(lang: str, text: str) -> Counter:
    return Counter(CANON.get(g, g) for g in parse_gate_names(lang, text))


def literal_multiset(lang: str, text: str) -> Counter:
    return Counter(parse_gate_names(lang, text))


def gate_ops(lang: str, text: str) -> list[tuple[str, tuple[int, ...]]]:
    """(canonical name, qubits) of every gate. Python: qubits are the trailing integer arguments (as many as the gate's arity)."""
    out = []
    if lang == "qasm":
        for stmt in text.split(";"):
            words = stmt.split()
            if not words:
                continue
            name = re.split(r"[(\s]", words[0], maxsplit=1)[0]
            if name in ("OPENQASM", "include", "qreg", "creg"):
                continue
            out.append((CANON.get(name, name), tuple(int(x) for x in _QASM_ARG.findall(stmt))))  # angles hold no brackets
        return out
    for line in text.splitlines():
        m = re.match(r"^\s*[A-Za-z_]\w*\.(\w+)\((.*)\)\s*$", line)
        if not m:
            continue
        name = CANON.get(m.group(1), m.group(1))
        args = [a.strip() for a in m.group(2).split(",")]
        k = 3 if name in THREE_Q else 2 if name in TWO_Q else 1
        out.append((name, tuple(int(a) for a in args[-k:])))
    return out


def interaction_multiset(n: int, ops: list[tuple[str, tuple[int, ...]]]) -> Counter:
    c = Counter(tuple(sorted(q)) for _, q in ops if len(q) >= 2)
    c[("n", n)] = 1
    return c


def struct_vector(n: int, ops: list, depth: int, tokens: int) -> list[float]:
    k = Counter(len(q) for _, q in ops)
    return [n, k[1], k[2], k[3], depth, tokens]


def vectorise(counters: list[Counter]) -> np.ndarray:
    vocab = {g: i for i, g in enumerate(sorted({g for c in counters for g in c}, key=str))}
    x = np.zeros((len(counters), max(1, len(vocab))))
    for r, c in enumerate(counters):
        for g, k in c.items():
            x[r, vocab[g]] = k
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


# --------------------------------------------------------------------------- data
def a3_a4_filter(views: list[dict], lengths: list[int]) -> tuple[list[dict], list[str]]:
    keep = [dict(v, tokens=n) for v, n in zip(views, lengths) if n <= MAX_TOKENS]
    per_class = Counter(v["class_id"] for v in keep)
    keep = [v for v in keep if per_class[v["class_id"]] >= 2]
    dropped = sorted({v["family"] for v in keep if v["split"] == "test" and v["family"] in COLLISION_CORES})
    return [v for v in keep if not (v["split"] == "test" and v["family"] in COLLISION_CORES)], dropped


def _key_hash(v: dict, w: dict) -> str:
    a, b = sorted([f"{v['class_id']}|{v['circuit']}|{v['lang']}", f"{w['class_id']}|{w['circuit']}|{w['lang']}"])
    return hashlib.sha256(f"{a}#{b}".encode()).hexdigest()


def designated_pairs(views: list[dict], gm: np.ndarray, idx: list[int]) -> dict[str, tuple[int, int]]:
    """class_id -> (i, j) global indices of its designated surface-hard pair (rule in the module docstring)."""
    by_class: dict[str, list[int]] = defaultdict(list)
    for i in idx:
        by_class[views[i]["class_id"]].append(i)
    out = {}
    for c, ii in sorted(by_class.items()):
        best = None
        for a in range(len(ii)):
            for b in range(a + 1, len(ii)):
                i, j = ii[a], ii[b]
                cos = float(gm[i] @ gm[j])
                if cos > POS_COS_MAX + TIE_TOL:
                    continue
                key = (abs(math.log(views[i]["tokens"] / views[j]["tokens"])), round(cos, 12), _key_hash(views[i], views[j]))
                if best is None or key < best[0]:
                    best = (key, (i, j))
        if best is not None:
            out[c] = best[1]
    return out


# --------------------------------------------------------------------------- per-query gallery retrieval
def surface_hard_retrieval(sim: np.ndarray, classes: list[str], pairs: dict[str, tuple[int, int]]) -> dict:
    """sim: similarity among the split's renderings (local indices). pairs: class -> (local i, local j).
    Query q, partner p, gallery = {p} + renderings of other classes. Returns per-class R@1 and MRR (expected under ties)."""
    lab = np.unique(np.asarray(classes), return_inverse=True)[1]
    per: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for c, (i, j) in sorted(pairs.items()):
        for q, p in ((i, j), (j, i)):
            mask = lab != lab[q]
            mask[p] = True
            s = sim[q][mask]
            sp = sim[q, p]
            greater = int((s > sp + TIE_TOL).sum())
            tied = int((np.abs(s - sp) <= TIE_TOL).sum())  # includes p itself
            hit = 1.0 / tied if greater == 0 else 0.0
            rank = 1 + greater + (tied - 1) / 2
            per[c].append((hit, 1.0 / rank))
    r1 = {c: float(np.mean([h for h, _ in v])) for c, v in per.items()}
    mrr = {c: float(np.mean([m for _, m in v])) for c, v in per.items()}
    return {"r1": float(np.mean(list(r1.values()))), "mrr": float(np.mean(list(mrr.values()))), "classes": len(r1),
            "queries": 2 * len(r1), "per_class_r1": r1}


def neg_euclid(x: np.ndarray) -> np.ndarray:
    sq = (x * x).sum(axis=1)
    return -np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * x @ x.T, 0.0))


def nuisance_vectors(vs: list[dict], edges: list[float]) -> np.ndarray:
    return vectorise([Counter({("lang", v["lang"]): 1, ("n", v["n"]): 1, ("len", length_bucket(v["tokens"], edges)): 1}) for v in vs])


# --------------------------------------------------------------------------- counts
def hard_negative_counts(views: list[dict], gm: np.ndarray, queries: list[int], pool: list[int], block: int = 2048) -> dict:
    pool = np.asarray(pool)
    pcls = np.asarray([views[i]["class_id"] for i in pool])
    pfam = np.asarray([views[i]["family"] for i in pool])
    ptok = np.asarray([views[i]["tokens"] for i in pool], dtype=float)
    gp = gm[pool].astype(np.float32)
    n_any, n_hard, n_same_fam, n_exact = [], [], [], []
    for lo in range(0, len(queries), block):
        qs = queries[lo:lo + block]
        s = gm[qs].astype(np.float32) @ gp.T
        for r, q in enumerate(qs):
            v = views[q]
            other = pcls != v["class_id"]
            close = other & (s[r] >= HARD_NEG_COS_MIN - 1e-6)
            hard = close & (np.abs(ptok - v["tokens"]) <= HARD_NEG_LEN_TOL * v["tokens"])
            n_any.append(int(close.sum()))
            n_hard.append(int(hard.sum()))
            n_same_fam.append(int((hard & (pfam == v["family"])).sum()))
            n_exact.append(int((other & (s[r] >= 1 - 1e-6)).sum()))

    def summ(x):
        a = np.asarray(x)
        return {"queries_with_ge1": int((a >= 1).sum()), "median": float(np.median(a)), "mean": float(a.mean()),
                "p10": float(np.quantile(a, 0.1)), "p90": float(np.quantile(a, 0.9))}

    return {"queries": len(queries), "cos_ge_0.95_any_length": summ(n_any), "hard_cos_ge_0.95_len_pm10pct": summ(n_hard),
            "hard_same_family": summ(n_same_fam), "identical_multiset": summ(n_exact)}


def positive_supply(views: list[dict], gm: np.ndarray, idx: list[int]) -> dict:
    by_class: dict[str, list[int]] = defaultdict(list)
    for i in idx:
        by_class[views[i]["class_id"]].append(i)
    with_pair = with_disjoint = with_distinct = n_pairs = 0
    for ii in by_class.values():
        s = gm[ii] @ gm[ii].T
        iu = np.triu_indices(len(ii), 1)
        k = int((s[iu] <= POS_COS_MAX + TIE_TOL).sum())
        n_pairs += k
        with_pair += k > 0
        sets = {frozenset(np.nonzero(gm[i])[0]) for i in ii}
        with_distinct += len(sets) >= 2
        with_disjoint += any(not (a & b) for a in sets for b in sets)
    return {"classes": len(by_class), "classes_with_surface_hard_pair": with_pair, "surface_hard_pairs": n_pairs,
            "classes_with_two_distinct_gate_sets": with_distinct, "classes_with_two_disjoint_gate_sets": with_disjoint}


def pair_profile(views: list[dict], gm: np.ndarray, pairs: dict[str, tuple[int, int]]) -> dict:
    cos = [float(gm[i] @ gm[j]) for i, j in pairs.values()]
    lr = [abs(math.log(views[i]["tokens"] / views[j]["tokens"])) for i, j in pairs.values()]
    prov = Counter("+".join(sorted((views[i]["prov"], views[j]["prov"]))) for i, j in pairs.values())
    lang = Counter("+".join(sorted((views[i]["lang"], views[j]["lang"]))) for i, j in pairs.values())
    kind_n = Counter("-".join(c.split("-")[:2]) for c in pairs)
    return {"pairs": len(pairs), "cos_quantiles_0_50_100": [float(np.quantile(cos, q)) for q in (0, 0.5, 1)],
            "abs_log_len_ratio_quantiles_0_50_90_100": [float(np.quantile(lr, q)) for q in (0, 0.5, 0.9, 1)],
            "provenance_pairs_top10": dict(prov.most_common(10)), "language_pairs": dict(lang), "classes_per_kind_n": dict(sorted(kind_n.items()))}


def cprime_supply(views: list[dict], gm: np.ndarray, train: list[int], pairs: dict[str, tuple[int, int]]) -> dict:
    """For each train designated pair (a, b): candidates b' from another class with the same (n, prov, lang) as b,
    cos(a, b') <= POS_COS_MAX and |ln(tokens_b'/tokens_b)| <= CPRIME_LEN_TOL."""
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i in train:
        v = views[i]
        groups[(v["n"], v["prov"], v["lang"])].append(i)
    counts, same_fam = [], []
    for c, (a, b) in pairs.items():
        for x, y in ((a, b), (b, a)):
            g = np.asarray(groups[(views[y]["n"], views[y]["prov"], views[y]["lang"])])
            ok = np.asarray([views[k]["class_id"] != c for k in g])
            ok &= (gm[g] @ gm[x]) <= POS_COS_MAX + TIE_TOL
            ok &= np.abs(np.log(np.asarray([views[k]["tokens"] for k in g]) / views[y]["tokens"])) <= CPRIME_LEN_TOL
            counts.append(int(ok.sum()))
            same_fam.append(int(sum(views[k]["family"] == views[x]["family"] for k in g[ok])))
    a = np.asarray(counts)
    return {"anchors": len(a), "anchors_with_ge1_partner": int((a >= 1).sum()), "median_candidates": float(np.median(a)),
            "p10_candidates": float(np.quantile(a, 0.1)), "anchors_with_same_family_candidate": int((np.asarray(same_fam) >= 1).sum())}


def old_arm_c_profile(views_all_kept: dict[int, int], gm: np.ndarray, pairs_path: Path) -> dict:
    """Canonical gate-multiset cosine of the X3-2 arm C pairs (line indices of views.jsonl), both ends kept by A3/A4."""
    cos = []
    for line in pairs_path.open():
        p = json.loads(line)
        if p["a"] in views_all_kept and p["b"] in views_all_kept:
            cos.append(float(gm[views_all_kept[p["a"]]] @ gm[views_all_kept[p["b"]]]))
    c = np.asarray(cos)
    return {"pairs_kept": len(c), "cos_quantiles_10_50_90": [float(np.quantile(c, q)) for q in (0.1, 0.5, 0.9)],
            "share_cos_le_pos_max": float((c <= POS_COS_MAX + TIE_TOL).mean()), "share_cos_ge_0.95": float((c >= 0.95).mean())}


# --------------------------------------------------------------------------- G0'''
def baselines_on(views: list[dict], idx: list[int], pairs_global: dict[str, tuple[int, int]], feats: dict, edges: list[float],
                 zmu: np.ndarray, zsd: np.ndarray) -> dict:
    loc = {g: k for k, g in enumerate(idx)}
    vs = [views[i] for i in idx]
    classes = [v["class_id"] for v in vs]
    pairs = {c: (loc[i], loc[j]) for c, (i, j) in pairs_global.items()}
    sims = {
        "B1_tfidf_char_3_5": tfidf_cosine([v["text"] for v in vs]),
        "B2_gate_multiset_canonical": feats["gm"][idx] @ feats["gm"][idx].T,
        "B2_gate_multiset_literal": feats["gm_lit"][idx] @ feats["gm_lit"][idx].T,
        "B3_nuisance_only": (lambda x: x @ x.T)(nuisance_vectors(vs, edges)),
        "B4_structural_counts": neg_euclid((feats["struct"][idx] - zmu) / zsd),
        "B5_interaction_multiset": feats["inter"][idx] @ feats["inter"][idx].T,
    }
    out = {}
    for k, s in sims.items():
        r = surface_hard_retrieval(s, classes, pairs)
        r.pop("per_class_r1")
        out[k] = r
    return out


def condition(b: dict, val_classes: int, test_classes: int) -> dict:
    surf = {k: v["r1"] for k, v in b.items() if not k.startswith("B3")}
    best = max(surf, key=surf.get)
    out = {"best_surface_baseline": best, "max_surface_r1": surf[best], "surface_max": SURFACE_MAX,
           "surface_ok": surf[best] <= SURFACE_MAX, "nuisance_r1": b["B3_nuisance_only"]["r1"], "nuisance_max": NUISANCE_MAX,
           "nuisance_ok": b["B3_nuisance_only"]["r1"] <= NUISANCE_MAX, "val_eval_classes": val_classes,
           "test_eval_classes": test_classes, "eval_classes_ok": min(val_classes, test_classes) >= MIN_EVAL_CLASSES}
    out["pass"] = out["surface_ok"] and out["nuisance_ok"] and out["eval_classes_ok"]
    return out


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_features(kept: list[dict]) -> dict:
    ops = [gate_ops(v["lang"], v["text"]) for v in kept]
    return {"gm": vectorise([canonical_multiset(v["lang"], v["text"]) for v in kept]),
            "gm_lit": vectorise([literal_multiset(v["lang"], v["text"]) for v in kept]),
            "inter": vectorise([interaction_multiset(v["n"], o) for v, o in zip(kept, ops)]),
            "struct": np.asarray([struct_vector(v["n"], o, v["depth"], v["tokens"]) for v, o in zip(kept, ops)], dtype=float),
            "ops_gate_count_match": sum(len(o) == v["gate_count"] for v, o in zip(kept, ops))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="X3-1 output directory (views.jsonl, arm_c_pairs.jsonl)")
    ap.add_argument("--tokenizer", type=Path, required=True, help="Qwen2.5-Coder tokenizer.json (A3)")
    ap.add_argument("--g0pp-receipt", type=Path, required=True, help="G0'' receipt, to cross-check the A3/A4 split counts")
    ap.add_argument("--report", type=Path, required=True, help="receipt path; never overwritten (G0''' is computed once)")
    a = ap.parse_args(argv)
    if a.report.exists():
        print(f"refusing to overwrite {a.report}: G0''' is computed once", file=sys.stderr)
        return 4
    from tokenizers import Tokenizer  # noqa: PLC0415

    t0 = time.time()
    views = [json.loads(line) for line in (a.data / "views.jsonl").open()]
    for k, v in enumerate(views):
        v["line"] = k
    tok = Tokenizer.from_file(str(a.tokenizer))
    lengths = [len(e.ids) for e in tok.encode_batch([v["text"] for v in views], add_special_tokens=False)]
    kept, dropped = a3_a4_filter(views, lengths)
    split_idx = {s: [i for i, v in enumerate(kept) if v["split"] == s] for s in ("train", "val", "test")}
    splits = {s: {"renderings_after": len(ii), "classes_after": len({kept[i]["class_id"] for i in ii})} for s, ii in split_idx.items()}
    g0pp = json.loads(a.g0pp_receipt.read_text())
    consistency = {"views_sha256_match": g0pp.get("views_sha256") == sha256_file(a.data / "views.jsonl"),
                   "tokenizer_sha256_match": g0pp.get("tokenizer_sha256") == sha256_file(a.tokenizer),
                   "split_counts_match": all(g0pp["splits"][s][k] == splits[s][k] for s in splits for k in splits[s]),
                   "test_family_dropped_match": g0pp["a4"]["test_family_dropped"] == dropped}
    consistency["ok"] = all(consistency.values())
    if not consistency["ok"]:
        print(json.dumps(consistency), file=sys.stderr)
        return 3
    feats = build_features(kept)
    gm = feats["gm"]
    pairs = {s: designated_pairs(kept, gm, split_idx[s]) for s in ("train", "val", "test")}
    train_len = [kept[i]["tokens"] for i in split_idx["train"]]
    edges = [float(x) for x in np.percentile(train_len, [25, 50, 75])]
    zs = feats["struct"][split_idx["train"]]
    zmu, zsd = zs.mean(axis=0), np.maximum(zs.std(axis=0), 1e-9)
    val_queries = [q for ij in pairs["val"].values() for q in ij]
    train_queries = [q for ij in pairs["train"].values() for q in ij]
    counts = {
        "positive_supply": {s: positive_supply(kept, gm, split_idx[s]) for s in ("train", "val", "test")},
        "designated_pairs": {s: pair_profile(kept, gm, pairs[s]) for s in ("train", "val", "test")},
        "hard_negatives_train_designated_queries": hard_negative_counts(kept, gm, train_queries, split_idx["train"]),
        "hard_negatives_val_designated_queries": hard_negative_counts(kept, gm, val_queries, split_idx["val"]),
        "arm_c_prime_supply_train": cprime_supply(kept, gm, split_idx["train"], pairs["train"]),
        "x3_2_arm_c_pairs_gate_cosine": old_arm_c_profile({v["line"]: i for i, v in enumerate(kept)}, gm, a.data / "arm_c_pairs.jsonl"),
        "parser_gate_count_match": {"renderings": len(kept), "match": feats["ops_gate_count_match"]},
    }
    b = baselines_on(kept, split_idx["val"], pairs["val"], feats, edges, zmu, zsd)
    cond = condition(b, len(pairs["val"]), len(pairs["test"]))
    report = {
        "schema": SCHEMA, "prereg": PREREG, "computed": time.strftime("%FT%TZ", time.gmtime()), "status": "draft-stage computation",
        "views_sha256": sha256_file(a.data / "views.jsonl"), "tokenizer_sha256": sha256_file(a.tokenizer),
        "g0pp_receipt_sha256": sha256_file(a.g0pp_receipt), "script_sha256": sha256_file(Path(__file__)),
        "rules": {"pos_cos_max": POS_COS_MAX, "hard_neg_cos_min": HARD_NEG_COS_MIN, "hard_neg_len_tol": HARD_NEG_LEN_TOL,
                  "surface_max": SURFACE_MAX, "nuisance_max": NUISANCE_MAX, "min_eval_classes": MIN_EVAL_CLASSES,
                  "cprime_len_tol_abs_log": CPRIME_LEN_TOL, "canonical_names": CANON},
        "a4": {"test_family_dropped": dropped}, "splits": splits, "consistency_with_g0pp_receipt": consistency,
        "length_quartile_edges_train": edges, "counts": counts,
        "g0_triple_prime": {"split": "val", "baselines": b, "condition": cond},
        "test_split_surface_baselines": "not computed (test is scored once, at X3R-1)",
        "verdict": "G0PPP_PASS" if cond["pass"] else "G0PPP_FAIL", "wall_s": round(time.time() - t0, 1),
    }
    report["receipt_sha256"] = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"verdict": report["verdict"], "condition": cond, "r1": {k: v["r1"] for k, v in b.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
