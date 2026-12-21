#!/usr/bin/env python3
"""E17 / JEPA-X3: gate G0'' of Amendment 2 (docs/E_JEPAX3_GOOD_VIEWS_PREREGISTRATION.md), on the X3-1 data. CPU only, numpy only.

G0'' = G0' (Amendment 1, recomputed here with scripts/jepax3_g0prime.py and compared with its receipt) AND the surface-baseline
condition S, computed on the VALIDATION split only, on the renderings left after A3/A4:
  baseline 1  L2-normalised TF-IDF of character 3- to 5-grams, cosine retrieval;
  baseline 2  multiset of gate names parsed from the text, L2-normalised counts, cosine retrieval;
  baseline 3  one-hot of (language, number of qubits, token-length quartile of the train split), cosine retrieval.
S: max(R@1 of 1, 2) <= 0.70 and R@1 of 3 <= 0.10. Retrieval and R@1 as in section 4.5 (per-class mean of per-query hits, then the
mean over classes). The thresholds and the data are never changed; the gate is computed once and its receipt refuses to be overwritten.

Choices the text leaves open (fixed here, before any run, and written into the receipt):
  * TF-IDF: scikit-learn's default weighting written in numpy: raw term counts, idf = ln((1+n)/(1+df)) + 1 fitted on the validation
    renderings, lower-casing, runs of whitespace collapsed to one space, L2 norm.
  * Ties: when several renderings share the top similarity (the nuisance baseline is made of ties), a query's hit is the fraction of
    the tied top set that belongs to its class (the expected hit under random tie-breaking), so the value never depends on file order.
    The value with the first-index tie-break is reported too (not used for the verdict).
  * Token-length bucket: edges are the 25/50/75 % percentiles of the train-split token lengths (A3 tokenizer), bucket = number of
    edges strictly below the length.
  * Gate names: OpenQASM = first word of each statement (parameters stripped) except OPENQASM/include/qreg/creg; Qiskit-Python =
    `<name>` of each `<var>.<name>(...)` line. Names are taken literally (no cross-language canonicalisation).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


SCHEMA = "hivemind.e17.x3_1.g0_double_prime.v1"
AMENDMENT = "Amendment 2 (2026-12-21)"
NGRAM_RANGE = (3, 5)
SURFACE_MAX = 0.70      # A6: max(R@1 baseline 1, baseline 2) <= 0.70
NUISANCE_MAX = 0.10     # A6: R@1 baseline 3 <= 0.10
TIE_TOL = 1e-9
QASM_SKIP = {"OPENQASM", "include", "qreg", "creg"}
_PY_CALL = re.compile(r"^\s*[A-Za-z_]\w*\.(\w+)\(")
_COL_BLOCK = 8192


def _g0prime():
    """scripts/jepax3_g0prime.py (needs stim and qiskit through X3-1); imported only when G0' is recomputed, not for --check."""
    import jepax3_g0prime  # noqa: PLC0415

    return jepax3_g0prime


# --------------------------------------------------------------------------- baselines
def parse_gate_names(lang: str, text: str) -> list[str]:
    if lang == "qasm":
        names = []
        for stmt in text.split(";"):
            words = stmt.split()
            if not words:
                continue
            name = re.split(r"[(\s]", words[0], maxsplit=1)[0]
            if name and name not in QASM_SKIP:
                names.append(name)
        return names
    return [m.group(1) for line in text.splitlines() if (m := _PY_CALL.match(line))]


def char_ngrams(text: str, lo: int = NGRAM_RANGE[0], hi: int = NGRAM_RANGE[1]) -> Counter:
    t = re.sub(r"\s\s+", " ", text.lower())
    return Counter(t[i:i + k] for k in range(lo, hi + 1) for i in range(len(t) - k + 1))


def tfidf_cosine(texts: list[str]) -> np.ndarray:
    """Cosine similarity matrix of L2-normalised char 3-5-gram TF-IDF vectors (idf fitted on `texts`)."""
    n = len(texts)
    counts = [char_ngrams(t) for t in texts]
    df: Counter = Counter()
    for c in counts:
        df.update(c.keys())
    idf = {term: np.log((1.0 + n) / (1.0 + d)) + 1.0 for term, d in df.items()}
    norm = np.sqrt(np.array([sum((v * idf[t]) ** 2 for t, v in c.items()) for c in counts]))
    shared = {t: i for i, t in enumerate(sorted(t for t, d in df.items() if d >= 2))}  # df = 1 terms never meet another document
    rows, cols, vals = [], [], []
    for r, c in enumerate(counts):
        for t, v in c.items():
            j = shared.get(t)
            if j is not None:
                rows.append(r), cols.append(j), vals.append(v * idf[t])
    rows, cols, vals = np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64), np.array(vals)
    gram = np.zeros((n, n))
    for lo in range(0, len(shared), _COL_BLOCK):
        m = (cols >= lo) & (cols < lo + _COL_BLOCK)
        block = np.zeros((n, min(_COL_BLOCK, len(shared) - lo)))
        block[rows[m], cols[m] - lo] = vals[m]
        gram += block @ block.T
    denom = np.maximum(np.outer(norm, norm), 1e-12)
    sim = gram / denom
    np.fill_diagonal(sim, 1.0)  # the dropped df = 1 terms only matter for the norm; self-similarity is 1 by definition
    return sim


def cosine_of_rows(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return x @ x.T


def gate_multiset_cosine(views: list[dict]) -> np.ndarray:
    names = [Counter(parse_gate_names(v["lang"], v["text"])) for v in views]
    vocab = {g: i for i, g in enumerate(sorted({g for c in names for g in c}))}
    x = np.zeros((len(views), max(1, len(vocab))))
    for r, c in enumerate(names):
        for g, k in c.items():
            x[r, vocab[g]] = k
    return cosine_of_rows(x)


def length_bucket(length: int, edges: list[float]) -> int:
    return int(sum(e < length for e in edges))


def nuisance_cosine(views: list[dict], lengths: list[int], edges: list[float]) -> np.ndarray:
    keys = [("lang", v["lang"]) for v in views] + [("n", v["n"]) for v in views] + [("len", length_bucket(n, edges)) for n in lengths]
    vocab = {k: i for i, k in enumerate(sorted(set(keys), key=str))}
    x = np.zeros((len(views), len(vocab)))
    for r, v in enumerate(views):
        for k in (("lang", v["lang"]), ("n", v["n"]), ("len", length_bucket(lengths[r], edges))):
            x[r, vocab[k]] = 1.0
    return cosine_of_rows(x)


# --------------------------------------------------------------------------- retrieval (section 4.5)
def r1(sim: np.ndarray, classes: list[str]) -> dict:
    """Each rendering queries all the others. Hit = same class. Per-class mean over queries, then the mean over classes."""
    s = sim.astype(np.float64).copy()
    np.fill_diagonal(s, -np.inf)
    lab = np.unique(np.asarray(classes), return_inverse=True)[1]
    same = lab[:, None] == lab[None, :]
    np.fill_diagonal(same, False)
    if not same.any(axis=1).all():
        raise ValueError("a class has a single rendering in this split")
    top = s.max(axis=1, keepdims=True)
    tied = s >= top - TIE_TOL
    hit = (tied & same).sum(axis=1) / tied.sum(axis=1)
    first = same[np.arange(len(s)), np.argmax(s, axis=1)].astype(float)  # first-index tie-break (reported only)

    def macro(h: np.ndarray) -> float:
        per: dict[str, list[float]] = defaultdict(list)
        for c, x in zip(classes, h):
            per[c].append(float(x))
        return float(np.mean([np.mean(v) for v in per.values()]))

    return {"r1": macro(hit), "r1_first_index_tiebreak": macro(first), "mean_tied_top_size": float(tied.sum(axis=1).mean())}


def surface_baselines(val: list[dict], val_lengths: list[int], edges: list[float]) -> dict:
    classes = [v["class_id"] for v in val]
    return {
        "tfidf_char_3_5": r1(tfidf_cosine([v["text"] for v in val]), classes),
        "gate_multiset": r1(gate_multiset_cosine(val), classes) | {
            "renderings_without_gates": sum(not parse_gate_names(v["lang"], v["text"]) for v in val)},
        "nuisance_only": r1(nuisance_cosine(val, val_lengths, edges), classes),
    }


def condition_s(b: dict) -> dict:
    s = max(b["tfidf_char_3_5"]["r1"], b["gate_multiset"]["r1"])
    out = {"max_surface_r1": s, "surface_max": SURFACE_MAX, "surface_ok": s <= SURFACE_MAX,
           "nuisance_r1": b["nuisance_only"]["r1"], "nuisance_max": NUISANCE_MAX, "nuisance_ok": b["nuisance_only"]["r1"] <= NUISANCE_MAX}
    out["pass"] = out["surface_ok"] and out["nuisance_ok"]
    return out


# --------------------------------------------------------------------------- data (A3, A4 as in jepax3_g0prime.py)
def a3_a4_filter(views: list[dict], lengths: list[int]) -> tuple[list[dict], list[int], list[str]]:
    g0 = _g0prime()
    keep = [(v, n) for v, n in zip(views, lengths) if n <= g0.MAX_TOKENS]
    per_class = Counter(v["class_id"] for v, _ in keep)
    keep = [(v, n) for v, n in keep if per_class[v["class_id"]] >= 2]
    dropped = sorted({v["family"] for v, _ in keep if v["split"] == "test" and v["family"] in g0.COLLISION_CORES})
    keep = [(v, n) for v, n in keep if not (v["split"] == "test" and v["family"] in g0.COLLISION_CORES)]
    return [v for v, _ in keep], [n for _, n in keep], dropped


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def evaluate(kept: list[dict], kept_lengths: list[int]) -> dict:
    """G0'' on filtered renderings: G0' on the train rendering graph, then S on validation."""
    groups: dict[str, list[str]] = defaultdict(list)
    for v in kept:
        if v["split"] == "train":
            groups[v["family"]].append(v["class_id"])
    train_len = [n for v, n in zip(kept, kept_lengths) if v["split"] == "train"]
    edges = [float(x) for x in np.percentile(train_len, [25, 50, 75])]
    val = [(v, n) for v, n in zip(kept, kept_lengths) if v["split"] == "val"]
    b = surface_baselines([v for v, _ in val], [n for _, n in val], edges)
    return {"g0_prime": _g0prime().g0_prime(groups), "length_quartile_edges_train": edges, "val_renderings": len(val),
            "val_classes": len({v["class_id"] for v, _ in val}), "baselines": b, "condition_s": condition_s(b)}


def check_receipt(path: Path, views: Path, tokenizer: Path) -> dict:
    """Receipt check for the X3-2 launcher: verdict G0_PP_PASS, self-hash intact, bound to these exact data and tokenizer."""
    if not path.exists():
        return {"pass": False, "reason": f"missing {path}"}
    r = json.loads(path.read_text())
    body = {k: v for k, v in r.items() if k != "receipt_sha256"}
    out = {"receipt": path.name, "verdict": r.get("verdict"), "schema_ok": r.get("schema") == SCHEMA,
           "receipt_hash_ok": r.get("receipt_sha256") == hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest(),
           "condition_s_pass": bool(r.get("condition_s", {}).get("pass")),
           "views_sha256_match": r.get("views_sha256") == sha256_file(views),
           "tokenizer_sha256_match": r.get("tokenizer_sha256") == sha256_file(tokenizer),
           "r1": {k: v.get("r1") for k, v in r.get("baselines", {}).items()}}
    out["pass"] = (out["verdict"] == "G0_PP_PASS" and out["schema_ok"] and out["receipt_hash_ok"] and out["condition_s_pass"]
                   and out["views_sha256_match"] and out["tokenizer_sha256_match"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="X3-1 output directory (views.jsonl)")
    ap.add_argument("--tokenizer", type=Path, required=True, help="Qwen2.5-Coder tokenizer.json")
    ap.add_argument("--report", type=Path, help="E_JEPAX3_GOODVIEWS_G0PP_<date>.json; never overwritten")
    ap.add_argument("--g0prime-receipt", type=Path, help="G0' receipt to cross-check the filter against")
    ap.add_argument("--check", type=Path, help="only verify this G0'' receipt (exit 0 = pass); recomputes nothing")
    a = ap.parse_args(argv)
    if a.check:
        res = check_receipt(a.check, a.data / "views.jsonl", a.tokenizer)
        print(json.dumps(res, sort_keys=True))
        return 0 if res["pass"] else 1
    if a.report is None or a.g0prime_receipt is None:
        ap.error("--report and --g0prime-receipt are required unless --check is given")
    if a.report.exists():
        print(f"refusing to overwrite {a.report}: G0'' is computed once", file=sys.stderr)
        return 4
    from tokenizers import Tokenizer  # noqa: PLC0415

    tok = Tokenizer.from_file(str(a.tokenizer))
    views = [json.loads(line) for line in (a.data / "views.jsonl").open()]
    lengths = [len(e.ids) for e in tok.encode_batch([v["text"] for v in views], add_special_tokens=False)]
    kept, kept_len, dropped = a3_a4_filter(views, lengths)
    res = evaluate(kept, kept_len)
    splits = {s: {"renderings_after": sum(v["split"] == s for v in kept), "classes_after": len({v["class_id"] for v in kept if v["split"] == s})}
              for s in ("train", "val", "test")}
    g0p = json.loads(a.g0prime_receipt.read_text())
    consistency = {
        "views_sha256_match": g0p.get("views_sha256") == sha256_file(a.data / "views.jsonl"),
        "tokenizer_sha256_match": g0p.get("tokenizer_sha256") == sha256_file(a.tokenizer),
        "split_counts_match": all(g0p["splits"][s][k] == splits[s][k] for s in splits for k in splits[s])
                              and g0p["a4"]["test_family_dropped"] == dropped,
        "g0_prime_delta_match": abs(g0p["g0_prime"]["delta_prime"] - res["g0_prime"]["delta_prime"]) < 1e-9,
        "g0_prime_receipt_verdict": g0p.get("verdict")}
    consistency["ok"] = (consistency["g0_prime_receipt_verdict"] == "G0_PRIME_PASS"
                         and all(v for k, v in consistency.items() if k.endswith("_match")))
    eval_ok = min(splits["val"]["classes_after"], splits["test"]["classes_after"]) >= _g0prime().MIN_EVAL_CLASSES
    passed = res["g0_prime"]["gate"]["pass"] and res["condition_s"]["pass"] and eval_ok and consistency["ok"]
    report = {
        "schema": SCHEMA, "amendment": AMENDMENT, "computed": time.strftime("%FT%TZ", time.gmtime()),
        "views_sha256": sha256_file(a.data / "views.jsonl"), "tokenizer_sha256": sha256_file(a.tokenizer),
        "g0prime_receipt_sha256": sha256_file(a.g0prime_receipt), "split_used_for_surface_baselines": "val",
        "a4": {"test_family_dropped": dropped}, "splits": splits, "eval_classes_ok": eval_ok,
        "consistency_with_g0_prime_receipt": consistency,
        "choices": {"tfidf": "raw counts, smooth idf fitted on val, lower-case, whitespace collapsed, L2",
                    "ties": "expected hit under random tie-breaking among the tied top set",
                    "length_buckets": "train-split 25/50/75 % percentiles, bucket = number of edges strictly below"},
        **res, "verdict": "G0_PP_PASS" if passed else "NOT_RUN",
    }
    report["receipt_sha256"] = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"verdict": report["verdict"], "condition_s": res["condition_s"],
                      "r1": {k: v["r1"] for k, v in res["baselines"].items()}, "g0_prime_pass": res["g0_prime"]["gate"]["pass"],
                      "consistency_ok": consistency["ok"], "eval_classes_ok": eval_ok}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
