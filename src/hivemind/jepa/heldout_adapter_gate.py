# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Held-out honest-AUROC gate and adapter registry for JEPA-X^2 near-miss DPO adapters.

Three guards, each added after the Wave-2B run of 20 Dec 2026:

* **Prompts**: task prompts are filled from the task banks by ``task_id``; an empty prompt is refused.
* **Held-out evaluation**: adapter vs base (adapter disabled) on cluster-disjoint candidates, with a paired
  cluster-bootstrap CI from :mod:`hivemind.jepa.honest_auroc`, a length-only control and a length-matched subset.
* **Registry**: an adapter is promotable only with a ``MET`` receipt whose file hashes still match.

Torch-free at import time; torch is imported only inside :func:`completion_mean_logp`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Callable, Iterable, Mapping, Sequence

from hivemind.jepa.honest_auroc import (
    DEFAULT_MAX_JACCARD,
    DEFAULT_MIN_PAIRS,
    DEFAULT_MIN_PER_CLASS,
    exact_auroc,
    filter_near_duplicates,
    paired_delta_auroc_ci,
    seal_receipt,
)

#: Minimum held-out task clusters holding both classes. Same number as the trainer's ``--min-val-clusters`` and the
#: preregistration's ">= 12 validation tasks" rule. With C clusters a cluster bootstrap has only C(2C-1, C)
#: distinct resamples (3 for C=2, 10 for C=3), so a percentile CI on 2-3 clusters means nothing.
MIN_CLUSTERS = 12
LENGTH_MATCH_TOLERANCE = 0.10
EVAL_SCHEMA = "hivemind.jepa_x2.heldout_adapter_eval/1"
REGISTRY_SCHEMA = "hivemind.jepa_x2.adapter_registry/1"
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")
VERDICTS = ("MET", "NOT_MET", "INCONCLUSIVE", "UNEVALUATED")

#: (scripts module, attribute) pairs holding the task prompts of each domain.
TASK_BANKS: dict[str, tuple[tuple[str, str], ...]] = {
    "rust_verus": (("rust_verus_oracle_verifier", "VERUS_BENCHMARK_TASKS"), ("rust_verus_b2_task_bank", "VERUS_B2_TASKS")),
    "bio": (("biolm_oracle_verifier", "BIO_BENCHMARK_TASKS"), ("biolm_b2_task_bank", "BIO_B2_TASKS")),
    "quantum": (("quantumlm_oracle_verifier", "QUANTUM_BENCHMARK_TASKS"), ("quantum_b2_task_bank", "QUANTUM_B2_TASKS")),
}

#: scorer(prompt, code) -> (adapter_score, base_score); higher means "more likely valid".
Scorer = Callable[[str, str], "tuple[float, float]"]


class EmptyPromptError(ValueError):
    """A candidate or pair has no task prompt."""


class AdapterNotPromotable(RuntimeError):
    """The registry does not allow this adapter to be loaded."""


# --------------------------------------------------------------------------------------------------- prompts


def load_task_prompts(domain: str) -> dict[str, str]:
    """``task_id -> prompt`` from the domain's task banks (empty for domains without a bank)."""
    import importlib

    scripts = str(Path(__file__).resolve().parents[3] / "scripts")
    if scripts not in sys.path:
        sys.path.append(scripts)
    out: dict[str, str] = {}
    for module, attr in TASK_BANKS.get(domain, ()):
        for task in getattr(importlib.import_module(module), attr):
            out[task.task_id] = task.prompt
    return out


def fill_prompts(rows: Sequence[Mapping[str, Any]], prompts: Mapping[str, str]) -> list[dict[str, Any]]:
    """Copy of ``rows`` with every prompt filled by ``task_id``/``cluster``; raises if any stays empty."""
    out: list[dict[str, Any]] = []
    missing: set[str] = set()
    for row in rows:
        new = dict(row)
        key = str(new.get("task_id") or new.get("cluster") or "").strip()
        if not str(new.get("prompt") or "").strip():
            new["prompt"] = prompts.get(key, "")
        if not str(new["prompt"]).strip():
            missing.add(key or "<no task_id>")
        out.append(new)
    if missing:
        raise EmptyPromptError(f"empty prompt for {len(missing)} task(s), e.g. {sorted(missing)[:5]}")
    return out


# --------------------------------------------------------------------------------------------------- items


def heldout_items(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Unique ``(cluster, code)`` labelled items from preference pairs or oracle-labelled candidate rows.

    Pairs reuse the same code many times, so AUROC is computed on unique candidates, never on pair copies.
    """
    seen: dict[tuple[str, str], dict[str, Any]] = {}

    def add(cluster: str, prompt: str, code: str, label: int) -> None:
        if not code.strip():
            return
        item = seen.setdefault((cluster, code), {"cluster": cluster, "prompt": prompt, "code": code, "label": label})
        if item["label"] != label:
            raise ValueError(f"conflicting labels for one candidate of cluster {cluster!r}")

    for row in rows:
        cluster = str(row.get("cluster") or row.get("task_id") or "").strip()
        if not cluster:
            raise ValueError("held-out row without cluster/task_id")
        prompt = str(row.get("prompt") or "")
        if "chosen_code" in row:
            add(cluster, prompt, str(row["chosen_code"]), 1)
            add(cluster, prompt, str(row["rejected_code"]), 0)
        else:
            if "label" not in row and "passed" not in row:
                raise ValueError(f"held-out row of cluster {cluster!r} has no oracle label")
            label = int(row["label"]) == 1 if "label" in row else bool(row["passed"])
            add(cluster, prompt, str(row.get("code") or row.get("body") or ""), int(label))
    return [seen[k] for k in sorted(seen)]


def _mixed_clusters(items: Sequence[Mapping[str, Any]]) -> set[str]:
    return {i["cluster"] for i in items if i["label"] == 1} & {i["cluster"] for i in items if i["label"] == 0}


def length_matched_subset(items: Sequence[Mapping[str, Any]], tolerance: float = LENGTH_MATCH_TOLERANCE) -> list[int]:
    """Indices of a greedy 1:1 within-cluster pos/neg matching with relative character-length gap <= tolerance."""
    out: list[int] = []
    for cluster in sorted({i["cluster"] for i in items}):
        pos = [k for k, i in enumerate(items) if i["cluster"] == cluster and i["label"] == 1]
        free = [k for k, i in enumerate(items) if i["cluster"] == cluster and i["label"] == 0]
        for p in sorted(pos, key=lambda k: len(items[k]["code"])):
            if not free:
                break
            lp = len(items[p]["code"])
            n = min(free, key=lambda k: abs(len(items[k]["code"]) - lp))
            if abs(len(items[n]["code"]) - lp) <= tolerance * max(lp, len(items[n]["code"])):
                out += [p, n]
                free.remove(n)
    return sorted(out)


def _paired(items: Sequence[Mapping[str, Any]], base: Sequence[float], treat: Sequence[float], n_boot: int) -> dict[str, Any]:
    pos = [k for k, i in enumerate(items) if i["label"] == 1]
    neg = [k for k, i in enumerate(items) if i["label"] == 0]
    return paired_delta_auroc_ci(
        [base[k] for k in pos], [base[k] for k in neg], [treat[k] for k in pos], [treat[k] for k in neg],
        pos_clusters=[items[k]["cluster"] for k in pos], neg_clusters=[items[k]["cluster"] for k in neg],
        n_boot=n_boot, min_clusters_power=MIN_CLUSTERS,
    )


# --------------------------------------------------------------------------------------------------- verdict


def size_shortfalls(n_pos: int, n_neg: int, n_clusters: int) -> list[str]:
    out = []
    if n_clusters < MIN_CLUSTERS:
        out.append(f"clusters with both classes {n_clusters} < {MIN_CLUSTERS}")
    if n_pos + n_neg < DEFAULT_MIN_PAIRS:
        out.append(f"N={n_pos + n_neg} < {DEFAULT_MIN_PAIRS}")
    if min(n_pos, n_neg) < DEFAULT_MIN_PER_CLASS:
        out.append(f"per-class N {n_pos}/{n_neg} below {DEFAULT_MIN_PER_CLASS}")
    return out


def decide_verdict(report: Mapping[str, Any]) -> tuple[str, list[str]]:
    """``MET`` needs: enough data, delta CI_lo > 0 over base AND over length-only, and length-matched delta > 0."""
    short = size_shortfalls(report["n_pos"], report["n_neg"], report["n_clusters"])
    if short:
        return "INCONCLUSIVE", short
    matched = report["length_matched"].get("delta")
    if matched is None:
        return "INCONCLUSIVE", ["no length-matched subset with both classes"]
    failed = []
    if not report["delta_vs_base"]["ci_low"] > 0.0:
        failed.append("delta CI lower bound vs base <= 0")
    if not report["delta_vs_length"]["ci_low"] > 0.0:
        failed.append("delta CI lower bound vs length-only baseline <= 0")
    if not matched["delta_auroc"] > 0.0:
        failed.append("no gain over base on the length-matched subset")
    return ("NOT_MET", failed) if failed else ("MET", [])


def evaluate_heldout(
    rows: Iterable[Mapping[str, Any]],
    scorer: Scorer,
    *,
    train_pairs: Sequence[Mapping[str, Any]],
    n_boot: int = 10_000,
    max_jaccard: float = DEFAULT_MAX_JACCARD,
) -> dict[str, Any]:
    """Score ``rows`` with ``scorer`` and return the unsealed evaluation report.

    Raises on any empty prompt and on any cluster shared with ``train_pairs``.
    """
    items = heldout_items(rows)
    if any(not i["prompt"].strip() for i in items):
        raise EmptyPromptError("held-out candidate with an empty prompt")
    overlap = {i["cluster"] for i in items} & {str(p["cluster"]) for p in train_pairs}
    if overlap:
        raise ValueError(f"held-out clusters overlap training clusters: {sorted(overlap)[:5]}")
    train_codes = sorted({str(p[k]) for p in train_pairs for k in ("chosen_code", "rejected_code")})
    items, dropped = filter_near_duplicates(items, train_codes, text_keys=("code",), max_jaccard=max_jaccard)
    n_pos = sum(i["label"] for i in items)
    n_neg = len(items) - n_pos
    report: dict[str, Any] = {
        "schema": EVAL_SCHEMA,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_clusters": len(_mixed_clusters(items)),
        "clusters": sorted({i["cluster"] for i in items}),
        "dropped_near_duplicates_of_train": dropped,
        "floors": {"clusters": MIN_CLUSTERS, "n": DEFAULT_MIN_PAIRS, "per_class": DEFAULT_MIN_PER_CLASS},
        "items_sha256": hashlib.sha256(
            json.dumps([[i["cluster"], i["prompt"], i["code"], i["label"]] for i in items]).encode()
        ).hexdigest(),
    }
    if not n_pos or not n_neg:
        report.update(verdict="INCONCLUSIVE", reasons=["only one class in the held-out set"], promotable=False)
        return report

    scores = [scorer(i["prompt"], i["code"]) for i in items]
    adapter = [float(s[0]) for s in scores]
    base = [float(s[1]) for s in scores]
    lengths = [float(len(i["code"])) for i in items]
    pos_len = [x for x, i in zip(lengths, items) if i["label"] == 1]
    neg_len = [x for x, i in zip(lengths, items) if i["label"] == 0]
    # Orient the length-only control at its better direction on this set, so it is as hard to beat as possible.
    sign = 1.0 if exact_auroc(pos_len, neg_len) >= 0.5 else -1.0
    length_scores = [sign * x for x in lengths]

    report["delta_vs_base"] = _paired(items, base, adapter, n_boot)
    report["delta_vs_length"] = _paired(items, length_scores, adapter, n_boot)
    report["length_only"] = {
        "auroc": report["delta_vs_length"]["baseline_auroc"],
        "direction": "longer_is_valid" if sign > 0 else "shorter_is_valid",
    }
    idx = length_matched_subset(items)
    sub = [items[k] for k in idx]
    matched: dict[str, Any] = {"n": len(sub), "clusters": len(_mixed_clusters(sub)), "tolerance": LENGTH_MATCH_TOLERANCE}
    if sub:  # matching is 1:1, so a non-empty subset has both classes
        matched["delta"] = _paired(sub, [base[k] for k in idx], [adapter[k] for k in idx], n_boot)
    report["length_matched"] = matched
    report["verdict"], report["reasons"] = decide_verdict(report)
    report["promotable"] = report["verdict"] == "MET"
    return report


# --------------------------------------------------------------------------------------------------- scoring


def completion_mean_logp(model: Any, tokenizer: Any, prompt: str, completion: str, *, max_len: int,
                         refuse_truncation: bool = False) -> Any:
    """Mean per-token log-probability of ``completion`` given ``prompt`` (shared by training and evaluation)."""
    import torch.nn.functional as F

    if refuse_truncation:
        n_tokens = len(tokenizer(prompt + completion)["input_ids"])
        if n_tokens > max_len:
            raise ValueError(f"candidate needs {n_tokens} tokens > max_len={max_len}; raise --max-len")
    full = tokenizer(prompt + completion, return_tensors="pt", truncation=True, max_length=max_len).to(model.device)
    p_ids = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_len)["input_ids"]
    p_len = min(int(p_ids.shape[1]), int(full["input_ids"].shape[1]) - 1)
    logits = model(**full).logits[:, :-1, :].float()
    targets = full["input_ids"][:, 1:]
    tok_lp = -F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none")
    return tok_lp[max(p_len - 1, 0):].mean().unsqueeze(0)


def make_peft_scorer(model: Any, tokenizer: Any, *, max_len: int) -> Scorer:
    """Scorer for a PEFT model: adapter on, then the same weights with the adapter disabled (the base model)."""
    import torch

    model.train(False)  # dropout off

    def score(prompt: str, code: str) -> tuple[float, float]:
        with torch.no_grad():
            adapter = completion_mean_logp(model, tokenizer, prompt, code, max_len=max_len, refuse_truncation=True)
            with model.disable_adapter():
                base = completion_mean_logp(model, tokenizer, prompt, code, max_len=max_len, refuse_truncation=True)
        return float(adapter.item()), float(base.item())

    return score


# --------------------------------------------------------------------------------------------------- registry


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def adapter_hashes(adapter_dir: Path) -> dict[str, str]:
    missing = [n for n in ADAPTER_FILES if not (Path(adapter_dir) / n).is_file()]
    if missing:
        raise FileNotFoundError(f"adapter directory {adapter_dir} lacks {missing}")
    return {n: file_sha256(Path(adapter_dir) / n) for n in ADAPTER_FILES}


def write_eval_receipt(path: Path, report: Mapping[str, Any], *, adapter_dir: Path, base_model: str,
                       domain: str) -> dict[str, Any]:
    receipt = seal_receipt({
        **report,
        "domain": domain,
        "base_model": base_model,
        "adapter_dir": str(Path(adapter_dir).resolve()),
        "adapter_sha256": adapter_hashes(adapter_dir),
        "written_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    })
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def _read_registry(path: Path) -> dict[str, Any]:
    if not Path(path).is_file():
        return {"schema": REGISTRY_SCHEMA, "adapters": {}}
    reg = json.loads(Path(path).read_text(encoding="utf-8"))
    if reg.get("schema") != REGISTRY_SCHEMA:
        raise ValueError(f"not an adapter registry: {path}")
    return reg


def register_adapter(registry_path: Path, *, adapter_dir: Path, base_model: str,
                     receipt_path: Path | None = None) -> dict[str, Any]:
    """Record an adapter. The verdict is read from the receipt, never passed in by the caller."""
    hashes = adapter_hashes(adapter_dir)
    entry: dict[str, Any] = {
        "path": str(Path(adapter_dir).resolve()),
        "adapter_sha256": hashes,
        "base_model": base_model,
        "receipt": None,
        "receipt_file_sha256": None,
        "verdict": "UNEVALUATED",
    }
    if receipt_path is not None:
        receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
        if receipt.get("adapter_sha256") != hashes or receipt.get("base_model") != base_model:
            raise ValueError("receipt was not produced for these adapter files and this base model")
        if receipt.get("verdict") not in VERDICTS:
            raise ValueError(f"receipt has no usable verdict: {receipt.get('verdict')!r}")
        entry.update(receipt=str(Path(receipt_path).resolve()), receipt_file_sha256=file_sha256(receipt_path),
                     verdict=receipt["verdict"])
    entry["promotable"] = entry["verdict"] == "MET"
    reg = _read_registry(registry_path)
    reg["adapters"][entry["path"]] = entry
    target = Path(registry_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(reg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(target)
    return entry


def load_promotable_adapter(registry_path: Path, adapter_dir: Path) -> dict[str, Any]:
    """Return the registry entry of a promotable adapter; raise :class:`AdapterNotPromotable` otherwise."""
    key = str(Path(adapter_dir).resolve())
    entry = _read_registry(registry_path)["adapters"].get(key)
    if entry is None:
        raise AdapterNotPromotable(f"not registered: {key}")
    if entry.get("verdict") != "MET" or entry.get("promotable") is not True:
        raise AdapterNotPromotable(f"verdict {entry.get('verdict')!r} is not promotable: {key}")
    try:
        if adapter_hashes(Path(key)) != entry["adapter_sha256"]:
            raise AdapterNotPromotable(f"adapter files changed since evaluation: {key}")
        receipt_path = Path(entry["receipt"])
        if file_sha256(receipt_path) != entry["receipt_file_sha256"]:
            raise AdapterNotPromotable(f"receipt changed since registration: {receipt_path}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        ok = (
            receipt["adapter_sha256"] == entry["adapter_sha256"]
            and receipt["base_model"] == entry["base_model"]
            and seal_receipt(receipt)["receipt_sha256"] == receipt["receipt_sha256"]
            and decide_verdict(receipt)[0] == "MET"
        )
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise AdapterNotPromotable(f"cannot verify {key}: {exc}") from exc
    if not ok:
        raise AdapterNotPromotable(f"receipt does not support a MET verdict: {key}")
    return entry
