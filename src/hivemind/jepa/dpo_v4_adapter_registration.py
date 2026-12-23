# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Register JEPA-X^2 DPO v4 adapters, but only when every receipt and hash checks out.

This wraps :func:`hivemind.jepa.heldout_adapter_gate.register_adapter` with the checks that the plain function
does not make:

* it refuses to write to an existing registry file, so it never merges into or overwrites one;
* it requires a held-out receipt (no ``UNEVALUATED`` entries);
* it re-seals the held-out receipt, the seed receipt and the run's ``final.json``, and needs all three seals to hold;
* it needs ``final.json`` to say ``MET`` and to name the exact held-out and seed receipt hashes of each seed;
* it needs the live adapter files to have the hashes the seed receipt recorded;
* after writing, it reads the entry back through :func:`load_promotable_adapter`.

The held-out receipt is loaded only to re-compute its seal and verdict. Its per-item scores are never used here,
and nothing is calibrated from them.

The serving seed is chosen by **inner validation only** (``final.json`` → ``inner_val_non_gating``), never by
held-out AUROC.

CPU only. No torch, no model, no GPU.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from hivemind.jepa.heldout_adapter_gate import (
    AdapterNotPromotable,
    adapter_hashes,
    decide_verdict,
    load_promotable_adapter,
    register_adapter,
)
from hivemind.jepa.honest_auroc import seal_receipt

FINAL_SCHEMA = "hivemind.jepa_x2.dpo_v4_final/1"
SEED_SCHEMA = "hivemind.jepa_x2.dpo_v4_seed_receipt/1"
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"


class RegistrationRefused(RuntimeError):
    """A receipt, a seal or a hash does not verify; nothing was written."""


def _load(path: Path) -> dict[str, Any]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RegistrationRefused(f"cannot read {path}: {exc}") from exc


def _sealed(receipt: Mapping[str, Any], what: str) -> None:
    if "receipt_sha256" not in receipt:
        raise RegistrationRefused(f"{what} is not sealed")
    if seal_receipt(receipt)["receipt_sha256"] != receipt["receipt_sha256"]:
        raise RegistrationRefused(f"{what}: seal does not match its content (tampered or edited)")


def verify_seed(run_dir: Path, seed_k: int, *, base_model: str = DEFAULT_BASE_MODEL) -> dict[str, Any]:
    """Check one seed of a DPO v4 run directory; return the paths to register. Raises :class:`RegistrationRefused`."""
    run_dir = Path(run_dir)
    key = f"seed{int(seed_k)}"
    final = _load(run_dir / "final.json")
    _sealed(final, "final.json")
    if final.get("schema") != FINAL_SCHEMA:
        raise RegistrationRefused(f"final.json schema {final.get('schema')!r} is not {FINAL_SCHEMA!r}")
    if final.get("dry_run") is not False:
        raise RegistrationRefused("final.json is a dry run")
    if final.get("verdict") != "MET":
        raise RegistrationRefused(f"final.json verdict is {final.get('verdict')!r}, not MET")

    seed_path = run_dir / key / "seed_receipt.json"
    heldout_path = run_dir / "heldout" / f"{key}_heldout_receipt.json"
    seed = _load(seed_path)
    heldout = _load(heldout_path)
    _sealed(seed, f"{key} seed receipt")
    _sealed(heldout, f"{key} held-out receipt")
    if seed.get("schema") != SEED_SCHEMA or seed.get("status") != "DONE" or seed.get("dry_run") is not False:
        raise RegistrationRefused(f"{key} seed receipt is not a finished real run")
    if final.get("seed_receipts", {}).get(key) != seed["receipt_sha256"]:
        raise RegistrationRefused(f"final.json does not name this {key} seed receipt")
    if final.get("heldout_receipts", {}).get(key) != heldout["receipt_sha256"]:
        raise RegistrationRefused(f"final.json does not name this {key} held-out receipt")
    if heldout.get("verdict") != "MET" or decide_verdict(heldout)[0] != "MET":
        raise RegistrationRefused(f"{key} held-out receipt does not support MET")
    if heldout.get("base_model") != base_model:
        raise RegistrationRefused(f"{key} held-out base model {heldout.get('base_model')!r} != {base_model!r}")
    if heldout.get("domain") != final.get("domain") or seed.get("domain") != final.get("domain"):
        raise RegistrationRefused(f"{key}: domain differs between receipts")

    adapter_dir = Path(seed["adapter_dir"])
    if Path(heldout.get("adapter_dir", "")) != adapter_dir:
        raise RegistrationRefused(f"{key}: seed and held-out receipts name different adapter directories")
    try:
        live = adapter_hashes(adapter_dir)
    except FileNotFoundError as exc:
        raise RegistrationRefused(str(exc)) from exc
    if live != seed.get("adapter_sha256") or live != heldout.get("adapter_sha256"):
        raise RegistrationRefused(f"{key}: adapter files changed since the receipts were written")
    return {
        "seed": key,
        "domain": final["domain"],
        "adapter_dir": str(adapter_dir),
        "heldout_receipt": str(heldout_path),
        "heldout_receipt_sha256": heldout["receipt_sha256"],
        "seed_receipt_sha256": seed["receipt_sha256"],
        "final_receipt_sha256": final["receipt_sha256"],
        "adapter_sha256": live,
    }


def choose_serving_seed(final: Mapping[str, Any]) -> str:
    """Seed to serve: highest inner-validation ``selected_auroc``; ties go to the lowest seed number.

    Rule fixed before any serving measurement. Held-out numbers are deliberately not read here.
    """
    inner = final.get("inner_val_non_gating") or {}
    ranked = []
    for key, row in inner.items():
        auroc = row.get("selected_auroc")
        if isinstance(auroc, (int, float)):
            ranked.append((-float(auroc), int(str(key).removeprefix("seed")), key))
    if not ranked:
        raise RegistrationRefused("final.json has no inner-validation scores to choose a serving seed")
    return sorted(ranked)[0][2]


def register_dpo_v4_run(run_dir: Path, registry_path: Path, *, base_model: str = DEFAULT_BASE_MODEL,
                        seeds: tuple[int, ...] = (1, 2, 3)) -> dict[str, Any]:
    """Verify every seed, then write a **new** registry file with one entry per seed and read each back.

    Raises :class:`RegistrationRefused` (nothing written) if the registry file exists or any check fails.
    """
    registry_path = Path(registry_path)
    if registry_path.exists():
        raise RegistrationRefused(f"registry file already exists, refusing to modify it: {registry_path}")
    checked = [verify_seed(run_dir, k, base_model=base_model) for k in seeds]  # all checks before any write
    entries = {}
    try:
        for c in checked:
            register_adapter(registry_path, adapter_dir=Path(c["adapter_dir"]), base_model=base_model,
                             receipt_path=Path(c["heldout_receipt"]))
            entries[c["seed"]] = {**c, "registry_entry": load_promotable_adapter(registry_path, Path(c["adapter_dir"]))}
    except (AdapterNotPromotable, ValueError) as exc:
        registry_path.unlink(missing_ok=True)
        raise RegistrationRefused(f"registry read-back failed: {exc}") from exc
    final = _load(Path(run_dir) / "final.json")
    return {
        "registry": str(registry_path),
        "domain": final["domain"],
        "final_receipt_sha256": final["receipt_sha256"],
        "serving_seed": choose_serving_seed(final),
        "serving_seed_rule": "highest inner-validation selected_auroc (ties: lowest seed); held-out not used",
        "seeds": entries,
    }
