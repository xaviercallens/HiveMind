# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Resumable training checkpoints: atomic save and load of the trainable state, optimizer, RNG and history.

Used by the JEPA-X^2 DPO trainers so that a crash or a power loss costs at most ``every`` steps, not the whole run.
Writes go to a temporary file in the same directory and are moved into place with ``os.replace``, so a reader never sees a
half-written checkpoint. ``load_resume`` returns ``None`` for a missing or unreadable file (the run then starts fresh and
says so), and it refuses a checkpoint whose recorded run fingerprint differs from the current one (a different domain,
checkpoint or hyper-parameter set must never resume into another run).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from pathlib import Path
from typing import Any

SCHEMA = "hivemind.jepa_x2.resume_checkpoint/1"


def run_fingerprint(**params: Any) -> str:
    """Stable fingerprint of the settings that define a run (domain, start checkpoint, lr, beta, seed, data hash, ...)."""
    blob = json.dumps(params, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def should_checkpoint(step: int, every: int, total: int) -> bool:
    """True at every ``every``-th step and at the last step. ``every <= 0`` disables periodic checkpoints."""
    if every <= 0:
        return step == total
    return step % every == 0 or step == total


def save_resume(path: Path, *, step: int, fingerprint: str, trainable: dict[str, Any], optimizer: Any | None,
                rng: random.Random | None, history: list[dict[str, Any]], extra: dict[str, Any] | None = None) -> None:
    """Atomically write a resumable checkpoint. ``trainable`` is any torch state dict (tensors are saved as they are)."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": SCHEMA,
        "step": int(step),
        "fingerprint": fingerprint,
        "trainable": trainable,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "rng_state": rng.getstate() if rng is not None else None,
        "history": history,
        "extra": extra or {},
    }
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load_resume(path: Path, *, fingerprint: str) -> dict[str, Any] | None:
    """Return the checkpoint payload, or ``None`` if there is no usable checkpoint for this exact run.

    Raises ``ValueError`` when a checkpoint exists for a different run: that is a configuration error, not a crash to hide.
    """
    import torch

    if not path.is_file():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001 - a corrupt file is reported and ignored, the run starts fresh
        return None
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        return None
    if payload.get("fingerprint") != fingerprint:
        raise ValueError(f"{path} belongs to another run (fingerprint mismatch); refusing to resume into it")
    return payload


def restore_rng(rng: random.Random, state: Any) -> None:
    """Restore a ``random.Random`` state saved as a nested list."""
    if state is not None:
        rng.setstate(tuple(tuple(x) if isinstance(x, list) else x for x in state))
