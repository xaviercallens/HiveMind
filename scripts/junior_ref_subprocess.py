# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Call a task's frozen reference function in a separate Python process (``sys.executable -I``, no shell, a timeout).

The junior first-test task modules cross-check their reference code against libraries (numpy, scipy, Qiskit, Stim,
QuTiP, the read-only QC source repo). The reference code is never run inside the calling process: every call writes the
code plus a short trailer to a temporary ``.py`` file, runs it in a child interpreter, sends the arguments as tagged
JSON on stdin and reads the tagged JSON result on stdout.

The codec is lossless for what the checks pass and return: None, bool, int, float (NaN and infinities included), str,
complex, list, tuple, dict (any key type, order kept), set, Fraction, numpy scalars and numpy arrays (dtype and shape
kept). Anything else raises ``TypeError``, so a check can never silently compare a lossy copy. An exception raised by
the reference function is raised again in the caller with the same built-in type.
"""

from __future__ import annotations

from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

HERE = Path(__file__).resolve().parent
MARK = "JUNIOR-REF-RESULT "
DEFAULT_TIMEOUT_S = 120.0
#: exceptions raised again in the caller with their own type; any other one becomes RuntimeError("Type: message")
RERAISED = {e.__name__: e for e in (ArithmeticError, AssertionError, IndexError, KeyError, LookupError, OverflowError,
                                    TypeError, ValueError, ZeroDivisionError)}

_TRAILER = """

# ---- appended by junior_ref_subprocess: answer one call read from stdin ----
import sys as _junior_ref_sys
_junior_ref_sys.path.insert(0, {here!r})
import junior_ref_subprocess as _junior_ref
_junior_ref.serve_one(globals())
"""


def encode(obj: Any) -> Any:
    """Python / numpy value -> JSON-safe tagged structure (exact)."""
    if obj is None or type(obj) in (bool, int, float, str):
        return obj
    if type(obj) is complex:
        return {"__complex": [obj.real, obj.imag]}
    if type(obj) is list:
        return [encode(x) for x in obj]
    if type(obj) is tuple:
        return {"__tuple": [encode(x) for x in obj]}
    if type(obj) is dict:
        return {"__dict": [[encode(k), encode(v)] for k, v in obj.items()]}
    if type(obj) in (set, frozenset):
        return {"__set": [encode(x) for x in obj], "frozen": type(obj) is frozenset}
    if type(obj) is Fraction:
        return {"__fraction": [obj.numerator, obj.denominator]}
    np = sys.modules.get("numpy")
    if np is not None:
        if isinstance(obj, np.ndarray):
            if obj.dtype == object:
                raise TypeError("object-dtype numpy array cannot be sent to the reference subprocess")
            return {"__ndarray": {"dtype": obj.dtype.str, "shape": list(obj.shape), "data": encode(obj.ravel().tolist())}}
        if isinstance(obj, np.generic):
            return {"__npscalar": {"dtype": obj.dtype.str, "value": encode(obj.item())}}
    raise TypeError(f"value of type {type(obj).__name__} cannot be sent to the reference subprocess")


def decode(obj: Any) -> Any:
    """Inverse of :func:`encode`."""
    if isinstance(obj, list):
        return [decode(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    if "__complex" in obj:
        re_, im_ = obj["__complex"]
        return complex(re_, im_)
    if "__tuple" in obj:
        return tuple(decode(x) for x in obj["__tuple"])
    if "__dict" in obj:
        return {decode(k): decode(v) for k, v in obj["__dict"]}
    if "__set" in obj:
        items = [decode(x) for x in obj["__set"]]
        return frozenset(items) if obj.get("frozen") else set(items)
    if "__fraction" in obj:
        return Fraction(*obj["__fraction"])
    if "__ndarray" in obj:
        import numpy as np

        spec = obj["__ndarray"]
        return np.array(decode(spec["data"]), dtype=np.dtype(spec["dtype"])).reshape(spec["shape"])
    if "__npscalar" in obj:
        import numpy as np

        spec = obj["__npscalar"]
        return np.dtype(spec["dtype"]).type(decode(spec["value"]))
    raise ValueError(f"unknown tag in {sorted(obj)}")


def serve_one(namespace: dict) -> None:
    """Child side: read {"name", "args", "kwargs"} from stdin, call namespace[name], print the result line."""
    req = json.loads(sys.stdin.read())
    try:
        res = {"ok": encode(namespace[req["name"]](*decode(req["args"]), **decode(req["kwargs"])))}
    except Exception as exc:  # noqa: BLE001  reported to the caller and raised again there
        res = {"error": {"type": type(exc).__name__, "message": str(exc)}}
    sys.stdout.write("\n" + MARK + json.dumps(res) + "\n")
    sys.stdout.flush()


class RefFunction:
    """A callable standing for ``name`` defined by ``code``; each call runs in its own ``sys.executable -I`` process."""

    def __init__(self, code: str, name: str, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self.code, self.name, self.timeout_s = code, name, float(timeout_s)

    def __repr__(self) -> str:
        return f"RefFunction({self.name!r})"

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        payload = json.dumps({"name": self.name, "args": encode(list(args)), "kwargs": encode(dict(kwargs))})
        with tempfile.TemporaryDirectory(prefix="junior_ref_") as tmp:
            path = Path(tmp) / "reference_call.py"
            path.write_text(self.code + _TRAILER.format(here=str(HERE)), encoding="utf-8")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
            env.pop("PYTHONPATH", None)
            proc = subprocess.run([sys.executable, "-I", str(path)], input=payload, capture_output=True, text=True,
                                  timeout=self.timeout_s, cwd=tmp, env=env, check=False)
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith(MARK)]
        if proc.returncode != 0 or not lines:
            raise RuntimeError(f"reference subprocess for {self.name} failed (rc {proc.returncode}): {proc.stderr[-800:]}")
        res = json.loads(lines[-1][len(MARK):])
        if "error" in res:
            err = res["error"]
            if err["type"] in RERAISED:
                raise RERAISED[err["type"]](err["message"])
            raise RuntimeError(f"{err['type']}: {err['message']}")
        return decode(res["ok"])
