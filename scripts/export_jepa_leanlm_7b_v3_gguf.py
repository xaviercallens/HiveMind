#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Low-RAM Shard-by-Shard CPU-Only (`0 MiB` VRAM) GGUF Exporter for 7.62B P_0 LoRA Checkpoints.

Merges a projected P_0 LoRA checkpoint (e.g. `jepa_leanlm_run8d_7b_p0_kernel_grpo.pt` or
`jepa_leanlm_run8c_7b_nf4_unified_dual_p0.pt`) into Qwen2.5-Coder-7B-Instruct shard by shard
(< 4.5 GiB peak host RAM, 0 MiB GPU VRAM), converts to F16 GGUF via `convert_hf_to_gguf.py`,
quantizes to `Q4_K_M` via `llama-quantize`, removes intermediate temporary files, and optionally
registers the canary tag (`jepa-leanlm-7b:v3-canary`) in Ollama.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

BASE_7B_SNAP = Path(
    "/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/cache_offload/hf_home/hub/"
    "models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots"
)
CONVERTER_PY = Path("/home/callensxavier_gmail_com/gwaya-lite/llama.cpp/convert_hf_to_gguf.py")
LLAMA_QUANTIZE = Path("/mnt/disks/disk-socrateai-local-1/hivemind_work/llama-build/bin/llama-quantize")
V3_RELEASE_DIR = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/v3_release")


def _find_base_7b_dir() -> Path:
    for root in (
        BASE_7B_SNAP,
        Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-Coder-7B-Instruct" / "snapshots",
    ):
        if root.is_dir():
            snaps = sorted(p for p in root.iterdir() if p.is_dir() and (p / "config.json").is_file())
            if snaps:
                return snaps[-1]
    raise FileNotFoundError("Could not locate local Qwen2.5-Coder-7B-Instruct snapshot")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_qwen25_weight_key(mod_name: str) -> str:
    k = mod_name[:-7] if mod_name.endswith(".weight") else mod_name
    parts = k.split(".")
    if len(parts) == 3 and parts[0] == "layers":
        idx, proj = parts[1], parts[2]
        if proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            return f"model.layers.{idx}.self_attn.{proj}.weight"
        if proj in ("gate_proj", "up_proj", "down_proj"):
            return f"model.layers.{idx}.mlp.{proj}.weight"
    if not k.startswith("model."):
        k = f"model.{k}"
    return f"{k}.weight"


def _extract_lora_deltas(ckpt_path: Path) -> dict[str, torch.Tensor]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ck.get("lora_state_dict") or ck.get("lora_state") or {}
    rank = float(ck.get("lora_rank", 32))
    alpha = float(ck.get("lora_alpha", 64.0))
    scale = alpha / rank

    deltas: dict[str, torch.Tensor] = {}
    for mod_name, entry in state.items():
        if isinstance(entry, dict) and "lora_A" in entry and "lora_B" in entry:
            a = entry["lora_A"].float()
            b = entry["lora_B"].float()
            s = float(entry.get("scaling", scale))
            deltas[_canonical_qwen25_weight_key(mod_name)] = s * (b @ a)
    if not deltas:
        by_prefix: dict[str, dict[str, torch.Tensor]] = {}
        for k, v in state.items():
            if k.endswith(".lora_A"):
                by_prefix.setdefault(k[: -len(".lora_A")], {})["A"] = v.float()
            elif k.endswith(".lora_B"):
                by_prefix.setdefault(k[: -len(".lora_B")], {})["B"] = v.float()
        for pref, ab in by_prefix.items():
            if "A" in ab and "B" in ab:
                deltas[_canonical_qwen25_weight_key(pref)] = scale * (ab["B"] @ ab["A"])
    return deltas


def export_7b_q4km(
    ckpt_path: Path,
    *,
    out_dir: Path = V3_RELEASE_DIR,
    ollama_tag: str = "jepa-leanlm-7b:v3-canary",
    register_ollama: bool = True,
) -> dict[str, object]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    base_dir = _find_base_7b_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_hf = out_dir / "_tmp_merged_7b_hf"
    tmp_f16 = out_dir / f"{ckpt_path.stem}-f16.gguf"
    final_q4 = out_dir / f"{ckpt_path.stem}-q4_K_M.gguf"

    if tmp_hf.exists():
        shutil.rmtree(tmp_hf)
    tmp_hf.mkdir(parents=True, exist_ok=True)

    deltas = _extract_lora_deltas(ckpt_path)
    if not deltas:
        raise RuntimeError(f"No LoRA deltas extracted from {ckpt_path}")

    # Copy non-safetensor metadata files
    for item in base_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item.resolve(), tmp_hf / item.name)

    merged_keys = 0
    for shard in sorted(base_dir.glob("model-*.safetensors")):
        tensors = load_file(str(shard.resolve()), device="cpu")
        for k in list(tensors.keys()):
            if k in deltas:
                orig_dtype = tensors[k].dtype
                tensors[k] = (tensors[k].float() + deltas[k]).to(orig_dtype)
                merged_keys += 1
        save_file(tensors, str(tmp_hf / shard.name))
        del tensors

    if merged_keys != len(deltas):
        raise RuntimeError(f"Expected to merge {len(deltas)} keys, matched {merged_keys}")

    try:
        subprocess.run(
            [sys.executable, str(CONVERTER_PY), str(tmp_hf), "--outfile", str(tmp_f16), "--outtype", "f16"],
            check=True,
        )
        subprocess.run(
            [str(LLAMA_QUANTIZE), str(tmp_f16), str(final_q4), "Q4_K_M"],
            check=True,
        )
    finally:
        if tmp_hf.exists():
            shutil.rmtree(tmp_hf, ignore_errors=True)
        if tmp_f16.exists():
            tmp_f16.unlink(missing_ok=True)

    ollama_rc = None
    if register_ollama and shutil.which("ollama"):
        mf = out_dir / f"Modelfile.{ollama_tag.replace(':', '-')}"
        mf.write_text(
            f"FROM {final_q4}\n"
            'PARAMETER temperature 0.2\n'
            'PARAMETER num_ctx 4096\n'
            'SYSTEM "You are JEPA-LeanLM v3 (7.62B P_0-Kernel-GRPO), a formal Lean 4 theorem prover trained strictly in the orthogonal null-space ker(V_0)."\n',
            encoding="utf-8",
        )
        proc = subprocess.run(["ollama", "create", ollama_tag, "-f", str(mf)], check=False)
        ollama_rc = proc.returncode

    receipt = {
        "source_ckpt": str(ckpt_path),
        "merged_lora_modules": merged_keys,
        "gguf_path": str(final_q4),
        "gguf_size_mib": round(final_q4.stat().st_size / (1024 * 1024), 1),
        "gguf_sha256": _sha256_file(final_q4),
        "quantization": "Q4_K_M",
        "ollama_tag": ollama_tag,
        "ollama_rc": ollama_rc,
        "gguf_verified": final_q4.is_file() and final_q4.stat().st_size > 100 * 1024 * 1024,
        "gpu_vram_mib": 0,
    }
    (out_dir / f"{ckpt_path.stem}-q4_K_M.receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2))
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/jepa_leanlm_run8d_7b_p0_kernel_grpo.pt"),
    )
    parser.add_argument("--ollama-tag", default="jepa-leanlm-7b:v3-canary")
    parser.add_argument("--no-ollama", action="store_true")
    args = parser.parse_args()
    export_7b_q4km(args.ckpt, ollama_tag=args.ollama_tag, register_ollama=not args.no_ollama)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
