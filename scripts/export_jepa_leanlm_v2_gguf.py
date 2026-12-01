#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Merge JEPA-LeanLM v2 (Run 6E Wave 12 & Run 6F InfoNCE+P0) LoRA weights into Qwen2.5-Coder-1.5B-Instruct on CPU,
convert to Q8_0 GGUF on Disk 2, and register Ollama v2 inference models (`jepa-leanlm:v2`, `jepa-leanlm-v2:latest`,
and `jepa-leanlm-v2-infonce:latest`) with zero GPU VRAM impact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_MODEL_DIR = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--Qwen--Qwen2.5-Coder-1.5B-Instruct"
    / "snapshots"
    / "2e1fd397ee46e1388853d2af2c993145b0f1098a"
)
DEFAULT_DISK2_DIR = Path("/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa")
DEFAULT_OUT_DIR = DEFAULT_DISK2_DIR / "v2_release"
DEFAULT_CONVERTER = Path.home() / "gwaya-lite" / "llama.cpp" / "convert_hf_to_gguf.py"

V2_TARGETS: dict[str, dict[str, Any]] = {
    "wave12": {
        "ckpt_name": "jepa_leanlm_run6e_qwen25_15b_wave12.pt",
        "gguf_name": "jepa-leanlm-v2-qwen25-1.5b-wave12-q8_0.gguf",
        "ollama_tags": ("jepa-leanlm:v2", "jepa-leanlm-v2:latest"),
        "modelfile_name": "Modelfile.jepa-leanlm-v2",
        "description": (
            "JEPA-LeanLM v2 (Run 6E DeepWave 12, Qwen2.5-Coder-1.5B-Instruct + 6L r=32 P_0-projected "
            "JEPA+InfoNCE+STP+Trap over 12,000 steps / 96,000 multi-domain pairs across 6 domains: "
            "Mathlib4, Frontier Lean 4, Math, Physics/Chem, Bio/Genomics, Code/Security)."
        ),
    },
    "infonce": {
        "ckpt_name": "jepa_leanlm_run6f_qwen25_15b_infonce_p0_2400s.pt",
        "gguf_name": "jepa-leanlm-v2-qwen25-1.5b-infonce-q8_0.gguf",
        "ollama_tags": ("jepa-leanlm-v2-infonce:latest",),
        "modelfile_name": "Modelfile.jepa-leanlm-v2-infonce",
        "description": (
            "JEPA-LeanLM v2 InfoNCE+P0 Retriever/Scorer (Run 6F, Qwen2.5-Coder-1.5B-Instruct + 6L r=32 "
            "symmetric InfoNCE+P_0 over 2,400 steps: RankMe=155.5, 52.3% Verbatim / 19.5% alpha-renamed "
            "pure-latent R@5, 0.8781 Lean 4 40-trap AUROC at L=256, statistically zero prose drift)."
        ),
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def merge_projected_lora_into_qwen25(
    model: torch.nn.Module,
    ckpt: dict[str, Any],
) -> dict[str, Any]:
    """Mathematically merge `W_merged = W_0 + (alpha / r) * (lora_B @ lora_A)` in fp32 on CPU."""
    lora_sd = ckpt.get("lora_state_dict") or {}
    if not lora_sd:
        raise ValueError("Checkpoint has empty lora_state_dict")
    rank = int(ckpt.get("lora_rank", 32))
    alpha = float(ckpt.get("lora_alpha", 64.0))
    scale = alpha / float(rank)

    merged_count = 0
    total_delta_frob_sq = 0.0
    max_module_delta = 0.0

    with torch.no_grad():
        for name, tensors in sorted(lora_sd.items()):
            # Format: "layers.<idx>.<proj>" where proj in {"o_proj", "gate_proj", "up_proj", "down_proj"}
            parts = name.split(".")
            if len(parts) != 3 or parts[0] != "layers":
                raise ValueError(f"Unexpected LoRA module key: {name!r}")
            layer_idx = int(parts[1])
            proj_name = parts[2]
            blk = model.model.layers[layer_idx]
            if proj_name == "o_proj":
                target_lin = blk.self_attn.o_proj
            elif proj_name in ("gate_proj", "up_proj", "down_proj"):
                target_lin = getattr(blk.mlp, proj_name)
            else:
                raise ValueError(f"Unsupported projection name: {proj_name!r}")

            lora_a = tensors["lora_A"].to(device="cpu", dtype=torch.float32)
            lora_b = tensors["lora_B"].to(device="cpu", dtype=torch.float32)
            delta = scale * (lora_b @ lora_a)
            if delta.shape != target_lin.weight.shape:
                raise ValueError(
                    f"Shape mismatch for {name}: delta={tuple(delta.shape)} vs weight={tuple(target_lin.weight.shape)}"
                )
            merged_w = target_lin.weight.data.to(torch.float32) + delta
            if not torch.isfinite(merged_w).all():
                raise ValueError(f"Non-finite values detected after merging {name}")
            target_lin.weight.data.copy_(merged_w.to(target_lin.weight.dtype))

            frob = float(torch.linalg.norm(delta).item())
            total_delta_frob_sq += frob * frob
            max_module_delta = max(max_module_delta, frob)
            merged_count += 1

    return {
        "merged_modules": merged_count,
        "lora_rank": rank,
        "lora_alpha": alpha,
        "lora_scale": scale,
        "total_delta_frobenius_norm": round(math.sqrt(total_delta_frob_sq), 6),
        "max_module_delta_frobenius_norm": round(max_module_delta, 6),
    }


def export_variant(
    variant_key: str,
    *,
    base_model_dir: Path,
    disk2_dir: Path,
    out_dir: Path,
    converter_path: Path,
    outtype: str = "q8_0",
    register_ollama: bool = True,
    keep_hf_dir: bool = False,
) -> dict[str, Any]:
    spec = V2_TARGETS[variant_key]
    ckpt_path = disk2_dir / spec["ckpt_name"]
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = out_dir / spec["gguf_name"]
    hf_tmp_dir = out_dir / f"_tmp_hf_{variant_key}"

    t0 = time.perf_counter()
    print(f"\n=== [JEPA-LeanLM v2 Export] Merging {variant_key} ({ckpt_path.name}) on CPU ===", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tok = AutoTokenizer.from_pretrained(str(base_model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(base_model_dir),
        local_files_only=True,
        dtype=torch.float16,
        device_map=None,
    )
    merge_stats = merge_projected_lora_into_qwen25(model, ckpt)
    print(f"  Merged {merge_stats['merged_modules']} LoRA modules | delta_frob={merge_stats['total_delta_frobenius_norm']}", flush=True)

    if hf_tmp_dir.exists():
        shutil.rmtree(hf_tmp_dir)
    hf_tmp_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(hf_tmp_dir), safe_serialization=True)
    tok.save_pretrained(str(hf_tmp_dir))
    del model

    print(f"  Converting merged HF weights to GGUF ({outtype}) -> {gguf_path}", flush=True)
    proc = subprocess.run(
        [
            sys.executable,
            str(converter_path),
            str(hf_tmp_dir),
            "--outfile",
            str(gguf_path),
            "--outtype",
            outtype,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"convert_hf_to_gguf.py failed:\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")

    if not keep_hf_dir and hf_tmp_dir.exists():
        shutil.rmtree(hf_tmp_dir)

    gguf_sha = sha256_file(gguf_path)
    gguf_bytes = gguf_path.stat().st_size
    print(f"  GGUF ready: {gguf_path.name} ({gguf_bytes / (1024**3):.2f} GiB, sha256={gguf_sha[:16]}...)", flush=True)

    # Write local Disk-2 Modelfile referencing exact GGUF path
    mf_path = out_dir / spec["modelfile_name"]
    mf_text = (
        f"FROM {gguf_path}\n\n"
        f"PARAMETER temperature 0.10\n"
        f"PARAMETER top_p 0.90\n"
        f"PARAMETER num_ctx 4096\n"
        f"PARAMETER num_gpu 28\n\n"
        f'SYSTEM """You are JEPA-LeanLM v2 ({variant_key}, Qwen2.5-Coder-1.5B-Instruct trained with 6-layer '
        f"orthogonal null-space projection P_0 and contrastive JEPA across 110,631 verified pairs in 6 domains: "
        f"Mathlib 4, Frontier Lean 4, Math Reasoning, Physics/Chemistry, Biomedical/Genomics, and Secure Code).\n\n"
        f"Strict Epistemic & Kernel Rules:\n"
        f"- NEVER emit `sorry`, `admit`, `sorryAx`, `native_decide`, `unsafe`, `implemented_by`, or `partial def`.\n"
        f"- Every Lean 4 proof must rely solely on standard axioms (`propext`, `Quot.sound`, `Classical.choice`).\n"
        f'- Preserve exact theorem signatures without semantic drift or vacuous tautologies."""\n'
    )
    mf_path.write_text(mf_text, encoding="utf-8")

    registered_tags: list[str] = []
    if register_ollama:
        for tag in spec["ollama_tags"]:
            print(f"  Registering Ollama model: {tag}", flush=True)
            cproc = subprocess.run(
                ["ollama", "create", tag, "-f", str(mf_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            if cproc.returncode != 0:
                raise RuntimeError(f"ollama create {tag} failed:\n{cproc.stdout}\n{cproc.stderr}")
            registered_tags.append(tag)

    return {
        "variant": variant_key,
        "source_checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "gguf_path": str(gguf_path),
        "gguf_size_bytes": gguf_bytes,
        "gguf_sha256": gguf_sha,
        "modelfile_path": str(mf_path),
        "ollama_tags": registered_tags,
        "merge_stats": merge_stats,
        "description": spec["description"],
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", default=["wave12", "infonce"], choices=sorted(V2_TARGETS.keys()))
    parser.add_argument("--base-model-dir", type=Path, default=DEFAULT_BASE_MODEL_DIR)
    parser.add_argument("--disk2-dir", type=Path, default=DEFAULT_DISK2_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--converter", type=Path, default=DEFAULT_CONVERTER)
    parser.add_argument("--outtype", default="q8_0", choices=["f16", "q8_0"])
    parser.add_argument("--no-ollama", action="store_true")
    parser.add_argument("--keep-hf-dir", action="store_true")
    args = parser.parse_args(argv)

    exported: dict[str, Any] = {}
    for var in args.variants:
        exported[var] = export_variant(
            var,
            base_model_dir=args.base_model_dir,
            disk2_dir=args.disk2_dir,
            out_dir=args.out_dir,
            converter_path=args.converter,
            outtype=args.outtype,
            register_ollama=not args.no_ollama,
            keep_hf_dir=args.keep_hf_dir,
        )

    manifest = {
        "schema": "hivemind.jepa.jepa_leanlm_v2_gguf_manifest/1",
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backbone": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "outtype": args.outtype,
        "zenodo_monograph_v5_doi": "10.5281/zenodo.24710551",
        "variants": exported,
    }
    manifest_path = args.out_dir / "JEPA_LEANLM_V2_GGUF_EXPORT_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n=== [JEPA-LeanLM v2 Export COMPLETE] manifest={manifest_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
