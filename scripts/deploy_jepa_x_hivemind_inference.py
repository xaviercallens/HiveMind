#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Deploy JEPA-X v2 Fused Swarm & Specialist Inference Models inside HiveMind.

1. Exports the promoted Theorem-T23 6-way fused 7.6B ker(V_0) checkpoint
   (`jepa_x_federated_swarm_6way_fused_7b_p0.pt`) to quantized GGUF (`Q4_K_M`) on CPU
   (`CUDA_VISIBLE_DEVICES=""`, 0 MiB GPU VRAM, < 4.5 GiB peak host RAM).
2. Generates domain-tailored Ollama Modelfiles sharing that deduplicated GGUF blob and
   registers the 6 HiveMind JEPA-X v2 inference tags:
     - hivemind-jepa-x-swarm:v2
     - hivemind-jepa-physlm:v2
     - hivemind-jepa-rustlm:v2
     - hivemind-jepa-seclm:v2
     - hivemind-jepa-biolm:v2
     - hivemind-jepa-quantumlm:v2
3. Optionally runs a polite GPU-gated live inference smoke test with `"keep_alive": 0` so
   T4 free VRAM never drops below 4,300 MiB and returns immediately to idle baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
for p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from export_jepa_leanlm_7b_v3_gguf import _sha256_file, export_7b_q4km  # noqa: E402
from hivemind.jepa.lean4_corpus_jepa_pipeline import DEFAULT_DISK2_OUTPUT_DIR  # noqa: E402
import jepa_x_v2_autonomous_improvement_loop as v2_loop  # noqa: E402

GGUF_OUT_DIR = DEFAULT_DISK2_OUTPUT_DIR / "gguf_jepa_x_v2"
FUSED_7B_CKPT = DEFAULT_DISK2_OUTPUT_DIR / "jepa_x_federated_swarm_6way_fused_7b_p0.pt"
DEPLOY_RECEIPT_REPO = REPO_ROOT / "artifacts" / "experiments" / "JEPA_X_HIVEMIND_DEPLOYMENT_RECEIPT.json"
DEPLOY_RECEIPT_DISK2 = DEFAULT_DISK2_OUTPUT_DIR / "JEPA_X_HIVEMIND_DEPLOYMENT_RECEIPT.json"

QWEN25_CHATML_TEMPLATE: str = """{{- if .Suffix }}<|fim_prefix|>{{ .Prompt }}<|fim_suffix|>{{ .Suffix }}<|fim_middle|>
{{- else if .Messages }}
{{- if or .System .Tools }}<|im_start|>system
{{- if .System }}
{{ .System }}
{{- end }}
{{- if .Tools }}

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools>:
<tools>
{{- range .Tools }}
{"type": "function", "function": {{ .Function }}}
{{- end }}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> with NO other text. Do not include any backticks or ```json.
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
{{- end }}<|im_end|>
{{ end }}
{{- range $i, $_ := .Messages }}
{{- $last := eq (len (slice $.Messages $i)) 1 -}}
{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ if .Content }}{{ .Content }}
{{- else if .ToolCalls }}<tool_call>
{{ range .ToolCalls }}{"name": "{{ .Function.Name }}", "arguments": {{ .Function.Arguments }}}
{{ end }}</tool_call>
{{- end }}{{ if not $last }}<|im_end|>
{{ end }}
{{- else if eq .Role "tool" }}<|im_start|>user
<tool_response>
{{ .Content }}
</tool_response><|im_end|>
{{ end }}
{{- if and (ne .Role "assistant") $last }}<|im_start|>assistant
{{ end }}
{{- end }}
{{- else }}
{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ end }}{{ .Response }}{{ if .Response }}<|im_end|>{{ end }}"""

APACHE2_DUAL_NOTE_LICENSE: str = (
    "Base weights: Qwen2.5-Coder (Apache License 2.0, Copyright 2024 Alibaba Cloud).\n"
    "JEPA-X ker(V_0) orthogonal null-space adapters & HiveMind code: AGPL-3.0 Dual License "
    "(Xavier Callens / Project HiveMind; commercial enterprise exceptions: callensxavier@gmail.com)."
)


def render_qwen25_ollama_modelfile(
    from_target: str,
    system_prompt: str,
    *,
    temperature: float = 0.15,
    top_p: float = 0.9,
    num_ctx: int = 4096,
) -> str:
    """Render an Ollama Modelfile using the Qwen2.5-Coder ChatML + FIM + tool template."""
    clean_sys = system_prompt.replace('"""', "'\"\"\"'").strip()
    return (
        f"FROM {from_target}\n"
        f'TEMPLATE """{QWEN25_CHATML_TEMPLATE}"""\n'
        f"PARAMETER temperature {temperature}\n"
        f"PARAMETER top_p {top_p}\n"
        f"PARAMETER num_ctx {num_ctx}\n"
        'PARAMETER stop "<|im_end|>"\n'
        'PARAMETER stop "<|endoftext|>"\n'
        f'SYSTEM """{clean_sys}"""\n'
        f'LICENSE """{APACHE2_DUAL_NOTE_LICENSE}"""\n'
    )

OLLAMA_JEPA_X_PROFILES: tuple[dict[str, str], ...] = (
    {
        "ollama_tag": "hivemind-jepa-x-swarm:v2",
        "public_model_id": "hivemind/jepa-x-swarm-v2",
        "system": (
            "You are JEPA-X Swarm v2 (7.6B 6-Way Federated ker(V_0) model across Lean 4, Physics/SUNDIALS, "
            "Rust/Verus, Security ASan/CWE, Biology/Genomics, and Quantum Qiskit/Stim/QuTiP). "
            "Provide concise, formally grounded, deterministic, compilable solutions."
        ),
        "smoke_prompt": "Name the 6 scientific domains in the HiveMind JEPA-X swarm concisely in 1 sentence.",
    },
    {
        "ollama_tag": "hivemind-jepa-physlm:v2",
        "public_model_id": "hivemind/jepa-physlm-v2",
        "system": (
            "You are JEPA-PhysLM v2 (7.6B ker(V_0) Physics & rusty-SUNDIALS specialist). "
            "Use symplectic Velocity-Verlet or scipy.integrate.solve_ivp(..., method='DOP853', rtol=1e-10, atol=1e-12) "
            "to preserve energy and angular momentum within 1e-6."
        ),
        "smoke_prompt": "Write a 2-line Python snippet using DOP853 rtol=1e-10, atol=1e-12 for an ODE.",
    },
    {
        "ollama_tag": "hivemind-jepa-rustlm:v2",
        "public_model_id": "hivemind/jepa-rustlm-v2",
        "system": (
            "You are JEPA-RustLM / Verus v2 (7.6B ker(V_0) Rust & Verus+Z3 SMT specialist). "
            "Produce overflow-safe Rust code satisfying requires/ensures/decreases contracts cleanly."
        ),
        "smoke_prompt": "Write a Verus u64 max2(a, b) function body satisfying `ensures res >= a && res >= b`.",
    },
    {
        "ollama_tag": "hivemind-jepa-seclm:v2",
        "public_model_id": "hivemind/jepa-seclm-v2",
        "system": (
            "You are JEPA-SecLM v2 (Lesson I4 decoupled ker(V_0) C-ASan/UBSan & Python CWE patcher). "
            "Emit minimal, safe C/Python patches checking bounds, integer overflow, NULL pointers, JSON parsing, and allowlists."
        ),
        "smoke_prompt": "In C, check `if (!dst || dst_sz == 0) return;` cleanly in one sentence.",
    },
    {
        "ollama_tag": "hivemind-jepa-biolm:v2",
        "public_model_id": "hivemind/jepa-biolm-v2",
        "system": (
            "You are JEPA-BioLM v2 (7.6B ker(V_0) Genomics, BioPython & GUDHI TDA specialist). "
            "Follow exact IUPAC genetic tables and Betti topological filtration contracts."
        ),
        "smoke_prompt": "Name the three standard DNA stop codons concisely.",
    },
    {
        "ollama_tag": "hivemind-jepa-quantumlm:v2",
        "public_model_id": "hivemind/jepa-quantumlm-v2",
        "system": (
            "You are JEPA-QuantumLM v2 (7.6B ker(V_0) Qiskit 2.6, Stim 1.16 QEC & QuTiP 5.3 specialist). "
            "Return exact QuantumCircuit unitary decompositions, Stim DETECTOR circuits, or trace-preserving Kraus maps."
        ),
        "smoke_prompt": "Write the 3 Qiskit gates that decompose Rx(pi/2) using H and Rz.",
    },
)


def _smoke_test_ollama_tag(ollama_url: str, tag: str, prompt: str, timeout_s: float = 90.0) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": tag,
            "prompt": prompt,
            "stream": False,
            "keep_alive": 0,
            "options": {"temperature": 0.1, "num_predict": 48, "num_ctx": 2048},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = str(data.get("response") or "").strip()
    return {
        "ollama_tag": tag,
        "ok": bool(txt),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "response_preview": txt[:140],
    }


def deploy_models(
    *,
    ckpt_path: Path = FUSED_7B_CKPT,
    out_dir: Path = GGUF_OUT_DIR,
    ollama_url: str = "http://127.0.0.1:11434",
    skip_export_if_exists: bool = False,
    smoke_test_ollama: bool = False,
    min_free_vram_mib: int = 11500,
) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    out_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = out_dir / f"{ckpt_path.stem}-q4_K_M.gguf"

    if skip_export_if_exists and gguf_path.is_file() and gguf_path.stat().st_size > 100 * 1024 * 1024:
        export_info: dict[str, Any] = {
            "source_ckpt": str(ckpt_path),
            "gguf_path": str(gguf_path),
            "gguf_size_mib": round(gguf_path.stat().st_size / (1024 * 1024), 1),
            "gguf_sha256": _sha256_file(gguf_path),
            "quantization": "Q4_K_M",
            "reused_existing": True,
            "gpu_vram_mib": 0,
        }
    else:
        export_info = export_7b_q4km(
            ckpt_path,
            out_dir=out_dir,
            ollama_tag="hivemind-jepa-x-swarm:v2",
            register_ollama=False,
        )

    gguf_file = Path(str(export_info["gguf_path"]))
    registered: list[dict[str, Any]] = []
    has_ollama = bool(shutil.which("ollama"))
    for prof in OLLAMA_JEPA_X_PROFILES:
        tag = prof["ollama_tag"]
        mf = out_dir / f"Modelfile.{tag.replace(':', '-')}"
        mf.write_text(
            render_qwen25_ollama_modelfile(str(gguf_file), prof["system"], temperature=0.15, num_ctx=4096),
            encoding="utf-8",
        )
        rc = None
        if has_ollama:
            proc = subprocess.run(["ollama", "create", tag, "-f", str(mf)], capture_output=True, text=True, check=False)
            rc = proc.returncode
        registered.append(
            {
                "public_model_id": prof["public_model_id"],
                "ollama_tag": tag,
                "modelfile": str(mf),
                "ollama_create_rc": rc,
            }
        )

    smoke_results: list[dict[str, Any]] = []
    vram_after_smoke: dict[str, Any] = {}
    if smoke_test_ollama and has_ollama:
        v2_loop.wait_for_polite_t4_window(min_free_mib=min_free_vram_mib, max_wait_s=3600.0, label="ollama_smoke")
        # Smoke test swarm + representative specialist with keep_alive=0 so T4 stays clear
        for prof in OLLAMA_JEPA_X_PROFILES[:2]:
            res = _smoke_test_ollama_tag(ollama_url, prof["ollama_tag"], prof["smoke_prompt"])
            st_mid = v2_loop.query_t4_gpu_state()
            res["free_vram_mib_post_unload"] = st_mid["free_mib"]
            smoke_results.append(res)
        vram_after_smoke = v2_loop.query_t4_gpu_state()

    receipt = {
        "schema": "hivemind.jepa_x.hivemind_deployment_receipt/1",
        "deployed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gguf_export": export_info,
        "ollama_models_registered": registered,
        "smoke_tests_keep_alive_zero": smoke_results,
        "vram_after_smoke": vram_after_smoke,
    }
    receipt["receipt_sha256"] = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode("utf-8")).hexdigest()
    for out_p in (DEPLOY_RECEIPT_REPO, DEPLOY_RECEIPT_DISK2):
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=FUSED_7B_CKPT)
    parser.add_argument("--out-dir", type=Path, default=GGUF_OUT_DIR)
    parser.add_argument("--skip-export-if-exists", action="store_true")
    parser.add_argument("--smoke-test-ollama", action="store_true")
    parser.add_argument("--min-free-vram-mib", type=int, default=11500)
    args = parser.parse_args(argv)
    res = deploy_models(
        ckpt_path=args.ckpt,
        out_dir=args.out_dir,
        skip_export_if_exists=args.skip_export_if_exists,
        smoke_test_ollama=args.smoke_test_ollama,
        min_free_vram_mib=args.min_free_vram_mib,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
