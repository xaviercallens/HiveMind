# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""E7b-1 harness: 3 arms x 3 seeds for looped fixed-point shaping and terminal KV sharing.

Everything here follows docs/E7B_LOOPED_BACKBONE_TERMINAL_KV_PREREGISTRATION.md, sections 4-6
and Amendment 1. Choices the pre-registration does not fix are listed in
docs/E7B1_HARNESS_OWNER_CHOICES.md and carried in `HarnessConfig` (one field per choice).

Arms (§4.1):
  A  LoopedExpertBackbone 1 + 2xR + 1, learned categorical depth prior (Part II, eq. 6 and
     Alg. 2), initialised from capped PLN-5, R_max = 32, OrthoInj, truncated BPTT b = 3.
  B  same backbone, fixed depth R = 5, additive injection.
  C  Untied-4: the same 4 physical blocks run once (loop_steps = 1), full KV (4 banks).

Amendment 1: no arm ever passes `domain` to `forward`; the domain of each held-out
sequence is kept only for the §4.3 breakdown.

This module never selects a CUDA device by itself and never sets environment variables.
The CLI (`scripts/e7b1_run.py`) owns the GPU lease, the VRAM guard and the output paths.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from hivemind.core.btm_upcycle import LoopedExpertBackbone, LoopedKVCache, _causal_attention_mask

PREREG_RELPATH = "docs/E7B_LOOPED_BACKBONE_TERMINAL_KV_PREREGISTRATION.md"
ARMS = ("A", "B", "C")
SEEDS = (1, 2, 3)
DOMAINS = ("code", "math", "prose")
PROTECTED_DIR = Path("/opt/hivemind/t4")
MIB = 1024 * 1024


class HardStop(Exception):
    """Raised by a deadline hook (Amendment 2 run window). Training saves a checkpoint first;
    the run is reported as aborted and resumable, never as a verdict."""

# §5 thresholds (fixed before any run).
G0_MAX_ABS_DELTA = 1e-4
G0_MAX_MEMORY_RATIO = 4 / 12 + 0.05
G1_MAX_DELTA_KV_A = 0.02
G3_MIN_COMPRESSION = 2.5
G3_CONTEXT = 2048
MIN_FREE_VRAM_MIB = 4300
G5_MAX_SLOWDOWN_B1 = 2.5


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 32000
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    max_position_embeddings: int = 4096
    tie_word_embeddings: bool = False


@dataclass(frozen=True)
class HarnessConfig:
    """One field per harness choice. Fields marked OWNER in the docstring of
    docs/E7B1_HARNESS_OWNER_CHOICES.md were not fixed by the pre-registration."""

    profile: str = "prereg"
    model: ModelConfig = field(default_factory=ModelConfig)
    # §4.1 layout and arms
    recurrence: int = 5  # R; logical depth 2 + 2R = 12
    r_max: int = 32
    bptt_window_a: int = 3
    bptt_window_b: int = 3  # OWNER: the pre-registration gives b only for Arm A
    # Amendment 2: Arm A uses Part II's full OrthoInj recipe (eq. 8, Table 7, App. B.4); "e7b0" kept, unused.
    orthoinj_variant: str = "part2_full"
    # Amendment 2: §4.1 requires "additive injection" for Arm B; Part II's additive form (eq. 7 / 24) with
    # the same parameters and init as OrthoInj, so A and B differ in the depth prior and the projection Q_q.
    arm_b_injection: str = "part2_add"
    # Learned prior (Part II eq. 6, Alg. 2, App. B.3) -- OWNER: values from the paper
    pln_sigma: float = 0.5
    lambda_entropy: float = 0.01
    lambda_mean: float = 1.0
    prior_lr: float = 1e-3
    prior_warmup_updates: int = 32
    prior_ema: float = 0.95
    # Optimisation -- OWNER
    seq_len: int = 1024
    micro_batch: int = 8
    grad_accum: int = 4
    tokens_per_run: int = 100_000_000
    peak_lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_frac: float = 0.05
    decay_frac: float = 0.10
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    # Evaluation -- OWNER
    prefill_frac: float = 0.5  # Part II App. D.4: prefill first half, score second half
    eval_batch: int = 8
    memory_contexts: tuple[int, ...] = (1024, 2048, 4096)
    latency_prompt: int = 128
    latency_new_tokens: int = 64
    latency_batches: tuple[int, ...] = (1, 4)
    residual_steps: int = 12
    residual_sequences: int = 32
    residual_tol: float = 0.05
    bootstrap_resamples: int = 10_000
    # Governance
    checkpoint_every_s: float = 3600.0
    min_free_vram_mib: int = MIN_FREE_VRAM_MIB
    log_every_steps: int = 50
    max_consecutive_nonfinite_steps: int = 50

    @property
    def tokens_per_step(self) -> int:
        return self.seq_len * self.micro_batch * self.grad_accum

    @property
    def total_steps(self) -> int:
        return max(1, self.tokens_per_run // self.tokens_per_step)

    @property
    def logical_depth(self) -> int:
        return 2 + 2 * self.recurrence

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def sha256(self) -> str:
        return sha256_bytes(canonical_json(self.to_json()).encode())


PREREG_PROFILE = HarnessConfig()

SMOKE_PROFILE = HarnessConfig(
    profile="smoke",
    model=ModelConfig(vocab_size=32000, hidden_size=32, intermediate_size=64, num_attention_heads=2,
                      num_key_value_heads=2, max_position_embeddings=512),
    r_max=8,
    prior_warmup_updates=2,
    seq_len=64,
    micro_batch=2,
    grad_accum=2,
    tokens_per_run=64 * 2 * 2 * 6,
    eval_batch=4,
    memory_contexts=(64, 128, 256),
    latency_prompt=16,
    latency_new_tokens=4,
    residual_sequences=4,
    bootstrap_resamples=500,
    log_every_steps=1,
)


def profile(name: str, **overrides: Any) -> HarnessConfig:
    base = {"prereg": PREREG_PROFILE, "smoke": SMOKE_PROFILE}.get(name)
    if base is None:
        raise ValueError(f"unknown profile {name!r}")
    return dataclasses.replace(base, **overrides) if overrides else base


# --------------------------------------------------------------------------------------
# Hashing and receipts
# --------------------------------------------------------------------------------------


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj)!r}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_receipt(path: str | Path, payload: dict[str, Any]) -> str:
    """Write `payload` with `content_sha256` (over the payload without that key) and a
    `<file>.sha256` sidecar with the SHA-256 of the written bytes. Returns the file hash."""
    path = Path(path)
    body = {k: v for k, v in payload.items() if k != "content_sha256"}
    body["content_sha256"] = sha256_bytes(canonical_json(body).encode())
    text = json.dumps(body, sort_keys=True, indent=1, default=_json_default) + "\n"
    atomic_write_bytes(path, text.encode())
    file_hash = sha256_bytes(text.encode())
    atomic_write_bytes(path.with_name(path.name + ".sha256"), f"{file_hash}  {path.name}\n".encode())
    return file_hash


def verify_receipt(path: str | Path) -> bool:
    path = Path(path)
    body = json.loads(path.read_text())
    claimed = body.pop("content_sha256", None)
    sidecar = path.with_name(path.name + ".sha256")
    ok = claimed == sha256_bytes(canonical_json(body).encode())
    if sidecar.exists():
        ok = ok and sidecar.read_text().split()[0] == sha256_file(path)
    return ok


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def check_output_dir(path: str | Path) -> Path:
    """Refuse the protected T4 directory (AGENTS.md §1)."""
    resolved = Path(path).expanduser().resolve()
    protected = PROTECTED_DIR.resolve()
    if resolved == protected or protected in resolved.parents:
        raise PermissionError(f"refusing to write under protected directory {PROTECTED_DIR}")
    return resolved


# --------------------------------------------------------------------------------------
# Depth prior (Part II §4.1, eq. 5-6, Alg. 2, App. B.3)
# --------------------------------------------------------------------------------------


def _pln_pmf(mu: float, sigma: float, r_max: int, nodes: int = 96) -> np.ndarray:
    """PMF of min(R, r_max) for R = K + 1, K | xi ~ Poisson(exp(xi)), xi ~ N(mu, sigma^2)."""
    x, w = np.polynomial.hermite_e.hermegauss(nodes)  # weight exp(-x^2 / 2)
    w = w / w.sum()
    lam = np.exp(mu + sigma * x)  # [nodes]
    k = np.arange(r_max - 1)  # K = 0 .. r_max - 2  ->  R = 1 .. r_max - 1
    lgamma = np.array([math.lgamma(int(v) + 1) for v in k])
    log_pk = k[None, :] * np.log(lam)[:, None] - lam[:, None] - lgamma[None, :]
    pk = (np.exp(log_pk) * w[:, None]).sum(axis=0)
    pmf = np.empty(r_max)
    pmf[: r_max - 1] = pk
    pmf[r_max - 1] = max(0.0, 1.0 - pk.sum())  # tail mass accumulates at r_max
    pmf = np.clip(pmf, 1e-30, None)
    return pmf / pmf.sum()


def capped_pln_probs(r_mean: float, r_max: int, sigma: float = 0.5) -> np.ndarray:
    """Capped PLN prior over R in {1..r_max} with mu recalibrated so E[min(R, r_max)] = r_mean."""
    if not 1.0 < r_mean < r_max:
        raise ValueError("need 1 < r_mean < r_max")
    depths = np.arange(1, r_max + 1)
    lo, hi = -10.0, math.log(r_max) + 5.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if float(_pln_pmf(mid, sigma, r_max) @ depths) < r_mean:
            lo = mid
        else:
            hi = mid
    return _pln_pmf(0.5 * (lo + hi), sigma, r_max)


class LearnedDepthPriorController:
    """Unconditional categorical prior p_phi = softmax(phi) over depths {1..r_max}.

    Minimises J = -E_n[stopgrad(A) log p(r)] - lambda_H H(p) + lambda_m (E_p[R] - R_bar)^2
    with A = s (u - u_hat), u = exp(-CE), s = sigma_CE / sigma_u from EMA statistics
    (PopArt-style scale, Part II Alg. 2). Logits stay fixed during the warmup updates.
    """

    def __init__(self, r_mean: float, r_max: int, *, sigma: float = 0.5, lambda_entropy: float = 0.01,
                 lambda_mean: float = 1.0, lr: float = 1e-3, warmup_updates: int = 32, ema: float = 0.95,
                 seed: int = 0) -> None:
        init = torch.tensor(np.log(capped_pln_probs(r_mean, r_max, sigma)), dtype=torch.float64)
        self.logits = nn.Parameter(init.clone())
        self.optimizer = torch.optim.Adam([self.logits], lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
        self.r_mean, self.r_max = float(r_mean), int(r_max)
        self.lambda_entropy, self.lambda_mean = float(lambda_entropy), float(lambda_mean)
        self.warmup_updates, self.ema = int(warmup_updates), float(ema)
        self.updates = 0
        self.stats: dict[str, float] | None = None  # EMA of l, u, l^2, u^2
        self.generator = torch.Generator().manual_seed(int(seed))

    def probs(self) -> torch.Tensor:
        return torch.softmax(self.logits.detach(), dim=0)

    def expected_depth(self) -> float:
        return float(self.probs() @ torch.arange(1, self.r_max + 1, dtype=torch.float64))

    def sample(self) -> int:
        return int(torch.multinomial(self.probs(), 1, generator=self.generator).item()) + 1

    def _scale_and_baseline(self) -> tuple[float, float]:
        if self.stats is None:
            return 1.0, 0.0
        s = self.stats
        sd_l = max(math.sqrt(max(s["l2"] - s["l"] ** 2, 0.0)), 1e-12)
        sd_u = max(math.sqrt(max(s["u2"] - s["u"] ** 2, 0.0)), 1e-12)
        return sd_l / sd_u, s["u"]

    def update(self, records: Sequence[tuple[int, float, int]]) -> dict[str, float]:
        """`records`: one (depth, mean CE (detached), scored tokens) per microbatch of one step."""
        if not records:
            raise ValueError("records must not be empty")
        depths = torch.tensor([r for r, _, _ in records], dtype=torch.long)
        ce = np.array([float(c) for _, c, _ in records], dtype=np.float64)
        n = np.array([float(t) for _, _, t in records], dtype=np.float64)
        if not np.all(np.isfinite(ce)) or n.sum() <= 0:
            raise ValueError("records need finite CE and positive token counts")
        weights = n / n.sum()
        u = np.exp(-ce)
        scale, baseline = self._scale_and_baseline()
        first = self.stats is None
        if first:
            baseline = float(weights @ u)  # the first weighted reward initialises the baseline
        advantage = torch.tensor(scale * (u - baseline), dtype=torch.float64)
        telemetry: dict[str, float] = {}
        if self.updates >= self.warmup_updates:
            logp = torch.log_softmax(self.logits, dim=0)
            p = logp.exp()
            entropy = -(p * logp).sum()
            mean_r = p @ torch.arange(1, self.r_max + 1, dtype=torch.float64)
            pg = -(torch.tensor(weights) * advantage * logp[depths - 1]).sum()
            loss = pg - self.lambda_entropy * entropy + self.lambda_mean * (mean_r - self.r_mean) ** 2
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            telemetry["prior_loss"] = float(loss.detach())
        batch = {"l": float(weights @ ce), "u": float(weights @ u), "l2": float(weights @ ce**2),
                 "u2": float(weights @ u**2)}
        if first:
            self.stats = batch
        else:
            self.stats = {k: self.ema * self.stats[k] + (1 - self.ema) * batch[k] for k in batch}
        self.updates += 1
        telemetry.update({"prior_expected_depth": self.expected_depth(), "prior_scale": scale,
                          "prior_entropy": float(-(self.probs() * self.probs().clamp_min(1e-300).log()).sum())})
        return telemetry

    def state_dict(self) -> dict[str, Any]:
        return {"logits": self.logits.detach().clone(), "optimizer": self.optimizer.state_dict(),
                "updates": self.updates, "stats": self.stats, "generator": self.generator.get_state()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        with torch.no_grad():
            self.logits.copy_(state["logits"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates, self.stats = int(state["updates"]), state["stats"]
        self.generator.set_state(state["generator"])


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------


PART2_RECIPES = ("part2_full", "part2_add")
PART2_EPS = 1e-6
PART2_DELTA_INIT = 0.5 * math.log(5.0)


def part2_injection(carry: torch.Tensor, q: torch.Tensor, project: bool, eps: float = PART2_EPS) -> torch.Tensor:
    """zeta = Q_q carry + q (OrthoInj, Part II eq. 8) or carry + q (additive, eq. 7 / 24), in FP32.

    Q_q = I - q q^T / (||q||_2^2 + eps); `carry` is the retained state Lambda h."""
    dt = torch.promote_types(torch.promote_types(carry.dtype, q.dtype), torch.float32)  # FP32 or wider
    c, qq = carry.to(dt), q.to(dt)
    if project:
        coeff = (c * qq).sum(-1, keepdim=True) / ((qq * qq).sum(-1, keepdim=True) + eps)
        c = c - coeff * qq
    return c + qq


class Part2Injector(nn.Module):
    """Part II Table 7 / App. B.4 (p. 26) diagonal injection, shared across visits:
    Delta = softplus(Delta_raw), alpha = exp(alpha_raw), Lambda = diag(exp(-Delta * alpha)),
    q = Delta * (W e) with e the prelude output (no prelude RMSNorm), W full d x d, bias-free.
    Init: W = I, alpha = 1, Delta = 0.5 log 5 (inverse softplus), eps = 1e-6."""

    def __init__(self, hidden_size: int, eps: float = PART2_EPS) -> None:
        super().__init__()
        self.W = nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.float32)
        with torch.no_grad():
            self.W.weight.copy_(torch.eye(hidden_size))
        inv_softplus = math.log(math.expm1(PART2_DELTA_INIT))
        self.delta_raw = nn.Parameter(torch.full((hidden_size,), inv_softplus, dtype=torch.float32))
        self.alpha_raw = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))
        self.eps = float(eps)

    def delta_and_lambda(self) -> tuple[torch.Tensor, torch.Tensor]:
        delta = F.softplus(self.delta_raw.float())
        return delta, torch.exp(-delta * torch.exp(self.alpha_raw.float()))

    def forward(self, state: torch.Tensor, prelude_out: torch.Tensor, project: bool) -> torch.Tensor:
        delta, lam = self.delta_and_lambda()
        q = delta * self.W(prelude_out).float()
        return part2_injection(lam * state.float(), q, project, self.eps).to(state.dtype)


class E7bLoopedLM(LoopedExpertBackbone):
    """`LoopedExpertBackbone` with the Part II injection recipes and a trajectory probe.

    `injection_recipe=None` is exactly the base class (E7b-0 `"orthogonal"` / `"add"`).
    `"part2_full"` (OrthoInj, eq. 8) and `"part2_add"` (eq. 7 / 24 additive form, same
    parameters and init, no projection) start the recurrent state at h^0 = 0 and inject at
    every recurrence r = 1..R, so the first pass sees zeta^1 = q."""

    def __init__(self, *args: Any, injection_recipe: str | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if injection_recipe not in (None, *PART2_RECIPES):
            raise ValueError(f"injection_recipe must be None or one of {PART2_RECIPES}")
        self.injection_recipe = injection_recipe
        self.injector = (Part2Injector(self.embed_tokens.weight.shape[1]).to(self.embed_tokens.weight.device)
                         if injection_recipe is not None else None)

    def initial_state(self, prelude_out: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(prelude_out) if self.injector is not None else prelude_out

    def _run_core(self, step, previous, injected, active, run_args, aux_losses, injection=None, cache=None):
        if self.injector is None:
            return super()._run_core(step, previous, injected, active, run_args, aux_losses, injection, cache)
        injection = self.input_injection if injection is None else injection
        if injection == "none":
            raise ValueError("Part II injection recipes cannot run with injection 'none' (do not pass a domain)")
        state = self.initial_state(previous) if step == 0 else previous
        hidden_states = self.injector(state, injected, project=self.injection_recipe == "part2_full")
        if self.step_adapters:
            hidden_states = self.step_adapters[step](hidden_states)
        if active is not None:
            hidden_states = torch.where(active.unsqueeze(-1), hidden_states, previous)
        for i, layer in enumerate(self.core):
            kv = None if cache is None else cache.view("core", i, step, self.loop_steps)
            hidden_states = self._run_layer(layer, hidden_states, *run_args, aux_losses, kv)
        return hidden_states if active is None else torch.where(active.unsqueeze(-1), hidden_states, previous)

    def set_depth(self, depth: int, bptt_window: int | None) -> None:
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.loop_steps = int(depth)
        self.truncated_bptt_steps = None if bptt_window is None else min(int(bptt_window), int(depth))

    @torch.no_grad()
    def residual_trajectory(self, input_ids: torch.Tensor, steps: int) -> torch.Tensor:
        """Relative residuals r^(t) = ||h^(t) - h^(t-1)|| / (||h^(t)|| + 1e-8), t = 1..steps,
        with h^(0) the initial recurrent state (prelude output for E7b-0 injection, 0 for the
        Part II recipes, so r^(1) = 1 there), on real activations. Shape [steps, B, S]."""
        hidden = self.embed_tokens(input_ids)
        batch, seq = input_ids.shape
        pos = torch.arange(seq, device=hidden.device).unsqueeze(0).expand(batch, -1)
        pos_emb = self.rotary_emb(hidden, pos) if self.rotary_emb is not None else None
        mask = _causal_attention_mask(None, batch, seq, hidden.dtype, hidden.device)
        run_args, aux = (mask, pos, pos_emb), []
        for layer in self.prelude:
            hidden = self._run_layer(layer, hidden, *run_args, aux)
        injected, out = hidden, []
        saved = self.loop_steps
        self.loop_steps = steps
        try:
            for step in range(steps):
                prev = (self.initial_state(hidden) if step == 0 else hidden).float()
                hidden = self._run_core(step, hidden, injected, None, run_args, aux, self.input_injection)
                cur = hidden.float()
                out.append((cur - prev).norm(dim=-1) / (cur.norm(dim=-1) + 1e-8))
        finally:
            self.loop_steps = saved
        return torch.stack(out)


def build_arm_model(arm: str, cfg: HarnessConfig, seed: int, device: torch.device | str = "cpu") -> E7bLoopedLM:
    """Same Qwen2 blocks, tokenizer and width for every arm (§4.1); init depends on `seed` only."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    m = cfg.model
    torch.manual_seed(int(seed))
    qcfg = Qwen2Config(vocab_size=m.vocab_size, hidden_size=m.hidden_size, intermediate_size=m.intermediate_size,
                       num_hidden_layers=4, num_attention_heads=m.num_attention_heads,
                       num_key_value_heads=m.num_key_value_heads, max_position_embeddings=m.max_position_embeddings,
                       tie_word_embeddings=m.tie_word_embeddings, use_cache=False, rms_norm_eps=1e-6)
    qcfg._attn_implementation = "sdpa"
    base = Qwen2ForCausalLM(qcfg)
    common = dict(num_prelude_layers=1, num_coda_layers=1, per_step_lora_rank=0, use_learned_depth_prior=False,
                  truncated_bptt_detach_injection=False)
    if cfg.orthoinj_variant not in ("e7b0", "part2_full"):
        raise ValueError("orthoinj_variant must be 'e7b0' or 'part2_full'")
    if cfg.arm_b_injection not in ("add", "part2_add"):
        raise ValueError("arm_b_injection must be 'add' or 'part2_add'")
    if arm == "A":
        model = E7bLoopedLM(base, loop_steps=cfg.recurrence, input_injection="orthogonal",
                            truncated_bptt_steps=min(cfg.bptt_window_a, cfg.recurrence),
                            injection_recipe=None if cfg.orthoinj_variant == "e7b0" else "part2_full", **common)
    elif arm == "B":
        model = E7bLoopedLM(base, loop_steps=cfg.recurrence, input_injection="add",
                            truncated_bptt_steps=min(cfg.bptt_window_b, cfg.recurrence),
                            injection_recipe=None if cfg.arm_b_injection == "add" else "part2_add", **common)
    else:
        model = E7bLoopedLM(base, loop_steps=1, input_injection="none", **common)
    for p in model.parameters():
        p.requires_grad_(True)
    model.arm = arm  # type: ignore[attr-defined]
    return model.to(device)


def eval_depth(arm: str, cfg: HarnessConfig) -> int:
    return 1 if arm == "C" else cfg.recurrence


def param_counts(model: nn.Module) -> dict[str, int]:
    seen, total, emb = set(), 0, 0
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        total += p.numel()
        if "embed_tokens" in name or "lm_head" in name:
            emb += p.numel()
    return {"total": total, "embedding_and_head": emb, "non_embedding": total - emb}


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------


class TrainStream:
    """Training tokens as one fixed, pre-shuffled stream (`train.bin`, same order for every arm
    and seed). Microbatch m of step s reads a deterministic slice, so resuming is exact."""

    def __init__(self, path: str | Path, dtype: str = "uint16") -> None:
        self.tokens = np.memmap(path, dtype=np.dtype(dtype), mode="r")

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    def microbatch(self, step: int, micro: int, cfg: HarnessConfig) -> torch.Tensor:
        width = cfg.micro_batch * cfg.seq_len
        start = (step * cfg.grad_accum + micro) * width
        if start + width > len(self):
            raise ValueError(f"train stream too short: need {start + width} tokens, have {len(self)}")
        chunk = np.asarray(self.tokens[start : start + width], dtype=np.int64)
        return torch.from_numpy(chunk).view(cfg.micro_batch, cfg.seq_len)


def load_eval_split(corpus_dir: str | Path, split: str) -> tuple[torch.Tensor, list[str]]:
    corpus_dir = Path(corpus_dir)
    seqs = np.load(corpus_dir / f"{split}_seqs.npy")
    domains = json.loads((corpus_dir / f"{split}_domains.json").read_text())
    if len(domains) != seqs.shape[0]:
        raise ValueError(f"{split}: {seqs.shape[0]} sequences but {len(domains)} domain labels")
    return torch.from_numpy(seqs.astype(np.int64)), domains


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------


def lr_at(step: int, cfg: HarnessConfig) -> float:
    """Warmup-stable-decay: linear warmup, flat, cosine decay to min_lr_ratio x peak (Part II §5.1)."""
    total = cfg.total_steps
    warm = max(1, int(round(cfg.warmup_frac * total)))
    decay = max(1, int(round(cfg.decay_frac * total)))
    if step < warm:
        return cfg.peak_lr * (step + 1) / warm
    if step < total - decay:
        return cfg.peak_lr
    frac = min(1.0, (step + 1 - (total - decay)) / decay)  # the last step reaches min_lr
    return cfg.peak_lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * frac)))


def make_optimizer(model: nn.Module, cfg: HarnessConfig) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "norm" in name else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=cfg.peak_lr, betas=cfg.betas)


@dataclass
class TrainState:
    step: int = 0
    elapsed_s: float = 0.0
    tokens_seen: int = 0
    depth_histogram: dict[str, int] = field(default_factory=dict)
    last_loss: float | None = None
    nonfinite_microbatches: int = 0
    skipped_steps: int = 0  # optimiser steps skipped (GradScaler inf/NaN, or non-finite loss on CPU)
    consecutive_nonfinite_steps: int = 0


def _amp(device: torch.device) -> Any:
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)  # T4: fp16 AMP, never bf16
    return torch.autocast("cpu", enabled=False)


def _rng_state(device: torch.device) -> dict[str, Any]:
    state = {"cpu": torch.get_rng_state(), "numpy": np.random.get_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def _as_rng_tensor(x: Any) -> torch.Tensor:
    """RNG states must be CPU uint8 tensors; `torch.load(map_location=cuda)` moves them to the GPU."""
    t = x if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x))
    return t.detach().to(device="cpu", dtype=torch.uint8).contiguous()


def _set_rng_state(state: dict[str, Any], device: torch.device) -> None:
    torch.set_rng_state(_as_rng_tensor(state["cpu"]))
    np.random.set_state(state["numpy"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(_as_rng_tensor(state["cuda"]), device)


def save_checkpoint(path: Path, model, optimizer, scaler, prior, state: TrainState, cfg: HarnessConfig,
                    device: torch.device) -> str:
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "scaler": scaler.state_dict() if scaler is not None else None,
               "prior": prior.state_dict() if prior is not None else None,
               "train_state": dataclasses.asdict(state), "rng": _rng_state(device),
               "config_sha256": cfg.sha256()}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    digest = sha256_file(path)
    atomic_write_bytes(path.with_name(path.name + ".sha256"), f"{digest}  {path.name}\n".encode())
    return digest


def load_checkpoint(path: Path, model, optimizer, scaler, prior, cfg: HarnessConfig,
                    device: torch.device) -> TrainState:
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload["config_sha256"] != cfg.sha256():
        raise ValueError(f"{path}: checkpoint config differs from the current config; refusing to resume")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    if scaler is not None and payload["scaler"] is not None:
        scaler.load_state_dict(payload["scaler"])
    if prior is not None:
        prior.load_state_dict(payload["prior"])
    _set_rng_state(payload["rng"], device)
    return TrainState(**payload["train_state"])


def train_arm(arm: str, seed: int, cfg: HarnessConfig, stream: TrainStream, run_dir: Path,
              device: torch.device, *, max_steps: int | None = None,
              on_checkpoint: Callable[[], None] | None = None,
              on_step: Callable[[int], None] | None = None) -> tuple[E7bLoopedLM, dict[str, Any]]:
    """Train one (arm, seed) run, resuming from `run_dir/ckpt.pt` if present.

    `max_steps` stops early after that many global steps (tests only; the receipt records it).
    `on_checkpoint` runs after each checkpoint (GPU-lease refresh); `on_step` after each
    optimizer step (VRAM guard)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    model = build_arm_model(arm, cfg, seed, device)
    optimizer = make_optimizer(model, cfg)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    prior = None
    if arm == "A":
        prior = LearnedDepthPriorController(
            cfg.recurrence, cfg.r_max, sigma=cfg.pln_sigma, lambda_entropy=cfg.lambda_entropy,
            lambda_mean=cfg.lambda_mean, lr=cfg.prior_lr, warmup_updates=cfg.prior_warmup_updates,
            ema=cfg.prior_ema, seed=10_000 + seed)
    ckpt = run_dir / "ckpt.pt"
    state = TrainState()
    resumed_from = None
    if ckpt.exists():
        state = load_checkpoint(ckpt, model, optimizer, scaler, prior, cfg, device)
        resumed_from = state.step
    else:
        torch.manual_seed(1_000 + seed)  # dropout-free model; kept for any stochastic op
    log_path = run_dir / "train_log.jsonl"
    window = cfg.bptt_window_a if arm == "A" else cfg.bptt_window_b
    stop = cfg.total_steps if max_steps is None else min(cfg.total_steps, max_steps)
    last_ckpt = time.monotonic()
    model.train()
    while state.step < stop:
        t0 = time.monotonic()
        lr = lr_at(state.step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        records, losses, nonfinite = [], [], 0
        for micro in range(cfg.grad_accum):
            ids = stream.microbatch(state.step, micro, cfg).to(device, non_blocking=True)
            if arm == "A":
                depth = prior.sample()
                model.set_depth(depth, window)
            elif arm == "B":
                depth = cfg.recurrence
                model.set_depth(depth, window)
            else:
                depth = 1
                model.set_depth(1, None)
            with _amp(device):
                out = model(ids, labels=ids)  # Amendment 1: never pass `domain`
            loss = out.loss / cfg.grad_accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            ce = float(out.loss.detach())
            if math.isfinite(ce):
                losses.append(ce)
                records.append((depth, ce, ids.numel() - ids.shape[0]))
            else:
                nonfinite += 1  # left out of the prior update; GradScaler skips the step on CUDA
            state.depth_histogram[str(depth)] = state.depth_histogram.get(str(depth), 0) + 1
        if scaler is not None:
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
        if scaler is not None:
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped = scaler.get_scale() < scale_before  # scale drops only when inf/NaN grads were found
        else:
            skipped = nonfinite > 0 or not math.isfinite(grad_norm)
            if not skipped:
                optimizer.step()
        prior_tel = prior.update(records) if prior is not None and records else {}
        state.nonfinite_microbatches += nonfinite
        state.skipped_steps += int(skipped)
        state.consecutive_nonfinite_steps = state.consecutive_nonfinite_steps + 1 if nonfinite else 0
        state.step += 1
        state.tokens_seen += cfg.tokens_per_step
        state.last_loss = float(np.mean(losses)) if losses else float("nan")
        state.elapsed_s += time.monotonic() - t0
        if on_step is not None:
            try:
                on_step(state.step)
            except HardStop:
                save_checkpoint(ckpt, model, optimizer, scaler, prior, state, cfg, device)
                raise
        if state.consecutive_nonfinite_steps >= cfg.max_consecutive_nonfinite_steps:
            save_checkpoint(ckpt, model, optimizer, scaler, prior, state, cfg, device)
            raise FloatingPointError(f"arm {arm} seed {seed}: {state.consecutive_nonfinite_steps} consecutive steps "
                                     f"with a non-finite loss at step {state.step}; checkpoint saved, run stopped")
        if state.step % cfg.log_every_steps == 0 or state.step == stop:
            entry = {"step": state.step, "loss": state.last_loss, "lr": lr, "grad_norm": grad_norm,
                     "skipped_steps": state.skipped_steps, "nonfinite_microbatches": state.nonfinite_microbatches,
                     "loss_scale": scaler.get_scale() if scaler is not None else None,
                     "depths": [r for r, _, _ in records], "elapsed_s": round(state.elapsed_s, 2), **prior_tel}
            with open(log_path, "a") as fh:
                fh.write(json.dumps(entry) + "\n")
        if time.monotonic() - last_ckpt >= cfg.checkpoint_every_s:
            save_checkpoint(ckpt, model, optimizer, scaler, prior, state, cfg, device)
            last_ckpt = time.monotonic()
            if on_checkpoint is not None:
                on_checkpoint()
    ckpt_sha = save_checkpoint(ckpt, model, optimizer, scaler, prior, state, cfg, device)
    model.set_depth(eval_depth(arm, cfg), None)
    model.eval()
    summary = {"arm": arm, "seed": seed, "steps": state.step, "planned_steps": cfg.total_steps,
               "stopped_early": state.step < cfg.total_steps, "tokens_seen": state.tokens_seen,
               "train_wall_s": round(state.elapsed_s, 2), "final_train_loss": state.last_loss,
               "depth_histogram": state.depth_histogram, "resumed_from_step": resumed_from,
               "checkpoint_sha256": ckpt_sha, "params": param_counts(model),
               "skipped_steps": state.skipped_steps, "nonfinite_microbatches": state.nonfinite_microbatches}
    if prior is not None:
        summary["prior_final_probs"] = [round(float(p), 6) for p in prior.probs()]
        summary["prior_expected_depth"] = prior.expected_depth()
    return model, summary


# --------------------------------------------------------------------------------------
# Evaluation (§4.3)
# --------------------------------------------------------------------------------------


@torch.no_grad()
def score_continuations(model: E7bLoopedLM, seqs: torch.Tensor, prefill: int, mode: str, device: torch.device,
                        batch: int, amp: bool = True, check: Callable[[], None] | None = None) -> np.ndarray:
    """Per-sequence mean NLL (nats) of tokens[prefill:], Part II App. D.4 protocol.

    The first `prefill` tokens go into a `LoopedKVCache(mode)` in one pass; the rest are scored
    in one cached pass that reads the prefix through the cache (`terminal`: one bank per
    physical block). `domain` is never passed (Amendment 1)."""
    model.eval()
    out = np.empty(seqs.shape[0], dtype=np.float64)
    ctx = _amp(device) if amp else torch.autocast(device.type, enabled=False)
    for i in range(0, seqs.shape[0], batch):
        ids = seqs[i : i + batch].to(device)
        cache = LoopedKVCache(mode)
        with ctx:
            first = model(ids[:, :prefill], past_key_values=cache).logits[:, -1:]
            rest = model(ids[:, prefill:-1], past_key_values=cache).logits
        logits = torch.cat([first, rest], dim=1).float()
        targets = ids[:, prefill:]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
        out[i : i + ids.shape[0]] = nll.view(ids.shape[0], -1).mean(dim=1).double().cpu().numpy()
        if check is not None:
            check()
    return out


@torch.no_grad()
def residual_curve(model: E7bLoopedLM, seqs: torch.Tensor, steps: int, tol: float, device: torch.device,
                   batch: int) -> dict[str, Any]:
    """§4.3 secondary: per-loop residual curve t = 1..steps on held-out activations."""
    chunks = []
    for i in range(0, seqs.shape[0], batch):
        with _amp(device):
            chunks.append(model.residual_trajectory(seqs[i : i + batch].to(device), steps).float().cpu())
    r = torch.cat(chunks, dim=1).reshape(steps, -1)  # [steps, tokens]
    frac = (r <= tol).float().mean(dim=1)
    return {"t": list(range(1, steps + 1)), "mean": r.mean(dim=1).tolist(), "median": r.median(dim=1).values.tolist(),
            "p90": r.quantile(0.9, dim=1).tolist() if r.shape[1] <= 16_000_000 else None,
            "frac_le_tol": frac.tolist(), "tol": tol, "tokens": int(r.shape[1]),
            "frac_le_tol_t5": float(frac[4]) if steps >= 5 else None,
            "frac_le_tol_t8": float(frac[7]) if steps >= 8 else None}


@torch.no_grad()
def kv_memory(model: E7bLoopedLM, mode: str, context: int, device: torch.device, vocab: int,
              check: Callable[[], None] | None = None) -> dict[str, Any]:
    """KV bytes kept alive after prefilling `context - 1` tokens and decoding one, on the
    serving dtype (fp16 copy on CUDA). On CUDA the numbers are real allocator deltas
    (`memory_allocated` and `max_memory_allocated`); on CPU only `cache.nbytes()` exists and
    the result is marked `gpu_measured: False` (not a gate value)."""
    ids = torch.randint(0, vocab, (1, context), generator=torch.Generator().manual_seed(context)).to(device)
    cache = LoopedKVCache(mode)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        model(ids[:, :-1], past_key_values=cache)
        model(ids[:, -1:], past_key_values=cache)
        torch.cuda.synchronize(device)
        alive = torch.cuda.memory_allocated(device) - base
        peak = torch.cuda.max_memory_allocated(device) - base
        free, total = torch.cuda.mem_get_info(device)
        if check is not None:
            check()
        result = {"gpu_measured": True, "kv_bytes_allocated": int(alive), "peak_delta_bytes": int(peak),
                  "free_mib_after": free / MIB, "total_mib": total / MIB}
    else:
        model(ids[:, :-1], past_key_values=cache)
        model(ids[:, -1:], past_key_values=cache)
        result = {"gpu_measured": False, "kv_bytes_allocated": None, "peak_delta_bytes": None}
    result.update({"mode": mode, "context": context, "banks": cache.num_banks, "cache_nbytes": cache.nbytes(),
                   "kv_dtypes": sorted({str(t.dtype) for bank in cache.banks.values() for t in bank})})
    del cache
    return result


@torch.no_grad()
def decode_latency(model: E7bLoopedLM, mode: str, batch: int, prompt: int, new_tokens: int,
                   device: torch.device, vocab: int, warmup: int = 2) -> dict[str, Any]:
    """Wall-clock ms per decoded token (one token per call), after a prefill of `prompt` tokens."""
    ids = torch.randint(0, vocab, (batch, prompt + new_tokens + warmup),
                        generator=torch.Generator().manual_seed(batch)).to(device)

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    cache = LoopedKVCache(mode)
    model(ids[:, :prompt], past_key_values=cache)
    for i in range(prompt, prompt + warmup):
        model(ids[:, i : i + 1], past_key_values=cache)
    sync()
    t0 = time.perf_counter()
    for i in range(prompt + warmup, prompt + warmup + new_tokens):
        model(ids[:, i : i + 1], past_key_values=cache)
    sync()
    ms = 1000.0 * (time.perf_counter() - t0) / new_tokens
    return {"mode": mode, "batch": batch, "prompt": prompt, "new_tokens": new_tokens, "ms_per_token": ms,
            "tokens_per_s": 1000.0 * batch / ms, "device": device.type}


@torch.no_grad()
def g0_preflight(model: E7bLoopedLM, cfg: HarnessConfig, device: torch.device) -> dict[str, Any]:
    """G0 on the actual arm model, fp32: full-cache decode equals the uncached forward
    (max |dlogit| <= 1e-4) and terminal KV keeps <= 4/12 + 0.05 of the full-cache bytes."""
    model.eval()
    vocab = cfg.model.vocab_size
    ids = torch.randint(0, vocab, (2, 24), generator=torch.Generator().manual_seed(0)).to(device)
    ref = model(ids).logits.float()
    cache = LoopedKVCache("full")
    parts = [model(ids[:, :8], past_key_values=cache).logits]
    for i in range(8, ids.shape[1]):
        parts.append(model(ids[:, i : i + 1], past_key_values=cache).logits)
    delta = float((torch.cat(parts, dim=1).float() - ref).abs().max())
    ctx = min(G3_CONTEXT, cfg.model.max_position_embeddings)
    long_ids = torch.randint(0, vocab, (1, ctx), generator=torch.Generator().manual_seed(1)).to(device)
    sizes = {}
    for mode in ("full", "terminal"):
        c = LoopedKVCache(mode)
        model(long_ids, past_key_values=c)
        sizes[mode] = (c.nbytes(), c.num_banks)
    ratio = sizes["terminal"][0] / sizes["full"][0]
    looped = model.loop_steps > 1
    passed = delta <= G0_MAX_ABS_DELTA and (not looped or ratio <= G0_MAX_MEMORY_RATIO)
    return {"max_abs_delta_logit": delta, "terminal_over_full_bytes": ratio, "context": ctx,
            "banks_full": sizes["full"][1], "banks_terminal": sizes["terminal"][1], "pass": bool(passed)}


def evaluate_arm(model: E7bLoopedLM, arm: str, cfg: HarnessConfig, test: torch.Tensor, domains: list[str],
                 device: torch.device, check: Callable[[], None] | None = None) -> dict[str, Any]:
    """§4.3 measurements. `check` (the VRAM guard) runs after each measurement while its
    tensors are still alive, so evaluation peaks count toward G3's free-VRAM clause."""
    check = check or (lambda: None)
    prefill = int(round(cfg.prefill_frac * test.shape[1]))
    model.set_depth(eval_depth(arm, cfg), None)
    modes = ("full",) if arm == "C" else ("full", "terminal")
    nll = {mode: score_continuations(model, test, prefill, mode, device, cfg.eval_batch, check=check)
           for mode in modes}
    result: dict[str, Any] = {"arm": arm, "prefill": prefill, "scored_tokens_per_seq": test.shape[1] - prefill,
                              "eval_depth": model.loop_steps, "nll": {m: v.tolist() for m, v in nll.items()},
                              "domains": domains}
    by_domain = {}
    for d in sorted(set(domains)):
        idx = np.array([x == d for x in domains])
        entry = {f"ppl_{m}": float(np.exp(v[idx].mean())) for m, v in nll.items()}
        if "terminal" in nll:
            entry["delta_kv_ppl"] = entry["ppl_terminal"] / entry["ppl_full"] - 1
        entry["n"] = int(idx.sum())
        by_domain[d] = entry
    result["by_domain"] = by_domain
    if arm != "C":
        n_res = min(cfg.residual_sequences, test.shape[0])
        result["residual_curve"] = residual_curve(model, test[:n_res], cfg.residual_steps, cfg.residual_tol,
                                                  device, cfg.eval_batch)
    model.set_depth(eval_depth(arm, cfg), None)
    serve = model
    if device.type == "cuda":
        import copy

        serve = copy.deepcopy(model).half().train(False)
    check()
    result["kv_memory"] = [kv_memory(serve, m, L, device, cfg.model.vocab_size, check)
                           for m in modes for L in cfg.memory_contexts]
    result["latency"] = [decode_latency(serve, m, b, cfg.latency_prompt, cfg.latency_new_tokens, device,
                                        cfg.model.vocab_size) for m in modes for b in cfg.latency_batches]
    if serve is not model:
        del serve
        torch.cuda.empty_cache()
    return result


# --------------------------------------------------------------------------------------
# Statistics (§4.4) and gates (§5)
# --------------------------------------------------------------------------------------


def bootstrap_ci(stat: Callable[[np.ndarray], np.ndarray], n: int, resamples: int, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI of a statistic of resampled sequence indices. `stat` maps an index matrix
    [resamples, n] to a vector [resamples]."""
    rng = np.random.default_rng(seed)
    vals = []
    for start in range(0, resamples, 1000):
        idx = rng.integers(0, n, size=(min(1000, resamples - start), n))
        vals.append(stat(idx))
    v = np.concatenate(vals)
    return float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))


def _delta_kv(term: np.ndarray, full: np.ndarray) -> float:
    return float(np.exp(term.mean() - full.mean()) - 1.0)


def compute_statistics(nll: dict[str, dict[int, dict[str, np.ndarray]]], resamples: int,
                       seed: int = 0) -> dict[str, Any]:
    """`nll[arm][seed][mode]`: per-sequence mean NLL on the same test sequences (equal token counts).

    Seeds are averaged per test sequence, then bootstrapped over sequences (§4.4)."""
    seeds = sorted(nll["A"].keys())
    avg = {arm: {mode: np.mean([nll[arm][s][mode] for s in seeds], axis=0) for mode in nll[arm][seeds[0]]}
           for arm in ARMS}
    a_t, a_f, b_t, b_f, c_f = avg["A"]["terminal"], avg["A"]["full"], avg["B"]["terminal"], avg["B"]["full"], avg["C"]["full"]
    n = a_t.shape[0]

    def g1_stat(idx: np.ndarray) -> np.ndarray:
        da = np.exp(a_t[idx].mean(1) - a_f[idx].mean(1)) - 1
        db = np.exp(b_t[idx].mean(1) - b_f[idx].mean(1)) - 1
        return da - db

    def g2_stat(idx: np.ndarray) -> np.ndarray:  # log PPL_terminal(A) - log PPL(C)
        return a_t[idx].mean(1) - c_f[idx].mean(1)

    def dka_stat(idx: np.ndarray) -> np.ndarray:
        return np.exp(a_t[idx].mean(1) - a_f[idx].mean(1)) - 1

    g1_ci = bootstrap_ci(g1_stat, n, resamples, seed)
    g2_ci = bootstrap_ci(g2_stat, n, resamples, seed + 1)
    dka_ci = bootstrap_ci(dka_stat, n, resamples, seed + 2)
    per_seed = {}
    for s in seeds:
        da = _delta_kv(nll["A"][s]["terminal"], nll["A"][s]["full"])
        db = _delta_kv(nll["B"][s]["terminal"], nll["B"][s]["full"])
        per_seed[str(s)] = {"delta_kv_A": da, "delta_kv_B": db, "g1_diff": da - db,
                            "g2_log_ppl_diff": float(nll["A"][s]["terminal"].mean() - nll["C"][s]["full"].mean()),
                            "ppl_terminal_A": float(np.exp(nll["A"][s]["terminal"].mean())),
                            "ppl_full_A": float(np.exp(nll["A"][s]["full"].mean())),
                            "ppl_terminal_B": float(np.exp(nll["B"][s]["terminal"].mean())),
                            "ppl_full_B": float(np.exp(nll["B"][s]["full"].mean())),
                            "ppl_C": float(np.exp(nll["C"][s]["full"].mean()))}
    return {"n_sequences": int(n), "seeds": seeds, "resamples": resamples,
            "delta_kv_A": _delta_kv(a_t, a_f), "delta_kv_A_ci95": dka_ci,
            "delta_kv_B": _delta_kv(b_t, b_f),
            "g1_diff": float(g1_stat(np.arange(n)[None])[0]), "g1_diff_ci95": g1_ci,
            "g2_log_ppl_diff": float(g2_stat(np.arange(n)[None])[0]), "g2_log_ppl_diff_ci95": g2_ci,
            "ppl_terminal_A": float(np.exp(a_t.mean())), "ppl_C": float(np.exp(c_f.mean())),
            "per_seed": per_seed}


def evaluate_gates(stats: dict[str, Any], g0: Sequence[bool], memory: dict[str, Any], latency: dict[str, Any],
                   min_free_vram_mib: float | None, gpu_measured: bool) -> dict[str, Any]:
    """§5 gates. `memory`: {"A": {"full": bytes, "terminal": bytes}, ...} at L = 2048 (worst seed).
    `latency`: {"A_terminal_b1": ms, "C_full_b1": ms, "A_terminal_b4_tps": t/s, "C_full_b4_tps": t/s}."""
    g0_pass = bool(g0) and all(g0)
    g1 = stats["g1_diff_ci95"][1] < 0 and stats["delta_kv_A"] <= G1_MAX_DELTA_KV_A
    g2 = stats["g2_log_ppl_diff_ci95"][1] < 0
    compression = memory["A"]["full"] / memory["A"]["terminal"] if memory["A"]["terminal"] else float("inf")
    vram_ok = gpu_measured and min_free_vram_mib is not None and min_free_vram_mib >= MIN_FREE_VRAM_MIB
    g3 = gpu_measured and compression >= G3_MIN_COMPRESSION and vram_ok
    signs_g1 = [v["g1_diff"] < 0 for v in stats["per_seed"].values()]
    signs_g2 = [v["g2_log_ppl_diff"] < 0 for v in stats["per_seed"].values()]
    g4 = all(signs_g1) and all(signs_g2)
    slowdown = latency["A_terminal_b1"] / latency["C_full_b1"]
    g5_caveat = slowdown > G5_MAX_SLOWDOWN_B1 and latency["A_terminal_b4_tps"] <= latency["C_full_b4_tps"]
    gates = {"G0": g0_pass, "G1": bool(g1), "G2": bool(g2), "G3": bool(g3), "G4": bool(g4),
             "G5_latency_caveat": bool(g5_caveat),
             "details": {"compression_A": compression,
                         "compression_B": (memory["B"]["full"] / memory["B"]["terminal"]
                                                 if memory.get("B", {}).get("terminal") else None),
                         "min_free_vram_mib": min_free_vram_mib, "gpu_measured": gpu_measured,
                         "slowdown_A_vs_C_b1": slowdown, "g1_seed_signs": signs_g1, "g2_seed_signs": signs_g2}}
    gates["verdict"] = decide_verdict(gates)
    return gates


def decide_verdict(gates: dict[str, Any]) -> str:
    """§5: MET = G0-G4; NOT_MET = G0 and any of G1-G3 fails; INCONCLUSIVE = G1-G3 pass, G4 fails.
    G0 failing makes the run invalid (the harness refuses to train in that case)."""
    if not gates["G0"]:
        return "INVALID_G0"
    if not (gates["G1"] and gates["G2"] and gates["G3"]):
        return "NOT_MET"
    if not gates["G4"]:
        return "INCONCLUSIVE"
    return "MET"


# --------------------------------------------------------------------------------------
# Time estimate (assumption-driven, not a measurement)
# --------------------------------------------------------------------------------------


def estimate_hours(cfg: HarnessConfig, achieved_tflops: float, arms: Iterable[str] = ARMS,
                   seeds: int = 3) -> dict[str, Any]:
    """Analytic FLOP count (matmuls + attention, 2 FLOPs per MAC, backward = 2x forward of the
    layers inside the backprop window) divided by an *assumed* achieved fp16 throughput."""
    m = cfg.model
    h, f, s = m.hidden_size, m.intermediate_size, cfg.seq_len
    kv = h * m.num_key_value_heads // m.num_attention_heads
    block = 2 * h * h + 2 * h * kv + 3 * h * f  # q,o + k,v + SwiGLU
    attn = 2 * s * h  # QK^T and AV per token, causal half: 2 * (2 * s/2 * h)
    per_block_fwd = 2 * block + attn
    head_fwd = 2 * h * m.vocab_size
    out = {}
    total_s = 0.0
    for arm in arms:
        if arm == "C":
            fwd_blocks, bwd_blocks = 4, 4
        else:
            r = cfg.recurrence  # A: E[R] = R_bar by the budget term
            b = cfg.bptt_window_a if arm == "A" else cfg.bptt_window_b
            fwd_blocks, bwd_blocks = 2 + 2 * r, 2 + 2 * min(b, r)
        inj = 0 if arm == "C" else 2 * h * h  # Part II injector W e, once per recurrence
        n_inj_f, n_inj_b = (0, 0) if arm == "C" else (cfg.recurrence, min(b, cfg.recurrence))
        flops_tok = (fwd_blocks * per_block_fwd + n_inj_f * inj + head_fwd
                     + 2 * (bwd_blocks * per_block_fwd + n_inj_b * inj + head_fwd))
        train_s = flops_tok * cfg.tokens_per_run / (achieved_tflops * 1e12)
        out[arm] = {"gflop_per_token": flops_tok / 1e9, "train_hours_per_run": train_s / 3600}
        total_s += seeds * train_s
    eval_overhead = 0.05  # assumed: evaluation + profiling ~5 % of training time
    return {"achieved_tflops_assumed": achieved_tflops, "per_arm": out, "seeds": seeds,
            "total_hours": total_s * (1 + eval_overhead) / 3600, "eval_overhead_assumed": eval_overhead,
            "tokens_per_run": cfg.tokens_per_run}
