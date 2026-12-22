#!/usr/bin/env python3
"""E17 / JEPA-X3 phase X3-2: trainer and evaluator of docs/E_JEPAX3_GOOD_VIEWS_PREREGISTRATION.md (+ Amendment 1).

Arms A (good views, weighted graph), B (bad views: masked/dropped-span corruptions of one rendering) and C (surface-matched
non-equivalent pairs, from X3-1's arm_c_pairs.jsonl), seeds 1, 2, 3, identical encoder / init / optimizer / steps / batch.
Metrics of section 4.5, statistics of 4.6, gates G1-G4 and the verdict rules of section 5. Choices the text leaves open are
fixed in the constants below and listed in docs/E_JEPAX3_X32_TRAINER_CHOICES.md ("needs owner confirmation").

Real run order (nothing is trained unless every step before it passed):
  X3-0 baseline receipt present -> G0' receipt passes and matches the data -> A3/A4 filter reproduces the G0' counts ->
  val and test >= 96 classes -> CUDA present -> GPU lease held (heartbeat) -> >= 4,300 MiB free VRAM ->
  50-step timing probe (arm A, seed 1, not scored) -> step count chosen and written to disk -> 9 trainings ->
  validation once (checkpoint selection) -> freeze hash -> test once -> statistics -> gates -> verdict.
--smoke runs every phase on CPU with a tiny encoder and a few hundred items; its output is labelled "SMOKE, not a result".
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import re
import threading
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- fixed by the pre-registration / Amendment 1
SCHEMA = "hivemind.e17.x3_2.receipt.v1"
MAX_TOKENS = 512                     # A3: longer renderings are excluded, never truncated
MIN_EVAL_CLASSES = 96                # A3: val or test below this -> NOT RUN
COLLISION_CORES = ("stabilizer-2-v6", "stabilizer-2-v7")  # A4: dropped from TEST only (as scripts/jepax3_g0prime.py)
ARMS = ("A", "B", "C")
SEEDS = (1, 2, 3)
SAME_CLASS_WEIGHT, FAMILY_WEIGHT = 1.0, 0.3   # section 4.2
G1_MIN, G2_MIN, G3_RATIO = 0.10, 0.05, 0.5    # section 5
BOOTSTRAP_RESAMPLES, CI_LEVEL = 10_000, 0.95  # section 4.6
VRAM_FREE_MIN_MIB = 4300                      # AGENTS.md section 1
X3_0_GLOB = "E_JEPAX3_GOODVIEWS_X3_0_BASELINE_*.json"
G0PRIME_RECEIPT = "E_JEPAX3_GOODVIEWS_G0PRIME_2026-12-20.json"

# --------------------------------------------------------------------------- open choices (needs owner confirmation)
SIGREG_LAMBDA = 0.05          # LeJEPA default: loss = (1 - lambda) * pred + lambda * SIGReg, all arms
SIGREG_SLICES = 256           # random unit directions per step (same directions for every arm at a given seed and step)
SIGREG_KNOTS, SIGREG_TMAX = 17, 5.0  # Epps-Pulley quadrature on [-5, 5], weight exp(-t^2 / 2), as LeJEPA's minimal code
LR, BETAS, WEIGHT_DECAY = 5e-4, (0.9, 0.999), 0.05  # AdamW; no decay on biases, LayerNorm and embeddings
WARMUP_FRACTION = 0.10        # linear warm-up over 10 % of the steps, then cosine decay to 0
GRAD_CLIP = 1.0
ARM_A_FAMILY_PROB = 0.5       # arm A: anchor uniform over train renderings; with p 0.5 the positive is a rendering of
                              # another class of the same family instance (loss weight 0.3), else of the same class (1.0)
ARM_B_CORRUPT_FRACTION, ARM_B_SPAN, ARM_B_MASK_PROB = 0.15, 4, 0.5  # per view: spans of 4 tokens covering ~15 %,
                              # replaced by [MASK] with p 0.5, else deleted; the two views are corrupted independently
CANDIDATE_FRACTIONS = (0.25, 0.5, 0.75, 1.0)  # checkpoints scored on validation (one pass, after training)
H3_TRAIN_CIRCUITS = 4096      # train circuits (qasm + python text) used to fit Procrustes and the nuisance probes
SUBSAMPLE_SEED = 20261220     # fixed subsample of those circuits, same for every arm and seed
BOOTSTRAP_SEED = 20261221
PROBE_ITERS, PROBE_LR, PROBE_WD = 300, 0.05, 1e-4  # linear probes: full-batch Adam on standardized embeddings
LEASE_HOLDER = "hivemind-e17-x32"
LEASE_PATH = Path("/mnt/disks/disk-socrateai-local-1/gpu_lease/gpu_lease.py")
LEASE_TTL_S, LEASE_RENEW_S = 1800, 300
CONTEXT_MARGIN_MIB = 512      # CUDA context is not counted by the allocator cap
PAD, UNK, MASK = 0, 1, 2      # compact vocabulary: train-split token ids (Qwen2.5-Coder) remapped after these three


@dataclass(frozen=True)
class Cfg:
    layers: int = 4             # A2: BERT-small class
    hidden: int = 512
    heads: int = 8
    ffn: int = 2048
    dropout: float = 0.1
    max_len: int = MAX_TOKENS
    pairs_per_batch: int = 64   # batch 128 sequences = 64 pairs x 2 views (A2's 15 min/run estimate counts 128 sequences)
    steps_nominal: int = 1500   # A2
    steps_floor: int = 1000
    step_quantum: int = 100
    budget_s: float = 3.0 * 3600
    probe_steps: int = 50
    n_runs: int = len(ARMS) * len(SEEDS)
    bootstrap: int = BOOTSTRAP_RESAMPLES
    save_every: int = 100
    eval_batch: int = 128
    h3_train_circuits: int = H3_TRAIN_CIRCUITS
    vram_check_every: int = 25
    grad_checkpoint: bool = False  # recompute block activations in backward (same math, less VRAM, ~+30 % time)


REAL = Cfg()
SMOKE = Cfg(layers=2, hidden=64, heads=2, ffn=128, pairs_per_batch=8, steps_nominal=40, steps_floor=20, step_quantum=10,
            budget_s=1800.0, probe_steps=5, bootstrap=500, save_every=10, eval_batch=32, h3_train_circuits=64)
SMOKE_TRAIN_PAIRS, SMOKE_EVAL_FAMILIES, SMOKE_CLASSES_PER_FAMILY, SMOKE_RENDERINGS_PER_CLASS = 24, 2, 4, 6


class Abort(RuntimeError):
    """A rule of the pre-registration stops the run; the message goes into the receipt."""


class LeakError(RuntimeError):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


# =========================================================================== data (A3 / A4, exactly as jepax3_g0prime.py)
def filter_views(views: list[dict], lengths: list[int]) -> tuple[list[dict], dict]:
    """Same order as scripts/jepax3_g0prime.py: token limit, classes < 2 renderings, A4 test drop (no recheck after)."""
    tagged = [dict(v, line=i) for i, v in enumerate(views)]
    kept = [v for v, n in zip(tagged, lengths) if n <= MAX_TOKENS]
    per_class = Counter(v["class_id"] for v in kept)
    kept = [v for v in kept if per_class[v["class_id"]] >= 2]
    test_collision = sorted({v["family"] for v in kept if v["split"] == "test" and v["family"] in COLLISION_CORES})
    kept = [v for v in kept if not (v["split"] == "test" and v["family"] in COLLISION_CORES)]
    splits = {}
    for s in ("train", "val", "test"):
        before = [v for v in views if v["split"] == s]
        after = [v for v in kept if v["split"] == s]
        splits[s] = {"renderings_before": len(before), "renderings_after": len(after),
                     "classes_before": len({v["class_id"] for v in before}),
                     "classes_after": len({v["class_id"] for v in after}),
                     "families_after": len({v["family"] for v in after})}
    report = {"max_tokens": MAX_TOKENS, "excluded_over_limit": sum(n > MAX_TOKENS for n in lengths),
              "test_family_dropped": test_collision, "splits": splits}
    return kept, report


def check_splits(views: list[dict]) -> dict:
    """No class, family instance or rendering text may appear in two splits (section 4.4). Raises LeakError."""
    sets = {k: defaultdict(set) for k in ("class_id", "family", "text")}
    for v in views:
        for k in sets:
            sets[k][v[k]].add(v["split"])
    leaks = {k: sorted(x for x, s in d.items() if len(s) > 1)[:5] for k, d in sets.items()}
    if any(leaks.values()):
        raise LeakError(f"split leak: {leaks}")
    return {"leak_free": True}


def map_arm_c(pairs: list[dict], views: list[dict]) -> tuple[np.ndarray, dict]:
    """X3-1 pair indices are lines of the UNFILTERED views.jsonl; keep pairs whose two ends survived the filter."""
    pos = {v["line"]: i for i, v in enumerate(views)}
    out, lost = [], 0
    for p in pairs:
        a, b = pos.get(p["a"]), pos.get(p["b"])
        if a is None or b is None:
            lost += 1
            continue
        va, vb = views[a], views[b]
        if va["split"] != "train" or vb["split"] != "train":
            raise LeakError(f"arm C pair outside train: lines {p['a']}, {p['b']}")
        if va["class_id"] == vb["class_id"]:
            raise ValueError(f"arm C pair inside one class: lines {p['a']}, {p['b']}")
        out.append((a, b))
    arr = np.asarray(out, dtype=np.int64).reshape(-1, 2)
    return arr, {"pairs_in_file": len(pairs), "pairs_kept": len(out), "pairs_lost_to_filter": lost}


def smoke_subset(views: list[dict], pairs: list[dict]) -> list[dict]:
    """A few hundred TRAIN items only: classes of the first arm-C pairs for training, and a few other train family
    instances relabelled as pseudo-val / pseudo-test. The real val and test splits are never used in smoke mode
    (section 4.4: test is scored once, after freezing)."""
    pos = {v["line"]: i for i, v in enumerate(views)}
    keep_lines, classes = set(), []
    for p in pairs:
        if p["a"] in pos and p["b"] in pos:
            keep_lines |= {p["a"], p["b"]}
            classes += [views[pos[p["a"]]]["class_id"], views[pos[p["b"]]]["class_id"]]
            if len(keep_lines) >= 2 * SMOKE_TRAIN_PAIRS:
                break
    used_fams = {views[pos[line]]["family"] for line in keep_lines}
    spare = sorted({v["family"] for v in views if v["split"] == "train"} - used_fams)
    relabel = {f: s for s, fams in (("val", spare[:SMOKE_EVAL_FAMILIES]),
                                    ("test", spare[SMOKE_EVAL_FAMILIES:2 * SMOKE_EVAL_FAMILIES])) for f in fams}
    for f in relabel:
        classes += sorted({v["class_id"] for v in views if v["family"] == f})[:SMOKE_CLASSES_PER_FAMILY]
    wanted, taken, out = set(classes), Counter(), []
    for v in views:  # anchors first so they are never cut by the cap
        if v["line"] in keep_lines:
            out.append(v)
            taken[v["class_id"]] += 1
    for v in views:
        if v["class_id"] in wanted and v["line"] not in keep_lines and taken[v["class_id"]] < SMOKE_RENDERINGS_PER_CLASS:
            out.append(v)
            taken[v["class_id"]] += 1
    if any(v["split"] != "train" for v in out):
        raise LeakError("smoke subset touched the real val/test split")
    out = [dict(v, split=relabel.get(v["family"], "train"), smoke_from="train") for v in out]
    return sorted(out, key=lambda v: v["line"])


def build_vocab(views: list[dict]) -> dict[int, int]:
    """Compact vocabulary from TRAIN token ids only; val/test ids never seen in train map to UNK."""
    ids = sorted({t for v in views if v["split"] == "train" for t in v["raw"]})
    return {t: i + 3 for i, t in enumerate(ids)}


@dataclass
class Data:
    views: list[dict]
    ids: list[np.ndarray]
    split_pos: dict[str, np.ndarray]
    arm_c: np.ndarray
    vocab_size: int
    report: dict


def prepare_data(views_raw: list[dict], raw_tokens: list[list[int]], pairs_raw: list[dict], smoke: bool) -> Data:
    kept, filt = filter_views(views_raw, [len(t) for t in raw_tokens])
    for v in kept:
        v["raw"] = raw_tokens[v["line"]]
    if smoke:
        kept = smoke_subset(kept, pairs_raw)
        train_lines = {v["line"] for v in kept if v["split"] == "train"}
        pairs_raw = [p for p in pairs_raw if p["a"] in train_lines and p["b"] in train_lines]
    leak = check_splits(kept)
    arm_c, c_rep = map_arm_c(pairs_raw, kept)
    vocab = build_vocab(kept)
    ids = [np.asarray([vocab.get(t, UNK) for t in v["raw"]], dtype=np.int64) for v in kept]
    split_pos = {s: np.asarray([i for i, v in enumerate(kept) if v["split"] == s], dtype=np.int64)
                 for s in ("train", "val", "test")}
    used = {s: {"renderings": len(p), "classes": len({kept[i]["class_id"] for i in p})} for s, p in split_pos.items()}
    unk = {s: float(np.mean([np.mean(ids[i] == UNK) for i in p])) if len(p) else 0.0 for s, p in split_pos.items()}
    return Data(kept, ids, split_pos, arm_c, len(vocab) + 3,
                {"filter": filt, "used": used, "leak_check": leak, "arm_c": c_rep, "vocab_size": len(vocab) + 3,
                 "unk_token_rate": unk, "smoke_subset": smoke})


def tokenize_qwen(tokenizer_path: Path, texts: list[str]) -> list[list[int]]:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_path))
    return [e.ids for e in tok.encode_batch(texts, add_special_tokens=False)]


def read_jsonl(p: Path) -> list[dict]:
    with p.open() as f:
        return [json.loads(line) for line in f]


# =========================================================================== nuisance labels (section 4.5)
def gate_set_label(v: dict) -> str:
    head = v["prov"].split("-")[0]
    return head if head in ("ibm", "u_cz", "rot_cx") else "native"


def style_label(v: dict) -> str:
    t = v["text"]
    if v["lang"] == "python":
        m = re.search(r"^(\w+) = QuantumCircuit", t, re.MULTILINE)
        return f"python|{m.group(1) if m else '?'}"
    reg = re.search(r"qreg (\w+)\[", t)
    sep = re.search(r"\],( ?)\w+\[", t)
    joiner = "nl" if "\n" in t else "sp"
    return f"qasm|{reg.group(1) if reg else '?'}|{'na' if sep is None else repr(sep.group(1))}|{joiner}"


# =========================================================================== pair samplers (arms)
ARM_CODE = {"A": 11, "B": 22, "C": 33}


class PairSampler:
    """Batch of a step depends only on (arm, seed, step): resuming needs no sampler state."""

    def __init__(self, arm: str, data: Data, seed: int, pairs_per_batch: int):
        self.arm, self.data, self.seed, self.p = arm, data, seed, pairs_per_batch
        tr = data.split_pos["train"]
        self.train = tr
        self.by_class: dict[str, list[int]] = defaultdict(list)
        fam_classes: dict[str, set] = defaultdict(set)
        for i in tr:
            v = data.views[i]
            self.by_class[v["class_id"]].append(int(i))
            fam_classes[v["family"]].add(v["class_id"])
        self.fam_classes = {f: sorted(c) for f, c in fam_classes.items()}
        if arm == "C" and len(data.arm_c) == 0:
            raise Abort("arm C has no pair left after the filter")

    def _rng(self, step: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, ARM_CODE[self.arm], step])

    def batch(self, step: int) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        rng, ids, views = self._rng(step), self.data.ids, self.data.views
        a_seqs, b_seqs, w = [], [], []
        for _ in range(self.p):
            if self.arm == "C":
                a, b = self.data.arm_c[rng.integers(len(self.data.arm_c))]
                a_seqs.append(ids[a]), b_seqs.append(ids[b]), w.append(1.0)
                continue
            a = int(self.train[rng.integers(len(self.train))])
            if self.arm == "B":
                a_seqs.append(corrupt(ids[a], rng)), b_seqs.append(corrupt(ids[a], rng)), w.append(1.0)
                continue
            va = views[a]
            others = [c for c in self.fam_classes[va["family"]] if c != va["class_id"]]
            if others and rng.random() < ARM_A_FAMILY_PROB:
                cls = others[rng.integers(len(others))]
                cand, weight = self.by_class[cls], FAMILY_WEIGHT
            else:
                cand, weight = [j for j in self.by_class[va["class_id"]] if j != a], SAME_CLASS_WEIGHT
            b = cand[rng.integers(len(cand))]
            a_seqs.append(ids[a]), b_seqs.append(ids[b]), w.append(weight)
        return a_seqs, b_seqs, np.asarray(w, dtype=np.float32)


def corrupt(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Arm B view: spans of ARM_B_SPAN tokens covering ~ARM_B_CORRUPT_FRACTION, masked or dropped."""
    n = len(seq)
    hit = np.zeros(n, dtype=bool)
    for _ in range(max(1, math.ceil(ARM_B_CORRUPT_FRACTION * n / ARM_B_SPAN))):
        s = int(rng.integers(max(1, n - ARM_B_SPAN + 1)))
        hit[s:s + ARM_B_SPAN] = True
    if rng.random() < ARM_B_MASK_PROB:
        out = seq.copy()
        out[hit] = MASK
        return out
    out = seq[~hit]
    return out if len(out) else seq[:1].copy()


def collate(seqs: list[np.ndarray]):
    import torch
    L = max(len(s) for s in seqs)
    x = np.full((len(seqs), L), PAD, dtype=np.int64)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = s
    t = torch.from_numpy(x)
    return t, t != PAD


# =========================================================================== encoder, SIGReg, loss
def build_model(seed: int, cfg: Cfg, vocab_size: int):
    import torch
    import torch.nn.functional as F
    import torch.utils.checkpoint
    from torch import nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(cfg.hidden), nn.LayerNorm(cfg.hidden)
            self.qkv, self.out = nn.Linear(cfg.hidden, 3 * cfg.hidden), nn.Linear(cfg.hidden, cfg.hidden)
            self.ff1, self.ff2 = nn.Linear(cfg.hidden, cfg.ffn), nn.Linear(cfg.ffn, cfg.hidden)
            self.drop = nn.Dropout(cfg.dropout)

        def forward(self, x, keep):
            B, L, D = x.shape
            q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, cfg.heads, D // cfg.heads).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :],
                                               dropout_p=cfg.dropout if self.training else 0.0)
            x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, L, D)))
            return x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(self.ln2(x))))))

    class Encoder(nn.Module):
        """Pre-LN Transformer, mean pooling over non-pad tokens; no projector, no predictor head."""

        def __init__(self):
            super().__init__()
            self.tok, self.pos = nn.Embedding(vocab_size, cfg.hidden), nn.Embedding(cfg.max_len, cfg.hidden)
            self.drop = nn.Dropout(cfg.dropout)
            self.blocks = nn.ModuleList(Block() for _ in range(cfg.layers))
            self.ln = nn.LayerNorm(cfg.hidden)

        def forward(self, x, keep):
            h = self.drop(self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))[None])
            for blk in self.blocks:
                if cfg.grad_checkpoint and self.training:
                    h = torch.utils.checkpoint.checkpoint(blk, h, keep, use_reentrant=False)
                else:
                    h = blk(h, keep)
            h = self.ln(h).float()
            m = keep.unsqueeze(-1).float()
            return (h * m).sum(1) / m.sum(1).clamp_min(1.0)

    torch.manual_seed(seed)  # identical init per seed in every arm: nothing random runs before this in a training run
    model = Encoder()
    for mod in model.modules():
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            nn.init.normal_(mod.weight, std=0.02)
        if isinstance(mod, nn.Linear):
            nn.init.zeros_(mod.bias)
    return model


def state_hash(model) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def sigreg_directions(dim: int, seed: int, step: int):
    import torch
    g = torch.Generator().manual_seed(int(seed) * 1_000_003 + int(step))
    a = torch.randn(dim, SIGREG_SLICES, generator=g)
    return a / a.norm(dim=0, keepdim=True)


def sigreg(z, directions):
    """Epps-Pulley statistic on random 1-D projections against N(0, 1) (LeJEPA's SIGReg), in fp32."""
    import torch
    z = z.float()
    t = torch.linspace(-SIGREG_TMAX, SIGREG_TMAX, SIGREG_KNOTS, device=z.device)
    w = torch.exp(-0.5 * t * t)
    xt = (z @ directions.to(z.device)).unsqueeze(-1) * t
    err = (torch.cos(xt).mean(0) - w).square() + torch.sin(xt).mean(0).square()
    return (torch.trapezoid(err * w, t, dim=-1) * z.shape[0]).mean()


def jepa_loss(za, zb, weights, directions):
    """(1 - lambda) * weighted LeJEPA prediction term + lambda * SIGReg; identical form in all arms."""
    za, zb = za.float(), zb.float()
    w = weights.to(za.device)
    center = 0.5 * (za + zb)
    pred_i = 0.5 * ((za - center).square().mean(-1) + (zb - center).square().mean(-1))
    pred = (w * pred_i).sum() / w.sum()
    sig = 0.5 * (sigreg(za, directions) + sigreg(zb, directions))
    return (1 - SIGREG_LAMBDA) * pred + SIGREG_LAMBDA * sig, pred.detach(), sig.detach()


def lr_factor(step: int, total: int) -> float:
    warm = max(1, round(WARMUP_FRACTION * total))
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def make_optimizer(model, total_steps: int):
    import torch
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and not n.startswith(("tok.", "pos."))]
    rest = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and not n.startswith(("tok.", "pos.")))]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": rest, "weight_decay": 0.0}],
                            lr=LR, betas=BETAS)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total_steps))
    return opt, sched


# =========================================================================== GPU guards
def vram_guard(device) -> dict:
    import torch
    if device.type != "cuda":
        return {}
    free, total = torch.cuda.mem_get_info(device)
    free_mib, total_mib = free / 2**20, total / 2**20
    if free_mib < VRAM_FREE_MIN_MIB:
        raise Abort(f"VRAM guard: {free_mib:.0f} MiB free < {VRAM_FREE_MIN_MIB} MiB")
    return {"free_mib": round(free_mib), "total_mib": round(total_mib)}


def cap_allocator(device) -> dict:
    """Our allocator may never take memory that would leave < 4,300 MiB free (plus the CUDA context margin)."""
    import torch
    info = vram_guard(device)
    usable = info["free_mib"] - VRAM_FREE_MIN_MIB - CONTEXT_MARGIN_MIB
    if usable <= 1024:
        raise Abort(f"VRAM guard: only {usable:.0f} MiB usable after keeping {VRAM_FREE_MIN_MIB} MiB free")
    torch.cuda.set_per_process_memory_fraction(usable / info["total_mib"], device)
    return info | {"allocator_cap_mib": round(usable)}


class Lease:
    """Shared T4 lease, held for the whole run; a heartbeat renews it before the 1800 s TTL runs out."""

    def __init__(self, lease_path: Path, purpose: str):
        spec = importlib.util.spec_from_file_location("gpu_lease", lease_path)
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        self.purpose, self.lost, self._stop = purpose, False, threading.Event()

    def __enter__(self):
        if not self.mod.wait_and_acquire(LEASE_HOLDER, self.purpose, LEASE_TTL_S, timeout_s=3600, pid=os.getpid()):
            raise Abort(f"GPU lease not acquired: {self.mod.status()}")
        self._t = threading.Thread(target=self._beat, daemon=True)
        self._t.start()
        return self

    def _beat(self):
        while not self._stop.wait(LEASE_RENEW_S):
            if not self.mod.try_acquire(LEASE_HOLDER, self.purpose, LEASE_TTL_S, pid=os.getpid()):
                self.lost = True

    def check(self):
        if self.lost:
            raise Abort("GPU lease lost during the run")

    def __exit__(self, *exc):
        self._stop.set()
        self.mod.release(LEASE_HOLDER)


# =========================================================================== training
def _amp(device):
    import torch
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)  # T4: fp16 autocast, fp32 master weights; never bf16
    return contextlib.nullcontext()


def train_steps(model, opt, sched, scaler, sampler, device, start: int, stop: int, total: int, seed: int,
                on_step=None) -> dict:
    import torch
    model.train()
    tokens, last = 0, {}
    for step in range(start, stop):
        a, b, w = sampler.batch(step)
        x, keep = collate(a + b)
        x, keep = x.to(device), keep.to(device)
        with _amp(device):
            z = model(x, keep)
        loss, pred, sig = jepa_loss(z[:len(a)], z[len(a):], torch.from_numpy(w), sigreg_directions(z.shape[1], seed, step))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(opt)
        scaler.update()
        sched.step()
        ntok = int(keep.sum())
        tokens += ntok
        last = {"loss": float(loss.detach()), "pred": float(pred), "sigreg": float(sig)}
        if on_step:
            on_step(step + 1, last, ntok)
    return {"tokens": tokens, **last}


def _rng_state(device):
    import torch
    st = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        st["cuda"] = torch.cuda.get_rng_state(device)
    return st


def _set_rng_state(st, device):
    import torch
    torch.set_rng_state(st["cpu"])
    if "cuda" in st and device.type == "cuda":
        torch.cuda.set_rng_state(st["cuda"], device)


def candidate_steps(steps: int) -> list[int]:
    return sorted({max(1, round(f * steps)) for f in CANDIDATE_FRACTIONS})


def train_run(arm: str, seed: int, data: Data, cfg: Cfg, steps: int, run_dir: Path, device, guard=None, log=print) -> dict:
    """Resumable: full checkpoint every cfg.save_every steps; candidates saved as weights only."""
    import torch
    done = run_dir / "done.json"
    if done.exists():
        return json.loads(done.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(seed, cfg, data.vocab_size)
    init_hash = state_hash(model)
    model.to(device)
    sampler = PairSampler(arm, data, seed, cfg.pairs_per_batch)
    opt, sched = make_optimizer(model, steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    ck, start, acc = run_dir / "last.pt", 0, {"tokens": 0, "wall_s": 0.0, "nonfinite_steps": 0}
    if ck.exists():
        st = torch.load(ck, map_location=device, weights_only=False)
        if st["steps"] != steps or st["init_hash"] != init_hash:
            raise Abort(f"{run_dir}: checkpoint was made for another step count or init")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        _set_rng_state(st["rng"], device)
        start, acc = st["step"], st["acc"]
        log(f"[{arm}{seed}] resumed at step {start}")
    cands = set(candidate_steps(steps))
    clock = {"t": time.time()}

    def on_step(s, last, ntok):
        now = time.time()
        acc["wall_s"] += now - clock["t"]
        clock["t"] = now
        acc["tokens"] += ntok
        if not math.isfinite(last["loss"]):
            acc["nonfinite_steps"] += 1
        if guard and s % cfg.vram_check_every == 0:
            guard()
        if s in cands:
            torch.save(model.state_dict(), run_dir / f"cand_{s:05d}.pt")
        if s % cfg.save_every == 0 or s == steps:
            tmp = run_dir / "last.pt.tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "rng": _rng_state(device), "step": s, "steps": steps,
                        "init_hash": init_hash, "acc": dict(acc)}, tmp)
            tmp.replace(ck)
            log(f"[{arm}{seed}] step {s}/{steps} loss {last['loss']:.4f} pred {last['pred']:.4f} "
                f"sigreg {last['sigreg']:.3f} tokens {acc['tokens']}")

    res = train_steps(model, opt, sched, scaler, sampler, device, start, steps, steps, seed, on_step)
    out = {"arm": arm, "seed": seed, "steps": steps, "init_hash": init_hash, "resumed_from": start,
           "tokens_total": acc["tokens"], "wall_s": acc["wall_s"], "nonfinite_steps": acc["nonfinite_steps"],
           "final": {k: res.get(k) for k in ("loss", "pred", "sigreg")}, "candidates": sorted(cands)}
    write_json(done, out)
    return out


# =========================================================================== evaluation (section 4.5)
def encode(model, seqs: list[np.ndarray], device, batch: int) -> np.ndarray:
    import torch
    model.train(False)  # inference mode (the repo's scanner flags the other spelling)
    order = np.argsort([len(s) for s in seqs], kind="stable")
    out = np.zeros((len(seqs), model.ln.normalized_shape[0]), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            x, keep = collate([seqs[j] for j in idx])
            with _amp(device):
                z = model(x.to(device), keep.to(device))
            out[idx] = z.float().cpu().numpy()
    return out


def _unit(e: np.ndarray) -> np.ndarray:
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)


def retrieval_per_class(emb: np.ndarray, classes: list[str]) -> dict[str, dict[str, float]]:
    """Each rendering queries all other renderings of the split; hit = a rendering of the same class.
    R@1 / R@5 / MRR per query, then averaged inside each class (the class is the bootstrap unit)."""
    e = _unit(emb.astype(np.float64))
    sim = e @ e.T
    np.fill_diagonal(sim, -np.inf)
    lab = np.unique(np.asarray(classes), return_inverse=True)[1]
    order = np.argsort(-sim, axis=1, kind="stable")
    same = lab[order] == lab[:, None]
    same[:, -1] = False  # the last column is the query itself (similarity -inf)
    if not same.any(axis=1).all():
        raise ValueError("a class has a single rendering in this split")
    first = np.argmax(same, axis=1)
    r1, r5, rr = (first == 0).astype(float), (first < 5).astype(float), 1.0 / (first + 1)
    out: dict[str, list] = defaultdict(list)
    for i, c in enumerate(classes):
        out[c].append((r1[i], r5[i], rr[i]))
    return {c: dict(zip(("r1", "r5", "mrr"), np.mean(v, axis=0).tolist())) for c, v in sorted(out.items())}


def procrustes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Orthogonal W minimising ||x W - y||_F."""
    u, _, vt = np.linalg.svd(x.T @ y)
    return u @ vt


def h3_per_class(test_q: np.ndarray, test_q_keys: list[tuple], test_p: np.ndarray, test_p_keys: list[tuple],
                 w: np.ndarray) -> dict[str, dict[str, float]]:
    """qasm rendering (rotated by W) queries all test python renderings.
    h3_circuit: top-1 is the python text of the same circuit (H3 as worded); h3_class: top-1 is of the same class."""
    sim = _unit(_unit(test_q) @ w) @ _unit(test_p).T
    top = np.argmax(sim, axis=1)
    out: dict[str, list] = defaultdict(list)
    for i, key in enumerate(test_q_keys):
        hit = test_p_keys[top[i]]
        out[key[0]].append((float(hit == key), float(hit[0] == key[0])))
    return {c: dict(zip(("h3_circuit", "h3_class"), np.mean(v, axis=0).tolist())) for c, v in sorted(out.items())}


def rankme(emb: np.ndarray) -> float:
    s = np.linalg.svd(emb.astype(np.float64), compute_uv=False)
    p = s / max(s.sum(), 1e-12) + 1e-7
    return float(np.exp(-(p * np.log(p)).sum()))


def linear_probe(xtr: np.ndarray, ytr: list[str], xte: np.ndarray, yte: list[str], seed: int = SUBSAMPLE_SEED) -> dict:
    import torch
    labels = sorted(set(ytr))
    idx = {c: i for i, c in enumerate(labels)}
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    a = torch.tensor((xtr - mu) / sd, dtype=torch.float32)
    b = torch.tensor((xte - mu) / sd, dtype=torch.float32)
    y = torch.tensor([idx[c] for c in ytr])
    g = torch.Generator().manual_seed(seed)
    lin = torch.nn.Linear(a.shape[1], len(labels))
    with torch.no_grad():
        lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.01)
        lin.bias.zero_()
    opt = torch.optim.Adam(lin.parameters(), lr=PROBE_LR, weight_decay=PROBE_WD)
    for _ in range(PROBE_ITERS):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(lin(a), y).backward()
        opt.step()
    with torch.no_grad():
        pred = lin(b).argmax(1).tolist()
    acc = float(np.mean([labels[p] == t for p, t in zip(pred, yte)]))
    majority = Counter(ytr).most_common(1)[0][0]
    return {"accuracy": acc, "majority_baseline": float(np.mean([t == majority for t in yte])), "n_labels": len(labels)}


def h3_train_subset(data: Data, n_circuits: int) -> tuple[list[int], list[int]]:
    """Fixed sample of train circuits having both renderings; returns aligned qasm and python positions."""
    by_key: dict[tuple, dict] = defaultdict(dict)
    for i in data.split_pos["train"]:
        v = data.views[i]
        by_key[(v["class_id"], v["circuit"])][v["lang"]] = int(i)
    keys = sorted(k for k, d in by_key.items() if len(d) == 2)
    rng = np.random.default_rng(SUBSAMPLE_SEED)
    pick = sorted(rng.choice(len(keys), size=min(n_circuits, len(keys)), replace=False).tolist())
    return [by_key[keys[i]]["qasm"] for i in pick], [by_key[keys[i]]["python"] for i in pick]


def evaluate_test(model, data: Data, cfg: Cfg, device) -> dict:
    pos = data.split_pos["test"]
    views = [data.views[i] for i in pos]
    emb = encode(model, [data.ids[i] for i in pos], device, cfg.eval_batch)
    per_class = retrieval_per_class(emb, [v["class_id"] for v in views])
    tq, tp = h3_train_subset(data, cfg.h3_train_circuits)
    etq = encode(model, [data.ids[i] for i in tq], device, cfg.eval_batch)
    etp = encode(model, [data.ids[i] for i in tp], device, cfg.eval_batch)
    w = procrustes(_unit(etq), _unit(etp))
    q_rows = [k for k, v in enumerate(views) if v["lang"] == "qasm"]
    p_rows = [k for k, v in enumerate(views) if v["lang"] == "python"]
    p_keys = [(views[k]["class_id"], views[k]["circuit"]) for k in p_rows]
    has_p = set(p_keys)
    q_rows = [k for k in q_rows if (views[k]["class_id"], views[k]["circuit"]) in has_p]
    h3 = h3_per_class(emb[q_rows], [(views[k]["class_id"], views[k]["circuit"]) for k in q_rows], emb[p_rows], p_keys, w)
    for c, d in per_class.items():
        d.update(h3.get(c, {"h3_circuit": float("nan"), "h3_class": float("nan")}))
    tr_views = [data.views[i] for i in tq + tp]
    tr_emb = np.concatenate([etq, etp])
    probes = {name: linear_probe(tr_emb, [fn(v) for v in tr_views], emb, [fn(v) for v in views])
              for name, fn in (("gate_set", gate_set_label), ("style", style_label))}
    probes["mean_accuracy"] = float(np.mean([probes["gate_set"]["accuracy"], probes["style"]["accuracy"]]))
    return {"per_class": per_class, "rankme": rankme(emb), "nuisance_probe": probes,
            "h3_train_circuits": len(tq), "n_test_renderings": len(pos), "n_h3_queries": len(q_rows)}


def macro(per_class: dict, key: str) -> float:
    vals = [d[key] for d in per_class.values() if not math.isnan(d[key])]
    return float(np.mean(vals)) if vals else float("nan")


# =========================================================================== statistics and gates (sections 4.6 and 5)
def bootstrap(per_arm: dict[str, np.ndarray], resamples: int, seed: int = BOOTSTRAP_SEED) -> dict:
    """per_arm[arm] = per-class value (already averaged over the 3 seeds), classes aligned across arms."""
    n = len(next(iter(per_arm.values())))
    idx = np.random.default_rng(seed).integers(0, n, size=(resamples, n))
    lo, hi = (1 - CI_LEVEL) / 2 * 100, (1 + CI_LEVEL) / 2 * 100

    def ci(x):
        bs = np.nanmean(x[idx], axis=1)
        return {"mean": float(np.nanmean(x)), "ci95": [float(np.percentile(bs, lo)), float(np.percentile(bs, hi))]}
    out = {f"arm_{a}": ci(v) for a, v in per_arm.items()}
    for other in ("B", "C"):
        if "A" in per_arm and other in per_arm:
            out[f"A_minus_{other}"] = ci(per_arm["A"] - per_arm[other])
    return out


def choose_steps(sec_per_step: float, eval_sec_per_run: float, cfg: Cfg) -> tuple[int | None, list[dict]]:
    """A2: keep the nominal steps if 9 runs fit the budget, else the largest multiple of 100 that fits; floor 1000,
    below it None (NOT RUN). Never more than the nominal count. Evaluation time is part of the projection."""
    table = []
    for s in range(cfg.steps_nominal, cfg.steps_floor - 1, -cfg.step_quantum):
        proj = cfg.n_runs * (s * sec_per_step + eval_sec_per_run)
        table.append({"steps": s, "projected_s": round(proj, 1)})
        if proj <= cfg.budget_s:
            return s, table
    return None, table


def gates(stats: dict, per_seed_r1: dict[str, dict[int, float]], rank: dict[str, float]) -> dict:
    ab, ac = stats["r1"]["A_minus_B"], stats["r1"]["A_minus_C"]
    signs = {s: per_seed_r1["A"][s] - per_seed_r1["B"][s] for s in sorted(per_seed_r1["A"])}
    return {
        "G1": {"pass": ab["mean"] >= G1_MIN and ab["ci95"][0] > 0, "diff": ab["mean"], "ci95": ab["ci95"], "min": G1_MIN},
        "G2": {"pass": ac["mean"] >= G2_MIN and ac["ci95"][0] > 0, "diff": ac["mean"], "ci95": ac["ci95"], "min": G2_MIN},
        "G3": {"pass": rank["A"] >= G3_RATIO * rank["B"], "rankme_A": rank["A"], "rankme_B": rank["B"]},
        "G4": {"pass": all(d > 0 for d in signs.values()), "per_seed_A_minus_B": signs},
    }


def verdict(g0_ok: bool, x3_0_ok: bool, g: dict | None) -> str:
    """Section 5 (+ A1, A3, A5): NOT RUN / NOT_MET / INCONCLUSIVE / MET."""
    if not (g0_ok and x3_0_ok) or g is None:
        return "NOT_RUN"
    if not (g["G1"]["pass"] and g["G2"]["pass"]):
        return "NOT_MET"
    if not (g["G3"]["pass"] and g["G4"]["pass"]):
        return "INCONCLUSIVE"
    return "MET"


# =========================================================================== preconditions
def check_x3_0(repo: Path) -> dict:
    hits = sorted((repo / "artifacts" / "experiments").glob(X3_0_GLOB))
    ok = []
    for h in hits:
        with contextlib.suppress(json.JSONDecodeError, OSError):
            d = json.loads(h.read_text())
            # only a complete baseline counts: rescore_jepa_x_bio_quantum.py writes {"partial": true, ...} after each seed
            if isinstance(d, dict) and d.get("verdict") == "BASELINE_RECORDED" and not d.get("partial"):
                ok.append(h.name)
    return {"pass": bool(ok), "receipts": ok, "glob": f"artifacts/experiments/{X3_0_GLOB}"}


def check_g0prime(receipt_path: Path, views_path: Path, tokenizer_path: Path, filt: dict | None = None) -> dict:
    if not receipt_path.exists():
        return {"pass": False, "reason": f"missing {receipt_path}"}
    r = json.loads(receipt_path.read_text())
    out = {"receipt": receipt_path.name, "receipt_verdict": r.get("verdict"),
           "delta_prime": r.get("g0_prime", {}).get("delta_prime"),
           "views_sha256_match": r.get("views_sha256") == sha256_file(views_path),
           "tokenizer_sha256_match": r.get("tokenizer_sha256") == sha256_file(tokenizer_path)}
    if filt is not None:
        out["split_counts_match"] = all(
            r["splits"][s][k] == filt["splits"][s][k] for s in ("train", "val", "test")
            for k in ("renderings_after", "classes_after")) and r["a4"]["test_family_dropped"] == filt["test_family_dropped"]
    out["pass"] = (out["receipt_verdict"] == "G0_PRIME_PASS" and r["g0_prime"]["gate"]["pass"] and out["views_sha256_match"]
                   and out["tokenizer_sha256_match"] and out.get("split_counts_match", True))
    return out


# =========================================================================== orchestration
class Run:
    def __init__(self, args, cfg: Cfg, smoke: bool):
        self.args, self.cfg, self.smoke = args, cfg, smoke
        self.out = Path(args.out) / "smoke" if smoke else Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.receipt: dict = {"schema": SCHEMA, "mode": "SMOKE, not a result" if smoke else "real",
                              "prereg": "docs/E_JEPAX3_GOOD_VIEWS_PREREGISTRATION.md + Amendment 1",
                              "config": asdict(cfg), "constants": open_choices(), "started": time.strftime("%FT%T%z")}
        self.logf = (self.out / "log.txt").open("a")

    def log(self, msg: str) -> None:
        line = f"{time.strftime('%T')} {msg}"
        print(line, flush=True)
        self.logf.write(line + "\n")
        self.logf.flush()

    def finish(self, verdict_: str, reason: str | None = None, publish: bool = True) -> dict:
        self.receipt["verdict"] = ("SMOKE_" + verdict_) if self.smoke else verdict_
        if reason:
            self.receipt["reason"] = reason
        self.receipt["finished"] = time.strftime("%FT%T%z")
        body = json.dumps(self.receipt, sort_keys=True, default=str).encode()
        self.receipt["receipt_sha256"] = sha256_bytes(body)
        write_json(self.out / "receipt.json", self.receipt)
        if self.args.receipt and not self.smoke and publish:
            write_json(Path(self.args.receipt), self.receipt)
        self.log(f"verdict: {self.receipt['verdict']}" + (f" ({reason})" if reason else ""))
        return self.receipt

    # ------------------------------------------------------------------ phases
    def load(self, tokenize) -> Data:
        d = Path(self.args.data)
        views_raw, pairs_raw = read_jsonl(d / "views.jsonl"), read_jsonl(d / "arm_c_pairs.jsonl")
        raw = tokenize([v["text"] for v in views_raw])
        data = prepare_data(views_raw, raw, pairs_raw, self.smoke)
        self.receipt["data"] = data.report | {"views_sha256": sha256_file(d / "views.jsonl"),
                                              "arm_c_pairs_sha256": sha256_file(d / "arm_c_pairs.jsonl"),
                                              "classes_sha256": sha256_file(d / "classes.jsonl")}
        return data

    def probe(self, data: Data, device, guard) -> dict:
        """A2: 50 steps of arm A seed 1 (not scored, nothing saved) and an encode-throughput sample; written once."""
        import torch
        path = self.out / "probe.json"
        if path.exists():  # recorded once (A2); the step count never changes after it, even if flags changed
            prev = json.loads(path.read_text())
            if prev.get("grad_checkpoint") != self.cfg.grad_checkpoint:
                self.receipt["probe_note"] = (f"probe recorded with grad_checkpoint={prev.get('grad_checkpoint')}, "
                                              f"run uses {self.cfg.grad_checkpoint}; steps kept as recorded")
            return prev
        model = build_model(1, self.cfg, data.vocab_size).to(device)
        opt, sched = make_optimizer(model, self.cfg.steps_nominal)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        sampler = PairSampler("A", data, 1, self.cfg.pairs_per_batch)
        sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
        sync()
        t0 = time.time()
        res = train_steps(model, opt, sched, scaler, sampler, device, 0, self.cfg.probe_steps, self.cfg.steps_nominal, 1)
        sync()
        train_s = time.time() - t0
        guard()
        sample = [data.ids[i] for i in data.split_pos["val"][:4 * self.cfg.eval_batch]]
        t1 = time.time()
        encode(model, sample, device, self.cfg.eval_batch)
        sync()
        enc_per_seq = (time.time() - t1) / max(1, len(sample))
        n_eval = (len(data.split_pos["val"]) * len(CANDIDATE_FRACTIONS) + len(data.split_pos["test"])
                  + 2 * min(self.cfg.h3_train_circuits, len(data.split_pos["train"]) // 2))
        sps = train_s / self.cfg.probe_steps
        steps, table = choose_steps(sps, n_eval * enc_per_seq, self.cfg)
        out = {"probe_steps": self.cfg.probe_steps, "train_wall_s": train_s, "sec_per_step": sps,
               "probe_tokens": res["tokens"], "encode_sec_per_seq": enc_per_seq, "eval_seqs_per_run": n_eval,
               "eval_sec_per_run": n_eval * enc_per_seq, "budget_s": self.cfg.budget_s, "chosen_steps": steps,
               "projection_table": table, "device": str(device), "grad_checkpoint": self.cfg.grad_checkpoint,
               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
               "rule": "A2: largest multiple of 100 <= 1500 whose 9-run projection fits 3.0 h; floor 1000 else NOT RUN",
               "recorded": time.strftime("%FT%T%z")}
        write_json(path, out)
        del model, opt
        return out

    def validate(self, data: Data, runs: dict, device) -> dict:
        """Validation scored once (all candidates of all runs, after training); then a freeze hash."""
        import torch
        path = self.out / "val_selection.json"
        if path.exists():
            return json.loads(path.read_text())
        pos = data.split_pos["val"]
        classes = [data.views[i]["class_id"] for i in pos]
        sel = {}
        for key, info in runs.items():
            model = build_model(info["seed"], self.cfg, data.vocab_size).to(device)
            scores = {}
            for s in info["candidates"]:
                model.load_state_dict(torch.load(self.out / key / f"cand_{s:05d}.pt", map_location=device))
                scores[s] = macro(retrieval_per_class(encode(model, [data.ids[i] for i in pos], device,
                                                             self.cfg.eval_batch), classes), "r1")
            best = max(scores, key=lambda s: (scores[s], s))  # ties -> the later checkpoint
            f = self.out / key / f"cand_{best:05d}.pt"
            sel[key] = {"val_r1": {str(k): v for k, v in scores.items()}, "selected_step": best,
                        "selected_sha256": sha256_file(f)}
            self.log(f"[val] {key}: {scores} -> step {best}")
        out = {"selection": sel, "freeze_sha256": sha256_bytes(json.dumps(sel, sort_keys=True).encode()),
               "scored": time.strftime("%FT%T%z")}
        write_json(path, out)
        return out

    def test(self, data: Data, runs: dict, val: dict, device) -> dict:
        """Test scored once, on the frozen checkpoints. A second call refuses to score again."""
        import torch
        path = self.out / "test_scores.json"
        if path.exists():
            prev = json.loads(path.read_text())
            if prev["freeze_sha256"] != val["freeze_sha256"]:
                raise Abort("test was already scored on another frozen selection; refusing to score test again")
            self.log("[test] already scored once; reusing the stored scores (no second scoring)")
            return prev
        res = {}
        for key, info in runs.items():
            sel = val["selection"][key]
            f = self.out / key / f"cand_{sel['selected_step']:05d}.pt"
            if sha256_file(f) != sel["selected_sha256"]:
                raise Abort(f"{f} changed after the validation freeze")
            model = build_model(info["seed"], self.cfg, data.vocab_size).to(device)
            model.load_state_dict(torch.load(f, map_location=device))
            res[key] = evaluate_test(model, data, self.cfg, device)
            self.log(f"[test] {key}: R@1 {macro(res[key]['per_class'], 'r1'):.4f} RankMe {res[key]['rankme']:.1f}")
        out = {"freeze_sha256": val["freeze_sha256"], "runs": res, "scored": time.strftime("%FT%T%z")}
        write_json(path, out)
        return out

    def analyse(self, test: dict) -> dict:
        runs = test["runs"]
        classes = sorted(next(iter(runs.values()))["per_class"])
        summary, per_seed, rank = {}, defaultdict(dict), defaultdict(list)
        for metric in ("r1", "r5", "mrr", "h3_circuit", "h3_class"):
            per_arm = {}
            for arm in ARMS:
                mat = np.array([[runs[f"{arm}{s}"]["per_class"][c][metric] for c in classes] for s in SEEDS])
                per_arm[arm] = mat.mean(0)  # mean over seeds of the per-class value
                for s in SEEDS:
                    if metric == "r1":
                        per_seed[arm][s] = macro(runs[f"{arm}{s}"]["per_class"], "r1")
            summary[metric] = bootstrap(per_arm, self.cfg.bootstrap)
        for arm in ARMS:
            rank[arm] = float(np.mean([runs[f"{arm}{s}"]["rankme"] for s in SEEDS]))
        nuis = {arm: {k: float(np.mean([runs[f"{arm}{s}"]["nuisance_probe"][k]["accuracy"] for s in SEEDS]))
                      for k in ("gate_set", "style")} for arm in ARMS}
        g = gates(summary, per_seed, rank)
        return {"n_test_classes": len(classes), "chance_r1": 1.0 / next(iter(runs.values()))["n_test_renderings"],
                "metrics": summary, "per_seed_r1": {a: {str(s): v for s, v in d.items()} for a, d in per_seed.items()},
                "rankme": dict(rank), "nuisance_probe_accuracy": nuis, "gates": g}

    def execute(self, tokenize, device_name: str) -> dict:
        import torch
        a, repo = self.args, Path(self.args.repo)
        x30 = check_x3_0(repo)
        self.receipt["precondition_x3_0"] = x30
        if not x30["pass"] and not self.smoke:
            return self.finish("NOT_RUN", "X3-0 baseline receipt missing (section 5 / A5)")
        g0_path = Path(a.g0prime_receipt)
        g0 = check_g0prime(g0_path, Path(a.data) / "views.jsonl", Path(a.tokenizer))
        if not g0["pass"] and not self.smoke:
            self.receipt["g0_prime"] = g0
            return self.finish("NOT_RUN", "G0' receipt missing, failing, or not about this data")
        data = self.load(tokenize)
        g0 = check_g0prime(g0_path, Path(a.data) / "views.jsonl", Path(a.tokenizer), data.report["filter"])
        self.receipt["g0_prime"] = g0
        if not g0["pass"] and not self.smoke:
            return self.finish("NOT_RUN", "A3/A4 filter does not reproduce the G0' receipt counts")
        eval_ok = all(data.report["used"][s]["classes"] >= MIN_EVAL_CLASSES for s in ("val", "test"))
        self.receipt["eval_classes_ok"] = eval_ok
        if not eval_ok and not self.smoke:
            return self.finish("NOT_RUN", "validation or test below 96 classes (A3)")
        device = torch.device(device_name)
        if not self.smoke and device.type != "cuda":
            raise Abort("real mode needs CUDA (the T4); use --smoke for CPU")
        self.receipt["device"] = str(device)
        lease = Lease(Path(a.lease), "E17 X3-2 good-views trainer (9 runs)") if device.type == "cuda" else None
        oom = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
        try:
            return self._train_and_score(data, device, lease, g0, x30)
        except oom as e:
            raise Abort(f"CUDA out of memory ({e.__class__.__name__}); relaunch with --grad-checkpoint") from e

    def _train_and_score(self, data: Data, device, lease, g0: dict, x30: dict) -> dict:
        with lease if lease else contextlib.nullcontext():
            def guard():
                if lease:
                    lease.check()
                vram_guard(device)
            if device.type == "cuda":
                self.receipt["vram_at_start"] = cap_allocator(device)
            probe = self.probe(data, device, guard)
            self.receipt["timing_probe"] = probe
            self.receipt["steps"] = probe["chosen_steps"]
            write_json(self.out / "receipt_pre_training.json", self.receipt)  # A2: recorded before any arm trains
            if probe["chosen_steps"] is None:
                return self.finish("NOT_RUN", "timing probe: even 1,000 steps exceed the 3.0 h budget (A2)")
            steps, runs = probe["chosen_steps"], {}
            for arm in ARMS:
                for seed in SEEDS:
                    runs[f"{arm}{seed}"] = train_run(arm, seed, data, self.cfg, steps, self.out / f"{arm}{seed}", device,
                                                     guard, self.log)
            self.receipt["training"] = runs
            init = {s: {runs[f"{arm}{s}"]["init_hash"] for arm in ARMS} for s in SEEDS}
            self.receipt["same_init_per_seed"] = all(len(v) == 1 for v in init.values())
            if not self.receipt["same_init_per_seed"]:
                raise Abort("arms of one seed did not start from the same initialization")
            val = self.validate(data, runs, device)
            self.receipt["validation"] = val
            test = self.test(data, runs, val, device)
        self.receipt["test_files"] = {"test_scores_sha256": sha256_file(self.out / "test_scores.json")}
        res = self.analyse(test)
        self.receipt["results"] = res
        ok_g0 = g0["pass"] or self.smoke
        return self.finish(verdict(ok_g0, x30["pass"] or self.smoke, res["gates"]))


def open_choices() -> dict:
    return {"SIGREG_LAMBDA": SIGREG_LAMBDA, "SIGREG_SLICES": SIGREG_SLICES, "SIGREG_KNOTS": SIGREG_KNOTS,
            "SIGREG_TMAX": SIGREG_TMAX, "LR": LR, "BETAS": BETAS, "WEIGHT_DECAY": WEIGHT_DECAY,
            "WARMUP_FRACTION": WARMUP_FRACTION, "GRAD_CLIP": GRAD_CLIP, "ARM_A_FAMILY_PROB": ARM_A_FAMILY_PROB,
            "ARM_B_CORRUPT_FRACTION": ARM_B_CORRUPT_FRACTION, "ARM_B_SPAN": ARM_B_SPAN, "ARM_B_MASK_PROB": ARM_B_MASK_PROB,
            "CANDIDATE_FRACTIONS": CANDIDATE_FRACTIONS, "H3_TRAIN_CIRCUITS": H3_TRAIN_CIRCUITS,
            "PROBE_ITERS": PROBE_ITERS, "vocab": "train-split Qwen2.5-Coder ids + PAD/UNK/MASK",
            "encoder": "pre-LN, GELU, learned positions, mean pooling, no projector, no predictor",
            "batch": "64 pairs = 128 sequences", "r1_unit": "per-class mean of per-query hits"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="/mnt/disks/disk-socrateai-local-1/agora_control/exports/e_jepax3_x31")
    ap.add_argument("--tokenizer", required=True, help="Qwen2.5-Coder tokenizer.json")
    ap.add_argument("--out", default="/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/e17_x32")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--g0prime-receipt", default=None)
    ap.add_argument("--receipt", default=None, help="also write the receipt here (real mode only), e.g. "
                    "artifacts/experiments/E_JEPAX3_GOODVIEWS_X3_2_<date>.json")
    ap.add_argument("--lease", default=str(LEASE_PATH))
    ap.add_argument("--device", default="cuda:0")   # an index is required by torch.cuda.set_per_process_memory_fraction
    ap.add_argument("--smoke", action="store_true", help="CPU, tiny encoder, a few hundred items; not a result")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--grad-checkpoint", action="store_true", help="activation checkpointing (same math, less VRAM)")
    a = ap.parse_args(argv)
    if a.g0prime_receipt is None:
        a.g0prime_receipt = str(Path(a.repo) / "artifacts" / "experiments" / G0PRIME_RECEIPT)
    os.environ.setdefault("RAYON_RS_NUM_CPUS", str(a.threads))
    os.environ.setdefault("RAYON_NUM_THREADS", str(a.threads))
    import torch
    torch.set_num_threads(a.threads)
    cfg = replace(SMOKE if a.smoke else REAL, grad_checkpoint=a.grad_checkpoint)
    run = Run(a, cfg, a.smoke)
    try:
        r = run.execute(lambda texts: tokenize_qwen(Path(a.tokenizer), texts), "cpu" if a.smoke else a.device)
    except Abort as e:  # environment stop (CUDA, lease, VRAM, changed checkpoint): resumable, not a verdict
        run.finish("ABORTED", str(e), publish=False)
        return 3
    return 2 if r["verdict"].endswith("NOT_RUN") else 0


if __name__ == "__main__":
    raise SystemExit(main())
