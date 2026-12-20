# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""E7b-1 corpus: decontaminated code + technical prose (+ math for the §4.3 breakdown).

Only locally cached sources are read (no download). Every choice here is an owner-confirmation
item in docs/E7B1_HARNESS_OWNER_CHOICES.md:

  code   codeparrot/codeparrot-clean-valid      (Python files, field `content`)
  math   AI-MO/NuminaMath-CoT, train shard 0/5  (`problem` + `solution`)
  prose  ccdv/arxiv-summarization, document     (`article`, validation + test parquet)

Pipeline: exact dedup -> document-level split by SHA-256 bucket (test 2 %, val 1 %, train rest)
-> 13-gram decontamination of train against test + val -> per-domain token quotas -> one global
shuffled training stream (`train.bin`, uint16, EOS between documents) -> fixed-length held-out
sequences (`{val,test}_seqs.npy` + domain labels) -> `manifest.json` with SHA-256 of every file.
"""

from __future__ import annotations

import glob
import gzip
import hashlib
import json
import os
import random
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from hivemind.core.e7b1_harness import DOMAINS, atomic_write_bytes, sha256_file

HF_HUB = Path(os.path.expanduser("~/.cache/huggingface/hub"))
TOKENIZER_GLOB = "models--TinyLlama--TinyLlama_v1.1/snapshots/*/tokenizer.json"
SOURCES = {
    "code": ("datasets--codeparrot--codeparrot-clean-valid/snapshots/*/*.json.gz", "jsonl_gz"),
    "math": ("datasets--AI-MO--NuminaMath-CoT/snapshots/*/data/train-00000-of-00005.parquet", "numina"),
    "prose": ("datasets--ccdv--arxiv-summarization/snapshots/*/document/*.parquet", "arxiv"),
}
DEFAULT_MIX = {"code": 0.5, "math": 0.25, "prose": 0.25}
NGRAM = 13
TEST_BUCKET, VAL_BUCKET = 20, 30  # per mille: [0, 20) test, [20, 30) val
_WS = re.compile(r"\s+")


def resolve_sources(hub: Path = HF_HUB) -> dict[str, list[Path]]:
    out = {}
    for domain, (pattern, _) in SOURCES.items():
        files = sorted(Path(p) for p in glob.glob(str(hub / pattern)))
        if not files:
            raise FileNotFoundError(f"no local files for {domain}: {hub / pattern}")
        out[domain] = files
    return out


def resolve_tokenizer(hub: Path = HF_HUB) -> Path:
    files = sorted(glob.glob(str(hub / TOKENIZER_GLOB)))
    if not files:
        raise FileNotFoundError(f"tokenizer not found: {hub / TOKENIZER_GLOB}")
    return Path(files[0])


def iter_documents(domain: str, files: list[Path], max_docs: int | None = None) -> Iterator[str]:
    kind = SOURCES[domain][1]
    count = 0
    for path in files:
        if kind == "jsonl_gz":
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                rows = (json.loads(line).get("content", "") for line in fh)
                for text in rows:
                    if text and text.strip():
                        yield text
                        count += 1
                        if max_docs is not None and count >= max_docs:
                            return
            continue
        import pyarrow.parquet as pq

        columns = ["problem", "solution"] if kind == "numina" else ["article"]
        table = pq.ParquetFile(path)
        for batch in table.iter_batches(columns=columns, batch_size=1024):
            data = batch.to_pydict()
            if kind == "numina":
                texts = [f"{p}\n\n{s}" for p, s in zip(data["problem"], data["solution"])]
            else:
                texts = data["article"]
            for text in texts:
                if text and text.strip():
                    yield text
                    count += 1
                    if max_docs is not None and count >= max_docs:
                        return


def doc_hash(text: str) -> str:
    return hashlib.sha256(_WS.sub(" ", text).strip().encode("utf-8")).hexdigest()


def split_of(digest: str) -> str:
    bucket = int(digest[:8], 16) % 1000
    return "test" if bucket < TEST_BUCKET else "val" if bucket < VAL_BUCKET else "train"


def _ngram_keys(text: str, vocab: dict[str, int], n: int = NGRAM, grow: bool = True) -> np.ndarray:
    words = text.split()
    if len(words) < n:
        return np.empty(0, dtype=np.uint64)
    ids = np.empty(len(words), dtype=np.uint64)
    for i, w in enumerate(words):
        j = vocab.get(w)
        if j is None:
            if not grow:
                j = 0  # unseen word: n-gram cannot match a held-out n-gram exactly unless all 0
            else:
                j = vocab.setdefault(w, len(vocab) + 1)
        ids[i] = j
    keys = np.zeros(len(words) - n + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(n):
            keys = keys * np.uint64(1_000_003) + ids[k : len(words) - n + 1 + k]
    return keys


def contains_any(sorted_keys: np.ndarray, keys: np.ndarray) -> bool:
    """True iff any of `keys` is in `sorted_keys` (sorted, unique). O(k log n), no re-sort."""
    if keys.size == 0 or sorted_keys.size == 0:
        return False
    idx = np.searchsorted(sorted_keys, keys)
    idx[idx == sorted_keys.size] = 0
    return bool((sorted_keys[idx] == keys).any())


def _log(msg: str) -> None:
    print(f"[e7b1-corpus] {msg}", flush=True)


def build_corpus(out_dir: str | Path, train_tokens: int, *, seq_len: int = 1024, test_per_domain: int = 128,
                 val_per_domain: int = 64, mix: dict[str, float] | None = None, max_docs_per_source: int | None = None,
                 hub: Path = HF_HUB, shuffle_seed: int = 0) -> dict[str, Any]:
    from tokenizers import Tokenizer

    mix = dict(DEFAULT_MIX if mix is None else mix)
    if set(mix) != set(DOMAINS) or abs(sum(mix.values()) - 1) > 1e-9:
        raise ValueError(f"mix must cover {DOMAINS} and sum to 1")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = resolve_sources(hub)
    tok_path = resolve_tokenizer(hub)
    tokenizer = Tokenizer.from_file(str(tok_path))
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size > 65535:
        raise ValueError("uint16 stream needs vocab <= 65535")
    eos = tokenizer.token_to_id("</s>")
    if eos is None:
        raise ValueError("tokenizer has no </s> token")

    docs: dict[str, dict[str, list[str]]] = {d: {"train": [], "val": [], "test": []} for d in DOMAINS}
    stats: dict[str, Any] = {d: {"read": 0, "exact_duplicates": 0} for d in DOMAINS}
    seen: set[str] = set()
    for domain in DOMAINS:
        for text in iter_documents(domain, sources[domain], max_docs_per_source):
            stats[domain]["read"] += 1
            digest = doc_hash(text)
            if digest in seen:
                stats[domain]["exact_duplicates"] += 1
                continue
            seen.add(digest)
            docs[domain][split_of(digest)].append(text)
        _log(f"{domain}: read {stats[domain]['read']} docs, "
             + ", ".join(f"{k} {len(v)}" for k, v in docs[domain].items()))

    # 13-gram decontamination: drop training documents sharing any 13-gram with val/test.
    words: dict[str, int] = {}
    held = [_ngram_keys(t, words) for d in DOMAINS for s in ("val", "test") for t in docs[d][s]]
    held_keys = np.unique(np.concatenate(held)) if held else np.empty(0, dtype=np.uint64)
    for domain in DOMAINS:
        kept = []
        for text in docs[domain]["train"]:
            keys = _ngram_keys(text, words, grow=False)
            if contains_any(held_keys, keys):
                continue
            kept.append(text)
        stats[domain]["decontaminated_removed"] = len(docs[domain]["train"]) - len(kept)
        _log(f"{domain}: 13-gram decontamination removed {stats[domain]['decontaminated_removed']} train docs")
        docs[domain]["train"] = kept

    def encode(texts: list[str]) -> list[np.ndarray]:
        out = []
        for i in range(0, len(texts), 256):
            for enc in tokenizer.encode_batch(texts[i : i + 256], add_special_tokens=False):
                out.append(np.asarray(enc.ids + [eos], dtype=np.uint16))
        return out

    files: dict[str, str] = {}
    for split, per_domain in (("test", test_per_domain), ("val", val_per_domain)):
        seqs, labels = [], []
        for domain in DOMAINS:
            stream = np.concatenate(encode(docs[domain][split])) if docs[domain][split] else np.empty(0, np.uint16)
            n = min(per_domain, stream.shape[0] // seq_len)
            if n < per_domain:
                raise ValueError(f"{split}/{domain}: only {n} sequences of {seq_len} tokens, need {per_domain}")
            seqs.append(stream[: n * seq_len].reshape(n, seq_len))
            labels += [domain] * n
            stats[domain][f"{split}_sequences"] = n
        np.save(out_dir / f"{split}_seqs.npy", np.concatenate(seqs))
        (out_dir / f"{split}_domains.json").write_text(json.dumps(labels))

    rng = random.Random(shuffle_seed)
    pieces: list[np.ndarray] = []
    for domain in DOMAINS:
        quota = int(round(mix[domain] * train_tokens))
        order = list(range(len(docs[domain]["train"])))
        rng.shuffle(order)
        taken, got = [], 0
        for start in range(0, len(order), 1024):
            batch = [docs[domain]["train"][i] for i in order[start : start + 1024]]
            for arr in encode(batch):
                if got >= quota:
                    break
                taken.append(arr)
                got += arr.shape[0]
            if got >= quota:
                break
        if got < quota:
            raise ValueError(f"train/{domain}: only {got} tokens available for a quota of {quota}")
        stats[domain]["train_tokens"] = got
        _log(f"{domain}: {got} train tokens from {len(taken)} docs (quota {quota})")
        stats[domain]["train_docs"] = len(taken)
        pieces += taken
    rng.shuffle(pieces)
    train = np.concatenate(pieces)
    train.tofile(out_dir / "train.bin")
    for name in ("train.bin", "test_seqs.npy", "test_domains.json", "val_seqs.npy", "val_domains.json"):
        files[name] = sha256_file(out_dir / name)
    manifest = {
        "corpus": "e7b1-code-math-prose-v1",
        "train_tokens": int(train.shape[0]), "train_dtype": "uint16", "seq_len": seq_len,
        "vocab_size": vocab_size, "eos_id": eos, "mix": mix, "shuffle_seed": shuffle_seed,
        "tokenizer": {"path": str(tok_path), "sha256": sha256_file(tok_path)},
        "sources": {d: [{"path": str(p), "sha256": sha256_file(p)} for p in sources[d]] for d in DOMAINS},
        "split_rule": f"sha256(normalised text)[:8] mod 1000: <{TEST_BUCKET} test, <{VAL_BUCKET} val, else train",
        "decontamination": f"drop train docs sharing any whitespace {NGRAM}-gram with val/test docs",
        "max_docs_per_source": max_docs_per_source, "stats": stats, "files": files,
    }
    atomic_write_bytes(out_dir / "manifest.json", (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode())
    return manifest


def write_synthetic_corpus(out_dir: str | Path, vocab_size: int, seq_len: int, train_tokens: int,
                           per_domain: int, seed: int = 0) -> dict[str, Any]:
    """Random-token corpus with the same file layout (tests and offline smoke only)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rng.integers(0, vocab_size, train_tokens, dtype=np.uint16).tofile(out_dir / "train.bin")
    for split in ("val", "test"):
        np.save(out_dir / f"{split}_seqs.npy", rng.integers(0, vocab_size, (3 * per_domain, seq_len), dtype=np.uint16))
        (out_dir / f"{split}_domains.json").write_text(json.dumps([d for d in DOMAINS for _ in range(per_domain)]))
    files = {n: sha256_file(out_dir / n) for n in ("train.bin", "test_seqs.npy", "test_domains.json",
                                                    "val_seqs.npy", "val_domains.json")}
    manifest = {"corpus": "synthetic-random-tokens", "train_tokens": train_tokens, "train_dtype": "uint16",
                "seq_len": seq_len, "vocab_size": vocab_size, "files": files, "synthetic": True}
    atomic_write_bytes(out_dir / "manifest.json", (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode())
    return manifest


def verify_corpus(corpus_dir: str | Path) -> dict[str, Any]:
    corpus_dir = Path(corpus_dir)
    manifest = json.loads((corpus_dir / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        if sha256_file(corpus_dir / name) != digest:
            raise ValueError(f"corpus file {name} does not match its manifest SHA-256")
    manifest["manifest_sha256"] = sha256_file(corpus_dir / "manifest.json")
    return manifest
