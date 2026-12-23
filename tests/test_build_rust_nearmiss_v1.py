# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""CPU tests of the Rust near-miss builder (no rustc, no cargo, no network, no GPU: the oracle is a fake)."""

from __future__ import annotations

import json
import random
import re
import sys
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import build_rust_nearmiss_v1 as rb


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network access in a test")

    monkeypatch.setattr(urllib.request, "urlopen", boom)

    def no_rustc(*a, **k):
        raise AssertionError("real rustc called in a test")

    monkeypatch.setattr(rb, "rustc_run", no_rustc)


# ------------------------------------------------------------------ fake oracle

_TOK = re.compile(r"<=|>=|\.\.=|\.\.|(?<=\s)[<>+\-](?=\s)|\b(?:min|max|true|false)\b|\b\d+\b|\[[A-Za-z_][A-Za-z0-9_]*\]")


def _norm(body: str) -> list[str]:
    body = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*?)_vx*\b", r"\1", body)
    return _TOK.findall(body)


def make_fake_run(valid_by_prompt: dict[str, list[str]]):
    """pass iff the body's operator/literal signature equals a valid seed's; markers force compile error / timeout."""
    sigs = {p: [_norm(b) for b in bodies] for p, bodies in valid_by_prompt.items()}

    def run(prog: str):
        prompt = next(p for p in sigs if prog.startswith(p))
        body = prog[len(prompt):]
        body = body[: body.find("\n}")]
        if "LOOPFOREVER" in body:
            return {"status": "timeout"}
        if "COMPILEERR" in body:
            return {"status": "compile_error", "detail": "error[E0425]"}
        return {"status": "pass"} if _norm(body) in sigs[prompt] else {"status": "test_fail", "detail": "assert"}

    return run


def _word(rng: random.Random, n: int = 9) -> str:
    return "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(n))


def make_world(n_tasks: int = 130, seed: int = 7):
    rng = random.Random(seed)
    tasks, samples, valid = {}, [], {}
    for t in range(n_tasks):
        fn = f"f{t}_{_word(rng, 5)}"
        name = f"mbpp_{t}_{fn}"
        prompt = f"/// {' '.join(_word(rng) for _ in range(8))}\nfn {fn}(n: isize) -> isize {{\n"
        v = _word(rng, 6)
        c = rng.randint(2, 9)
        good = (f"    let mut {v} = 0;\n    for i in 0..n {{\n        {v} = {v} + i * {c};\n    }}\n"
                f"    if {v} < {c + 10} {{ return {v}.min({c}); }}\n    {v}\n")
        bad = good.replace(f"* {c};", f"* {c + 1};")
        cerr = good.replace(f"{v} + i", f"{v} + COMPILEERR")
        loop = good.replace("0..n", "LOOPFOREVER")
        tasks[name] = {"name": name, "prompt": prompt, "tests": "}\n\nfn main() {\n    assert_eq!(1, 1);\n}\n"}
        valid[prompt] = [good]
        for s, body in enumerate([good, good, bad, cerr, loop]):
            samples.append({"name": name, "sample": s, "completion": body + "}\n"})
    return tasks, samples, valid


def write_seeds(d: Path, samples, status="COMPLETE"):
    d.mkdir(parents=True, exist_ok=True)
    (d / "mbpp-rs.receipt.json").write_text(json.dumps({"status": status, "plan": {}}))
    (d / "mbpp-rs.receipt.samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))


# ------------------------------------------------------------------ unit tests


def test_body_of_cuts_at_stop_token():
    assert rb.body_of("    x\n}\n\nfn other() {}") == "    x\n"
    assert rb.body_of("    x\n") == "    x\n"
    assert rb.body_of("   \n") == ""


def test_program_joins_prompt_body_tests():
    t = {"prompt": "fn f() -> i32 {\n", "tests": "}\n\nfn main() {}\n"}
    assert rb.program(t, "    1\n") == "fn f() -> i32 {\n    1\n}\n\nfn main() {}\n"


def test_mutations_change_code_and_cover_ops():
    body = ("    let mut s = 0;\n    for i in 0..=n {\n        if a[i] < a[j] && s >= 1 { s = s + 1; }\n    }\n"
            "    let m = x.min(y);\n    return true;\n")
    ops = {s[0] for s in rb._mutation_sites(body)}
    assert {"cmp_lt", "cmp_gt", "range", "arith", "minmax", "bool", "lit01", "index_swap"} <= ops
    rng = random.Random(1)
    for _ in range(30):
        got = rb.apply_mutation(body, rng)
        assert got is not None and got[0] != body
    assert rb.apply_mutation("    println!(\"a < b\");\n", rng) is None  # strings are never mutated


def test_rewrites_and_derived_are_deterministic():
    seeds = ["    let mut total = 0;\n    for k in 0..n {\n        total = total + k;\n    }\n    total\n"]
    a = rb.generate_derived("t", seeds)
    b = rb.generate_derived("t", seeds)
    assert a == b and a
    assert all(c["code"] != seeds[0] for c in a)
    assert any(c["kind"] == "rewrite" for c in a) and any(c["kind"] == "mutant" for c in a)
    assert len([c for c in a if c["kind"] == "mutant"]) <= rb.MAX_NEG


def test_label_task_drops_timeout_and_classes():
    tasks, samples, valid = make_world(1)
    t = next(iter(tasks.values()))
    row = rb.label_task(t, samples, run=make_fake_run(valid))
    st = {c["status"] for c in row["candidates"]}
    assert {"pass", "test_fail", "compile_error", "timeout"} <= st
    for c in row["candidates"]:
        if c["status"] == "timeout":
            assert c["label"] is None
        if c["status"] == "compile_error":
            assert c["label"] == 0 and c["error_class"] == "compile"
        if c["status"] == "test_fail":
            assert c["error_class"] == "semantic"
    assert len({c["code"] for c in row["candidates"]}) == len(row["candidates"])  # duplicate sample dropped
    items = rb.items_from_labels([row])
    assert all(i["label"] in (0, 1) for i in items)


def test_easy_cap_in_window_split():
    by = {}
    for c in range(6):
        rows = []
        for k in range(4):
            rows.append({"id": f"c{c}#p{k}", "cluster": f"c{c}", "code": "x" * (100 + k), "label": 1})
            rows.append({"id": f"c{c}#e{k}", "cluster": f"c{c}", "code": "y" * (100 + k), "label": 0,
                         "error_class": "compile"})
            rows.append({"id": f"c{c}#s{k}", "cluster": f"c{c}", "code": "z" * (100 + k), "label": 0,
                         "error_class": "semantic"})
        by[f"c{c}"] = rows
    rows, _ks, no_easy = rb.window_split(by, sorted(by), 4)
    neg = [r for r in rows if r["label"] == 0]
    assert neg and sum(rb.is_easy(r) for r in neg) <= 0.25 * len(neg)
    assert no_easy


def test_token_filter_with_fake_tokenizer():
    items = [{"cluster": "a", "prompt": "p", "code": "x" * 10}, {"cluster": "b", "prompt": "p", "code": "x" * 1000}]
    kept, info = rb.token_filter(items, budget=100, tokenizer=lambda s: {"input_ids": list(s)})
    assert [i["cluster"] for i in kept] == ["a"] and info == {"applied": True, "budget": 100, "clusters_dropped": 1}


def test_leakage_links_detects_function_name_and_code():
    def rows(c, entry, code, prompt):
        return [{"cluster": c, "prompt": prompt, "code": code, "label": 1, "kind": "sample", "entry": entry,
                 "statement_sha256": rb.sha256_text(prompt)}]

    by = {"a": rows("a", "foo", "    1\n", "alpha beta gamma delta"), "b": rows("b", "foo", "    2\n", "zzzz yyyy xxxx"),
          "c": rows("c", "bar", "    1\n", "qqqq wwww eeee rrrr")}
    links = {(a, b): why for a, b, why in rb.leakage_links(by)}
    assert "function_name" in links[("a", "b")]
    assert "exact_code" in links[("a", "c")]


# ------------------------------------------------------------------ end to end (fake oracle)


@pytest.fixture()
def built(tmp_path, monkeypatch):
    monkeypatch.setattr(rb, "LINK_JACCARD", 0.95)  # the synthetic bodies share one template
    tasks, samples, valid = make_world()
    seeds = tmp_path / "seeds"
    write_seeds(seeds, samples)
    out = tmp_path / "out"
    out.mkdir()
    left = rb.stage_label(out, seeds, workers=3, tasks=tasks, run=make_fake_run(valid))
    assert left == 0
    return out, tasks, valid, seeds


def test_assemble_pass_deterministic_and_disjoint(built, tmp_path):
    out, _tasks, _valid, _seeds = built
    m1 = rb.stage_assemble(out, use_tokenizer=False)
    files1 = {p.name: p.read_bytes() for p in (out / "assembled").iterdir()}
    m2 = rb.stage_assemble(out, use_tokenizer=False)
    files2 = {p.name: p.read_bytes() for p in (out / "assembled").iterdir()}
    assert files1 == files2 and m1 == m2
    assert m1["schema"] == "hivemind.jepa_x2.candidates_rust_v1/1"
    assert m1["status"] == "PASS", json.dumps({k: m1[k] for k in ("splits", "trace", "floors_met", "leakage_audit")})
    assert all(v == 0 for v in m1["leakage_audit"].values())
    assert m1["token_filter"]["applied"] is False
    for name in ("train", "val", "heldout"):
        rows = [json.loads(x) for x in (out / "assembled" / f"{name}.jsonl").read_text().splitlines()]
        assert rows and {"id", "cluster", "prompt", "code", "label", "kind", "error_class", "split",
                         "statement_sha256"} <= set(rows[0])
        assert rb.sha256_file(out / "assembled" / f"{name}.jsonl") == m1["files"][f"{name}.jsonl"]
    sp = m1["splits"]
    assert sp["heldout"]["clusters"] >= rb.HELDOUT_FLOOR and sp["val"]["clusters"] >= rb.VAL_MIN_CLUSTERS
    assert sp["train"]["clusters"] >= rb.TRAIN_FLOOR
    for v in sp.values():
        assert v["easy_cap_ok"] and v["length_only_in_band"]
    # the trainer's own split reproduces inner-val
    import build_jepa_x2_candidates_v3 as b3

    val_c = sorted({json.loads(x)["cluster"] for x in (out / "assembled" / "val.jsonl").read_text().splitlines()})
    tr_c = sorted({json.loads(x)["cluster"] for x in (out / "assembled" / "train.jsonl").read_text().splitlines()})
    assert b3.trainer_val_clusters(tr_c + val_c, len(val_c), rb.SEED) == val_c


def test_label_resume_skips_done(built):
    out, tasks, _valid, seeds = built
    n = len(rb.read_jsonl(out / "labels.jsonl"))
    calls = []

    def run(prog):
        calls.append(prog)
        return {"status": "pass"}

    assert rb.stage_label(out, seeds, tasks=tasks, run=run) == 0
    assert calls == [] and len(rb.read_jsonl(out / "labels.jsonl")) == n


def test_label_refuses_changed_seeds(built):
    out, tasks, valid, seeds = built
    p = seeds / "mbpp-rs.receipt.samples.jsonl"
    p.write_text(p.read_text() + json.dumps({"name": next(iter(tasks)), "sample": 99, "completion": "    0\n"}) + "\n")
    with pytest.raises(rb.Refused):
        rb.stage_label(out, seeds, tasks=tasks, run=make_fake_run(valid))


def test_auroc_band_failure_gives_fail(built, monkeypatch):
    out, *_ = built
    monkeypatch.setattr(rb, "AUROC_BAND", (0.90, 1.0))
    m = rb.stage_assemble(out, use_tokenizer=False)
    assert m["status"] == "FAIL"
    assert not any(v["length_only_in_band"] for v in m["splits"].values())


# ------------------------------------------------------------------ refusals


def test_refuses_missing_or_incomplete_seeds(tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    with pytest.raises(rb.Refused):
        rb.stage_label(out, tmp_path / "none", tasks={}, run=lambda p: {"status": "pass"})
    write_seeds(tmp_path / "s", [{"name": "x", "sample": 0, "completion": "1"}], status="ABORTED")
    with pytest.raises(rb.Refused, match="COMPLETE"):
        rb.stage_label(out, tmp_path / "s", tasks={}, run=lambda p: {"status": "pass"})
    assert rb.main(["--stage", "label", "--out", str(out), "--seeds", str(tmp_path / "s")]) == 2


def test_deadline_z_refused_and_protected_path(tmp_path):
    assert rb.main(["--stage", "assemble", "--out", str(tmp_path), "--deadline", "2026-12-24T06:00:00Z"]) == 2
    with pytest.raises(rb.Refused):
        rb.guard_out(Path("/opt/hivemind/t4/x"))
    assert rb.main(["--stage", "assemble", "--out", "/opt/hivemind/t4/rust"]) == 2
    assert rb.parse_deadline("2026-12-24T06:00:00+00:00") > 0


def test_urlopen_is_blocked():
    with pytest.raises(AssertionError):
        urllib.request.urlopen("http://127.0.0.1:11434/api/ps")


def test_body_of_raw_and_chat_style_replies() -> None:
    raw = "    let mut s = 0;\n    for x in v { s += x; }\n    s\n}\n\nfn main() {}"
    assert rb.body_of(raw) == "    let mut s = 0;\n    for x in v { s += x; }\n    s\n"
    fenced = ("Here it is:\n```rust\nfn helper(x: isize) -> isize { x }\n\nfn sum_list(v: Vec<isize>) -> isize {\n"
              "    let mut s = 0;\n    for x in v {\n        s += x;\n    }\n    s\n}\n\nfn main() {\n    println!(\"{}\", 1);\n}\n```")
    assert rb.body_of(fenced) == "    let mut s = 0;\n    for x in v {\n        s += x;\n    }\n    s\n"
    full = "fn sum_list(v: Vec<isize>) -> isize {\n    v.iter().sum()\n}\n"
    assert rb.body_of(full) == "    v.iter().sum()\n"
