"""Independently audit a sealed memkv run. Reads files only."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import file_digest
import json
import math
from pathlib import Path
import re
import string
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "write_clear_read"
UP_RESULT = "upstream_qwen1p7b_k8_single_qread_ai_result.json"
SETS = ("synthetic_k4", "synthetic_k8", "synthetic_k16")
OWN, HALF, DONOR, ZERO, BASE = ("memory_correct_fp32", "memory_correct_bf16", "memory_donor_fp32",
                               "memory_zero", "base_in_context")
COLD = (OWN, HALF, DONOR, ZERO)
CONTRASTS = {
    "correct_fp32 - donor_fp32": (OWN, DONOR),
    "correct_fp32 - zero": (OWN, ZERO),
    "correct_bf16 - correct_fp32": (HALF, OWN),
    "in_context - correct_fp32": (BASE, OWN),
}
COLS = ("em", "f1", "ce")


def expect(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def verify(root, recorded, keys):
    expect(set(recorded) == set(keys), f"Incomplete SHA-256 manifest under {root}")
    for name, sha in recorded.items():
        candidate = root / name
        expect(candidate.resolve().is_relative_to(root) and digest(candidate) == sha, f"SHA-256 mismatch: {candidate}")


def numeric(a, b, name):
    expect(isinstance(a, (int, float)) and isinstance(b, (int, float))
           and math.isclose(a, b, rel_tol=0, abs_tol=1e-10), f"Numeric mismatch {name}: {a} != {b}")


def words(text):
    cleaned = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(?:a|an|the)\b", " ", cleaned).split()


def independent_marks(text, example):
    lines = text.strip().splitlines()
    pred = words(lines[0] if lines else "")
    targets = [words(value) for value in [example["answer"], *example["aliases"]]]
    matches = [sum((Counter(pred) & Counter(t)).values()) for t in targets]
    return float(pred in targets), max(2 * overlap / (len(pred) + len(t)) if overlap else 0.0
                                       for t, overlap in zip(targets, matches, strict=True))


def header(path):
    with path.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        metadata = json.loads(stream.read(size))
    cursor = 0
    for tensor in sorted(metadata.values(), key=lambda t: t["data_offsets"][0]):
        start, stop = tensor["data_offsets"]
        width = {"BF16": 2, "F32": 4}[tensor["dtype"]]
        expect(start == cursor and stop - start == math.prod(tensor["shape"]) * width,
               f"Invalid tensor offsets: {path}")
        cursor = stop
    expect(path.stat().st_size == size + 8 + cursor, f"File size mismatch: {path}")
    return metadata, cursor


def inspect_chain(root, protocol, truth):
    n = protocol["config"]["eval_rows"]
    train, writer, cold, reference = [read(root / f"{name}.json") for name in
                                     ("train_summary", "cold_write_runtime", "cold_read_runtime", "reference_runtime")]
    expect(len({x["pid"] for x in (train, writer, cold, reference)}) == 4, "Producer PIDs are not distinct")
    expect(train["equivalence_check"] == 0.0, "No-slot equivalence failed")
    expect(re.fullmatch("[0-9a-f]{64}", train["base_before"]) and train["base_before"] == train["base_after"],
           "Frozen base fingerprint changed")
    expect(cold["private_truth_open_blocked"] is True, "Cold guard did not reject a private open")
    expect(cold["donor_rows"] == [n - 1, *range(n - 1)], "Cold donor mapping differs from whole-set roll(1)")
    verify(root, train["sha256"], ["cold_input/adapter.safetensors", "hot_ref.json", "train_log.jsonl"])
    verify(root, writer["sha256"], [f"cold_input/states_{d}_{s}.safetensors" for s in SETS for d in ("fp32", "bf16")])
    verify(root, cold["sha256"], [f"cold_outputs/{s}_{c}.json" for s in SETS for c in COLD])
    verify(root, reference["sha256"], [f"reference_outputs/{s}_{BASE}.json" for s in SETS])
    n_layers, _, heads, _, _ = protocol["model_geometry"]
    lo, hi = n_layers // 6, 5 * n_layers // 6
    layers = [round(lo + i * (hi - lo) / 5) for i in range(6)]
    expect(train["layers"] == layers, "Layer list differs from auto selection")
    adapter, _ = header(root / "cold_input" / "adapter.safetensors")
    expect({key.split(".")[0] for key in adapter} == set(map(str, layers))
           and all(t["dtype"] == "F32" for t in adapter.values())
           and sum(math.prod(t["shape"]) for t in adapter.values()) == train["adapter_params"],
           "Adapter parameter geometry mismatch")
    cfg = protocol["config"]
    eval_steps = [*range(cfg["eval_every"], cfg["steps"], cfg["eval_every"]), cfg["steps"]]
    if not cfg["skip_initial_eval"]:
        eval_steps.insert(0, 0)
    actual = [(entry["step"], entry["set"]) for entry in train["eval"]]
    expect(actual == [(step, name) for step in eval_steps for name in (SETS[1], SETS[0], SETS[2])],
           "Missing learning curve checkpoints")
    for case_set in SETS:
        observed = writer["sets"][case_set]
        utf8 = sum(len(r["passage"].encode("utf-8")) for r in truth[case_set])
        numeric(observed["mean_utf8_bytes"], utf8 / n, "mean passage bytes")
        for dtype, tensor_type in (("fp32", "F32"), ("bf16", "BF16")):
            path = root / "cold_input" / f"states_{dtype}_{case_set}.safetensors"
            tensors, payload = header(path)
            shape = [n, heads, 1, cfg["mem_dim"], cfg["mem_dim"]]
            expect(set(tensors) == set(map(str, layers))
                   and all(t["shape"] == shape and t["dtype"] == tensor_type for t in tensors.values()),
                   f"Memory geometry mismatch {path.name}")
            stats = observed["files"][dtype]
            expect(payload == stats["payload_bytes"] and path.stat().st_size == stats["file_bytes"],
                   f"Memory bytes mismatch {path.name}")
            numeric(stats["bytes_per_row"], path.stat().st_size / n, "state bytes per row")
            numeric(stats["file_to_utf8"], path.stat().st_size / utf8, "state-to-text ratio")
    return train


def inspect_inputs(root, p):
    verify(root, read(root / "inputs.json"), ["protocol.json", "private/eval_passages.json",
                                             "private/truth.json", "cold_input/queries.json"])
    verify(ROOT, p["scripts"], ["tools/memkv_repro.py", "tools/audit_memkv_repro.py"])
    verify(UPSTREAM, p["upstream_files"], ["memkv.py", "data.py", "train.py", UP_RESULT])
    expect(digest(UPSTREAM.parent / "UPSTREAM_SOURCE.json") == p["upstream_source_sha256"], "Upstream manifest changed")
    model = Path(p["model_dir"]).resolve()
    expect(model == (root / "fixture_model" if p["config"]["tiny"] else ROOT / "model"), "Unexpected base model path")
    expect(p["model_manifest_sha256"] == digest(model / "SHA256SUMS.txt"), "Model manifest changed")
    keys = [line.split(maxsplit=1)[1].strip().lstrip("*")
            for line in (model / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()]
    verify(model, p["model_files"], keys)
    provenance = read(UPSTREAM.parent / "UPSTREAM_SOURCE.json")
    expect(p["upstream_commit"] == provenance["commit"] == "fdfbf2164068df0ff34f8c1b5a431cbc10105628",
           "Upstream commit mismatch")
    expect(p["upstream_reference"] == read(UPSTREAM / UP_RESULT)["final"], "Upstream metrics mismatch")
    truth = read(root / "private" / "truth.json")
    passages = read(root / "private" / "eval_passages.json")
    questions = read(root / "cold_input" / "queries.json")
    expect(list(truth) == list(SETS), "Unexpected evaluation datasets")
    n = p["config"]["eval_rows"]
    expect(passages == {s: [e["passage"] for e in truth[s]] for s in SETS}, "Passage input differs from truth")
    expect(questions == [dict(set=s, row=i, question=row["question"]) for s in SETS for i, row in enumerate(truth[s])],
           "Public query contents or row order differ from truth")
    expect(all(len(truth[s]) == n for s in SETS), "Wrong evaluation row count")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(UPSTREAM))
    import data
    expect(Path(data.__file__).resolve() == UPSTREAM / "data.py", "Wrong upstream generator")
    for s, facts in zip(SETS, (4, 8, 16), strict=True):
        rows = data.synthetic_examples(n, seed=p["config"]["seed"] + 1, facts=facts, entities=4, split="eval")
        expect(truth[s] == [dict(passage=r.passage, question=r.question, answer=r.answer, aliases=list(r.aliases))
                            for r in rows], f"Evaluation rows not reproducible: {s}")
    return truth


def independent_cases(root, p, truth):
    recorded = read(root / "case_scores.json")
    expect(set(recorded) == set(SETS), "Missing or extra scored datasets")
    recomputed = {}
    for s in SETS:
        expect(set(recorded[s]) == {*COLD, BASE}, f"Missing scored conditions: {s}")
        recomputed[s] = {}
        for cond in (*COLD, BASE):
            folder = "reference_outputs" if cond == BASE else "cold_outputs"
            outputs = read(root / folder / f"{s}_{cond}.json")
            rows = []
            for i, (raw, score, gold) in enumerate(zip(outputs, recorded[s][cond], truth[s], strict=True)):
                tag = f"{s}/{cond}/{i}"
                expect(isinstance(raw["text"], str) and 1 <= len(raw["ids"]) <= p["config"]["max_new_tokens"]
                       and all(isinstance(t, int) and t >= 0 for t in raw["ids"]), f"Invalid generation: {tag}")
                expect(all(raw[k] == score[k] for k in ("ids", "text")), f"Generation changed during scoring: {tag}")
                if cond != BASE:
                    expect(set(raw) == {"ids", "text", "ce"} and raw["ce"] is None,
                           f"Blind generation contains labeled evidence: {tag}")
                else:
                    expect(all(raw[k] == score[k] for k in ("ce", "nll", "target_ids")),
                           f"Reference losses changed during scoring: {tag}")
                expect(len(score["nll"]) == len(score["target_ids"]) > 0
                       and all(math.isfinite(v) and v >= 0 for v in score["nll"])
                       and all(isinstance(t, int) and t >= 0 for t in score["target_ids"]),
                       f"Invalid teacher-forced evidence: {tag}")
                ce = math.fsum(score["nll"]) / len(score["nll"])
                expect(abs(ce - score["ce"]) <= p["acceptance"]["ce_abs_tolerance"], f"CE evidence mismatch: {tag}")
                em, f1 = independent_marks(raw["text"], gold)
                numeric(score["em"], em, tag + "/EM")
                numeric(score["f1"], f1, tag + "/F1")
                rows.append((em, f1, score["ce"]))
            recomputed[s][cond] = np.asarray(rows, dtype=np.float64)
    return recomputed


def independent_summary(p, cases, result):
    n = p["config"]["eval_rows"]
    rng = np.random.default_rng(p["bootstrap_seed"])
    resamples = rng.integers(n, size=(p["bootstrap_draws"], n), dtype=np.int32)
    ranks = [int((p["bootstrap_draws"] - 1) * q) for q in (0.025, 0.975)]
    aliases = {OWN: "memory_correct", HALF: "memory_correct", DONOR: "memory_donor", ZERO: ZERO, BASE: BASE}
    expect(set(result["sets"]) == set(SETS) and result["upstream_reference"] == p["upstream_reference"],
           "Result datasets or upstream reference mismatch")
    expect(p["comparisons"] == {k: list(v) for k, v in CONTRASTS.items()} and p["bootstrap_draws"] == 10000,
           "Unexpected paired-bootstrap protocol")
    for s in SETS:
        observed = result["sets"][s]
        for cond, array in cases[s].items():
            expect(observed["metrics"][cond]["n"] == n, f"Wrong metric denominator: {s}/{cond}")
            for i, name in enumerate(COLS):
                mean = math.fsum(array[:, i]) / n
                numeric(observed["metrics"][cond][name], mean, f"{s}/{cond}/{name}")
                offset = mean - p["upstream_reference"][s][aliases[cond]][name]
                numeric(observed["delta_from_upstream"][cond][name], offset, f"{s}/{cond}/{name}/upstream")
        for contrast, (a, b) in CONTRASTS.items():
            for i, name in enumerate(COLS):
                x, y = cases[s][a][:, i], cases[s][b][:, i]
                differences = x - y
                boot = np.mean(np.take(differences, resamples), axis=1)
                limits = np.partition(boot, ranks)[ranks]
                target = observed["paired"][contrast][name]
                numeric(target["delta"], math.fsum(differences) / n, f"{s}/{contrast}/{name}/delta")
                for j, bound in enumerate(limits):
                    numeric(target["ci"][j], float(bound), f"{s}/{contrast}/{name}/CI")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    root = parser.parse_args().run_dir.resolve()
    p = read(root / "protocol.json")
    truth = inspect_inputs(root, p)
    train = inspect_chain(root, p, truth)
    result = read(root / "result.json")
    independent_summary(p, independent_cases(root, p, truth), result)
    hot = read(root / "hot_ref.json")
    cold = read(root / "cold_outputs" / f"{SETS[1]}_{OWN}.json")
    expect(len(hot) == p["hot_rows"] and hot == cold[:len(hot)], "Hot/cold token IDs or text differ")
    expect(result["hot_cold"] == dict(n=len(hot), matches=len(hot), mismatched_rows=[]), "Wrong recovery summary")
    print(f"AUDIT_OK: {len(SETS) * p['config']['eval_rows']} cases, five conditions, paired 10,000-draw intervals")
    print(f"hot/cold {len(hot)}/{len(hot)}; no-slot diff {train['equivalence_check']}; four distinct producer PIDs")


if __name__ == "__main__":
    main()
