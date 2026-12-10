"""Read-only independent audit of 1.7B-02b streams, CE checks, and sealed outputs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import struct
import sys

import numpy as np

sys.dont_write_bytecode = True
import memkv_stream_behavior_02b as S
import memkv_repro as R


def check(ok, message):
    if not ok:
        raise ValueError(message)


def files(root, manifest, expected):
    check(set(manifest) == set(expected), f"Manifest entries differ: {root}")
    R.verify(root, manifest)


def same(actual, expected, where):
    if isinstance(expected, dict):
        check(set(actual) == set(expected), f"Different keys at {where}")
        for key in expected:
            same(actual[key], expected[key], f"{where}/{key}")
    elif isinstance(expected, list):
        check(len(actual) == len(expected), f"Different length at {where}")
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            same(a, b, f"{where}/{i}")
    elif isinstance(expected, float):
        check(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12), f"{where}: {actual} != {expected}")
    else:
        check(actual == expected, f"{where}: {actual} != {expected}")


def inputs(root, p):
    check(p["experiment"] == "1.7B-02b", "Wrong experiment")
    manifest = R.read(root / "inputs.json")
    files(root, manifest, ("protocol.json", "private/eval_streams.json", "private/truth.json", "cold_input/queries.json"))
    check(p["official_eval_02_sha256"] == S.SEALED_EVAL_02, "Official eval fingerprints changed")
    if (p["config"]["seed"], p["config"]["eval_pairs"]) == (1702, 24):
        check(all(manifest[key] == sha for key, sha in S.SEALED_EVAL_02.items()), "Official eval did not match 02")
    files(S.ROOT, p["scripts"], ("tools/memkv_stream_behavior_02b.py", "tools/audit_memkv_stream_behavior_02b.py",
                                  "tools/memkv_repro.py"))
    files(R.UPSTREAM, p["upstream_files"], ("memkv.py", "data.py", "train.py"))
    source = R.UPSTREAM.parent / "UPSTREAM_SOURCE.json"
    pinned = R.read(source)
    check(p["upstream_commit"] == pinned["commit"] == R.COMMIT and
          p["upstream_source_sha256"] == R.digest(source), "Upstream source metadata changed")
    check(p["upstream_files"] == {r["file"]: r["sha256"] for r in pinned["files"] if r["file"] in p["upstream_files"]},
          "Upstream files differ from snapshot manifest")
    model = Path(p["model_dir"]).resolve()
    tiny = p["config"]["tiny"]
    check(model == (root / "fixture_model" if tiny else S.ROOT / "model"), "Unexpected base model path")
    check(p["revision"] == ("tiny-fixture" if tiny else R.REVISION), "Wrong base model revision")
    check(p["model_manifest_sha256"] == R.digest(model / "SHA256SUMS.txt"), "Model manifest changed")
    check(p["model_files"] == R.model_manifest(model), "Model files changed")
    check(p["name_pools"] == {k: list(v) for k, v in S.POOLS.items()} and
          p["templates"] == {k: {kind: list(a) for kind, a in bank.items()} for k, bank in S.FORMS.items()},
          "Frozen data design mismatch")
    check(p["prompts"] == dict(system=S.SYSTEM_PROMPT, questions=S.QUESTION_FORMS,
                               note_system=S.NOTE_SYSTEM_PROMPT, note_rule=S.NOTE_RULE,
                               full_text_numbering="第{i+1}轮：{t}"), "Frozen prompt design mismatch")
    train_names, test_names = [set(p["name_pools"][x]) for x in ("train", "eval")]
    train_templates, test_templates = [{t for pair in p["templates"][x].values() for t in pair}
                                       for x in ("train", "eval")]
    check(not (train_names & test_names or train_templates & test_templates), "Name/template leakage")
    check(len(train_templates) == 60 and all(len(forms) == 12 for forms in p["templates"]["train"].values())
          and all(len(forms) == 2 for forms in p["templates"]["eval"].values()), "Wrong template counts")
    forbidden = ("完全准确", "确实没错", "纯属虚假", "根本不对", "不再沿用旧习惯", "彻底更换", "姑且临时选一回")
    check(not any(phrase in t for t in train_templates for phrase in forbidden), "Held-out phrase in training templates")
    streams = R.read(root / "private" / "eval_streams.json")
    queries = R.read(root / "cold_input" / "queries.json")
    truth = R.read(root / "private" / "truth.json")
    check(p["counts"] == dict(trajectories=len(streams), queries=len(queries)), "Wrong input counts")
    reconstructed = S.seal(S.material(p["config"]))
    check(reconstructed == (streams, queries, truth), "Sealed evaluation differs from generator")
    check(len(queries) == len(truth["queries"]), "Wrong query truth length")
    rows_by_track = defaultdict(dict)
    for q, gold in zip(queries, truth["queries"], strict=True):
        check(set(q) == {"qid", "row", "question"} and q["qid"] == gold["qid"] and q["row"] == gold["row"],
              "Cold public input has unexpected fields")
        rows_by_track[q["row"]][gold["role"]] = (q, gold)
    lengths = {"in_dist": (8, 13), "long_ood": (16, 20)}
    for row, (turns, track) in enumerate(zip(streams, truth["trajectories"], strict=True)):
        events = track["events"]
        task, shape, split = track["task"], track["shape"], track["split"]
        peer = truth["trajectories"][row ^ 1]
        low, high = lengths[split]
        check(low <= len(turns) == len(events) <= high, "Wrong trajectory length")
        check(all(track[k] == peer[k] for k in ("task", "split", "shape", "pair", "names", "topics"))
              and track["side"] == row % 2, "Broken mirror identity")
        check(set(track["names"]) <= test_names and all(e["template"].startswith("eval/") for e in events),
              "Wrong name or event template partition")
        check(all(e["role"] == f["role"] and e["stage"] == f["stage"] and e["value"] != f["value"]
                  for e, f in zip(events, peer["events"], strict=True)), "Broken mirrored event schedule")
        check(len(set(track["names"] if task == "trust" else track["topics"])) == 2, "Objects are not distinct")
        if task == "trust":
            check(not (set(track["names"][0]) & set(track["names"][1])), "Trust source names share a character")
        actors = [[e for e in events if e["role"] == role] for role in (0, 1)]
        goal_roles = {0} if shape == "steady" else {0, 1}
        min_bystander = 3 if task == "trust" else 2
        check(set(rows_by_track[row]) == goal_roles and len(actors[0]) >= 2 and len(actors[1]) >= min_bystander,
              "Invalid object query coverage")
        indices = [i for i, e in enumerate(events) if e["role"] == 0]
        check(indices[-1] - indices[0] + 1 > len(indices), "Objects are not interleaved")
        # Audit event semantics independently of the generator's answer fields.
        for role, (query, gold) in rows_by_track[row].items():
            obj = actors[role]
            a, b = obj[0]["value"], obj[-1]["value"]
            certain = b if role == 0 and shape == "true_reversal" else a
            swapped_query, swapped_gold = rows_by_track[row ^ 1][role]
            check(query["question"] == swapped_query["question"] and gold["gold"] == certain
                  and gold["recent"] == b and gold["donor_gold"] == swapped_gold["gold"]
                  and gold["gold"] != swapped_gold["gold"], "Counterfactual target or query mismatch")
        target = actors[0]
        before = [e for e in target if e["stage"] == "old"]
        after = target[len(before):]
        check(len({e["value"] for e in before}) == 1 and len({e["value"] for e in actors[1]}) == 1
              and all(e["stage"] == "old" for e in actors[1]), "Bystander baseline or target prefix unstable")
        if shape == "true_reversal":
            if task == "trust":
                check(3 <= len(before) <= 4 and 4 <= len(after) <= 5
                      and all(e["stage"] == "new" for e in after), "Invalid true trust reversal")
            else:
                stages = [e["stage"] for e in after]
                if track["pair"] % 2 == 0:
                    check(2 <= len(before) <= 3 and stages == ["switch", "new"], "Invalid explicit habit switch")
                else:
                    check(len(before) == 3 and stages == ["new"] * 4, "Invalid sustained habit switch")
        elif shape == "steady":
            check(not after and (5 <= len(before) <= 7 if task == "trust" else 3 <= len(before) <= 5),
                  "Invalid steady target")
        else:
            check(len(after) == 1 and after[0] in events[-2:]
                  and (after[0]["stage"] == "new" and 6 <= len(before) <= 7 if task == "trust" else
                       after[0]["stage"] == "exception" and 3 <= len(before) <= 5), "Invalid late exception")
        if after:
            check(len({e["value"] for e in after}) == 1 and after[0]["value"] != before[0]["value"],
                  "Reversal must have a different target value")
    return streams, queries, truth["queries"]


def state_header(path):
    with path.open("rb") as handle:
        size, = struct.unpack("<Q", handle.read(8))
        meta = json.loads(handle.read(size))
    pos = 0
    for record in sorted(meta.values(), key=lambda item: item["data_offsets"][0]):
        start, end = record["data_offsets"]
        width = {"F32": 4, "BF16": 2}[record["dtype"]]
        check(start == pos and end - start == width * math.prod(record["shape"]), "Invalid state offsets")
        pos = end
    check(path.stat().st_size == size + 8 + pos, "Invalid safetensors file size")
    return meta, pos


def chain(root, p, streams, result):
    names = ("train_summary", "cold_write_runtime", "cold_read_runtime", "reference_runtime")
    files(root, result["sha256"], [*(name + ".json" for name in names), "case_scores.json"])
    train, writer, cold, reference = (R.read(root / (n + ".json")) for n in names)
    check(len({x["pid"] for x in (train, writer, cold, reference)}) == 4, "Producer processes are not distinct")
    check(cold["private_open_blocked"] is True, "Cold process did not block private data")
    check(re.fullmatch("[0-9a-f]{64}", train["base_before"]) and train["base_before"] == train["base_after"],
          "Base fingerprint changed")
    check(p["gates"]["streaming_seq_max_abs_diff"] == 1e-4 and p["gates"]["no_slot_diff"] == 0.0
          and p["gates"]["capture_cross_row_diff"] == 0.0 and p["gates"]["end_to_end_bf16_rel_l2"] == 0.03,
          "Equivalence gates changed")
    eq = train["equivalence"]
    check(eq["no_slot_diff"] == 0. and eq["capture_cross_row_diff"] == 0.
          and 0. <= eq["streaming_seq_max_abs_diff"] <= 1e-4
          and eq["streaming_seq_max_abs_diff"] == max(eq["per_layer"].values())
          and 0. <= eq["end_to_end_bf16_rel_l2"] <= 0.03
          and eq["end_to_end_bf16_rel_l2"] == max(eq["per_layer_e2e_rel_l2"].values()), "Equivalence check failed")
    check(eq["checked_tasks"] == list(S.TASKS) and len(eq["checked_turn_counts"]) == 2
          and all(6 <= n <= 14 for n in eq["checked_turn_counts"]), "Unexpected equivalence sample")
    causal_gate = p["gates"]["causal_prefix_answer_leak_max_abs"]
    side_gate = p["gates"]["side_channel_ce_diff"]
    ce_gate = p["gates"]["teacher_loss_full_logits_ce_max_abs"]
    check((causal_gate, side_gate, ce_gate) == (1e-2, 0.15, 0.0 if p["config"]["device"] == "cpu" else 1e-2),
          "Teacher-forcing gates changed")
    check(0. <= eq["causal_prefix_answer_leak_max_abs"] <= causal_gate
          and 0. <= eq["teacher_loss_full_logits_ce_max_abs"] <= ce_gate,
          "Causal-prefix or full-logit CE check failed")
    prompt = eq["causal_prefix_prompt_tokens"]
    answer_a, answer_b = eq["causal_prefix_answer_tokens"]
    prompt_lengths = eq["teacher_loss_full_logits_prompt_tokens"]
    check(0 < answer_b < answer_a and eq["causal_prefix_width"] == prompt + answer_a
          and prompt_lengths[:2] == [prompt, prompt] and len(set(prompt_lengths)) == 2,
          "Probe does not cover uneven answers and prompt widths")
    side = train["side_channel_check"]
    diffs = []
    for condition in ("correct", "donor", "zero"):
        batched, single = (side[f"{mode}_{condition}_ce"] for mode in ("batched", "single"))
        check(all(x >= 0 and math.isfinite(x) for x in (batched, single)), "Invalid side-channel CE")
        diffs.append(abs(batched - single))
    same(side["max_abs_batched_vs_single_diff"], max(diffs), "maximum side-channel CE difference")
    check(side["max_abs_batched_vs_single_diff"] <= side_gate, "Batched-vs-single CE check failed")
    c = p["config"]
    records = S.material(c)
    rows = [[i, role] for i, e in enumerate(records) if e["task"] == "trust" and e["split"] == "in_dist"
            and e["pair"] < c["curve_pairs"] for role in range(2)]
    expected = rows if c["curve_pairs"] == 1 else rows[:8]
    check(side["rows_and_roles"] == expected and side["n_queries"] == len(expected), "Wrong CE comparison sample")
    files(root, train["sha256"], ("cold_input/adapter.safetensors", "hot_ref.json", "train_log.jsonl"))
    files(root, writer["sha256"], ("cold_input/states_fp32.safetensors", "cold_input/states_bf16.safetensors"))
    files(root, cold["sha256"], [f"cold_outputs/{condition}.json" for condition in R.COLD])
    files(root, reference["sha256"], ("reference_outputs/notes.json", f"reference_outputs/{S.BASE}.json",
                                      f"reference_outputs/{S.NOTE}.json"))
    log = [json.loads(line) for line in (root / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    check(log[0] == dict(event="equivalence", **eq), "Logged equivalence differs")
    check(log[-1] == dict(event="side_channel_check", **side), "Logged side-channel check differs")
    eval_steps = [*range(c["eval_every"], c["steps"], c["eval_every"]), c["steps"]]
    check([row["step"] for row in train["eval_spans"]] == eval_steps
          and train["eval_spans"] == [row for row in log if row["event"] == "eval"], "Learning curve checkpoints missing")
    n_layers, _, heads, _, _ = p["model_geometry"]
    low, high = n_layers // 6, 5 * n_layers // 6
    levels = [round(low + i * (high - low) / 5) for i in range(6)]
    check(levels == train["layers"] and set(map(str, levels)) == set(eq["per_layer"]), "Incorrect hooked layers")
    adapter, _ = state_header(root / "cold_input" / "adapter.safetensors")
    check({name.split(".")[0] for name in adapter} == set(map(str, levels)) and
          train["adapter_params"] == sum(math.prod(item["shape"]) for item in adapter.values()),
          "Wrong adapter parameter layout")
    source = sum(len(turn.encode("utf-8")) for seq in streams for turn in seq)
    check(writer["source_utf8_bytes"] == source and writer["turns"] == sum(map(len, streams)),
          "Wrong source size or turn counts")
    for precision, dtype in (("fp32", "F32"), ("bf16", "BF16")):
        path = root / "cold_input" / f"states_{precision}.safetensors"
        meta, payload = state_header(path)
        shape = [len(streams), heads, 1, c["mem_dim"], c["mem_dim"]]
        check(set(meta) == set(map(str, levels)) and
              all(item["dtype"] == dtype and item["shape"] == shape for item in meta.values()),
              "Invalid stored state dimensions")
        recorded = writer["files"][precision]
        check((recorded["file_bytes"], recorded["payload_bytes"]) == (path.stat().st_size, payload),
              "Wrong state bytes")
        same(recorded["file_bytes_per_trajectory"], path.stat().st_size / len(streams), "bytes per trajectory")
        same(recorded["file_to_source_utf8"], path.stat().st_size / source, "byte ratio")
    return train, reference


def diagnostics(root, train, truth):
    path = root / "diag_result.json"
    if not path.exists():
        return
    d = R.read(path)
    check(d["adapter_sha256"] == train["sha256"]["cold_input/adapter.safetensors"], "Diagnostic adapter hash differs")
    producer_pids = {R.read(root / f"{stem}.json")["pid"] for stem in
                     ("train_summary", "cold_write_runtime", "cold_read_runtime", "reference_runtime")}
    check(d["pid"] not in producer_pids and d["state_dtype"] == "float32", "Diagnostics not from fresh FP32 read")
    check(set(d["timing"]) == {"model_load", "habit_matched_count", "trust_template_breakdown"}
          and all(entry["seconds"] >= 0 for entry in d["timing"].values()), "Invalid diagnostics timing")
    habit = d["habit_matched_count"]
    cases = habit["cases"]
    unique = {(r["name"], r["topic"], r["old"], r["new"]) for r in cases}
    check(1 <= len(cases) == len(unique) <= 24 and all(r["name"] in S.POOLS["eval"] and r["old"] != r["new"]
                                                     for r in cases), "Invalid habit probe tuples")
    check(set(habit["patterns"]) == {"train", "eval"}, "Incomplete habit diagnostic template banks")
    for patterns in habit["patterns"].values():
        check(set(patterns) == set(S.HABIT_PROBES), "Incomplete habit diagnostic patterns")
        for row in patterns.values():
            check(row["n"] == len(cases) and row["pred_old"] >= 0 and row["pred_new"] >= 0
                  and row["pred_old"] + row["pred_new"] <= len(cases), "Invalid habit diagnostic counts")
            for candidate in ("pred_old", "pred_new"):
                same(row[f"{candidate}_rate"], row[candidate] / len(cases), candidate)
    target = [row for row in truth if (row["task"], row["split"]) == ("trust", "in_dist")]
    trust = d["trust_template_breakdown"]
    check(set(trust) == set(S.TRUST_PROBES), "Incomplete trust diagnostic variants")
    for row in trust.values():
        check(row["n"] == len(target) and set(row["by_shape"]) == {r["shape"] for r in target},
              "Invalid trust diagnostic counts")
        for shape, entry in row["by_shape"].items():
            check(entry["n"] == sum(x["shape"] == shape for x in target)
                  and 0 <= entry["hits"] <= entry["n"], "Invalid trust diagnostic shape counts")
            same(entry["accuracy"], entry["hits"] / entry["n"], shape)
        labels = {"采信", "核实"}
        check(set(row["confusion"]) == labels, "Invalid trust confusion labels")
        for label, predicted in row["confusion"].items():
            check(set(predicted) == labels | {"other"} and all(type(x) is int and x >= 0 for x in predicted.values())
                  and sum(predicted.values()) == sum(x["gold"] == label for x in target),
                  "Invalid trust confusion totals")
        hits = sum(row["confusion"][label][label] for label in labels)
        check(hits == sum(entry["hits"] for entry in row["by_shape"].values()), "Trust confusion diagonal mismatch")
        same(row["overall_acc"], hits / len(target), "trust diagnostic overall accuracy")


def canonical(text):
    return text.strip().strip(" \t、，。！？；：,.!?;:「」『』“”\"'").strip()


def independent_cases(root, p, truth, queries):
    expected = R.read(root / "case_scores.json")
    recomputed = [dict(**row, conditions={}) for row in truth]
    for cond in S.CONDITIONS:
        if cond == S.RECENCY:
            answers = [{"text": gold["recent"]} for gold in truth]
        else:
            directory = "cold_outputs" if cond in R.COLD else "reference_outputs"
            answers = R.read(root / directory / f"{cond}.json")
        for i, (answer, row) in enumerate(zip(answers, recomputed, strict=True)):
            if cond != S.RECENCY:
                check(answer["qid"] == i and answer["ce"] is None
                      and 1 <= len(answer["ids"]) <= p["config"]["max_new_tokens"]
                      and all(type(t) is int and t >= 0 for t in answer["ids"]), f"Invalid generation: {cond}/{i}")
            if cond in R.COLD:
                correct_row = None if cond == S.ZERO else queries[i]["row"] ^ int(cond == S.DONOR)
                check(answer["state_row"] == correct_row, f"Wrong donor or own state row: {cond}/{i}")
            guess = canonical(answer["text"])
            row["conditions"][cond] = dict(text=answer["text"], exact=guess == row["gold"],
                                           donor_exact=guess == row["donor_gold"])
    same(expected, recomputed, "case_scores")
    return recomputed


def independent_metrics(cases, p, outcome):
    names = {"all"}
    for row in cases:
        task, split, shape = [row[k] for k in ("task", "split", "shape")]
        names.update((task, f"{task}/{split}", f"{task}/{split}/{shape}"))
    check(set(outcome) == names and p["bootstrap"]["draws"] == 10000
          and p["contrasts"] == {name: list(contrast) for name, contrast in S.DELTAS.items()},
          "Unexpected analysis groups or bootstrap protocol")
    metrics = (*S.CONDITIONS, "donor_adoption")
    for name in names:
        wanted = name.split("/")
        rows = [q for q in cases if name == "all" or [q["task"], q["split"], q["shape"]][:len(wanted)] == wanted]
        pairs = defaultdict(lambda: defaultdict(dict))
        for row in rows:
            key = (row["task"], row["split"], row["parent_shape"])
            pairs[key][row["pair"]][(row["role"], row["side"])] = row["conditions"]
        arrays = {}
        for condition in metrics:
            donor = condition == "donor_adoption"
            label = S.DONOR if donor else condition
            field = "donor_exact" if donor else "exact"
            arrays[condition] = []
            for key in sorted(pairs):
                cluster = []
                for _, members in sorted(pairs[key].items()):
                    role_ids = {role for role, _ in members}
                    check(len(role_ids) * 2 == len(members), "Incomplete role mirror")
                    counts = [sum(members[role, side][label][field] for side in (0, 1)) for role in sorted(role_ids)]
                    cluster.append((sum(counts), counts.count(2)))
                arrays[condition].append(np.asarray(cluster))
        total = len(rows)
        pairs_total = total // 2
        observed = outcome[name]
        check(observed["mirror_clusters"] == sum(len(g) for g in pairs.values()), "Incorrect cluster count")
        for label, blocks in arrays.items():
            hits, both = map(int, sum(block.sum(axis=0) for block in blocks))
            same(observed["metrics"][label], dict(hits=hits, n=total, mirror_both=both, mirror_n=pairs_total,
                                                  accuracy=hits / total, mirror_accuracy=both / pairs_total),
                 f"{name}/{label}")
        generator = np.random.default_rng(p["bootstrap"]["seed"])
        indices = [generator.integers(0, len(pairs[key]), (10000, len(pairs[key])), dtype=np.int32)
                   for key in sorted(pairs)]
        ranks = [int(9999 * pctl) for pctl in (.025, .975)]
        for contrast, (left, right) in S.DELTAS.items():
            for i, (key, n) in enumerate(zip(("accuracy", "mirror_accuracy"), (total, pairs_total), strict=True)):
                values = [a[:, i] - b[:, i] for a, b in zip(arrays[left], arrays[right], strict=True)]
                samples = sum(np.take(v, ix).sum(axis=1) for v, ix in zip(values, indices, strict=True)) / n
                ci = np.partition(samples, ranks)[ranks].tolist()
                same(observed["comparisons"][contrast][key],
                     dict(delta=sum(map(int, map(np.sum, values))) / n, ci=ci), f"{name}/{contrast}/{key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    root = parser.parse_args().run_dir.resolve()
    p = R.read(root / "protocol.json")
    result = R.read(root / "result.json")
    streams, queries, truth = inputs(root, p)
    train, reference = chain(root, p, streams, result)
    diagnostics(root, train, truth)
    cases = independent_cases(root, p, truth, queries)
    independent_metrics(cases, p, result["groups"])
    notes = R.read(root / "reference_outputs" / "notes.json")
    check(len(notes) == len(streams), "Missing notes")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(p["model_dir"], local_files_only=True)
    for row, note in enumerate(notes):
        text = " ".join(note["text"]) if p["config"]["tiny"] else note["text"]
        count = len(tokenizer.encode(text, add_special_tokens=False))
        check(note["row"] == row and note["utf8_bytes"] == len(note["text"].encode("utf-8")) <= 80
              and note["tokens"] == count <= 24, f"Note budget violated at row {row}")
    same(result["notes"]["mean_utf8_bytes"], sum(n["utf8_bytes"] for n in notes) / len(notes), "mean note bytes")
    hot = R.read(root / "hot_ref.json")
    cold = R.read(root / f"cold_outputs/{S.OWN}.json")
    width = p["config"]["eval_batch_size"]
    n_batches = (len(queries) + width - 1) // width
    starts = sorted({i * (n_batches - 1) // 3 * width for i in range(4)})
    expected_hot = [i for start in starts for i in range(start, min(start + width, len(queries)))]
    check([q["qid"] for q in hot] == expected_hot and hot, "Wrong hot recovery sample")
    check(all(q["ids"] == cold[q["qid"]]["ids"] and q["text"] == cold[q["qid"]]["text"] for q in hot),
          "Hot/cold token outputs differ")
    same(result["hot_cold"], dict(total=len(hot), matches=len(hot), mismatched_qids=[]), "hot recovery summary")
    accuracy = result["groups"]["all"]["metrics"][S.BASE]["accuracy"]
    same(reference["conditions"][S.BASE]["all/all"]["accuracy"], accuracy, "full text precheck")
    task_rates = {task: result["groups"][task]["metrics"][S.BASE]["accuracy"] for task in S.TASKS}
    for task, rate in task_rates.items():
        same(reference["conditions"][S.BASE][f"{task}/all"]["accuracy"], rate, f"full text precheck / {task}")
    trust_anchors = {}
    for shape in ("steady", "bystander"):
        hits = sum(result["groups"][f"trust/{sp}/{shape}"]["metrics"][S.BASE]["hits"] for sp in S.SPLITS)
        n = sum(result["groups"][f"trust/{sp}/{shape}"]["metrics"][S.BASE]["n"] for sp in S.SPLITS)
        trust_anchors[shape] = hits / n
        same(reference["conditions"][S.BASE][f"trust/{shape}"]["accuracy"], trust_anchors[shape], f"full text precheck / trust/{shape}")
    check(p["gates"]["base_in_context_habit_accuracy"] == 0.90 and p["gates"]["base_in_context_trust_anchor_accuracy"] == 0.85,
          "Unexpected full text precheck thresholds")
    passed = (task_rates["habit"] >= 0.90 and trust_anchors["steady"] >= 0.85)
    check(reference["base_reference_gate_passed"] is passed and result["base_reference_gate_passed"] is passed,
          "Wrong reference gate summary")
    print(f"AUDIT_OK: {len(streams)} trajectories / {len(queries)} questions; {len(hot)}/{len(hot)} hot/cold; "
          f"four distinct producer PIDs; no-slot {train['equivalence']['no_slot_diff']}; "
          f"streaming diff {train['equivalence']['streaming_seq_max_abs_diff']:.3g}; "
          "10,000 stratified mirror-pair bootstrap draws.")
    eq = train["equivalence"]
    print(f"causal_prefix_answer_leak_max_abs={eq['causal_prefix_answer_leak_max_abs']:.9g}; "
          f"teacher_loss_full_logits_ce_max_abs={eq['teacher_loss_full_logits_ce_max_abs']:.9g}; "
          f"side_channel_ce_diff={train['side_channel_check']['max_abs_batched_vs_single_diff']:.9g}")


if __name__ == "__main__":
    main()
