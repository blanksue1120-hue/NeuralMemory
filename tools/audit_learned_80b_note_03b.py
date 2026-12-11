"""Read-only 1.7B-03b audit, including a prepare-only preflight."""

import argparse
import json
import math
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import audit_learned_80b_note_03 as A
import learned_80b_note_03 as B
import learned_80b_note_03b as E
import memkv_repro as R
import memkv_stream_behavior_02b as S

from audit_learned_80b_note_03 import manifest, relative, require


def check_prepare(root, p):
    c = p["config"]
    require(p["experiment"] == "1.7B-03b" and p["eval_seed"] == 1702 and p["train_seed"] == c["seed"] and
            p["gates"] == E.GATES and p["bootstrap"] == E.BOOTSTRAP and p["budgets"] == {"bytes": 80, "tokens": 24}, "Protocol mismatch")
    require(p["prompts"] == dict(note_system=E.NOTE_SYSTEM_V3, note_rule=E.NOTE_RULE_V3, reader_system=S.SYSTEM_PROMPT) and
            not any(word in "".join(p["prompts"][k] for k in ("note_system", "note_rule")) for word in E.FORBIDDEN_PROMPT),
            "Writer prompt mismatch or dataset cue")
    known = {"protocol.json", "private/eval_streams.json", "private/truth.json", "cold_input/queries.json", "private/eval_extra.json",
             "cold_input/queries_extra.json", "private/dev_open.json", "private/suite_a_dev.json"}
    spec = p["memkv"]
    if spec["mock"]:
        known.add("cold_input/memkv_adapter.safetensors")
    inputs = R.read(root / "inputs.json")
    manifest(root, inputs, known)
    manifest(R.ROOT, p["scripts"], {f"tools/{f}" for f in E.FILES})
    manifest(R.UPSTREAM, p["upstream"], {"memkv.py", "data.py", "train.py"})
    official = R.model_manifest(R.MODEL)
    md = Path(p["model_dir"])
    require(md == (root / "fixture_model" if c["tiny"] else R.MODEL) and
            p["revision"] == ("tiny-fixture" if c["tiny"] else R.REVISION) and
            p["model_files"] == (R.model_manifest(md) if c["tiny"] else official) and p["official_model_files"] == official and
            p["model_manifest_sha256"] == R.digest(md / "SHA256SUMS.txt"), "Frozen model seal mismatch")
    require(c["tiny"] == spec["mock"] and (spec["source"] is None) == spec["mock"], "Memory adapter mode mismatch")
    if spec["mock"]:
        manifest(root, spec["hashes"], {"cold_input/memkv_adapter.safetensors"})
        mem_cfg = S.DEFAULTS | S.FIXED | {"mem_dim": 8}
    else:
        source = Path(spec["source"])
        prior = R.read(source / "protocol.json")
        require(prior["experiment"] == "1.7B-02b" and prior["revision"] == R.REVISION and prior["model_files"] == official and
                spec["hashes"] == B.PIN, "Pinned 02b source mismatch")
        manifest(source, spec["hashes"], B.PIN)
        R.verify(source, S.SEALED_EVAL_02)
        mem_cfg = prior["config"]
    keys = ("layers", "mem_dim", "n_states", "slots_per_state", "routing", "read_mode", "memory", "write_source",
            "route_temperature", "decay_bias", "beta_bias", "slot_bias", "chunk_size", "write_sub_batch")
    require(spec["config"] == ({k: mem_cfg[k] for k in keys} | {k: c[k] for k in ("tiny", "device", "dtype", "eval_batch_size")}),
            "Memory adapter configuration differs from source")
    a, extra, dev, a_dev, pools, splits, legacy = E.data(c)
    streams_a, queries_a, truth = S.seal(a)
    extra_queries = B.public_queries(extra)
    for key, expected in (("private/eval_streams.json", streams_a), ("cold_input/queries.json", queries_a),
                          ("private/truth.json", truth), ("private/eval_extra.json", extra), ("cold_input/queries_extra.json", extra_queries),
                          ("private/dev_open.json", dev), ("private/suite_a_dev.json", a_dev)):
        require(R.read(root / key) == expected, f"Data regeneration differs for {key}")
    require(p["suite_a_official"] == (c["eval_pairs"] == 24) and p["official_eval_02_sha256"] == S.SEALED_EVAL_02 and
            p["legacy_eval03"] == E.legacy_hashes(extra), "Evaluation provenance mismatch")
    if p["suite_a_official"]:
        require(all(inputs.get(k) == h for k, h in S.SEALED_EVAL_02.items()) and p["legacy_eval03"] == E.PREVIOUS,
                "Official Suite A or 03 legacy suite mismatch")
        print("SEALED_EVAL_02_MATCH; SEALED_LEGACY_03_MATCH", flush=True)
    require(len(E.OPEN_TRAIN_SCENARIOS) == 18 and len(E.DEV_CASES) == 8 and len(dev) == 16 and len(E.B4_NAMES) == 8 and
            len(extra[E.B4]) == (18 if c["tiny"] else 48) and p["dev_counts"] == {"suite_a_dev": len(a_dev), "dev_open": len(dev)},
            "Open-world train/dev/test shape mismatch")
    for rows in (dev, *(extra[k] for k in E.MIRRORED if k != B.A)):
        for i in range(0, len(rows), 2):
            left, right = rows[i:i + 2]
            require(left["name"] == right["name"] and left["topics"] == right["topics"] and left["shape"] == right["shape"] and
                    left["questions"] == right["questions"] and len(left["turns"]) == len(right["turns"]) and
                    all(x != y for x, y in zip(left["gold"], right["gold"], strict=True)), "Broken held-out mirror")
    require(all("候选" not in q and not q.startswith("规则") for rows in (dev, extra[B.B2], extra[E.B4])
                for ep in rows for q in ep["questions"]), "Open-format question includes candidates")
    train_open = E.open_training()
    for group, streams in train_open.items():
        expected = 1 if group == "open_single" else 2
        require(all(len({turn["name"] for turn in row}) == len({turn["attr"] for turn in row}) == expected for row in streams),
                "Open training streams have wrong entity or attribute count")
    for other, rows in (("dev_open", dev), ("b4", extra[E.B4])):
        held = [e for row in rows for e in row["events"]]
        for group, streams in train_open.items():
            for key in ("name", "attr", "value", "text", "form"):
                require(not ({e[key] for r in streams for e in r} & {e[key] for e in held}),
                        f"{group}/{other} leaks a {key}")
    require(p["separation"] == splits and p["transition_buckets"] == {k: {b: len(v) for b, v in rows.items()} for k, rows in pools.items()},
            "Recorded split or bucket counts do not match regenerated training")
    tokenizer = E.official_tokenizer()
    budgets = E.budget_report(tokenizer, pools, a, dev, a_dev, extra, legacy)
    require(p["canonical_budget"] == budgets and all(x["overflow"] == 0 and x["max_bytes"] <= 80 and x["max_tokens"] <= 24 for x in budgets.values()),
            "Budget report does not match the official tokenizer")
    queries = E.public(root, p)
    streams = {B.A: streams_a} | {bank: [ep["turns"] for ep in rows] for bank, rows in extra.items()}
    require(p["counts"] == {k: [len(streams[k]), len(v)] for k, v in queries.items()}, "Wrong evaluation bank counts")
    print(f"PREPARE_AUDIT_OK: {len(splits['pairwise'])} split comparisons; {len(budgets)} budget groups; overflow=0", flush=True)
    return c, streams, queries, truth, extra, a_dev, dev, tokenizer


def check_training(root, p, c, a_dev, dev):
    train = R.read(root / "train_summary.json")
    manifest(root, train["sha256"], {"cold_input/note_lora.safetensors", "train_log.jsonl", "hot_ref.json"})
    require(train["base_before"] == train["base_after"] and re.fullmatch(r"[0-9a-f]{64}", train["base_before"]) and
            train["no_lora_diff"] == 0. and 0 <= train["teacher_loss_full_logits_ce_max_abs"] <= 1e-2,
            "Writer equivalence or frozen base mismatch")
    allocation = E.sample_allocation(c["batch_size"])
    require(train["allocation"] == allocation and set(train["samples"]) == set(allocation) and
            (c["batch_size"] != 16 or allocation == E.ALLOC), "Training batch allocation mismatch")
    for key, allocation_n in allocation.items():
        buckets = sorted(p["transition_buckets"][key])
        samples = train["samples"][key]
        q, r = divmod(allocation_n * c["steps"], len(buckets))
        expected = {bucket: q + int(i < r) for i, bucket in enumerate(buckets) if q or i < r}
        require(samples == expected, "Training did not cycle the sealed bucket inventory")
    logs = [json.loads(line) for line in (root / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    require(len(logs) == c["steps"], "Missing training steps")
    curve = []
    n_a = len(S.seal(a_dev)[1])
    n_open = sum(len(row["questions"]) for row in dev)
    for i, row in enumerate(logs, 1):
        required = i % c["eval_every"] == 0 or i == c["steps"]
        require(row["step"] == i and math.isfinite(row["loss"]) and math.isfinite(row["grad_norm"]) and
                math.isclose(row["lr"], B.learning_rate(i, c), abs_tol=1e-12) and ("validation" in row) == required,
                "Invalid training or validation log")
        if not required:
            continue
        check = row["validation"]
        for key, n_trajectory, n_query in (("suite_a", len(a_dev), n_a), ("dev_open", len(dev), n_open)):
            metrics = check[key]
            require((metrics["trajectories"], metrics["queries"]) == (n_trajectory, n_query) and
                    0 <= metrics["reader_hits"] <= n_query and 0 <= metrics["note_exact_matches"] <= n_trajectory and
                    metrics["frozen_reader_accuracy"] == metrics["reader_hits"] / n_query and
                    metrics["note_exact_match"] == metrics["note_exact_matches"] / n_trajectory and
                    0 <= metrics["mean_bytes"] <= 80, "Checkpoint validation counts are inconsistent")
        score = (check["suite_a"]["reader_hits"] / n_a + check["dev_open"]["reader_hits"] / n_open) / 2
        require(check["selection_score"] == score and check["step"] == i, "Selection-score formula differs")
        curve.append(check)
    best = sorted(curve, key=lambda row: (-row["selection_score"], -row["suite_a"]["note_exact_match"], row["step"]))[0]
    require(curve == train["curve"] and best["step"] == train["selected_step"] and
            best["lora_tensor_sha256"] == train["selected_lora_tensor_sha256"], "Wrong selected checkpoint")
    config = R.read(Path(p["model_dir"]) / "config.json")
    h, d, inner = (config[k] for k in ("hidden_size", "head_dim", "intermediate_size"))
    q, kv = (config[k] * d for k in ("num_attention_heads", "num_key_value_heads"))
    geometry = dict(q_proj=(h, q), k_proj=(h, kv), v_proj=(h, kv), o_proj=(q, h),
                    gate_proj=(h, inner), up_proj=(h, inner), down_proj=(inner, h))
    expected = {}
    for i in range(config["num_hidden_layers"]):
        for group, keys in B.PROJECTIONS.items():
            for key in keys:
                prefix = f"model.layers.{i}.{group}.{key}"
                n, m = geometry[key]
                expected[f"{prefix}.A"] = (16, n)
                expected[f"{prefix}.B"] = (m, 16)
    tensors = R.load_file(root / "cold_input/note_lora.safetensors")
    require(set(tensors) == set(expected) and all(tuple(v.shape) == expected[k] and v.dtype == R.torch.float32 and
            v.isfinite().all() for k, v in tensors.items()) and any(v.count_nonzero().item() for k, v in tensors.items() if k.endswith(".B")),
            "Invalid LoRA-only checkpoint")
    require(train["trainable_parameters"] == sum(v.numel() for v in tensors.values()) and
            (c["tiny"] or train["trainable_parameters"] == 17_432_576) and
            E.adapter_digest(tensors) == best["lora_tensor_sha256"], "Checkpoint contents do not match selected step")
    return train


def check_cold(root, p, streams, queries, train, official_tok):
    write, cold, ref = (R.read(root / f"{stem}_runtime.json") for stem in ("cold_write", "cold_read", "reference"))
    require(len({r["pid"] for r in (train, write, cold, ref)}) == 4 and cold["private_open_blocked"] is True and
            {"private/truth.json", "private/eval_extra.json", "private/dev_open.json", "private/suite_a_dev.json",
             "cold_input/note_lora.safetensors", B.trace_file(root, E.LORA, B.A).relative_to(root).as_posix()} <=
            set(cold["guard_selftest"]), "Cold-read or producer isolation mismatch")
    require(train["base_before"] == cold["unmodified_reader_sha256"] == cold["memkv_reader_base_sha256"] ==
            ref["unmodified_reader_sha256"], "Reader model fingerprint differs")
    note_pairs = [(method, suite) for method in (E.LORA, E.HEURISTIC) for suite in E.cold_banks(method)]
    trace_paths = [B.trace_file(root, *pair) for pair in note_pairs]
    cold_input_paths = relative(root, E.cold_inputs(root))
    q_paths = {"cold_input/queries.json", "cold_input/queries_extra.json"}
    manifest(root, cold["inputs"], cold_input_paths)
    manifest(root, write["sha256"], (cold_input_paths - q_paths) | relative(root, trace_paths))
    manifest(root, write["inputs"], {"cold_input/note_lora.safetensors", "private/eval_streams.json", "private/eval_extra.json"})
    require(write["inputs"]["cold_input/note_lora.safetensors"] == train["sha256"]["cold_input/note_lora.safetensors"] and
            all(cold["inputs"][k] == write["sha256"][k] for k in cold_input_paths - q_paths), "Cold file provenance mismatch")
    spec = p["memkv"]
    expected = (spec["hashes"]["cold_input/memkv_adapter.safetensors"] if spec["mock"] else B.PIN["cold_input/adapter.safetensors"])
    require(R.digest(B.mem_adapter(root)) == expected, "Wrong adapter loaded into cold reader")
    c = p["config"]
    for bank in E.MIRRORED:
        reuse = not spec["mock"] and p["suite_a_official"] and bank == B.A
        path = B.state_file(root, bank)
        require(write["states"][bank]["reused_02b"] == reuse and write["states"][bank]["file_bytes"] == path.stat().st_size and
                (not reuse or R.digest(path) == B.PIN["cold_input/states_bf16.safetensors"]), "Wrong BF16 state provenance")
        with R.safe_open(path, framework="pt") as handle:
            require(len(handle.keys()) == 6 and (c["tiny"] or set(handle.keys()) == {"4", "8", "12", "15", "19", "23"}) and
                    all(handle.get_slice(k).get_dtype() == "BF16" and handle.get_slice(k).get_shape()[0] == len(streams[bank])
                        for k in handle.keys()), "Invalid BF16 memkv state layout")
    tokenizer = R.AutoTokenizer.from_pretrained(p["model_dir"], local_files_only=True) if c["tiny"] else official_tok
    total = max_b = max_t = 0
    final = {}
    for method, suite in note_pairs:
        rows = R.read(B.trace_file(root, method, suite))
        require(list(map(len, rows)) == list(map(len, streams[suite])), "Missing intermediate generated notes")
        final[method, suite] = R.read(B.note_file(root, method, suite))
        require(final[method, suite] == [row[-1]["text"] for row in rows], "Cold final notes differ from the write trace")
        flat = [note for seq in rows for note in seq]
        texts = [n["text"] for n in flat]
        official_ids = official_tok(texts, add_special_tokens=False, verbose=False)["input_ids"]
        runtime_ids = (tokenizer([" ".join(s) for s in texts], add_special_tokens=False, verbose=False)["input_ids"]
                       if c["tiny"] else official_ids)
        for item, real, runtime in zip(flat, official_ids, runtime_ids, strict=True):
            b = len(item["text"].encode("utf-8"))
            require(b == item["bytes"] <= 80 and len(runtime) == item["tokens"] <= 24 and len(real) <= 24 and
                    type(item["cap_hit"]) is type(item["clipped"]) is bool, "Generated note violates UTF-8/official token budget")
            max_b, max_t = max(b, max_b), max(len(real), max_t)
        total += len(flat)
        summary = write["methods"][method][suite]
        require({k: v for k, v in summary.items() if k != "runtime"} == B.note_stats(rows), "Writer note telemetry mismatch")
    manifest(root, cold["sha256"], relative(root, [B.output_file(root, method, bank) for method in E.COLD for bank in E.cold_banks(method)]))
    manifest(root, ref["sha256"], relative(root, [B.output_file(root, B.TEXT, bank) for bank in E.MIRRORED]))
    reverse = {new: old for old, new in E.V3.items()}
    outputs = {}
    for bank, qq in queries.items():
        outputs[bank] = {}
        for method in ((E.LORA,) if bank == B.B3 else (*E.COLD, B.TEXT)):
            pred = R.read(B.output_file(root, method, bank))
            require(len(pred) == len(qq), "Incorrect prediction count")
            raw = tokenizer.batch_decode([row["ids"] for row in pred], skip_special_tokens=True)
            for q, row, answer in zip(qq, pred, raw, strict=True):
                intended = None if method == B.ZERO else q["row"] ^ int(method == E.DONOR)
                answer = answer.strip().replace(" ", "") if c["tiny"] else answer.strip()
                require(row["qid"] == q["qid"] and row["evidence_row"] == intended and row["ce"] is None and
                        1 <= len(row["ids"]) <= c["max_new_tokens"] and row["text"] == answer, "Invalid prediction/donor pointer")
            outputs[bank][reverse[method]] = pred
    comparison = outputs[B.A][B.LORA]
    hot = R.read(root / "hot_ref.json")
    n = min(64, len(comparison))
    require(len(hot) == train["hot_queries"] == n and all({k: v for k, v in row.items() if k != "note"} == comparison[i] and
            row["note"] == final[E.LORA, B.A][comparison[i]["evidence_row"]] for i, row in enumerate(hot)), "Hot/cold mismatch")
    return outputs, ref, dict(queries=n, exact_ids=n, exact_notes=n), (total, max_b, max_t)


def audit(root, prepare_only):
    R.libraries()
    p = R.read(root / "protocol.json")
    c, streams, queries, truth, extra, a_dev, dev, tokenizer = check_prepare(root, p)
    if prepare_only:
        return
    train = check_training(root, p, c, a_dev, dev)
    outputs, ref, hot, notes = check_cold(root, p, streams, queries, train, tokenizer)
    cases = A.rederive_cases(truth, extra, outputs)
    result = R.read(root / "result.json")
    phases = ("train_summary", "cold_write_runtime", "cold_read_runtime", "reference_runtime")
    require(result["experiment"] == "1.7B-03b" and result["phases"] == {k: R.digest(root / f"{k}.json") for k in phases} and
            result["case_scores_sha256"] == R.digest(root / "case_scores.json") and
            R.read(root / "case_scores.json") == E.renamed_cases(cases), "Case-score seal or independent per-case recount differs")
    require(result["hot_cold"] == hot and result["groups"] == E.rename_stats(A.audit_metrics(cases, p)),
            "Independent accuracy, paired mirror, or bootstrap recount differs")
    sanity = {}
    for bank in E.SANITY:
        count = len(cases[bank])
        hits = sum(row["conditions"][B.TEXT]["exact"] for row in cases[bank])
        sanity[bank] = dict(hits=hits, n=count, accuracy=hits / count, passed=hits / count >= .85)
    require(result["open_domain_sanity"] == ref["open_domain_sanity"] == sanity and
            (c["tiny"] or all(r["passed"] for r in sanity.values())), "Open-domain full-text sanity differs or failed")
    for bank in (B.C4, B.C6):
        raw = [row["name"] + " " + ";".join(f"{k}:{v}" for k, v in zip(row["topics"], row["gold"], strict=True)) for row in extra[bank]]
        size = [len(s.encode("utf-8")) for s in raw]
        tokens = [len(tokenizer.encode(s, add_special_tokens=False)) for s in raw]
        require(min(size) > 80 and result["oracle_capacity"][bank] == dict(n=len(raw), min_bytes=min(size), max_bytes=max(size),
                over_80_bytes=len(raw), max_tokens=max(tokens), over_24_tokens=sum(t > 24 for t in tokens), over_either=len(raw)),
                "Original C4/C6 capacity pressure was lost")
    total, b, t = notes
    print(f"AUDIT_OK: {len(queries)} banks / {sum(map(len, queries.values()))} queries; {total} notes (max {b} UTF-8 B/{t} official tokens); "
          f"{hot['exact_ids']}/{hot['queries']} hot/cold; 4 distinct PIDs; selected step {train['selected_step']}; 10,000 stratified mirror bootstrap draws.", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", required=True, type=Path)
    cli.add_argument("--prepare-only", action="store_true")
    args = cli.parse_args()
    audit(args.run_dir.resolve(), args.prepare_only)
