"""Read-only audit for 1.7B-04. Use --prepare-only for sealed offline inputs."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import audit_learned_80b_note_03 as A
from audit_learned_80b_note_03 import manifest, relative, require
import learned_80b_note_03 as B
import learned_80b_note_03b as U
import learned_80b_note_04 as E
import memkv_repro as R
import memkv_stream_behavior_02b as S


def boundary_checks(tokenizer):
    keys = {("甲乙", "书籍格式"): ("横排", None, 0), ("甲乙", "书籍类型"): ("传记", None, 0),
            ("丙丁", "书籍格式"): ("双栏", None, 0)}
    aliases = E.shortened_keys(keys)
    require(aliases[("甲乙", "书籍格式")] == "书籍格式" and aliases[("甲乙", "书籍类型")] == "书籍类型" and
            aliases[("丙丁", "书籍格式")] == "书籍", "Compact key collision behavior differs")
    state = {("甲乙", topic): (values.split()[-1], None, 0) for topic, values in S.TOPICS.items()}
    touches = {key: i for i, key in enumerate(reversed(state))}
    rendered, stage, kept = E.canonical_compact(state, tokenizer, touches, details=True)
    require(stage == "lru" and 0 < len(kept) < len(state) and set(kept) == set(sorted(touches, key=touches.__getitem__)[-len(kept):]) and
            all(field.count(":") == 1 and not field.endswith(":") for field in rendered.split(";")), "LRU evicted the wrong field")
    old = dict(text="无", bytes=3, tokens=len(tokenizer.encode("无", add_special_tokens=False)))
    clipped = E.safe_note(SimpleNamespace(tk=tokenizer), {"tiny": False}, old, "图南 时段:早晨;位置:", [21] * 24, {2}, False)
    require(clipped["text"] == "图南 时段:早晨" and clipped["partial_clip"] and clipped["cap_hit"], "Under-specified terminal field was retained")


def prepare_checks(root, p):
    c = p["config"]
    require(p["experiment"] == "1.7B-04" and p["train_seed"] == c["seed"] and p["eval_seed"] == 1702 and c["chunk_k"] == 4 and
            p["gates"] == E.GATES and p["bootstrap"] == E.BOOTSTRAP and p["budget"] == {"bytes": 80, "tokens": 24}, "Protocol changed")
    require(p["prompts"] == dict(writer_system=E.NOTE_SYSTEM_V4, reader_system=S.SYSTEM_PROMPT, single="旧：{old}\n新：{turn}",
                                 block="旧：{old}\n新：\n1.{turn1}\n2.{turn2}") and
            not any(cue in p["prompts"]["writer_system"] for cue in E.FORBIDDEN_PROMPT), "Writer prompt or leakage gate mismatch")
    tokenizer = U.official_tokenizer()
    require(p["keep_official_id"] == 28 and tokenizer.encode("=", add_special_tokens=False) == [28], "Invalid keep token")
    boundary_checks(tokenizer)
    files = {"protocol.json", "private/eval_streams.json", "cold_input/queries.json", "private/truth.json", "private/eval_extra.json",
             "cold_input/queries_extra.json", "private/dev_open.json", "private/suite_a_dev.json", "private/dev_compact.json"}
    spec = p["memkv"]
    if spec["mock"]:
        files.add("cold_input/memkv_adapter.safetensors")
    inputs = R.read(root / "inputs.json")
    manifest(root, inputs, files)
    manifest(R.ROOT, p["scripts"], {f"tools/{name}" for name in E.FILES})
    manifest(R.UPSTREAM, p["upstream"], {"memkv.py", "train.py", "data.py"})
    model_dir = Path(p["model_dir"])
    original = R.model_manifest(R.MODEL)
    require(model_dir == (root / "fixture_model" if c["tiny"] else R.MODEL) and p["official_model_files"] == original and
            p["revision"] == ("tiny-fixture" if c["tiny"] else R.REVISION) and
            p["model_files"] == (R.model_manifest(model_dir) if c["tiny"] else original) and
            p["model_manifest_sha256"] == R.digest(model_dir / "SHA256SUMS.txt"), "Base checkpoint provenance differs")
    require(c["tiny"] == spec["mock"] and (spec["source"] is None) == spec["mock"], "Invalid memkv source")
    require(p["speed_reference"] == dict(mode="tiny_simulated_long_prompt" if c["tiny"] else "pinned_03b_adapter",
                                         files={} if c["tiny"] else E.V3_ADAPTER), "Speed baseline changed")
    if spec["mock"]:
        manifest(root, spec["hashes"], {"cold_input/memkv_adapter.safetensors"})
        source_cfg = S.DEFAULTS | S.FIXED | {"mem_dim": 8}
    else:
        source = Path(spec["source"])
        source_protocol = R.read(source / "protocol.json")
        require(source_protocol["experiment"] == "1.7B-02b" and source_protocol["revision"] == R.REVISION and
                source_protocol["model_files"] == original and spec["hashes"] == B.PIN, "Wrong 02b checkpoint source")
        R.verify(source, B.PIN | S.SEALED_EVAL_02)
        R.verify(E.V3_ROOT, E.V3_ADAPTER)
        source_cfg = source_protocol["config"]
    keys = ("layers", "mem_dim", "n_states", "slots_per_state", "routing", "read_mode", "memory", "write_source",
            "route_temperature", "decay_bias", "beta_bias", "slot_bias", "chunk_size", "write_sub_batch")
    require(spec["config"] == ({k: source_cfg[k] for k in keys} | {k: c[k] for k in ("tiny", "device", "dtype", "eval_batch_size")}),
            "memkv settings drift")
    a, extra, dev, a_dev, c_dev, data, leakage, legacy = E.split_data(c)
    ss, qq, truth = S.seal(a)
    for file, payload in (("private/eval_streams.json", ss), ("cold_input/queries.json", qq), ("private/truth.json", truth),
                          ("private/eval_extra.json", extra), ("cold_input/queries_extra.json", B.public_queries(extra)),
                          ("private/dev_open.json", dev), ("private/suite_a_dev.json", a_dev), ("private/dev_compact.json", c_dev)):
        require(R.read(root / file) == payload, f"Regenerated data differs from {file}")
    require(p["suite_a_official"] == (c["eval_pairs"] == 24) and p["official_eval_02_sha256"] == S.SEALED_EVAL_02 and
            p["original_eval_seals"] == E.source_seals(extra, p["suite_a_official"] and not c["tiny"]), "Unexpected suite provenance")
    if p["suite_a_official"]:
        require(S.SEALED_EVAL_02.items() <= inputs.items(), "Suite A bytes changed")
        print("SEALED_EVAL_02_MATCH", flush=True)
        if not c["tiny"]:
            require(E.V3_SEAL.items() <= inputs.items() and U.legacy_hashes(extra) == U.PREVIOUS, "Legacy or B4 bytes changed")
            print("SEALED_LEGACY_03_MATCH; SEALED_B4_03B_MATCH", flush=True)
    require(p["separation"] == leakage and len(leakage["pairwise"]) == 45 and p["allocation"] == E.allocation(c["batch_size"]) and
            (c["batch_size"] != 16 or p["allocation"] == E.ALLOC), "Split exclusions or allocation do not match")
    forbidden_names = set(S.POOLS["eval"]) | set(B.B_NAMES) | set(U.B4_NAMES) | set(U.DEV_NAMES) | set(U.DEV_A_NAMES)
    for stream in data["open_compact"]:
        names = {e["name"] for e in stream}
        require(len(names) == 1 and names <= set(S.POOLS["train"] + U.OPEN_NAMES) and not names & forbidden_names and
                4 <= len({e["attr"] for e in stream}) <= 6, "Open compact provenance or shape is invalid")
    require(len(c_dev) == 8 and all(len(ep["questions"]) == 4 for ep in c_dev) and
            p["dev_counts"] == dict(suite_a=len(a_dev), dev_open=len(dev), dev_compact=8), "Dev-compact shape drift")
    queries = U.public(root, p)
    for bank in E.MIRRORED:
        if bank == B.A:
            continue
        for i in range(0, len(extra[bank]), 2):
            left, right = extra[bank][i:i+2]
            require(left["questions"] == right["questions"] and left["shape"] == right["shape"] and
                    all(x != y for x, y in zip(left["gold"], right["gold"], strict=True)), "Broken mirror evidence")
    _, budgets = E.pool_data(data)
    eval_budget = E.evaluation_budgets(a, extra, dev, a_dev, c_dev, legacy)
    require(p["training_budget"] == budgets and p["evaluation_budget"] == eval_budget and
            all(not v["overflow"] and v["max_bytes"] <= 80 and v["max_tokens"] <= 24 for v in (budgets | eval_budget).values()),
            "Official tokenizer budget mismatch")
    print(f"PREPARE_AUDIT_OK: 45 pairwise splits; {len(budgets) + len(eval_budget)} budget groups; overflow=0", flush=True)
    streams = {B.A: ss} | {bank: [row["turns"] for row in cases] for bank, cases in extra.items()}
    return c, streams, queries, truth, extra, tokenizer


def training_checks(root, p, c):
    summary = R.read(root / "train_summary.json")
    manifest(root, summary["sha256"], {"cold_input/note_lora.safetensors", "train_log.jsonl", "hot_ref.json"})
    require(summary["base_before"] == summary["base_after"] and len(summary["base_before"]) == 64, "Frozen base weights differ")
    for group in ("initial_probe", "selected_probe"):
        probe = summary[group]
        require(probe["fast_decode_exact_match"] == 1 and 0 < probe["target_noops"] < probe["native_cases"] and
                probe["controlled_active_widths"] == [3, 2, 1] and probe["controlled_tuple_cache"], "Cached greedy equivalence probe failed")
    initial = summary["initial_probe"]
    require(initial["no_lora_diff"] == 0 and 0 <= initial["teacher_loss_full_logits_ce_max_abs"] <= .01, "Writer numerical gate failed")
    counts = Counter()
    schedule = dict.fromkeys(E.ALLOC, 0)
    bucket_offsets = Counter()
    for _ in range(c["steps"]):
        for task, width in p["allocation"].items():
            for _ in range(width):
                draw = schedule[task]
                k = 2 + (draw // 4) % 3 if draw % 4 == 3 else 1
                options = sorted(p["training_budget"][f"{task}/k{k}"]["buckets"])
                bucket = options[bucket_offsets[task, k] % len(options)]
                counts[f"{task}/k{k}/{bucket}"] += 1
                schedule[task] += 1
                bucket_offsets[task, k] += 1
    require(counts == summary["samples"], "Training mixture or bucket coverage differs")
    log = [json.loads(row) for row in (root / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    curve = []
    dev_sets = E.validation_inputs(root)
    require(len(log) == c["steps"], "Training log length differs")
    for step, row in enumerate(log, 1):
        due = step % c["eval_every"] == 0 or step == c["steps"]
        require(row["step"] == step and math.isfinite(row["loss"]) and math.isfinite(row["grad_norm"]) and
                math.isclose(row["lr"], B.learning_rate(step, c), abs_tol=1e-12) and ("validation" in row) == due, "Invalid training step")
        if not due:
            continue
        metric = row["validation"]
        scores = []
        for label, (k, (streams, queries, _, _)) in dev_sets.items():
            result = metric[label]
            count, n = len(queries), len(streams)
            hits, notes = result["reader_hits"], result["note_exact_matches"]
            require((result["k"], result["trajectories"], result["queries"]) == (k, n, count) and
                    0 <= hits <= count and 0 <= notes <= n and result["frozen_reader_accuracy"] == hits/count and
                    result["note_exact_match"] == notes/n, "Invalid per-dev counts")
            scores.append(hits / count)
        require(metric["step"] == step and metric["selection_score"] == sum(scores)/4, "Selection score differs")
        curve.append(metric)
    selected = max(curve, key=lambda m: (m["selection_score"], -m["step"]))
    require(curve == summary["curve"] and summary["selected_step"] == selected["step"] and
            selected["lora_tensor_sha256"] == summary["selected_lora_tensor_sha256"], "Wrong selected checkpoint")
    tensors = R.load_file(root / "cold_input/note_lora.safetensors")
    cfg = R.read(Path(p["model_dir"]) / "config.json")
    h, iz = cfg["hidden_size"], cfg["intermediate_size"]
    q, kv = (cfg[key] * cfg["head_dim"] for key in ("num_attention_heads", "num_key_value_heads"))
    geometry = dict(q_proj=(h, q), k_proj=(h, kv), v_proj=(h, kv), o_proj=(q, h), gate_proj=(h, iz), up_proj=(h, iz), down_proj=(iz, h))
    shapes = {}
    for i in range(cfg["num_hidden_layers"]):
        for group, names in B.PROJECTIONS.items():
            for name in names:
                prefix = f"model.layers.{i}.{group}.{name}"
                shapes[prefix + ".A"] = (16, geometry[name][0])
                shapes[prefix + ".B"] = (geometry[name][1], 16)
    require(tensors.keys() == shapes.keys() and all(t.dtype == R.torch.float32 and tuple(t.shape) == shapes[key] and t.isfinite().all()
            for key, t in tensors.items()) and any(t.count_nonzero().item() for key, t in tensors.items() if key.endswith(".B")) and
            sum(t.numel() for t in tensors.values()) == summary["trainable_parameters"] and
            (c["tiny"] or summary["trainable_parameters"] == 17_432_576) and
            U.adapter_digest(tensors) == selected["lora_tensor_sha256"], "Saved LoRA tensors differ from the selected checkpoint")
    return summary


def speed_checks(info, p, a):
    speed = info["speed_benchmark"]
    labels = {"v3_long_prompt_ref", "v4_turn_fast", "v4_chunk4_fast"}
    require(speed["reference_mode"] == p["speed_reference"]["mode"] and set(speed["batches"]) == {"1", "48"} and
            set(speed["first_prefill_tokens"]) == labels and speed["first_prefill_tokens"]["v4_turn_fast"] <
            speed["first_prefill_tokens"]["v3_long_prompt_ref"], "Prefill or speed measurement is incomplete")
    for width, limit in (("1", 8), ("48", 32)):
        measures = speed["batches"][width]
        sample = a[:limit]
        turns = sum(map(len, sample))
        require(set(measures) == labels, "Missing speed condition")
        for method, result in measures.items():
            k = 4 if method == "v4_chunk4_fast" else 1
            require(result["seconds"] > 0 and result["streams"] == len(sample) and result["turns"] == turns and
                    result["refreshes"] == sum(math.ceil(len(row)/k) for row in sample) and
                    math.isclose(result["ms_per_turn"], result["seconds"] * 1000 / turns) and
                    math.isclose(result["speedup_vs_v3"], measures["v3_long_prompt_ref"]["ms_per_turn"] / result["ms_per_turn"]),
                    "Steady-state speed denominators differ")


def cold_checks(root, p, c, streams, queries, train, official):
    write, cold, ref = (R.read(root / f"{stem}_runtime.json") for stem in ("cold_write", "cold_read", "reference"))
    require(len({r["pid"] for r in (train, write, cold, ref)}) == 4 and cold["private_open_blocked"] is True and
            {"private/truth.json", "private/dev_compact.json", "private/eval_extra.json", "cold_input/note_lora.safetensors",
             B.trace_file(root, E.TURN, B.A).relative_to(root).as_posix()} <= set(cold["guard_selftest"]), "Cold reader isolation failed")
    require(train["base_before"] == cold["unmodified_reader_sha256"] == cold["memkv_reader_base_sha256"] ==
            ref["unmodified_reader_sha256"], "Base reader fingerprints differ")
    speed_checks(write, p, streams[B.A])
    pairs = [(m, s) for m in (E.TURN, E.CHUNK, E.SHORT) for s in E.cold_banks(m)]
    declared = relative(root, E.cold_inputs(root))
    q_paths = {"cold_input/queries.json", "cold_input/queries_extra.json"}
    manifest(root, cold["inputs"], declared)
    manifest(root, write["sha256"], (declared - q_paths) | relative(root, [B.trace_file(root, *pair) for pair in pairs]))
    manifest(root, write["inputs"], {"cold_input/note_lora.safetensors", "private/eval_streams.json", "private/eval_extra.json"})
    require(write["inputs"]["cold_input/note_lora.safetensors"] == train["sha256"]["cold_input/note_lora.safetensors"] and
            all(cold["inputs"][k] == write["sha256"][k] for k in declared - q_paths), "Cold artifact provenance differs")
    spec = p["memkv"]
    expected = spec["hashes"]["cold_input/memkv_adapter.safetensors"] if spec["mock"] else B.PIN["cold_input/adapter.safetensors"]
    require(R.digest(B.mem_adapter(root)) == expected, "Cold memory adapter SHA differs")
    for bank in E.MIRRORED:
        path = B.state_file(root, bank)
        reuse = not spec["mock"] and p["suite_a_official"] and bank == B.A
        require(write["states"][bank]["reused_02b"] == reuse and write["states"][bank]["file_bytes"] == path.stat().st_size and
                (not reuse or R.digest(path) == B.PIN["cold_input/states_bf16.safetensors"]), "Wrong state bank seal")
        with R.safe_open(path, framework="pt") as handle:
            require(len(handle.keys()) == 6 and (c["tiny"] or set(handle.keys()) == {"4", "8", "12", "15", "19", "23"}) and
                    all(handle.get_slice(k).get_dtype() == "BF16" and handle.get_slice(k).get_shape()[0] == len(streams[bank])
                        for k in handle.keys()), "Wrong BF16 memkv state geometry")
    tokenizer = R.AutoTokenizer.from_pretrained(p["model_dir"], local_files_only=True) if c["tiny"] else official
    max_b = max_t = total = 0
    saved = {}
    for method, bank in pairs:
        k = 4 if method == E.CHUNK else 1
        rows = R.read(B.trace_file(root, method, bank))
        require(len(rows) == len(streams[bank]), "Missing note trajectories")
        for seq, turns in zip(rows, streams[bank], strict=True):
            previous = "无"
            require([r["input_turns"] for r in seq] == [min(k, len(turns)-i) for i in range(0, len(turns), k)],
                    "Writer refresh boundaries differ")
            for step in seq:
                if step["noop_skip"]:
                    require(step["text"] == previous and step["gen_tokens"] == 1 and not any(step[flag] for flag in
                            ("clipped", "cap_hit", "partial_clip")), "No-op did not reuse the previous note unchanged")
                require(1 <= step["gen_tokens"] <= 24 and (not step["cap_hit"] or step["gen_tokens"] == 24) and
                        all(not field.rstrip().endswith((":", "：")) for field in step["text"].split(";")), "Partial or invalid retained note")
                previous = step["text"]
        flat = [note for row in rows for note in row]
        texts = [row["text"] for row in flat]
        real = official(texts, add_special_tokens=False, verbose=False)["input_ids"]
        local = tokenizer([" ".join(s) for s in texts], add_special_tokens=False, verbose=False)["input_ids"] if c["tiny"] else real
        for item, tokens, measured in zip(flat, real, local, strict=True):
            b, t = len(item["text"].encode("utf-8")), len(tokens)
            require(b == item["bytes"] <= 80 and t <= 24 and len(measured) == item["tokens"] <= 24, "Stored note over budget")
            max_b, max_t = max(b, max_b), max(t, max_t)
        total += len(flat)
        saved[method, bank] = R.read(B.note_file(root, method, bank))
        require(saved[method, bank] == [s[-1]["text"] for s in rows], "Final note differs from last refresh")
        stats = write["methods"][method][bank]
        n = len(flat)
        require(stats["runtime"]["seconds"] > 0 and stats["refreshes"] == n and stats["source_turns"] == sum(map(len, streams[bank])) and
                stats["mean_gen_tokens"] == sum(r["gen_tokens"] for r in flat)/n and
                stats["noop_skip_rate"] == sum(r["noop_skip"] for r in flat)/n and stats["partial_clip_rate"] == sum(r["partial_clip"] for r in flat)/n and
                stats["mean_bytes"] == sum(r["bytes"] for r in flat)/n and stats["final_mean_bytes"] == sum(s[-1]["bytes"] for s in rows)/len(rows) and
                stats["truncation_rate"] == sum(r["cap_hit"] or r["clipped"] for r in flat)/n, "Writer telemetry differs")
    manifest(root, cold["sha256"], relative(root, [B.output_file(root, m, s) for m in E.COLD for s in E.cold_banks(m)]))
    manifest(root, ref["sha256"], relative(root, [B.output_file(root, B.TEXT, s) for s in E.MIRRORED]))
    output = {}
    for bank, public in queries.items():
        output[bank] = {}
        for method in ((E.TURN, E.CHUNK) if bank == B.B3 else (*E.COLD, B.TEXT)):
            answers = R.read(B.output_file(root, method, bank))
            require(len(answers) == len(public), "Incomplete prediction bank")
            texts = tokenizer.batch_decode([row["ids"] for row in answers], skip_special_tokens=True)
            for step, q, text in zip(answers, public, texts, strict=True):
                want = None if method == B.ZERO else q["row"] ^ int(method == E.DONOR)
                text = text.strip().replace(" ", "") if c["tiny"] else text.strip()
                require(step["qid"] == q["qid"] and step["evidence_row"] == want and step["ce"] is None and
                        step["text"] == text and 1 <= len(step["ids"]) <= c["max_new_tokens"], "Bad prediction or donor pointer")
            output[bank][method] = answers
    pred = output[B.A][E.TURN]
    n = min(64, len(pred))
    hot = R.read(root / "hot_ref.json")
    require(len(hot) == n == train["hot_queries"] and all({k: v for k, v in h.items() if k != "note"} == pred[i] and
            h["note"] == saved[E.TURN, B.A][pred[i]["evidence_row"]] for i, h in enumerate(hot)), "Hot/cold parity failed")
    return output, ref, dict(queries=n, exact_ids=n, exact_notes=n), (total, max_b, max_t)


def audit_statistics(cases, p):
    np = R.np
    result = {}
    methods = (*E.COLD, B.TEXT, "donor_adoption")
    for bank, rows in cases.items():
        groups = {"all": rows}
        columns = (("task",), ("task", "shape"), ("task", "split"), ("task", "split", "shape"),
                   ("task", "polarity"), ("task", "split", "polarity")) if bank == B.A else (("shape",),)
        if bank in (B.C4, B.C6):
            for i in {r["role"] for r in rows}:
                groups[f"topic_slot_{i}"] = [r for r in rows if r["role"] == i]
        else:
            for keys in columns:
                parts = defaultdict(list)
                for r in rows:
                    if all(k in r for k in keys):
                        parts["/".join(r[k] for k in keys)].append(r)
                groups.update(parts)
        result[bank] = {}
        for label, group in groups.items():
            n = len(group)
            if bank == B.B3:
                measures = {}
                for method in (E.TURN, E.CHUNK):
                    preds = [row["conditions"][method]["answer"] for row in group]
                    exact, old, new = (sum(row[key] == prediction for row, prediction in zip(group, preds)) for key in ("gold", "old", "new"))
                    measures[method] = dict(n=n, hits=exact, accuracy=exact/n, pred_old=old, pred_new=new,
                                            pred_old_rate=old/n, pred_new_rate=new/n)
                result[bank][label] = dict(metrics=measures)
                continue
            strata = defaultdict(dict)
            for row in group:
                s = (row["task"], row["split"], row["parent_shape"]) if bank == B.A else (row["shape"],)
                strata[s][row["row"], row["role"]] = row
            rng = np.random.default_rng(p["bootstrap"]["seed"])
            ns = p["bootstrap"]["draws"]
            measures = np.zeros((len(methods), 2), dtype=np.int64)
            sampled = np.zeros((ns, len(methods), 2), dtype=np.int64)
            clusters = 0
            for _, index in sorted(strata.items()):
                pairs = defaultdict(list)
                for (row, role), item in sorted(index.items()):
                    require((row ^ 1, role) in index, "Pair absent in independent bootstrap")
                    if row % 2 == 0:
                        pairs[row].append((item, index[row ^ 1, role]))
                values = np.zeros((len(pairs), len(methods), 2), dtype=np.int32)
                for i, pair in enumerate(pairs.values()):
                    for head, tail in pair:
                        for j, method in enumerate(methods):
                            cond, field = (E.DONOR, "donor_exact") if method == "donor_adoption" else (method, "exact")
                            h, t = head["conditions"][cond][field], tail["conditions"][cond][field]
                            values[i, j] += int(h) + int(t), int(h and t)
                measures += values.sum(axis=0)
                idx = rng.integers(len(pairs), size=(ns, len(pairs)), dtype=np.int32)
                sampled += values[idx].sum(axis=1)
                clusters += len(pairs)
            m = {name: dict(hits=int(x), n=n, mirror_both=int(y), mirror_n=n//2, accuracy=int(x)/n, mirror_accuracy=int(y)/(n//2))
                 for name, (x, y) in zip(methods, measures, strict=True)}
            comparisons = {}
            for left, right in E.CONTRASTS:
                i, j = methods.index(left), methods.index(right)
                d = {}
                for col, (kind, den) in enumerate((("accuracy", n), ("mirror_accuracy", n//2))):
                    ranks = [int((ns-1)*level) for level in (.025, .975)]
                    bounds = np.partition(sampled[:, i, col] - sampled[:, j, col], ranks)[ranks]/den
                    d[kind] = dict(delta=float((measures[i,col]-measures[j,col])/den), ci=bounds.tolist())
                comparisons[f"{left}_vs_{right}"] = d
            result[bank][label] = dict(metrics=m, comparisons=comparisons, mirror_clusters=clusters)
    return result


def audit(root, prepare_only):
    R.libraries()
    p = R.read(root / "protocol.json")
    c, streams, queries, truth, extra, tokenizer = prepare_checks(root, p)
    if prepare_only:
        return
    tr = training_checks(root, p, c)
    output, ref, hot, notes = cold_checks(root, p, c, streams, queries, tr, tokenizer)
    cases = A.rederive_cases(truth, extra, output)
    result = R.read(root / "result.json")
    phases = ("train_summary", "cold_write_runtime", "cold_read_runtime", "reference_runtime")
    require(result["experiment"] == "1.7B-04" and result["phases"] == {k: R.digest(root / f"{k}.json") for k in phases} and
            result["case_scores_sha256"] == R.digest(root / "case_scores.json") and R.read(root / "case_scores.json") == cases and
            result["hot_cold"] == hot and result["groups"] == audit_statistics(cases, p), "Case scores or independent bootstrap differ")
    sanity = {}
    for bank in U.SANITY:
        n = len(cases[bank])
        hits = sum(r["conditions"][B.TEXT]["exact"] for r in cases[bank])
        sanity[bank] = dict(hits=hits, n=n, accuracy=hits/n, passed=hits/n >= .85)
    require(result["open_domain_sanity"] == ref["open_domain_sanity"] == sanity and
            (c["tiny"] or all(x["passed"] for x in sanity.values())), "Official full-text sanity failed")
    require(result["oracle_capacity"] == B.capacity(root, p) and all(item["over_80_bytes"] == item["n"]
            for item in result["oracle_capacity"].values()), "C4/C6 lost original capacity pressure")
    total, b, t = notes
    print(f"AUDIT_OK: {len(queries)} banks / {sum(map(len, queries.values()))} queries; {total} notes checked (max {b} B/{t} official tokens); "
          f"{hot['exact_ids']}/{hot['queries']} hot/cold; 4 distinct PIDs; fast_decode=1.0 initial/selected; 10,000 mirror bootstrap draws.", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", required=True, type=Path)
    cli.add_argument("--prepare-only", action="store_true")
    args = cli.parse_args()
    audit(args.run_dir.resolve(), args.prepare_only)
