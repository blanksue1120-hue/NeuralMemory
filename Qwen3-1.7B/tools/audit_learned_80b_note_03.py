"""Read-only audit of 1.7B-03 seals, isolation, notes, and paired estimates."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import learned_80b_note_03 as E
import memkv_repro as R
import memkv_stream_behavior_02b as S


def require(ok, message):
    if not ok:
        raise ValueError(message)


def relative(root, paths):
    return {p.relative_to(root).as_posix() for p in paths}


def manifest(root, actual, expected):
    require(set(actual) == set(expected), f"Unexpected manifest coverage in {root}: {set(actual) ^ set(expected)}")
    R.verify(root, actual)


def check_inputs(root, p):
    c = p["config"]
    require(p["experiment"] == "1.7B-03" and p["train_seed"] == 1703 and p["eval_seed"] == (1702 if c["seed"] == 1703 else c["seed"]),
            "Unexpected experiment or data seed")
    require(p["prompts"] == dict(note_system=E.NOTE_SYSTEM_V2, note_rule=E.NOTE_RULE_V2, reader_system=S.SYSTEM_PROMPT)
            and p["budgets"] == {"bytes": 80, "tokens": 24}
            and p["bootstrap"] == {"seed": 170308, "draws": 10000}
            and p["gates"] == dict(no_lora_diff=0., teacher_loss_full_logits_ce_max_abs=1e-2,
                                   reference_b1_b2=.85, hot_cold=1.), "Protocol controls differ")
    files = {"protocol.json", "private/eval_streams.json", "private/truth.json", "private/eval_extra.json",
             "cold_input/queries.json", "cold_input/queries_extra.json"}
    if p["memkv"]["mock"]:
        files.add("cold_input/memkv_adapter.safetensors")
        require(c["tiny"] and p["memkv"]["source"] is None, "Mock memkv on the official model")
    inputs = R.read(root / "inputs.json")
    manifest(root, inputs, files)
    manifest(R.ROOT, p["scripts"], {f"tools/{name}.py" for name in
                                   ("learned_80b_note_03", "audit_learned_80b_note_03", "memkv_repro", "memkv_stream_behavior_02b")})
    manifest(R.UPSTREAM, p["upstream"], {"memkv.py", "data.py", "train.py"})
    md = Path(p["model_dir"])
    require(md == (root / "fixture_model" if c["tiny"] else R.MODEL), "Wrong reader checkpoint")
    official = R.model_manifest(R.MODEL)
    require(p["model_files"] == (R.model_manifest(md) if c["tiny"] else official) and
            p["official_model_files"] == official and p["model_manifest_sha256"] == R.digest(md / "SHA256SUMS.txt"),
            "Invalid checkpoint file seals")
    require(p["suite_a_official"] == ((p["eval_seed"], c["eval_pairs"]) == (1702, 24)) and
            p["official_eval_02_sha256"] == S.SEALED_EVAL_02, "Invalid official Suite A indicator")
    if p["suite_a_official"]:
        require(all(inputs[k] == sha for k, sha in S.SEALED_EVAL_02.items()), "SEALED_EVAL_02 mismatch")
        print("SEALED_EVAL_02_MATCH: all three Suite A files", flush=True)
    episodes = S.material(dict(seed=p["eval_seed"], eval_pairs=c["eval_pairs"]))
    streams, a_queries, truth = S.seal(episodes)
    require((streams, a_queries, truth) == tuple(R.read(root / k) for k in
            ("private/eval_streams.json", "cold_input/queries.json", "private/truth.json")), "Suite A data drift")
    extra = R.read(root / "private/eval_extra.json")
    public = R.read(root / "cold_input/queries_extra.json")
    require(extra == E.extra_suites(episodes, c["eval_pairs"], p["eval_seed"]) and public == E.public_queries(extra),
            "Suite B/C material or public query order differs")
    for suite, records in extra.items():
        for index, row in enumerate(records):
            if suite != E.B3:
                donor = records[index ^ 1]
                require(row["name"] == donor["name"] and row["topics"] == donor["topics"] and row["shape"] == donor["shape"]
                        and row["questions"] == donor["questions"] and len(row["turns"]) == len(donor["turns"])
                        and all(a != b for a, b in zip(row["gold"], donor["gold"], strict=True)), f"Broken mirror {suite}/{index}")
            if suite in (E.C4, E.C6):
                width = 4 if suite == E.C4 else 6
                require(len(set(row["topics"])) == width and len(row["turns"]) == 3 * width + 2
                        and len(row["questions"]) == width, f"Invalid capacity stream: {suite}/{index}")
            if suite == E.B2:
                require(all("候选" not in q and not q.startswith("规则") for q in row["questions"]), "B2 includes a candidate prompt")
    queries = {E.A: a_queries} | public
    streams = {E.A: streams} | {s: [row["turns"] for row in rows] for s, rows in extra.items()}
    require(p["counts"] == {s: [len(streams[s]), len(q)] for s, q in queries.items()}, "Wrong suite counts")
    for rows in queries.values():
        require(all(set(row) == {"qid", "row", "question"} for row in rows), "Public query contains private fields")
    train = E.train_material(c)
    require(p["separation"] == E.check_splits(train, episodes, extra), "Invalid split report")
    require(not ({t for ts in S.FORMS["train"].values() for t in ts} & {t for ts in S.FORMS["eval"].values() for t in ts}) and
            not any(phrase in form for phrase in S.FORBIDDEN_EVAL_IDIOMS for forms in S.FORMS["train"].values() for form in forms),
            "Train/held-out template overlap")
    pools = E.train_buckets(train)
    require(p["transition_buckets"] == {task: {k: len(v) for k, v in rows.items()} for task, rows in pools.items()},
            "Wrong training transition inventory")
    official_tok = R.AutoTokenizer.from_pretrained(R.MODEL, local_files_only=True)
    require(p["canonical_budget"] == E.budget_report(official_tok, pools, episodes), "Canonical token or byte budget mismatch")
    return c, streams, queries, truth, extra, episodes, official_tok


def check_artifacts(root, p, c, streams, queries, episodes):
    train, write, read, reference = (R.read(root / f"{n}.json") for n in
                                     ("train_summary", "cold_write_runtime", "cold_read_runtime", "reference_runtime"))
    require(len({x["pid"] for x in (train, write, read, reference)}) == 4 and read["private_open_blocked"] is True,
            "Producer process separation or read guard failed")
    require(train["base_before"] == train["base_after"] == read["unmodified_reader_sha256"] ==
            read["memkv_reader_base_sha256"] == reference["unmodified_reader_sha256"] and
            len(train["base_before"]) == 64 and train["no_lora_diff"] == 0.0 and
            0 <= train["teacher_loss_full_logits_ce_max_abs"] <= 1e-2, "Frozen-reader or teacher-forcing check failed")
    require(sum(train["samples"]["habit"].values()) == sum(train["samples"]["trust"].values()) == c["steps"] * c["batch_size"] // 2,
            "Training task balance failed")
    for task, counts in train["samples"].items():
        bucket = p["transition_buckets"][task]
        require(set(counts) <= set(bucket) and max(counts.values()) - min(counts.get(k, 0) for k in bucket) <= 1,
                f"Training bucket balance failed for {task}")
    manifest(root, train["sha256"], {"cold_input/note_lora.safetensors", "train_log.jsonl", "hot_ref.json"})
    logs = [json.loads(line) for line in (root / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    curve_size = sum(row["split"] == "in_dist" and row["pair"] < c["curve_pairs"] for row in episodes)
    require(len(logs) == c["steps"] and all(x["step"] == i and math.isfinite(x["loss"]) and
            math.isclose(x["lr"], E.learning_rate(i, c), abs_tol=1e-12) and
            (("autonomous_curve" in x) == (i % c["eval_every"] == 0 or i == c["steps"])) and
            ("autonomous_curve" not in x or x["autonomous_curve"]["trajectories"] == curve_size and all(
                0 <= x["autonomous_curve"][k] <= 1 for k in ("note_exact_match", "frozen_reader_accuracy")))
            for i, x in enumerate(logs, 1)), "Invalid training log")
    md = Path(p["model_dir"])
    config = R.read(md / "config.json")
    h, size = config["hidden_size"], config["intermediate_size"]
    q, kv = (config[k] * config["head_dim"] for k in ("num_attention_heads", "num_key_value_heads"))
    shapes = dict(q_proj=(h, q), k_proj=(h, kv), v_proj=(h, kv), o_proj=(q, h),
                  gate_proj=(h, size), up_proj=(h, size), down_proj=(size, h))
    with R.safe_open(root / "cold_input/note_lora.safetensors", framework="pt") as handle:
        expected = {}
        for index in range(config["num_hidden_layers"]):
            for part, keys in E.PROJECTIONS.items():
                for key in keys:
                    prefix = f"model.layers.{index}.{part}.{key}"
                    inbound, outbound = shapes[key]
                    expected[prefix + ".A"] = [16, inbound]
                    expected[prefix + ".B"] = [outbound, 16]
        require(set(handle.keys()) == set(expected) and all(handle.get_slice(k).get_shape() == shape and
                handle.get_slice(k).get_dtype() == "F32" for k, shape in expected.items()), "LoRA file tensor count, shape, or dtype mismatch")
        require(train["trainable_parameters"] == sum(math.prod(shape) for shape in expected.values()) and
                (c["tiny"] or train["trainable_parameters"] == 17_432_576), "Wrong trainable parameter count")
        require(any(handle.get_tensor(key).count_nonzero().item() > 0 for key in expected if key.endswith(".B")), "LoRA B remained all zero")
    note_pairs = [(method, suite) for method in (E.LORA, E.HEURISTIC)
                  for suite in (E.SUITES if method == E.LORA else E.MIRRORED)]
    state_paths = [E.state_file(root, suite) for suite in E.MIRRORED]
    note_paths = [E.note_file(root, method, suite) for method, suite in note_pairs]
    cold_inputs = relative(root, note_paths + state_paths + [E.mem_adapter(root)])
    manifest(root, write["sha256"], cold_inputs | relative(root, [E.trace_file(root, m, s) for m, s in note_pairs]))
    manifest(root, write["inputs"], {"cold_input/note_lora.safetensors", "private/eval_streams.json", "private/eval_extra.json"})
    require(write["inputs"]["cold_input/note_lora.safetensors"] == train["sha256"]["cold_input/note_lora.safetensors"],
            "Cold writer used a different LoRA file")
    manifest(root, read["inputs"], cold_inputs | {"cold_input/queries.json", "cold_input/queries_extra.json"})
    require(all(read["inputs"][path] == write["sha256"][path] for path in cold_inputs), "Cold reader input provenance mismatch")
    if not p["memkv"]["mock"]:
        require(p["memkv"]["hashes"] == E.PIN and R.digest(E.mem_adapter(root)) == E.PIN["cold_input/adapter.safetensors"],
                "02b adapter does not match the pinned file")
    else:
        require(p["memkv"]["hashes"] == {"cold_input/memkv_adapter.safetensors": R.digest(E.mem_adapter(root))}, "Mock memkv hash differs")
    for suite, path in zip(E.MIRRORED, state_paths, strict=True):
        reuse = suite == E.A and p["suite_a_official"] and not p["memkv"]["mock"]
        require(write["states"][suite]["file_bytes"] == path.stat().st_size and
                write["states"][suite]["reused_02b"] == reuse and
                (not reuse or R.digest(path) == E.PIN["cold_input/states_bf16.safetensors"]), "Wrong BF16 state provenance")
        with R.safe_open(path, framework="pt") as state:
            require(len(state.keys()) == 6 and (c["tiny"] or set(state.keys()) == {"4", "8", "12", "15", "19", "23"})
                    and all(state.get_slice(k).get_dtype() == "BF16" and
                            state.get_slice(k).get_shape()[0] == len(streams[suite]) for k in state.keys()),
                    f"Invalid BF16 state bank {suite}")
    tokenizer = R.AutoTokenizer.from_pretrained(md, local_files_only=True)
    traces = {}
    total, bytes_max, tokens_max = 0, 0, 0
    for method, suite in note_pairs:
        rows = traces[method, suite] = R.read(E.trace_file(root, method, suite))
        require(list(map(len, rows)) == list(map(len, streams[suite])) and
                R.read(E.note_file(root, method, suite)) == [seq[-1]["text"] for seq in rows], "Missing note turns or wrong final-note payload")
        notes = [note for row in rows for note in row]
        texts = [" ".join(n["text"]) if c["tiny"] else n["text"] for n in notes]
        enc = tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]
        for raw, ids in zip(notes, enc, strict=True):
            b, t = len(raw["text"].encode("utf-8")), len(ids)
            require(set(raw) == {"text", "bytes", "tokens", "clipped", "cap_hit"} and b == raw["bytes"] <= 80 and
                    t == raw["tokens"] <= 24 and type(raw["clipped"]) is type(raw["cap_hit"]) is bool, "Invalid retained note")
            bytes_max, tokens_max = max(bytes_max, b), max(tokens_max, t)
        total += len(notes)
        independently = {"turns": len(notes), "mean_bytes": sum(n["bytes"] for n in notes) / len(notes),
                         "max_bytes": max(n["bytes"] for n in notes), "mean_tokens": sum(n["tokens"] for n in notes) / len(notes),
                         "max_tokens": max(n["tokens"] for n in notes), "final_mean_bytes": sum(row[-1]["bytes"] for row in rows) / len(rows),
                         "truncation_rate": sum(n["clipped"] or n["cap_hit"] for n in notes) / len(notes),
                         "byte_or_reencode_clip_rate": sum(n["clipped"] for n in notes) / len(notes),
                         "generation_cap_hit_rate": sum(n["cap_hit"] for n in notes) / len(notes)}
        actual = write["methods"][method][suite]
        require({k: v for k, v in actual.items() if k != "runtime"} == independently, "Wrong note summary")
    manifest(root, read["sha256"], relative(root, [E.output_file(root, method, suite) for method in E.COLD
                                                  for suite in (E.SUITES if method == E.LORA else E.MIRRORED)]))
    manifest(root, reference["sha256"], relative(root, [E.output_file(root, E.TEXT, s) for s in E.MIRRORED]))
    outputs = {}
    for suite, qq in queries.items():
        outputs[suite] = {}
        for method in ((E.LORA,) if suite == E.B3 else (*E.COLD, E.TEXT)):
            rows = R.read(E.output_file(root, method, suite))
            require(len(rows) == len(qq), "Missing output rows")
            decoded = tokenizer.batch_decode([r["ids"] for r in rows], skip_special_tokens=True)
            for q, r, decoded_text in zip(qq, rows, decoded, strict=True):
                expected = None if method == E.ZERO else q["row"] ^ int(method == E.DONOR)
                decoded_text = decoded_text.strip().replace(" ", "") if c["tiny"] else decoded_text.strip()
                require(r["qid"] == q["qid"] and r["evidence_row"] == expected and r["ce"] is None and
                        decoded_text == r["text"] and 1 <= len(r["ids"]) <= c["max_new_tokens"], "Invalid cold answer or donor pointer")
            outputs[suite][method] = rows
    hot = R.read(root / "hot_ref.json")
    cold = outputs[E.A][E.LORA]
    n = min(64, len(cold))
    require(len(hot) == train["hot_queries"] == n and all(
        {k: v for k, v in h.items() if k != "note"} == cold[i] and h["note"] == traces[E.LORA, E.A][cold[i]["evidence_row"]][-1]["text"]
        for i, h in enumerate(hot)), "Hot/cold answers or rolling notes differ")
    return outputs, reference, dict(queries=n, exact_ids=n, exact_notes=n), (total, bytes_max, tokens_max)


def rederive_cases(truth, extra, outputs):
    cases = {E.A: []}
    for q in truth["queries"]:
        meta = q.copy()
        if q["task"] == "trust":
            ep = truth["trajectories"][q["row"]]
            bystander = {e["value"] for e in ep["events"] if e["role"] == 1}
            require(len(bystander) == 1, "Trust bystander is unstable")
            target = [e["value"] for e in ep["events"] if e["role"] == 0]
            meta["polarity"] = "same_pol" if target[-1 if ep["shape"] == "true_reversal" else 0] in bystander else "opp_pol"
        cases[E.A].append(meta)
    for suite, rows in extra.items():
        cases[suite] = []
        for row, ep in enumerate(rows):
            for role, gold in enumerate(ep["gold"]):
                record = dict(qid=len(cases[suite]), row=row, role=role, shape=ep["shape"], gold=gold,
                              donor_gold=rows[row ^ 1]["gold"][role] if suite != E.B3 else None)
                if suite == E.B3:
                    record.update(old=ep["old"], new=ep["new"])
                cases[suite].append(record)
    for suite, rows in cases.items():
        for q in rows:
            values = {method: preds[q["qid"]]["text"].strip().strip("、，。！？；：,.!?;:「」『』“”\"' \t").strip()
                      for method, preds in outputs[suite].items()}
            q["conditions"] = {k: dict(answer=v, exact=v == q["gold"], donor_exact=v == q["donor_gold"])
                               for k, v in values.items()}
    return cases


def audit_metrics(cases, p):
    np = R.np
    results = {}
    for suite, records in cases.items():
        groups = {"all": records}
        columns = (("task",), ("task", "shape"), ("task", "split"), ("task", "split", "shape"),
                   ("task", "polarity"), ("task", "split", "polarity")) if suite == E.A else (("shape",),)
        if suite in (E.C4, E.C6):
            for i in sorted({r["role"] for r in records}):
                groups[f"topic_slot_{i}"] = [r for r in records if r["role"] == i]
        else:
            for keys in columns:
                subsets = defaultdict(list)
                for r in records:
                    if all(k in r for k in keys):
                        subsets["/".join(r[k] for k in keys)].append(r)
                groups.update(subsets)
        results[suite] = {}
        for group, rows in groups.items():
            n = len(rows)
            if suite == E.B3:
                hits, old, new = (sum(row["conditions"][E.LORA]["answer"] == row[k] for row in rows)
                                  for k in ("gold", "old", "new"))
                results[suite][group] = dict(n=n, hits=hits, accuracy=hits/n, pred_old=old, pred_new=new,
                                             pred_old_rate=old/n, pred_new_rate=new/n)
                continue
            strata = defaultdict(dict)
            for r in rows:
                key = (r["task"], r["split"], r["parent_shape"]) if suite == E.A else (r["shape"],)
                strata[key][r["row"], r["role"]] = r
            metrics = (*E.COLD, E.TEXT, "donor_adoption")
            totals = np.zeros((len(metrics), 2), dtype=np.int64)
            boot = np.zeros((p["bootstrap"]["draws"], len(metrics), 2), dtype=np.int64)
            rng = np.random.default_rng(p["bootstrap"]["seed"])
            clusters_n = 0
            for _, members in sorted(strata.items()):
                pairs = defaultdict(list)
                for (row, role), v in sorted(members.items()):
                    if row % 2:
                        require((row ^ 1, role) in members, "Odd row without mirror")
                        continue
                    require((row ^ 1, role) in members, "Missing mirror")
                    pairs[row].append((v, members[row ^ 1, role]))
                counts = np.zeros((len(pairs), len(metrics), 2), dtype=np.int64)
                for i, pair in enumerate(pairs.values()):
                    for j, metric in enumerate(metrics):
                        method, label = (E.DONOR, "donor_exact") if metric == "donor_adoption" else (metric, "exact")
                        for first, second in pair:
                            x, y = (r["conditions"][method][label] for r in (first, second))
                            counts[i, j] += [int(x) + int(y), int(x and y)]
                indices = rng.integers(len(pairs), size=(len(boot), len(pairs)), dtype=np.int32)
                totals += counts.sum(axis=0)
                boot += counts[indices].sum(axis=1)
                clusters_n += len(pairs)
            mirror_n = n // 2
            measures = {method: dict(hits=int(x), n=n, mirror_both=int(y), mirror_n=mirror_n,
                                      accuracy=int(x)/n, mirror_accuracy=int(y)/mirror_n)
                        for method, (x, y) in zip(metrics, totals, strict=True)}
            comparisons = {}
            for left, right in E.CONTRASTS:
                a, b = metrics.index(left), metrics.index(right)
                ii = [int((len(boot) - 1) * prob) for prob in (.025, .975)]
                comparisons[f"{left}_vs_{right}"] = {
                    label: dict(delta=float((totals[a, k] - totals[b, k])/den),
                                ci=(np.partition(boot[:, a, k] - boot[:, b, k], ii)[ii]/den).tolist())
                    for k, (label, den) in enumerate((("accuracy", n), ("mirror_accuracy", mirror_n)))}
            results[suite][group] = dict(metrics=measures, comparisons=comparisons, mirror_clusters=clusters_n)
    return results


def audit(root):
    R.libraries()
    p = R.read(root / "protocol.json")
    c, streams, queries, truth, extra, episodes, tokenizer = check_inputs(root, p)
    outputs, ref, hot, note_budget = check_artifacts(root, p, c, streams, queries, episodes)
    cases = rederive_cases(truth, extra, outputs)
    result = R.read(root / "result.json")
    phase_names = ("train_summary", "cold_write_runtime", "cold_read_runtime", "reference_runtime")
    require(result["experiment"] == "1.7B-03" and result["phases"] == {n: R.digest(root / f"{n}.json") for n in phase_names} and
            result["case_scores_sha256"] == R.digest(root / "case_scores.json") and cases == R.read(root / "case_scores.json"),
            "Result provenance or per-case recomputation differs")
    require(result["hot_cold"] == hot and result["groups"] == audit_metrics(cases, p), "Accuracy, mirror accuracy, or bootstrap differs")
    sanity = {}
    for suite in (E.B1, E.B2):
        n = len(cases[suite])
        k = sum(row["conditions"][E.TEXT]["exact"] for row in cases[suite])
        sanity[suite] = dict(hits=k, n=n, accuracy=k/n, passed=k/n >= .85)
    require(sanity == result["open_domain_sanity"] == ref["open_domain_sanity"] and
            (c["tiny"] or all(s["passed"] for s in sanity.values())), "Official frozen-reader B1/B2 sanity failed")
    for suite in (E.C4, E.C6):
        oracle = [row["name"] + " " + ";".join(topic + ":" + v for topic, v in zip(row["topics"], row["gold"], strict=True))
                  for row in extra[suite]]
        size = [len(t.encode("utf-8")) for t in oracle]
        lengths = [len(t) for t in tokenizer(oracle, add_special_tokens=False)["input_ids"]]
        require(min(size) > 80 and result["oracle_capacity"][suite] == dict(n=len(size), min_bytes=min(size), max_bytes=max(size),
                max_tokens=max(lengths), over_80_bytes=len(size), over_24_tokens=sum(n > 24 for n in lengths), over_either=len(size)),
                "Capacity test lacks all expected canonical byte overflows")
    n, b, t = note_budget
    print(f"AUDIT_OK: {len(queries)} evaluation banks / {sum(map(len, queries.values()))} queries; {n} generated notes (max {b} B/{t} tokens); "
          f"{hot['queries']}/{hot['queries']} hot/cold; 4 distinct producers; 10,000 stratified mirror bootstrap draws.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    audit(parser.parse_args().run_dir.resolve())
