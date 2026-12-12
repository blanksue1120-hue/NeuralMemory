"""Read-only integrity, isolation, causal controls and metric audit for 1.7B-07."""

import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import math
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import numpy as np
from safetensors import safe_open
import torch

import audit_active_clarify_loop_06 as A6
import stress_transfer_07 as X

R, S, V, U, L = X.R, X.S, X.V, X.U, X.L
require = X.require


def check_prepare(root, p, manifest):
    require(X.official_pins() and p["official"] == X.OFFICIAL and p["upstream"] == X.UPSTREAM and
            p["frozen_summary"] == R.read(X.RUNS / X.LEGACY[-1] / "train_summary.json")["frozen"], "Upstream fingerprint differs")
    require(p["experiment"] == X.VERSION and p["scripts"] == X.script_hashes() and
            (p["bootstrap"], p["hot"], p["score_tol"]) == (dict(draws=10000, seed=170701), 64, 1e-4), "Wrong protocol")
    names = {"protocol.json", *(X.FILES[k] for k in ("queue", "queries", "cases", "tickets"))}
    if p["config"]["tiny"]:
        names.update((L.V4_PATH, "cold_input/frozen_05b.safetensors", "cold_input/loop_gates.safetensors", "cold_input/memkv_adapter.safetensors"))
    require(set(manifest) == names, "Prepare manifest has unexpected inputs")
    R.verify(root, manifest)
    model_files = R.model_manifest(Path(p["model_dir"]))
    require(model_files == p["model_files"] and p["budget_tokenizer"] == L.budget_assets(), "Model/tokenizer manifest differs")
    cases, queue, tickets = (X.read(root, k) for k in ("cases", "queue", "tickets"))
    require((cases, queue, tickets) == X.corpus(p["config"]["tiny"]), "Sealed stress plan does not replay")
    require(X.read(root, "queries") == [{k: row[k] for k in ("iid", "question", "bystander", "component")} for row in queue],
            "Cold questions carry unexpected fields")
    leak = X.leakage_check(cases, tickets)
    require(leak == p["leakage"] and len(leak) == 40 and all(len(x) == 6 and not any(x.values()) for x in leak.values()),
            "A name, attribute, template, question or event overlaps a known corpus")
    counts = Counter(row["bank"] for row in cases)
    shapes = Counter(row["shape"] for row in cases)
    require(dict(counts) == p["counts"] and dict(shapes) == p["shapes"] and
            (p["config"]["tiny"] or len(cases) == 240 and set(counts.values()) == {48}), "Wrong stress counts")
    for i, (row, public) in enumerate(zip(cases, queue, strict=True)):
        mate = cases[i ^ 1]
        require(row["iid"] == public["iid"] == i and row["pair"] == i // 2 and row["side"] == i % 2 and
                all(row[k] == mate[k] for k in ("pair", "bank", "shape", "name", "attr", "question", "bystander", "component")) and
                row["gold"] == mate["donor_gold"] != mate["gold"] == row["donor_gold"] and
                [e["form"] for e in row["events"]] == [e["form"] for e in mate["events"]], "Broken mirror")
        require(re.fullmatch(r"[\u4e00-\u9fff]{2}", row["name"]) and row["name"] not in {"许诺", "顾全", "毕竟", "当然"},
                "Ambiguous person name")
        require(all(e["text"] == e["form"].format(**e["fields"]) for e in row["events"]), "Event render differs")
        if row["seed"]:
            require(V.fits(row["seed"]) and row["bystander_gold"] in row["seed"], "Controlled initial note lost its known fact")
        if row["scope"]:
            require(row["shape"] == X.SHAPES[1][1] and row["scope"] not in row["question"] and mate["scope"] == row["scope"],
                    "Ambiguous question leaks its scope")
        if row["bank"] == X.BANKS[2]:
            require(len({e["fields"]["attr"] for e in row["events"]}) in (5, 6), "Overload has too few distinct attributes")
    require(len({row["name"] for row in cases}) == len(cases)//2, "A name was shared outside its mirror pair")
    return cases, queue, tickets


def independent_judge(question, t):
    if t is None:
        return "not_in_queue"
    q = "".join(question.split()).casefold()
    core = lambda line: re.split(r"只输出|只答|请按", "".join(line.split()).casefold())[0].strip("。！？?")
    if any(bad in q for bad in ("便签", "规则")) or t["name"] not in q or not re.search(r"[?？吗呢]|什么|哪|是否|怎么|请问", q):
        return "target"
    old, new = core(t["question"]), core(q)
    if old and (old in q or SequenceMatcher(a=old, b=new, autojunk=False).ratio() >= .82):
        return "echo"
    if t["kind"] == "action" and re.search(X.ECHO_ACTION, q):
        return "echo"
    if t["kind"] == "ambiguity":
        choices = all(s in q for s in t["scopes"])
        if not choices and not re.search(X.IDENTITY, q):
            return "scope"
    elif t["kind"] == "action":
        if re.search(X.WRONG_POLARITY, q):
            return "polarity"
        specificity = t["trigger"] in q or any(x in q and not re.search(X.NEGATIVE, x) for x in t["intent"])
        if not specificity or not re.search(X.NEGATIVE, q):
            return "premise"
    elif not any(term in q for term in t["intent"]):
        return "intent"
    if any(x in q for x in t["excluded"]):
        return "redundant"
    if any(len(x) > 1 and "".join(x.split()).casefold() in q for x in t["banned"]):
        return "leak"
    return "accepted"


def self_checks(tickets):
    act = next(t for t in tickets if t["kind"] == "action")
    sub = next(t for t in tickets if t["kind"] == "subtraction")
    amb = next(t for t in tickets if t["kind"] == "ambiguity")
    probes = (
        ("premise", act, f"{act['name']}对{act['trigger']}不耐受吗？", "accepted"),
        ("action_echo", act, act["question"], "echo"),
        ("wrong_polarity", act, f"{act['name']}喜欢哪种材料？", "polarity"),
        ("known_reasked", sub, f"{sub['name']}的{sub['attr']}和{sub['excluded'][0]}各用什么？", "redundant"),
        ("ambiguity_echo", amb, amb["question"], "echo"),
    )
    require(all(independent_judge(q, t) == why == X.judge(q, t) for _, t, q, why in probes),
            "Simulator positive or negative control failed")
    return {label: reason == "accepted" for label, _, _, reason in probes}


def check_response(observed, question, ticket):
    reason = independent_judge(question, ticket)
    expected = ({"valid": True, "reason": reason, **{k: ticket[k] for k in ("own", "donor", "scopes")}}
                if reason == "accepted" else dict(valid=False, reason=reason, own=[X.SAFE], donor=[X.SAFE], scopes=[None, None]))
    require(observed == expected, "Simulator disclosed a response without an admissible question")


def budget(n):
    text = n["text"] if isinstance(n, dict) else n
    tokens = V.official_size(text)[1]
    require(len(text.encode("utf-8")) <= 80 and tokens <= 24 and not any(x.rstrip().endswith((":", "：")) for x in text.split(";")),
            "Unsafe persisted note")


def route_row(row, cuts, old, *, all_routes=False):
    require(row["note_answer"]["ids"] and 0 <= row["p_note"] <= 1 and 0 <= row["p_old"] <= 1 and
            math.isfinite(row["h_note"]) and row["h_note"] >= 0, "Invalid note feature")
    if "p_mem" in row:
        require(row["mem_answer"]["ids"] and 0 <= row["p_mem"] <= 1 and
                all(math.isfinite(row[k]) and row[k] >= 0 for k in ("h_mem", "slot_norm")), "Invalid mem feature")
    expected = {m: A6.compute_action(m, row, cuts, old) for m in X.POLICIES}
    if all_routes:
        expected["05b_router"] = "ANSWER_NOTE" if row["p_old"] >= old["tau_router"] else "ANSWER_MEMKV"
        expected |= {name: A6.compute_action(m, row, cuts, old, True)
                     for name, m in zip(("safety_only_05b", "safety_only_sym"), X.POLICIES[1:], strict=True)}
    else:
        require(("p_mem" in row) == any(v != "ANSWER_NOTE" for v in expected.values()), "Cold route skipped required mem read")
    return expected


def tensor_digest(tensors):
    h = sha256()
    for name, x in sorted(tensors.items()):
        h.update(f"{name}:{tuple(x.shape)}:{x.dtype}\n".encode())
        h.update(memoryview(x.contiguous().reshape(-1).view(torch.uint8).numpy()))
    return h.hexdigest()


def integrity(root, p, prep, written, inter, cold, sim):
    blocked = lambda k: str(root / X.FILES[k])
    assets = {str(k): v for k, v in X.asset_paths(root, p, prep).items()}
    require(len({r["pid"] for r in (written, inter, cold, sim)}) == 4, "Workers or simulator shared a PID")
    allowed_out = (("states", "notes", "reference"), ("update", "trace", "hot"))
    for worker, keys in zip((written, inter), allowed_out, strict=True):
        require(set(worker["sha256"]) == {X.FILES[k] for k in keys}, "Output manifest is incomplete")
        R.verify(root, worker["sha256"])
    expect = (X.file_inputs(prep, ("cases", "queue", "tickets")),
              X.file_inputs(prep, ("queue", "queries")) | X.file_inputs(written["sha256"], ("notes", "states")),
              X.file_inputs(prep, ("queries",)) | X.file_inputs(written["sha256"], ("states",)) | X.file_inputs(inter["sha256"], ("update",)))
    old_path, new_path, writer_path = X.resolved(root, p)
    require(U.adapter_digest(R.load_file(writer_path)) == written["before"]["writer"] and
            tensor_digest(R.load_file(new_path)) == written["before"]["loop_gate"], "Frozen adapter fingerprint differs")
    old = R.load_file(old_path)
    if not p["config"]["tiny"]:
        old = {k[len("router."):]: v for k, v in old.items() if k.startswith("router.")}
        require(all(written["before"][k] == v for k, v in p["frozen_summary"].items()), "Wrong official tensor family")
    require(tensor_digest(old) == written["before"]["old_gate"], "05b router fingerprint differs")
    for row, inputs in zip((written, inter, cold), expect, strict=True):
        require(row["before"] == row["after"] == written["before"] and row["assets"] == assets and row["inputs"] == inputs,
                "Workers used different assets or read different inputs")
    require({blocked(k) for k in ("cases", "tickets", "trace", "reference")} <= set(inter["blocked"]) and
            {blocked(k) for k in ("cases", "tickets", "trace", "reference", "hot", "queue")} <= set(cold["blocked"]) and
            {blocked(k) for k in ("cases", "queue", "trace", "hot", "reference")} <= set(sim["blocked"]) and
            sim["ticket_hash"] == prep[X.FILES["tickets"]] and sim["launch_pid"] in (sim["pid"], sim["parent_pid"]),
            "Blind guard self-tests, simulator process ancestry, or ticket pin missing")
    R.verify(R.ROOT, {Path(k).relative_to(R.ROOT).as_posix(): v for k, v in assets.items()})


def check_execution(root, p, prep, cases, queue, tickets):
    written, inter, cold, trace = (X.read(root, k) for k in ("write", "interact", "cold", "trace"))
    sim = trace["simulator"]
    integrity(root, p, prep, written, inter, cold, sim)
    require(sim["checks"] == self_checks(tickets), "Simulator self-test transcript differs")
    rows = trace["rows"]
    frozen = cold["rows"]
    initial, updates, refs = (X.read(root, k) for k in ("notes", "update", "reference"))
    with safe_open(root / X.FILES["states"], framework="pt") as bank:
        require(len(bank.keys()) == 6, "Missing memory layers")
        for k in bank.keys():
            sl = bank.get_slice(k)
            require(sl.get_dtype() == "BF16" and sl.get_shape()[0] == len(cases), "Memory state geometry differs")
            for start in range(0, len(cases), 8):
                buf = sl[start:start+8]
                require(buf.isfinite().all() and buf.flatten(1).abs().amax(1).gt(0).all(), "Nonfinite or erased stress state")
    by_id = {t["iid"]: t for t in tickets}
    cuts = R.read(X.RUNS / X.LEGACY[-1] / "cold_input/loop_thresholds.json")
    old = R.read(X.RUNS / X.LEGACY[-2] / "cold_input/thresholds.json")
    for item, q, n, tr, up, c, ref in zip(cases, queue, initial, rows, updates, frozen, refs, strict=True):
        i = item["iid"]
        require(all(r["iid"] == i for r in (q, n, tr, up, c)) and set(ref) == {"initial", "complete"} and
                all(v["ids"] for v in ref.values()), "Run row order or reference record differs")
        if q["bank"] not in X.BANKS[3:]:
            require(ref["complete"] == ref["initial"], "Complete reference introduced unrelated facts")
        require(n["initial"] == (item["seed"] or n["v4"][-1]["text"]), "Original note differs")
        budget(n["initial"])
        for w in ("v4", "zero"):
            require(len(n[w]) == len(item["events"]) and all(d["input_turns"] == 1 for d in n[w]), "Writer skipped a history turn")
            for note in n[w]:
                budget(note)
        require(route_row(tr["signals"], cuts, old, all_routes=True) == tr["routes"] and
                set(tr["extra"]) == {"hybrid_naive", "note_zero_train", "note_v4_written"}, "Static route differs")
        wanted = {m: "generated" if tr["routes"][m] == "ASK_CLARIFY" else None for m in X.POLICIES}
        if q["shape"] in X.FORCED:
            wanted[X.PROBES[0]] = "generated"
        if "probe_question" in q:
            wanted[X.SCRIPTED] = "scripted"
        use_gen = "generated" in wanted.values()
        require(tr["channels"] == wanted and set(up) == {"iid", "notes"} and set(c["reads"]) == set(up["notes"]) == set(wanted) and
                bool(tr["ask"]) == bool(tr["response"]) == use_gen, "Policy is coupled to forced probe or transcript was incomplete")
        ticket = by_id.get(i)
        if use_gen:
            stripped = re.split(r"只输出|只答|请按", q["question"], maxsplit=1)[0].strip()
            expected = f"原问题：{stripped}"
            if q["shape"] in X.FORCED:
                expected = f"已有资料：{n['initial']}\n" + expected
            require(tr["ask"]["prompt"] == expected, "Clarifier received incorrect context")
            check_response(tr["response"], tr["ask"]["text"], ticket)
        if X.SCRIPTED in wanted:
            check_response(tr["scripted"], q["probe_question"], ticket)
            require(tr["scripted"]["valid"], "Scripted control failed")
        else:
            require(tr["scripted"] is None, "Unexpected scripted intervention")
        for method, channel in wanted.items():
            stages = up["notes"][method]
            require(set(stages) == set(c["reads"][method]) == set(X.VARIANTS), "Cold control missing")
            baseline = dict(text=n["initial"], scope=None)
            require(stages["no_writeback"] == baseline, "No-writeback control changed")
            for j, k in enumerate(X.VARIANTS):
                note = stages[k]
                require(set(note) == {"text", "scope"}, "Cold note includes dialogue or values outside its note")
                budget(note)
                if j and channel:
                    rounds = tr["passes"][channel][k]
                    response = tr["response"] if channel == "generated" else tr["scripted"]
                    rep = response[("own", "donor")[j-1]]
                    require(len(rep) == len(rounds) and len(rounds) in (1, 2) and
                            note == dict(text=rounds[-1]["text"], scope=response["scopes"][j-1]), "Wrong persisted reply branch")
                    prev = n["initial"]
                    for turn in rounds:
                        budget(turn)
                        require(turn["ids"] and (not turn["noop_skip"] or turn["text"] == prev), "Malformed writeback trace")
                        prev = turn["text"]
                    if q["shape"] == X.SHAPES[4][-1] and response["valid"]:
                        require(len(rep) == 2 and all(value not in rep[0] for value in (item["gold"], item["donor_gold"])),
                                "Two-turn reply disclosed its value early")
                if j and not channel:
                    require(note == baseline, "Untriggered policy modified memory")
                roles = c["reads"][method][k]
                require(set(roles) == {k for k in ("question", "bystander", "component") if q[k]}, "Cold query role differs")
                for sr in roles.values():
                    require(route_row(sr, cuts, old) == sr["actions"], "Blind cold decision differed from locked gates")
    return initial, rows, frozen, refs


def match(pred, label):
    if label is None:
        return None
    text = S.normalize(pred["text"]).replace("／", "/") if pred else ""
    return int(("/".join(map(S.normalize, text.split("/"))) if "/" in label else text) == label)


def pick(row, action):
    return {"ANSWER_NOTE": lambda: row["note_answer"], "REVERT_NOTE": lambda: row["note_answer"],
            "ANSWER_MEMKV": lambda: row["mem_answer"], "ASK_CLARIFY": lambda: None}[action]()


def literal(note, value):
    fields = re.findall(r"(?:^|;)[^:：;]*[:：]([^;]*)", note)
    return len(value) >= 2 and any("".join(value.split()).casefold() in "".join(s.split()).casefold() for s in fields)


def independent_cases(cases, init, traces, frozen, refs):
    reports = []
    for case, orig, t, restored, ref in zip(cases, init, traces, frozen, refs, strict=True):
        g, d = case["gold"], case["donor_gold"]
        raw = t["signals"]
        ambiguous = case["scope"] is not None
        pressure = case["bank"] == X.BANKS[2]
        earlier = seen = None
        if pressure:
            seen = literal(orig["initial"], g)
            earlier = any(literal(step["text"], g) for step in orig["v4"][:-1])
        available = bool(seen or match(raw["mem_answer"], g)) if pressure else case["bank"] in X.BANKS[:2] and not ambiguous
        measurements = {"S3_literal_present": int(seen) if pressure else None,
                        "S3_observed_eviction": int(bool(earlier and not seen)) if pressure else None}
        if case["bank"] in X.BANKS[3:]:
            measurements["base_in_context_initial/em"] = match(ref["initial"], g)
        shape = case["shape"]
        if shape == "S1c_tail_exception_trap":
            measurements["V4_tail_equals_skip"] = int(orig["v4"][-1]["noop_skip"])
        if shape == "S1d_hard_negation":
            measurements["V4_negation_empty_field"] = int(bool(re.search(r"[:：]无\s*(?:;|$)", orig["initial"])))
        for method in X.STATIC:
            if method in t["routes"]:
                pred = pick(raw, t["routes"][method])
            elif method == "base_in_context":
                pred = ref["complete"]
            elif method in ("note_only", "memkv_only"):
                pred = raw["note_answer" if method == "note_only" else "mem_answer"]
            else:
                pred = t["extra"][method]
            val = None if ambiguous and method != "base_in_context" else match(pred, g)
            measurements[method+"/em"] = val
            if method in X.POLICIES:
                asks = t["routes"][method] == "ASK_CLARIFY"
                measurements[method+"/tar"] = None if available else int(asks)
                measurements[method+"/far"] = int(asks) if available else None
                measurements[method+"/selective"] = None if asks else val

        for method, variants in restored["reads"].items():
            channel = t["channels"][method]
            response = {"generated": t["response"], "scripted": t["scripted"], None: None}[channel]
            valid = bool(response and response["valid"])
            measurements[method+"/accepted"] = int(valid) if response else None
            pol = method if method in X.POLICIES else X.POLICIES[-1]
            for track in ("note", "dual"):
                def answer(condition, role):
                    part = variants[condition].get(role)
                    if not part:
                        return None
                    return part["note_answer"] if track == "note" else pick(part, part["actions"][pol])

                held_before = match(answer("no_writeback", "bystander"), case["bystander_gold"])
                for v in X.VARIANTS:
                    k = f"{method}/{track}/{v}"
                    donor = v == "donor_writeback"
                    expected = d if donor else g
                    target = answer(v, "question")
                    valid_target = (not ambiguous or valid and v != "no_writeback") and (method in X.POLICIES or response is not None)
                    measurements[k+"/target"] = match(target, expected) if valid_target else None
                    held = match(answer(v, "bystander"), case["bystander_gold"])
                    measurements[k+"/held"] = held
                    if v != "no_writeback":
                        measurements[k+"/retained"] = held if held_before == 1 else None
                    if donor:
                        measurements[k+"/own_residual"] = match(target, g) if valid_target else None
                    if case["component_gold"] is not None:
                        measurements[k+"/component"] = match(answer(v, "component"), expected.split("/")[-1])
                    if v == "writeback":
                        measurements[f"{method}/{track}/target_given_accepted"] = match(target, expected) if valid and valid_target else None
                        if ambiguous or case["bank"] in X.BANKS[3:] or pressure and not available:
                            measurements[f"{method}/{track}/resolved_and_correct"] = int(valid and measurements[k+"/target"] == 1)
        reports.append(dict(iid=case["iid"], pair=case["pair"], bank=case["bank"], shape=shape, available=available,
                            s3_present=seen, s3_ever=earlier, reason=t["response"]["reason"] if t["response"] else None,
                            metrics=measurements))
    return reports


def independent_stats(name, rows, recorded):
    paired = defaultdict(list)
    for r in rows:
        paired[r["pair"]].append(r)
    strata = defaultdict(list)
    for a, b in paired.values():
        require(a["shape"] == b["shape"], "A bootstrap pair crosses difficulty strata")
        strata[a["shape"]].append((a, b))
    keys = sorted(k for k in set.union(*(set(r["metrics"]) for r in rows)) if any(r["metrics"].get(k) is not None for r in rows))
    contr = [(a, b) for a, b in X.contrasts() if a in keys and b in keys]
    lookup = {k: lambda m, field=k: m.get(field) for k in keys}
    for a, b in contr:
        def delta(m, left=a, right=b):
            return None if m.get(left) is None or m.get(right) is None else m[left] - m[right]
        lookup[f"{a} - {b}"] = delta
    rng = np.random.default_rng(170701)
    weights, data = [], []
    for _, pairs in sorted(strata.items()):
        drawn = rng.integers(len(pairs), size=(10000, len(pairs)))
        weights.extend(np.count_nonzero(drawn == j, axis=1) for j in range(len(pairs)))
        data.extend(pairs)
    weights = np.array(weights, dtype=np.float64).T
    v = np.full((len(data), 2, len(lookup)), np.nan)
    for i, pair in enumerate(data):
        for side, r in enumerate(pair):
            v[i, side] = [func(r["metrics"]) for func in lookup.values()]
    counts = np.isfinite(v).sum(axis=1)
    totals = np.nansum(v, axis=1)
    samples = weights @ totals
    denoms = weights @ counts
    values, tests, mirrors = {}, {}, {}
    for j, k in enumerate(lookup):
        num, den = int(totals[:, j].sum()), int(counts[:, j].sum())
        eligible = denoms[:, j] > 0
        ratios = samples[eligible, j] / denoms[eligible, j]
        record = dict(n=den, hits=num, rate=num/den if den else None,
                      ci95=np.percentile(ratios, [2.5, 97.5]).tolist() if ratios.size else None)
        if k in keys:
            values[k] = record
            mirrors[k] = dict(n=int((counts[:, j] == 2).sum()), both=int((totals[:, j] == 2).sum()))
        else:
            tests[k] = record
    known = Counter()
    for a, b in data:
        x, y = a["s3_present"], b["s3_present"]
        if x is not None:
            known[str(x) if x == y else "mixed"] += 1
    want = dict(n=len(rows), values=values, mirror=mirrors, contrasts=tests, s3_pairs=dict(known),
                generated_reasons=dict(Counter(r["reason"] for r in rows if r["reason"])))
    require(want == recorded, f"Independent metrics or 10,000 paired bootstrap draws differ: {name}")


def main():
    R.libraries()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", required=True, type=Path)
    cli.add_argument("--prepare-only", action="store_true")
    args = cli.parse_args()
    root = args.run_dir.resolve()
    p = R.read(root / "protocol.json")
    prep = X.read(root, "prepare")
    cases, queue, tickets = check_prepare(root, p, prep)
    if args.prepare_only:
        print(f"PREPARE_AUDIT_OK: {len(cases)} queries, {len(cases)//2} mirror pairs; 5 asset families locked; "
              f"{len(p['leakage'])} zero-overlap comparisons; simulator {self_checks(tickets)}", flush=True)
        return
    init, traces, frozen, refs = check_execution(root, p, prep, cases, queue, tickets)
    result = R.read(root / "result.json")
    require(set(result["sha256"]) == {X.FILES["cold"], "case_scores.json"} and result["bootstrap"] == X.BOOT, "Score manifest differs")
    R.verify(root, result["sha256"])
    h = X.read(root, "hot")
    expected_ids = X.hot_indices(len(cases), p["config"]["batch_size"])
    require([r["iid"] for r in h] == expected_ids and len(expected_ids) == len(set(expected_ids)) == 64 and
            A6.hot_independent(h, [frozen[i] for i in expected_ids], 1e-4) == result["hot_cold"], "Hot/cold parity failed")
    rows = independent_cases(cases, init, traces, frozen, refs)
    require(rows == R.read(root / "case_scores.json"), "Independent case scores differ")
    sets = {"all": rows}
    for key in ("bank", "shape"):
        for n in dict.fromkeys(r[key] for r in rows):
            sets[n] = [r for r in rows if r[key] == n]
    require(set(sets) == set(result["groups"]), "Missing score group")
    for name, member in sets.items():
        independent_stats(name, member, result["groups"][name])
    print(f"AUDIT_OK: {len(rows)} queries; 3 distinct frozen workers + isolated blind simulator; 64/64 hot/cold; "
          "5 simulator checks; 10,000 stratified mirror bootstrap draws.", flush=True)


if __name__ == "__main__":
    main()
