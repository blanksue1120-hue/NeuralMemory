"""Read-only audit of 1.7B-06 provenance, blind handoff, causal controls, and metrics."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import math
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import numpy as np
from safetensors import safe_open

import active_clarify_loop_06 as L
from audit_dual_read_gate_05 import roc_independent


R, S, B, U, V, D = L.R, L.S, L.B, L.U, L.V, L.D
require = L.require


def read(root, name):
    return R.read(root / name)


def verify_prepare(root, p):
    require(p["experiment"] == "1.7B-06" and p["scripts"] == L.script_hashes() and
            p["bootstrap"] == L.BOOT and p["hot"] == 64 and p["score_tol"] == 1e-4 and
            p["calibration"] == L.CALIBRATION, "Wrong protocol")
    R.verify(root, read(root, "inputs.json"))
    model = Path(p["model_dir"])
    require(R.model_manifest(model) == p["model_files"] and R.digest(model / "SHA256SUMS.txt") == p["model_manifest_sha256"],
            "Model files differ")
    require(p["budget_tokenizer"] == L.budget_assets(), "Official budget tokenizer changed")
    require((p["sources"] == {} and p["memkv"]["mock"]) if p["config"]["tiny"] else
            (p["sources"] == L.frozen_sources() and p["revision"] == R.REVISION and p["memkv"]["hashes"] == B.PIN),
            "Frozen source manifest differs")
    src = L.source_root(root, p)
    questions = D.public_data(src)
    meta = B.case_metadata(src)
    events = D.eval_inventory(src, questions)
    note, mem = ({k: read(root, f"private/{k}_{family}_gate.json") for k in ("train", "dev")} for family in ("note", "mem"))
    require(p["counts"] == L.gate_counts(note, mem), "Training bucket distribution differs")
    require(L.gate_inventory(note, mem, events, questions) == p["leakage"] and
            len(p["leakage"]["pairwise"]) == 13 and
            all(not any(c[k] for k in ("name", "surface", "template", "question", "trajectory"))
                for c in p["leakage"]["pairwise"].values()), "Sealed evaluation or split leakage")
    for kind, allowed in (("train", set(S.POOLS["train"]) | set(U.OPEN_NAMES)),
                          ("dev", set(U.DEV_A_NAMES) | set(U.DEV_NAMES) | set(V.DEV_COMPACT_NAMES))):
        for i, r in enumerate(note[kind]):
            require(i == r["qid"] and set(e["name"] for e in r["events"] + r["note_events"]) <= allowed, "Gate names/ids differ")
            note_text, _, keys = L.canonical(r["note_events"])
            _, full, _ = L.canonical(r["events"])
            key = tuple(r["key"])
            require(r["label"] == int(key in keys) and r["note"] == note_text and V.fits(note_text) and
                    r["gold"] == L.fact_answer(key, full[key][0]), "Bad note truth")
            if r["bucket"].startswith("open_choice"):
                require(("（候选：" in r["question"]) and r["label"] == int(r["bucket"] == "open_choice_hit"),
                        "Open-choice dataset lacks matched coverage controls")
        counts = Counter(r["mem_bucket"] for r in mem[kind])
        require(set(counts) == set(L.MEM_CLASSES) and counts["mem_positive"] == sum(counts[k] for k in L.MEM_CLASSES[1:]) and
                len({counts[k] for k in L.MEM_CLASSES[1:]}) == 1, "Mem gate class weights differ")
        for i, r in enumerate(mem[kind]):
            key, seq, bucket = r["key"], r["state_events"], r["mem_bucket"]
            target = any([e["name"], e["attr"]] == key for e in seq)
            require(i == r["qid"] and r["mem_label"] == int(bucket == "mem_positive") and
                    set(e["name"] for e in seq) <= allowed and bool(seq) == (bucket != "mem_zero") and
                    target == (bucket == "mem_positive"), "Memory supervision leaked or absence class is false")
            if bucket != "mem_zero":
                domain = r["task"] in ("habit", "trust") or r["task"] == "open_compact" and key[1] in S.TOPICS
                require(domain == (bucket != "mem_open_retained"), "Memory negative domain is mislabeled")
    queue = read(root, "cold_input/queue.json")
    require(read(root, "cold_input/verify_queue.json") == [{k: v for k, v in r.items() if k != "note"} for r in queue] and
            read(root, "cold_input/control_query.json") == L.controlled_query(), "Cold query inputs contain unexpected fields")
    truth = read(root, "private/interaction_truth.json")
    simulator = read(root, "private/simulator.json")
    states = read(root, "private/derived.json")
    priors = None if p["config"]["tiny"] else read(L.SOURCE_05, "cold_primary.json")["banks"]
    notes = {b: R.read(D.note_path(root, p, "primary", b)) for b in L.BANKS}
    plan = L.interaction_material(p["config"], questions, meta, events, notes, priors)
    require(plan == (queue, truth, simulator[:-1], states) and simulator[-1] == L.controlled_user(),
            "Interaction or simulator differs from the reproducible sealed plan")
    require(p["scenarios"] == dict(Counter(t["scene"] for t in truth)) and
            p["bank_queries"] == {b: len(r) for b, r in questions.items()}, "Wrong evaluation counts")
    for i, (q, t, user) in enumerate(zip(queue, truth, simulator[:-1], strict=True)):
        require(set(q) == {"iid","pair","side","bank","row","qid","question","note","state","state_kind","bystander"} and
                q["iid"] == t["iid"] == user["iid"] == i and V.fits(q["note"]), "Public queue contains private keys or unbounded notes")
        ix = i ^ 1
        mate = queue[ix]
        require(mate["question"] == q["question"] and mate["pair"] == q["pair"] and mate["side"] != q["side"] and
                mate["row"] ^ 1 == q["row"] and truth[ix]["gold"] == t["donor_gold"] and t["gold"] != t["donor_gold"],
                "Unpaired interaction")
        seq = events[q["bank"]][q["row"]]
        key = tuple(t["key"])
        require(L.fact_answer(key, L.canonical(seq)[1][key][0]) == t["gold"], "Hidden answer differs from sealed events")
        if q["state_kind"] == "derived":
            kept = states[q["state"]]["events"]
            source = events[q["bank"]][t["retained_source"]]
            require(kept and all(e in source and (e["name"], e["attr"]) != key for e in kept) and
                    bool(t["bystander_gold"]) and q["bystander"], "Derived trajectory is not a real bystander history")
            if t["scene"] == L.CASES[2]:
                require(t["retained_source"] == q["row"] and kept == [e for e in seq if (e["name"], e["attr"]) != key],
                        "Closed absence is not an exact removal")
        elif q["state_kind"] == "zero":
            require(q["state"] is None and q["note"] == "无" and not q["bystander"], "Erased state contains data")
        else:
            require(q["state"] is None and t["scene"] == L.CASES[3] and q["note"] == notes[q["bank"]][q["row"]],
                    "Available control was changed")
    if not p["config"]["tiny"]:
        require(all(any(t["bank"] == bank and t["expected_mem_rescue"] for t in truth) for bank in (B.C4, B.C6)),
                "Capacity banks lack confirmed memkv rescues")
    return src, questions, meta, queue, truth, simulator


def compute_action(policy, r, t, old, force=False):
    available = not r["empty"]
    h, pn, po = r["h_note"], r["p_note"], r["p_old"]
    if policy == L.POLICIES[0]:
        if available and h <= t["tau_H_ask"]:
            return L.ACTIONS[0]
        return L.ACTIONS[1] if r["h_mem"] <= t["tau_mem_0p"] else L.ACTIONS[3]
    if policy == L.POLICIES[1]:
        passes = po >= old["tau_router"]
        mem, guard = t["tau_mem"], t["tau_revert"]
    else:
        passes = pn >= t["tau_note_v6"]
        mem, guard = t["tau_mem_v6"], t["tau_revert_v6"]
    if available and passes:
        return L.ACTIONS[0]
    if r["p_mem"] >= mem:
        return L.ACTIONS[1]
    if force:
        return L.ACTIONS[2] if available and h < r["h_mem"] else L.ACTIONS[1]
    if available and h <= guard and r["h_mem"] >= t["tau_hmem_clueless"]:
        return L.ACTIONS[2]
    return L.ACTIONS[3]


def prediction(r, action):
    return None if action == "ASK_CLARIFY" else r["mem_answer" if action == "ANSWER_MEMKV" else "note_answer"]


def em(answer, gold):
    return int(answer is not None and S.normalize(answer["text"]) == gold)


def recompute_tau(note_rows, rows, old):
    answerable = np.array([r["available"] for r in rows], dtype=np.bool_)
    present = np.array([not r["empty"] for r in rows], dtype=np.bool_)
    n, m, pn, po, pm = (np.array([r[k] for r in rows], dtype=float) for k in ("h_note", "h_mem", "p_note", "p_old", "p_mem"))
    note = np.array([em(r["note_answer"], r["gold"]) for r in rows], dtype=bool)
    mem = np.array([em(r["mem_answer"], r["gold"]) for r in rows], dtype=bool)
    mem_labels = np.array([r["mem_label"] for r in rows], dtype=bool)
    avail, miss = int(answerable.sum()), int((~answerable).sum())
    require(avail and miss, "Calibration cohort has no available or missing examples")

    def splits(v, *edges):
        unique = np.unique(v)
        require(unique.size and np.isfinite(unique).all(), "Nonfinite calibration evidence")
        return np.unique(np.r_[unique[:-1] + np.diff(unique) * 0.5, edges])

    def coverage(v, y):
        require(((0 <= v) & (v <= 1)).all(), "Out-of-range probabilities")
        candidates = splits(v, 0., .5, 1.)
        hits = ((v[:, None] >= candidates) == y[:, None]).sum(axis=0)
        i = np.lexsort((candidates, np.abs(candidates-.5), -hits))[0]
        return float(candidates[i]), dict(n=len(v), correct=int(hits[i]), candidates=len(candidates))

    note_cut, note_cov = coverage(np.array([r["p_note"] for r in note_rows]), np.array([r["label"] for r in note_rows]))
    mem_cut, mem_cov = coverage(pm, mem_labels)

    def masks(first, second, third):
        second = (~first) & second
        third = (~first) & (~second) & third
        return first, second, third, ~(first | second | third)

    def quality(routes):
        first, second, third, ask = routes
        correct = ((first | third) & note) | (second & mem)
        return int((correct & answerable).sum()), int((ask & ~answerable).sum())

    def stats(routes):
        hits, asks = quality(routes)
        return dict(available_correct=hits, missing_asked=asks,
                    actions={a: int(bits.sum()) for a, bits in zip(L.ACTIONS, routes, strict=True)})

    def rank(hits, asks):
        return hits * miss + asks * avail

    require((n >= 0).all() and (m >= 0).all(), "Negative entropy in calibration evidence")
    ns, ms = splits(n, 0., n.max()), splits(m, 0., m.max())
    trials = ((float(h), float(k), masks(present & (n <= h), m <= k, False)) for h, k in product(ns, ms))
    hp, mp, route = min(trials, key=lambda t: (-rank(*quality(t[2])), t[0], t[1]))
    q90 = float(np.percentile(m[mem_labels], 90, method="linear"))
    hmem = max(0.5, q90)
    cuts = dict(tau_H_ask=hp, tau_mem_0p=mp, tau_note_v6=note_cut, tau_mem=mem_cut, tau_mem_v6=mem_cut, tau_hmem_clueless=hmem)
    candidates = {}
    for policy, key, first in ((L.POLICIES[1], "tau_revert", present & (po >= old["tau_router"])),
                               (L.POLICIES[2], "tau_revert_v6", present & (pn >= note_cut))):
        options = [dict(tau_revert=t, **stats(masks(first, pm >= mem_cut, present & (n <= t) & (m >= hmem))))
                   for t in (.02, .05)]
        candidates[policy] = options
        cuts[key] = min(options, key=lambda x: (-rank(x["available_correct"], x["missing_asked"]), x["tau_revert"]))["tau_revert"]
    evidence = dict(coverage=dict(note=note_cov, mem=mem_cov), available=avail, missing=miss,
                    entropy=dict(grid=[len(ns), len(ms)], selected=stats(route)),
                    revert=dict(mem_positive_n=int(mem_labels.sum()), h_mem_p90=q90, policies=candidates))
    return cuts, evidence


def verify_train(root, p, tr):
    require(tr["frozen"] == tr["frozen_after"] and (p["config"]["tiny"] or tr["frozen"]["base"] == D.FROZEN_OFFICIAL),
            "Frozen weights changed")
    R.verify(root, tr["sha256"])
    prior = R.read(L.old_gate_paths(root, p)[1])
    require(prior == tr["old_thresholds"], "Frozen 05b threshold changed")
    hold = U.adapter_digest(R.load_file(L.writer_path(root, p)))
    require(hold == tr["frozen"]["writer"], "V4 adapter tensor fingerprint differs")
    ev = read(root, "private/fit_evidence.json")
    dev_n = read(root, "private/dev_note_gate.json")
    dev_m = read(root, "private/dev_mem_gate.json")
    hc = read(Path(p["model_dir"]), "config.json")["hidden_size"]
    wanted = {"hidden.0.weight": (hc,), "hidden.0.bias": (hc,), "hidden.1.weight": (128,hc), "hidden.1.bias": (128,),
              "hidden.4.weight": (1,128), "hidden.4.bias": (1,), "uncert.0.weight": (32,4), "uncert.0.bias": (32,),
              "uncert.2.weight": (1,32), "uncert.2.bias": (1,)}
    sizes = Counter()
    with safe_open(L.loop_paths(root)[0], framework="pt") as f:
        require(set(f.keys()) == {k+"."+name for name in wanted for k in ("mem", "note")}, "Unexpected trainable tensors")
        for name in f.keys():
            key, part = name.split(".", 1)
            t = f.get_slice(name)
            require(t.get_dtype() == "F32" and tuple(t.get_shape()) == wanted[part], "Unexpected gate tensor geometry")
            sizes[key] += math.prod(t.get_shape())
    require(dict(sizes) == tr["parameters"] and max(sizes.values()) < 300000 and sum(sizes.values()) < 600000,
            "Gate size limit exceeded")
    with safe_open(L.loop_paths(root)[2], framework="pt") as f:
        require(len(f.keys()) == 6 and tr["derived"] == len(read(root, "private/derived.json")) and all(
            f.get_slice(k).get_shape()[0] == tr["derived"] and f.get_slice(k).get_dtype() == "BF16" for k in f.keys()),
            "Derived persisted state geometry differs")
        for key in f.keys():
            sl = f.get_slice(key)
            for start in range(0, tr["derived"], 8):
                values = sl[start:start+8]
                require(values.isfinite().all() and values.flatten(1).abs().amax(1).gt(0).all(), "Invalid target-absent state")
    for kind, label, dev, evidence in (("note", "label", dev_n, ev["dev_note"]), ("mem", "mem_label", dev_m, ev["dev"])):
        y = np.array([r[label] for r in dev], dtype=np.bool_)
        f = ev["fit"][kind]
        require(len(f["epochs"]) == p["config"]["epochs"], "Wrong number of BCE checkpoints")
        for i, e in enumerate(f["epochs"], 1):
            logits = np.asarray(e["logits"], dtype=float)
            require(i == e["epoch"] and logits.shape == y.shape and
                    math.isclose(e["dev_bce"], float(np.logaddexp(0, np.where(y, -logits, logits)).mean()),
                                 rel_tol=1e-6, abs_tol=1e-7), "BCE independent recomputation failed")
        winner = min(f["epochs"], key=lambda x: x["dev_bce"])
        require(tr["selected"][kind] == f["selected_epoch"] == winner["epoch"], "Epoch was not selected by minimum dev BCE")
        prob = np.exp(-np.logaddexp(0, -np.array(winner["logits"])))
        require(np.allclose(prob, [r[f"p_{kind}"] for r in evidence], rtol=0, atol=1e-7), f"{kind} dev probabilities differ from the selected epoch")
        for observed, sealed in zip(evidence, dev, strict=True):
            require(observed["qid"] == sealed["qid"] and observed[label] == sealed[label], f"{kind} calibration data out of order")
    for observed, r in zip(ev["dev"], dev_m, strict=True):
        require(observed["gold"] == r["gold"] and observed["mem_bucket"] == r["mem_bucket"] and
                observed["available"] == bool(r["label"] or r["mem_label"]) and observed["empty"] == (r["note"] == "无"),
                "Paired calibration evidence misaligned with sealed dev cases")
    tau = R.read(L.loop_paths(root)[1])
    inferred, evidence = recompute_tau(ev["dev_note"], ev["dev"], prior)
    require(tau == tr["thresholds"] and set(inferred) == set(tau) and all(
            math.isclose(inferred[k], tau[k], abs_tol=1e-12, rel_tol=0) for k in tau), "Dev-only thresholds differ")
    require(evidence == ev["calibration"], "Calibration grids, utility, or entropy quantile differ")
    for split, nonzero in ev["nonzero"].items():
        require(nonzero == p["counts"]["mem"][split] | {"mem_zero": 0}, "At least one real negative encoded as zero")
    return tau, prior


def no_hidden_reads(out, root, *, hot=True):
    targets = {"interaction_trace.json", "private/simulator.json", "private/interaction_truth.json", "private/derived.json"}
    if hot:
        targets.add("hot_ref.json")
    require({str(root / k) for k in targets} <= set(out["blocked"]), "Blind guard critical self-tests are missing")


def check_row(row, tau, prior, actions=None, *, static=False):
    require(math.isfinite(row["h_note"]) and row["h_note"] >= 0 and 0 <= row["p_note"] <= 1 and 0 <= row["p_old"] <= 1,
            "Invalid note features")
    if "p_mem" in row:
        require(math.isfinite(row["h_mem"]) and row["h_mem"] >= 0 and 0 <= row["p_mem"] <= 1 and
                row["slot_norm"] >= 0 and math.isfinite(row["slot_norm"]) and row["mem_answer"]["ids"], "Invalid mem features")
    require(bool(row["note_answer"]["ids"]), "Missing greedy output")
    if actions is None:
        return
    expected = {p: compute_action(p, row, tau, prior) for p in L.POLICIES}
    if static:
        expected.update(safety_only_05b=compute_action(L.POLICIES[1], row, tau, prior, True),
                        safety_only_sym=compute_action(L.POLICIES[2], row, tau, prior, True),
                        note_only="ANSWER_NOTE", memkv_only="ANSWER_MEMKV",
                        **{"05b_router": "ANSWER_NOTE" if row["p_old"] >= prior["tau_router"] else "ANSWER_MEMKV",
                           "05b_entropy": "ANSWER_NOTE" if row["h_note"] <= prior["tau_H"] else "ANSWER_MEMKV"})
    else:
        require(("p_mem" in row) == any(a != "ANSWER_NOTE" for a in expected.values()), "Conditional mem access was bypassed")
    require(expected == actions, "Incorrect policy decision")


def simulator_valid(text, ticket):
    norm = "".join(text.split()).casefold()
    key = ticket["target"]
    intent = set(L.USAGE[key[1]]) | {key[1]}
    if key[0] not in norm or not any(w in norm for w in intent) or "便签" in norm or "规则" in norm:
        return False
    if not re.search(r"[?？吗呢]|什么|哪|是否|怎么|请问|请.{0,4}(?:说明|告诉)", norm):
        return False
    for person, topic in ticket["off_targets"]:
        if person != key[0] and person in norm or any(w in norm for w in (set(L.USAGE[topic]) | {topic}) - intent):
            return False
    if key[1] == "反馈":
        return not bool(re.search(r"采信|(?:应该|需要|要不要|直接|先去)核实", norm))
    return not any(len(ticket[k]) > 1 and ticket[k].casefold() in norm for k in ("gold", "donor"))


def expected_speech(ask, ticket):
    passed = simulator_valid(ask, ticket)
    return {"valid": passed, "own": L.spoken(ticket["target"], ticket["gold"]) if passed else L.REFUSAL,
            "donor": L.spoken(ticket["target"], ticket["donor"]) if passed else L.REFUSAL}


def check_writer(note, original, tok, c, eos):
    ids = note["ids"]
    require(bool(ids) and V.fits(note["text"]), "Unsafe note write")
    noop = ids[0] == V.keep_id(tok, c)
    raw = "" if noop else V.decoded(tok, ids, c)
    b, n, _ = V.decoded_size(original, tok.tk, c["tiny"])
    expected = V.safe_note(tok, c, dict(text=original, bytes=b, tokens=n), raw, ids, eos, noop)
    require(note == expected | {"ids": ids, "raw": raw}, "Persisted writer output disagrees with V4 token clipping")


def verify_workers(root, p, src, qs, queue, tickets, tr, static, interaction, cold, tau, prior):
    for worker in (static, interaction, cold):
        no_hidden_reads(worker, root)
        require(worker["frozen"] == tr["frozen"], "Worker's frozen fingerprints differ")
        L.verify_paths({Path(k): v for k, v in worker["inputs"].items()})
    require(len({tr["pid"], static["pid"], interaction["pid"], cold["pid"], interaction["simulator_pid"]}) == 5,
            "Producers or isolated simulator share a PID")
    require(set(static["rows"]) == {"primary", "transfer"}, "Missing static writer")
    statics = [*(src / n for n in D.PUBLIC), *L.cold_state_paths(root, p),
               *(D.note_path(root, p, writer, bank) for writer in ("primary", "transfer") for bank in L.BANKS)]
    expected = L.runtime_pins(root, p, tr, statics)
    require(static["inputs"] == {str(k): v for k, v in expected.items()}, "Static read consumed wrong artifacts")
    control = root / "cold_input/control_query.json"
    required = [L.queue_path(root), control, *L.cold_state_paths(root, p)]
    expected = L.runtime_pins(root, p, tr, [*required, L.writer_path(root, p)], derived=True) | L.budget_paths(p)
    require(interaction["inputs"] == {str(k): v for k, v in expected.items()}, "Writer read consumed wrong artifacts")
    manifest = read(root, "cold_input/writeback_manifest.json")
    paths = L.dynamic_paths(root)
    declared = [*paths, L.control_path(root)]
    require(set(manifest["sha256"]) == {x.relative_to(root).as_posix() for x in declared} and
            interaction["pid"] == manifest["pid"] == cold["producer"], "Disk handoff provenance differs")
    R.verify(root, manifest["sha256"] | {"hot_ref.json": interaction["hot_sha256"]})
    required = [root / "cold_input/verify_queue.json", control, *L.cold_state_paths(root, p)]
    expected = (L.runtime_pins(root, p, tr, required, derived=True) | L.budget_paths(p) |
                {root / k: v for k, v in manifest["sha256"].items()})
    require(cold["inputs"] == {str(k): v for k, v in expected.items()} and str(L.queue_path(root)) in cold["blocked"],
            "Cold read reached outside its whitelist")
    for writer, banks in static["rows"].items():
        require(set(banks) == set(L.BANKS), "Missing writer bank")
        for bank, rows in banks.items():
            notes = R.read(D.note_path(root, p, writer, bank))
            for q, r in zip(qs[bank], rows, strict=True):
                require(r["qid"] == q["qid"] and r["row"] == q["row"] and r["empty"] == (
                    not notes[q["row"]].strip() or notes[q["row"]] == "无"), "Static notes or qids differ")
                check_row(r, tau, prior, r["actions"], static=True)
    tok = R.U.Tok(R.AutoTokenizer.from_pretrained(p["model_dir"], local_files_only=True), R.torch.device("cpu"))
    gen = read(Path(p["model_dir"]), "generation_config.json").get("eos_token_id", tok.tk.eos_token_id)
    eos = {gen} if isinstance(gen, int) else set(gen)
    for probe in interaction["simulator_controls"]:
        require(probe["response"] == expected_speech(probe["ask"], tickets[-1]), "Simulator control failed independent replay")
    require([x["response"]["valid"] for x in interaction["simulator_controls"]] == [True, False, False],
            "Simulator did not exercise success, mismatch, and guessed answer")
    writer_controls = interaction["writer_controls"]
    require(set(writer_controls) == {"own", "donor", "refusal"}, "Missing controlled V4 writes")
    for probe in writer_controls.values():
        check_writer(probe, "无", tok, p["config"], eos)
    require(R.read(L.control_path(root)) == dict(iid=-1, no_writeback="无",
            writeback=writer_controls["own"]["text"], donor_writeback=writer_controls["donor"]["text"]),
            "Successful simulator response did not reach the guarded cold handoff")
    for policy in L.POLICIES:
        for v in L.VARIANTS:
            row = cold["control_cold"]["cases"][policy][v]["target"]
            check_row(row, tau, prior)
            require(row["action"] == compute_action(policy, row, tau, prior), "Controlled cold route differs")
    note_files = [R.read(path) for path in paths]
    for q, t, log, cached, *updated in zip(queue, tickets[:-1], interaction["rows"], cold["rows"], *note_files, strict=True):
        i = q["iid"]
        require(cached["iid"] == log["iid"] == t["iid"] == i, "Case output mismatch")
        pre = log["before"]
        check_row(pre, tau, prior, pre["actions"])
        require(pre["empty"] == (q["note"] == "无" or not q["note"].strip()), "Old note differs from the guarded read")
        requested = {pol for pol, a in pre["actions"].items() if a == "ASK_CLARIFY"}
        require(set(log["updates"]) == requested, "Writes occurred for a non-ASK policy")
        if requested:
            expect = re.sub(r"（\s*候选[：:][^）]*）|\(\s*候选[：:][^)]*\)", "",
                            re.sub(r"^\s*规则[：:].*?\n\s*(?:问题[：:]\s*)?", "", q["question"], flags=re.S)).strip()
            require(log["prompt"] == expect and bool(log["ask"]["ids"]) and
                    log["exchange"] == expected_speech(log["ask"]["text"], t), "Prompt or simulator response differs")
        else:
            require(log["prompt"] is log["ask"] is log["exchange"] is None, "Non-ASK got a hidden user response")
        for policy, frozen in zip(L.POLICIES, updated, strict=True):
            require(frozen["iid"] == i and frozen["no_writeback"] == q["note"], "Unchanged control was modified")
            if policy in requested:
                for lane, v in (("own", "writeback"), ("donor", "donor_writeback")):
                    w = log["updates"][policy][lane]
                    check_writer(w, q["note"], tok, p["config"], eos)
                    require(frozen[v] == w["text"], "What was written differs from the cold disk handoff")
            else:
                require(all(frozen[v] == q["note"] for v in L.VARIANTS), "Non-ASK persisted a modified note")
            for v in L.VARIANTS:
                available = cached["cases"][policy][v]
                roles = {"target", "bystander"} if q["bystander"] else {"target"}
                require(set(available) == roles, "Missing bystander evaluation")
                for signals in available.values():
                    check_row(signals, tau, prior)
                    require(signals["empty"] == (frozen[v] == "无" or not frozen[v].strip()) and
                            signals["action"] == compute_action(policy, signals, tau, prior), "Cold route is inconsistent")


def reconstruct_static(out, meta):
    records = []
    for bank, rows in out.items():
        for r, key in zip(rows, meta[bank], strict=True):
            values = {}
            for name, action in r["actions"].items():
                correct = em(prediction(r, action), key["gold"])
                ran = int(action != "ASK_CLARIFY")
                values.update({name+"/em": [correct, 1], name+"/coverage": [ran, 1],
                               name+"/selective": [correct, ran], name+"/revert": [int(action == "REVERT_NOTE"), 1]})
            stratum = [key["task"], key["split"], key["parent_shape"]] if bank == B.A else [key["shape"]]
            records.append(dict(bank=bank, qid=key["qid"], cluster=key["row"]//2, stratum=stratum, values=values))
    return records


def reconstruct_dynamic(truth, inter, cold):
    records = []
    for expected, trace, pred in zip(truth, inter, cold, strict=True):
        before = trace["before"]
        missing = expected["missing"]
        queried_entropy = before.get("h_mem")
        note_entropy = [] if before["empty"] else [before["h_note"]]
        if queried_entropy is not None:
            note_entropy.append(queried_entropy)
        risk = {"min_entropy": min(note_entropy)}
        for name, sig in (("symmetric", "p_note"), ("frozen_05b", "p_old")):
            pn = 0 if before["empty"] else before[sig]
            pm = before.get("p_mem", 0)
            risk[name] = 1 - (pm if pm > pn else pn)
        values = {}
        for p in L.POLICIES:
            def add(metric, success, eligible=True):
                values[p+"/"+metric] = [int(bool(success) and eligible), int(eligible)]

            route = before["actions"][p]
            requested = route == "ASK_CLARIFY"
            confirmed = requested and trace["exchange"]["valid"]
            add("tar", requested, missing)
            add("far", requested, not missing)
            add("selective", em(prediction(before, route), expected["gold"]), not requested)
            add("coverage", not requested)
            add("targeted", confirmed, requested)
            add("targeted_missing", confirmed, missing)
            add("revert", route == "REVERT_NOTE")
            add("accepted_noop", bool(confirmed and trace["updates"][p]["own"]["noop_skip"]), confirmed)
            d = pred["cases"][p]
            for view in ("note", "dual"):
                def find(v, role):
                    row = d[v][role]
                    return row["note_answer"] if view == "note" else prediction(row, row["action"])

                for v in L.VARIANTS:
                    name = f"{v}_{view}"
                    target = find(v, "target")
                    add(name+"_recovery", em(target, expected["gold"]), missing)
                    add(name+"_targeted_recovery", em(target, expected["gold"]), missing and confirmed)
                    add(name+"_donor", em(target, expected["donor_gold"]), missing and confirmed)
                    gold = expected["bystander_gold"]
                    if gold is not None:
                        new = em(find(v, "bystander"), gold)
                        old = em(find("no_writeback", "bystander"), gold)
                        add(name+"_bystander", new)
                        add(name+"_retention", new, bool(old))
        records.append(dict(bank=expected["bank"], iid=expected["iid"], cluster=expected["cluster"],
                            stratum=[expected["shape"]], scene=expected["scene"], rescue=expected["expected_mem_rescue"],
                            missing=missing, risk=risk, values=values))
    return records


def check_stats(rows, observed, dynamic):
    partitions = defaultdict(list)
    for row in rows:
        names = ["all", row["bank"]]
        if dynamic:
            names += [row["scene"], row["bank"] + "/" + row["scene"]]
            if row["scene"] == "available_control":
                names += [row["bank"] + ("/verified_rescue" if row["rescue"] else "/other_available")]
        for k in names:
            partitions[k].append(row)
    require(set(observed) == set(partitions), "Metric groups differ")
    for name, leaves in partitions.items():
        values = observed[name]["values"]
        require(observed[name]["n"] == len(leaves) and set(values) == set().union(*(r["values"] for r in leaves)),
                "Metric keys or denominators differ")
        options = sorted(values)
        blocks = defaultdict(lambda: defaultdict(list))
        for row in leaves:
            blocks[(row["bank"], *row["stratum"])][row["cluster"]].append(row)
        limits = L.BOOT["draws"]
        rng = np.random.default_rng(L.BOOT["seed"])
        replay = np.zeros((limits, len(options)*2), dtype=np.int32)
        total = np.zeros(len(options)*2, dtype=np.int32)
        for layer in sorted(blocks):
            # Reuse multiplicities for every method so the contrast is paired.
            hist = []
            for ix in sorted(blocks[layer]):
                cols = [[r["values"].get(k, (0, 0)) for k in options] for r in blocks[layer][ix]]
                hist.append(np.asarray(cols, dtype=np.int32).sum(axis=0).flatten())
            vectors = np.stack(hist).astype(np.int32)
            total += vectors.sum(0)
            m = len(vectors)
            picks = rng.integers(m, size=(limits, m), dtype=np.int32)
            frequencies = np.zeros((limits, m), dtype=np.int32)
            np.add.at(frequencies, (np.arange(limits)[:, None], picks), 1)
            replay += frequencies @ vectors
        scores = np.full((limits, len(options)), np.nan)
        for i, key in enumerate(options):
            numerator, denominator = map(int, total[i*2:i*2+2])
            a, b = replay[:, 2*i], replay[:, 2*i+1]
            scores[:, i] = np.divide(a, b, where=b != 0, out=np.full(limits, np.nan))
            finite = scores[np.isfinite(scores[:, i]), i]
            interval = np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else None
            record = values[key]
            require(record["hits"] == numerator and record["n"] == denominator and
                    record["rate"] == (numerator/denominator if denominator else None) and
                    intervals_equal(record["ci95"], interval), f"Independent metric differs: {name}/{key}")
        target = {a+" - "+b: (a, b) for a, b in L.contrast_names(dynamic) if a in values and b in values}
        require(set(target) == set(observed[name]["contrasts"]), "Paired contrast keys differ")
        for k, (a, b) in target.items():
            vals = scores[:, options.index(a)] - scores[:, options.index(b)]
            vals = vals[np.isfinite(vals)]
            interval = np.percentile(vals, [2.5, 97.5]).tolist() if len(vals) else None
            ra, rb = values[a]["rate"], values[b]["rate"]
            got = observed[name]["contrasts"][k]
            require(got["delta"] == (ra-rb if ra is not None and rb is not None else None) and
                    intervals_equal(got["ci95"], interval), f"Paired interval differs: {name}/{k}")
        if dynamic:
            for key in ("min_entropy", "symmetric", "frozen_05b"):
                sample = [dict(label=r["missing"], scores=r["risk"]) for r in leaves]
                ref = roc_independent(sample, key)
                seen = observed[name]["abstention"][key]
                require(all(seen[k] == val if val is None else math.isclose(seen[k], val, abs_tol=1e-13)
                            for k, val in ref.items()), "AUROC/FPR@95TPR differs")


def intervals_equal(a, b):
    return a is b if a is None or b is None else np.allclose(a, b, atol=1e-13, rtol=0)


def hot_independent(hot, frozen, tol):
    def leaves(obj):
        if isinstance(obj, dict):
            for k, v in sorted(obj.items()):
                yield k
                yield from leaves(v)
        else:
            yield obj

    all_errors = []
    for a, b in zip(hot, frozen, strict=True):
        diffs = [abs(x-y) if type(x) is type(y) is float else 0. if x == y else math.inf
                 for x, y in zip(leaves(a), leaves(b), strict=True)]
        all_errors.append(max(diffs))
    require(max(all_errors) <= tol, "Token, action, or score changed after cold restore")
    return dict(n=len(hot), matched=len(hot), max_abs_score_diff=max(all_errors))


def main():
    R.libraries()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    p = read(root, "protocol.json")
    src, qs, meta, queue, truth, tickets = verify_prepare(root, p)
    n = sum(map(len, qs.values()))
    if args.prepare_only:
        print(f"PREPARE_AUDIT_OK: {n} sealed questions; 13 zero overlaps; {len(queue)} interaction cases; {p['scenarios']}")
        return
    tr, static, inter, cold, hot, cases, result = [read(root, f) for f in
        ("train_summary.json", "static.json", "interaction_trace.json", "cold_verify.json", "hot_ref.json", "case_scores.json", "result.json")]
    require(result["bootstrap"] == L.BOOT and set(result["sha256"]) ==
            {"static.json", "interaction_trace.json", "cold_verify.json", "hot_ref.json", "case_scores.json"}, "Result manifest incomplete")
    R.verify(root, result["sha256"])
    tau, prior = verify_train(root, p, tr)
    verify_workers(root, p, src, qs, queue, tickets, tr, static, inter, cold, tau, prior)
    require(len(hot) == 64 and hot_independent(hot, cold["rows"][:64], p["score_tol"]) == result["hot_cold"], "Hot/cold parity differs")
    require(hot_independent([inter["control_hot"]], [cold["control_cold"]], p["score_tol"]) ==
            result["control_hot_cold"], "Controlled accepted write changed across the cold boundary")
    for writer, banks in static["rows"].items():
        rows = reconstruct_static(banks, meta)
        require(rows == cases["static"][writer], "Static case scores differ")
        check_stats(rows, result["static"][writer], False)
    dynamic = reconstruct_dynamic(truth, inter["rows"], cold["rows"])
    require(dynamic == cases["dynamic"], "Dynamic case scores differ")
    check_stats(dynamic, result["dynamic"], True)
    for writer, by_method in result["no_drop_check"].items():
        require(set(by_method) == {"safety_only_05b", "safety_only_sym"}, "Missing safety gate")
        for m, checks in by_method.items():
            expected = {"cap_4topic", "cap_6topic", "unseen_topics", "casual_open", U.B4} if writer == "primary" else {U.B4}
            require(set(checks) == expected and all(v == (
                result["static"][writer][b]["values"][m+"/em"]["rate"] >=
                result["static"][writer][b]["values"]["05b_router/em"]["rate"]) for b, v in checks.items()), "No-drop check differs")
    print(f"AUDIT_OK: {n} static queries x 2 writers; {len(queue)} interaction cases; 4 distinct producers + isolated simulator; "
          "64/64 hot/cold; 10,000 mirrored bootstrap draws; AUROC/FPR@95TPR/TAR/FAR recomputed.")


if __name__ == "__main__":
    main()
