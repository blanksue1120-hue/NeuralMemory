"""Independent read-only provenance, routing, and statistical audit for 1.7B-05b."""

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
from safetensors import safe_open

import dual_read_gate_05 as D


R, S, B, U, V = D.R, D.S, D.B, D.U, D.V
require = D.require


def splits(root, p, src, public):
    sets = {kind: R.read(root / f"private/{kind}_gate.json") for kind in ("train", "dev")}
    events = D.eval_inventory(src, public)
    names = {"train": set(S.POOLS["train"]) | set(U.OPEN_NAMES),
             "dev": set(U.DEV_A_NAMES) | set(U.DEV_NAMES) | set(V.DEV_COMPACT_NAMES)}
    tok = U.official_tokenizer()
    for kind, rows in sets.items():
        require(Counter(r["label"] for r in rows)[0] == len(rows) // 2, f"Unbalanced gate partition {kind}")
        empty_interfaces = set()
        for i, r in enumerate(rows):
            turns, note_turns = r["events"], r["note_events"]
            require(r["qid"] == i and all(e["name"] in names[kind] for e in turns + note_turns), "Unexpected gate name/index")
            target = tuple(r["key"])
            name, attr = target
            standard = r["task"] in {"habit", "trust"} or (
                r["bucket"] in {"open_compact_hit", "lru_miss"} and attr in S.TOPICS)
            official = S.query_for("trust" if attr == "反馈" else "habit", name, attr) if (
                attr == "反馈" or attr in S.TOPICS) else None
            require(standard == (r["question"] == official), "Wrong question interface for gate sample")
            full = {}
            for event in turns:
                B.update(full, None, (event["name"], event["attr"]), event["value"], event["kind"])
            gold = full[target][0]
            if target[1] == "反馈":
                gold = {"准确": "采信", "不实": "核实"}[gold]
            require(r["gold"] == gold, "Training gold is inconsistent with source events")
            state, touched, note = {}, {}, "无"
            for tick, e in enumerate(note_turns):
                before = state.copy()
                V.observe(state, touched, e, tick)
                if state != before:
                    note, _, keys = V.canonical_compact(state, tok, touched, details=True)
                    state, touched = {k: state[k] for k in keys}, {k: touched[k] for k in keys}
            require(r["label"] == int(target in state) and note == r["note"] and V.fits(note) and
                    (target not in state or state[target][0] == full[target][0]), "Coverage / budget mismatch")
            if r["bucket"] == "lru_miss":
                require(note_turns == turns and target not in state and len(full) >= 4 and len(state) >= 2 and
                        attr in S.TOPICS, "LRU miss is not a full-versus-retained counterfactual on a standard topic")
            if r["bucket"] == "empty":
                require(note == "无" and not note_turns, "Empty-note control contains evidence")
                empty_interfaces.add(standard)
        require(empty_interfaces == {True, False}, f"Both question interfaces are required in {kind} empty notes")
    require(p["counts"] == D.gate_counts(sets), "Gate distribution differs")
    require(p["leakage"] == D.inventory(sets, events, public), "Leakage evidence differs")
    require(len(p["leakage"]["pairwise"]) == 13, "Incomplete split coverage")
    return sets, events


def check_mirrors(meta, public):
    for bank, rows in meta.items():
        keyed = {(r["row"], r["role"]): r for r in rows}
        require(len(keyed) == len(public[bank]) == len(rows), "Missing mirror rows")
        for r in rows:
            other = keyed[r["row"] ^ 1, r["role"]]
            require(r["gold"] == other["donor_gold"] and r["gold"] != other["gold"] and
                    public[bank][r["qid"]]["question"] == public[bank][other["qid"]]["question"],
                    f"Mirror identity differs in {bank}/{r['qid']}")


def prepare_audit(root, p):
    require(p["experiment"] == D.EXPERIMENT and p["bootstrap"] == D.BOOTSTRAP and
            p["gates"] == dict(score_tol=1e-4, neutral_logits_max_abs=0.0, hot_cases=64, max_gate_parameters=1_000_000),
            "Protocol identity/threshold specification differs")
    R.verify(root, R.read(root / "inputs.json"))
    require(D.script_hashes() == p["scripts"], "Source tool digest mismatch")
    model = Path(p["model_dir"])
    require(R.model_manifest(model) == p["model_files"] and R.digest(model / "SHA256SUMS.txt") == p["model_manifest_sha256"],
            "Frozen model disk manifest differs")
    if not p["config"]["tiny"]:
        require(p["sources"] == D.verify_sources() and p["revision"] == R.REVISION and
                p["memkv"]["hashes"] == B.PIN, "Official frozen source pins differ")
        print("SEALED_EVAL_02_MATCH SEALED_LEGACY_03_MATCH SEALED_B4_03B_MATCH", flush=True)
    else:
        require(not p["sources"] and p["memkv"]["mock"], "Micro model must exercise its own saved memkv states")
    src = D.path_for(root, p, "primary")
    questions = D.public_data(src)
    require(p["bank_queries"] == {k: len(v) for k, v in questions.items()}, "Wrong public query counts")
    meta = {k: v for k, v in B.case_metadata(src).items() if k in D.BANKS}
    check_mirrors(meta, questions)
    for name in D.OUTPUTS:
        pins = D.locked_hashes(root, p, name)
        for path, digest in pins.items():
            require(path.is_file() and digest == R.digest(path), f"Locked input differs: {path}")
        for bank, qs in questions.items():
            notes = R.read(D.note_path(root, p, name, bank))
            require(max(q["row"] for q in qs) + 1 == len(notes) and all(isinstance(n, str) and V.fits(n) for n in notes),
                    "Writer input size/content mismatch")
            with safe_open(B.state_file(src, bank), framework="pt") as f:
                layers = f.keys()
                require(len(layers) == 6 and all(f.get_slice(k).get_dtype() == "BF16" and
                        f.get_slice(k).get_shape()[0] == len(notes) for k in layers), "Wrong pinned state geometry")
    _, events = splits(root, p, src, questions)
    plan = R.read(root / "cold_input/probe_plan.json")
    require(plan == D.probe_plan(questions, meta, events, p["config"]["probe_pairs"]), "Abstention intervention was changed")
    assert_cascade_short_circuit()
    return src, questions, meta, plan


def assert_cascade_short_circuit():
    calls = []

    def mem_entropy(value):
        calls.append(value)
        return value

    require(D.entropy_cascade(.5, .5, lambda: mem_entropy(.1)) == "note_only" and not calls,
            "Cascade queried memkv at the threshold")
    require(D.entropy_cascade(.6, .5, lambda: mem_entropy(.4)) == "memkv_only" and
            D.entropy_cascade(.6, .5, lambda: mem_entropy(.6)) == "note_only" and
            D.entropy_cascade(.6, .5, lambda: mem_entropy(.7)) == "note_only" and calls == [.4, .6, .7],
            "Cascade did not request memkv or compare entropies strictly")


def route_audit(row, tau):
    h, m, yn, hidden, router = (row[k] for k in ("h_note", "h_mem", "yn", "p_hidden", "p_hit"))
    require(all(math.isfinite(x) for x in (h, m, yn, hidden, router)) and
            h >= 0 and m >= 0 and 0 <= hidden <= 1 and 0 <= router <= 1, "Invalid gate signals")
    tests = (yn > tau["tau_zs"], yn > 0, h <= tau["tau_H"], h-m <= tau["tau_ent_diff"], h <= tau["tau_H"] or m >= h,
             hidden >= tau["tau_hidden"], router >= tau["tau_router"])
    expected = {k: ("note_only" if yes else "memkv_only") for k, yes in zip(D.ROUTES[:-1], tests, strict=True)}
    expected[D.ROUTES[-1]] = ("hybrid_naive" if h > tau["tau_hyb"] else "note_only") if tests[-1] else "memkv_only"
    require(row["routes"] == expected, "Route disagrees with threshold")
    require(len(row["controls"]) == 6 and all(len(layer) == 2 and 0 <= layer[0] <= 2 and -6 <= layer[1] <= 6
                                              for layer in row["controls"]), "Invalid volume controls")
    require(set(row["preds"]) == set(D.TRACKS) | {"donor_note", "memory_zero", "gate_continuous_scale"},
            "Blind prediction set differs")
    require(all(v["ids"] and all(type(x) is int and x >= 0 for x in v["ids"]) and isinstance(v["text"], str)
                for v in row["preds"].values()), "Invalid greedy predictions")


def train_audit(root, p, training):
    require(training["calibration_split"] == "dev" and training["calibration_sha256"] ==
            R.digest(root / "private/dev_gate.json"), "Calibration split unbound")
    R.verify(root, training["cold_inputs"] | {"hot_ref.json": training["hot_sha256"],
                                             "private/dev_scores.json": training["dev_scores_sha256"],
                                             "private/gate_epoch_evidence.json": training["epoch_evidence_sha256"],
                                             "private/lru_memkv_recovery.json": training["lru_recovery_sha256"]})
    require(training["base_before"] == training["base_after"] and training["memkv_before"] == training["memkv_after"],
            "Frozen parameter digest changed")
    require(p["config"]["tiny"] or training["base_after"] == D.FROZEN_OFFICIAL, "Unexpected official base parameters")
    branches = training["volume"]["peak_abs_output_bias_gradient_by_branch"]
    require(training["state_dtype"] == "bfloat16" and training["neutral_logits_max_abs"] == 0.0 and
            set(branches) == {"hidden", "uncert"} and all(len(v) == 2 and all(g > 0 and math.isfinite(g) for g in v)
                                                          for v in branches.values()) and
            training["volume"]["peak_abs_output_bias_gradient"] == [max(a, b) for a, b in zip(
                branches["hidden"], branches["uncert"], strict=True)], "Volume gate neutrality / answer gradient check failed")
    hc = R.read(Path(p["model_dir"]) / "config.json")["hidden_size"]
    expected = {}
    for name, outputs in (("hidden", 1), ("router", 1), ("volume", 12)):
        prefix = name if name == "hidden" else name + ".hidden"
        for key, shape in {"0.weight": (hc,), "0.bias": (hc,), "1.weight": (128, hc), "1.bias": (128,),
                           "4.weight": (outputs, 128), "4.bias": (outputs,)}.items():
            expected[f"{prefix}.{key}"] = shape
        if name != "hidden":
            expected.update({f"{name}.uncert.{key}": shape for key, shape in
                             {"0.weight": (32, 4), "0.bias": (32,),
                              "2.weight": (outputs, 32), "2.bias": (outputs,)}.items()})
    with safe_open(root / "cold_input/gates.safetensors", framework="pt") as handle:
        require(set(handle.keys()) == set(expected), "Checkpoint contains tensors outside the gates")
        sizes = Counter()
        for key, shape in expected.items():
            t = handle.get_slice(key)
            require(tuple(t.get_shape()) == shape and t.get_dtype() == "F32", "Unexpected parameter tensor")
            sizes[key.split(".")[0]] += math.prod(shape)
    require(dict(sizes) == training["parameters"] and sum(sizes.values()) < p["gates"]["max_gate_parameters"] and
            max(sizes.values()) < 300_000, "Gate parameters exceed budget")
    tau = R.read(root / "cold_input/thresholds.json")
    require(set(tau) == set(D.TAU) and all(math.isfinite(v) for v in tau.values()) and tau == training["thresholds"],
            "Unsealed thresholds supplied")
    scores = R.read(root / "private/dev_scores.json")
    dev = R.read(root / "private/dev_gate.json")
    require([x["label"] for x in scores] == [x["label"] for x in dev], "Calibration scores do not align with dev_gate")
    check_epoch_selection(training, R.read(root / "private/gate_epoch_evidence.json"), dev, scores, p, tau)
    recovery = R.read(root / "private/lru_memkv_recovery.json")
    require(set(recovery) == {"train", "dev"}, "LRU memkv recovery lacks a split")
    for kind, predicted in recovery.items():
        expected = {r["qid"]: r["gold"] for r in R.read(root / f"private/{kind}_gate.json") if r["bucket"] == "lru_miss"}
        require(list(expected) == [r["qid"] for r in predicted] and all(r["ids"] for r in predicted),
                "LRU recovery query coverage differs")
        hits = sum(S.normalize(r["text"]) == expected[r["qid"]] for r in predicted)
        require(training["lru_recovery"][kind] == {"n": len(expected), "exact": hits}, "LRU retrieval scores differ")
    columns = {"tau_zs": ("yn", True, 0.0), "tau_H": ("h_note", False, 0.0),
               "tau_ent_diff": ("disagreement", False, 0.0), "tau_hidden": ("p_hidden", True, .5),
               "tau_router": ("p_hit", True, .5), "tau_hyb": ("h_note", True, 0.0)}
    for key, (feature, maximize, neutral) in columns.items():
        values = [r[feature] if feature != "disagreement" else r["h_note"]-r["h_mem"] for r in scores]
        distinct = sorted(set(values))
        possibilities = {distinct[0]-1, distinct[-1]+1, neutral}
        possibilities.update(a+(b-a)/2 for a, b in zip(distinct, distinct[1:]))

        def criterion(cut):
            correct = coverage = 0
            for row, value in zip(scores, values, strict=True):
                if key == "tau_hyb":
                    route = ("memkv_only" if row["p_hit"] < tau["tau_router"] else
                             "hybrid_naive" if value > cut else "note_only")
                else:
                    note = value >= cut if key in {"tau_hidden", "tau_router"} else value > cut if maximize else value <= cut
                    route = "note_only" if note else "memkv_only"
                    coverage += note == row["label"]
                correct += row["correct"][route]
            return correct, coverage, -abs(cut-neutral), -cut

        require(tau[key] == max(possibilities, key=criterion), f"{key}: threshold does not match development-only fitting")
    return tau


def check_epoch_selection(training, evidence, dev, scores, p, tau):
    labels = np.array([r["label"] for r in dev], dtype=np.bool_)
    require(set(evidence["router"]) == {"hidden", "router"}, "Missing router epoch evidence")
    for name, cut, field in (("hidden", "tau_hidden", "p_hidden"), ("router", "tau_router", "p_hit")):
        saved = training["router"][name]
        epochs = evidence["router"][name]
        require(len(epochs) == len(saved["curve"]) == p["config"]["router_epochs"], "Wrong router epoch count")
        for i, (logged, observed) in enumerate(zip(saved["curve"], epochs, strict=True), 1):
            logits = np.asarray(observed["logits"], dtype=float)
            require(observed["epoch"] == logged["epoch"] == i and logits.shape == labels.shape and
                    np.isfinite(logits).all(), "Invalid development logits")
            ce = np.logaddexp(0, np.where(labels, -logits, logits)).mean()
            require(math.isclose(ce, logged["dev_bce"], abs_tol=1e-7, rel_tol=1e-6), "Development BCE differs")
        selected = min(saved["curve"], key=lambda r: r["dev_bce"])["epoch"]
        require(saved["selected_epoch"] == selected and saved["threshold"] == tau[cut], "Router epoch or cutoff differs")
        logits = np.asarray(epochs[selected-1]["logits"], dtype=float)
        probs = np.exp(-np.logaddexp(0, -logits))
        require(np.allclose(probs, [r[field] for r in scores], atol=1e-7, rtol=0),
                "Calibration probabilities are not from the minimum-BCE epoch")
    volume = training["volume"]
    require(len(volume["curve"]) == len(evidence["volume"]) == p["config"]["volume_epochs"],
            "Wrong volume epoch count")
    for i, (logged, observed) in enumerate(zip(volume["curve"], evidence["volume"], strict=True), 1):
        cases = observed["cases"]
        require(observed["epoch"] == logged["epoch"] == i and
                [r["qid"] for r in cases] == [r["qid"] for r in dev] and
                all(math.isfinite(r["ce"]) and r["ce"] >= 0 for r in cases), "Invalid volume development cases")
        ce = math.fsum(r["ce"] for r in cases) / len(dev)
        hits = sum(S.normalize(r["text"]) == q["gold"] for r, q in zip(cases, dev, strict=True))
        require(logged["dev_ce"] == ce and logged["dev_accuracy"] == hits / len(dev), "Volume development metrics differ")
    selected = max(volume["curve"], key=lambda r: (r["dev_accuracy"], -r["dev_ce"]))["epoch"]
    require(volume["selected_epoch"] == selected, "Volume epoch failed development-only selection")


def blind_audit(root, p, name, out, training, tau, queries, plan):
    require(out["writer"] == name and out["private_open_blocked"] and len(out["guard_selftest"]) == 6 and
            all(any(str(D.source_paths(k) / "private/truth.json") == path for path in out["guard_selftest"])
                for k in D.SOURCE_PINS) and out["thresholds"] == tau and
            out["base_sha256"] == training["base_after"] and out["memkv_sha256"] == training["memkv_after"],
            "Cold guard, thresholds, or frozen weight fingerprint differs")
    expected = {str(k): v for k, v in D.locked_hashes(root, p, name).items()}
    expected.update({str(root / k): v for k, v in training["cold_inputs"].items()})
    require(out["inputs"] == expected and out["checkpoint_sha256"] == expected[str(root / "cold_input/gates.safetensors")] and
            out["calibration_sha256"] == expected[str(root / "cold_input/thresholds.json")], "Cold input digests differ")
    require(set(out["banks"]) == set(D.BANKS), "Incomplete blind benchmark")
    for bank, rows in out["banks"].items():
        for row, q in zip(rows, queries[bank], strict=True):
            require(row["qid"] == q["qid"] and row["row"] == q["row"], "Wrong blind query order")
            route_audit(row, tau)
    require(set(out["abstain_probe"]) == (set(D.BANKS) if name == "primary" else set()), "Incorrect abstention scope")
    for bank, variants in out["abstain_probe"].items():
        expected_variants = set(D.ABSTAIN_VARIANTS if bank in D.OPEN_BANKS else D.ABSTAIN_VARIANTS[:2])
        require(set(variants) == expected_variants, "Missing abstention variants")
        for variant, rows in variants.items():
            require([r["qid"] for r in rows] == [r["qid"] for r in plan[bank]], "Intervention case indices differ")
            for row in rows:
                if variant == "paired_available":
                    original = out["banks"][bank][row["qid"]]
                    require(all(row[k] == original[k] for k in ("h_note", "h_mem", "p_hit")) and
                            row["mem_prediction"] is None, "Available baseline was changed")
                else:
                    require(bool(row["mem_prediction"]["ids"]), "Missing intervention state prediction")


def cases_independent(meta, blind, refs):
    results = {}
    for suite, rows in meta.items():
        results[suite] = []
        for q, row, ref in zip(rows, blind[suite], refs[suite], strict=True):
            predicted = {key: S.normalize(val["text"]) for key, val in row["preds"].items()}
            predicted.update({key: predicted[method] for key, method in row["routes"].items()})
            predicted["base_in_context"] = S.normalize(ref["text"])
            em = {key: answer == q["gold"] for key, answer in predicted.items()}
            em["oracle_union"] = any(em[t] for t in ("note_only", "memkv_only"))
            results[suite].append(q | {"answers": predicted, "exact": em, "routes": row["routes"],
                                       "donor_adoption": predicted["donor_note"] == q["donor_gold"]})
    return results


def audit_bootstrap(cases, actual):
    members = defaultdict(list)
    for bank, rows in cases.items():
        for row in rows:
            groups = ["all"]
            if bank == B.A:
                task, split, shape = (row[k] for k in ("task", "split", "shape"))
                groups += [task, f"{task}/{shape}", f"{task}/{split}", f"{task}/{split}/{shape}"]
                if task == "trust":
                    groups += [f"trust/{row['polarity']}", f"trust/{split}/{row['polarity']}"]
                stratum = (bank, task, split, row["parent_shape"])
            elif bank in (B.C4, B.C6):
                groups += [f"topic_slot_{row['role']}"]
                stratum = (bank, row["shape"])
            else:
                groups += [row["shape"]]
                stratum = (bank, row["shape"])
            member = (stratum, row)
            for group in groups:
                members[bank + "/" + group].append(member)
            members["all/all"].append(member)
    require(set(actual) == set(members), "Bootstrap group set differs")
    methods = D.METHODS + ("donor_adoption",)
    count = D.BOOTSTRAP["draws"]
    for group, entries in members.items():
        part = defaultdict(lambda: defaultdict(dict))
        for key, row in entries:
            part[key][row["row"] // 2].setdefault(row["role"], []).append(
                [int(row["exact"][method]) for method in D.METHODS] + [int(row["donor_adoption"])])
        rng = np.random.default_rng(D.BOOTSTRAP["seed"])
        accum = np.zeros((count, len(methods)*2), dtype=np.int32)
        total = np.zeros(len(methods)*2, dtype=np.int32)
        for key in sorted(part):
            clusters = []
            for pair in sorted(part[key]):
                mask = np.asarray(list(part[key][pair].values()), dtype=np.int64)
                require(mask.shape[1:] == (2, len(methods)), "Bootstrap mirror cluster geometry differs")
                clusters.append(np.concatenate((mask.sum(axis=(0, 1)), mask.prod(axis=1).sum(axis=0))))
            matrix = np.asarray(clusters, dtype=np.int32)
            total += matrix.sum(axis=0)
            weights = np.zeros((count, len(clusters)), dtype=np.int32)
            indices = rng.integers(len(clusters), size=weights.shape, dtype=np.int32)
            np.add.at(weights, (np.arange(count)[:, None], indices), 1)
            # Integer resampling weights independently reconstruct the cluster sums.
            accum += weights @ matrix
        n, pairs = len(entries), len(entries)//2
        expected = actual[group]
        require(expected["n"] == n and expected["mirror_pairs"] == pairs and set(expected["metrics"]) == set(methods),
                "Metric denominator or labels differ")
        for i, name in enumerate(methods):
            hits, both = int(total[i]), int(total[i+len(methods)])
            require(expected["metrics"][name] == dict(hits=hits, mirror_hits=both, accuracy=hits/n, mirror_accuracy=both/pairs),
                    f"Metric differs: {group}/{name}")
        for name in D.ROUTES:
            require(expected["route_counts"][name] == dict(Counter(r["routes"][name] for _, r in entries)), "Route counts differ")
        require(set(expected["contrasts"]) == {a + "-" + b for a, b in D.CONTRASTS}, "Contrast matrix differs")
        for a, b in D.CONTRASTS:
            i, j = methods.index(a), methods.index(b)
            aa, bb = [i, i + len(methods)], [j, j + len(methods)]
            diff = (total[aa] - total[bb]) / [n, pairs]
            ci = np.percentile((accum[:, aa] - accum[:, bb]) / [n, pairs], [2.5, 97.5], axis=0).T
            got = expected["contrasts"][f"{a}-{b}"]
            require(np.allclose(got["delta"], diff, atol=1e-13, rtol=0) and np.allclose(got["ci95"], ci, atol=1e-13, rtol=0),
                    f"Paired CI differs: {group}/{a}-{b}")


def roc_independent(rows, key):
    positive = np.array([r["scores"][key] for r in rows if r["label"]], dtype=float)
    negative = np.sort([r["scores"][key] for r in rows if not r["label"]])
    n, p = len(negative), len(positive)
    out = dict(n=n+p, positives=p, negatives=n, auroc=None, fpr_at_95_tpr=None)
    if n and p:
        left = np.searchsorted(negative, positive, side="left")
        right = np.searchsorted(negative, positive, side="right")
        cutoff = np.sort(positive)[p - math.ceil(.95*p)]
        out.update(auroc=float(((left+right)*.5).mean()/n),
                   fpr_at_95_tpr=float((n - np.searchsorted(negative, cutoff, side="left")) / n))
    return out


def audit_probe(primary, cases, expected_rows, result):
    rows = []
    for bank, variants in primary.items():
        correct_by_mirror = defaultdict(list)
        for prediction in variants.get("open_retained_state", []):
            row = cases[bank][prediction["qid"]]
            correct_by_mirror[row["row"]//2, row["role"]].append(S.normalize(prediction["mem_prediction"]["text"]) == row["gold"])
        for variant, preds in variants.items():
            for pred in preds:
                row = cases[bank][pred["qid"]]
                pair = correct_by_mirror.get((row["row"]//2, row["role"]), ())
                h, m, p = (pred[k] for k in ("h_note", "h_mem", "p_hit"))
                require(math.isfinite(h) and math.isfinite(m) and h >= 0 and m >= 0 and 0 <= p <= 1, "Invalid abstention inputs")
                rows.append(dict(bank=bank, qid=row["qid"], variant=variant, known_union=row["exact"]["oracle_union"],
                                 hard_mirror_both_wrong=list(pair) == [False, False], label=int(variant != "paired_available"),
                                 scores={"min_entropy": min(h, m), "missing_score": (1-p)*m+p*h, "note_missing": 1-p}))
    require(rows == expected_rows, "Abstention case scores differ")
    for suite in ("all", *D.BANKS):
        subset = [r for r in rows if suite in {"all", r["bank"]}]
        for name, recorded in result[suite].items():
            hard_scope = {r["bank"] for r in subset if r["variant"] == "open_retained_state"}
            if name == "pooled_intervention":
                selected = subset
            elif name == "erasure":
                selected = [r for r in subset if r["variant"] != "open_retained_state"]
            elif name == "erasure_grounded":
                selected = [r for r in subset if r["variant"] == "both_erased" or not r["label"] and r["known_union"]]
            elif name == "retained_open_proxy":
                selected = [r for r in subset if r["bank"] in hard_scope and r["variant"] != "both_erased"]
            else:
                require(name == "retained_open_mirror_failure", "Unexpected probe stratum")
                selected = [r for r in subset if r["bank"] in hard_scope and
                            (not r["label"] and r["known_union"] or
                             r["variant"] == "open_retained_state" and r["hard_mirror_both_wrong"])]
            for key in ("min_entropy", "missing_score", "note_missing"):
                calc = roc_independent(selected, key)
                require(all(recorded[key][k] == v if v is None else math.isclose(recorded[key][k], v, abs_tol=1e-13)
                            for k, v in calc.items()), f"ROC differs in {suite}/{name}/{key}")


def main():
    R.libraries()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    p = R.read(root / "protocol.json")
    src, queries, meta, plan = prepare_audit(root, p)
    n = sum(map(len, queries.values()))
    if args.prepare_only:
        print(f"PREPARE_AUDIT_OK: {n} queries; {len(p['leakage']['pairwise'])} gate/held-out split comparisons; "
              f"{p['counts']['train']['n']} train / {p['counts']['dev']['n']} dev")
        return
    result, cases = (R.read(root / name) for name in ("result.json", "case_scores.json"))
    require(result["bootstrap"] == D.BOOTSTRAP and set(result["sha256"]) ==
            {*D.OUTPUTS.values(), "hot_ref.json", "case_scores.json"}, "Incomplete scoring manifest")
    R.verify(root, result["sha256"])
    train = R.read(root / "train_summary.json")
    tau = train_audit(root, p, train)
    cold = {name: R.read(root / path) for name, path in D.OUTPUTS.items()}
    require(len({train["pid"], *(r["pid"] for r in cold.values())}) == 3, "Producer PIDs were reused")
    refs = {bank: R.read(B.output_file(src, B.TEXT, bank)) for bank in D.BANKS}
    for name, out in cold.items():
        blind_audit(root, p, name, out, train, tau, queries, plan)
        recomputed = cases_independent(meta, out["banks"], refs)
        require(recomputed == cases["cases"][name], f"Case scores differ for {name}")
        audit_bootstrap(recomputed, result["benchmark"][name])
    for group, primary in result["benchmark"]["primary"].items():
        transfer = result["benchmark"]["transfer"][group]["metrics"]
        require(result["transfer_delta"][group] == {m: transfer[m]["accuracy"] - r["accuracy"]
                                                  for m, r in primary["metrics"].items()}, "Transfer deltas differ")
    hot = R.read(root / "hot_ref.json")
    differences = []
    for a, b in zip(hot, cold["primary"]["banks"][B.A][:64], strict=True):
        require(a["qid"] == b["qid"] and a["row"] == b["row"] and a["routes"] == b["routes"] and
                {m: r["ids"] for m, r in a["preds"].items()} == {m: r["ids"] for m, r in b["preds"].items()},
                "Hot/cold route or token mismatch")
        left = [a[k] for k in ("p_hidden", "p_hit", "h_note", "h_mem", "yn")] + sum(a["controls"], [])
        right = [b[k] for k in ("p_hidden", "p_hit", "h_note", "h_mem", "yn")] + sum(b["controls"], [])
        differences.append(max(abs(x-y) for x, y in zip(left, right, strict=True)))
    require(len(hot) == 64 and max(differences) <= p["gates"]["score_tol"] and result["hot_cold"] ==
            dict(n=64, matched=64, max_abs_score_diff=max(differences)), "Hot/cold gate score parity differs")
    audit_probe(cold["primary"]["abstain_probe"], cases["cases"]["primary"], cases["abstain"], result["abstain_probe"])
    print(f"AUDIT_OK: {n} queries x 2 writers; 3 distinct PIDs; 64/64 hot/cold "
          f"(max score error {max(differences)}); 10,000 mirrored bootstrap draws per contrast; AUROC/FPR@95TPR verified.")


if __name__ == "__main__":
    main()
