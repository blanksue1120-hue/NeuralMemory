"""Independent read-only audit and local CPU contract tests for 4B-65."""

import argparse
import ast
from collections import Counter, defaultdict
import math
from pathlib import Path
import random
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

sys.dont_write_bytecode = True

import stage2_route2_65 as X

O, I, torch = X.O, X.I, X.torch
check, read, sha = X.check, X.read, X.sha


def static_operator():
    path = Path(O.__file__)
    tree = ast.parse(path.read_text("utf8"), filename=str(path))
    safe_imports = {"math", "torch", "torch.nn", "contextlib", "dataclasses", "memory_interface_64"}
    blocked = {
        "re", "regex", "findall", "search", "extract", "tokenizer", "vocab", "hadamard",
        "rating", "score", "weights_path", "json", "open", "read_text", "read_bytes", "exec", "eval",
        "getattr", "setattr", "__import__", "globals", "locals", "compile", "decode", "split",
        "load", "numpy", "from_pretrained", "case_id", "bank", "labels", "answer", "gold",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            check(all(a.name in safe_imports for a in node.names), "unapproved module import")
        if isinstance(node, ast.ImportFrom):
            check(node.level == 0 and node.module in safe_imports, "unapproved module import")
        if isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            check(name.casefold() not in blocked - {"eval"}, "non-tensor access in operator")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            check(node.func.id != "eval", "dynamic evaluation")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            check(node.value.isascii() and not re.search(r"(?i)hadamard|case_id|wordlist|4b-\d|\d\+|\\d",
                                                       node.value), "dataset literal in operator")
        check(not isinstance(node, (ast.BitXor, ast.Mod, ast.DictComp)), "unexpected symbolic operator")
    return sum(1 for _ in ast.walk(tree))


def same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= 1e-12
    return a == b


def balanced_design(exam, gold, oracles, schedule):
    answers = {r["id"]: r for r in exam["rows"]}
    counts = Counter()
    examined = set()
    for r in exam["rows"]:
        k, lab = r["id"], gold[r["id"]]
        twin = gold[lab["mirror"]]
        other = answers[lab["mirror"]]
        check(twin["mirror"] == k and other["q"] == r["q"] and other["world"] == r["twin"]
              and lab["cluster"] == twin["cluster"], "mirror identity")
        change = lab.get("contrast", False)
        check((lab["answer"] != twin["answer"]) == (r["bank"] != X.BANKS[2] or change),
              "counterfactual polarity")
        check(set(r) == {"id", "world", "twin", "q", "bank", "dim"}, "gold in blind row")
        controls = oracles[k]
        check(set(controls) == ({"oracle_single_reader", "oracle_full_state_reader"}
                                if r["bank"] in X.BANKS[:2] else {"oracle_single_reader"}),
              "oracle job scope")
        check(all(len(vals) == 2 and vals[0] != vals[1] for vals in controls.values()),
              "oracle treatment lacks symmetric control")
        evidence = exam["worlds"][r["world"]]
        if r["bank"] == X.BANKS[0]:
            counts[r["bank"]] += X.S.analytic_answer(r, evidence, lab | {"dim": r["dim"]}) == lab["answer"]
            continue
        kind = ("static", "partial", "combo", "drift")[X.BANKS.index(r["bank"]) - 1]
        design = X.make_pair("ood", r["dim"], kind, lab["seed"])
        fields = design["features"]
        levels = design["levels"]
        field_index = dict(zip(fields, range(len(fields)), strict=True))

        def parse_map(fragment):
            terms = {}
            for item in fragment.split("、"):
                name, value = item.split("为")
                index = field_index[name]
                check(index not in terms and value in levels[index], "conflicting rendered feature")
                terms[index] = 1 if value == levels[index][1] else -1
            return terms

        maps = [parse_map(x) for x in re.findall("采用「([^」]+)」", r["q"])]
        check(len(maps) == 2 and maps[0].keys() == maps[1].keys(), "malformed options")
        changed = [i for i in maps[0] if maps[0][i] != maps[1][i]]
        check(len(changed) == (3 if kind == "combo" else 1), "query shape")
        size = r["dim"]
        check(len(evidence) == (2 * size if kind == "drift" else size), "history length")
        parsed = [parse_map(re.search("试行「([^」]+)」", turn)[1]) for turn in evidence]
        ratings = [int(re.search("净评价为([+-][0-9]+)分。$", turn)[1]) for turn in evidence]
        for option in maps:
            for g in {j//8 for j in option}:
                check(tuple(option[j] for j in range(8*g, 8*g+8)) not in X.h8(),
                      "query profile appeared in training/demo history")
        contribution = [sum(rating * terms.get(j, 0) for rating, terms in zip(ratings[-size:], parsed[-size:]))
                        for j in range(size)]
        check(all(x in (-8, 8) for x in contribution), "analytic vector from rendered histories")
        margin = sum(contribution[j] * (maps[0][j] - maps[1][j]) for j in changed)
        check(abs(margin) == 16, "unbalanced composition or invalid comparison")
        counts[r["bank"]] += X.CHOICES[margin < 0] == lab["answer"]
        if r["world"] not in examined:
            examined.add(r["world"])
            check(any(list(terms) != sorted(terms) for terms in parsed), "feature order was not shuffled")
            for block in X.chunks(parsed, size):
                rows = defaultdict(list)
                for terms in block:
                    g = min(terms) // 8
                    check(len(terms) == 8 and all(i // 8 == g for i in terms), "invalid block partition")
                    rows[g].append(tuple(terms[i] for i in sorted(terms)))
                check(all(set(seq) == set(X.h8()) for seq in rows.values()), "Hadamard rows missing")
                check(any(tuple(seq) != X.h8() for seq in rows.values()), "row order was not shuffled")
                if size == 32:
                    order = [min(terms) // 8 for terms in block]
                    check(sum(a != b for a, b in zip(order, order[1:])) > 3, "groups not interleaved")
    check(counts == Counter(r["bank"] for r in exam["rows"]), "analytic score below 100%")
    if len(schedule["train"]) == 1200:
        check(Counter((d, kind) for d, kind, _ in schedule["train"]) ==
              {(8, "static"): 600, (32, "static"): 420, (8, "drift"): 180}, "training mixture")
    for split, plan in schedule.items():
        for dim, kind, seed in plan:
            pair = X.make_pair(split, dim, kind, seed)
            check(all(len(q["targets"]) == 1 for q in pair["trials"]), "composition leaked into fitting")
    return dict(counts)


def prepared(root):
    protocol = read(root / "protocol.json")
    check(protocol["scripts"] == X.scripts() and protocol["upstream"] == X.source_seals(),
          "upstream or script hash changed")
    check(protocol["base"] == X.BASE and protocol["state_bytes"] == 262144 and protocol["colab_cu"] == 0,
          "base/budget")
    e, g, controls, plan, workload, leak = X.material(protocol["smoke"])
    check(all(same(read(root / file), obj) for file, obj in
              ((X.PUB, e), (X.GOLD, g), (X.ORACLES, controls), (X.TRAIN, plan))),
          "data does not reproduce")
    check(protocol["leakage"] == leak and protocol["workload"] == workload and len(leak["files"]) >= 90,
          "historical scan changed or missing files")
    balanced_design(e, g, controls, plan)
    return protocol, e, g, plan


def audits_training(root, protocol, plan):
    counts = set()
    for phase, arm in zip(X.TRAIN_PHASES, X.ARMS, strict=True):
        file, report = X.FILES[phase]
        row = read(root / report)
        op = X.operator(arm, 2560)
        expected = {name: list(value.shape) for name, value in op.state_dict().items()}
        state = X.load_file(root / file)
        parameters = sum(a.numel() for a in state.values())
        counts.add(parameters)
        check(row["arm"] == arm and row["params"] == parameters and
              {k: list(t.shape) for k, t in state.items()} == expected and
              all(t.dtype == torch.bfloat16 and torch.isfinite(t).all().item() for t in state.values()),
              "sealed operator geometry")
        check(row["base_before"] == row["base_after"] == X.BASE and row["weight_sha"] == sha(root / file),
              "training base/selected hash")
        check(set(row["first_gradient_norms"]) == set(expected) and
              all(math.isfinite(v) and v > 0 for v in row["first_gradient_norms"].values()), "training gradients")
        trace = row["trace"]
        check([d for x in trace for d in x["descriptors"]] == plan["train"] and
              [x["step"] for x in trace] == list(range(1, len(trace)+1)), "arm training flow changed")
        check(all(x["loss"] >= 0 and math.isfinite(x["loss"]) and x["seconds"] > 0 and
                  all(ms > 0 for ms in x["capture_ms"] + x["backward_ms"]) for x in trace), "steps invalid")
        check(same(row["seconds_per_step"], sum(x["seconds"] for x in trace)/len(trace)), "step timing")
        metrics = []
        cadence = protocol["budgets"]["eval_every"]
        check([d["step"] for d in row["dev"]] == list(range(cadence, len(trace)+1, cadence)),
              "selection cadence")
        totals = Counter(("drift" if kind == "drift" else f"d{dim}") for dim, kind, _ in plan["dev"])
        for d in row["dev"]:
            check(set(d["groups"]) == set(totals) and all(
                v["n"] == 8 * totals[k] and 0 <= v["correct"] <= v["n"] and
                same(v["acc"], v["correct"]/v["n"]) for k, v in d["groups"].items()), "selection rows")
            macro = sum(v["correct"]/v["n"] for v in d["groups"].values())/len(totals)
            check(same(d["macro"], macro), "macro dev recalculation")
            metrics.append((macro, -d["step"]))
        check(row["selected_step"] == -max(metrics)[1], "selected wrong checkpoint")
    check(len(counts) == 1, "arms not parameter matched")
    return next(iter(counts))


def recompute_cases(exam, gold, predicted, legacy):
    hits_for = lambda prediction, answer: int(X.D.norm(prediction["text"]) == X.D.norm(answer))
    records = []
    check(set(predicted) == set(gold) == {r["id"] for r in exam["rows"]}, "prediction roster")
    for r in exam["rows"]:
        k, b = r["id"], r["bank"]
        g, pred = gold[k], predicted[k]
        hit = {"analytic_hadamard": 1}
        check(set(pred) == {*X.ARMS, "zero_mem", "oracle_single_reader"} |
              ({"oracle_full_state_reader"} if b in X.BANKS[:2] else set()) |
              ({"full_off"} if b in (X.BANKS[1], X.BANKS[4]) else set()), "method roster")
        for method, v in pred.items():
            if method in X.ARMS:
                check(set(v) == ({"own", "donor", "reset"} if b == X.BANKS[2] else {"own"}),
                      "intervention roster")
                hit[method] = hits_for(v["own"], g["answer"])
                if b == X.BANKS[2]:
                    hit[method + "/donor"] = hits_for(v["donor"], gold[g["mirror"]]["answer"])
                    hit[method + "/reset"] = hits_for(v["reset"], g["answer"])
                    a, c = (X.D.norm(v[name]["text"]) for name in ("own", "donor"))
                    hit[method + "/flip"] = int(a in X.CHOICES and c in X.CHOICES and a != c)
                    hit[method + "/joint"] = hit[method] * hit[method + "/donor"]
            else:
                y = v[g["oracle_index"]] if method.startswith("oracle_") else v
                hit[method] = hits_for(y, g["answer"])
        if b == X.BANKS[0]:
            for method in X.LEGACY:
                if method in legacy[k]["hits"]:
                    hit["63/" + method] = legacy[k]["hits"][method]
        records.append(dict(id=k, bank=b, dim=r["dim"], mirror=g["mirror"], cluster=g["cluster"],
                            contrast=g.get("contrast", False), gold=g["answer"], hits=hit))
    return records


def bootstrap(rows, first, second):
    # Rebuild whole paired clusters separately from the producer's reduction.
    data = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if first in row["hits"] and second in row["hits"]:
            strata = tuple(row["cluster"][:2])
            data[strata][row["cluster"][2]].append(row["hits"][first] - row["hits"][second])
    ordered = [[seq for _, seq in sorted(data[k].items())] for k in sorted(data)]
    if not ordered:
        return None
    reduced = [[(sum(seq), len(seq)) for seq in group] for group in ordered]
    totals = [item for group in reduced for item in group]
    rng, samples = random.Random(X.SEED), []
    for _ in range(10_000):
        numerator, denominator = 0, 0
        for group in reduced:
            for _ in range(len(group)):
                d, n = group[rng.randrange(len(group))]
                numerator += d
                denominator += n
        samples.append(numerator / denominator)
    samples.sort()
    size = sum(x[1] for x in totals)
    return dict(n=size, clusters=len(totals), delta=sum(x[0] for x in totals)/size,
                ci95=[samples[249], samples[9749]])


def metrics(cases, report):
    index = {r["id"]: r for r in cases}
    groups = {"ALL": cases, "T1+T2": [r for r in cases if r["bank"] in X.BANKS[:2]]}
    for row in cases:
        bank = row["bank"]
        keys = [bank, f"{bank}/d{row['dim']}"]
        if bank == X.BANKS[2]:
            keys.append(bank + ("/changed" if row["contrast"] else "/unchanged"))
        if bank == X.BANKS[4]:
            keys.append(bank + ("/flipped_dims" if row["contrast"] else "/kept_dims"))
        for g in keys:
            groups.setdefault(g, []).append(row)
    check(set(groups) == set(report["groups"]), "metric roster")
    preferences = [(X.ARMS[2], a) for a in X.ARMS[:2]]
    preferences += [(a, b) for a in X.ARMS for b in ("zero_mem", "full_off", *("63/"+k for k in X.LEGACY))]
    preferences += [(X.ARMS[2]+"/"+a, b+"/"+a) for a in ("donor", "reset", "flip", "joint") for b in X.ARMS[:2]]
    groups_result = {}
    for name, rows in groups.items():
        n = defaultdict(list)
        mirrors = defaultdict(list)
        for r in rows:
            for m, h in r["hits"].items():
                n[m].append(h)
                if r["id"] < r["mirror"] and m in index[r["mirror"]]["hits"]:
                    mirrors[m].append(h * index[r["mirror"]]["hits"][m])
        expected = {k: dict(n=len(v), correct=sum(v), acc=sum(v)/len(v),
                            mirror_n=len(mirrors[k]), mirror_correct=sum(mirrors[k])) for k, v in n.items()}
        contrasts = {f"{a} - {b}": value for a, b in preferences if a in n and b in n
                     if (value := bootstrap(rows, a, b)) is not None}
        groups_result[name] = dict(n=len(rows), methods=expected, paired=contrasts)
    check(same(groups_result, report["groups"]), "independent case metrics/Bootstrap mismatch")
    last = X.ARMS[2]

    def accuracy(group, arm=last):
        return groups_result[group]["methods"][arm]["acc"]

    expected_gates = {}
    for i, b in enumerate(X.BANKS[:2], 1):
        a8, a32 = accuracy(b+"/d8"), accuracy(b+"/d32")
        expected_gates[f"G{i}"] = dict(passed=a8 >= .85 and a32 >= .75, d8=a8, d32=a32)
    t3 = X.BANKS[2]
    follow = accuracy(t3+"/changed", last+"/donor")
    preserve = accuracy(t3+"/unchanged", last+"/joint")
    reset = accuracy(t3, last+"/reset")
    expected_gates["G3"] = dict(passed=follow >= .8 and preserve >= .8 and .4 <= reset <= .6,
                                changed_donor_follow=follow, unchanged_preserve=preserve,
                                changed_joint_follow=accuracy(t3+"/changed", last+"/joint"),
                                reset_acc=reset, own_acc=accuracy(t3))
    diff = groups_result["T1+T2"]["paired"][last+" - "+X.ARMS[0]]
    expected_gates["G4"] = dict(passed=diff["ci95"][0] > 0, **diff)
    t5 = X.BANKS[4]
    composition = accuracy(X.BANKS[3])
    expected_gates["G5"] = dict(passed=composition >= .70, composition=composition,
                                drift={k: groups_result[k]["paired"][last+" - "+X.ARMS[1]]
                                       for k in (t5, t5+"/flipped_dims", t5+"/kept_dims")})
    check(same(expected_gates, report["feasibility"]), "feasibility thresholds changed")


def cold_audit(root, exam, pred, report):
    cold = read(root / X.VERIFY)
    hot_logits, cold_logits, states = (X.load_file(root / name) for name in (X.HOT, X.COLD, X.STATES))
    check(all(v["base_before"] == v["base_after"] == X.BASE for v in (pred, cold)), "inference base")
    hot = pred["hot"]
    keys = {f"{a}/{k}" for k in X.hot_plan(exam) for a in X.ARMS}
    extras = {f"{a}/{k}" for a in X.ARMS for k in ("own", "donor", "reset", "unhooked")}
    check(set(hot) == set(cold["rows"]) == set(hot_logits) == keys and set(cold_logits) == keys | extras,
          "hot/cold ledger")
    check(set(states) == {a+"/"+w for a in X.ARMS for w in exam["worlds"]} and
          all(s.shape == O.SHAPE and s.dtype == torch.bfloat16 and torch.isfinite(s).all().item()
              for s in states.values()), "fixed BF16 state geometry")
    check(all(l.dtype == torch.bfloat16 and l.ndim == 1 and torch.isfinite(l).all().item()
              for l in (*hot_logits.values(), *cold_logits.values())), "invalid first-token logits")
    for k in keys:
        check(hot[k]["ids"] == cold["rows"][k]["ids"] and
              torch.equal(hot_logits[k].view(torch.int16), cold_logits[k].view(torch.int16)), "cold parity")
        arm, case = k.split("/")
        check(pred["rows"][case][arm]["own"] == hot[k], "parity sample not used for scoring")
    bye = {r["id"]: r for r in exam["rows"]}
    for arm in X.ARMS:
        treatment = cold["interventions"][arm]
        r = bye[treatment["case"]]
        check(r["bank"] == X.BANKS[2], "interventions lack donor case")
        adapter = O.ExpMemoryAdapter(None)
        a = adapter.update_state(I.State(), neural=states[arm+"/"+r["world"]], explicit="left")
        b = adapter.update_state(I.State(), neural=states[arm+"/"+r["twin"]], explicit="right")
        swapped, other = I.swap(a, b, track="neural", target=I.STABLE)
        blank = I.reset(a, track="neural", target=I.STABLE)
        check(torch.equal(swapped.stable.neural, b.stable.neural) and
              torch.equal(other.stable.neural, a.stable.neural) and blank.stable.neural is None and
              swapped.stable.notes == blank.stable.notes == a.stable.notes, "independent reset/swap")
        check(treatment["own_bytes"] == I.persistent_bytes(a) and
              treatment["donor_bytes"] == I.persistent_bytes(swapped) and
              treatment["reset_bytes"] == I.persistent_bytes(blank), "intervention byte budget")
        check(treatment["outputs"]["reset"]["ids"] == treatment["unhooked"]["ids"] and
              torch.equal(cold_logits[arm+"/reset"].view(torch.int16),
                          cold_logits[arm+"/unhooked"].view(torch.int16)), "zero state drift")
    expected = dict(exact=len(keys), tokens=sum(len(p["ids"]) for p in hot.values()),
                    max_abs=0.0, zero_max_abs=0.0)
    check(same(report["hot_cold"], expected), "parity report")
    return len(keys)


def audit(root, prepare_only):
    nodes = static_operator()
    ancestry = X.chain(root, X.PHASES[:1] if prepare_only else X.PHASES)
    protocol, exam, gold, plan = prepared(root)
    if prepare_only:
        print(f"PREPARE_AUDIT_OK 4B-65 n={len(exam['rows'])} violations=0 static_nodes={nodes}")
        return
    params = audits_training(root, protocol, plan)
    preds, result = read(root / X.PRED), read(root / "result.json")
    count = cold_audit(root, exam, preds, result)
    historical = {r["id"]: r for r in read(X.SOURCE63 / "case_scores.json")["d"]}
    cases = recompute_cases(exam, gold, preds["rows"], historical)
    check(same(cases, read(root / "case_scores.json")), "case scores")
    metrics(cases, result)
    check(result["smoke"] == protocol["smoke"] and
          same(result["projected_seconds"], X.estimate_runtime(root) if protocol["smoke"] else None),
          "workload timing")
    for dim, source in preds["benchmark"].items():
        row = result["batch1"][dim]
        check(source["batch"] == 1 and source["tensor_bytes"] == row["tensor_bytes"] == O.STATE_BYTES
              and row["persistent_bytes"] == max(source["bytes"]), "benchmark bytes")
        for tag in ("write_ms", "read_ms"):
            v = sorted(source[tag])
            expected = dict(n=len(v), mean=math.fsum(v)/len(v), p50=v[(len(v)-1)//2],
                            p95=v[math.ceil(.95*len(v))-1])
            check(v[0] > 0 and same(row[tag], expected), "benchmark timing")
    print(f"AUDIT_OK 4B-65 pids={len(ancestry)} n={len(cases)} params_per_arm={params} "
          f"state_bytes={O.STATE_BYTES} hot_cold={count}/{count} max_abs=0.0 "
          f"zero_max_abs=0.0 violations=0 bootstrap={X.DRAWS} static_nodes={nodes}")


def tensor_tests():
    from safetensors.torch import load, save
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(X.SEED)
    torch.set_num_threads(2)
    count = 0
    gradients = {}
    config = Qwen3Config(vocab_size=151936, hidden_size=24, intermediate_size=32,
                         num_hidden_layers=5, num_attention_heads=3, num_key_value_heads=1,
                         head_dim=8, bos_token_id=151643, eos_token_id=151645, pad_token_id=151643)
    config._attn_implementation = "sdpa"
    layers, geometry = (1, 2, 3, 4), dict(heads=2, width=4, bottleneck=8, layers=(1, 2, 3, 4))
    model = Qwen3ForCausalLM(config).to(dtype=torch.bfloat16).requires_grad_(False)
    reader = X.FrozenReader(model, X.E.tokenizer(), device="cpu", layers=layers)
    original = {k: t.detach().clone() for k, t in model.named_parameters()}
    prompts = [reader.encode_request("如何选择？")]
    bare, base_logits = reader.decode(prompts, cap=3, logits=True)
    for arm in X.ARMS:
        op = X.operator(arm, 24, **geometry)
        batch = op.initial(2, "cpu")
        hidden = [torch.randn(2, 6, 24, dtype=torch.bfloat16) for _ in layers]
        mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]], dtype=torch.bool)
        one = op.advance(batch, hidden, mask)
        two = op.advance(one, hidden, mask)
        check(torch.isfinite(two).all().item() and two.dtype == torch.bfloat16, "BF16 recurrence")
        check(all(torch.count_nonzero(layer.read(batch[:, i], hidden[i])).item() == 0
                  for i, layer in enumerate(op.blocks)), "zero residual")
        perturbed = [x.clone() for x in hidden]
        for tensor in perturbed:
            tensor[1, 3:] = 7
        check(torch.equal(op.advance(batch, perturbed, mask), one), "padding affected memory")
        op.zero_grad(set_to_none=True)
        # Nonzero state and a real frozen decoder CE exercise the checkpointed
        # upper layers as well as the operator recurrence.
        reader.set_checkpointing(True)
        reader.model.train()
        exemplar = reader.capture_flows([["这份回执附有反馈。", "第二份评议已登记。"]])
        states = reader.fold(op, exemplar)
        with op.inject(reader.layers, states):
            loss = reader.loss([("应该采用哪种方式？", X.CHOICES[0])])
            loss.backward()
        reader.model.eval()
        reader.set_checkpointing(False)
        norms = X.verify_gradient(op)
        gradients[arm] = min(norms.values())
        zero, logits = reader.decode(prompts, op=op, state=batch[:1], cap=3, logits=True)
        check(zero[0]["ids"] == bare[0]["ids"] and
              torch.equal(logits.view(torch.int16), base_logits.view(torch.int16)), "zero-state model drift")
        restoring = load(save({"state": two.detach().contiguous(), **X.checkpoint_weights(op)}))
        check(torch.equal(restoring.pop("state"), two) and all(t.dtype == torch.bfloat16 for t in restoring.values()),
              "BF16 restore")
        copy = X.operator(arm, 24, **geometry).to(dtype=torch.bfloat16)
        copy.load_state_dict(restoring, strict=True)
        adapter = O.ExpMemoryAdapter(copy)
        a = adapter.update(I.State(), (hidden, mask), enable_explicit=True, enable_neural=False, explicit="left")
        a = adapter.update(a, ([t[:1] for t in hidden], mask[:1]), enable_explicit=False, explicit="forbidden")
        a = adapter.update_state(a, target="aux", explicit="guard")
        b = adapter.update_state(I.State(), neural=two[0], explicit="right")
        for track in ("explicit", "neural", "both"):
            swapped, donor = adapter.swap(a, b, track=track, target=I.STABLE)
            blank = adapter.reset(a, track=track, target=I.STABLE)
            ne, notes = adapter.read(swapped)
            check(torch.equal(ne, b.stable.neural if track != "explicit" else a.stable.neural) and
                  notes == (b.stable.notes if track != "neural" else a.stable.notes) and
                  swapped.slot("aux") == blank.slot("aux") == a.slot("aux"), "targeted swap")
            check((blank.stable.neural is None) == (track != "explicit") and
                  (not any(blank.stable.notes)) == (track != "neural") and
                  donor.stable.notes == (a.stable.notes if track != "neural" else b.stable.notes),
                  "targeted reset/second swap side")
        check(adapter.read(a, enable_explicit=False, enable_neural=False) == (None, ()) and
              isinstance(adapter.reset(a), I.State) and adapter.swap(a, b) == (b, a), "four interfaces")
        count += 12
    check(all(p.grad is None and not p.requires_grad and torch.equal(p, original[n])
              for n, p in model.named_parameters()), "CPU frozen decoder drift")
    layer = X.operator(X.ARMS[0], 24, **geometry).blocks[0]
    state = torch.randn(2, 2, 4, 4)
    one = layer.causal(state, hidden[0], mask)
    seq = state
    for t in range(mask.shape[1]):
        seq = layer.causal(seq, hidden[0][:, t:t+1], mask[:, t:t+1])
    check(torch.allclose(one, seq, atol=1e-6, rtol=1e-6), "causal prefix product disagrees with sequential write")
    check(O.STATE_BYTES == 262144 and math.prod(O.SHAPE) * torch.empty((), dtype=torch.bfloat16).element_size()
          == O.STATE_BYTES, "production state geometry")
    return count + 3, gradients


def score_trial(exam, gold):
    old = {r["id"]: r for r in read(X.SOURCE63 / "case_scores.json")["d"]}
    predicted = {}
    for r in exam["rows"]:
        g = gold[r["id"]]
        yes, no = ({"text": answer} for answer in (g["answer"], X.CHOICES[g["answer"] == X.CHOICES[0]]))
        entry = {a: {"own": yes if a != X.ARMS[0] else no} for a in X.ARMS}
        entry["zero_mem"] = {"text": X.CHOICES[0]}
        if r["bank"] in (X.BANKS[1], X.BANKS[4]):
            entry["full_off"] = yes
        for a in ("oracle_single_reader", "oracle_full_state_reader"):
            if a == "oracle_single_reader" or r["bank"] in X.BANKS[:2]:
                entry[a] = [yes, no] if g["oracle_index"] == 0 else [no, yes]
        if r["bank"] == X.BANKS[2]:
            for a in X.ARMS:
                entry[a]["donor"] = {"text": gold[g["mirror"]]["answer"]}
                entry[a]["reset"] = {"text": X.CHOICES[0]}
        predicted[r["id"]] = entry
    derived = X.case_table(exam, gold, predicted, old)
    check(same(derived, recompute_cases(exam, gold, predicted, old)), "fixture case scorer")
    report = X.summary(derived, {"benchmark": {}}, {}, None)
    metrics(derived, report)
    check(report["feasibility"]["G4"]["passed"], "strong positive contrast missed")


def blind_cpu(root):
    for phase in X.BLIND:
        code = ("import sys; sys.path.insert(0, 'tools'); "
                "from pathlib import Path; import stage2_route2_65 as x; "
                "assert x.blind(Path(sys.argv[1]), sys.argv[2])[1] == 7")
        subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code, str(root), phase],
                       cwd=X.E.ROOT, check=True)


def cpu_check():
    started = time.perf_counter()
    nodes = static_operator()
    count, grads = tensor_tests()
    upstream = X.source_seals()
    with TemporaryDirectory(prefix="check_65_", dir=X.E.ROOT) as work:
        root = Path(work).resolve()
        full = X.prepare(root / "prepared-full", False, upstream=upstream)
        check((root/"prepared-full/cold_input").is_dir() and (root/"prepared-full/private").is_dir(),
              "prepare did not create both trees")
        exam, gold, oracle, plan = (read(root/"prepared-full"/file)
                                    for file in (X.PUB, X.GOLD, X.ORACLES, X.TRAIN))
        full_counts = balanced_design(exam, gold, oracle, plan)
        blind_cpu(root/"prepared-full")
        e, g, o, p, smoke, _ = X.material(True, scan=False)
        smoke_counts = balanced_design(e, g, o, p)
        score_trial(e, g)
        # The leakage guard must reject injection, not just report a clean fixture.
        foreign = root / "collision.json"
        X.save(foreign, [next(iter(X.VOCAB["train"]["features"]))])
        try:
            X.leakage(e, p, inventory=[foreign])
        except (RuntimeError, ValueError, AssertionError) as exc:
            check("historical overlap" in str(exc), "unexpected negative test error")
        else:
            raise ValueError("leakage guard accepted a foreign lexeme")
    print(f"CPU_CHECK_OK 4B-65 static_nodes={nodes} tensor_checks={count} "
          f"sealed_model_files={len(upstream['model'])} setup_dirs=2 blind_probes=14 "
          f"analytic={sum(full_counts.values())}/{len(exam['rows'])} "
          f"smoke_analytic={sum(smoke_counts.values())}/{len(e['rows'])} "
          f"history_files={len(full['leakage']['files'])} strings={full['leakage']['strings']} "
          f"violations=0 bootstrap={X.DRAWS} seconds={time.perf_counter()-started:.2f}")
    print("CPU_MIN_GRADIENT_NORM", grads)
    print("SMOKE_DESIGN", smoke)
    print("FULL_DESIGN", full["workload"])
    print("LEXICAL_CHECKS", full["leakage"]["terms"], full["leakage"]["surfaces"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    if args.cpu_check:
        cpu_check()
    elif args.run_dir:
        audit(args.run_dir.resolve(), args.prepare_only)
    else:
        parser.error("provide --cpu-check or --run-dir")


if __name__ == "__main__":
    main()
