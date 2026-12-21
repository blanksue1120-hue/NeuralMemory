"""Read-only evidence audit and local CPU contracts for 4B-65b."""

import argparse
import ast
from collections import Counter, defaultdict
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True

import numpy as np
import torch
from safetensors.torch import load, save as serialize

import exp_operator_65b as O
import stage2_route2_65b as X

check = X.check


def static_scan():
    src = Path(O.__file__).read_text("utf-8")
    tree = ast.parse(src)
    legal = {"contextlib", "dataclasses", "math", "torch", "torch.nn", "memory_interface_64"}
    module_attrs = {"abs", "all", "amax", "append", "arange", "cat", "clamp_max", "clamp_min",
                    "clone", "contiguous", "device", "dtype", "einsum", "expand", "expand_as",
                    "fill_", "flatten", "float", "full", "isfinite", "linalg", "logit",
                    "manual_seed", "masked_fill", "mean", "ndim", "nn", "norm", "normal_",
                    "normalize", "qr", "randn", "register_buffer", "register_forward_hook",
                    "remove", "rsqrt", "scatter_add", "shape", "sigmoid", "silu", "slot",
                    "softmax", "sqrt", "square", "squeeze", "stack", "sum", "tanh", "tensor",
                    "to", "transpose", "unflatten", "unsqueeze", "view", "zeros", "zeros_",
                    "bfloat16", "Q", "prod", "where", "linear", "centered_key", "c0", "w_val",
                    "head_scale", "res_pred", "ones",
                    "Generator", "Linear", "Module", "ModuleList", "Parameter", "Sequential", "SiLU",
                    "init", "a", "b", "basis", "d_pred", "d_val", "delta", "down", "encode_feedback",
                    "eta", "f", "feedback_pool", "g_k", "g_mem", "initial", "key_features", "keys",
                    "layers", "neural", "normalize_hidden", "notes", "operator", "pool",
                    "pool_feedback", "read", "retrieve", "rho_logit", "up", "update", "update_features",
                    "values", "advance", "bool", "v", "weight", "__init__", "empty", "inf"}
    literals = {"Tensor-only experience update and continuous readout.", "cpu", "basis", "reduced", "hidden width",
                "one stream per slot", "", "btd,hd->bht", "bht,btd->bhd", "hkd,bhd->bhk",
                "hrd,bhd->bhr", "hkr,bhr->bhk", "bhkv,bhk->bhv", "bhk,bhv->bhkv", "blhkv,blhk->blhv"}
    forbidden_names = {"eval", "exec", "compile", "open", "globals", "locals", "getattr", "setattr",
                       "__import__", "vars", "input", "chr", "ord", "re", "json", "os", "Path"}
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.Import):
            check(all(n.name in legal and n.asname is None for n in node.names), "operator imports")
        elif isinstance(node, ast.ImportFrom):
            check(node.level == 0 and node.module in legal and all(n.name != "*" for n in node.names),
                  "operator imports")
        elif isinstance(node, ast.Attribute):
            check(node.attr in module_attrs, f"unexpected tensor operator attribute {node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            check(node.value in literals, f"unexpected tensor operator literal {node.value!r}")
        elif isinstance(node, ast.Name):
            check(node.id not in forbidden_names and not node.id.startswith("__"), "unsafe tensor operator name")
    args = {n.name: tuple(a.arg for a in n.args.args) for n in nodes if isinstance(n, ast.FunctionDef)}
    check(args["keys"] == ("self", "x", "mask")
          and args["encode_feedback"] == ("self", "pooled")
          and args["pool_feedback"] == ("self", "y", "mask"), "operator information-flow signatures")
    return len(nodes)


def close(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(v, b[k]) for k, v in a.items())
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (float, int)) and isinstance(b, (float, int)) and abs(a-b) < 1e-12
    return a == b


def int_keys(d):
    return {int(k): v for k, v in d.items()}


def verify_design(exam, labels, smoke):
    rows = exam["cases"]
    counts = Counter(r["bank"] for r in rows)
    expected = (4, 8, 4, 2, 2, 4, 4, 8, 8, 8) if smoke else (128, 128, 64, 32, 32, 64, 128, 64, 64, 64)
    check(counts == dict(zip(X.BANKS, expected, strict=True)), f"exam counts {counts}")
    lookup = {r["id"]: r for r in rows}
    check(lookup.keys() == labels.keys() and len(lookup) == len(rows), "exam labels")
    solved = {}
    for r in rows:
        lab = labels[r["id"]]
        a, b = int_keys(lab["a"]), int_keys(lab["b"])
        proof = np.array([[int_keys(row).get(j, 0) for j in range(r["dim"])]
                          for row in lab["configs"][-r["dim"]:]], dtype=np.int64)
        check((proof.T @ proof == 8 * np.eye(r["dim"], dtype=np.int64)).all(), "orthogonal")
        if r["bank"] != X.BANKS[6]:
            for start in range(0, len(lab["configs"]), r["dim"]):
                segment = lab["configs"][start:start+r["dim"]]
                for j in range(r["dim"]):
                    check({int_keys(line)[j] for line in segment if j in int_keys(line)} == {-1,1}, "balanced levels")
        theta = (proof.T @ np.asarray(lab["ratings"][-r["dim"]:], dtype=np.int64)) // 8
        check(theta.tolist() == lab["theta"] and set(theta) <= {-1, 1}, "hidden vector")
        check(a.keys() == b.keys(), "option feature sets")
        diff = [i for i in a if a[i] != b[i]]
        if r["bank"] in (X.BANKS[2], X.BANKS[3]):
            check(len(diff) == 3 and abs(sum(theta[j] * a[j] for j in diff)) == 1, "2-to-1 comparison")
            check(len({j // 8 for j in diff}) == (1 if r["bank"] == X.BANKS[2] else 3), "group topology")
        else:
            check(len(diff) == 1, "single-difference control")
        check(len(a) == (24 if r["bank"] in (X.BANKS[3], X.BANKS[4]) else 8), "matched length")
        f_order = [[p.split("为", 1)[0] for p in r[k].split("、")] for k in ("a", "b")]
        check(f_order[0] == f_order[1], "assigned option order")
        margin = sum(int(theta[j]) * (a[j] - b[j]) for j in a)
        answer = X.CHOICES[int(margin < 0)]
        if r["instruction"] == "reverse":
            answer = X.CHOICES[int(margin > 0)]
        if r["instruction"].startswith("taboo"):
            answer = X.CHOICES[int(r["instruction"] == "taboo_a")]
        if r["empty"]:
            answer = X.CHOICES[2]
        check(answer == lab["answer"] == X.analytic(r, lab), "analytic exactness")
        check(labels[lab["mirror"]]["mirror"] == r["id"], "mirror linkage")
        if r["bank"] == X.BANKS[1]:
            donor = labels[lab["mirror"]]
            check(sum(x != y for x,y in zip(theta, donor["theta"], strict=True)) == r["dim"] // 2
                  and (lab["answer"] != lab["donor"]) == lab["changed"], "partial donor")
        if r["bank"] == X.BANKS[5]:
            before_proof = np.array([[int_keys(x).get(j,0) for j in range(8)]
                                     for x in lab["configs"][:8]], dtype=np.int64)
            earlier = (before_proof.T @ np.asarray(lab["ratings"][:8])) // 8
            check(np.count_nonzero(earlier != theta) == 4
                  and bool(earlier[diff[0]] != theta[diff[0]]) == lab["changed"], "half-drift")
        if r["bank"] == X.BANKS[-2]:
            twin = lookup[lab["mirror"]]
            check(r["q"] == twin["q"] and r["world"] == twin["world"]
                  and r["empty"] != twin["empty"], "identical C2 inputs")
        solved[r["id"]] = answer
    return solved


def verify_plan(plan, smoke):
    n = 12 if smoke else 600
    check(Counter(k for k, _, _ in plan["train"]) ==
          dict(natural=n//2, orthogonal=n//4, drift=n//4), "balanced training families")
    ids, flows, queries = set(), defaultdict(set), defaultdict(set)
    for split, specs in plan.items():
        for kind, dim, seed in specs:
            check(seed not in ids, "seed overlap")
            ids.add(seed)
            data = X.make_training(split, (kind, dim, seed))
            for w in data["worlds"]:
                check(len(w["novel"]) == 4 and all(a not in {b for b, _ in w["turns"]} for a, _ in w["novel"]),
                      "unwritten novel examples")
                flows[split].add(tuple(map(tuple, w["turns"])))
            for q in data["queries"]:
                check(sum(q["a"][i] != q["b"][i] for i in q["a"]) == 1, "training composition leakage")
                queries[split].add(q["q"])
    for i, a in enumerate(plan):
        for b in tuple(plan)[i+1:]:
            check(flows[a].isdisjoint(flows[b]) and queries[a].isdisjoint(queries[b]),
                  "train/dev world or query overlap")


def audit_bootstrap(rows, a, b):
    cluster = defaultdict(list)
    for r in rows:
        if a in r["hits"] and b in r["hits"]:
            cluster[tuple(r["cluster"])].append(r["hits"][a] - r["hits"][b])
    if not cluster:
        return None
    rng = np.random.default_rng(X.SEED + 809)
    strata = defaultdict(list)
    for key, values in sorted(cluster.items()):
        strata[key[:2]].append(values)
    sum_diff, sum_size = np.zeros(X.DRAWS), np.zeros(X.DRAWS)
    for group in (strata[k] for k in sorted(strata)):
        draw = rng.integers(len(group), size=(X.DRAWS, len(group)))
        sum_diff += np.take([sum(v) for v in group], draw).sum(axis=-1)
        sum_size += np.take([len(v) for v in group], draw).sum(axis=-1)
    diffs = [v for rows in cluster.values() for v in rows]
    return dict(n=len(diffs), clusters=len(cluster), draws=X.DRAWS, delta=sum(diffs)/len(diffs),
                ci95=np.percentile(sum_diff/sum_size, [2.5,97.5]).tolist())


def independent_cases(exam, labels, solved, b2, b3, seed2):
    source = X.historical_hits()
    out = []
    for row in exam["cases"]:
        key = row["id"]
        lab = labels[key]
        hits = {"analytic": int(solved[key] == lab["answer"])}
        subsets = [(arm, bank[key]) for arm, bank in b2["exam"].items() if key in bank]
        extra = seed2["exam"][seed2["winner"]]
        if key in extra:
            subsets.append(("seed2", extra[key]))
        for arm, scores in subsets:
            for condition, values in scores.items():
                ref = lab["donor" if condition == "donor" else "answer"]
                hits[arm + "/" + condition] = int(X.CHOICES[int(np.argmax(values))] == ref)
            if "donor" in scores:
                hits[arm + "/joint"] = int(all(hits[arm + "/" + k] for k in ("own", "donor")))
        for method, raw in b3["predictions"][key].items():
            hits[method] = int(raw["text"].strip(" \n\t「」。.，！!") == lab["answer"])
        if row["bank"] == X.BANKS[6]:
            hits |= source[key]
        out.append(dict(id=key, bank=row["bank"], dim=row["dim"], cluster=lab["cluster"], gold=lab["answer"],
                        changed=lab.get("changed"), mirror=lab["mirror"], scores=lab["scores"],
                        margins=dict(subsets), hits=hits))
    return out


def audit_selection(evidence):
    check(evidence["feature_peak_bytes"] < 8 * 2**30, "training feature RAM")
    for arm, curve in evidence["curves"].items():
        scored = [r for r in curve if "metrics" in r]
        for row in scored:
            for s, fit in row["evidence"].items():
                check(close(X.fit_stats(fit), row["metrics"][s]), "dev accuracy and score residuals")
        top = max(scored, key=X.training_checkpoint)
        check(evidence["selected"][arm] == top["shard"], "selected dev checkpoint")
        check(all(t["grad"] > 0 and t["adapt"] <= 0.50001
                  and 0 <= t["feedback_mismatch"] <= (1 if arm == "D-shuffle" else 0)
                  and all(math.isfinite(v) for v in t["loss"].values())
                  for r in curve for t in r["training"]), "training numeric evidence")
        if arm == "D-shuffle":
            check(any(t["feedback_mismatch"] > 0 for r in curve for t in r["training"]), "sham binding did not move")
        check(curve[-1]["steps"] == evidence["optim_steps"] ==
              sum(len(r["training"]) for r in curve), "training schedule")
    return {a: next(r for r in evidence["curves"][a] if r["shard"] == p)
            for a, p in evidence["selected"].items()}


def audit(root):
    nodes = static_scan()
    phases = tuple(p for p in X.PHASES if (root / (p + ".manifest.json")).is_file())
    check(phases and phases == X.PHASES[:len(phases)], "incomplete chain")
    chain = X.chain(root, phases)
    p = X.read(root / "protocol.json")
    smoke = p["smoke"]
    check(p["upstream"] == X.seals() and p["scripts"] == X.scripts()
          and p["base"] == X.BASE and p["seed"] == X.SEED and p["draws"] == 10_000, "seals")
    exam, labels, plan = [X.read(root / f) for f in (X.PUBLIC, X.LABELS, X.TRAIN)]
    solved = verify_design(exam, labels, smoke)
    check(p["counts"] == Counter(r["bank"] for r in exam["cases"])
          and p["analytic"] == {"passed": len(solved), "total": len(solved)}, "protocol counts")
    verify_plan(plan, smoke)
    check(close(X.leakage(exam, plan), p["leakage"]), "historical scan")
    regenerated, gold = X.exam_material(smoke)
    check(X.old.json.dumps(regenerated, ensure_ascii=False) == X.old.json.dumps(exam, ensure_ascii=False)
          and X.old.json.dumps(gold, ensure_ascii=False) == X.old.json.dumps(labels, ensure_ascii=False),
          "sealed data regeneration")
    if len(phases) == 1:
        print(f"PREPARE_AUDIT_OK 4B-65b cases={len(solved)} violations=0 static_nodes={nodes}")
        return
    b0 = X.read(root / X.B0)
    check(close(X.preflight_metrics(b0["evidence"]), b0["metrics"]), "B0 independently reconstructed")
    if len(phases) >= 3:
        b1 = X.read(root / X.B1)
        for a in b1["arms"].values():
            for point in a["curve"]:
                check(close(X.fit_stats(point["evidence"]), point["metric"]), "B1 overfit")
            s = a["stability"]
            check(s["turns"] == 1024 and len(s["pre_norm_max"]) == 4 and
                  all(math.isfinite(y) and y >= 0 for y in s["pre_norm_max"]), "B1 numerical audit")
            p16 = a["curve"][-1]["evidence"]
            err = max(abs(x-y) for f,g in zip(p16, a["shadow"], strict=True)
                      for u,v in zip(f["scores"], g["scores"], strict=True) for x,y in zip(u,v, strict=True))
            check(close(err, a["shadow_max_abs"]) and close(X.fit_stats(a["shadow"]), a["shadow_metric"]),
                  "BF16/FP32 shadow")
        check(b1["passed"] == (all(X.stability_pass(a) for a in b1["arms"].values())
                               and any(X.overfit_pass(a) for a in b1["arms"].values())), "early stop")
    if len(phases) < len(X.PHASES):
        check(len(phases) <= 3, "partial full run")
        check(len(phases) == 2 or b0["metrics"]["passed"], "failed B0 followed by training")
        verdict = ("B0_GATE_FAILED" if not b0["metrics"]["passed"] else
                   "B1_GATE_FAILED" if len(phases) == 3 and not b1["passed"] else "PASS")
        print(f"GATE_AUDIT_OK 4B-65b phases={len(phases)} decision={verdict}")
        return
    check(b0["metrics"]["passed"] and b1["passed"], "early-stop bypass")
    b2, b3, seed2 = (X.read(root / name) for name in (X.B2, X.B3, X.SEED2))
    best = audit_selection(b2)
    audit_selection(seed2)
    check(max(X.ARMS[:2], key=lambda k: X.training_checkpoint(best[k])) == b2["winner"] == seed2["winner"]
          and b2["seed"] == X.SEED and seed2["seed"] == X.SEED + 161, "seed and winner")
    check(b2["checkpoint"] == X.sha(root / X.OP) and b3["projector_sha256"] == X.sha(root / X.PROJECT),
          "checkpoint fingerprints")
    verify = X.read(root / "cold.json")
    check(verify["zero_max_abs"] == 0 and verify["predictions"].keys() == set(X.hot_plan(exam)), "cold sample coverage")
    state = X.old.load_file(root / X.STATES)
    check(all(x.dtype == torch.bfloat16 and tuple(x.shape) == O.STATE_SHAPE for x in state.values()), "state serialization")
    for d in b3["profile"].values():
        check(d["state_bytes"] == O.STATE_BYTES and d["persisted_bytes"] >= O.STATE_BYTES, "profile bytes")
    check(all(all(track.values()) for track in verify["controls"].values()), "interface controls")
    cold = X.exact_cold(root, b3)
    table = independent_cases(exam, labels, solved, b2, b3, seed2)
    check(close(X.read(root / "case_scores.json"), table), "case score recomputation")
    report = X.report_metrics(table, b0, b1, b2["winner"], cold, compare=audit_bootstrap)
    check(close(X.read(root / "result.json"), report), "aggregate and independent Bootstrap")
    print(f"AUDIT_OK 4B-65b phases={len(chain)} cases={len(table)} static_nodes={nodes} violations=0 "
          f"analytic=1.0 hot_cold={cold['count']}/{cold['count']} max_abs=0.0 bootstrap={X.DRAWS}")


def cpu_tensors():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.set_num_threads(2)
    torch.manual_seed(X.SEED)
    config = Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=64,
                         num_hidden_layers=32, num_attention_heads=2, num_key_value_heads=1,
                         head_dim=32, bos_token_id=151643, eos_token_id=151645, pad_token_id=151643)
    config._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(config).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    reader = X.Reader(model=model, tokenizer=X.E.tokenizer(), device="cpu")
    h = X.operator(reader, "H")
    d = X.operator(reader, "D", basis=X.shared_basis(h))
    check([(n, p.numel()) for n,p in h.named_parameters()] ==
          [(n, p.numel()) for n,p in d.named_parameters()], "H/D parameter counts")
    check(all(torch.equal(a, b) for a,b in zip(h.state_dict().values(), d.state_dict().values(), strict=True)),
          "H/D initialization")
    large = torch.full((6, 64), 1e25)
    check(torch.equal(O.unit(large), O.unit(-large).neg()) and O.unit(large).isfinite().all()
          and O.unit(large).abs().min().item() > .99, "safe RMS")
    xs = [torch.randn(1,5,64) for _ in O.LAYERS]
    ys = [torch.randn(1,3,64) for _ in O.LAYERS]
    mx, my = torch.tensor([[True,True,True,False,False]]), torch.tensor([[True,True,False]])
    proof = {}
    for name, op in (("H", h), ("D", d)):
        check(all(torch.allclose(p.basis @ p.basis.transpose(-1,-2), torch.eye(64), rtol=0, atol=2e-6)
                  for p in op.layers), "basis orthogonality")
        blank = op.initial(1, "cpu")
        neutral = op.read(blank, xs, mx)
        check(torch.count_nonzero(neutral) == 0 and torch.count_nonzero(op.predict(neutral)) == 0, "S=0 exact")
        projector = O.PMid(64)
        check(torch.count_nonzero(projector(neutral)) == 0, "P-mid S=0 exact")
        a, b = op.key_features(op.normalize_hidden(xs), mx), op.key_features(
            op.normalize_hidden([t+10 for t in xs]), mx)
        check(not torch.equal(a[0][0], b[0][0]), "changing x changes key")
        y = op.pool_feedback(ys, my)
        values = op.encode_feedback(y)
        check(torch.equal(values, op.encode_feedback(op.pool_feedback(ys, my))) and values.abs().max() < 2,
              "V(y) independent of x and bounded")
        out = op.update(blank, xs, mx, ys, my)
        check(torch.equal(out, op.update(blank, [torch.cat((x[:,:3], torch.ones_like(x[:,3:])), 1) for x in xs],
                                         mx, ys, my)), "masked x padding")
        check(torch.equal(out, op.update(blank, xs, mx,
                                         [torch.cat((y[:,:2], torch.ones_like(y[:,2:])), 1) for y in ys], my)),
              "masked y padding")
        check(torch.equal(out, load(serialize({"t": out.detach().contiguous()}))["t"])
              and out.dtype == torch.bfloat16, "BF16 state round-trip")
        interface = O.ExpMemoryAdapter65b(op)
        slot = interface.update(interface.initial(), "unit", xs, mx, ys, my)
        check(tuple(slot.slot("unit").neural.shape) == O.STATE_SHAPE, "persisted slot geometry")
        observed, _ = interface.read(slot, "unit", xs, mx)
        check(torch.equal(observed, op.read(out, xs, mx)), "64 adapter update/read")
        check(torch.count_nonzero(interface.read(slot, "unit", xs, mx, enable_neural=False)[0]) == 0,
              "independent neural disable")
        X.adapter_trial(op, reader.device)
        rec = X.pair_records("train", [("natural",8,X.SEED)])[:1]
        bank = X.source_feature_bank(reader, op, rec)
        # Real tiny decoder capture -> state -> next/novel/value/pair objective.
        fit = X.fit_batch(reader, op, rec, bank)
        norm = float(torch.nn.utils.clip_grad_norm_(op.parameters(), 1))
        check(math.isfinite(norm) and norm > 0 and op.layers[0].b.grad.abs().sum() > 0
              and op.layers[0].v.weight.grad.abs().sum() > 0, "operator credit assignment")
        stable = X.stability(reader, op, rec[0], bank)
        check(stable["turns"] == 1024 and stable["finite"] and all(stable["rms_finite"])
              and stable["zero_read_rate"] == [0.0]*4 and stable["state_bytes"] == O.STATE_BYTES,
              "1,024 turn recurrence")
        proof[name] = dict(grad_norm=norm, state_bytes=stable["state_bytes"],
                           max_read=max(stable["pre_norm_max"]), loss=fit["terms"])
    # The actual 22nd block and 14 upper checkpointed layers participate.
    projector = O.PMid(64)
    sample = dict(a="榫为方", b="榫为圆", q=X.question("榫为方", "榫为圆", "forward"))
    prompt = reader.prompt(X.pmid_query(sample))
    zero = torch.zeros(1, 2048)
    base, logits = reader.wired([prompt], decision=True, cap=2)
    plugged, replay = reader.wired([prompt], projector, zero, zero, decision=True, cap=2)
    check(base == plugged and torch.equal(logits.view(torch.int16), replay.view(torch.int16)),
          "P-mid zero decoded tokens and decision logits")
    before = [p.detach().clone() for p in model.parameters()]
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for layer in reader.layers[:23]:
        layer.gradient_checkpointing = False
    real = torch.randn_like(zero)
    loss = reader.projector_loss(projector, [prompt], real, -real, X.CHOICES[:1])
    check(math.isfinite(loss) and projector.up.weight.grad.abs().sum() > 0
          and projector.down.weight.grad.abs().sum() > 0 and projector.g_mem.grad.abs() > 0,
          "projector credit through checkpointed 4B architecture")
    check(all(not p.requires_grad and p.grad is None and torch.equal(p, initial)
              for p,initial in zip(model.parameters(), before, strict=True)), "frozen tiny decoder")
    return proof


def score_fixture(exam, labels):
    predictions = {r["id"]: {w: {"text": labels[r["id"]]["answer"]}
                              for w in ("E_with_meta", "E_no_meta", "P-mid_with_meta",
                                        "P-mid_no_meta", "zero_mem")} for r in exam["cases"]}
    run = {k: {} for k in X.ARMS}
    for r in exam["cases"]:
        if r["bank"] in X.BANKS[-3:]:
            continue
        y = labels[r["id"]]
        for arm in X.ARMS:
            scores = y["scores"]
            value = dict(own=scores if arm == "D" else scores[::-1], reset=[0.,0.])
            if r["bank"] == X.BANKS[1]:
                value["donor"] = scores[::-1] if y["changed"] else scores
            run[arm][r["id"]] = value
    historic = X.historical_hits()
    table = X.case_table(exam, labels, run, {"seed2":run["D"]}, predictions, historic)
    second = independent_cases(exam, labels, verify_design(exam, labels, True),
                               {"exam": run}, {"predictions": predictions}, {"winner":"D","exam":run})
    check(close(table, second), "independent case-score fixture")
    args = (table, {"metrics":{"passed":True}}, {"passed":True}, "D", {"count":0})
    check(close(X.report_metrics(*args), X.report_metrics(*args, compare=audit_bootstrap)),
          "independent 10k cluster bootstrap fixture")


def cpu_only():
    start = time.perf_counter()
    nodes = static_scan()
    tensor_checks = cpu_tensors()
    full, full_labels = X.exam_material(False)
    fixture, fixture_labels = X.exam_material(True)
    verified = verify_design(full, full_labels, False)
    plan = X.training_plan(False)
    verify_plan(plan, False)
    clean = X.leakage(full, plan)
    score_fixture(fixture, fixture_labels)
    source = X.seals()
    # The test subprocess installs the actual process-permanent guard.
    # It never creates a production run directory or GPU context.
    with tempfile.TemporaryDirectory(prefix="65b-cpu-") as path:
        root = Path(path)
        for phase in ("b2_train_eval", "cold_verify"):
            command = [sys.executable, "-B", "-X", "utf8", __file__, "--blind-test",
                       phase, "--run-dir", str(root)]
            subprocess.run(command, check=True)
        command = [sys.executable, "-B", "-X", "utf8", str(X.ROOT / "stage2_route2_65b.py"),
                   "--phase", "prepare", "--smoke", "--run-dir", str(root)]
        subprocess.run(command, check=True)
        check((root / "private").is_dir() and (root / "cold_input").is_dir(), "prepare directory contract")
        audit(root)
    for arm, metrics in tensor_checks.items():
        print(f"CPU_TENSOR_OK {arm} {metrics}")
    print(f"CPU_CHECK_OK 4B-65b static_nodes={nodes} analytic={len(verified)}/{len(full_labels)} "
          f"smoke_analytic={len(fixture_labels)}/{len(fixture_labels)} history_files={len(clean['files'])} "
          f"strings={clean['strings']} violations=0 model_files={len(source['model'])} "
          f"stability=1024x2 blind_probes=17 bootstrap=10000 seconds={time.perf_counter()-start:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--blind-test", choices=("b2_train_eval", "cold_verify"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.blind_test:
        _, n, _ = X.blind(args.run_dir.resolve(), args.blind_test)
        print(f"CPU_BLIND_OK {args.blind_test} probes={n}")
    elif args.cpu_only:
        cpu_only()
    elif args.run_dir:
        audit(args.run_dir.resolve())
    else:
        parser.error("use --cpu-only or --run-dir")


if __name__ == "__main__":
    main()
