"""Independent read-only evidence audit and CPU contract verification for 4B-65c-full."""

import argparse
import ast
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True

import numpy as np
import torch
from safetensors.torch import load as load_bytes, load_file, save as serialize

import exp_operator_65c as O
import stage2_route2_65c as X

check = X.check


def static_scan():
    """Strict AST static scan verifying exp_operator_65c.py is 100% tensor-only with zero forbidden constructs."""
    op_path = Path(O.__file__)
    check(X.sha(op_path) == X.PIN_OP65C, "exp_operator_65c.py SHA-256 pin mismatch")
    src = op_path.read_text("utf-8")
    check(all(ord(ch) < 128 for ch in src), "non-ASCII character in tensor-only operator")
    tree = ast.parse(src)
    legal_imports = {"contextlib", "math", "torch", "torch.nn", "exp_operator_65b"}
    allowed_attrs = {
        "Generator", "Linear", "MODES", "Module", "ModuleList", "Parameter", "Q", "Sequential", "SiLU",
        "__init__", "_match_proto", "_norm_w_val", "abs", "amax", "any", "arange", "argmax", "as_tensor",
        "autocast", "axis_heads", "banks", "barrier", "basis_u", "bfloat16", "bias", "c", "c_z", "cat",
        "centered_keys", "centers", "clamp", "clamp_max", "clamp_min", "clone", "constant_", "content_ids",
        "contiguous", "copy_", "cumsum", "delta", "detach", "device", "dist_logit", "down", "dtype", "einsum",
        "eta", "exp", "expand", "expand_as", "expm1", "f", "fb_ids", "features", "feedback",
        "feedback_features", "fill_", "flatten", "float", "float32", "g", "gate_id", "gate_profiles", "gather",
        "grad", "has_mu", "has_sigma2", "head_scale", "increments", "index", "init", "lerp", "lerp_", "linalg",
        "linear", "linspace", "log", "logit", "low", "manual_seed", "masked_fill", "maximum", "mean", "min",
        "minimum", "mode", "ndim", "no_grad", "norm", "normal_", "normalize", "one_hot", "ones", "parameters",
        "prod", "qr", "randn", "rates", "raw_alpha", "raw_features", "raw_key_features", "read_raw",
        "register_buffer", "register_forward_hook", "remove", "res_pred", "reshape", "rho_logit", "running_mu",
        "running_sigma2", "salience", "scatter_add", "shape", "sigmoid", "silu", "softplus", "sqrt", "square",
        "squeeze", "stack", "sum", "tanh", "tensor", "to", "train_mean", "training", "transpose", "type",
        "unflatten", "unsqueeze", "up", "update_raw", "v", "w_val", "weight", "where", "write_diagnostics",
        "zeros", "zeros_", "zeros_like",
    }
    allowed_literals = {
        "Tensor-only 65c operator (Neural Boundary-Barrier Symmetric Bilinear + Shift-Invariant L2 4-Prototype Causal Centering) and closed-thought reader projections.",
        "Fixed orthogonal symmetric bilinear binding with learned bandpass kernel, feedback encoder, and Delta rates.",
        "Pure-neural boundary-barrier symmetric bilinear Delta operator with fixed 276 KiB BF16 state per stream.",
        "Shift-invariant Euclidean L2 online prototype routing (zero topic labels, strictly causal).",
        "One independent mapping for either option; a zero state injects exact zero.",
        "P-axis-v2", "P-scalar-rbf", "basis_u", "bghkv,bghk->bghv", "bts,bshk->bthk",
        "c", "c_z", "centers", "has_mu", "has_sigma2", "projector mode", "reduced",
        "running_mu", "running_sigma2", "train_mean", "training mean geometry",
    }
    forbidden_names = {
        "eval", "exec", "compile", "open", "globals", "locals", "getattr", "setattr",
        "__import__", "vars", "input", "chr", "ord", "re", "json", "os", "Path", "sys",
        "hashlib", "subprocess", "tokenizer", "encode", "decode",
    }
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.Import):
            check(all(n.name in legal_imports and n.asname is None for n in node.names), "operator imports")
        elif isinstance(node, ast.ImportFrom):
            check(
                node.level == 0 and node.module in legal_imports and all(n.name != "*" for n in node.names),
                f"operator import-from {node.module}",
            )
        elif isinstance(node, ast.Attribute):
            check(node.attr in allowed_attrs, f"unexpected tensor operator attribute: {node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            check(node.value in allowed_literals, f"unexpected tensor operator literal: {node.value!r}")
        elif isinstance(node, ast.Name):
            check(
                node.id not in forbidden_names and not node.id.startswith("__"),
                f"unsafe tensor operator name: {node.id}",
            )
    funcs = {n.name: tuple(a.arg for a in n.args.args) for n in nodes if isinstance(n, ast.FunctionDef)}
    check(
        funcs["raw_key_features"] == ("self", "hidden", "mask")
        and funcs["feedback_features"] == ("self", "hidden", "mask")
        and funcs["update"] == ("self", "state", "x", "mask_x", "y", "mask_y")
        and funcs["read"] == ("self", "state", "x", "mask")
        and funcs["features"] == ("self", "e", "score", "axes")
        and funcs["forward"] == ("self", "option"),
        "operator information-flow signatures",
    )
    return len(nodes)


def close(a, b, tol=1e-10):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(v, b[k], tol) for k, v in a.items())
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b, strict=True))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (float, int)) and isinstance(b, (float, int)) and abs(a - b) <= tol
    return a == b


def int_keys(d):
    return {int(k): v for k, v in d.items()}


def verify_exam_design(exam, labels, smoke):
    rows = exam["cases"]
    counts = Counter(r["bank"] for r in rows)
    expected = (
        (4, 8, 4, 2, 2, 4, 4, 4, 4, 4, 4, 8, 8, 8)
        if smoke else
        (128, 128, 64, 32, 32, 192, 128, 128, 64, 64, 64, 64, 64, 64)
    )
    check(counts == dict(zip(X.BANKS, expected, strict=True)), f"unexpected exam bank counts: {counts}")
    lookup = {r["id"]: r for r in rows}
    check(lookup.keys() == labels.keys() and len(lookup) == len(rows), "exam/label key mismatch")

    train_rel = set(X.TRAIN_HIST_REL) | set(X.TRAIN_SWAP_REL) | set(X.TRAIN_REV_REL)
    dev_rel = set(X.DEV_HIST_REL) | set(X.DEV_SWAP_REL) | set(X.DEV_REV_REL)
    train_fb = set(X.TRAIN_FB_FORMS)
    dev_fb = set(X.DEV_FB_FORMS)

    solved = {}
    for r in rows:
        lab = labels[r["id"]]
        a, b = int_keys(lab["a"]), int_keys(lab["b"])
        proof = np.array(
            [[int_keys(row).get(j, 0) for j in range(r["dim"])] for row in lab["configs"][-r["dim"]:]],
            dtype=np.int64,
        )
        check((proof.T @ proof == 8 * np.eye(r["dim"], dtype=np.int64)).all(), f"non-orthogonal history {r['id']}")
        theta = (proof.T @ np.asarray(lab["ratings"][-r["dim"]:], dtype=np.int64)) // 8
        check(theta.tolist() == lab["theta"] and set(theta) <= {-1, 1}, f"latent theta mismatch {r['id']}")
        check(a.keys() == b.keys(), f"option feature mismatch {r['id']}")
        diff = [i for i in a if a[i] != b[i]]

        if r["bank"] in ("M3_combo_local", "M3_combo_cross"):
            check(len(diff) == 3 and abs(sum(theta[j] * a[j] for j in diff)) == 1, "2-to-1 composition")
            check(len({j // 8 for j in diff}) == (1 if r["bank"] == "M3_combo_local" else 3), "group topology")
        elif r["bank"] in X.ANTI_SHORTCUT_BANKS:
            if r["bank"] == "M5_role_swap":
                check(r["same_bag"] is True and len(diff) == 2, f"M5 must be 100% same_bag role swap: {r['id']}")
            if r.get("same_bag"):
                bag_a = Counter(lab["values"][j][int(v > 0)] for j, v in a.items())
                bag_b = Counter(lab["values"][j][int(v > 0)] for j, v in b.items())
                check(bag_a == bag_b and len(diff) == 2, f"same_bag violation on {r['id']}")
            else:
                check(len(diff) == 1, f"1-diff expected on {r['id']}")
            check(r["relation"] not in train_rel and r["relation"] not in dev_rel, f"leaked relation {r['relation']}")
            check(all(hr not in train_rel and hr not in dev_rel for hr in lab["history_relations"]), "leaked hist rel")
            check(all(fb not in train_fb and fb not in dev_fb for fb in lab["fb_forms"]), "leaked fb template")
            if r["bank"] == "M6c_clause_order_dist":
                check(r["order_a"] != r["order_b"], f"M6c requires order_a != order_b: {r['id']}")
        else:
            check(len(diff) == 1, f"single-difference control {r['id']}")

        check(len(a) == (24 if r["bank"] in ("M3_combo_cross", "M3_cross_1diff_ctrl") else 8), "option length")
        if r["bank"] in X.ORIG_STATE_BANKS or r["bank"] in X.CF_BANKS:
            f_order = [[p.split("为", 1)[0] for p in r[k].split("、")] for k in ("a", "b")]
            check(f_order[0] == f_order[1], f"assigned option order {r['id']}")

        margin = sum(int(theta[j]) * (a[j] - b[j]) for j in a)
        answer = X.CHOICES[int(margin < 0)]
        if r["instruction"] == "reverse":
            answer = X.CHOICES[int(margin > 0)]
        if r["instruction"].startswith("taboo"):
            answer = X.CHOICES[int(r["instruction"] == "taboo_a")]
        if r["empty"]:
            answer = X.CHOICES[2]
        check(answer == lab["answer"] == X.B.analytic(r, lab), f"analytic mismatch {r['id']}")
        check(labels[lab["mirror"]]["mirror"] == r["id"], f"mirror mismatch {r['id']}")

        if r["bank"] == "M2_partial_donor":
            donor = labels[lab["mirror"]]
            check(
                sum(x != y for x, y in zip(theta, donor["theta"], strict=True)) == r["dim"] // 2
                and (lab["answer"] != lab["donor"]) == lab["changed"],
                f"partial donor contract {r['id']}",
            )
        if r["bank"] == "M4_drift":
            before_proof = np.array(
                [[int_keys(x).get(j, 0) for j in range(8)] for x in lab["configs"][:8]], dtype=np.int64
            )
            earlier = (before_proof.T @ np.asarray(lab["ratings"][:8], dtype=np.int64)) // 8
            check(
                np.count_nonzero(earlier != theta) == 4
                and bool(earlier[diff[0]] != theta[diff[0]]) == lab["changed"],
                f"half-drift contract {r['id']}",
            )
            p1_margin = sum(int(earlier[j]) * (a[j] - b[j]) for j in a)
            check(X.CHOICES[int(p1_margin < 0)] == lab["phase1_answer"], f"phase1_answer mismatch {r['id']}")
            sw = exam["shock_worlds"][r["world"]]
            check(len(sw["shock_immediate"]) == 9 and len(sw["shock_recover2"]) == 11, "shock trajectory lengths")
        if r["bank"] == "C2_abstain":
            twin = lookup[lab["mirror"]]
            check(
                r["q"] == twin["q"] and r["world"] == twin["world"] and r["empty"] != twin["empty"],
                f"C2 identical inputs contract {r['id']}",
            )
        solved[r["id"]] = answer
    return solved


def audit_bootstrap(rows, a, b):
    """Independent 10,000-draw paired cluster bootstrap implementation."""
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
    sum_diff = np.zeros(X.DRAWS, dtype=np.float64)
    sum_size = np.zeros(X.DRAWS, dtype=np.float64)
    for grp in (strata[k] for k in sorted(strata)):
        draw = rng.integers(len(grp), size=(X.DRAWS, len(grp)))
        sum_diff += np.take([sum(v) for v in grp], draw).sum(axis=-1)
        sum_size += np.take([len(v) for v in grp], draw).sum(axis=-1)
    diffs = [v for vals in cluster.values() for v in vals]
    return dict(
        n=len(diffs),
        clusters=len(cluster),
        draws=X.DRAWS,
        delta=sum(diffs) / len(diffs),
        ci95=np.percentile(sum_diff / sum_size, [2.5, 97.5]).tolist(),
    )


def independent_cases(exam, labels, solved, b2, b3, seed2):
    source = X.B.historical_hits()
    wire_by_id = {rec["id"]: rec for rec in b3["records"] if rec["eval_group"] == "exam"}
    out = []
    for row in exam["cases"]:
        key = row["id"]
        lab = labels[key]
        hits = {"analytic": int(solved[key] == lab["answer"])}
        for wname, raw in wire_by_id[key]["answers"].items():
            hits[wname] = int(raw["text"].strip(" \n\t「」。.，！!") == lab["answer"])
        subsets = [(arm, bank[key]) for arm, bank in b2["exam"].items() if key in bank]
        extra = seed2["exam"][seed2["winner"]]
        if key in extra:
            subsets.append(("seed2", extra[key]))
        for arm, scores in subsets:
            for cond, vals in scores.items():
                ref = lab["donor" if cond == "donor" else "answer"]
                hits[f"{arm}/{cond}"] = int(X.CHOICES[int(vals[1] > vals[0])] == ref)
            if "donor" in scores:
                hits[f"{arm}/joint"] = int(hits[f"{arm}/own"] and hits[f"{arm}/donor"])
        if row["bank"] == "T1_sealed_63d":
            hits |= source[key]
        out.append(dict(
            id=key,
            bank=row["bank"],
            dim=row["dim"],
            mirror=lab["mirror"],
            cluster=lab["cluster"],
            changed=lab.get("changed"),
            first8=row.get("first8", False),
            same_bag=row.get("same_bag"),
            gold=lab["answer"],
            scores=lab["scores"],
            margins=dict(subsets),
            hits=hits,
        ))
    return out


def verify_b2_selection(ev, *, expect_three_arms=True):
    if expect_three_arms:
        check(set(ev["dev_checkpoints"]) == set(X.ARMS), "missing write-side arms")
        check(ev["d_shuffle_mean_mismatch"] > 0.5, "D-shuffle mismatch too low")
    for arm, ckpts in ev["dev_checkpoints"].items():
        top = max(ckpts, key=lambda c: c["score"])
        check(ev["selected_step"][arm] == top["step"], f"checkpoint selection mismatch for {arm}")
        check(close(ev["selected_dev_score"][arm], top["score"]), f"selected dev score mismatch for {arm}")
        check(close(X.dev_selection_score(ev["dev_final"][arm]), top["score"]), f"dev_final mismatch for {arm}")
        for pt in ev["curves"][arm]:
            check(pt["grad_norm"] > 0 and math.isfinite(pt["main"]), f"invalid curve point {arm}")
    if expect_three_arms:
        expected_winner = max(("D-bind", "H-bind"), key=lambda a: (ev["selected_dev_score"][a], a == "D-bind"))
        check(ev["winner"] == expected_winner, "objective winner selection mismatch")
    st = ev["winner_stability"]
    check(
        st["turns"] == 1024 and st["state_bytes"] == O.STATE_BYTES
        and st["finite"] and st["bounded"] and st["zero_read_rate"] == 0.0
        and st["count_exact_cap"] is True and st["passed"] is True,
        "winner 1,024-turn stability failed",
    )


def audit(root, *, expect_smoke=None):
    nodes = static_scan()
    phases = tuple(p for p in X.PHASES if (root / (p + ".manifest.json")).is_file())
    check(phases == X.PHASES, f"incomplete phase chain: {phases}")
    chain = X.chain(root, phases)
    manifests = {p: X.read(root / f"{p}.manifest.json") for p in phases}
    peak_gib = max(m["peak_gib"] for m in manifests.values())
    check(
        peak_gib <= 11.5
        and all(m["oom"] == 0 and m.get("colab_cu", 0) == 0 and m["before"] == m["after"] == X.BASE
                for m in manifests.values()),
        "manifest safety guardrail violation",
    )

    protocol = X.read(root / "protocol.json")
    smoke = protocol["smoke"]
    if expect_smoke is not None:
        check(smoke == expect_smoke, f"smoke flag mismatch: got {smoke}, expected {expect_smoke}")
    check(
        protocol["upstream"] == X.seals()
        and protocol["scripts"] == X.scripts()
        and protocol["base"] == X.BASE
        and protocol["seed"] == X.SEED
        and protocol["draws"] == X.DRAWS
        and protocol["state_bytes"] == O.STATE_BYTES
        and protocol["state_shape"] == list(O.STATE_SHAPE),
        "protocol seals/contracts mismatch",
    )

    exam, labels, plan = (X.read(root / f) for f in (X.PUBLIC, X.LABELS, X.TRAIN))
    solved = verify_exam_design(exam, labels, smoke)
    check(
        protocol["counts"] == dict(Counter(r["bank"] for r in exam["cases"]))
        and protocol["analytic"] == {"passed": len(solved), "total": len(solved)},
        "protocol counts/analytic mismatch",
    )

    # Regenerate exam & verify exact match + zero leakage replay
    regen_exam, regen_labels = X.exam_material(smoke)
    check(
        json.dumps(regen_exam, ensure_ascii=False) == json.dumps(exam, ensure_ascii=False)
        and json.dumps(regen_labels, ensure_ascii=False) == json.dumps(labels, ensure_ascii=False),
        "sealed exam regeneration mismatch",
    )
    leak = X.leakage_check(exam, plan)
    check(leak["violations"] == 0 and close(leak, protocol["leakage"]), "leakage replay mismatch")

    b1, b2, b3, seed2 = (X.read(root / name) for name in (X.B1, X.B2, X.B3, X.SEED2))
    check(b1["passed"] is True and b1["arch"]["passed"] is True, "b1 stability gate not passed")
    verify_b2_selection(b2, expect_three_arms=True)
    verify_b2_selection(seed2, expect_three_arms=False)
    check(
        b2["winner"] == seed2["winner"]
        and b2["seed"] == X.SEED
        and seed2["seed"] == X.SEED + 161
        and b2["checkpoint_sha256"] == X.sha(root / X.OP)
        and b3["projector_sha256"] == X.sha(root / X.PROJECT),
        "seed/winner/checkpoint fingerprint mismatch",
    )

    # Independently recompute 256 KiB character 6-gram baseline from public exam
    g6_exam, g6_shock, g6_bytes = X.eval_char_6gram(exam)
    check(
        g6_bytes == 262144
        and b2["char_6gram_bytes"] == 262144
        and close(g6_exam, b2["exam"]["char_6gram_256k"], tol=1e-6)
        and close(g6_shock, b2["shock"]["char_6gram_256k"], tol=1e-6),
        "char_6gram_256k independent recomputation mismatch",
    )

    # Verify calibration strictly from train split, wire_meta consistency, profile bytes, and cold parity
    wire_meta = X.read(root / X.WIRE_META)
    check(
        wire_meta["layer"] == X.INJECT_LAYER
        and wire_meta["mode"] == "P-scalar-rbf"
        and wire_meta["winner"] == b2["winner"]
        and close(wire_meta["c"], b3["fit"]["calibration"]["c"])
        and b3["fit"]["calibration"]["source"] == "65c selected operator train split only",
        "wire calibration/meta contract mismatch",
    )
    for d in b3["profile"].values():
        check(d["state_bytes"] == O.STATE_BYTES and d["persisted_bytes"] >= O.STATE_BYTES, "profile bytes mismatch")

    verify = X.read(root / "cold.json")
    jobs = X.read(root / X.PARITY_JOBS)
    check(
        verify["zero_max_abs"] == 0.0
        and set(verify["predictions"]) == {j["id"] for j in jobs}
        and len(jobs) == len(X.BANKS),
        "cold parity coverage mismatch",
    )
    states = load_file(str(root / X.STATES))
    check(
        all(x.dtype == torch.bfloat16 and tuple(x.shape) == O.STATE_SHAPE for x in states.values()),
        "cold state serialization geometry",
    )
    ctrl = verify["controls"]
    check(
        all(ctrl["reset"].values()) and all(ctrl["swap"].values())
        and ctrl["update_read_exact"] is True and ctrl["neural_disable_zero"] is True,
        "4-interface control verification failed",
    )

    cold = X.exact_cold(root, b3)
    check(cold["max_abs"] == 0.0 and cold["zero_max_abs"] == 0.0, "hot/cold or zero neutrality failed")

    # Independent case table & aggregate / bootstrap / permutation / gate recomputation
    table = independent_cases(exam, labels, solved, b2, b3, seed2)
    check(close(X.read(root / "case_scores.json"), table, tol=1e-9), "case_scores.json recomputation mismatch")
    report = X.report_metrics(table, b1, b2, b3, seed2, cold, labels, compare=audit_bootstrap)
    check(close(X.read(root / "result.json"), report, tol=1e-9), "result.json recomputation mismatch")

    print(
        f"AUDIT_OK 4B-65c phases={len(chain)} cases={len(table)} static_nodes={nodes} "
        f"violations=0 analytic=1.0 hot_cold={cold['count']}/{cold['count']} "
        f"max_abs={cold['max_abs']} zero_max_abs={cold['zero_max_abs']} "
        f"peak_gib={peak_gib:.3f} oom=0 colab_cu=0 bootstrap={X.DRAWS}",
        flush=True,
    )


def cpu_unit_tests():
    """Fast CPU-only contract tests for operator, projector, 4-interface adapter, 6-gram, permutation & blind guards."""
    t0 = time.perf_counter()
    nodes = static_scan()
    torch.set_num_threads(2)
    torch.manual_seed(X.SEED)
    hidden = 64
    mu = torch.randn(len(O.UNIQUE_LAYERS), hidden)
    torch.manual_seed(X.SEED + 1)
    op_d = O.ExperienceOperator65c(mu, delta=True, seed=653211)
    torch.manual_seed(X.SEED + 1)
    op_h = O.ExperienceOperator65c(mu, delta=False, seed=653211)
    check(
        [(n, p.numel()) for n, p in op_d.named_parameters()]
        == [(n, p.numel()) for n, p in op_h.named_parameters()],
        "CPU D-bind/H-bind param mismatch",
    )
    xs = tuple(torch.randn(1, 14, hidden) for _ in O.UNIQUE_LAYERS)
    ys = tuple(torch.randn(1, 6, hidden) for _ in O.UNIQUE_LAYERS)
    mx = torch.tensor([[True] * 12 + [False, False]])
    my = torch.tensor([[True] * 5 + [False]])

    for name, op in (("D-bind", op_d), ("H-bind", op_h)):
        blank = op.initial(1, "cpu")
        check(tuple(blank.shape) == (1, *O.STATE_SHAPE) and blank.numel() * blank.element_size() == O.STATE_BYTES, "shape")
        z_r = op.read(blank, xs, mx)
        check(int(z_r.count_nonzero()) == 0 and float(op.predict(z_r).detach().abs().max()) == 0.0, f"{name} S=0 exact")
        proj = O.ProjectorV2("P-scalar-rbf", 0.5, [0.5] * 32, 1.0, hidden=hidden)
        z_opt = X.option_tuple(op, z_r)
        check(int(proj.increments(z_opt, z_opt).count_nonzero()) == 0, "ProjectorV2 S=0 exact")
        # Padding invariance
        xs_pad = tuple(torch.cat((x[:, :12], torch.full_like(x[:, 12:], 9.0)), dim=1) for x in xs)
        ys_pad = tuple(torch.cat((y[:, :5], torch.full_like(y[:, 5:], -9.0)), dim=1) for y in ys)
        out1 = op.update(blank, xs, mx, ys, my)
        out2 = op.update(blank, xs_pad, mx, ys_pad, my)
        check(torch.equal(out1, out2), f"{name} padding invariance")
        check(torch.equal(out1, load_bytes(serialize({"t": out1.contiguous()}))["t"]), f"{name} BF16 roundtrip")
        X.adapter_4interface_trial(op, torch.device("cpu"))

    # Exact paired permutation test sanity
    p_all_pos = X.exact_paired_permutation_p([1.0, 1.0, 1.0, 1.0])
    check(abs(p_all_pos - 2.0 / 16.0) < 1e-12, f"exact permutation p mismatch: {p_all_pos}")
    p_sym = X.exact_paired_permutation_p([1.0, -1.0, 0.5, -0.5])
    check(abs(p_sym - 1.0) < 1e-12, f"exact permutation zero-sum p mismatch: {p_sym}")

    # Blind-path subprocess guard tests + prepare --smoke
    with tempfile.TemporaryDirectory(prefix="65c-cpu-") as tmp:
        root = Path(tmp)
        for phase in ("b1_stability_check", "b2_train_eval", "cold_verify"):
            subprocess.run(
                [sys.executable, "-B", "-X", "utf8", __file__, "--blind-test", phase, "--run-dir", str(root)],
                check=True,
            )
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(X.ROOT / "stage2_route2_65c.py"),
             "--phase", "prepare", "--smoke", "--run-dir", str(root)],
            check=True,
        )
        exam, labels = X.read(root / X.PUBLIC), X.read(root / X.LABELS)
        solved = verify_exam_design(exam, labels, True)
        check(len(solved) == len(exam["cases"]), "smoke design verify")

    print(
        f"CPU_CHECK_OK 4B-65c static_nodes={nodes} blind_phases=3 smoke_cases={len(solved)} "
        f"seconds={time.perf_counter()-t0:.2f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument(
        "--blind-test",
        choices=("b1_stability_check", "b2_train_eval", "cold_verify"),
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    if args.blind_test:
        _, n, _ = X.blind(args.run_dir.resolve(), args.blind_test)
        check(n == X.expected_blocked(args.blind_test), "unexpected blind probe count")
        print(f"CPU_BLIND_OK {args.blind_test} probes={n}", flush=True)
    elif args.cpu_only:
        cpu_unit_tests()
    elif args.run_dir:
        audit(args.run_dir.resolve(), expect_smoke=(True if args.smoke else None))
    else:
        parser.error("use --cpu-only or --run-dir")


if __name__ == "__main__":
    main()
