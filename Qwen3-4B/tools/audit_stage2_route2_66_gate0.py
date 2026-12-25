"""Independent read-only evidence audit and CPU contract verification for 4B-66-gate0."""

import argparse
import ast
from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True

import torch
from safetensors.torch import load as load_bytes, load_file, save as serialize

import audit_stage2_route2_65c as A65c
import audit_stage2_route2_65d as A65d
import exp_operator_66_gate0 as O
import stage2_route2_65b as B
import stage2_route2_65c as C65
import stage2_route2_65d as D65
import stage2_route2_65e as E65
import stage2_route2_66_gate0 as X

check = X.check
close = A65c.close


def static_scan_66_gate0():
    """Strict AST static scan verifying exp_operator_65c.py and exp_operator_66_gate0.py are 100% tensor-only."""
    nodes_65c = A65c.static_scan()
    op_path = Path(O.__file__)
    src = op_path.read_text("utf-8")
    check(all(ord(ch) < 128 for ch in src), "non-ASCII character in exp_operator_66_gate0.py")
    tree = ast.parse(src)
    legal_imports = {"contextlib", "math", "torch", "torch.nn", "exp_operator_65c"}
    allowed_attrs = {
        "Linear", "MODES", "Module", "Parameter", "__init__", "_match_proto_fam", "any", "argmax",
        "as_tensor", "autocast", "banks", "bool", "c", "c_z", "cat", "centered_keys", "centers",
        "clamp_max", "clamp_min", "clone", "copy_", "cos_init", "cosine_similarity", "delta", "detach",
        "device", "down", "dtype", "einsum", "exp", "expand", "expand_as", "expm1", "fam_bias", "fam_w_cos",
        "fam_w_tau", "familiarity", "features", "fill_", "flatten", "float", "float32", "g", "gather",
        "has_sigma2", "increments_k", "init", "lerp_", "linspace", "log", "masked_fill", "mean", "min",
        "mode", "no_grad", "norm", "normal_", "normalize", "one_hot", "ones", "prior_beta", "rates",
        "raw_alpha", "raw_key_features", "read_raw_with_fam", "read_with_fam", "register_buffer",
        "register_forward_hook", "remove", "running_mu", "running_sigma2", "scatter_add", "shape",
        "sigmoid", "silu", "softplus", "square", "squeeze", "stack", "sum", "tanh", "tau_init",
        "tensor", "to", "training", "type", "unsqueeze", "up", "values", "weight", "where",
        "zeros_like",
    }
    allowed_literals = {
        "Tensor-only 66 Gate-0 module: zero-byte crow Bayesian prototype routing/familiarity and zero-[M] K-agnostic ProjectorV4.",
        "Zero-byte crow variance/age tracking with Bayesian count-prior routing and single-option familiarity.",
        "Zero-[M] K-agnostic 1-token span-end option projector with single-option familiarity gate and S=0 exact zero.",
        "P-span-end-v4",
        "bghkv,bghk->bghv",
        "c", "c_z", "centers", "tau_init", "cos_init",
        "positive parameter required", "projector mode",
    }
    forbidden_names = {
        "eval", "exec", "compile", "open", "globals", "locals", "getattr", "setattr",
        "__import__", "vars", "input", "chr", "ord", "re", "json", "os", "Path", "sys",
        "hashlib", "subprocess", "tokenizer", "encode", "decode",
    }
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.Import):
            check(all(n.name in legal_imports and n.asname is None for n in node.names), "66-gate0 operator imports")
        elif isinstance(node, ast.ImportFrom):
            check(
                node.level == 0 and node.module in legal_imports and all(n.name != "*" for n in node.names),
                f"66-gate0 operator import-from {node.module}",
            )
        elif isinstance(node, ast.Attribute):
            check(node.attr in allowed_attrs, f"unexpected 66-gate0 attribute: {node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            check(node.value in allowed_literals, f"unexpected 66-gate0 literal: {node.value!r}")
        elif isinstance(node, ast.Name):
            check(
                node.id not in forbidden_names and not node.id.startswith("__"),
                f"unsafe 66-gate0 name: {node.id}",
            )
    funcs = {n.name: tuple(a.arg for a in n.args.args) for n in nodes if isinstance(n, ast.FunctionDef)}
    check(
        funcs["update_raw"] == ("self", "state", "raw", "pooled", "value")
        and funcs["read_raw_with_fam"] == ("self", "state", "raw")
        and funcs["read_with_fam"] == ("self", "state", "x", "mask")
        and funcs["read_raw"] == ("self", "state", "raw")
        and funcs["read"] == ("self", "state", "x", "mask")
        and funcs["familiarity"] == ("self", "tau_min", "cos_dist", "active")
        and funcs["features"] == ("self", "e", "score", "axes", "tau_min", "cos_dist", "active")
        and funcs["forward"] == ("self", "option")
        and funcs["increments_k"] == ("self", "options")
        and funcs["increments"] == ("self", "a", "b")
        and funcs["inject"] == ("self", "layer", "options", "sites"),
        f"66-gate0 information-flow signature mismatch: {funcs}",
    )
    return nodes_65c, len(nodes)


def independent_cases_v4(exam, labels, solved, b2, b3, seed2):
    source = B.historical_hits()
    wire_by_id = {rec["id"]: rec for rec in b3["records"] if rec["eval_group"] == "exam"}
    out = []
    for row in exam["cases"]:
        key = row["id"]
        lab = labels[key]
        hits = {"analytic": int(solved[key] == lab["answer"])}
        for wname, raw in wire_by_id[key]["answers"].items():
            hits[wname] = int(raw["text"].strip(" \n\t「」。.，！!") == lab["answer"])
        subsets = [(arm, bank[key]) for arm, bank in b2["exam"].items() if key in bank]
        extra_s2 = seed2["exam"][seed2["winner"]]
        if key in extra_s2:
            subsets.append(("seed2", extra_s2[key]))
        extra_op66 = b3["op66_state_exam"]["D-bind-op66"]
        if key in extra_op66:
            subsets.append(("D-bind-op66", extra_op66[key]))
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


def verify_b3_66_gate0(b3, smoke):
    fit = b3["fit"]
    check(
        fit["layer"] == X.INJECT_LAYER
        and fit["mode"] == X.PROJ_MODE
        and fit["selection_policy"] == "cooled_window_dev_ood_8mode_acc_minus_0.05_ce_loss"
        and fit["calibration"]["source"] == "66-gate0 pinned D-bind train unique options + train cross-world decoys only"
        and fit["params"] < 700_000
        and b3["prompt_equals_zero_mem"] is True
        and b3["hot_zero_vs_bare_max_abs"] == 0.0,
        "66-gate0 b3 metadata/contract mismatch",
    )
    top = max(fit["dev_history"], key=lambda r: r["dev_select_score"])
    check(fit["best_step"] == top["step"] and close(fit["best_dev_score"], top["dev_select_score"]), "b3 dev selection")
    pre = fit["pretraining_diagnostics"]
    check(
        "train_familiarity" in pre and "dev_familiarity" in pre
        and "dev_oneshot_new_topic" in pre and "synthetic_routing" in pre,
        "missing pretraining diagnostics",
    )
    if not smoke:
        check(all(r["lr"] <= 1.2e-4 for r in fit["dev_history"]), "non-cooled checkpoint evaluated")
        ts = fit["train_strata"]
        check(ts["max_pair_reuse"] <= 2, f"train pair reuse exceeded cap: {ts['max_pair_reuse']}")
        core_cells = (
            "small_diff/both_pos", "middle_diff/both_pos", "large_diff/both_pos",
            "small_diff/both_neg", "middle_diff/both_neg", "large_diff/both_neg",
            "middle_diff/opposite", "large_diff/opposite",
        )
        check(all(ts["available_cells"][k] >= 30 for k in core_cells), f"starved core train cell: {ts['available_cells']}")
        for s_tag, (na, nb) in ts["ab_balance_by_sign"].items():
            check(abs(na - nb) <= 1, f"imbalanced A/B orientation in {s_tag}: {na} vs {nb}")
        check(
            set(fit["mode_counts"].keys()) == set(X.MODES_6)
            and sum(fit["mode_counts"].values()) == 800,
            f"unexpected 6-mode counts: {fit['mode_counts']}",
        )
    check(fit["dev_score_range"]["pct_s_eff_gt_3"] == 0.0, "dev s_eff exceeded 3.0")
    for bk, rstats in b3["sealed_score_range"].items():
        check(rstats["pct_s_eff_gt_3"] == 0.0 and rstats["s_eff_abs_max"] < 3.0 + 1e-6, f"s_eff bound violated {bk}")


def audit(root, *, expect_smoke=None):
    nodes_65c, nodes_66 = static_scan_66_gate0()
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
        protocol["experiment"] == "4B-66-gate0"
        and protocol["upstream"] == X.seals()
        and protocol["scripts"] == X.scripts()
        and protocol["base"] == X.BASE
        and protocol["seed"] == X.SEED
        and protocol["draws"] == X.DRAWS
        and protocol["projector_mode"] == X.PROJ_MODE
        and close(protocol["prior_beta"], O.PRIOR_BETA)
        and protocol["pinned_winner"] == "D-bind"
        and protocol["pinned_winner_delta"] is True
        and protocol["pinned_selected_op_sha256"] == X.PIN_OP65D_WEIGHTS
        and protocol["state_bytes"] == O.STATE_BYTES
        and protocol["state_shape"] == list(O.STATE_SHAPE),
        "protocol seals/contracts mismatch",
    )

    exam, labels, plan = (X.read(root / f) for f in (X.PUBLIC, X.LABELS, X.TRAIN))
    solved = A65c.verify_exam_design(exam, labels, smoke)
    check(
        protocol["counts"] == dict(Counter(r["bank"] for r in exam["cases"]))
        and protocol["analytic"] == {"passed": len(solved), "total": len(solved)},
        "protocol counts/analytic mismatch",
    )

    regen_exam, regen_labels = C65.exam_material(smoke)
    check(
        json.dumps(regen_exam, ensure_ascii=False) == json.dumps(exam, ensure_ascii=False)
        and json.dumps(regen_labels, ensure_ascii=False) == json.dumps(labels, ensure_ascii=False),
        "sealed exam regeneration mismatch",
    )
    leak = D65.leakage_check_65d(exam, plan)
    check(leak["violations"] == 0 and close(leak, protocol["leakage"]), "leakage replay mismatch")

    b3 = X.read(root / X.B3)
    verify_b3_66_gate0(b3, smoke)
    check(b3["projector_sha256"] == X.sha(root / X.PROJECT), "projector fingerprint mismatch")

    wire_meta = X.read(root / X.WIRE_META)
    check(
        wire_meta["layer"] == X.INJECT_LAYER
        and wire_meta["mode"] == X.PROJ_MODE
        and wire_meta["winner"] == "D-bind"
        and wire_meta["pinned_selected_op_sha256"] == X.PIN_OP65D_WEIGHTS
        and close(wire_meta["c"], b3["fit"]["calibration"]["c"])
        and close(wire_meta["tau_init"], b3["fit"]["calibration"]["tau_init"])
        and close(wire_meta["cos_init"], b3["fit"]["calibration"]["cos_init"]),
        "wire_meta contract mismatch",
    )
    for d in b3["profile"].values():
        check(d["state_bytes"] == O.STATE_BYTES and d["persisted_bytes"] >= O.STATE_BYTES, "profile bytes mismatch")

    verify = X.read(root / "cold.json")
    jobs = X.read(root / X.PARITY_JOBS)
    check(
        verify["zero_max_abs"] == 0.0
        and verify["zero_vs_bare_max_abs"] == 0.0
        and verify["prompt_equals_zero_mem"] is True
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
    cold = X.exact_cold_v4(root, b3)
    check(
        cold["max_abs"] == 0.0 and cold["zero_max_abs"] == 0.0 and cold["zero_vs_bare_max_abs"] == 0.0,
        "hot/cold or zero neutrality failed",
    )

    b1 = X.read(X.OLD65D / C65.B1)
    b2_full = X.read(X.OLD65D / C65.B2)
    s2_full = X.read(X.OLD65D / C65.SEED2)
    b2, seed2 = E65.slice_write_side_for_exam(b2_full, s2_full, exam, labels)
    table = independent_cases_v4(exam, labels, solved, b2, b3, seed2)
    check(close(X.read(root / "case_scores.json"), table, tol=1e-9), "case_scores.json recomputation mismatch")
    report = X.report_metrics_66_gate0(table, b1, b2, b3, seed2, cold, labels, compare=A65c.audit_bootstrap)
    check(close(X.read(root / "result.json"), report, tol=1e-9), "result.json recomputation mismatch")

    g0 = report["gate0_checks"]
    g0_pass = sum(int(v) for k, v in g0.items() if k != "all_passed")
    g0_tot = sum(1 for k in g0 if k != "all_passed")
    print(
        f"AUDIT_OK 4B-66-gate0 phases={len(chain)} cases={len(table)} "
        f"static_nodes_65c={nodes_65c} static_nodes_66={nodes_66} "
        f"violations=0 analytic=1.0 hot_cold={cold['count']}/{cold['count']} "
        f"max_abs={cold['max_abs']} zero_max_abs={cold['zero_max_abs']} "
        f"zero_vs_bare={cold['zero_vs_bare_max_abs']} gate0={g0_pass}/{g0_tot} "
        f"peak_gib={peak_gib:.3f} oom=0 colab_cu=0 bootstrap={X.DRAWS}",
        flush=True,
    )


def cpu_unit_tests():
    """Fast CPU-only contract tests for ExperienceOperator66Gate0, ProjectorV4, K=1/2/3, routing & blind guards."""
    t0 = time.perf_counter()
    nodes_65c, nodes_66 = static_scan_66_gate0()
    torch.set_num_threads(2)
    torch.manual_seed(X.SEED)
    hidden = 64

    # 1) ProjectorV4 K=1, 2, 3 injection exactness, S=0 bit-for-bit zero, single-option independence, 0-score preservation
    proj = O.ProjectorV4(X.PROJ_MODE, 0.5, [0.5] * 32, 1.0, 1.75, 0.50, hidden=hidden).eval()
    Bsz = 2
    ze = torch.zeros(Bsz, O.FEATURES)
    zs = torch.zeros(Bsz)
    za = torch.zeros(Bsz, 32)
    zt = torch.zeros(Bsz)
    zc = torch.zeros(Bsz)
    zact = torch.zeros(Bsz, dtype=torch.bool)
    zopt = (ze, zs, za, zt, zc, zact)

    class DummyLayer(torch.nn.Module):
        def forward(self, x):
            return x

    layer = DummyLayer()
    base_h = torch.randn(Bsz, 16, hidden, dtype=torch.bfloat16)
    for k in (1, 2, 3):
        opts_z = tuple(zopt for _ in range(k))
        dz = proj.increments_k(opts_z)
        check(tuple(dz.shape) == (Bsz, k, hidden) and int(dz.count_nonzero()) == 0, f"K={k} S=0 nonzero")
        sites = torch.tensor([[3 + 3 * j for j in range(k)] for _ in range(Bsz)], dtype=torch.long)
        with proj.inject(layer, opts_z, sites):
            out_z = layer(base_h)
        check(torch.equal(out_z.view(torch.int16), base_h.view(torch.int16)), f"K={k} S=0 scatter bit mismatch")
        # Non-zero K-option injection affects ONLY target site indices and exact delta
        opts_nz = tuple(
            (
                torch.randn(Bsz, O.FEATURES),
                torch.randn(Bsz),
                torch.randn(Bsz, 32),
                torch.full((Bsz,), 0.9),
                torch.full((Bsz,), 0.25),
                torch.ones(Bsz, dtype=torch.bool),
            )
            for _ in range(k)
        )
        dnz = proj.increments_k(opts_nz)
        check(tuple(dnz.shape) == (Bsz, k, hidden) and int(dnz.count_nonzero()) > 0, f"K={k} nonzero delta expected")
        with proj.inject(layer, opts_nz, sites):
            out_nz = layer(base_h)
        # Verify untouched positions are exact bit-equal and decode step (seq_len=1) is untouched
        touched = set(sites[0].tolist())
        for pos in range(16):
            if pos not in touched:
                check(torch.equal(out_nz[:, pos, :], base_h[:, pos, :]), f"K={k} leaked to site {pos}")
        step1_h = torch.randn(Bsz, 1, hidden, dtype=torch.bfloat16)
        with proj.inject(layer, opts_nz, sites):
            out_s1 = layer(step1_h)
        check(torch.equal(out_s1, step1_h), f"K={k} modified decode step seq_len=1")

    # Strict single-option independence: perturbing option B changes option A by exact 0.0 bit-for-bit!
    opt_a = (
        torch.randn(Bsz, O.FEATURES), torch.tensor([0.3, -0.7]), torch.randn(Bsz, 32),
        torch.tensor([1.0, 1.1]), torch.tensor([0.25, 0.28]), torch.ones(Bsz, dtype=torch.bool),
    )
    opt_b1 = (
        torch.randn(Bsz, O.FEATURES), torch.tensor([0.8, 0.2]), torch.randn(Bsz, 32),
        torch.tensor([0.9, 1.2]), torch.tensor([0.22, 0.30]), torch.ones(Bsz, dtype=torch.bool),
    )
    opt_b2 = (
        torch.randn(Bsz, O.FEATURES) * 50.0, torch.tensor([-999.0, 999.0]), torch.randn(Bsz, 32) * 50.0,
        torch.tensor([9.9, 0.1]), torch.tensor([1.9, 0.01]), torch.tensor([False, True]),
    )
    inc1 = proj.increments(opt_a, opt_b1)
    inc2 = proj.increments(opt_a, opt_b2)
    check(torch.equal(inc1[:, 0, :], inc2[:, 0, :]), "single-option independence violated!")
    check(not torch.equal(inc1[:, 1, :], inc2[:, 1, :]), "option B perturbation had no effect")

    # Neutral 0-score in-domain preservation vs decoy suppression
    opt_zero_ind = (
        torch.randn(1, O.FEATURES), torch.zeros(1), torch.randn(1, 32),
        torch.tensor([1.0]), torch.tensor([0.25]), torch.ones(1, dtype=torch.bool),
    )
    opt_zero_dec = (
        opt_zero_ind[0], opt_zero_ind[1], opt_zero_ind[2],
        torch.tensor([3.5]), torch.tensor([0.85]), torch.ones(1, dtype=torch.bool),
    )
    d_ind = proj(opt_zero_ind)
    d_dec = proj(opt_zero_dec)
    check(float(d_ind.detach().norm()) > 5.0 * float(d_dec.detach().norm()) > 0.0, "neutral 0-score in-domain vs decoy check failed")

    # 2) ExperienceOperator66Gate0 crow 0-byte layout, sigma2/age updates, S=0 neutrality, 4-interface adapter
    mu = torch.randn(len(O.UNIQUE_LAYERS), hidden)
    op = O.ExperienceOperator66Gate0(mu, delta=True, seed=653211).eval()
    op.running_sigma2.fill_(13.541)
    blank = op.initial(1, "cpu")
    check(
        tuple(blank.shape) == (1, *O.STATE_SHAPE)
        and blank.numel() * blank.element_size() == O.STATE_BYTES == 282624,
        "STATE_BYTES/SHAPE mismatch",
    )
    xs = tuple(torch.randn(1, 14, hidden) for _ in O.UNIQUE_LAYERS)
    ys = tuple(torch.randn(1, 6, hidden) for _ in O.UNIQUE_LAYERS)
    mx = torch.tensor([[True] * 12 + [False, False]])
    my = torch.tensor([[True] * 5 + [False]])
    z_ro, z_tau, z_cos, z_act = op.read_with_fam(blank, xs, mx)
    check(
        int(z_ro.count_nonzero()) == 0 and float(z_tau.abs().max()) == 0.0
        and float(z_cos.abs().max()) == 0.0 and not bool(z_act.any()),
        "ExperienceOperator66Gate0 S=0 exact neutrality failed",
    )
    # Write 1 turn -> claims slot 0 with count=1, sigma2=running_sigma2, age=0
    st1 = op.update(blank, xs, mx, ys, my)
    crow1 = st1[0, 0, 0, O.WIDTH + O.N_PROTOS, :].float()
    check(
        crow1[0].item() == 1.0 and crow1[1:4].sum().item() == 0.0
        and abs(crow1[4].item() - 13.541) < 0.2 and crow1[8:12].sum().item() == 0.0,
        f"crow after 1st write unexpected: {crow1[:12].tolist()}",
    )
    # Write 2nd identical turn -> updates slot 0: count=2, sigma2 drops to ~0.5*13.541, age=0
    st2 = op.update(st1, xs, mx, ys, my)
    crow2 = st2[0, 0, 0, O.WIDTH + O.N_PROTOS, :].float()
    check(
        crow2[0].item() == 2.0 and abs(crow2[4].item() - 0.5 * 13.541) < 0.25 and crow2[8].item() == 0.0,
        f"crow after 2nd write unexpected: {crow2[:12].tolist()}",
    )
    # Write far-away turn -> claims slot 1: count=[2,1,0,0], sigma2[1]=13.541, age=[1,0,0,0]
    raw_far = torch.randn(1, len(O.BANKS), O.HEADS, O.WIDTH) * 5.0
    p_dummy, v_dummy = op.feedback_features(ys, my)
    st3 = op.update_raw(st2, raw_far, p_dummy, v_dummy)
    crow3 = st3[0, 0, 0, O.WIDTH + O.N_PROTOS, :].float()
    check(
        crow3[0].item() == 2.0 and crow3[1].item() == 1.0
        and abs(crow3[5].item() - 13.541) < 0.2
        and crow3[8].item() == 1.0 and crow3[9].item() == 0.0,
        f"crow after 3rd (new slot) write unexpected: {crow3[:12].tolist()}",
    )
    # Padding invariance + BF16 roundtrip + 4-interface adapter
    xs_pad = tuple(torch.cat((x[:, :12], torch.full_like(x[:, 12:], 9.0)), dim=1) for x in xs)
    ys_pad = tuple(torch.cat((y[:, :5], torch.full_like(y[:, 5:], -9.0)), dim=1) for y in ys)
    check(torch.equal(op.update(blank, xs, mx, ys, my), op.update(blank, xs_pad, mx, ys_pad, my)), "padding invariance")
    check(torch.equal(st3, load_bytes(serialize({"t": st3.contiguous()}))["t"]), "BF16 roundtrip")
    C65.adapter_4interface_trial(op, torch.device("cpu"))

    # 3) Synthetic routing verification: [8, 1, 0, 0] 1-shot new topic vs [1, 6, 1, 0] outlier protection
    sdiag = X.synthetic_routing_diagnostic()
    check(
        sdiag["oneshot_8_1"]["old_ge2_new_topic_to_slot1"] == 0.0
        and sdiag["oneshot_8_1"]["new_bayes_new_topic_to_slot1"] >= 0.95
        and sdiag["oneshot_8_1"]["new_bayes_old_topic_to_slot0"] >= 0.95
        and sdiag["outlier_1_6_1"]["new_bayes_main_protected"] >= 0.95,
        f"synthetic routing diagnostic failed: {sdiag}",
    )

    # 4) Tokenizer span_end_sites test for K=1, 2, 3 (zero-[M], exact reader.prompt equality)
    from types import SimpleNamespace
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(B.D.MODEL)

    def fake_prompt(q):
        return tk.apply_chat_template(
            [{"role": "system", "content": B.SYS}, {"role": "user", "content": q}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
        )

    fake_reader = SimpleNamespace(tk=tk, prompt=fake_prompt)
    q1 = "方案甲采用「甲壳为青瓷、内托为松木」。请评估。"
    q2 = "方案甲采用「甲壳为青瓷、内托为松木」。方案乙采用「甲壳为白釉、内托为竹片」。只答一项。"
    q3 = "方案甲采用「甲壳为青瓷」。方案乙采用「甲壳为白釉」。方案丙采用「甲壳为赤铜」。只答一项。"
    ids1, s1 = X.span_end_sites(fake_reader, q1, ("甲壳为青瓷、内托为松木",))
    ids2, s2 = X.span_end_sites(fake_reader, q2, ("甲壳为青瓷、内托为松木", "甲壳为白釉、内托为竹片"))
    ids3, s3 = X.span_end_sites(fake_reader, q3, ("甲壳为青瓷", "甲壳为白釉", "甲壳为赤铜"))
    check(len(s1) == 1 and len(s2) == 2 and len(s3) == 3, "K=1/2/3 span_end_sites count mismatch")
    check(ids1 == fake_prompt(q1) and ids2 == fake_prompt(q2) and ids3 == fake_prompt(q3), "prompt mismatch")

    # 5) Blind-path subprocess guards + prepare --smoke
    with tempfile.TemporaryDirectory(prefix="66-gate0-cpu-") as tmp:
        root = Path(tmp)
        for phase in ("b3_wire_eval", "cold_verify"):
            subprocess.run(
                [sys.executable, "-B", "-X", "utf8", __file__, "--blind-test", phase, "--run-dir", str(root)],
                check=True,
            )
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(X.ROOT / "stage2_route2_66_gate0.py"),
             "--phase", "prepare", "--smoke", "--run-dir", str(root)],
            check=True,
        )
        exam, labels = X.read(root / X.PUBLIC), X.read(root / X.LABELS)
        solved = A65c.verify_exam_design(exam, labels, True)
        check(len(solved) == len(exam["cases"]), "smoke design verify")

    print(
        f"CPU_CHECK_OK 4B-66-gate0 static_nodes_65c={nodes_65c} static_nodes_66={nodes_66} "
        f"oneshot_old={sdiag['oneshot_8_1']['old_ge2_new_topic_to_slot1']:.2f} "
        f"oneshot_new={sdiag['oneshot_8_1']['new_bayes_new_topic_to_slot1']:.2f} "
        f"outlier_prot={sdiag['outlier_1_6_1']['new_bayes_main_protected']:.2f} "
        f"blind_phases=2 smoke_cases={len(solved)} seconds={time.perf_counter()-t0:.2f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--blind-test", choices=("b3_wire_eval", "cold_verify"), help=argparse.SUPPRESS)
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
