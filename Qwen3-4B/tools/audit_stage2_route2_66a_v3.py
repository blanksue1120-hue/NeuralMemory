"""Independent read-only evidence audit and CPU contract verification for Stage 4B-66a-v3."""

import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True

import torch
from safetensors.torch import load as load_bytes, load_file, save as serialize
from transformers import AutoTokenizer

import audit_stage2_route2_65c as A65c
import audit_stage2_route2_66a_v2 as A66aV2
import exp_operator_66 as O66
import exp_operator_66a_reader as R66a
import exp_operator_66a_reader_v2 as R66aV2
import stage2_route2_66a_v3 as X

check = X.check
close = A65c.close


def static_scan_exp_operator_66a_reader_v2():
    """Strict pure-tensor ASCII AST audit of new exp_operator_66a_reader_v2.py (ZERO top2/argsort/sort/argmax/kthvalue!)."""
    rd_path = Path(R66aV2.__file__)
    src = rd_path.read_text("utf-8")
    check(all(ord(ch) < 128 for ch in src), "non-ASCII character in exp_operator_66a_reader_v2.py")
    tree = ast.parse(src)
    legal_imports = {
        "contextlib", "math", "torch", "torch.nn",
        "exp_operator_65c", "exp_operator_66", "exp_operator_66a_reader",
    }
    allowed_attrs = {
        "Linear", "Module", "ModuleList", "Parameter", "__init__", "_record_layer_telemetry",
        "amax", "append", "apply_layer", "as_tensor", "autocast", "bool", "c", "cat", "centers",
        "clamp", "clamp_min", "clear", "clip_rel", "cos_init", "detach", "device", "down", "dtype",
        "effective_gate", "empty", "exist_cap", "exist_dirs", "exist_gamma", "existence_trace",
        "exp", "expand_as", "expm1", "fam_bias", "fam_w_cos", "fam_w_tau", "familiarity",
        "float", "float32", "full", "gather", "hidden", "init", "inject_layers", "layer_delta",
        "layer_gains", "linspace", "log", "maximum", "ndim", "norm", "normal_", "normalize",
        "ones", "prepare_read", "presence", "raw_alpha", "raw_exist_eps", "read_seq_from_single_state",
        "register_buffer", "register_forward_hook", "rel_cap", "release_lambda", "release_tau",
        "remove", "running_sigma2", "scan_sequence", "shape", "sigmoid", "silu", "softplus",
        "square", "stack", "tanh", "tau_init", "tensor", "to", "trunk_features", "type",
        "unsqueeze", "up_layers", "weight", "where", "zeros", "zeros_like",
    }
    forbidden_names = {
        "eval", "exec", "compile", "open", "globals", "locals", "getattr", "setattr",
        "__import__", "vars", "input", "chr", "ord", "re", "json", "os", "Path", "sys",
        "hashlib", "subprocess", "tokenizer", "encode", "decode",
        "argsort", "topk", "sort", "top2", "kthvalue", "argmax",
    }
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.Import):
            check(all(n.name in legal_imports and n.asname is None for n in node.names), "66a reader_v2 imports")
        elif isinstance(node, ast.ImportFrom):
            check(
                node.level == 0 and node.module in legal_imports and all(n.name != "*" for n in node.names),
                f"66a reader_v2 import-from {node.module}",
            )
        elif isinstance(node, ast.Attribute):
            check(
                node.attr in allowed_attrs and node.attr not in forbidden_names,
                f"unexpected 66a reader_v2 attr: {node.attr}",
            )
        elif isinstance(node, ast.Name):
            check(
                node.id not in forbidden_names and not node.id.startswith("__"),
                f"unsafe 66a reader_v2 name: {node.id}",
            )
    funcs = {n.name: tuple(a.arg for a in n.args.args) for n in nodes if isinstance(n, ast.FunctionDef)}
    check(
        funcs["scan_read_single_pass_v2"] == ("operator", "read_hidden_6", "attention_mask", "experience_state")
        and funcs["release_tau"] == ("self", "tau_sel", "active", "sel_eff_var", "run_sigma2")
        and funcs["familiarity"] == ("self", "tau_sel", "cos_sel", "active", "sel_eff_var", "run_sigma2")
        and funcs["presence"] == ("self", "readout_seq")
        and funcs["effective_gate"] == ("self", "readout_seq", "g_read", "tau_sel", "cos_sel", "active", "sel_eff_var", "run_sigma2")
        and funcs["existence_trace"] == ("self", "eff_gate", "mask")
        and funcs["trunk_features"] == ("self", "score_seq")
        and funcs["clip_rel"] == ("self", "d_l", "h_l")
        and funcs["layer_delta"] == ("self", "slot_idx", "h_l", "trunk_z", "eff_gate", "exist_z", "mask")
        and funcs["apply_layer"] == ("self", "slot_idx", "h_l", "trunk_z", "eff_gate", "exist_z", "mask")
        and funcs["inject_prefill"] == ("self", "model_layers", "scan_read_outputs")
        and funcs["online_spanfree_prefill"] == ("self", "operator", "embed_layer", "model_layers", "experience_state", "attention_mask"),
        f"unexpected 66a reader_v2 signatures: {funcs}",
    )
    return len(nodes)


def cpu_unit_tests():
    """Fast CPU-only contract verification: 3 AST scans, Reader-v2 invariants, _update_active_only isolation, prepare --smoke/--full 5-split zero-leakage & slot balance, and blind-path guards!"""
    t0 = time.perf_counter()
    nodes_66 = A66aV2.static_scan_exp_operator_66()
    nodes_rd1 = A66aV2.static_scan_exp_operator_66a_reader()
    nodes_rd2 = static_scan_exp_operator_66a_reader_v2()
    _ = X.upstream_seals()

    torch.set_num_threads(2)
    torch.manual_seed(X.SEED)
    hidden = 64
    Bsz, T = 2, 18

    mu = torch.randn(len(X.LAYER_SPEC), hidden)
    op = X.build_operator_arm("Full_SpanFree_66a_v3", mu, seed=X.SEED).eval()
    blank = op.initial(Bsz, "cpu", torch.bfloat16)
    check(
        tuple(blank.shape) == (Bsz, *O66.STATE_SHAPE)
        and blank[0].numel() * blank.element_size() == O66.STATE_BYTES == 282624,
        "STATE_SHAPE/BYTES mismatch",
    )

    h9 = tuple(torch.randn(Bsz, T, hidden, dtype=torch.bfloat16) for _ in X.LAYER_SPEC)
    mask = torch.ones(Bsz, T, dtype=torch.bool)
    mask[1, -3:] = False
    st_nz, w_scan = op.update_sequence(blank, h9, mask, hard_write_thresh=0.05)

    # 1) q_t == 0 exact bit-for-bit no-op & BF16 roundtrip
    st_noop = op.update_event(st_nz, w_scan["r_seq"][:, 0], w_scan["v_seq"][:, 0], torch.zeros(Bsz))
    check(torch.equal(st_noop.view(torch.int16), st_nz.view(torch.int16)), "q_t=0 bit-exact no-op failed")
    check(torch.equal(st_nz, load_bytes(serialize({"s": st_nz.contiguous()}))["s"]), "BF16 state roundtrip failed")

    # 2) Verify _update_active_only isolates running stats & inactive rows cleanly!
    op_tr_a = X.build_operator_arm("Full_SpanFree_66a_v3", mu, seed=X.SEED + 5).train()
    op_tr_b = X.build_operator_arm("Full_SpanFree_66a_v3", mu, seed=X.SEED + 5).train()
    r_one = w_scan["r_seq"][:, 0].detach().clone()
    v_one = w_scan["v_seq"][:, 0].detach().clone()
    qt_mix = torch.tensor([1.0, 0.0])
    st_a = X._update_active_only(op_tr_a, st_nz.clone(), r_one, v_one, qt_mix)
    st_b0 = op_tr_b.update_event(st_nz[:1].clone(), r_one[:1], v_one[:1], torch.ones(1))
    check(torch.equal(st_a[0].view(torch.int16), st_b0[0].view(torch.int16)), "_update_active_only active row mismatch")
    check(torch.equal(st_a[1].view(torch.int16), st_nz[1].view(torch.int16)), "_update_active_only inactive row modified")
    check(
        all(torch.equal(ba.running_mu, bb.running_mu) for ba, bb in zip(op_tr_a.banks, op_tr_b.banks, strict=True))
        and torch.equal(op_tr_a.running_sigma2, op_tr_b.running_sigma2),
        "_update_active_only running stats contaminated by qt==0 row!",
    )

    # 3) Verify Reader-v2 S=0 bit-exact neutrality (including -0.0), decode no-op,
    #    decoupled tau_release scaling, ClipRel <= 0.35, AND bit-exact equivalence to Reader-v1 when both flags False!
    class DummyLayer(torch.nn.Module):
        def forward(self, x):
            return x

    layers = torch.nn.ModuleList(DummyLayer() for _ in range(24))
    read_h6 = (h9[0], h9[1], h9[2], h9[3], h9[4], h9[6])
    sr_v1 = R66a.scan_read_single_pass(op, read_h6, mask, st_nz)
    sr_v2 = R66aV2.scan_read_single_pass_v2(op, read_h6, mask, st_nz)
    for k in ("readout_seq", "score_seq", "tau_sel", "cos_sel", "slot", "active", "g_read"):
        check(torch.equal(sr_v1[k], sr_v2[k]), f"scan_read_single_pass_v2 diverged from v1 on {k}")

    proj_v1 = R66a.SpanFreeProjector66a(
        0.8, 1.2, 1.5, 0.4, hidden=hidden, inject_layers=X.MAIN_INJECT_LAYERS, rel_cap=X.REL_CAP
    ).eval()
    proj_v2 = R66aV2.SpanFreeProjector66aV2(
        0.8, 1.2, 1.5, 0.4, hidden=hidden, inject_layers=X.MAIN_INJECT_LAYERS, rel_cap=X.REL_CAP,
        release_lambda=1.0, exist_gamma=0.95, exist_cap=0.06, exist_init=0.02,
    ).eval()
    # Copy shared parameters from proj_v1 -> proj_v2 and check bit-exact equivalence when use_existence=False, use_release_scale=False!
    with torch.no_grad():
        proj_v2.raw_alpha.copy_(proj_v1.raw_alpha)
        proj_v2.fam_bias.copy_(proj_v1.fam_bias)
        proj_v2.fam_w_tau.copy_(proj_v1.fam_w_tau)
        proj_v2.fam_w_cos.copy_(proj_v1.fam_w_cos)
        proj_v2.down.weight.copy_(proj_v1.down.weight)
        proj_v2.layer_gains.copy_(proj_v1.layer_gains)
        for u1, u2 in zip(proj_v1.up_layers, proj_v2.up_layers, strict=True):
            u2.weight.copy_(u1.weight)

    base_h = torch.randn(Bsz, T, hidden, dtype=torch.bfloat16)
    base_h[0, 0, 0] = -0.0
    with torch.no_grad():
        tz1, eg1, fg1, pg1 = proj_v1.prepare_read(sr_v1)
        tz2, eg2, ez2, fg2, pg2, tr2 = proj_v2.prepare_read(sr_v2, mask=mask, use_release_scale=False)
        check(
            torch.equal(tz1, tz2) and torch.equal(eg1, eg2) and torch.equal(fg1, fg2) and torch.equal(pg1, pg2),
            "Reader-v2 (use_release_scale=False) prepare_read mismatch vs Reader-v1",
        )
        for si in range(len(X.MAIN_INJECT_LAYERS)):
            o1, d1 = proj_v1.apply_layer(si, base_h, tz1, eg1, mask=mask)
            o2, d2 = proj_v2.apply_layer(si, base_h, tz2, eg2, ez2, mask=mask, use_existence=False)
            check(
                torch.equal(o1.view(torch.int16), o2.view(torch.int16)) and torch.equal(d1, d2),
                f"Reader-v2 (flags False) != Reader-v1 on slot {si}",
            )

    # Verify decoupled release_tau strictly reduces tau when V_p < release_lambda * run_sigma2 and preserves when V_p >= floor!
    with torch.no_grad():
        t_in = torch.tensor([[4.0, 4.0]])
        act_t = torch.tensor([[True, True]])
        vp_t = torch.tensor([[0.25, 2.0]])
        rs2_t = torch.tensor(1.0)
        t_rel = proj_v2.release_tau(t_in, act_t, vp_t, rs2_t, use_release_scale=True)
        check(abs(float(t_rel[0, 0]) - 1.0) < 1e-6 and abs(float(t_rel[0, 1]) - 4.0) < 1e-6, f"release_tau math wrong: {t_rel}")

    # Verify S=0 bit-exact neutrality (including -0.0 & exist_z == 0.0!)
    sr_zero = R66aV2.scan_read_single_pass_v2(op, read_h6, mask, blank)
    tele_z = {}
    with proj_v2.inject_prefill(layers, sr_zero, mask=mask, telemetry=tele_z):
        for li in X.MAIN_INJECT_LAYERS:
            out_z = layers[li](base_h)
            check(torch.equal(out_z.view(torch.int16), base_h.view(torch.int16)), f"S=0 bit mismatch L{li}")
    check(float(tele_z["max_eff_mass"].abs().max()) == 0.0 and float(tele_z["max_exist_z"].abs().max()) == 0.0, "S=0 nonzero eff/exist_z")

    # Verify decode step (seq_len == 1) is an exact no-op!
    dec_h = torch.randn(Bsz, 1, hidden, dtype=torch.bfloat16)
    with proj_v2.inject_prefill(layers, sr_v2, mask=mask):
        for li in X.MAIN_INJECT_LAYERS:
            check(torch.equal(layers[li](dec_h).view(torch.int16), dec_h.view(torch.int16)), f"decode no-op failed L{li}")

    # Verify unified ClipRel <= 0.35 even at 1000x up-projection weights + active existence channel!
    with torch.no_grad():
        for up in proj_v2.up_layers:
            up.weight.mul_(1000.0)
    tele_clip = {}
    with proj_v2.inject_prefill(layers, sr_v2, mask=mask, telemetry=tele_clip, use_existence=True, use_release_scale=True):
        for li in X.MAIN_INJECT_LAYERS:
            _ = layers[li](base_h)
    for li in X.MAIN_INJECT_LAYERS:
        check(float(tele_clip["layer_rel"][li].max()) <= X.REL_CAP + 1e-5, f"ClipRel violated L{li}")

    # 4) Variable-length (T vs T+5) strict causal prefix invariance == 0.0 across ALL tensors (incl. tau_release & exist_z!)
    proj_main = R66aV2.SpanFreeProjector66aV2(
        0.8, 1.2, 1.5, 0.4, hidden=hidden, inject_layers=X.MAIN_INJECT_LAYERS, rel_cap=X.REL_CAP
    ).eval()
    L_pre = 10
    h9_alt = tuple(
        torch.cat((t[:, :L_pre], torch.randn(Bsz, T - L_pre + 5, hidden, dtype=torch.bfloat16) * 3.0), dim=1)
        for t in h9
    )
    m_full = torch.ones(Bsz, T, dtype=torch.bool)
    m_alt = torch.ones(Bsz, T + 5, dtype=torch.bool)
    with torch.no_grad():
        s_a = op.scan_sequence(h9, m_full)
        s_b = op.scan_sequence(h9_alt, m_alt)
        sr_a = R66aV2.scan_read_single_pass_v2(op, (h9[0], h9[1], h9[2], h9[3], h9[4], h9[6]), m_full, st_nz)
        sr_b = R66aV2.scan_read_single_pass_v2(op, (h9_alt[0], h9_alt[1], h9_alt[2], h9_alt[3], h9_alt[4], h9_alt[6]), m_alt, st_nz)
        tz_a, eg_a, ez_a, fg_a, _, tr_a = proj_main.prepare_read(sr_a, mask=m_full, use_release_scale=True)
        tz_b, eg_b, ez_b, fg_b, _, tr_b = proj_main.prepare_read(sr_b, mask=m_alt, use_release_scale=True)
        h_pre_a = torch.randn(Bsz, T, hidden, dtype=torch.bfloat16)
        h_pre_b = torch.cat((h_pre_a[:, :L_pre], torch.randn(Bsz, T + 5 - L_pre, hidden, dtype=torch.bfloat16)), dim=1)
        for si in range(len(X.MAIN_INJECT_LAYERS)):
            _, da = proj_main.apply_layer(si, h_pre_a, tz_a, eg_a, ez_a, mask=m_full, use_existence=True)
            _, db = proj_main.apply_layer(si, h_pre_b, tz_b, eg_b, ez_b, mask=m_alt, use_existence=True)
            check(float((da[:, :L_pre] - db[:, :L_pre]).abs().max()) == 0.0, f"delta prefix failed slot {si}")
        for key in ("r_seq", "v_seq", "g_write", "g_read", "f_gate"):
            check(float((s_a[key][:, :L_pre] - s_b[key][:, :L_pre]).abs().max()) == 0.0, f"scan prefix failed {key}")
        check(
            float((tr_a[:, :L_pre] - tr_b[:, :L_pre]).abs().max()) == 0.0
            and float((fg_a[:, :L_pre] - fg_b[:, :L_pre]).abs().max()) == 0.0
            and float((eg_a[:, :L_pre] - eg_b[:, :L_pre]).abs().max()) == 0.0
            and float((ez_a[:, :L_pre] - ez_b[:, :L_pre]).abs().max()) == 0.0,
            "tau_release / F_t / eff_gate / exist_z prefix invariance failed",
        )

    # 5) Test prepare --smoke AND prepare --full (5-split zero-leakage, [0.45, 0.55] slot balance, 16-cluster RS, N3_as, 128 dev idle, 4 blind guards!)
    with tempfile.TemporaryDirectory(prefix="audit_66a_v3_cpu_") as tmp_s:
        tmp_smoke = Path(tmp_s) / "smoke"
        tmp_full = Path(tmp_s) / "full"
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(Path(X.__file__)), "--phase", "prepare", "--smoke", "--run-dir", str(tmp_smoke)],
            check=True,
        )
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(Path(X.__file__)), "--phase", "prepare", "--run-dir", str(tmp_full)],
            check=True,
        )
        p_sm = X.read(tmp_smoke / "protocol.json")
        p_fl = X.read(tmp_full / "protocol.json")
        check(p_sm["leakage"]["violations"] == 0 and p_fl["leakage"]["violations"] == 0, "prepare leakage nonzero")

        for ph in ("train_ops", "train_wire", "eval_blind", "cold_verify"):
            code = (
                f"import sys; sys.path.insert(0, {str(Path(X.__file__).parent)!r}); "
                f"import stage2_route2_66a_v3 as X; from pathlib import Path; "
                f"_, n, _ = X.blind(Path({str(tmp_smoke)!r}), {ph!r}); "
                f"assert n == X.expected_blocked({ph!r}), (n, X.expected_blocked({ph!r}))"
            )
            subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code], check=True)

    print(
        f"CPU_AUDIT_OK 4B-66a-v3 static_nodes_66={nodes_66} static_nodes_r1={nodes_rd1} static_nodes_r2={nodes_rd2} "
        f"state_bytes={O66.STATE_BYTES} clip_rel_cap={X.REL_CAP} "
        f"s0_exact=0.0 noop_exact=0.0 active_only_iso=PASS v1_equiv_exact=PASS prefix_exact=0.0 blind_guards=4/4 "
        f"prepare_5split_leakage=0 slot_balance=PASS seconds={time.perf_counter()-t0:.2f}",
        flush=True,
    )


def audit(root, *, expect_smoke=None):
    """Full read-only audit of a completed 4B-66a-v3 run directory."""
    t0 = time.perf_counter()
    root = root.resolve()
    nodes_66 = A66aV2.static_scan_exp_operator_66()
    nodes_rd1 = A66aV2.static_scan_exp_operator_66a_reader()
    nodes_rd2 = static_scan_exp_operator_66a_reader_v2()
    up_seals = X.upstream_seals()

    phases = tuple(p for p in X.PHASES if (root / (p + ".manifest.json")).is_file())
    check(phases == X.PHASES, f"incomplete phase chain: {phases}")
    chain = X.chain(root, phases)
    manifests = {p: X.read(root / f"{p}.manifest.json") for p in phases}
    peak_gib = max(m["peak_gib"] for m in manifests.values())
    check(
        peak_gib <= 11.5
        and all(
            m["oom"] == 0 and m.get("colab_cu", 0) == 0 and m["before"] == m["after"] == X.BASE
            for m in manifests.values()
        ),
        "manifest safety guardrail violation",
    )

    protocol = X.read(root / "protocol.json")
    smoke = bool(protocol["smoke"])
    if expect_smoke is not None:
        check(smoke == expect_smoke, f"smoke flag mismatch: got {smoke}, expected {expect_smoke}")
    check(
        protocol["experiment"] == "4B-66a-v3"
        and protocol["base"] == X.BASE
        and protocol["upstream"] == up_seals
        and protocol["scripts"] == X.scripts()
        and protocol["seed"] == X.SEED
        and protocol["draws"] == X.DRAWS
        and protocol["state_bytes"] == O66.STATE_BYTES == 282624
        and protocol["state_shape"] == list(O66.STATE_SHAPE)
        and protocol["leakage"]["violations"] == 0,
        "protocol seals/contracts mismatch",
    )

    # Full corpus regeneration + 5-split zero-leakage replay + slot-balance + N3 zero duplicates!
    exam = X.read(root / X.PUBLIC)
    labels = X.read(root / X.LABELS)
    td = X.read(root / X.TRAIN)
    regen_tr = X.build_train_or_dev_v3("train_v3", X.SEED + 11, smoke=smoke)
    regen_dv = X.build_train_or_dev_v3("dev_ood_v3", X.SEED + 22, smoke=smoke)
    regen_ex, regen_lb = X.build_sealed_v3_exam_and_labels(X.SEED + 33, smoke=smoke)
    check(
        json.dumps(regen_tr, ensure_ascii=False) == json.dumps(td["train_v3"], ensure_ascii=False)
        and json.dumps(regen_dv, ensure_ascii=False) == json.dumps(td["dev_ood_v3"], ensure_ascii=False)
        and json.dumps(regen_ex, ensure_ascii=False) == json.dumps(exam, ensure_ascii=False)
        and json.dumps(regen_lb, ensure_ascii=False) == json.dumps(labels, ensure_ascii=False),
        "corpus regeneration mismatch",
    )
    tk = AutoTokenizer.from_pretrained(str(X.D.MODEL), local_files_only=True)
    exam_v1_pub = X.read(X.OLD66A_V1 / "cold_input/exam.json")
    exam_v2_pub = X.read(X.OLD66A_V2 / "cold_input/exam_v2.json")
    leak = X.check_zero_leakage_v3(td["train_v3"], td["dev_ood_v3"], exam, exam_v1_pub, exam_v2_pub, tk)
    check(leak["violations"] == 0 and close(leak, protocol["leakage"]), "5-split leakage replay mismatch")

    sealed_with_gold = [dict(c, gold=labels[c["id"]]["answer"]) for c in exam["cases"]]
    X.assert_slot_balance(sealed_with_gold, lambda r: r["bank"], "audit_sealed_v3_bank")
    n3_wq = [(c["world"], c["q"]) for c in exam["cases"] if c["bank"] == "N3"]
    check(len(n3_wq) == len(set(n3_wq)), "N3 duplicate (world, question) found in audit")

    ev_blind = X.read(root / X.EVAL_BLIND)
    wire_meta = X.read(root / X.WIRE_META)
    ops_meta = X.read(root / X.OPS_META)
    diag_ops = X.read(root / X.DIAG_OPS)
    wire_rep = X.read(root / X.WIRE_REPORT)
    diag_wire = X.read(root / X.DIAG_WIRE)
    cold_raw = X.read(root / "cold.json")

    check(wire_meta["selected_release_lambda"] in X.LAMBDA_CANDS, "invalid selected_release_lambda")
    for sb_grp in (wire_rep["slot_balance_train"], wire_rep["slot_balance_dev"]):
        for sub_d in sb_grp.values():
            for gk, info in sub_d.items():
                if info["n"] < 10:
                    check(abs(info["slot0_hits"] - 0.5 * info["n"]) <= 0.51, f"wire small slot balance {gk}: {info}")
                else:
                    check(0.45 <= info["slot0_ratio"] <= 0.55, f"wire slot balance violation {gk}: {info}")

    # Verify matched training budgets in full mode!
    if not smoke:
        for arm_op in X.OP_ARMS:
            check(ops_meta["arms"][arm_op]["steps"] == 300, f"unmatched ops budget on {arm_op}")
        for arm_w in ("R1_ReaderV2", "R0_ReaderV1", "single_timescale_R1"):
            check(wire_rep["projectors"][arm_w]["steps"] == 1800, f"unmatched wire budget on {arm_w}")

    states = load_file(str(root / X.STATES))
    check(
        all(x.dtype == torch.bfloat16 and tuple(x.shape) == O66.STATE_SHAPE for x in states.values()),
        "serialized parity state geometry mismatch",
    )
    cold = X.exact_cold_66a(root, ev_blind)
    check(
        cold["max_abs"] == 0.0
        and cold["zero_max_abs"] == 0.0
        and cold["zero_vs_bare_max_abs"] == 0.0
        and cold["s0_delta_max_abs"] == 0.0
        and cold["prompt_equals_zero_mem"] is True
        and cold["prefix_exact_zero"] is True
        and cold["noop_bit_exact"] is True
        and cold["stability_1024_passed"] is True
        and len(cold_raw["prefix_invariance"]) == 12
        and cold_raw["profile"]["state_bytes"] == O66.STATE_BYTES,
        f"cold verification contract failed: {cold}",
    )

    table = X.build_case_table_66a_v3(exam, labels, ev_blind)
    check(close(X.read(root / "case_scores.json"), table, tol=1e-9), "case_scores.json recomputation mismatch")
    report = X.compute_report_66a_v3(
        root, protocol, exam, table, ev_blind, cold, wire_meta, ops_meta, diag_ops, wire_rep, diag_wire
    )
    check(close(X.read(root / "result.json"), report, tol=1e-9), "result.json recomputation mismatch")

    gs = report["gates"]["summary"]
    macro_r1 = report["macro_n1_n3"]["R1_ReaderV2"]
    macro_r0 = report["macro_n1_n3"]["R0_ReaderV1"]
    v1_m = report["sealed_v1_regression"]["macro_n1_n3_v3"]
    v2_m = report["sealed_v2_regression"]["macro_n1_n3_v3"]
    v1_s = f"{v1_m:.4f}" if v1_m is not None else "n/a"
    v2_s = f"{v2_m:.4f}" if v2_m is not None else "n/a"
    print(
        f"AUDIT_OK 4B-66a-v3 smoke={smoke} phases={len(chain)} cases={len(table)} "
        f"static_nodes=(66:{nodes_66},r1:{nodes_rd1},r2:{nodes_rd2}) violations=0 "
        f"hot_cold={cold['count']}/{cold['count']} max_abs={cold['max_abs']} "
        f"zero_vs_bare={cold['zero_vs_bare_max_abs']} s0_delta={cold['s0_delta_max_abs']} "
        f"prefix_12=0.0 noop=0.0 lambda={report['selected_release_lambda']} "
        f"macro_R1={macro_r1:.4f} macro_R0={macro_r0:.4f} v1_reg={v1_s} v2_reg={v2_s} "
        f"gates={gs['passed_count']}/{gs['total']} all_passed={gs['all_passed']} "
        f"peak_gib={peak_gib:.3f} oom=0 colab_cu=0 bootstrap={X.DRAWS} seconds={time.perf_counter()-t0:.2f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--expect-smoke", choices=("true", "false"))
    args = parser.parse_args()
    if args.cpu_only:
        cpu_unit_tests()
        return
    if not args.run_dir:
        parser.error("provide --cpu-only or --run-dir")
    exp_s = None if args.expect_smoke is None else (args.expect_smoke == "true")
    audit(args.run_dir, expect_smoke=exp_s)


if __name__ == "__main__":
    main()
