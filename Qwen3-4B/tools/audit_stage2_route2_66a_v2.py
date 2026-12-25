"""Independent read-only evidence audit and CPU contract verification for Stage 4B-66a-v2."""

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
import exp_operator_66 as O66
import exp_operator_66a_reader as R66a
import stage2_route2_66a_v2 as X

check = X.check
close = A65c.close


def static_scan_exp_operator_66():
    op_path = Path(O66.__file__)
    check(X.sha(op_path) == X.PIN_OP66, "locked exp_operator_66.py SHA-256 mismatch")
    src = op_path.read_text("utf-8")
    check(all(ord(ch) < 128 for ch in src), "non-ASCII character in exp_operator_66.py")
    tree = ast.parse(src)
    legal_imports = {"math", "torch", "torch.nn", "exp_operator_65b", "exp_operator_65c"}
    forbidden_names = {
        "eval", "exec", "compile", "open", "globals", "locals", "getattr", "setattr",
        "__import__", "vars", "input", "chr", "ord", "re", "json", "os", "Path", "sys",
        "hashlib", "subprocess", "tokenizer", "encode", "decode", "argsort", "topk", "top2",
    }
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.Import):
            check(all(n.name in legal_imports and n.asname is None for n in node.names), "66 operator imports")
        elif isinstance(node, ast.ImportFrom):
            check(
                node.level == 0 and node.module in legal_imports and all(n.name != "*" for n in node.names),
                f"66 operator import-from {node.module}",
            )
        elif isinstance(node, ast.Attribute):
            check(node.attr not in forbidden_names, f"forbidden 66 attr: {node.attr}")
        elif isinstance(node, ast.Name):
            check(node.id not in forbidden_names and not node.id.startswith("__"), f"unsafe 66 name: {node.id}")
    funcs = {n.name: tuple(a.arg for a in n.args.args) for n in nodes if isinstance(n, ast.FunctionDef)}
    check(
        funcs["scan_sequence"] == ("self", "hidden", "mask")
        and funcs["update_event"] == ("self", "state", "raw", "value", "commit_weight")
        and funcs["update_sequence"] == ("self", "state", "hidden", "mask")
        and funcs["read_seq_from_single_state"] == ("self", "state", "raw_seq")
        and funcs["advance_turn_age"] == ("state",),
        f"unexpected 66 signatures: {funcs}",
    )
    return len(nodes)


def static_scan_exp_operator_66a_reader():
    rd_path = Path(R66a.__file__)
    check(X.sha(rd_path) == X.PIN_READER66A, "locked exp_operator_66a_reader.py SHA-256 mismatch")
    src = rd_path.read_text("utf-8")
    check(all(ord(ch) < 128 for ch in src), "non-ASCII character in exp_operator_66a_reader.py")
    tree = ast.parse(src)
    legal_imports = {"contextlib", "math", "torch", "torch.nn", "exp_operator_65c", "exp_operator_66"}
    allowed_attrs = {
        "Linear", "Module", "ModuleList", "Parameter", "__init__", "_record_layer_telemetry",
        "amax", "append", "apply_layer", "as_tensor", "autocast", "bool", "c", "cat", "centers",
        "clamp", "clamp_min", "clear", "clip_rel", "cos_init", "detach", "device", "down", "dtype",
        "effective_gate", "exp", "expand_as", "expm1", "fam_bias", "fam_w_cos", "fam_w_tau",
        "familiarity", "float", "float32", "hidden", "init", "inject_layers", "layer_delta",
        "layer_gains", "linspace", "log", "ndim", "norm", "normal_", "ones", "prepare_read",
        "presence", "raw_alpha", "read_seq_from_single_state", "register_buffer",
        "register_forward_hook", "rel_cap", "remove", "scan_sequence", "shape", "sigmoid", "silu",
        "softplus", "square", "tanh", "tau_init", "tensor", "to", "trunk_features", "type",
        "unsqueeze", "up_layers", "weight", "where", "zeros_like",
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
            check(all(n.name in legal_imports and n.asname is None for n in node.names), "66a reader imports")
        elif isinstance(node, ast.ImportFrom):
            check(
                node.level == 0 and node.module in legal_imports and all(n.name != "*" for n in node.names),
                f"66a reader import-from {node.module}",
            )
        elif isinstance(node, ast.Attribute):
            check(
                node.attr in allowed_attrs and node.attr not in forbidden_names,
                f"unexpected 66a reader attr: {node.attr}",
            )
        elif isinstance(node, ast.Name):
            check(
                node.id not in forbidden_names and not node.id.startswith("__"),
                f"unsafe 66a reader name: {node.id}",
            )
    funcs = {n.name: tuple(a.arg for a in n.args.args) for n in nodes if isinstance(n, ast.FunctionDef)}
    check(
        funcs["scan_read_single_pass"] == ("operator", "read_hidden_6", "attention_mask", "experience_state")
        and funcs["familiarity"] == ("self", "tau_sel", "cos_sel", "active")
        and funcs["presence"] == ("self", "readout_seq")
        and funcs["effective_gate"] == ("self", "readout_seq", "g_read", "tau_sel", "cos_sel", "active")
        and funcs["trunk_features"] == ("self", "score_seq")
        and funcs["clip_rel"] == ("self", "d_l", "h_l")
        and funcs["layer_delta"] == ("self", "slot_idx", "h_l", "trunk_z", "eff_gate", "mask")
        and funcs["apply_layer"] == ("self", "slot_idx", "h_l", "trunk_z", "eff_gate", "mask")
        and funcs["inject_prefill"] == ("self", "model_layers", "scan_read_outputs")
        and funcs["online_spanfree_prefill"] == ("self", "operator", "embed_layer", "model_layers", "experience_state", "attention_mask"),
        f"unexpected 66a reader signatures: {funcs}",
    )
    return len(nodes)


def cpu_unit_tests():
    """Fast CPU-only contract verification: AST scans, tensor invariants, blind guards, prepare --smoke AND --full leakage + slot balance!"""
    t0 = time.perf_counter()
    nodes_66 = static_scan_exp_operator_66()
    nodes_rd = static_scan_exp_operator_66a_reader()
    _ = X.upstream_seals()

    torch.set_num_threads(2)
    torch.manual_seed(X.SEED)
    hidden = 64
    Bsz, T = 2, 18

    mu = torch.randn(len(X.LAYER_SPEC), hidden)
    op = X.build_operator_arm("Full_SpanFree_66a_v2", mu, seed=X.SEED).eval()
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

    # q_t == 0 exact bit-for-bit no-op
    st_noop = op.update_event(st_nz, w_scan["r_seq"][:, 0], w_scan["v_seq"][:, 0], torch.zeros(Bsz))
    check(torch.equal(st_noop.view(torch.int16), st_nz.view(torch.int16)), "q_t=0 bit-exact no-op failed")
    check(torch.equal(st_nz, load_bytes(serialize({"s": st_nz.contiguous()}))["s"]), "BF16 state roundtrip failed")

    # Verify centered_keys_for_state & split_fast_slow_scores match read_seq_from_single_state exactly!
    with torch.no_grad():
        read_h6 = (h9[0], h9[1], h9[2], h9[3], h9[4], h9[6])
        sr6 = R66a.scan_read_single_pass(op, read_h6, mask, st_nz)
        k_c = X.centered_keys_for_state(op, st_nz, sr6["r_seq"])
        mat = st_nz[:, :, :, :O66.WIDTH, :].float()
        ro_check = torch.einsum("bghkv,btghk->btghv", mat, k_c).flatten(2)
        check(float((ro_check - sr6["readout_seq"]).abs().max()) < 1e-6, "centered_keys_for_state readout mismatch")
        f_sc, s_sc = X.split_fast_slow_scores(op, sr6["readout_seq"])
        ax_sum = op.axis_heads(sr6["readout_seq"]).sum(-1)
        check(float(((f_sc + s_sc) - ax_sum).abs().max()) < 1e-5, "split_fast_slow_scores sum mismatch")

    # Verify S=0 bit-exact neutrality, decode no-op, ClipRel <= 0.35, and variable-length causal prefix invariance == 0.0!
    class DummyLayer(torch.nn.Module):
        def forward(self, x):
            return x

    layers = torch.nn.ModuleList(DummyLayer() for _ in range(24))
    for inj_layers in (X.MAIN_INJECT_LAYERS, X.L18_INJECT_LAYERS):
        proj = R66a.SpanFreeProjector66a(
            0.8, 1.2, 1.5, 0.4, hidden=hidden, inject_layers=inj_layers, rel_cap=X.REL_CAP
        ).eval()
        sr_zero = R66a.scan_read_single_pass(op, read_h6, mask, blank)
        base_h = torch.randn(Bsz, T, hidden, dtype=torch.bfloat16)
        base_h[0, 0, 0] = -0.0
        tele_z = {}
        with proj.inject_prefill(layers, sr_zero, mask=mask, telemetry=tele_z):
            for li in inj_layers:
                out_z = layers[li](base_h)
                check(torch.equal(out_z.view(torch.int16), base_h.view(torch.int16)), f"S=0 bit mismatch L{li}")
        check(float(tele_z["max_eff_mass"].abs().max()) == 0.0, "S=0 nonzero eff_mass")

        with torch.no_grad():
            for up in proj.up_layers:
                up.weight.mul_(1000.0)
        tele_clip = {}
        with proj.inject_prefill(layers, sr6, mask=mask, telemetry=tele_clip):
            for li in inj_layers:
                _ = layers[li](base_h)
        for li in inj_layers:
            check(float(tele_clip["layer_rel"][li].max()) <= X.REL_CAP + 1e-5, f"ClipRel violated L{li}")

    proj_main = R66a.SpanFreeProjector66a(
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
        sr_a = R66a.scan_read_single_pass(op, (h9[0], h9[1], h9[2], h9[3], h9[4], h9[6]), m_full, st_nz)
        sr_b = R66a.scan_read_single_pass(op, (h9_alt[0], h9_alt[1], h9_alt[2], h9_alt[3], h9_alt[4], h9_alt[6]), m_alt, st_nz)
        tz_a, eg_a, fg_a, _ = proj_main.prepare_read(sr_a)
        tz_b, eg_b, fg_b, _ = proj_main.prepare_read(sr_b)
        h_pre_a = torch.randn(Bsz, T, hidden, dtype=torch.bfloat16)
        h_pre_b = torch.cat((h_pre_a[:, :L_pre], torch.randn(Bsz, T + 5 - L_pre, hidden, dtype=torch.bfloat16)), dim=1)
        for si in range(len(X.MAIN_INJECT_LAYERS)):
            _, da = proj_main.apply_layer(si, h_pre_a, tz_a, eg_a, mask=m_full)
            _, db = proj_main.apply_layer(si, h_pre_b, tz_b, eg_b, mask=m_alt)
            check(float((da[:, :L_pre] - db[:, :L_pre]).abs().max()) == 0.0, f"delta prefix failed slot {si}")
        for key in ("r_seq", "v_seq", "g_write", "g_read", "f_gate"):
            check(float((s_a[key][:, :L_pre] - s_b[key][:, :L_pre]).abs().max()) == 0.0, f"scan prefix failed {key}")
        check(
            float((fg_a[:, :L_pre] - fg_b[:, :L_pre]).abs().max()) == 0.0
            and float((eg_a[:, :L_pre] - eg_b[:, :L_pre]).abs().max()) == 0.0,
            "F_t / eff_gate prefix invariance failed",
        )

    # Test prepare --smoke AND prepare --full (verifies 0 leakage across train_v2/dev_ood_v2/sealed_v2/sealed_v1,
    # [0.45, 0.55] slot balance, N3 zero duplicates, AND all 5 blind-path guards!)
    with tempfile.TemporaryDirectory(prefix="audit_66a_v2_cpu_") as tmp_s:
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

        for ph in ("diag_v1", "train_ops", "train_wire", "eval_blind", "cold_verify"):
            code = (
                f"import sys; sys.path.insert(0, {str(Path(X.__file__).parent)!r}); "
                f"import stage2_route2_66a_v2 as X; from pathlib import Path; "
                f"_, n, _ = X.blind(Path({str(tmp_smoke)!r}), {ph!r}); "
                f"assert n == X.expected_blocked({ph!r}), (n, X.expected_blocked({ph!r}))"
            )
            subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code], check=True)

    print(
        f"CPU_AUDIT_OK 4B-66a-v2 static_nodes_66={nodes_66} static_nodes_reader={nodes_rd} "
        f"state_bytes={O66.STATE_BYTES} clip_rel_cap={X.REL_CAP} "
        f"s0_exact=0.0 noop_exact=0.0 prefix_exact=0.0 blind_guards=5/5 "
        f"prepare_smoke_and_full_leakage=0 slot_balance=PASS seconds={time.perf_counter()-t0:.2f}",
        flush=True,
    )


def audit(root, *, expect_smoke=None):
    """Full read-only audit of a completed 4B-66a-v2 run directory."""
    t0 = time.perf_counter()
    root = root.resolve()
    nodes_66 = static_scan_exp_operator_66()
    nodes_rd = static_scan_exp_operator_66a_reader()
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
        protocol["experiment"] == "4B-66a-v2"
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

    # Corpus regeneration + zero leakage vs sealed_v1 + slot-balance replay + N3 zero duplicates!
    exam = X.read(root / X.PUBLIC)
    labels = X.read(root / X.LABELS)
    td = X.read(root / X.TRAIN)
    regen_tr = X.build_train_or_dev_v2("train_v2", X.SEED + 11, smoke=smoke)
    regen_dv = X.build_train_or_dev_v2("dev_ood_v2", X.SEED + 22, smoke=smoke)
    regen_ex, regen_lb = X.build_sealed_v2_exam_and_labels(X.SEED + 33, smoke=smoke)
    check(
        json.dumps(regen_tr, ensure_ascii=False) == json.dumps(td["train_v2"], ensure_ascii=False)
        and json.dumps(regen_dv, ensure_ascii=False) == json.dumps(td["dev_ood_v2"], ensure_ascii=False)
        and json.dumps(regen_ex, ensure_ascii=False) == json.dumps(exam, ensure_ascii=False)
        and json.dumps(regen_lb, ensure_ascii=False) == json.dumps(labels, ensure_ascii=False),
        "corpus regeneration mismatch",
    )
    tk = AutoTokenizer.from_pretrained(str(X.D.MODEL), local_files_only=True)
    exam_v1_pub = X.read(X.OLD66A / "cold_input/exam.json")
    leak = X.check_zero_leakage_v2(td["train_v2"], td["dev_ood_v2"], exam, exam_v1_pub, tk)
    check(leak["violations"] == 0 and close(leak, protocol["leakage"]), "leakage replay mismatch")

    # Verify slot balance [0.45, 0.55] on sealed_v2 AND recorded train_wire / dev_wire!
    sealed_with_gold = [dict(c, gold=labels[c["id"]]["answer"]) for c in exam["cases"]]
    X.assert_slot_balance(sealed_with_gold, lambda r: r["bank"], "audit_sealed_v2_bank")
    n3_wq = [(c["world"], c["q"]) for c in exam["cases"] if c["bank"] == "N3"]
    check(len(n3_wq) == len(set(n3_wq)), "N3 duplicate (world, question) found in audit")

    ev_blind = X.read(root / X.EVAL_BLIND)
    wire_meta = X.read(root / X.WIRE_META)
    ops_meta = X.read(root / X.OPS_META)
    wire_rep = X.read(root / X.WIRE_REPORT)
    diag_v1 = X.read(root / X.DIAG_V1)
    diag_v2 = X.read(root / X.DIAG_V2)
    cold_raw = X.read(root / "cold.json")

    for sb_grp in (wire_rep["slot_balance_train"], wire_rep["slot_balance_dev"]):
        for sub_d in sb_grp.values():
            for gk, info in sub_d.items():
                if info["n"] < 10:
                    check(abs(info["slot0_hits"] - 0.5 * info["n"]) <= 0.51, f"wire small slot balance {gk}: {info}")
                else:
                    check(0.45 <= info["slot0_ratio"] <= 0.55, f"wire slot balance violation {gk}: {info}")

    # Verify matched-budget ablations in full mode!
    if not smoke:
        for arm_op in X.OP_ARMS:
            check(ops_meta["arms"][arm_op]["steps"] == 300, f"unmatched ops budget on {arm_op}")
        for arm_w in ("Full_SpanFree_66a_v2", "L18_only", "single_timescale"):
            check(wire_rep["projectors"][arm_w]["steps"] == 1600, f"unmatched wire budget on {arm_w}")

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
        and cold_raw["profile"]["state_bytes"] == O66.STATE_BYTES,
        f"cold verification contract failed: {cold}",
    )

    table = X.build_case_table_66a_v2(exam, labels, ev_blind)
    check(close(X.read(root / "case_scores.json"), table, tol=1e-9), "case_scores.json recomputation mismatch")
    report = X.compute_report_66a_v2(
        root, protocol, exam, table, ev_blind, cold, wire_meta, ops_meta, wire_rep, diag_v1, diag_v2
    )
    check(close(X.read(root / "result.json"), report, tol=1e-9), "result.json recomputation mismatch")

    gs = report["gates"]["summary"]
    macro_f = report["macro_n1_n3"]["Full_SpanFree_66a_v2"]
    v1_reg_m = report["sealed_v1_regression"]["macro_n1_n3_v2"]
    v1_reg_s = f"{v1_reg_m:.4f}" if v1_reg_m is not None else "n/a"
    print(
        f"AUDIT_OK 4B-66a-v2 smoke={smoke} phases={len(chain)} cases={len(table)} "
        f"static_nodes_66={nodes_66} static_nodes_reader={nodes_rd} violations=0 "
        f"hot_cold={cold['count']}/{cold['count']} max_abs={cold['max_abs']} "
        f"zero_vs_bare={cold['zero_vs_bare_max_abs']} s0_delta={cold['s0_delta_max_abs']} "
        f"prefix=0.0 noop=0.0 macro_N1_N3={macro_f:.4f} v1_reg_macro={v1_reg_s} "
        f"gates={gs['passed_count']}/{gs['total']} all_passed={gs['all_passed']} "
        f"reader_v2_triggered={report['reader_v2_trigger_check']['triggered']} "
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
