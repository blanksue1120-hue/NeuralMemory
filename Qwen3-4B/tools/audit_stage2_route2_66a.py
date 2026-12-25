"""Independent read-only evidence audit and CPU contract verification for Stage 4B-66a."""

import argparse
import ast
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
from transformers import AutoTokenizer

import audit_stage2_route2_65c as A65c
import exp_operator_66 as O66
import exp_operator_66a_reader as R66a
import stage2_route2_66a as X

check = X.check
close = A65c.close


def static_scan_exp_operator_66():
    """Strict AST static scan verifying locked exp_operator_66.py is 100% pure tensor-only."""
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
    """Strict AST static scan verifying exp_operator_66a_reader.py is 100% pure tensor-only with ZERO top2/argsort."""
    rd_path = Path(R66a.__file__)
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
    """Fast CPU-only contract verification: AST scans, S=0 neutrality, q_t=0 no-op, causal prefix=0.0, ClipRel, blind guards & prepare --smoke."""
    t0 = time.perf_counter()
    nodes_66 = static_scan_exp_operator_66()
    nodes_rd = static_scan_exp_operator_66a_reader()

    torch.set_num_threads(2)
    torch.manual_seed(X.SEED)
    hidden = 64
    Bsz, T = 2, 18

    # 1) Verify L14 exclusion & rel_cap bounds on SpanFreeProjector66a
    try:
        R66a.SpanFreeProjector66a(1.0, 1.0, 1.5, 0.4, hidden=hidden, inject_layers=(14, 18))
        raise AssertionError("L14 should be rejected")
    except ValueError:
        pass

    mu = torch.randn(len(X.LAYER_SPEC), hidden)
    op = X.build_operator_arm("Full_SpanFree_66a", mu, seed=X.SEED).eval()
    blank = op.initial(Bsz, "cpu", torch.bfloat16)
    check(
        tuple(blank.shape) == (Bsz, *O66.STATE_SHAPE)
        and blank[0].numel() * blank.element_size() == O66.STATE_BYTES == 282624,
        "STATE_SHAPE/BYTES mismatch",
    )

    # 2) Verify scan_read_single_pass (pre-L16 6 layers) == full 9-layer scan_sequence bit-for-bit!
    h9 = tuple(torch.randn(Bsz, T, hidden, dtype=torch.bfloat16) for _ in X.LAYER_SPEC)
    mask = torch.ones(Bsz, T, dtype=torch.bool)
    mask[1, -3:] = False
    st_nz, w_scan = op.update_sequence(blank, h9, mask, hard_write_thresh=0.05)

    # q_t == 0 exact bit-for-bit no-op
    st_noop = op.update_event(st_nz, w_scan["r_seq"][:, 0], w_scan["v_seq"][:, 0], torch.zeros(Bsz))
    check(torch.equal(st_noop.view(torch.int16), st_nz.view(torch.int16)), "q_t=0 bit-exact no-op failed")

    # BF16 state roundtrip
    check(torch.equal(st_nz, load_bytes(serialize({"s": st_nz.contiguous()}))["s"]), "BF16 state roundtrip failed")

    read_h6 = (h9[0], h9[1], h9[2], h9[3], h9[4], h9[6])
    sr6 = R66a.scan_read_single_pass(op, read_h6, mask, st_nz)
    sc9 = op.scan_sequence(h9, mask)
    ro9, scs9, ts9, cs9, sl9, act9 = op.read_seq_from_single_state(st_nz, sc9["r_seq"])
    check(
        torch.equal(sr6["r_seq"], sc9["r_seq"])
        and torch.equal(sr6["g_read"], sc9["g_read"])
        and torch.equal(sr6["score_seq"], scs9)
        and torch.equal(sr6["tau_sel"], ts9)
        and torch.equal(sr6["cos_sel"], cs9),
        "scan_read_single_pass diverged from full 9-layer scan_sequence",
    )

    # 3) Test BOTH L16_18_20 and L18_only projectors: S=0 bit-exact neutrality, decode-step no-op, ClipRel hard cap!
    class DummyLayer(torch.nn.Module):
        def forward(self, x):
            return x

    layers = torch.nn.ModuleList(DummyLayer() for _ in range(24))
    emb = DummyLayer()

    for inj_layers in (X.MAIN_INJECT_LAYERS, X.L18_INJECT_LAYERS):
        proj = R66a.SpanFreeProjector66a(
            0.8, 1.2, 1.5, 0.4, hidden=hidden, inject_layers=inj_layers, rel_cap=X.REL_CAP
        ).eval()

        # S = 0 bit-exact neutrality (even with -0.0 entries in h!)
        sr_zero = R66a.scan_read_single_pass(op, read_h6, mask, blank)
        base_h = torch.randn(Bsz, T, hidden, dtype=torch.bfloat16)
        base_h[0, 0, 0] = -0.0
        tele_z = {}
        with proj.inject_prefill(layers, sr_zero, mask=mask, telemetry=tele_z):
            for li in inj_layers:
                out_z = layers[li](base_h)
                check(torch.equal(out_z.view(torch.int16), base_h.view(torch.int16)), f"S=0 bit mismatch at L{li}")
        check(float(tele_z["max_eff_mass"].abs().max()) == 0.0, "S=0 nonzero eff_mass")

        # Decode-step (seq_len == 1) MUST be bit-exact no-op even with nonzero state!
        step1_h = torch.randn(Bsz, 1, hidden, dtype=torch.bfloat16)
        with proj.inject_prefill(layers, sr6, mask=mask):
            for li in inj_layers:
                check(torch.equal(layers[li](step1_h), step1_h), f"decode step modified at L{li}")

        # ClipRel hard cap test: scale up_layers weights 1000x -> MUST STILL stay <= rel_cap + 1e-5!
        with torch.no_grad():
            for up in proj.up_layers:
                up.weight.mul_(1000.0)
        tele_clip = {}
        with proj.inject_prefill(layers, sr6, mask=mask, telemetry=tele_clip):
            for li in inj_layers:
                _ = layers[li](base_h)
        for li in inj_layers:
            max_rel = float(tele_clip["layer_rel"][li].max())
            check(max_rel <= X.REL_CAP + 1e-5, f"ClipRel cap violated at L{li}: {max_rel}")

        # Online single-pass context manager test with Dummy layers
        tele_on = {}
        with proj.online_spanfree_prefill(op, emb, layers, st_nz, mask, telemetry=tele_on):
            _ = emb(h9[0])
            _ = layers[0](h9[1])
            _ = layers[2](h9[2])
            _ = layers[4](h9[3])
            _ = layers[5](h9[4])
            _ = layers[14](h9[6])
            for li in inj_layers:
                _ = layers[li](base_h)
        for li in inj_layers:
            check(float(tele_on["layer_rel"][li].max()) <= X.REL_CAP + 1e-5, f"online ClipRel violated L{li}")

    # 4) Strict causal prefix invariance == 0.0 across ALL write/read/projector tensors!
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
        tz_a, eg_a, fg_a, pg_a = proj_main.prepare_read(sr_a)
        tz_b, eg_b, fg_b, pg_b = proj_main.prepare_read(sr_b)
        h_pre_a = torch.randn(Bsz, T, hidden, dtype=torch.bfloat16)
        h_pre_b = torch.cat((h_pre_a[:, :L_pre], torch.randn(Bsz, T + 5 - L_pre, hidden, dtype=torch.bfloat16)), dim=1)
        for si in range(len(X.MAIN_INJECT_LAYERS)):
            _, da = proj_main.apply_layer(si, h_pre_a, tz_a, eg_a, mask=m_full)
            _, db = proj_main.apply_layer(si, h_pre_b, tz_b, eg_b, mask=m_alt)
            check(float((da[:, :L_pre] - db[:, :L_pre]).abs().max()) == 0.0, f"delta prefix invariance failed slot {si}")
        for key in ("r_seq", "v_seq", "g_write", "g_read", "f_gate"):
            check(float((s_a[key][:, :L_pre] - s_b[key][:, :L_pre]).abs().max()) == 0.0, f"scan prefix failed {key}")
        check(
            float((fg_a[:, :L_pre] - fg_b[:, :L_pre]).abs().max()) == 0.0
            and float((eg_a[:, :L_pre] - eg_b[:, :L_pre]).abs().max()) == 0.0,
            "F_t / eff_gate prefix invariance failed",
        )

    # 5) Blind-path guard probe tests in isolated subprocesses + prepare --smoke (verifies 0 leakage across ALL 3 splits!)
    with tempfile.TemporaryDirectory(prefix="audit_66a_cpu_") as tmp_s:
        tmp_dir = Path(tmp_s)
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(Path(X.__file__)), "--phase", "prepare", "--smoke", "--run-dir", str(tmp_dir)],
            check=True,
        )
        proto = X.read(tmp_dir / "protocol.json")
        check(proto["leakage"]["violations"] == 0, "prepare --smoke leakage nonzero")

        for ph in ("train_ops", "train_wire", "eval_blind", "cold_verify"):
            code = (
                f"import sys; sys.path.insert(0, {str(Path(X.__file__).parent)!r}); "
                f"import stage2_route2_66a as X; from pathlib import Path; "
                f"_, n, _ = X.blind(Path({str(tmp_dir)!r}), {ph!r}); "
                f"assert n == X.expected_blocked({ph!r}), (n, X.expected_blocked({ph!r}))"
            )
            subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code], check=True)

    print(
        f"CPU_AUDIT_OK 4B-66a static_nodes_66={nodes_66} static_nodes_reader={nodes_rd} "
        f"state_bytes={O66.STATE_BYTES} clip_rel_cap={X.REL_CAP} "
        f"s0_exact=0.0 noop_exact=0.0 prefix_exact=0.0 blind_guards=4/4 "
        f"prepare_smoke_leakage=0 seconds={time.perf_counter()-t0:.2f}",
        flush=True,
    )


def audit(root, *, expect_smoke=None):
    """Full read-only audit of a completed 4B-66a run directory."""
    t0 = time.perf_counter()
    root = root.resolve()
    nodes_66 = static_scan_exp_operator_66()
    nodes_rd = static_scan_exp_operator_66a_reader()

    # 1) Manifest chain & safety guardrails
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

    # 2) Protocol seals & regeneration check
    protocol = X.read(root / "protocol.json")
    smoke = bool(protocol["smoke"])
    if expect_smoke is not None:
        check(smoke == expect_smoke, f"smoke flag mismatch: got {smoke}, expected {expect_smoke}")
    check(
        protocol["experiment"] == "4B-66a"
        and protocol["base"] == X.BASE
        and protocol["pinned_exp_operator_66"] == X.PIN_OP66
        and protocol["scripts"] == X.scripts()
        and protocol["seed"] == X.SEED
        and protocol["draws"] == X.DRAWS
        and protocol["state_bytes"] == O66.STATE_BYTES == 282624
        and protocol["state_shape"] == list(O66.STATE_SHAPE)
        and protocol["leakage"]["violations"] == 0,
        "protocol seals/contracts mismatch",
    )

    exam = X.read(root / X.PUBLIC)
    labels = X.read(root / X.LABELS)
    td = X.read(root / X.TRAIN)
    regen_tr = X.build_train_or_dev_split("train", X.SEED + 11, smoke=smoke)
    regen_dv = X.build_train_or_dev_split("dev_ood", X.SEED + 22, smoke=smoke)
    regen_ex, regen_lb = X.build_sealed_exam_and_labels(X.SEED + 33, smoke=smoke)
    check(
        json.dumps(regen_tr, ensure_ascii=False) == json.dumps(td["train"], ensure_ascii=False)
        and json.dumps(regen_dv, ensure_ascii=False) == json.dumps(td["dev_ood"], ensure_ascii=False)
        and json.dumps(regen_ex, ensure_ascii=False) == json.dumps(exam, ensure_ascii=False)
        and json.dumps(regen_lb, ensure_ascii=False) == json.dumps(labels, ensure_ascii=False),
        "corpus regeneration mismatch",
    )
    tk = AutoTokenizer.from_pretrained(str(X.D.MODEL), local_files_only=True)
    leak = X.check_zero_leakage(td["train"], td["dev_ood"], exam, tk)
    check(leak["violations"] == 0 and close(leak, protocol["leakage"]), "leakage replay mismatch")

    # 3) Verify cold parity, zero neutrality, prefix invariance, q_t=0 no-op, 1024-stab & state serialization
    ev_blind = X.read(root / X.EVAL_BLIND)
    wire_meta = X.read(root / X.WIRE_META)
    ops_meta = X.read(root / X.OPS_META)
    wire_rep = X.read(root / X.WIRE_REPORT)
    cold_raw = X.read(root / "cold.json")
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

    # 4) Independently recompute case_scores.json & result.json (including 10,000-draw cluster bootstrap & G0-G7!)
    table = X.build_case_table_66a(exam, labels, ev_blind)
    check(close(X.read(root / "case_scores.json"), table, tol=1e-9), "case_scores.json recomputation mismatch")
    report = X.compute_report_66a(root, protocol, table, ev_blind, cold, wire_meta, ops_meta, wire_rep)
    check(close(X.read(root / "result.json"), report, tol=1e-9), "result.json recomputation mismatch")

    gs = report["gates"]["summary"]
    macro_f = report["macro_n1_n3"]["Full_SpanFree_66a"]
    print(
        f"AUDIT_OK 4B-66a smoke={smoke} phases={len(chain)} cases={len(table)} "
        f"static_nodes_66={nodes_66} static_nodes_reader={nodes_rd} violations=0 "
        f"hot_cold={cold['count']}/{cold['count']} max_abs={cold['max_abs']} "
        f"zero_vs_bare={cold['zero_vs_bare_max_abs']} s0_delta={cold['s0_delta_max_abs']} "
        f"prefix=0.0 noop=0.0 macro_N1_N3={macro_f:.4f} "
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
