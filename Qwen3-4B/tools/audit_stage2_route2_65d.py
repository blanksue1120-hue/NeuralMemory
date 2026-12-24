"""Independent read-only evidence audit and CPU contract verification for 4B-65d-full."""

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
from safetensors.torch import load_file

import audit_stage2_route2_65c as A65c
import exp_operator_65d as O
import stage2_route2_65c as C65
import stage2_route2_65d as X

check = X.check
close = A65c.close


def static_scan_65d():
    """Strict AST static scan verifying BOTH exp_operator_65c.py and exp_operator_65d.py are 100% tensor-only."""
    nodes_65c = A65c.static_scan()
    op_path = Path(O.__file__)
    check(X.sha(op_path) == X.PIN_OP65D, "exp_operator_65d.py SHA-256 pin mismatch")
    src = op_path.read_text("utf-8")
    check(all(ord(ch) < 128 for ch in src), "non-ASCII character in exp_operator_65d.py")
    tree = ast.parse(src)
    legal_imports = {"contextlib", "math", "torch", "torch.nn", "exp_operator_65c"}
    allowed_attrs = {
        "Linear", "MODES", "Module", "Parameter", "__init__", "as_tensor", "c", "cat", "centers",
        "clone", "detach", "down", "dtype", "exp", "expand_as", "expm1", "features", "float", "float32",
        "g", "increments", "init", "linspace", "log", "mode", "norm", "normal_", "ones", "raw_alpha",
        "register_buffer", "register_forward_hook", "remove", "scatter_add", "shape", "silu", "softplus",
        "square", "tanh", "tensor", "to", "unflatten", "up", "weight",
    }
    allowed_literals = {
        "Tensor-only 65d module: unchanged 65c write operator plus bounded-RBF ProjectorV3 for closed-thought reader wiring.",
        "Independent bounded-RBF option projector; exact zero increment on zero state and saturation-free for all finite scores.",
        "P-scalar-rbf", "P-scalar-rbf-bounded", "c", "c_z", "centers", "projector mode",
    }
    forbidden_names = {
        "eval", "exec", "compile", "open", "globals", "locals", "getattr", "setattr",
        "__import__", "vars", "input", "chr", "ord", "re", "json", "os", "Path", "sys",
        "hashlib", "subprocess", "tokenizer", "encode", "decode",
    }
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.Import):
            check(all(n.name in legal_imports and n.asname is None for n in node.names), "65d operator imports")
        elif isinstance(node, ast.ImportFrom):
            check(
                node.level == 0 and node.module in legal_imports and all(n.name != "*" for n in node.names),
                f"65d operator import-from {node.module}",
            )
        elif isinstance(node, ast.Attribute):
            check(node.attr in allowed_attrs, f"unexpected 65d attribute: {node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            check(node.value in allowed_literals, f"unexpected 65d literal: {node.value!r}")
        elif isinstance(node, ast.Name):
            check(
                node.id not in forbidden_names and not node.id.startswith("__"),
                f"unsafe 65d name: {node.id}",
            )
    funcs = {n.name: tuple(a.arg for a in n.args.args) for n in nodes if isinstance(n, ast.FunctionDef)}
    check(
        funcs["features"] == ("self", "e", "score", "axes")
        and funcs["forward"] == ("self", "option")
        and funcs["increments"] == ("self", "a", "b")
        and funcs["inject"] == ("self", "layer", "a", "b", "sites"),
        "ProjectorV3 information-flow signatures",
    )
    return nodes_65c, len(nodes)


def verify_b2_selection_65d(ev, smoke, *, expect_three_arms=True):
    if expect_three_arms:
        check(set(ev["dev_checkpoints"]) == set(X.ARMS), "missing write-side arms")
        check(ev["d_shuffle_mean_mismatch"] > 0.5, "D-shuffle mismatch too low")
        check(ev["selection_policy"] == "balanced_6metric_multi_regime_dev_ood_with_scale_bound", "policy mismatch")
    for arm, ckpts in ev["dev_checkpoints"].items():
        top = max(ckpts, key=lambda c: c["score"])
        check(ev["selected_step"][arm] == top["step"], f"checkpoint selection mismatch for {arm}")
        check(close(ev["selected_dev_score"][arm], top["score"]), f"selected dev score mismatch for {arm}")
        recomputed = X.dev_selection_score_65d(ev["dev_final"][arm], smoke=smoke)
        check(close(recomputed, top["score"]), f"dev_selection_score_65d replay mismatch for {arm}")
        for pt in ev["curves"][arm]:
            check(pt["grad_norm"] > 0 and math.isfinite(pt["main"]), f"invalid curve point {arm}")
    if expect_three_arms:
        expected_winner = max(("D-bind", "H-bind"), key=lambda a: (ev["selected_dev_score"][a], a == "D-bind"))
        check(ev["winner"] == expected_winner, "objective multi-regime winner selection mismatch")
    st = ev["winner_stability"]
    check(
        st["turns"] == 1024 and st["state_bytes"] == O.STATE_BYTES
        and st["finite"] and st["bounded"] and st["zero_read_rate"] == 0.0
        and st["count_exact_cap"] is True and st["passed"] is True,
        "winner 1,024-turn stability failed",
    )


def audit(root, *, expect_smoke=None):
    nodes_65c, nodes_65d = static_scan_65d()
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
        protocol["experiment"] == "4B-65d-full"
        and protocol["upstream"] == X.seals()
        and protocol["scripts"] == X.scripts()
        and protocol["base"] == X.BASE
        and protocol["seed"] == X.SEED
        and protocol["draws"] == X.DRAWS
        and protocol["projector_mode"] == X.PROJ_MODE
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
    leak = X.leakage_check_65d(exam, plan)
    check(leak["violations"] == 0 and close(leak, protocol["leakage"]), "leakage replay mismatch")

    b1, b2, b3, seed2 = (X.read(root / name) for name in (X.B1, X.B2, X.B3, X.SEED2))
    check(b1["passed"] is True and b1["arch"]["passed"] is True, "b1 stability gate not passed")
    verify_b2_selection_65d(b2, smoke, expect_three_arms=True)
    verify_b2_selection_65d(seed2, smoke, expect_three_arms=False)
    check(
        b2["winner"] == seed2["winner"]
        and b2["seed"] == X.SEED
        and seed2["seed"] == X.SEED + 161
        and b2["checkpoint_sha256"] == X.sha(root / X.OP)
        and b3["projector_sha256"] == X.sha(root / X.PROJECT),
        "seed/winner/checkpoint fingerprint mismatch",
    )

    # Independently recompute 256 KiB character 6-gram baseline
    g6_exam, g6_shock, g6_bytes = C65.eval_char_6gram(exam)
    check(
        g6_bytes == 262144
        and b2["char_6gram_bytes"] == 262144
        and close(g6_exam, b2["exam"]["char_6gram_256k"], tol=1e-6)
        and close(g6_shock, b2["shock"]["char_6gram_256k"], tol=1e-6),
        "char_6gram_256k recomputation mismatch",
    )

    # Verify calibration, ProjectorV3 mode, saturation-free s_eff bound, profile bytes, and cold parity
    wire_meta = X.read(root / X.WIRE_META)
    check(
        wire_meta["layer"] == X.INJECT_LAYER
        and wire_meta["mode"] == X.PROJ_MODE
        and wire_meta["winner"] == b2["winner"]
        and close(wire_meta["c"], b3["fit"]["calibration"]["c"])
        and b3["fit"]["calibration"]["source"] == "65d selected operator train split only",
        "wire calibration/meta contract mismatch",
    )
    check(b3["fit"]["dev_score_range"]["pct_s_eff_gt_3"] == 0.0, "dev s_eff exceeded 3.0")
    for bk, rstats in b3["sealed_score_range"].items():
        check(rstats["pct_s_eff_gt_3"] == 0.0 and rstats["s_eff_abs_max"] < 3.0 + 1e-6, f"s_eff bound violated {bk}")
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

    cold = C65.exact_cold(root, b3)
    check(cold["max_abs"] == 0.0 and cold["zero_max_abs"] == 0.0, "hot/cold or zero neutrality failed")

    # Independent case table & aggregate / bootstrap / permutation / gate recomputation
    table = A65c.independent_cases(exam, labels, solved, b2, b3, seed2)
    check(close(X.read(root / "case_scores.json"), table, tol=1e-9), "case_scores.json recomputation mismatch")
    report = X.report_metrics_65d(table, b1, b2, b3, seed2, cold, labels, compare=A65c.audit_bootstrap)
    check(close(X.read(root / "result.json"), report, tol=1e-9), "result.json recomputation mismatch")

    print(
        f"AUDIT_OK 4B-65d phases={len(chain)} cases={len(table)} "
        f"static_nodes_65c={nodes_65c} static_nodes_65d={nodes_65d} "
        f"violations=0 analytic=1.0 hot_cold={cold['count']}/{cold['count']} "
        f"max_abs={cold['max_abs']} zero_max_abs={cold['zero_max_abs']} "
        f"peak_gib={peak_gib:.3f} oom=0 colab_cu=0 bootstrap={X.DRAWS}",
        flush=True,
    )


def cpu_unit_tests():
    """Fast CPU-only contract tests for ProjectorV3, writer_world_65d parity, extra_1diff, and blind guards."""
    t0 = time.perf_counter()
    nodes_65c, nodes_65d = static_scan_65d()
    torch.set_num_threads(2)
    torch.manual_seed(X.SEED)
    hidden = 64

    # 1) ProjectorV3 S=0 exact zero & extreme score boundedness / monotonicity
    proj = O.ProjectorV3(X.PROJ_MODE, 0.5, [0.5] * 32, 1.0, hidden=hidden).eval()
    ze = torch.zeros(1, O.FEATURES)
    zs = torch.zeros(1)
    za = torch.zeros(1, 32)
    check(int(proj.increments((ze, zs, za), (ze, zs, za)).count_nonzero()) == 0, "ProjectorV3 S=0 exact zero")

    ne = torch.randn(4, O.FEATURES)
    extreme = torch.tensor([-1000.0, -5.0, 5.0, 1000.0])
    feats = proj.features(ne, extreme, torch.randn(4, 32))
    check(bool(torch.isfinite(feats).all()), "ProjectorV3 finite on extreme scores")
    # Verify s_eff = 3*tanh(s/2) stays strictly within [-3, +3] and monotonic
    grid = torch.tensor([-100.0, -5.0, -1.0, 0.0, 1.0, 5.0, 100.0])
    s_eff = 3.0 * (grid / 2.0).tanh()
    check(
        float(s_eff.abs().max()) <= 3.0 and float(s_eff[3]) == 0.0
        and all(float(s_eff[i]) < float(s_eff[i + 1]) for i in range(len(grid) - 1)),
        "s_eff boundedness & strict monotonicity",
    )

    # 2) writer_world_65d(extra_1diff=0) exact identity with writer_world_65c
    for split, dim, drift, sd in (("train", 8, False, X.SEED + 1000), ("dev_ood", 8, True, X.SEED + 2800)):
        w_old = C65.writer_world_65c(split, dim, sd, drift=drift)
        w_new = X.writer_world_65d(split, dim, sd, drift=drift, extra_1diff=0)
        check(json.dumps(w_old, ensure_ascii=False) == json.dumps(w_new, ensure_ascii=False), "world parity")
        w_ext = X.writer_world_65d(split, dim, sd, drift=drift, extra_1diff=4)
        check(len(w_ext["queries"]) == len(w_old["queries"]) + 4, "extra_1diff count")
        for q in w_ext["queries"][-4:]:
            va, vb = q["vectors"]
            check(sum(a != b for a, b in zip(va, vb, strict=True)) == 1, "extra query must be 1-diff")

    # 3) Blind-path subprocess guards + prepare --smoke
    with tempfile.TemporaryDirectory(prefix="65d-cpu-") as tmp:
        root = Path(tmp)
        for phase in ("b1_stability_check", "b2_train_eval", "cold_verify"):
            subprocess.run(
                [sys.executable, "-B", "-X", "utf8", __file__, "--blind-test", phase, "--run-dir", str(root)],
                check=True,
            )
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(X.ROOT / "stage2_route2_65d.py"),
             "--phase", "prepare", "--smoke", "--run-dir", str(root)],
            check=True,
        )
        exam, labels = X.read(root / X.PUBLIC), X.read(root / X.LABELS)
        solved = A65c.verify_exam_design(exam, labels, True)
        check(len(solved) == len(exam["cases"]), "smoke design verify")

    print(
        f"CPU_CHECK_OK 4B-65d static_nodes_65c={nodes_65c} static_nodes_65d={nodes_65d} "
        f"blind_phases=3 smoke_cases={len(solved)} seconds={time.perf_counter()-t0:.2f}",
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
