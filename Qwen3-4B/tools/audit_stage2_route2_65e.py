"""Independent read-only evidence audit and CPU contract verification for 4B-65e-full."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True

import torch
from safetensors.torch import load_file

import audit_stage2_route2_65c as A65c
import audit_stage2_route2_65d as A65d
import exp_operator_65d as O
import stage2_route2_65c as C65
import stage2_route2_65d as D65
import stage2_route2_65e as X

check = X.check
close = A65c.close


def verify_b3_65e_training(b3, smoke):
    fit = b3["fit"]
    check(
        fit["layer"] == X.INJECT_LAYER
        and fit["mode"] == X.PROJ_MODE
        and fit["selection_policy"] == "cooled_window_dev_ood_equal_mode_acc_minus_0.05_loss"
        and fit["calibration"]["source"] == "65e pinned D-bind train unique options only",
        "65e b3 metadata mismatch",
    )
    # Verify cooled dev_ood checkpoint selection replay
    top = max(fit["dev_history"], key=lambda r: r["dev_select_score"])
    check(fit["best_step"] == top["step"] and close(fit["best_dev_score"], top["dev_select_score"]), "b3 dev selection")
    if not smoke:
        # Every evaluated checkpoint must be inside cooled window (lr <= 0.12e-3)
        check(all(r["lr"] <= 1.2e-4 for r in fit["dev_history"]), "non-cooled checkpoint evaluated")
        ts = fit["train_strata"]
        check(ts["max_pair_reuse"] <= 2, f"train pair reuse exceeded cap: {ts['max_pair_reuse']}")
        core_cells = (
            "small_diff/both_pos", "middle_diff/both_pos", "large_diff/both_pos",
            "small_diff/both_neg", "middle_diff/both_neg", "large_diff/both_neg",
            "middle_diff/opposite", "large_diff/opposite",
        )
        check(all(ts["available_cells"][k] >= 30 for k in core_cells), f"starved core train cell: {ts['available_cells']}")
        # Verify exact 50/50 A/B balance per sign stratum (|n_A - n_B| <= 1)
        for s_tag, (na, nb) in ts["ab_balance_by_sign"].items():
            check(abs(na - nb) <= 1, f"imbalanced A/B orientation in {s_tag}: {na} vs {nb}")
    # Verify zero s_eff saturation everywhere
    check(fit["dev_score_range"]["pct_s_eff_gt_3"] == 0.0, "dev s_eff exceeded 3.0")
    for bk, rstats in b3["sealed_score_range"].items():
        check(rstats["pct_s_eff_gt_3"] == 0.0 and rstats["s_eff_abs_max"] < 3.0 + 1e-6, f"s_eff bound violated {bk}")


def audit(root, *, expect_smoke=None):
    nodes_65c, nodes_65d = A65d.static_scan_65d()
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
        protocol["experiment"] == "4B-65e-full"
        and protocol["upstream"] == X.seals()
        and protocol["scripts"] == X.scripts()
        and protocol["base"] == X.BASE
        and protocol["seed"] == X.SEED
        and protocol["draws"] == X.DRAWS
        and protocol["projector_mode"] == X.PROJ_MODE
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
    verify_b3_65e_training(b3, smoke)
    check(b3["projector_sha256"] == X.sha(root / X.PROJECT), "projector fingerprint mismatch")

    wire_meta = X.read(root / X.WIRE_META)
    check(
        wire_meta["layer"] == X.INJECT_LAYER
        and wire_meta["mode"] == X.PROJ_MODE
        and wire_meta["winner"] == "D-bind"
        and wire_meta["pinned_selected_op_sha256"] == X.PIN_OP65D_WEIGHTS
        and close(wire_meta["c"], b3["fit"]["calibration"]["c"]),
        "wire_meta contract mismatch",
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
    cold = C65.exact_cold(root, b3)
    check(cold["max_abs"] == 0.0 and cold["zero_max_abs"] == 0.0, "hot/cold or zero neutrality failed")

    # Combine pinned 65d write-side evidence with 65e read-side evidence and independently recompute ALL scores/bootstraps/gates
    b1 = X.read(X.OLD65D / C65.B1)
    b2_full = X.read(X.OLD65D / C65.B2)
    s2_full = X.read(X.OLD65D / C65.SEED2)
    b2, seed2 = X.slice_write_side_for_exam(b2_full, s2_full, exam, labels)
    table = A65c.independent_cases(exam, labels, solved, b2, b3, seed2)
    check(close(X.read(root / "case_scores.json"), table, tol=1e-9), "case_scores.json recomputation mismatch")
    report = X.report_metrics_65e(table, b1, b2, b3, seed2, cold, labels, compare=A65c.audit_bootstrap)
    check(close(X.read(root / "result.json"), report, tol=1e-9), "result.json recomputation mismatch")

    print(
        f"AUDIT_OK 4B-65e phases={len(chain)} cases={len(table)} "
        f"static_nodes_65c={nodes_65c} static_nodes_65d={nodes_65d} "
        f"violations=0 analytic=1.0 hot_cold={cold['count']}/{cold['count']} "
        f"max_abs={cold['max_abs']} zero_max_abs={cold['zero_max_abs']} "
        f"peak_gib={peak_gib:.3f} oom=0 colab_cu=0 bootstrap={X.DRAWS}",
        flush=True,
    )


def cpu_unit_tests():
    t0 = time.perf_counter()
    nodes_65c, nodes_65d = A65d.static_scan_65d()
    # Verify blind-path guards for b3_wire_eval (10 probes) and cold_verify (12 probes), plus prepare --smoke
    with tempfile.TemporaryDirectory(prefix="65e-cpu-") as tmp:
        root = Path(tmp)
        for phase in ("b3_wire_eval", "cold_verify"):
            subprocess.run(
                [sys.executable, "-B", "-X", "utf8", __file__, "--blind-test", phase, "--run-dir", str(root)],
                check=True,
            )
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(X.ROOT / "stage2_route2_65e.py"),
             "--phase", "prepare", "--smoke", "--run-dir", str(root)],
            check=True,
        )
        exam, labels = X.read(root / X.PUBLIC), X.read(root / X.LABELS)
        solved = A65c.verify_exam_design(exam, labels, True)
        check(len(solved) == len(exam["cases"]), "smoke design verify")

    print(
        f"CPU_CHECK_OK 4B-65e static_nodes_65c={nodes_65c} static_nodes_65d={nodes_65d} "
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
