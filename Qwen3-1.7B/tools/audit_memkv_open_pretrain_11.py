"""Independent read-only auditor for 1.7B-11 (Open-domain self-supervised MemKV pretraining pilot)."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import memkv_repro as R
import memkv_open_pretrain_11 as E


def check_true(cond: bool, msg: str, failures: list[str]) -> None:
    if not cond:
        failures.append(msg)


def audit_run(root: Path) -> int:
    R.libraries()
    failures: list[str] = []

    p = R.read(root / "protocol.json")
    check_true(p.get("experiment") == "1.7B-11", "Wrong experiment id", failures)

    # 1. Verify scripts, upstream, model, baseline 02b, sealed 09b, and inputs hashes
    try:
        R.verify(E.ROOT, p["scripts"])
    except Exception as e:
        failures.append(f"Script SHA mismatch: {e}")
    try:
        R.verify(R.UPSTREAM, p["upstream_files"])
    except Exception as e:
        failures.append(f"Upstream SHA mismatch: {e}")
    try:
        R.verify(R.MODEL, p["model_files"])
    except Exception as e:
        failures.append(f"Model SHA mismatch: {e}")
    try:
        inputs = R.read(root / "inputs.json")
        R.verify(root, inputs)
    except Exception as e:
        failures.append(f"Inputs SHA mismatch: {e}")

    check_true(
        p["sealed_09b_episodes_sha256"] == E.SEALED_09B_EPISODES_SHA256,
        "Sealed 09b episodes SHA mismatch",
        failures,
    )
    check_true(
        p["baseline_02b_sha256"] == E.BASELINE_02B_SHA256,
        "Baseline 02b adapter SHA mismatch",
        failures,
    )

    # 2. Zero-leakage corpus checks
    corp = p["corpora"]
    check_true(corp["train_eval_prefix_overlap"] == 0, f"Prefix overlap={corp['train_eval_prefix_overlap']}", failures)
    check_true(corp["train_eval_title_overlap"] == 0, f"Title overlap={corp['train_eval_title_overlap']}", failures)
    check_true(corp["train_qa_raw_hits"] == 0, f"Train QA raw hits={corp['train_qa_raw_hits']}", failures)

    # 3. Verify 6 distinct OS PIDs across phases
    phase_names = ("prepare", "train-pretrain", "train-stage2", "cold-write", "cold-read", "score")
    pids = {}
    for ph in phase_names:
        mpath = root / f"{ph}.manifest.json"
        if not mpath.exists():
            failures.append(f"Missing manifest: {mpath.name}")
            continue
        m = R.read(mpath)
        pids[ph] = m["pid"]
    check_true(len(set(pids.values())) == len(phase_names), f"Non-distinct phase PIDs: {pids}", failures)

    # 4. Frozen base digest & training parity gates
    s1 = R.read(root / "stage1_summary.json")
    s2 = R.read(root / "stage2_summary.json")
    cw = R.read(root / "cold_write_summary.json")
    cr = R.read(root / "cold_read_summary.json")
    check_true(s1["base_before"] == s1["base_after"], "Stage-1 frozen base digest changed!", failures)
    check_true(s2["base_before"] == s2["base_after"], "Stage-2 frozen base digest changed!", failures)
    check_true(s1["base_after"] == s2["base_before"] == cw["base_digest"] == cr["base_digest"],
               "Base digest mismatch across phases!", failures)
    pg = s1["parity_gates"]
    check_true(pg["no_slot_diff"] <= p["gates"]["no_slot_diff"], f"no_slot_diff failed: {pg}", failures)
    check_true(
        pg["grad_ckpt_forward_max_abs"] <= p["gates"]["grad_ckpt_forward_max_abs"],
        f"grad_ckpt_forward failed: {pg}",
        failures,
    )
    check_true(
        pg["grad_ckpt_grad_max_abs"] <= p["gates"]["grad_ckpt_grad_max_abs"],
        f"grad_ckpt_grad failed: {pg}",
        failures,
    )

    # Verify Stage-2 ONLY trained narrow SFT on original 6 02b topics
    check_true(
        set(s2["narrow_topics"]) <= set(E.B.TOPICS.keys()),
        f"Stage-2 leaked unseen topics: {s2['narrow_topics']}",
        failures,
    )

    # 5. Blind cold-read lock & ce=null check
    check_true(cr.get("private_open_blocked") is True, "cold-read did not block private/!", failures)
    qa_preds = R.read(root / "cold_qa_predictions.json")
    for name in E.ADAPTER_KEYS:
        for cond in E.CONDITIONS:
            for row in qa_preds[name][cond]:
                if row.get("ce") is not None:
                    failures.append(f"Non-null ce in blind cold_qa_predictions: {name}/{cond}/qid={row.get('qid')}")
                    break

    # 6. Independent hot/cold parity & full metric + Bootstrap recomputation
    res = R.read(root / "result.json")
    art_res = R.read(root / "cold_article_results.json")
    qa_scores = R.read(root / "qa_case_scores.json")
    hot_ref = R.read(root / "hot_ref.json")
    qa_truth = {t["qid"]: t for t in R.read(root / "private" / "qa_truth.json")}

    for name in E.ADAPTER_KEYS:
        check_true(
            res["hot_parity"]["articles"][name] <= p["gates"]["hot_cold_article_nll_max_abs"],
            f"Hot/cold article NLL mismatch on {name}: {res['hot_parity']['articles'][name]}",
            failures,
        )
        check_true(
            res["hot_parity"]["qa"][name]["rate"] >= p["gates"]["hot_cold_qa_token_parity"],
            f"Hot/cold QA token mismatch on {name}: {res['hot_parity']['qa'][name]}",
            failures,
        )
        # Re-verify hot_ref independently
        cold_qa_map = {r["qid"]: r for r in qa_preds[name]["memory_correct_fp32"]}
        for hr in hot_ref["qa"][name]:
            check_true(hr["ids"] == cold_qa_map[hr["qid"]]["ids"], f"Hot/cold QA ids differ: {name} qid={hr['qid']}", failures)

    # Independently recompute all EM and key Bootstrap contrasts from raw rows
    c = p["config"]
    draws, bseed = c["bootstrap_draws"], c["bootstrap_seed"]
    for name in E.ADAPTER_KEYS:
        # Re-verify EM normalization directly from cold predictions + private truth
        for cond in E.CONDITIONS:
            pmap = {r["qid"]: r for r in qa_preds[name][cond]}
            for sc in qa_scores[name][cond]:
                tr = qa_truth[sc["qid"]]
                pr = pmap[sc["qid"]]
                em_re = int(E.B.normalize(pr["text"]) == E.B.normalize(tr["gold"]))
                if em_re != sc["em"]:
                    failures.append(f"EM recompute mismatch {name}/{cond}/qid={sc['qid']}")
                    break

        # Recompute OPEN_ALL_5 EM & CE means and donor contrast CI
        open_set = set(E.OPEN_QA_BANKS)
        rc_rows = [r for r in qa_scores[name]["memory_correct_fp32"] if r["bank"] in open_set]
        rd_rows = [r for r in qa_scores[name]["memory_donor_fp32"] if r["bank"] in open_set]
        em_mean = round(sum(r["em"] for r in rc_rows) / len(rc_rows), 5)
        ce_mean = round(sum(r["ce"] for r in rc_rows) / len(rc_rows), 5)
        rep = res["qa"][name]["OPEN_ALL_5"]["conditions"]["memory_correct_fp32"]
        check_true(abs(em_mean - rep["em"]) <= 1e-6, f"OPEN_ALL_5 EM mismatch {name}: {em_mean} vs {rep['em']}", failures)
        check_true(abs(ce_mean - rep["ce"]) <= 1e-6, f"OPEN_ALL_5 CE mismatch {name}: {ce_mean} vs {rep['ce']}", failures)

        cl_em = defaultdict(list)
        for ra, rb in zip(rc_rows, rd_rows, strict=True):
            cl_em[(ra["bank"], ra["pair"])].append(ra["em"] - rb["em"])
        ci_re = E.cluster_bootstrap_ci(cl_em, draws, bseed + 31)
        ci_rep = res["qa"][name]["OPEN_ALL_5"]["contrasts"]["em_correct_minus_donor"]
        check_true(ci_re == ci_rep, f"OPEN_ALL_5 EM bootstrap mismatch {name}: {ci_re} vs {ci_rep}", failures)

        # Recompute article reoccur NLL donor gain bootstrap
        a2_c = art_res[name]["art2"]["memory_correct_fp32"]
        a2_d = art_res[name]["art2"]["memory_donor_fp32"]
        diffs = [
            -(rc["reoccur_nll"] - rd["reoccur_nll"])
            for rc, rd in zip(a2_c, a2_d, strict=True)
            if rc["reoccur_nll"] is not None and rd["reoccur_nll"] is not None
        ]
        aci_re = E.paired_bootstrap_ci(diffs, draws, bseed + 1)
        aci_rep = res["articles"][name]["art2_contrasts"]["reoccur_nll"]["gain_over_donor"]
        check_true(aci_re == aci_rep, f"Article reoccur bootstrap mismatch {name}: {aci_re} vs {aci_rep}", failures)

    if failures:
        print("AUDIT_FAIL")
        for f in failures:
            print("  -", f)
        return 1

    print(
        f"AUDIT_OK (pids={list(pids.values())}, private_blocked=True, "
        f"no_slot={pg['no_slot_diff']}, grad_ckpt_fwd={pg['grad_ckpt_forward_max_abs']}, "
        f"grad_ckpt_grad={pg['grad_ckpt_grad_max_abs']:.2e}, "
        f"hot_qa={ {k: v['rate'] for k, v in res['hot_parity']['qa'].items()} })"
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description="Independent read-only auditor for 1.7B-11")
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    raise SystemExit(audit_run(Path(args.run_dir).resolve()))


if __name__ == "__main__":
    main()
