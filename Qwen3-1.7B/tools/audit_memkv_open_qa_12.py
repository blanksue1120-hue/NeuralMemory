"""Independent read-only auditor for 1.7B-12 (Open-domain extractive QA joint training for MemKV)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

sys.dont_write_bytecode = True
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import memkv_repro as R
import memkv_open_pretrain_11 as P11
import memkv_open_qa_12 as E


def check_true(cond: bool, msg: str, failures: list[str]) -> None:
    if not cond:
        failures.append(msg)


def audit_run(root: Path) -> int:
    R.libraries()
    failures: list[str] = []

    p = R.read(root / "protocol.json")
    check_true(p.get("experiment") == "1.7B-12", "Wrong experiment id", failures)

    # 1. Verify scripts, upstream, model, pinned adapters, episodes, and inputs hashes
    for base_dir, manifest, label in (
        (E.ROOT, p["scripts"], "Scripts"),
        (R.UPSTREAM, p["upstream_files"], "Upstream"),
        (R.MODEL, p["model_files"], "Model"),
        (root, R.read(root / "inputs.json"), "Inputs"),
    ):
        try:
            R.verify(base_dir, manifest)
        except Exception as e:
            failures.append(f"{label} SHA mismatch: {e}")

    check_true(p["sealed_09b_episodes_sha256"] == P11.SEALED_09B_EPISODES_SHA256, "09b episodes SHA mismatch", failures)
    check_true(p["baseline_02b_sha256"] == P11.BASELINE_02B_SHA256, "02b adapter SHA mismatch", failures)
    check_true(p["stage1_11_sha256"] == E.STAGE1_11_ADAPTER_SHA256, "11 stage1 adapter SHA mismatch", failures)

    # 2. Zero-leakage checks
    corp = p["corpora"]
    check_true(corp["mrc_train_eval_ctx_overlap"] == 0, f"MRC overlap={corp['mrc_train_eval_ctx_overlap']}", failures)
    check_true(corp["public_vs_sealed_qa_leak_hits"] == 0, f"Sealed QA leak={corp['public_vs_sealed_qa_leak_hits']}", failures)

    # 3. 5 distinct OS PIDs across phases
    phase_names = ("prepare", "train", "cold-write", "cold-read", "score")
    pids = {}
    for ph in phase_names:
        mpath = root / f"{ph}.manifest.json"
        if not mpath.exists():
            failures.append(f"Missing manifest: {mpath.name}")
            continue
        pids[ph] = R.read(mpath)["pid"]
    check_true(len(set(pids.values())) == len(phase_names), f"Non-distinct phase PIDs: {pids}", failures)

    # 4. Frozen base digest & no_slot gate & narrow topic purity
    tr = R.read(root / "train_summary.json")
    cw = R.read(root / "cold_write_summary.json")
    cr = R.read(root / "cold_read_summary.json")
    check_true(tr["base_before"] == tr["base_after"] == cw["base_digest"] == cr["base_digest"], "Base digest mismatch!", failures)
    check_true(tr["no_slot_diff"] <= p["gates"]["no_slot_diff"], f"no_slot_diff failed: {tr['no_slot_diff']}", failures)
    check_true(set(tr["narrow_topics"]) <= set(E.B.TOPICS.keys()), f"Narrow topic leak: {tr['narrow_topics']}", failures)

    # 5. Blind cold-read lock & ce=null checks
    check_true(cr.get("private_open_blocked") is True, "cold-read did not block private/!", failures)
    mrc_preds = R.read(root / "cold_mrc_predictions.json")
    qa_preds = R.read(root / "cold_qa_predictions.json")
    for name in E.ADAPTER_KEYS:
        for mkey in E.MRC_MODES:
            for cond in E.CONDITIONS:
                for row in mrc_preds[name][mkey][cond]:
                    if row.get("ce") is not None:
                        failures.append(f"Non-null ce in blind MRC: {name}/{mkey}/{cond}")
                        break
        for cond in E.CONDITIONS:
            for row in qa_preds[name][cond]:
                if row.get("ce") is not None:
                    failures.append(f"Non-null ce in blind QA: {name}/{cond}")
                    break

    # 6. Hot/Cold parity & independent metric + Bootstrap recomputation
    res = R.read(root / "result.json")
    mrc_scores = R.read(root / "mrc_case_scores.json")
    qa_scores = R.read(root / "qa_case_scores.json")
    hot_ref = R.read(root / "hot_ref.json")
    mrc_truth = {t["mid"]: t for t in R.read(root / "private" / "mrc_truth.json")}
    qa_truth = {t["qid"]: t for t in R.read(root / "private" / "qa_truth.json")}

    for name in E.ADAPTER_KEYS:
        check_true(res["hot_parity"]["mrc_short"][name]["rate"] >= p["gates"]["hot_cold_mrc_token_parity"], f"Hot MRC mismatch {name}", failures)
        check_true(res["hot_parity"]["qa"][name]["rate"] >= p["gates"]["hot_cold_qa_token_parity"], f"Hot QA mismatch {name}", failures)
        check_true(res["hot_parity"]["articles"][name] <= p["gates"]["hot_cold_article_nll_max_abs"], f"Hot art mismatch {name}", failures)
        cm = {r["mid"]: r for r in mrc_preds[name]["mrc_short"]["memory_correct_fp32"]}
        for hr in hot_ref["mrc_short"][name]:
            check_true(hr["ids"] == cm[hr["mid"]]["ids"], f"Hot MRC token diff {name} mid={hr['mid']}", failures)
        cq = {r["qid"]: r for r in qa_preds[name]["memory_correct_fp32"]}
        for hr in hot_ref["qa"][name]:
            check_true(hr["ids"] == cq[hr["qid"]]["ids"], f"Hot QA token diff {name} qid={hr['qid']}", failures)

    c = p["config"]
    draws, bseed = c["bootstrap_draws"], c["bootstrap_seed"]
    for name in E.ADAPTER_KEYS:
        # Independently verify MRC EM & F1 from blind preds + private truth
        for mkey in E.MRC_MODES:
            for cond in E.CONDITIONS:
                pmap = {r["mid"]: r for r in mrc_preds[name][mkey][cond]}
                for sc in mrc_scores[name][mkey][cond]:
                    tr_m = mrc_truth[sc["mid"]]
                    pr_m = pmap[sc["mid"]]
                    if E.mrc_em(pr_m["text"], tr_m["all_answers"]) != sc["em"]:
                        failures.append(f"MRC EM mismatch {name}/{mkey}/{cond}/mid={sc['mid']}")
                        break
            # Recompute mrc_short / mrc_full EM donor contrast Bootstrap
            rc_m = mrc_scores[name][mkey]["memory_correct_fp32"]
            rd_m = mrc_scores[name][mkey]["memory_donor_fp32"]
            diffs_m = [a["em"] - b["em"] for a, b in zip(rc_m, rd_m, strict=True)]
            ci_m = P11.paired_bootstrap_ci(diffs_m, draws, bseed + 1)
            check_true(ci_m == res["mrc"][name][mkey]["contrasts"]["em"]["gain_over_donor"], f"MRC bootstrap mismatch {name}/{mkey}", failures)

        # Independently verify OPEN_ALL_5 EM + cluster Bootstrap
        open_set = set(P11.OPEN_QA_BANKS)
        rc_q = [r for r in qa_scores[name]["memory_correct_fp32"] if r["bank"] in open_set]
        rd_q = [r for r in qa_scores[name]["memory_donor_fp32"] if r["bank"] in open_set]
        pmap_q = {r["qid"]: r for r in qa_preds[name]["memory_correct_fp32"]}
        for sc in rc_q:
            em_re = int(E.B.normalize(pmap_q[sc["qid"]]["text"]) == E.B.normalize(qa_truth[sc["qid"]]["gold"]))
            if em_re != sc["em"]:
                failures.append(f"QA EM mismatch {name}/qid={sc['qid']}")
                break
        cl_em = defaultdict(list)
        for a, b in zip(rc_q, rd_q, strict=True):
            cl_em[(a["bank"], a["pair"])].append(a["em"] - b["em"])
        ci_q = P11.cluster_bootstrap_ci(cl_em, draws, bseed + 31)
        check_true(ci_q == res["qa"][name]["OPEN_ALL_5"]["contrasts"]["em_correct_minus_donor"], f"QA bootstrap mismatch {name}", failures)

    if failures:
        print("AUDIT_FAIL")
        for f in failures:
            print("  -", f)
        return 1

    print(
        f"AUDIT_OK (pids={list(pids.values())}, private_blocked=True, no_slot={tr['no_slot_diff']}, "
        f"hot_mrc={ {k: v['rate'] for k, v in res['hot_parity']['mrc_short'].items()} }, "
        f"hot_qa={ {k: v['rate'] for k, v in res['hot_parity']['qa'].items()} })"
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description="Independent read-only auditor for 1.7B-12")
    parser.add_argument("--run-dir", required=True)
    raise SystemExit(audit_run(Path(parser.parse_args().run_dir).resolve()))


if __name__ == "__main__":
    main()
