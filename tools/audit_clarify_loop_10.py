"""Independent read-only audit for 1.7B-10 (ClarifyLoRA + 3-path multi-slot blind interactive loop)."""
import sys
sys.dont_write_bytecode = True
import argparse, json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd() / "tools"))
import clarify_loop_10 as C
from clarify_loop_10 import H, A, W, T, R, U, B, S, L, require


def verify_manifests(root, prep_only):
    previous, seen, pids = {}, set(), set()
    for phase in C.PHASES[:1] if prep_only else C.PHASES:
        m = W.verify_stage(root, phase)
        require(m["previous"] == previous and m["pid"] not in pids and m["seconds"] > 0, f"process chain {phase}")
        pids.add(m["pid"])
        require(not seen.intersection(m["files"]), f"overwritten files in {phase}")
        seen.update(m["files"])
        previous[phase] = R.digest(root / f"{phase}.manifest.json")
    if not prep_only:
        expected = seen | {f"{k}.manifest.json" for k in previous}
        require(expected == {x.relative_to(root).as_posix() for x in root.rglob("*") if x.is_file()}, "unsealed outputs")
    return pids


def verify_prepare(root, p):
    c = p["config"]
    require(p["experiment"] == "1.7B-10" and c == C.config(c["tiny"]) and C.scripts() == p["scripts"], "script/config")
    require(p["assets"] == C.pins() and p["official"] == T.OFFICIAL and p["seals"] == C.SEALS, "pinned upstream")
    official = T.official_pins()
    require(R.model_manifest(Path(p["model_dir"])) == p["model_files"]
            and (c["tiny"] or p["model_files"] == official), "model bytes")
    R.verify(W.FOUR, S.SEALED_EVAL_02 | H.V.V3_SEAL)
    R.verify(W.SEVEN, W.P07)
    R.verify(A.EIGHT, A.P08)
    R.verify(H.NINE, H.P09)
    R.verify(C.NINEB, C.P09B)
    require(p["writer_sha256"] == R.digest(C.writer_path(root, c))
            and p["router_sha256"] == R.digest(C.router_path(root, c)), "frozen LoRA pins")
    if not c["tiny"]:
        require(p["writer_sha256"] == H.P09["cold_input/writer.safetensors"], "V5.1 not frozen")
        require(p["router_sha256"] == C.P09B["cold_input/router.safetensors"], "SlotRouter v2 not frozen")
        require(c["steps"] == 600 and c["batch_size"] == 16 and c["eval_every"] == 150, "fit plan")
    train, dev = [list(C.clarify_samples(i)) for i in (False, True)]
    require(C.digest(train) == p["clarify"]["train"]["sha256"]
            and C.digest(dev) == p["clarify"]["dev"]["sha256"], "train/dev seal")
    for label, rows in (("train", train), ("dev", dev)):
        for r in rows:
            require(C.judge_clarify(r["gold"], r["check"] | {"question": r["question"]}) == "accepted",
                    f"gold invalid in {label}")
    cases, tickets = C.build_eval_suite(c["tiny"])
    require(cases == R.read(root / "private/cases.json") and tickets == R.read(root / "private/tickets.json"), "eval seal")
    pub = R.read(root / "cold_input/public_cases.json")
    require(len(pub) == len(cases) and all("gold" not in x and "donor_gold" not in x for x in pub), "public leak")
    checks = C.split_checks(train, dev, cases, tickets)
    require(checks == p["splits"] and not any(v for g in checks["checks"].values() for v in g.values()), "leakage")
    print("PREPARE_AUDIT_OK", *p["seals"], "cases", len(cases), "tickets", len(tickets),
          "comparisons", len(checks["checks"]), "violations=0 overflow=0", flush=True)


def verify_train(root, p):
    c = p["config"]
    rec = R.read(root / "clarify_summary.json")
    state = R.load_file(C.clarify_path(root))
    require(rec["base_before"] == rec["base_after"] and (c["tiny"] or rec["base_before"] == T.OFFICIAL), "base drift")
    require(0 <= rec["ce"] <= 0.01 and sum(x.numel() for x in state.values()) == rec["params"]
            and (c["tiny"] or rec["params"] == 8716288), "clarify params")
    for key, x in state.items():
        require(key.endswith((".A", ".B")) and x.dtype == torch.float32 and torch.isfinite(x).all()
                and x.shape[0 if key.endswith(".A") else 1] == 8, "r=8")
    logs = [json.loads(s) for s in (root / "clarify.jsonl").read_text(encoding="utf-8").splitlines()]
    require(len(logs) == c["steps"] and all(r["step"] == i and np.isfinite(r["loss"]) for i, r in enumerate(logs, 1)),
            "train log")
    dev = list(C.clarify_samples(True))
    for v in rec["curve"]:
        reasons = [C.judge_clarify(y, x["check"] | {"question": x["question"]}) for x, y in zip(dev, v["outputs"], strict=True)]
        require(reasons == v["reasons"] and sum(r == "accepted" for r in reasons) / len(reasons) == v["valid_rate"],
                "dev recompute")
    best = max(rec["curve"], key=lambda v: (v["valid_rate"], -v["step"]))
    require(best["step"] == rec["selected_step"] and best["weight_digest"] == U.adapter_digest(state), "selection")
    return rec["base_before"]


def verify_interact_and_cold(root, p, pids):
    inter = R.read(root / "interact_summary.json")
    cold = R.read(root / "cold_summary.json")
    require(inter["frozen"] == cold["frozen"], "frozen drift interact/cold")
    require(cold["private_open_blocked"] and set(cold["blocked"]) == {"cases.json", "tickets.json", "interact_trace.json", "hot_ref.json"},
            "cold isolation")
    require(set(inter["blocked"]) == {"tickets.json", "cases.json"}, "interact isolation")
    require(inter["simulator_pid"] not in pids, "simulator shared pid")
    require(all(v["good"] == "accepted" and v["bad"] != "accepted" for v in inter["simulator_checks"].values()),
            "simulator checks")
    jobs = R.read(root / "cold_input/cold_jobs.json")
    for nt in jobs["notes"]:
        require(len(nt.encode("utf-8")) <= 80, "note 80B overflow")
    bank = R.load_file(root / "cold_input/updated_states.safetensors")
    require(len(bank) == 6 and all(v.dtype == torch.bfloat16 and len(v) == len(jobs["notes"]) for v in bank.values()),
            "state bank shape")
    sigs = R.read(root / "cold_preds.json")["signals"]
    hot = R.read(root / "hot_ref.json")
    require(len(sigs) == len(jobs["jobs"]) and len(hot) == inter["n_hot"] and hot == sigs[:len(hot)], "hot/cold parity")
    # Re-verify every simulator judgment in interact_trace independently!
    cases = R.read(root / "private/cases.json")
    tickets = {x["cid"]: x for x in R.read(root / "private/tickets.json")}
    trace = R.read(root / "interact_trace.json")["rows"]
    require(len(trace) == len(cases), "trace length")
    for c_row, tr in zip(cases, trace, strict=True):
        if not c_row["control"]:
            t = tickets[c_row["cid"]]
            for tag in ("clarify", "bare", "bare07"):
                expect = C.simulate_reply(tr["asks"][tag], t)
                require(expect == tr["sim"][tag], f"sim mismatch cid={c_row['cid']} tag={tag}")
    return cold["frozen"]["base"], len(hot)


def verify_score(root, p):
    res = R.read(root / "result.json")
    scored = R.read(root / "case_scores.json")
    cases = R.read(root / "private/cases.json")
    require(len(scored) == len(cases), "scored len")
    missing = [x for x in scored if not x["control"]]
    controls = [x for x in scored if x["control"]]
    require(res["overall_missing"]["n"] == len(missing) and res["controls"]["ALL_CTRL"]["n"] == len(controls), "counts")
    # Independently recompute primary valid-ask & cold-recovery bootstrap CIs!
    for label, fn in (
        ("valid: clarify - bare", lambda r: r["valid_clarify"] - r["valid_bare"]),
        ("valid: clarify - bare07", lambda r: r["valid_clarify"] - r["valid_bare07"]),
        ("cold_own_sym: clarify - no_wb", lambda r: r["clarify_own_sym"] - r["no_wb_sym"]),
        ("cold_own_sym: clarify - bare", lambda r: r["clarify_own_sym"] - r["bare_own_sym"]),
        ("e2e_sym_own: clarify - no_wb", lambda r: r["e2e_sym_clarify_own"] - r["no_wb_sym"]),
    ):
        got = C.boot_ci(missing, fn)
        require(got == res["overall_missing"]["contrasts"][label], f"CI mismatch {label}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    R.libraries()
    pids = verify_manifests(root, args.prepare_only)
    p = R.read(root / "protocol.json")
    verify_prepare(root, p)
    if args.prepare_only:
        return
    base_tr = verify_train(root, p)
    base_cold, n_hot = verify_interact_and_cold(root, p, pids)
    require(base_tr == base_cold, "base digest mismatch")
    verify_score(root, p)
    print(f"AUDIT_OK: {len(pids)} distinct PIDs + isolated simulator; hot/cold={n_hot}/{n_hot} max_abs=0.0; "
          f"private_open_blocked=true; overflow=0; 10000 mirror-cluster draws; tiny={p['config']['tiny']}")


if __name__ == "__main__":
    main()
