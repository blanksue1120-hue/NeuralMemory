"""Independent read-only end-to-end auditor for 4B-62-full + 4B-62-final."""
import sys
from collections import Counter, defaultdict
import math

sys.dont_write_bytecode = True

import numpy as np
import endgame_thinking_boss_62 as E
import audit_endgame_thinking_boss_62 as A
import finalize_endgame_62 as F

check, read, same = E.check, E.read, A.same


def check_outputs_split(src, dst, data, p62, tk):
    stages = [read(src / f) for f in (E.LEGACY, E.LONG, E.DIAG)]
    requests = [E.legacy_jobs(data, p62), E.long_jobs(data, p62), E.diag_jobs(data, p62, tk)]
    predictions, memory, timings = {}, {}, {}
    for stage, (jobs, singles) in zip(stages, requests, strict=True):
        check(stage["oom"] == 0 and stage["frozen"] == dict(base_before=E.BASE, base_after=E.BASE), "frozen decode")
        same(set(stage["text"]), {f"{k}/{tag}" for k, tag in jobs}, "job coverage")
        for k, tag in jobs:
            row = stage["text"][k + "/" + tag]
            A.canonical_gen(tk, row, jobs[k, tag])
            predictions.setdefault(k, {})[tag] = row
            check(("timing" in row) == ((k, tag) in singles), "batch=1 coverage")
            if "timing" in row:
                timings.setdefault(k, {})[tag] = row
        for k, v in stage["nm"].items():
            trace = v["forward_trace"]
            check(trace[0][0] == "router" and v["prompt_tokens"] == sum(r[1] for r in trace)
                  and v["total_gen_tokens"] == sum(r[2] for r in trace)
                  and v["consulted_mem"] == any(r[0] == "mem" for r in trace), "NM telemetry")
            check(v["text"] == tk.decode(v["ids"], skip_special_tokens=True).strip(), "NM answer")
            check((v["route"]["key"] in E.M.MISSING) == (v["action"] == "ASK_CLARIFY"), "NM static route")
            memory[k] = v
            timings.setdefault(k, {})[E.NM] = v
    same(set(stages[0]["nm"]), set(data["timing_legacy"]), "legacy live full stack")
    same(set(stages[1]["nm"]), {r["id"] for r in data["long"] + data["cross"]}, "long/cross live full stack")
    cold = read(dst / E.COLD)
    plan = E.parity_plan(data)
    expected = {k + "/" + tag for group in ("legacy", "long", "en") for k, tag in plan[group]}
    same(set(cold["text"]), expected, "cold text set")
    same(set(cold["nm"]), plan["nm"], "cold memory set")
    check(cold["frozen"] == dict(base_before=E.BASE, base_after=E.BASE) and cold["oom"] == 0, "cold base")
    for k in expected:
        ident, tag = k.split("/")
        same({f: v for f, v in cold["text"][k].items() if f != "timing"},
             {f: v for f, v in predictions[ident][tag].items() if f != "timing"}, k + " hot/cold")
    for k, v in cold["nm"].items():
        same(v, {f: x for f, x in memory[k].items() if f != "timing"}, k + " hot/cold NM")
    check(len(expected) + len(plan["nm"]) >= 32, "parity population")
    return predictions, memory, timings, stages[1]["extra"]


def verify_cases_split(src, dst, data, labels, p62, pred, memory, timing, trace):
    sealed = A.lookups()
    grade = read(dst / E.GRADE)
    check(grade["base_before"] == grade["base_after"] == E.BASE
          and grade["oom"] == grade["invalid"] == 0, "judge gate")
    target = E.judge_requests(data, labels, read(src / E.DIAG)["text"], p62)
    wrapped_seen = 0
    total_seen = 0
    for track, rows in target.items():
        awarded = grade["tracks"][track]
        same(set(awarded), {f"{k}/{tag}" for k, tag in rows}, "judge coverage")
        for (k, tag), req in rows.items():
            total_seen += 1
            r = awarded[k + "/" + tag]
            v, w = F.parse_verdict_62(r["text"])
            check(v == r["verdict"] and v in ("YES", "NO") and w == r["wrapped"]
                  and r["prompt_sha"] == E.N.prompt_digest(req), "judge transcript")
            wrapped_seen += int(w)
    check(total_seen == grade["total"] and wrapped_seen == grade["wrapped_count"], "judge counts")

    cases = read(dst / "case_scores.json")
    observed = {r["id"]: r for r in cases}
    expected = {r["id"]: (z, r) for z in ("legacy", "cn", "long", "cross", "loop", "en") for r in data[z]}
    expected.update({k: ("routing_only", {}) for k in data["routing_only"]})
    check(len(cases) == len(observed) and observed.keys() == expected.keys(), "case coverage")
    for k, (zone, x) in expected.items():
        g = labels[k]
        row = observed[k]
        same(row["zone"], zone, k + " zone")
        same(row["cluster"], g["cluster"], k + " pair")
        answer = g["answer"]
        vals, clipping = {}, {}
        groups = [x.get("bank", g.get("stratum")), "ALL"]
        if zone == "routing_only":
            groups = g["groups"]
            vals[E.NM] = {"route_accuracy": sealed["static"][k]["values"]["4B_61b_Probe_Guard"]}
        elif zone == "legacy":
            groups = g["groups"]
            v = sealed["static"][k]["values"]
            vals.update({E.NM: dict(em=v["4B_61b_Probe_Guard"]), E.OFF: dict(em=v["4B_fullcomp"])})
        elif zone == "cn":
            vals.update({E.OFF: sealed["old"][k]["values"]["4B_full"],
                         E.NM: sealed["cn"][k]["values"]["4B_60b_80b"]})
        elif zone == "loop":
            groups += ["control" if g["control"] else "missing"]
            b = sealed["loop"][g["i"]]["values"]
            vals[E.NM] = dict(em=b["pre_probe_guard"], abstain=b["ask_probe_guard"])
        elif zone == "long":
            groups = [str(x["goal"]), "ALL", f"{x['goal']}/{x['bank']}"]
        elif zone == "en":
            a, b = sealed["en"][k], sealed["en_native"][k]
            check(a["qid"] == g["qid"], k + " qid")
            groups.extend(t for t in a["groups"] if t not in groups and t != "ALL_500")
            for track in E.TRACKS:
                for mode in ("s14", "v2"):
                    for key, bank, tag in (("4B_full_user_nothink", a["tracks"], "4B_full_user"),
                                           ("NoteLoRA-4B-EN", b["values"], "4B_native_en240b")):
                        if tag + "_" + mode in bank.get(track, {}):
                            vals[f"{track}/{key}_{mode}"] = bank[track][tag + "_" + mode]
        same(row["groups"], groups, k + " groups")
        use_lexical = zone == "cn" or (zone == "long" and x["source"].startswith("c"))

        def cn(text):
            if not use_lexical:
                return {"em": E.D.em(text, answer)}
            a_s, b_s = E.D.norm(text), E.D.norm(answer)
            return dict(em=int(a_s == b_s), contain=int(bool(b_s) and b_s in a_s),
                        token_f1=2 * sum((Counter(a_s) & Counter(b_s)).values()) / max(1, len(a_s) + len(b_s)))

        if zone in ("cross", "long"):
            m = memory[k]
            vals[E.NM] = cn(m["text"]) | dict(
                route_ambiguous=int(m["route"]["key"] == "AMBIGUOUS"),
                route_missing=int(m["route"]["key"] == "MISSING"),
                mem_invoked=int(m["consulted_mem"]),
            )
            if zone == "long":
                routes = trace["routes"][k]
                vals[E.NM].update(
                    distractor_turns=sum(w is not None for w in x["noise"]),
                    distractor_skipped=sum(w is not None and v["key"] == "="
                                           for v, w in zip(routes, x["noise"], strict=True)),
                    slots=len({r["key"] for r in routes} - {"="}),
                )
        for tag, r in pred.get(k, {}).items():
            if r["closed_think"] is not None:
                clipping[tag] = int(not r["closed_think"])
            if zone == "en":
                for track, grades in grade["tracks"].items():
                    if (v := grades.get(k + "/" + tag)) is not None:
                        hit = int(v["verdict"] == "YES" and r["closed_think"])
                        refusal = int(bool(E.D.refuse_pattern().search(r["text"])))
                        vals[track + "/" + tag] = dict(
                            raw_judge=hit, clean_judge=hit * (g["ab"] or not refusal),
                            refusal_rate=refusal, **E.N.en_lexical(r["text"], answer),
                        )
            elif zone != "legacy" or tag != E.OFF:
                vals[tag] = cn(r["text"])
                if zone == "loop":
                    vals[tag]["abstain"] = E.D.em(r["text"], "信息不足")
                    if x["bank"] == "S4a_action":
                        vals[tag]["agree"] = E.D.em(r["text"], "可以")
        same(row["truncation"], clipping, k + " truncation")
        same(row["values"], vals, k + " scores")
        same(row["timing"], {tag: {f: r[f] for f in ("prompt_tokens", "think_tokens", "answer_tokens",
                                                     "total_gen_tokens")} | r["timing"]
                             for tag, r in timing.get(k, {}).items()}, k + " telemetry")
    return cases, wrapped_seen


def main():
    src, dst = F.SRC, F.DST
    src_chain, src_pids = F.verify_source()
    dst_chain, dst_pids = F.chain_final(dst, F.PHASES)
    check(src_pids.isdisjoint(dst_pids), "overlapping PIDs between 4B-62-full and 4B-62-final")
    p62 = read(src / "protocol.json")
    pf = read(dst / "protocol.json")
    check(p62["smoke"] is False and p62["scripts"] == E.scripts(), "4B-62-full scripts")
    check(pf["scripts"] == F.own_scripts() and pf["source_chain"] == src_chain, "4B-62-final scripts/chain")
    same(p62["seals"], E.assets(), "upstream seals")
    same(pf["seals"], p62["seals"], "final seals match")
    tk = E.tokenizer()
    data, labels, leakage = E.materials(False, tk)
    same(leakage, p62["leakage"], "noise provenance and zero leakage")
    check(leakage["violations"] == 0, "leakage hard gate")
    same(data, read(src / E.PUB), "public inputs")
    same(labels, read(src / E.GOLD), "private labels")
    pred, nm, timing, trace = check_outputs_split(src, dst, data, p62, tk)
    A.recount_slots(src, data, trace, tk)
    rows, wrapped = verify_cases_split(src, dst, data, labels, p62, pred, nm, timing, trace)
    n = A.verify_statistics(dst, rows, trace, data)
    print(f"AUDIT_OK upstream_phases=4 final_phases=4 pids={len(src_pids)+len(dst_pids)} "
          f"hot/cold={n}/{n} max_abs=0.0 violations=0 invalid_judge=0 wrapped_judge={wrapped} "
          f"OOM=0 overflow=0 raw_biyong=0 draws=10000")


if __name__ == "__main__":
    main()
