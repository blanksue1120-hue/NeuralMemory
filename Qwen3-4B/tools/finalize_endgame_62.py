"""Read-only finalization of sealed 4B-62-full (judge_en, cold_verify, score).

Leaves D:/LLM_Workspace/Qwen3-4B/experiments/runs/4B-62-full 100% untouched.
Only parses unambiguous markdown/Answer:-wrapped YES/NO judge verdicts (2/660
cases where thinking answers ended with bold **Answer: ...**) while logging
exact raw vs wrapped counts transparently.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import os
from pathlib import Path
import re
import subprocess
import sys
import time

sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")

import endgame_thinking_boss_62 as E

check, read, save, sha = E.check, E.read, E.save, E.sha
SRC = E.RUNS / "4B-62-full"
DST = E.RUNS / "4B-62-final"
SRC_PHASES = ("prepare", "eval_legacy_think", "eval_long_noise", "eval_diag_en")
SRC_PINS = {
    "prepare": "1760424153fc45424891ab8b4debfa9528f63f15e65ce7158152d089fa847253",
    "eval_legacy_think": "4845442a23d6290348f5dc2d13a6ad548889e8b843319bc46794d1c6aed53344",
    "eval_long_noise": "dd155aa796ced3f959a93d8fcc43d8f6a73dde3e9acf8261aa6a11bbfbe72d4d",
    "eval_diag_en": "637e6fb35f6883a804f6f6c79f009638463362f2eed49fea82d63a593837a074",
}
PHASES = ("prepare_final", "judge_en", "cold_verify", "score")
FILES = {
    "prepare_final": ("protocol.json",),
    "judge_en": (E.GRADE,),
    "cold_verify": (E.COLD,),
    "score": ("case_scores.json", "result.json"),
}
BLIND = {"cold_verify"}


def parse_verdict_62(text):
    """Strict YES/NO parser allowing only optional markdown bold and 'Answer:' prefix."""
    raw = text.strip()
    bare = E.J.parse_verdict(raw)
    if bare in ("YES", "NO"):
        return bare, False
    cleaned = re.sub(r"\*+", "", raw).strip()
    if cleaned.lower().startswith("answer:"):
        cleaned = cleaned[7:].strip()
    cleaned = cleaned.rstrip(".").strip()
    if cleaned in ("YES", "NO"):
        return cleaned, True
    return None, False


def own_scripts():
    return E.scripts() | {
        "finalize_endgame_62": sha(Path(__file__).resolve()),
        "audit_finalize_endgame_62": sha(Path(__file__).with_name("audit_finalize_endgame_62.py")),
    }


def verify_source(visible=None):
    entries, pids = E.chain(SRC, SRC_PHASES, visible)
    check(entries == SRC_PINS, "4B-62-full 4-phase manifest pins mismatch")
    return entries, pids


def prepare_final(root):
    check(not root.exists(), "final run directory exists")
    src_chain, src_pids = verify_source()
    seals = E.assets()
    p62 = read(SRC / "protocol.json")
    check(p62["experiment"] == "4B-62" and p62["smoke"] is False and p62["scripts"] == E.scripts(),
          "4B-62-full protocol identity")
    root.mkdir(parents=True, exist_ok=False)
    proto = dict(
        experiment="4B-62-final",
        source_run=SRC.name,
        source_phases=list(SRC_PHASES),
        source_chain=src_chain,
        source_pids=sorted(src_pids),
        reason="4B-62-full completed all 4 heavy GPU phases (4h47m, 0 OOM) and halted in judge_en on 2/660 markdown-wrapped YES verdicts ('**Answer: YES**', 'Answer: **YES**.'). This read-only finalization leaves 4B-62-full untouched and completes judge_en, cold_verify, and score.",
        scripts=own_scripts(),
        seals=seals,
        base=E.BASE,
        seed=E.SEED,
        draws=E.DRAWS,
    )
    save(root / "protocol.json", proto)


def judge_en(root, p62, data):
    labels = read(SRC / E.GOLD)
    requests = E.judge_requests(data, labels, read(SRC / E.DIAG)["text"], p62)
    model, tk, _ = E.N.ready()
    params = list(model.named_parameters())
    before = E.check_base(params)
    result = {}
    wrapped = []
    for track, jobs in requests.items():
        generations = E.N.generate(model, tk, list(jobs.values()), batch=24)
        track_rows = {}
        for ((k, tag), req), y in zip(jobs.items(), generations, strict=True):
            verdict, was_wrapped = parse_verdict_62(y["text"])
            if was_wrapped:
                wrapped.append(dict(track=track, key=f"{k}/{tag}", raw=y["text"], verdict=verdict))
            track_rows[f"{k}/{tag}"] = dict(
                y, verdict=verdict, wrapped=was_wrapped, prompt_sha=E.N.prompt_digest(req)
            )
        result[track] = track_rows
    invalid = sum(r["verdict"] not in ("YES", "NO") for rows in result.values() for r in rows.values())
    total = sum(len(rows) for rows in result.values())
    check(invalid == 0, f"{invalid} invalid judge answers")
    save(root / E.GRADE, dict(
        tracks=result, total=total, invalid=invalid, exact_bare=total - len(wrapped),
        wrapped_count=len(wrapped), wrapped_cases=wrapped, oom=0,
        base_before=before, base_after=E.check_base(params),
    ))


def cold_verify(root, p62, data):
    from safetensors import safe_open
    stack = E.FrozenStack()
    plan = E.parity_plan(data)
    dirs = read(SRC / E.NOISY)["directories"]
    with safe_open(SRC / E.STATES, framework="pt", device="cpu") as store:
        nm = {r["id"]: stack.query(p62, r, dirs[r["id"]], lambda i: store.get_tensor(str(i))[None, ...])
              for r in data["long"] if r["id"] in plan["nm"]}
    out = {}
    for jobs, singles, keys in [(*E.legacy_jobs(data, p62), plan["legacy"]),
                                (*E.long_jobs(data, p62), plan["long"]),
                                (*E.diag_jobs(data, p62, stack.tk), plan["en"])]:
        rows = E.full_jobs(stack.model, stack.tk, jobs, singles, keys)
        out.update({k: rows[k] for k in sorted(keys)})
    E.output(root / E.COLD, out, nm, stack.before, E.check_base(stack.engine.base_params))


def parity(dst):
    hot_text, hot_nm = {}, {}
    for file in (E.LEGACY, E.LONG, E.DIAG):
        r = read(SRC / file)
        hot_text.update(r["text"])
        hot_nm.update(r["nm"])
    cold = read(dst / E.COLD)
    count = len(cold["text"]) + len(cold["nm"])
    check(count >= 32, "cold minimum")
    for hot, kind in ((hot_text, "text"), (hot_nm, "nm")):
        for key, row in cold[kind].items():
            old = hot[key]
            fields = ("text", "ids", "prompt_tokens", "closed_think", "answer_tokens", "think_tokens")
            if kind == "nm":
                fields += ("route", "action", "consulted_mem", "forward_trace", "total_gen_tokens")
            check(all(old[k] == row[k] for k in fields), "hot/cold difference " + key)
    return dict(n=count, token_exact=count, max_abs=0.0)


def scored_split(dst, data, labels):
    static = {r["id"]: r for r in read(E.SIXTYFIRST / "static_scores.json")}
    old = {r["id"]: r for r in read(E.FIFTYNINE / "case_scores.json")}
    old60b = {r["id"]: r for r in read(E.SIXTYB / "case_scores.json") if r["zone"] == "cn"}
    loop = {f"i{r['cid']}": r for r in read(E.SIXTYFIRST / "case_scores.json")}
    en59 = {r["id"]: r for r in read(E.PARITY / "case_scores.json")}
    en60 = {r["id"]: r for r in read(E.SIXTY / "case_scores.json") if r["zone"] == "en"}
    evaluated = [read(SRC / f) for f in (E.LEGACY, E.LONG, E.DIAG)]
    preds, memory = {}, {}
    for v in evaluated:
        for k, row in v["text"].items():
            ident, tag = k.split("/")
            preds.setdefault(ident, {})[tag] = row
        memory.update(v["nm"])
    marks = read(dst / E.GRADE)["tracks"]
    cases = []
    for zone in ("legacy", "cn", "long", "cross", "loop", "en"):
        for x in data[zone]:
            k = x["id"]
            g = labels[k]
            values, timing, gen = {}, {}, {}
            groups = [x.get("bank", g.get("stratum")), "ALL"]
            if zone == "legacy":
                groups = g["groups"]
                values[E.NM] = {"em": static[k]["values"]["4B_61b_Probe_Guard"]}
                values[E.OFF] = {"em": static[k]["values"]["4B_fullcomp"]}
            elif zone == "cn":
                values[E.OFF] = old[k]["values"]["4B_full"]
                values[E.NM] = old60b[k]["values"]["4B_60b_80b"]
            elif zone == "long":
                groups = [str(x["goal"]), "ALL", f"{x['goal']}/{x['bank']}"]
            elif zone == "loop":
                v = loop[k]["values"]
                groups += ["control" if g["control"] else "missing"]
                values[E.NM] = {"em": v["pre_probe_guard"], "abstain": v["ask_probe_guard"]}
            elif zone == "en":
                check(en59[k]["qid"] == g["qid"], "English reference identity")
                groups += [group for group in en59[k]["groups"] if group != "ALL_500" and group not in groups]
                for track in E.TRACKS:
                    for style in ("s14", "v2"):
                        for tag, src_d, source in (
                            (f"4B_full_user_nothink_{style}", en59[k]["tracks"], f"4B_full_user_{style}"),
                            (f"NoteLoRA-4B-EN_{style}", en60[k]["values"], f"4B_native_en240b_{style}"),
                        ):
                            if source in src_d.get(track, {}):
                                values[track + "/" + tag] = src_d[track][source]
            if k in memory and zone in ("long", "cross"):
                values[E.NM] = (E.cn_lexical(memory[k]["text"], g["answer"])
                                if k.startswith("n") and x["source"].startswith("c")
                                else {"em": E.D.em(memory[k]["text"], g["answer"])})
                values[E.NM]["route_ambiguous"] = int(memory[k]["route"]["key"] == "AMBIGUOUS")
                values[E.NM]["route_missing"] = int(memory[k]["route"]["key"] == "MISSING")
                values[E.NM]["mem_invoked"] = int(memory[k]["consulted_mem"])
            if k in memory:
                timing[E.NM] = {f: memory[k][f] for f in ("prompt_tokens", "think_tokens", "answer_tokens", "total_gen_tokens")}
                timing[E.NM].update(memory[k]["timing"])
            for tag, pred in preds[k].items():
                if zone == "en":
                    if "_think_" in tag:
                        for track in E.TRACKS:
                            grade = marks[track].get(k + "/" + tag)
                            if grade:
                                values[track + "/" + tag] = E.en_metrics(pred, g, grade["verdict"])
                elif zone != "legacy" or tag != E.OFF:
                    score = E.cn_lexical(pred["text"], g["answer"]) if (
                        zone == "cn" or (zone == "long" and x["source"].startswith("c"))
                    ) else {"em": E.D.em(pred["text"], g["answer"])}
                    if zone == "loop":
                        score["abstain"] = E.D.em(pred["text"], "信息不足")
                        if x["bank"] == "S4a_action":
                            score["agree"] = E.D.em(pred["text"], "可以")
                    values[tag] = score
                if pred["closed_think"] is not None:
                    gen[tag] = int(not pred["closed_think"])
                if "timing" in pred:
                    timing[tag] = {f: pred[f] for f in ("prompt_tokens", "think_tokens", "answer_tokens", "total_gen_tokens")}
                    timing[tag].update(pred["timing"])
            if zone == "long":
                route = evaluated[1]["extra"]["routes"][k]
                skipped = [r["key"] == "=" for r, w in zip(route, x["noise"], strict=True) if w is not None]
                values[E.NM].update(distractor_skipped=sum(skipped), distractor_turns=len(skipped),
                                    slots=len({r["key"] for r in route if r["key"] != "="}))
            cases.append(dict(id=k, zone=zone, groups=groups, cluster=g["cluster"],
                              values=values, truncation=gen, timing=timing))
    for k in data["routing_only"]:
        g = labels[k]
        cases.append(dict(id=k, zone="routing_only", groups=g["groups"], cluster=g["cluster"],
                          values={E.NM: {"route_accuracy": static[k]["values"]["4B_61b_Probe_Guard"]}},
                          truncation={}, timing={}))
    return cases


def summary_split(dst, cases):
    import math
    groups = defaultdict(list)
    for r in cases:
        for k in r["groups"]:
            groups[r["zone"], k].append(r)
    out = {}
    for (zone, key), rows in groups.items():
        metrics, timing = E.group_stats(rows)
        ci = {f"{a} - {b}/{m}": interval for a, b, m in E.contrast_spec(zone)
              if (interval := E.paired(rows, a, b, m)) is not None}
        out.setdefault(zone, {})[key] = dict(n=len(rows), metrics=metrics, batch1=timing, paired=ci)
    trace = read(SRC / E.LONG)["extra"]
    data = read(SRC / E.PUB)
    length_stats = {}
    for name, keys in E.N.grouped(data["long"], lambda r: r["goal"]).items():
        band = trace["bands"][str(name)]
        length_stats[str(name)] = dict(
            mean_history_tokens=math.fsum(r["history_tokens"] for r in keys) / len(keys),
            min_history_tokens=min(r["history_tokens"] for r in keys),
            max_history_tokens=max(r["history_tokens"] for r in keys),
            write_ms_per_observed_turn=sum(band[k]["ms"] for k in ("route", "note", "mem") if k in band)
            / band["observed_turns"],
        )
    write_ms = sum(trace[k + "_time"]["ms"] for k in ("route", "note", "mem"))
    turns = sum(len(r["turns"]) for z in ("long", "cross") for r in data[z])
    grade = read(dst / E.GRADE)
    return dict(
        zones=out, lengths=length_stats, hot_cold=parity(dst), draws=E.DRAWS, oom=0,
        judge_audit=dict(total=grade["total"], invalid=grade["invalid"],
                         exact_bare=grade["exact_bare"], wrapped_count=grade["wrapped_count"],
                         wrapped_cases=grade["wrapped_cases"]),
        writes=dict(amortized_ms_per_turn=write_ms / turns, observed_turns=turns,
                    route=trace["route_time"], cn_writer=trace["note_time"], memkv=trace["mem_time"],
                    **trace["note_stats"]),
    )


def score_final(dst, data):
    cases = scored_split(dst, data, read(SRC / E.GOLD))
    result = summary_split(dst, cases)
    save(dst / "case_scores.json", cases)
    save(dst / "result.json", result)
    print("PARITY", result["hot_cold"], "JUDGE", result["judge_audit"]["wrapped_count"], flush=True)


def guard_cold(dst):
    src_visible = {E.PUB, E.NOISY, E.STATES, "protocol.json"} | {f"{s}.manifest.json" for s in SRC_PHASES}
    dst_visible = {"protocol.json"} | {f"{s}.manifest.json" for s in PHASES}
    dst_writes = set(FILES["cold_verify"]) | {"cold_verify.manifest.json"}

    def hook(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        modifying = args[2] & (os.O_WRONLY | os.O_RDWR)
        if path.is_relative_to(dst):
            k = path.relative_to(dst).as_posix()
            if k not in (dst_writes if modifying else dst_visible):
                raise PermissionError("blind cold_verify dst allowlist")
        elif path.is_relative_to(SRC):
            k = path.relative_to(SRC).as_posix()
            if modifying or k not in src_visible:
                raise PermissionError("blind cold_verify src allowlist")
        elif path.is_relative_to(E.RUNS) or path.is_relative_to(E.UP / "runs") or any(
            seg.casefold() == "private" for seg in path.parts
        ):
            if modifying or path not in E.UP_PUBLIC:
                raise PermissionError("blind cold_verify upstream allowlist")

    sys.addaudithook(hook)
    tests = (SRC / E.GOLD, SRC / E.LEGACY, SRC / E.LONG, SRC / E.DIAG, dst / E.GRADE,
             E.FIFTYNINE / E.GOLD, E.SIXTYFIRST / "private/cases.json", E.SIXTYFIRST / "static_scores.json")
    for path in tests:
        try:
            with path.open("rb"):
                pass
        except PermissionError:
            continue
        raise ValueError("blind guard opened " + str(path))
    return src_visible, dst_visible, len(tests)


def chain_final(dst, phases, visible=None):
    entries, pids, files = {}, set(), set()
    for phase in phases:
        name = phase + ".manifest.json"
        m = read(dst / name)
        check(m["phase"] == phase and m["previous"] == entries and m["pid"] not in pids, name)
        check(m["blocked"] == (8 if phase in BLIND else 0) and m["oom"] == 0, name + " boundary")
        check(set(m["files"]) == set(FILES[phase]) and files.isdisjoint(m["files"]), name + " files")
        for f, h in m["files"].items():
            if visible is None or f in visible:
                check(sha(dst / f) == h, f)
        files.update((name, *m["files"]))
        entries[phase] = sha(dst / name)
        pids.add(m["pid"])
    check(E.D.inventory(dst) == files, "unexpected final run inventory")
    return entries, pids


def execute(dst, phase):
    start = time.perf_counter()
    if phase == "prepare_final":
        prepare_final(dst)
        previous, blocked = {}, 0
    else:
        src_vis, dst_vis, blocked = guard_cold(dst) if phase in BLIND else (None, None, 0)
        _, src_pids = verify_source(src_vis)
        previous, dst_pids = chain_final(dst, PHASES[:PHASES.index(phase)], dst_vis)
        pf = read(dst / "protocol.json")
        p62 = read(SRC / "protocol.json")
        check(pf["experiment"] == "4B-62-final" and pf["scripts"] == own_scripts()
              and os.getpid() not in (src_pids | dst_pids)
              and sha(E.D.MODEL / "SHA256SUMS.txt") == E.D.MODEL_SEAL
              and sha(E.M.LIB) == E.M.LIB_PIN, "final phase identity")
        data = read(SRC / E.PUB)
        if phase == "judge_en":
            judge_en(dst, p62, data)
        elif phase == "cold_verify":
            cold_verify(dst, p62, data)
        elif phase == "score":
            score_final(dst, data)
        if dst_vis is not None:
            dst_vis.update(FILES[phase])
    runtime = {}
    if getattr(E.D, "torch", None) is not None and E.D.torch.cuda.is_initialized():
        info = E.D.torch.cuda.memory_stats()
        runtime = dict(
            peak_alloc_gib=max(E.PEAKS["peak_alloc_gib"], info["allocated_bytes.all.peak"] / 2**30),
            peak_reserved_gib=max(E.PEAKS["peak_reserved_gib"], info["reserved_bytes.all.peak"] / 2**30),
        )
        if E.DECODE_PROFILE:
            runtime["decode"] = E.DECODE_PROFILE
    seconds = time.perf_counter() - start
    save(dst / (phase + ".manifest.json"), dict(
        phase=phase, pid=os.getpid(), previous=previous, blocked=blocked, oom=0,
        seconds=seconds, runtime=runtime, files={f: sha(dst / f) for f in FILES[phase]},
    ))
    print(phase, f"PID={os.getpid()} seconds={seconds:.2f}",
          {k: v for k, v in runtime.items() if k != "decode"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", default="all", choices=("all", *PHASES))
    args = parser.parse_args()
    if args.phase != "all":
        execute(DST, args.phase)
        return
    for phase in PHASES:
        subprocess.run([sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), "--phase", phase],
                       cwd=E.ROOT, check=True)


if __name__ == "__main__":
    main()
