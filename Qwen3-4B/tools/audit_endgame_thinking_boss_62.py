"""Read-only reproduction of 4B-62 inventories, generations and statistics."""
import argparse
from collections import Counter, defaultdict
import math
import sys

sys.dont_write_bytecode = True

import numpy as np
import endgame_thinking_boss_62 as E

check, read = E.check, E.read


def same(a, b, path="result"):
    if isinstance(a, dict) and isinstance(b, dict):
        check(a.keys() == b.keys(), path+" keys")
        for k in a:
            same(a[k], b[k], path+"/"+str(k))
    elif isinstance(a, list) and isinstance(b, list):
        check(len(a)==len(b), path+" length")
        for x,y in zip(a,b,strict=True):
            same(x,y,path)
    elif isinstance(a, float) or isinstance(b, float):
        check(isinstance(a,(int,float)) and isinstance(b,(int,float)) and abs(a-b)<1e-12, path)
    else:
        check(a==b,path)


def lookups():
    fetch = lambda run, file, key="id": {r[key]:r for r in read(run/file)}
    return dict(static=fetch(E.SIXTYFIRST,"static_scores.json"), old=fetch(E.FIFTYNINE,"case_scores.json"),
                cn=fetch(E.SIXTYB,"case_scores.json"), loop=fetch(E.SIXTYFIRST,"case_scores.json","cid"),
                en=fetch(E.PARITY,"case_scores.json"), en_native=fetch(E.SIXTY,"case_scores.json"))


def canonical_gen(tk, row, req):
    ids = row["ids"]
    stop = set(read(E.D.MODEL/"generation_config.json")["eos_token_id"])
    check(ids and len(ids) <= req[2] and (len(ids)==req[2] or ids[-1] in stop), "decode terminator")
    check(not (set(ids[:-1]) & stop), "decode past EOS")
    content = ids[:-1] if ids[-1] in stop else ids
    answer = content
    think = 0
    closed = None
    if req[3]:
        marker, = tk.encode("</think>",add_special_tokens=False)
        closed = marker in content
        think = content.index(marker) if closed else len(content)
        answer = content[think+1:] if closed else []
    same(row["closed_think"],closed,"closed")
    same(row["think_tokens"],think,"thought length")
    same(row["answer_tokens"],len(answer),"answer length")
    same(row["total_gen_tokens"],len(ids),"continuation length")
    same(row["prompt_tokens"],len(E.render(tk,req)),"prompt length")
    same(row["raw_tail"],tk.decode(content[-64:],skip_special_tokens=False),"raw tail")
    same(row["text"],tk.decode(answer,skip_special_tokens=True).strip(),"answer")


def check_outputs(root,data,p,tk):
    stages = [read(root/f) for f in (E.LEGACY,E.LONG,E.DIAG)]
    requests = [E.legacy_jobs(data,p), E.long_jobs(data,p), E.diag_jobs(data,p,tk)]
    predictions, memory, timings = {},{},{}
    for stage,(jobs,singles) in zip(stages,requests,strict=True):
        check(stage["oom"]==0 and stage["frozen"]==dict(base_before=E.BASE,base_after=E.BASE),"frozen decode")
        same(set(stage["text"]),{f"{k}/{tag}" for k,tag in jobs},"job coverage")
        for k,tag in jobs:
            row = stage["text"][k+"/"+tag]
            canonical_gen(tk,row,jobs[k,tag])
            predictions.setdefault(k,{})[tag] = row
            check(("timing" in row)==((k,tag) in singles),"batch=1 coverage")
            if "timing" in row:
                timings.setdefault(k,{})[tag] = row
        for k,v in stage["nm"].items():
            trace = v["forward_trace"]
            check(trace[0][0]=="router" and v["prompt_tokens"]==sum(r[1] for r in trace) and
                  v["total_gen_tokens"]==sum(r[2] for r in trace) and
                  v["consulted_mem"]==any(r[0]=="mem" for r in trace),"NM telemetry")
            check(v["text"]==tk.decode(v["ids"],skip_special_tokens=True).strip(),"NM answer")
            check((v["route"]["key"] in E.M.MISSING)==(v["action"]=="ASK_CLARIFY"),"NM static route")
            memory[k] = v
            timings.setdefault(k,{})[E.NM] = v
    same(set(stages[0]["nm"]),set(data["timing_legacy"]),"legacy live full stack")
    same(set(stages[1]["nm"]),{r["id"] for r in data["long"]+data["cross"]},"long/cross live full stack")
    cold = read(root/E.COLD)
    plan = E.parity_plan(data)
    expected = {k+"/"+tag for group in ("legacy","long","en") for k,tag in plan[group]}
    same(set(cold["text"]),expected,"cold text set")
    same(set(cold["nm"]),plan["nm"],"cold memory set")
    check(cold["frozen"]==dict(base_before=E.BASE,base_after=E.BASE) and cold["oom"]==0,"cold base")
    for k in expected:
        ident,tag = k.split("/")
        same({f:v for f,v in cold["text"][k].items() if f!="timing"},
             {f:v for f,v in predictions[ident][tag].items() if f!="timing"},k+" hot/cold")
    for k,v in cold["nm"].items():
        same(v,{f:x for f,x in memory[k].items() if f!="timing"}, k+" hot/cold NM")
    check(len(expected)+len(plan["nm"])>=32,"parity population")
    return predictions,memory,timings,stages[1]["extra"]


def recount_slots(root,data,trace,tk):
    from safetensors import safe_open
    artifact = read(root/E.NOISY)
    notes, turns, ids = {}, [], {}
    ordered = E.N.grouped(data["long"]+data["cross"],lambda r:str(r.get("goal","cross")))
    for r in (r for cohort in ordered.values() for r in cohort):
        route = trace["routes"][r["id"]]
        history = []
        check(len(route)==len(r["turns"]),"route turn count")
        by_slot = defaultdict(list)
        for v,t in zip(route,r["turns"],strict=True):
            expected = E.N.router_input(dict(keys=history,text=t,read=False))
            same(v["routing_input"], expected,"write route input")
            same(tk.decode(v["ids"],skip_special_tokens=True).strip(),v["text"],"routing output")
            slot = E.N.normalized(v["text"],history,False)
            same(slot,v["key"],"normalized route")
            if slot!="=":
                if slot not in by_slot:
                    history.append(slot)
                by_slot[slot].append(t)
        served = artifact["directories"][r["id"]]
        same(list(served),history,"slot directory")
        for slot, pieces in by_slot.items():
            seq = tuple(pieces)
            if seq not in ids:
                ids[seq] = len(turns)
                turns.append(seq)
            note, index = served[slot]
            same(index,ids[seq],"state dedup identity")
            same(notes.setdefault(index,note),note,"deduplicated note")
    init = {}
    counts = Counter()
    stop = set(read(E.D.MODEL/"generation_config.json")["eos_token_id"])
    for row in trace["raw"]:
        unit = row["unit"]
        same(row["step"],counts[unit],"writer turn order")
        counts[unit]+=1
        same(tk.decode(row["ids"],skip_special_tokens=True).strip(),row["raw"],"writer raw")
        parsed = E.N.trim_cn(init.get(unit,"无"),dict(ids=row["ids"],text=row["raw"]),stop)
        same(list(parsed),[row[k] for k in ("text","clipped","noop","cap_hit")],"note/raw fidelity")
        init[unit] = row["text"]
    same(init,notes,"final notes")
    same(counts,{i:len(t) for i,t in enumerate(turns)},"whole-scope note history")
    observed = dict(n=len(trace["raw"]),max_bytes=max(len(x["text"].encode()) for x in trace["raw"]),
                    overflow=sum(len(x["text"].encode())>80 for x in trace["raw"]),
                    raw_biyong=sum(any(word in x["raw"] for word in ("避用:","避用：")) for x in trace["raw"]))
    same(observed,trace["note_stats"],"byte and wording gates")
    check(observed["overflow"]==observed["raw_biyong"]==0,"writer hard gate")
    with safe_open(root/E.STATES,framework="pt",device="cpu") as store:
        same(set(store.keys()),{str(i) for i in range(len(turns))},"BF16 artifact keys")
        check(all(tuple(store.get_slice(k).get_shape())==E.M.STATE_SHAPE and
                  store.get_slice(k).get_dtype()=="BF16" for k in store.keys()),"BF16 layout")
    same(artifact["count"],len(turns),"state count")


def verify_cases(root,data,labels,p,pred,memory,timing,trace):
    sealed = lookups()
    grade = read(root/E.GRADE)
    check(grade["base_before"]==grade["base_after"]==E.BASE and grade["oom"]==grade["invalid"]==0,"judge gate")
    target = E.judge_requests(data,labels,read(root/E.DIAG)["text"],p)
    for track, rows in target.items():
        awarded = grade["tracks"][track]
        same(set(awarded),{f"{k}/{tag}" for k,tag in rows},"judge coverage")
        for (k,tag), req in rows.items():
            r = awarded[k+"/"+tag]
            check(E.J.parse_verdict(r["text"])==r["verdict"] and r["verdict"] in ("YES","NO")
                  and r["prompt_sha"]==E.N.prompt_digest(req),"judge transcript")
    cases = read(root/"case_scores.json")
    observed = {r["id"]:r for r in cases}
    expected = {r["id"]: (z,r) for z in ("legacy","cn","long","cross","loop","en") for r in data[z]}
    expected.update({k:("routing_only",{}) for k in data["routing_only"]})
    check(len(cases)==len(observed) and observed.keys()==expected.keys(),"case coverage")
    for k,(zone,x) in expected.items():
        g = labels[k]
        row = observed[k]
        same(row["zone"],zone,k+" zone")
        same(row["cluster"],g["cluster"],k+" pair")
        answer = g["answer"]
        vals, clipping = {},{}
        groups = [x.get("bank",g.get("stratum")), "ALL"]
        if zone == "routing_only":
            groups = g["groups"]
            vals[E.NM] = {"route_accuracy":sealed["static"][k]["values"]["4B_61b_Probe_Guard"]}
        elif zone == "legacy":
            groups = g["groups"]
            v = sealed["static"][k]["values"]
            vals.update({E.NM:dict(em=v["4B_61b_Probe_Guard"]),E.OFF:dict(em=v["4B_fullcomp"])})
        elif zone == "cn":
            vals.update({E.OFF:sealed["old"][k]["values"]["4B_full"],
                         E.NM:sealed["cn"][k]["values"]["4B_60b_80b"]})
        elif zone == "loop":
            groups += ["control" if g["control"] else "missing"]
            b = sealed["loop"][g["i"]]["values"]
            vals[E.NM] = dict(em=b["pre_probe_guard"],abstain=b["ask_probe_guard"])
        elif zone == "long":
            groups = [str(x["goal"]),"ALL",f"{x['goal']}/{x['bank']}"]
        elif zone == "en":
            a,b = sealed["en"][k],sealed["en_native"][k]
            check(a["qid"]==g["qid"],k+" qid")
            groups.extend(t for t in a["groups"] if t not in groups and t!="ALL_500")
            for track in E.TRACKS:
                for mode in ("s14","v2"):
                    for key,bank,tag in (("4B_full_user_nothink",a["tracks"],"4B_full_user"),
                                         ("NoteLoRA-4B-EN",b["values"],"4B_native_en240b")):
                        if tag+"_"+mode in bank.get(track,{}):
                            vals[f"{track}/{key}_{mode}"] = bank[track][tag+"_"+mode]
        same(row["groups"],groups,k+" groups")
        use_lexical = zone=="cn" or zone=="long" and x["source"].startswith("c")
        def cn(text):
            if not use_lexical:
                return {"em":E.D.em(text,answer)}
            a,b = E.D.norm(text),E.D.norm(answer)
            return dict(em=int(a==b),contain=int(bool(b) and b in a),
                        token_f1=2*sum((Counter(a)&Counter(b)).values())/max(1,len(a)+len(b)))
        if zone in ("cross","long"):
            m = memory[k]
            vals[E.NM] = cn(m["text"]) | dict(route_ambiguous=int(m["route"]["key"]=="AMBIGUOUS"),
                route_missing=int(m["route"]["key"]=="MISSING"),mem_invoked=int(m["consulted_mem"]))
            if zone=="long":
                routes = trace["routes"][k]
                vals[E.NM].update(distractor_turns=sum(w is not None for w in x["noise"]),
                    distractor_skipped=sum(w is not None and v["key"]=="=" for v,w in zip(routes,x["noise"],strict=True)),
                    slots=len({r["key"] for r in routes}-{"="}))
        for tag, r in pred.get(k,{}).items():
            if r["closed_think"] is not None:
                clipping[tag] = int(not r["closed_think"])
            if zone=="en":
                for track,grades in grade["tracks"].items():
                    if (v := grades.get(k+"/"+tag)) is not None:
                        hit = int(v["verdict"]=="YES" and r["closed_think"])
                        refusal = int(bool(E.D.refuse_pattern().search(r["text"])))
                        vals[track+"/"+tag] = dict(raw_judge=hit,clean_judge=hit*(g["ab"] or not refusal),
                            refusal_rate=refusal,**E.N.en_lexical(r["text"],answer))
            elif zone!="legacy" or tag!=E.OFF:
                vals[tag] = cn(r["text"])
                if zone=="loop":
                    vals[tag]["abstain"] = E.D.em(r["text"],"信息不足")
                    if x["bank"]=="S4a_action":
                        vals[tag]["agree"] = E.D.em(r["text"],"可以")
        same(row["truncation"],clipping,k+" truncation")
        same(row["values"],vals,k+" scores")
        same(row["timing"],{tag:{f:r[f] for f in ("prompt_tokens","think_tokens","answer_tokens",
                "total_gen_tokens")}|r["timing"] for tag,r in timing.get(k,{}).items()},k+" telemetry")
    return cases


def verify_statistics(root,cases,trace,data):
    result = read(root/"result.json")
    groups = defaultdict(list)
    for row in cases:
        for group in row["groups"]:
            groups[row["zone"],group].append(row)
    same({(z,g) for z,v in result["zones"].items() for g in v},set(groups),"group coverage")
    for (zone, name), rows in groups.items():
        out = result["zones"][zone][name]
        same(out["n"],len(rows),"group size")
        expected, speed, boot = {},{},{}
        tags = {tag for r in rows for tag in r["values"].keys()|r["truncation"].keys()}
        for tag in tags:
            stats = {}
            v = [r["values"][tag] for r in rows if tag in r["values"]]
            for metric in {m for d in v for m in d}:
                items = [d[metric] for d in v if metric in d]
                stats[metric] = dict(n=len(items),mean=float(np.mean(items)))
            if "distractor_turns" in stats:
                n = sum(d["distractor_turns"] for d in v)
                stats["distractor_skip_rate"] = dict(n=n,mean=sum(d["distractor_skipped"] for d in v)/n)
            t = [r["truncation"][tag] for r in rows if tag in r["truncation"]]
            if t:
                stats["think_truncated_rate"] = dict(n=len(t),mean=float(np.mean(t)))
            expected[tag] = stats
        for tag in {tag for r in rows for tag in r["timing"]}:
            v = [r["timing"][tag] for r in rows if tag in r["timing"]]
            ms = [x["ms"] for x in v]
            q = dict(n=len(v),p50_ms=float(np.median(ms)),p90_ms=float(np.percentile(ms,90)),
                     mean_ms=math.fsum(ms)/len(ms))
            for key in ("peak_alloc_gib","peak_reserved_gib"):
                q[key] = max(x[key] for x in v)
            for key in ("prompt_tokens","think_tokens","answer_tokens","total_gen_tokens"):
                q[key] = math.fsum(x[key] for x in v)/len(v)
            speed[tag] = q
        for a,b,metric in E.contrast_spec(zone):
            samples = {}
            for row in rows:
                v = row["values"]
                if metric in v.get(a,{}) and metric in v.get(b,{}):
                    samples.setdefault(tuple(row["cluster"]),[]).append(v[a][metric]-v[b][metric])
            if samples:
                totals = np.array([(sum(delta),len(delta)) for delta in samples.values()],dtype=float)
                n = len(totals)
                draws = np.random.default_rng(E.SEED).integers(n,size=(E.DRAWS,n))
                result_draws = totals[:,0][draws].sum(axis=1)/totals[:,1][draws].sum(axis=1)
                boot[f"{a} - {b}/{metric}"] = dict(n=int(totals[:,1].sum()),clusters=n,
                    delta=float(totals[:,0].sum()/totals[:,1].sum()),ci95=np.percentile(result_draws,[2.5,97.5]).tolist())
        same(out["metrics"],expected,zone+"/"+name+" metrics")
        same(out["batch1"],speed,zone+"/"+name+" efficiency")
        same(out["paired"],boot,zone+"/"+name+" bootstrap")
    lengths = {}
    for goal in {x["goal"] for x in data["long"]}:
        a = [x["history_tokens"] for x in data["long"] if x["goal"]==goal]
        band = trace["bands"][str(goal)]
        sizes = sum(len(x["turns"]) for x in data["long"] if x["goal"]==goal)
        same(band["observed_turns"],sizes,"observed turns")
        lengths[str(goal)] = dict(mean_history_tokens=float(np.mean(a)),min_history_tokens=min(a),max_history_tokens=max(a),
            write_ms_per_observed_turn=sum(band[k]["ms"] for k in ("route","note","mem") if k in band)/sizes)
    same(result["lengths"],lengths,"length report")
    turn_count = sum(len(r["turns"]) for z in ("long","cross") for r in data[z])
    total = sum(trace[k+"_time"]["ms"] for k in ("route","note","mem"))
    same(result["writes"],dict(amortized_ms_per_turn=total/turn_count,observed_turns=turn_count,
         route=trace["route_time"],cn_writer=trace["note_time"],memkv=trace["mem_time"],**trace["note_stats"]),"writes")
    plan = E.parity_plan(data)
    n = sum(map(len,plan.values()))
    same(result["hot_cold"],dict(n=n,token_exact=n,max_abs=0.0),"hot/cold report")
    check(result["draws"]==E.DRAWS and result["oom"]==0,"summary gates")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    E.arguments(parser)
    args = parser.parse_args()
    root = E.run_path(args)
    E.chain(root,E.PHASES)
    p = read(root/"protocol.json")
    check(p["smoke"]==args.smoke and p["scripts"]==E.scripts(),"script and mode pins")
    same(p["seals"],E.assets(),"upstream seals")
    tk = E.tokenizer()
    data,labels,leakage = E.materials(args.smoke,tk)
    same(leakage,p["leakage"],"noise provenance and zero leakage")
    check(leakage["violations"]==0,"leakage hard gate")
    same(data,read(root/E.PUB),"public inputs")
    same(labels,read(root/E.GOLD),"private labels")
    pred,nm,timing,trace = check_outputs(root,data,p,tk)
    recount_slots(root,data,trace,tk)
    rows = verify_cases(root,data,labels,p,pred,nm,timing,trace)
    n = verify_statistics(root,rows,trace,data)
    print(f"AUDIT_OK phases=7 hot/cold={n}/{n} max_abs=0.0 violations=0 invalid_judge=0 "
          "OOM=0 overflow=0 raw_biyong=0 draws=10000")


if __name__ == "__main__":
    main()
