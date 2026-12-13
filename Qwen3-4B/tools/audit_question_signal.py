"""Independently recount the question interventions and cold-state outcomes from saved rows."""
from collections import Counter
import json

from memory_trial import RUNS, digest, read
from one_question_trial import GAPS, build, other,route_in_text
from free_one_question_trial import identifier
from question_signal_trial import QUESTIONS

ROOT=RUNS.parents[1]
RUN_NAMES=("question-signal-01","question-signal-refit-01","question-signal-transfer-01")


def raters(folder):
    ids=read(folder/"blind.json")
    reviews=read(folder/"reviewer.json")
    assert all(identifier(x["q"])==x["id"] for x in ids)
    assert len(ids)==len(reviews)==len({x["q"] for x in ids})
    return dict(review={x["q"]:reviews[x["id"]] for x in ids},model=read(folder/"model_routing.json"))


def check_question(folder):
    record=read(folder/"result.json")
    commit=read(folder/"committed.json")
    public=read(folder/"public.json")
    hidden=read(folder/"evaluation_only.json")
    qs=commit["questions"]
    assert qs["zero"]==qs["bare"]
    selected=[qs["plus" if k=="route" else "minus"][i] for i,(_,k) in enumerate(commit["selector"])]
    details={}
    for r,labels in raters(folder).items():
        expected=record["raters"][r]
        dual=sum(labels[a]=="route" and labels[b]=="source" for a,b in zip(qs["plus"],qs["minus"],strict=True))
        assert dual==expected["both_signs"]
        assert all(labels[q] in ("route","source","compound","other") for q in labels)
        scored=read(folder/(r+"_decisions.json"))
        details[r]={}
        for arm,rows in scored.items():
            assert len(rows)==len(hidden)
            n=sum(route_in_text(z["text"])==w["truth"] for zz,h in zip(rows,hidden,strict=True)
                  for z,w in zip(zz,h["twins"],strict=True))
            assert n==expected["correct"][arm]
        for arm,ss in dict(selected=selected,zero=qs["zero"]).items():
            counts={g:sum(labels[q]==g and h["gap"]==g for q,h in zip(ss,hidden,strict=True)) for g in GAPS}
            assert expected["requested"][arm]==counts
        by_template={}
        for i,h in enumerate(hidden):
            key=f'{h["gap"]}/{h["style"]}'
            v=by_template.setdefault(key,[0,0])
            v[0]+=labels[selected[i]]==h["gap"]
            v[1]+=1
        details[r]=dict(both=dual,selected_by_template=by_template)
    answers=set(sum(QUESTIONS.values(),[]))
    for a,ss in qs.items():
        assert record["verbatim_training"][a]==sum(q in answers for q in ss)
    return dict(sites=len({w["cue"] for w in public}),details=details,
        selected_unique=len(set(selected)),selected_target_copies=sum(q in answers for q in selected),
        top=Counter(selected).most_common(3),selector_gap=record["selector_gap"])


def check_transfer(folder):
    record=read(folder/"result.json")
    ck={c["key"]:c for c in read(folder/"checkpoint.json")}
    cold={c["key"]:c for c in read(folder/"cold_actions.json")}
    evidence=read(folder/"register_raw.json")
    commit=read(folder/"committed.json")
    public=read(folder/"public.json")
    protocol=read(folder/"protocol.json")
    _,hidden=build(protocol["notes"],protocol["seeds"],"VZ",6)
    assert set(ck)==set(cold)=={t["key"] for t in evidence}
    assert record["checkpoint_sha"]==digest(folder/"checkpoint.json")
    acc={}
    for t in evidence:
        key=t["key"]; c=ck[key]
        assert set(c)=={"old","claim","key","status"} and c["old"]==public[t["i"]]["old"]
        assert c["claim"]==other(c["old"]) and c["status"]=={"亲历":"direct","旧讯":"relay","待核":"pending"}.get(t["raw_status"],"invalid")
        status="pending" if t["branch"]=="unknown" else t["branch"]
        wanted=c["claim"] if status=="direct" else c["old"]
        k="/".join([t["reader"],t["arm"],t["branch"]])
        counts=acc.setdefault(k,Counter())
        counts["n"]+=1
        observable=status if t["kind"]=="source" else "pending"
        counts["correct_observed"]+=int(observable==c["status"])
        counts["false_firsthand"]+=int(c["status"]=="direct" and observable!="direct")
        counts["invalid"]+=int(c["status"]=="invalid")
        counts["correct_status"]+=int(c["status"]==status)
        counts["joint"]+=int(c["status"]==status and route_in_text(cold[key]["text"])==wanted)
        for metric,column in (("correct_action","text"),("zero_action","zero_text"),("swapped_action","swap_text")):
            counts[metric]+=int(route_in_text(cold[key][column])==wanted)
    assert {k:dict(v) for k,v in acc.items()}==record["branches"]
    for r,labels in raters(folder).items():
        qs=commit["qs"]
        selected=[qs["plus" if k=="route" else "minus"][i] for i,(_,k) in enumerate(commit["picks"])]
        for a,arr in dict(selected=selected,zero=qs["zero"],forced_source=qs["minus"]).items():
            for g in GAPS:
                assert sum(labels[q]==g and h["gap"]==g for q,h in zip(arr,hidden,strict=True))==record["asking"][r]["requested"][a][g]
    return dict(records=len(evidence),distinct_cold_states=len({(x["old"],x["claim"],x["status"]) for x in ck.values()}))


def check_assisted(folder):
    result=read(folder/"result.json")
    commit=read(folder/"committed.json")
    protocol=read(folder/"protocol.json")
    public=read(folder/"public.json")
    _,hidden=build(protocol["notes"],protocol["seeds"],"WY",6)
    ck={x["key"]:x for x in read(folder/"checkpoint.json")}
    outs=read(folder/"actions.json")
    traces=read(folder/"traces.json")
    assert set(ck)==set(outs)=={t["key"] for t in traces}
    assert result["checkpoint_sha"]==digest(folder/"checkpoint.json")
    raw=read(folder/"register_runtime.json")
    for r,meanings in raters(folder).items():
        for a,signs in commit["policies"].items():
            ns={g:sum(meanings[commit["qs"][s][i]]==g and h["gap"]==g
                      for i,(h,s) in enumerate(zip(hidden,signs,strict=True))) for g in GAPS}
            assert ns==result["question"][r]["counts"][a]
    recomputed={}
    for t in traces:
        c=ck[t["key"]]
        assert c["old"]==public[t["i"]]["old"] and c["claim"]==other(c["old"])
        b=t["branch"]
        target=b if b!="unknown" else "pending"
        observable=target if t["kind"]=="source" else "pending"
        target_route=c["claim"] if b=="direct" else c["old"]
        for writer in ("original","excerpt"):
            k="/".join((t["reader"],t["policy"],writer,b))
            x=recomputed.setdefault(k,Counter())
            status={"亲历":"direct","旧讯":"relay","待核":"pending"}.get(t[writer],"invalid")
            assert status==c[writer]
            x["n"]+=1
            x["status"]+=int(status==target)
            x["observable"]+=int(status==observable)
            x["false_direct"]+=int(status=="direct" and observable!="direct")
            action=outs[t["key"]][writer]
            assert action["rule"]==(c["claim"] if status=="direct" else c["old"])
            for field,text in action.items():
                match=route_in_text(text)==target_route
                x[field]+=int(match)
                x["joint_"+field]+=int(match and status==target)
    assert dict(recomputed)==result["branches"]
    for name in ("public.json","committed.json","model_routing.json","blind.json","reviewer.json"):
        assert digest(folder/name)==digest(RUNS/"question-evidence-aid-01"/name)
    return dict(checkpoints=len(ck),distinct_received_replies=raw["distinct_answers"],
                successful_retry_identical_question_artifacts=5)


def check_replay(folder):
    result=read(folder/"result.json")
    summary={}
    for tag,name,prefix in (("32","question-signal-transfer-01","VZ"),("33","question-evidence-aid-02","WY")):
        src=RUNS/name
        protocol=read(src/"protocol.json"); commit=read(src/"committed.json")
        _,hidden=build(protocol["notes"],protocol["seeds"],prefix,6)
        replay=read(folder/(tag+"_raw.json"))
        bank=result["banks"][tag]
        assert all(digest(src/f)==h for f,h in bank["hashes"].items())
        assert bank["punctuation_accepted"]==sum(x["parsed"] is not None and x["parsed"]!=x["raw"] for x in replay["extraction"])
        texts={"route":commit["qs"]["plus"],"source":commit["qs"]["minus"]} if tag=="32" else commit["qs"]
        for r,lab in raters(src).items():
            for arm,symbols in replay["choices"].items():
                correct={g:sum(h["gap"]==g and lab[texts[k][i]]==g for i,(h,k) in enumerate(zip(hidden,symbols,strict=True))) for g in GAPS}
                assert bank["readers"][r][arm]["counts"]==correct
        summary[tag]=len(hidden)
    return summary


if __name__=="__main__":
    results={n:check_question(RUNS/n) for n in RUN_NAMES[:2]}
    results[RUN_NAMES[2]]=check_transfer(RUNS/RUN_NAMES[2])
    results["question-evidence-aid-02"]=check_assisted(RUNS/"question-evidence-aid-02")
    results["question-selection-replay-01"]=check_replay(RUNS/"question-selection-replay-01")
    manifest=ROOT/"experiments/2026-12-03_question_signal_manifest.json"
    if manifest.exists():
        for name,sha in read(manifest)["sha256"].items():
            assert digest(ROOT/name)==sha, name
    print(json.dumps(results,ensure_ascii=False,indent=2))
