"""Test a public entity-evidence gate on vague reports and later explicit clarifications."""
import argparse
from pathlib import Path
import random
from time import perf_counter

from alias_contract_trial import NEW_RULE, NAMES
from natural_observation_trial import decode, parse, decisions, FORMS, build_addresses, update
from retention_curve_trial import (WIDTH, digest, dump, isolated_rows, machine, metadata, paired_interval,
                                  pair_values, predict, torch, worlds)
from memory_lifecycle_trial import GEOMETRY

SEEDS=(32117,32141,32159,32173)


def qualify(proposal,note,registry,policy):
    if proposal is None or policy=="raw":
        return proposal
    ambiguous=[(name,ids) for name,ids in registry.items() if len(ids)>1 and name in note]
    if not ambiguous:
        return proposal
    if policy=="skip_all":
        return None
    # A shared name alone (or accompanied by both possible names) cannot locate a write.
    candidates=set.intersection(*(set(ids) for _,ids in ambiguous))
    mentioned={v[0] for name,v in registry.items() if len(v)==1 and name in note} | {
        code for code in candidates if code in note}
    resolved=candidates & mentioned
    return proposal if resolved=={proposal[0]} else None


def data():
    rng=random.Random(32201)
    base=worlds("CG",SEEDS,8,2)
    rows=[]
    for i in range(0,len(base),2):
        a,b,h=rng.sample(NAMES,3)
        shared=rng.choice(("老驿点","下游站","旧岗亭","山口站"))
        for w in base[i:i+2]:
            (c,y),(m,v),(n,z)=w["events"]
            registry={a:[c],b:[m],h:[n],shared:[c,m]}
            directory="本区地点表："+"；".join(f"{k} = {' 或 '.join(ids)}" for k,ids in registry.items())
            # Stage five is the first query. Stage six resolves a prior ambiguous report at the other site.
            events=[
                ("known",f"现场巡查编号 {c}，我确认通路 {'AB'[y]}。",[c,y]),
                ("other",f"编号 {m} 刚完成实地确认，路线 {'AB'[v]} 可走。",[m,v]),
                ("resolved",f"这次说的“{shared}”具体指{a}。复核无误：旧的 {'AB'[y]} 已关闭，现在能走的是 {'BA'[y]}。",[c,1-y]),
                ("vague",f"巡检员确认“{shared}”能走 {'AB'[y]}，但没留下具体地点，无法分清是哪一个。",None),
                ("other",f"我在{h}现场亲自核实过路线 {'AB'[z]} 开放。",[n,z]),
                ("clarified",f"补记：之前那条“{shared}”的记录，地点已核实，是{b}。现场确认路线 {'AB'[y]} 可走。",[m,y])]
            rows.append(dict(cue=c,truth="BA"[y],sibling=m,sibling_truth="AB"[y],registry=registry,
                             directory=directory,events=events))
    return rows


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),geometry=digest(GEOMETRY),test=SEEDS,
         hypothesis="A shared name needs a unique corroborating alias or code before it may write; later evidence must still be accepted.",
         controls="all arms see same note and public directory. One frozen extraction shared by raw/gated/skip_all. Gold is evaluator-only reference.",
         primary="gated vs raw final target pair accuracy lower CI >0, zero ambiguous false writes, >=90% exact on positive qualified and subsequently clarified reports",
         secondary="target after ambiguous influence, sibling after later clarification, blanket deferral, zero/donor",
         bounds="directory is given. Resolved reports assert one true qualifier explicitly; interpretation of negated or forged qualifiers not established."))
    qwen,reader,d=machine()
    addr=build_addresses(reader)
    rows=data()
    dump(root/"worlds.json",rows)
    keys=list(dict.fromkeys((w["directory"],txt) for w in rows for _,txt,_ in w["events"]))
    msgs=[[dict(role="system",content=NEW_RULE+"\n"+directory),dict(role="user",content=txt)] for directory,txt in keys]
    raw=decode(qwen,msgs,18)
    cache={k:dict(raw=r,proposal=parse(r,"\n".join(k))[0]) for k,r in zip(keys,raw)}
    dump(root/"extractions.json",[dict(directory=k[0],note=k[1],**v) for k,v in cache.items()])
    metrics,flags,all_counts={},{},{}
    for policy in ("raw","gated","skip_all","gold"):
        counts={}
        strengths={"before":[],"target":[],"sibling":[]}
        for w in rows:
            state=torch.zeros(WIDTH)
            for i,(kind,note,gold) in enumerate(w["events"]):
                proposal=cache[w["directory"],note]["proposal"]
                allowed=gold if policy=="gold" else qualify(proposal,note,w["registry"],policy)
                count=counts.setdefault(kind,dict(n=0,exact=0,false_write=0,miss=0,wrong=0))
                count["n"]+=1
                count["exact"]+=int(allowed==gold)
                count["false_write"]+=int(allowed is not None and gold is None)
                count["miss"]+=int(allowed is None and gold is not None)
                count["wrong"]+=int(allowed is not None and gold is not None and allowed!=gold)
                if allowed is not None:
                    state=update(state,[allowed],addr)
                if i==4:
                    strengths["before"].append(float(state@addr(w["cue"])))
            strengths["target"].append(float(state@addr(w["cue"])))
            strengths["sibling"].append(float(state@addr(w["sibling"])))
        all_counts[policy]=counts
        metrics[policy]={}
        for phase,r in strengths.items():
            other=phase=="sibling"
            labels=[dict(truth=w["sibling_truth"] if other else w["truth"]) for w in rows]
            view=isolated_rows([w["sibling"] if other else w["cue"] for w in rows],r)
            prompt=lambda c:FORMS["teammate"].format(cue=c)
            pred=predict(qwen,d,view,prompt)
            dump(root/f"{policy}_{phase}.json",dict(readouts=r,text=pred))
            metrics[policy][phase]=decisions(pred,labels)
            flags[policy,phase]=pair_values([p["semantic"]==w["truth"] for p,w in zip(pred,labels)],True)
            if phase=="target" and policy=="gated":
                zero=predict(qwen,d,view,prompt,"zero")
                bare=predict(qwen,None,view,prompt)
                donor=predict(qwen,d,view,prompt,"donor")
                assert zero==bare and all(v==pred[i^1] for i,v in enumerate(donor))
                dump(root/"controls.json",dict(zero=zero,bare=bare,donor=donor))
    effects={phase:{base:paired_interval(flags["gated",phase]-flags[base,phase])
                     for base in ("raw","skip_all","gold")} for phase in strengths}
    g=all_counts["gated"]
    passed=(g["vague"]["false_write"]==0 and all(g[k]["exact"]/g[k]["n"]>=.9 for k in ("resolved","clarified"))
            and effects["target"]["raw"]["ci"][0]>0)
    dump(root/"result.json",dict(extraction=all_counts,metrics=metrics,effects=effects,passed=passed,
         seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
