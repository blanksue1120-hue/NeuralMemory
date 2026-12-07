"""Cross directory wording and ambiguous note wording on identical fresh entities and states."""
import argparse
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from alias_evidence_trial import NEW_RULE, NAMES, qualify
from natural_observation_trial import decode, parse, decisions, FORMS, build_addresses, update
from retention_curve_trial import (WIDTH, digest, dump, isolated_rows, machine, metadata,
                                  paired_interval, pair_values, predict, torch, worlds)
from memory_lifecycle_trial import GEOMETRY

SEEDS=(33107,33119,33149,33181)


def prepare():
    base=worlds("CW",SEEDS,8,1)
    rng=random.Random(33199)
    rows=[]
    for i in range(0,len(base),2):
        a,b=rng.sample(NAMES,2)
        for w in base[i:i+2]:
            (c,y),(m,v)=w["events"]
            common="老渡口"
            registry={a:[c],b:[m],common:[c,m]}
            prefix=f"本区地点表：{a} = {c}；{b} = {m}；"
            tables={"names":prefix+f"{common}是{a}和{b}共用的名字。",
                    "codes":prefix+f"{common} = {c} 或 {m}（两地共用）。"}
            # An unsupported report conflicts with the existing target; location is unresolved.
            contrary="BA"[y]
            notes={"forgot":f"我实测{common}方向 {contrary} 能走，忘记是哪一座{common}，现无法区分。",
                   "no_record":f"巡检员确认“{common}”能走 {contrary}，但没留下具体地点，无法分清是哪一个。",
                   "resolved":f"补记：本次“{common}”明确指{a}。实地复核已完成，确认现在可走路线 {contrary}。"}
            rows.append(dict(cue=c,truth="AB"[y],events=w["events"],registry=registry,
                             tables=tables,notes=notes,resolved=[c,1-y]))
    return rows


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),geometry=digest(GEOMETRY),seeds=SEEDS,
        reason="Two previous test sets had 64/64 vs 0/64 ambiguous false writes; compare wording on exactly the same new IDs and outcomes.",
        factors="reference via names or codes, crossed with narrator forgetting location or missing specific record; all four logically ambiguous; positive resolved notes both directories",
        decision="gate vs raw average behavioral pair change across four cells: 95% lower bound >0; zero false writes, at least 90% positive qualified exact in both directory forms. Report subgroups even if mixed.",
        interpretation="synthetic stress set, not a population-weighted estimate. Incoming notes contradict prior targets when unresolved; gold skips.",
        writer="initial two structured writes with frozen whitened addresses; one possibly admitted proposal; fixed teammate query."))
    rows=prepare()
    dump(root/"worlds.json",rows)
    qwen,reader,d=machine()
    addr=build_addresses(reader)
    states=[update(torch.zeros(WIDTH),w["events"],addr) for w in rows]
    cues=[w["cue"] for w in rows]
    qs=[addr(c) for c in cues]
    prompt=lambda c:FORMS["teammate"].format(cue=c)
    def language(states):
        rs=[float(s@q) for s,q in zip(states,qs)]
        return predict(qwen,d,isolated_rows(cues,rs),prompt)
    held=language(states)
    dump(root/"held_text.json",held)
    def flags(pred):
        return pair_values([p["semantic"]==w["truth"] for p,w in zip(pred,rows)],True)
    effects,report,checks=[],{},{}
    for table in ("names","codes"):
        report[table]={}
        for note in ("forgot","no_record","resolved"):
            inputs=[(w["tables"][table],w["notes"][note]) for w in rows]
            msgs=[[dict(role="system",content=NEW_RULE+"\n"+g),dict(role="user",content=t)] for g,t in inputs]
            raw=decode(qwen,msgs,18)
            props=[parse(ans,g+"\n"+t)[0] for ans,(g,t) in zip(raw,inputs)]
            safe=[qualify(p,w["notes"][note],w["registry"],"gated") for p,w in zip(props,rows)]
            dump(root/f"{table}_{note}_extract.json",[dict(raw=t,proposal=p,allowed=s) for t,p,s in zip(raw,props,safe)])
            if note=="resolved":
                checks[table]=dict(raw=sum(p==w["resolved"] for p,w in zip(props,rows)),
                                   gated=sum(p==w["resolved"] for p,w in zip(safe,rows)))
                continue
            assert all(p is None for p in safe)
            after=[update(state,[p],addr) if p else state for p,state in zip(props,states)]
            gen=language(after)
            dump(root/f"{table}_{note}_raw_text.json",gen)
            report[table][note]=dict(raw_false=sum(p is not None for p in props),gated_false=0,
                                     raw=decisions(gen,rows),gated=decisions(held,rows))
            effects.append(flags(held)-flags(gen))
    eff=paired_interval(np.mean(effects,axis=0))
    dump(root/"result.json",dict(cells=report,qualified=checks,behavior_effect=eff,
         passed=eff["ci"][0]>0 and all(x["gated"]/len(rows)>=.90 for x in checks.values()),
         seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
