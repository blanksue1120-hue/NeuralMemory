"""A source-aware agent decides whether to buy verification; only bought feedback updates trust."""
import argparse
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from policy_timescale_trial import DIRECTION
from source_lineage_trial import components, posterior
from source_evidence_trial import fit_sources, label, source_history, weights
from retention_curve_trial import FrozenQwen, digest, dump, load_file, metadata, paired_interval, torch
from verification_policy_trial import generate_actions

SEEDS=(39019,39041,39047,39089)
ARMS=("packet_online","linked_online","linked_frozen","prior")
HORIZON=24
COST=.25


def environment():
    public,private=[],[]
    for seed in SEEDS:
        rng=random.Random(seed)
        for _ in range(16):
            i=len(public)
            ids,_,p,hist=source_history(rng,i,n=4)
            stream,answers=[],[]
            for t in range(HORIZON):
                old=rng.choice((-1,1))
                truth=old if rng.random()<.85 else -old
                reports=[]
                for j in range(7):
                    mid=f"m-{rng.getrandbits(56):014x}"
                    if j and rng.random()<.60:
                        donor=rng.choice(reports)
                        source,val,tag,parent=(donor["source"],donor["value"],donor["tag"],donor["id"])
                    else:
                        source=rng.choice(ids)
                        val=truth if rng.random()<p[source] else -truth
                        tag=f"o-{rng.getrandbits(56):014x}"
                        parent=None
                    reports.append(dict(id=mid,source=source,value=val,tag=tag,parent=parent))
                visible=[dict(r,tag=r["tag"] if rng.random()<.5 else None,
                              parent=r["parent"] if rng.random()<.6 else None) for r in reports]
                stream.append(dict(cue=f"AC{i:03d}-{t:02d}",old=old,packets=visible))
                answers.append(truth)
            public.append(dict(seed=seed,ids=ids,verified_history=hist,stream=stream))
            private.append(dict(source_rates=p,truth=answers))
    return public,private


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),directions=digest(DIRECTION),seeds=SEEDS,horizon=HORIZON,
        setup="64 source populations with 4 initial verified reports per source. 24 new sites per population. Each has seven messages, 60% copying after first, partial provenance. Fixed publicly posted arrow (old route), real action follow or inspect. Environment mutation probability .15.",
        primary="linked_online minus packet_online AND always-follow average realized payoff lower 95% paired interval >0; linked_frozen isolates additional online feedback. Every arm on same exogenous trajectories; different choices yield different verified experience.",
        accounting="Follow earns 1/0 but score hidden from agent. Inspect costs .25, guarantees correct outcome, unlocks verified truth. Group proposed reports using public links before training source counts, identically in both online arms. Truncated/invalid action earns 0 and receives no feedback.",
        temporal_boundary="Commit all arms' forecasts and native generated actions for one time step to disk before unsealing that step's outcomes. No model training; inherited trust counts are mutable; pending copy uncertainty may bias estimates."))
    pub,secret=environment()
    dump(root/"public.json",pub)
    dump(root/"evaluation_only.json",secret)
    qwen=FrozenQwen()
    qwen.tokenizer.padding_side="left"
    d=load_file(DIRECTION)["directions"].to("cuda")
    base=[fit_sources(w["verified_history"],w["ids"])[0] for w in pub]
    states={arm:deepcopy(base) for arm in ARMS}
    accum={arm:defaultdict(list) for arm in ARMS}
    per_env={arm:np.zeros((len(pub),3)) for arm in ARMS}
    follow_u=np.zeros(len(pub))
    for t in range(HORIZON):
        committed={}
        for arm in ARMS:
            forecasts,views=[],[]
            for w,counts in zip(pub,states[arm],strict=True):
                scene=w["stream"][t]
                method="prior" if arm=="prior" else "learned_packets" if arm=="packet_online" else "linked"
                p=posterior(scene["old"],scene["packets"],weights(counts,"learned"),method)
                p_old=p if scene["old"]>0 else 1-p
                forecasts.append(p_old)
                views.append(dict(cue=scene["cue"],arrow=label(scene["old"]),r=float(np.clip((p_old-.75)/.20,-1,1))))
            pred=generate_actions(qwen,d,views)
            committed[arm]=dict(p_old=forecasts,text=pred)
        dump(root/f"{t:02d}_committed.json",committed)
        feedback={}
        for arm in ARMS:
            changes=[]
            for i,(w,priv) in enumerate(zip(pub,secret,strict=True)):
                scene=w["stream"][t]
                truth=priv["truth"][t]
                correct=truth==scene["old"]
                if arm==ARMS[0]:
                    follow_u[i]+=correct/HORIZON
                action=committed[arm]["text"][i]["action"]
                inspected=action=="inspect"
                payoff=(1-COST) if inspected else float(correct) if action=="follow" else 0.
                brier=(committed[arm]["p_old"][i]-correct)**2
                per_env[arm][i]+=[payoff/HORIZON,inspected/HORIZON,brier/HORIZON]
                accum[arm]["turns"].append((action,correct,payoff))
                updates=0
                if inspected and arm.endswith("online"):
                    for group in components(scene["packets"]):
                        p=group[0]
                        counters=states[arm][i][p["source"]]
                        counters[0]+=int(p["value"]==truth)
                        counters[1]+=1
                        updates+=1
                changes.append(dict(visible_feedback=truth if inspected else None,source_updates=updates,
                                    scored_payoff=payoff))
            feedback[arm]=changes
        dump(root/f"{t:02d}_feedback.json",feedback)
    summary={}
    for arm in ARMS:
        arr=per_env[arm]
        turns=accum[arm]["turns"]
        errors=[]
        for i,w in enumerate(pub):
            for source in w["ids"]:
                hits,n=states[arm][i][source]
                errors.append(((hits+2)/(n+4)-secret[i]["source_rates"][source])**2)
        summary[arm]=dict(utility=float(arr[:,0].mean()),inspect_rate=float(arr[:,1].mean()),brier=float(arr[:,2].mean()),
            inspected=sum(a=="inspect" for a,c,u in turns),wrong_unverified=sum(a=="follow" and not c for a,c,u in turns),
            unclear=sum(a is None for a,c,u in turns),source_probability_mse=float(np.mean(errors)))
    differences={arm:paired_interval(per_env["linked_online"][:,0]-per_env[arm][:,0]) for arm in ("packet_online","linked_frozen","prior")}
    differences["always_follow"]=paired_interval(per_env["linked_online"][:,0]-follow_u)
    dump(root/"final_source_counts.json",states)
    dump(root/"result.json",dict(metrics=summary,effects=differences,always_follow=float(follow_u.mean()),always_inspect=1-COST,
        n=len(pub)*HORIZON,passed=all(differences[k]["ci"][0]>0 for k in ("packet_online","always_follow")),
        seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)

