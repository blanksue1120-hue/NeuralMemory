"""Match verification budgets prospectively; measure immediate returns and future source estimates separately."""
import argparse
from copy import deepcopy
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from source_verification_loop import COST, DIRECTION, generate_actions
from source_lineage_trial import components, posterior
from source_evidence_trial import fit_sources, label, source_history, weights
from retention_curve_trial import FrozenQwen, RUNS, digest, dump, load_file, metadata, paired_interval, read, torch

SEEDS=(40111,40129,40151,40163)
HORIZON=24
POLICIES=("active","mixed","uniform")


def make_data():
    public,private=[],[]
    for seed in SEEDS:
        rng=random.Random(seed)
        for _ in range(24):
            i=len(public)
            ids,_,latent,hist=source_history(rng,i,n=4)
            permutation=rng.sample(range(HORIZON),HORIZON)
            scenes,answers=[],[]
            for j in range(HORIZON+16):
                old=rng.choice((-1,1))
                y=old if rng.random()<.85 else -old
                events=[]
                for s in range(7):
                    message=f"m-{rng.getrandbits(60):015x}"
                    if s and rng.random()<.60:
                        donor=rng.choice(events)
                        val,src,parent,tag=donor["value"],donor["source"],donor["id"],donor["tag"]
                    else:
                        src=rng.choice(ids)
                        val=y if rng.random()<latent[src] else -y
                        parent=None
                        tag=f"o-{rng.getrandbits(60):015x}"
                    events.append(dict(id=message,source=src,value=val,tag=tag,parent=parent))
                visible=[dict(e,tag=e["tag"] if rng.random()<.5 else None,
                              parent=e["parent"] if rng.random()<.6 else None) for e in events]
                scenes.append(dict(cue=f"AQ{i:03d}-{j:02d}",old=old,packets=visible))
                answers.append(y)
            public.append(dict(seed=seed,ids=ids,history=hist,permutation=permutation,scenes=scenes))
            private.append(dict(truth=answers,rates=latent))
    return public,private


def choose(requested,t,spent,total,mandatory):
    if t in mandatory:
        return True,"reserved"
    reserved_later=sum(s>t for s in mandatory)
    remaining=total-spent-reserved_later
    discretionary=HORIZON-t-reserved_later
    if remaining<=0:
        return False,"cap"
    if remaining==discretionary:
        return True,"fill"
    return requested=="inspect","model"


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    budget_source=RUNS/"source-verification-loop-01/result.json"
    rate=read(budget_source)["metrics"]["linked_online"]["inspect_rate"]
    total=int(np.clip(round(rate*HORIZON),3,12))
    dump(root/"protocol.json",dict(metadata=metadata(),direction=digest(DIRECTION),seeds=SEEDS,
        budget_source=digest(budget_source),prior_rate=rate,budget=total,horizon=HORIZON,
        independent="96 fresh populations. Same random permutation selected before observations. Exactly K inspections per 24 new sites per policy. Active uses model requests within budget; mixed reserves first ceil(K/3) random slots; uniform takes all K random slots. At horizon force fill, cap when exhausted.",
        end="16 further unseen sites per population for frozen out-of-sample Brier. No adaptation on these probes. Compare acquired source knowledge by matched condition, no hidden feedback on followed routes.",
        primary="active minus uniform realized utility lower paired 95% bound >0; estimate out-of-sample Brier separately. No promotion of mixed unless neither lower immediate utility nor worse held-out Brier by paired bounds.",
        cost=COST))
    public,private=make_data()
    dump(root/"public.json",public)
    dump(root/"evaluation_only.json",private)
    initial=[fit_sources(w["history"],w["ids"])[0] for w in public]
    state={p:deepcopy(initial) for p in POLICIES}
    spent={p:np.zeros(len(public),dtype=int) for p in POLICIES}
    utility={p:np.zeros(len(public)) for p in POLICIES}
    qwen=FrozenQwen()
    qwen.tokenizer.padding_side="left"
    d=load_file(DIRECTION)["directions"].to("cuda")
    all_reasons={p:{} for p in POLICIES}
    for t in range(HORIZON):
        committed={}
        for policy in POLICIES:
            views=[]
            for i,w in enumerate(public):
                scene=w["scenes"][t]
                pr=posterior(scene["old"],scene["packets"],weights(state[policy][i],"learned"),"linked")
                pr=pr if scene["old"]>0 else 1-pr
                views.append(dict(cue=scene["cue"],arrow=label(scene["old"]),r=float(np.clip((pr-.75)/.2,-1,1))))
            native=generate_actions(qwen,d,views) if policy!="uniform" else [None]*len(views)
            actions=[]
            for i,(w,pred) in enumerate(zip(public,native)):
                n_reserved=total if policy=="uniform" else (total+2)//3 if policy=="mixed" else 0
                requested=pred["action"] if pred is not None else None
                chosen,reason=choose(requested,t,int(spent[policy][i]),total,set(w["permutation"][:n_reserved]))
                actions.append(dict(native=pred,inspect=chosen,reason=reason))
            committed[policy]=actions
        dump(root/f"{t:02d}_committed.json",committed)
        receipts={}
        for policy in POLICIES:
            observed=[]
            for i,(p,w,answer) in enumerate(zip(committed[policy],public,private)):
                scene=w["scenes"][t]
                y=answer["truth"][t]
                inspect=p["inspect"]
                earned=1-COST if inspect else float(y==scene["old"])
                utility[policy][i]+=earned/HORIZON
                if inspect:
                    spent[policy][i]+=1
                    for group in components(scene["packets"]):
                        ev=group[0]
                        counts=state[policy][i][ev["source"]]
                        counts[0]+=int(ev["value"]==y)
                        counts[1]+=1
                observed.append(dict(revealed=y if inspect else None,earned=earned))
                reasons=all_reasons[policy]
                reasons[p["reason"]]=reasons.get(p["reason"],0)+1
            receipts[policy]=observed
        dump(root/f"{t:02d}_receipts.json",receipts)
    probe_loss={}
    summary={}
    for policy in (*POLICIES,"initial"):
        if policy!="initial":
            assert np.all(spent[policy]==total)
        states=initial if policy=="initial" else state[policy]
        probabilities=[]
        mses=[]
        for i,(w,answer,counts) in enumerate(zip(public,private,states)):
            ws=weights(counts,"learned")
            probabilities.append([posterior(scene["old"],scene["packets"],ws,"linked") for scene in w["scenes"][HORIZON:]])
            mses.append(np.mean([((counts[s][0]+2)/(counts[s][1]+4)-answer["rates"][s])**2 for s in w["ids"]]))
        obs=(np.array([w["truth"][HORIZON:] for w in private])>0)
        probe_loss[policy]=np.mean((np.array(probabilities)-obs)**2,axis=1)
        dump(root/f"{policy}_probes.json",dict(p=probabilities,counts=states))
        summary[policy]=dict(probe_brier=float(probe_loss[policy].mean()),source_mse=float(np.mean(mses)))
        if policy in POLICIES:
            summary[policy].update(utility=float(utility[policy].mean()),reasons=all_reasons[policy])
    effects={f"{a}_vs_{b}":dict(payoff_increase=paired_interval(utility[a]-utility[b]),
                    brier_reduction=paired_interval(probe_loss[b]-probe_loss[a]))
             for a,b in (("active","uniform"),("mixed","uniform"),("mixed","active"))}
    dump(root/"result.json",dict(summary=summary,budget=total,effects=effects,
        paid=int(len(public)*total),n=len(public)*HORIZON,independent_probes=16*len(public),
        passed=effects["active_vs_uniform"]["payoff_increase"]["ci"][0]>0,seconds=perf_counter()-start,
        peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)

