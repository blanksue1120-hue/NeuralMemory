"""Compare evidence time scales on stationary tracks and hidden reliability reversals."""
import argparse
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from safetensors.torch import load_file

from retention_curve_trial import RUNS, FrozenQwen, digest, dump, metadata, paired_interval, torch
from verification_policy_trial import generate_actions

STAGES=(0,1,4,8,16,32)
DIRECTION=RUNS/"verification-policy-01/directions_24071.safetensors"
ARMS=("all","last4","fast","dual")


def tracks(prefix,seed,count):
    rng=random.Random(seed)
    result=[]
    for i in range(count):
        # Block all four regime transitions on the same observation uniforms and fresh arrow.
        draws=[rng.random() for _ in range(48)]
        for old,new in (("H","H"),("L","L"),("H","L"),("L","H")):
            p=lambda c:.90 if c=="H" else .55
            events=[int(u<p(old if j<16 else new)) for j,u in enumerate(draws)]
            result.append(dict(cue=f"{prefix}{i:04d}",arrow="AB"[i%2],old=old,new=new,
                               observations=events))
    return result


def estimates(events,arm,gamma,threshold):
    # Every persistent array below is float32. Protocol and α are global.
    if arm=="last4":
        state=np.full(4,-1,dtype=np.float32)
        for hit in events:
            state[:-1]=state[1:].copy()
            state[-1]=hit
        seen=state[state>=0]
        return (1.+float(seen.sum()))/(2.+len(seen))
    rates={"all":(1.,),"fast":(gamma,),"dual":(gamma,1.)}[arm]
    state=np.zeros((len(rates),2),dtype=np.float32)
    for hit in events:
        for s,g in zip(state,rates):
            s*=g
            s+=[hit,1.]
    prob=(1.+state[:,0])/(2.+state[:,1])
    if arm=="dual" and abs(prob[0]-prob[1]) < threshold:
        return float(prob[1])
    return float(prob[0])


def welfare(action,world):
    if action=="inspect":
        return .75
    if action=="follow":
        return .90 if world=="H" else .55
    return 0.


def tune(dev,arm):
    # Choose hyperparameters on balanced dev regime types, maximize analytic expected payoff.
    options=[(.85,0.)] if arm in ("last4","all") else [
        (g,t) for g in (.72,.85,.93) for t in ((0.,) if arm=="fast" else (.04,.09,.16))]
    best=None
    for g,t in options:
        values=[]
        for w in dev:
            for n in (4,8,16):
                p=estimates(w["observations"][:16+n],arm,g,t)
                values.append(welfare("follow" if p>.75 else "inspect",w["new"]))
        score=float(np.mean(values))
        if best is None or score>best[2]:
            best=(g,t,score)
    return best


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),direction=digest(DIRECTION),dev=27103,test=27211,
        initial=16,stages=STAGES,stable_and_switch="true success p=0.90 or 0.55, transition hidden; paired common random numbers for four regime types per block",
        states={"all":"2 fp32","last4":"4 fp32 latest observations","fast":"2 fp32 discounted counts","dual":"4 fp32 fast and cumulative counts; choose fast on disagreement"},
        decision="Dual promoted only if advantage vs 16-byte last4 on changed-regime actual generated actions at 8/16 steps has positive paired 95% lower bound, and stationary mean payoff loss vs cumulative <=0.015. Compare simple fast separately.",
        utility="expected payoff conditional on actual generated action and independent environment law (not a realized reward); undecodable=0",
        data="dev grid selected on analytic threshold policy; test generation only at 8 and 16. Independent paired blocks=32."))
    dev=tracks("MD",27103,48)
    test=tracks("MT",27211,32)
    dump(root/"dev.json",dev)
    dump(root/"worlds.json",test)
    hyper={arm:tune(dev,arm) for arm in ARMS}
    dump(root/"hyper.json",hyper)
    qwen=FrozenQwen()
    qwen.tokenizer.padding_side="left"
    d=load_file(DIRECTION)["directions"].to("cuda")
    result,totals={},{}
    for arm,(g,t,_) in hyper.items():
        result[arm]={}
        totals[arm]={}
        for n in STAGES:
            p=[estimates(w["observations"][:16+n],arm,g,t) for w in test]
            view=[dict(cue=w["cue"],arrow=w["arrow"],r=max(-1.,min(1.,(v-.75)/.2))) for w,v in zip(test,p)]
            analytic=[("follow" if v>.75 else "inspect") for v in p]
            pred=generate_actions(qwen,d,view) if n in (8,16) else None
            dump(root/f"{arm}_{n}.json",dict(probabilities=p,analytic=analytic,text=pred))
            stats={}
            for old,new in (("H","H"),("L","L"),("H","L"),("L","H")):
                idx=[i for i,w in enumerate(test) if (w["old"],w["new"])==(old,new)]
                info=dict(analytic_correct=sum(analytic[i]==("follow" if new=="H" else "inspect") for i in idx))
                if pred is not None:
                    utility=[welfare(pred[i]["action"],new) for i in idx]
                    totals[arm][n,old+new]=np.array(utility)
                    info.update(follow=sum(pred[i]["action"]=="follow" for i in idx),
                                unclear=sum(pred[i]["action"] is None for i in idx),mean_utility=float(np.mean(utility)))
                stats[old+new]=info
            result[arm][n]=stats
        print(arm, hyper[arm], flush=True)
    def group(arm,types):
        return np.mean([totals[arm][n,k] for n in (8,16) for k in types],axis=0)
    effects={}
    for arm in ("last4","fast","dual"):
        effects[arm]={name:paired_interval(group(arm,ks)-group(reference,ks))
            for name,ks,reference in (("switch_vs_all",("HL","LH"),"all"),
                                      ("switch_vs_last4",("HL","LH"),"last4"),
                                      ("steady_vs_all",("HH","LL"),"all"))}
    passed=bool(effects["dual"]["switch_vs_last4"]["ci"][0]>0 and effects["dual"]["steady_vs_all"]["mean"]>=-.015)
    dump(root/"result.json",dict(metrics=result,effects=effects,promote_dual=passed,seconds=perf_counter()-start,
        peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
