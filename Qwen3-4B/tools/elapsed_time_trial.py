"""Factor external elapsed time and internal update count in a simulated changing route."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from safetensors.torch import load_file

from policy_timescale_trial import DIRECTION
from retention_curve_trial import FrozenQwen, digest, dump, metadata, paired_interval, torch
from verification_policy_trial import generate_actions

TIMES=(1,4,16,64)
STEPS=(0,2,8)
ARMS=("clock","steps_only","masked","reversed_clock")
RATES={"stable":.002,"volatile":.20}


def paths(prefix,seed,count):
    rng=random.Random(seed)
    result=[]
    for kind,hazard in RATES.items():
        for i in range(count):
            # Route flips follow an exponential waiting time. Future changes are evaluator-only.
            t=rng.expovariate(hazard/2.)
            flips=[]
            while t<=max(TIMES):
                flips.append(t)
                t+=rng.expovariate(hazard/2.)
            result.append(dict(cue=f"{prefix}{kind[0]}{i:04d}",arrow="AB"[i%2],
                               kind=kind,flips=flips,
                               matches={t:int(sum(x<=t for x in flips)%2==0) for t in TIMES}))
    return result


def key(kind,hour,step,arm):
    if arm in ("clock","reversed_clock"):
        return (kind,TIMES[-1-TIMES.index(hour)] if arm=="reversed_clock" else hour)
    return (kind,step if arm=="steps_only" else None)


def calibrate(dev):
    lookup={}
    for arm in ("clock","steps_only","masked"):
        samples=defaultdict(list)
        for w in dev:
            for t in TIMES:
                # Identical physical outcomes across heartbeat counts. Aggregate each observation only once per key.
                for k in {key(w["kind"],t,s,arm) for s in STEPS}:
                    samples[k].append(w["matches"][t])
        lookup[arm]={k:(1+sum(v))/(2+len(v)) for k,v in samples.items()}
    lookup["reversed_clock"]=lookup["clock"]
    return lookup


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),direction=digest(DIRECTION),dev=28069,test=28151,
        elapsed_hours=TIMES,heartbeats=STEPS,rates=RATES,calibration_paths_per_class=384,test_paths_per_class=48,
        design="Last confirmed sign observed at hour 0. Same physical trajectory reused across heartbeat counts and all interventions. Synthetic time, no feedback at decision.",
        endpoint="clock minus masked realized payoff on volatile group lower 95% bootstrap >0, stationary group mean no worse by more than 0.02, and exact clock action invariance under heartbeat count",
        scoring="follow is 1 if cached route remains correct, else 0; inspect guarantees 0.75. Repeated steps/time averaged within independent track.",
        oracle="hazard values used only by simulator. Lookup calibrated by kind and observed age from disjoint past tracks; conditional reliability-to-action adapter frozen from policy experiment."))
    dev=paths("TD",28069,384)
    test=paths("TX",28151,48)
    dump(root/"dev_worlds.json",dev)
    dump(root/"test_truth.json",test)
    fits=calibrate(dev)
    dump(root/"calibration.json",{arm:[dict(key=k,p=v) for k,v in tab.items()] for arm,tab in fits.items()})
    qwen=FrozenQwen()
    qwen.tokenizer.padding_side="left"
    d=load_file(DIRECTION)["directions"].to("cuda")
    scenarios=[]
    keys={}
    for i,w in enumerate(test):
        for t in TIMES:
            for s in STEPS:
                for arm in ARMS:
                    p=fits[arm][key(w["kind"],t,s,arm)]
                    r=max(-1.,min(1.,(p-.75)/.2))
                    view=(w["cue"],w["arrow"],r)
                    if view not in keys:
                        keys[view]=len(keys)
                    scenarios.append(dict(track=i,arm=arm,elapsed=t,step=s,input=keys[view]))
    # The model only sees the public choice prompt and calibrated scalar. Identical
    # prompt/scalar tuples are evaluated once and replayed via an explicit mapping.
    views=[dict(cue=c,arrow=a,r=r) for c,a,r in keys]
    dump(root/"public_inputs.json",views)
    pred=generate_actions(qwen,d,views)
    dump(root/"unique_texts.json",pred)
    dump(root/"conditions.json",scenarios)
    track_values=defaultdict(list)
    bins=defaultdict(list)
    invariant=defaultdict(set)
    for row in scenarios:
        i,t,s,arm=(row[k] for k in ("track","elapsed","step","arm"))
        w=test[i]
        act=pred[row["input"]]["action"]
        value=.75 if act=="inspect" else float(w["matches"][t]) if act=="follow" else 0.
        track_values[arm,i].append(value)
        bins[arm,w["kind"],t].append((act,value))
        if arm=="clock":
            invariant[i,t].add(row["input"])
    assert all(len(v)==1 for v in invariant.values())
    metrics={}
    for arm in ARMS:
        metrics[arm]={}
        for kind in RATES:
            m={}
            for t in TIMES:
                items=bins[arm,kind,t]
                # Each physical path repeated exactly three times.
                actions=Counter(a or "unclear" for a,v in items)
                m[t]=dict(inspect_fraction=actions["inspect"]/len(items),
                          unclear_fraction=actions["unclear"]/len(items),
                          utility=sum(v for a,v in items)/len(items))
            metrics[arm][kind]=m
    effects={}
    for kind in RATES:
        idx=[i for i,w in enumerate(test) if w["kind"]==kind]
        effects[kind]={base:paired_interval([np.mean(track_values["clock",i])-np.mean(track_values[base,i]) for i in idx])
                       for base in ("masked","steps_only","reversed_clock")}
    dump(root/"result.json",dict(metrics=metrics,effects=effects,unique_generations=len(pred),
        total_scenarios=len(scenarios),exact_input_invariance=len(invariant),
        passed=effects["volatile"]["masked"]["ci"][0]>0 and effects["stable"]["masked"]["mean"]>=-.02,
        seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
