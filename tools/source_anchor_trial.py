"""Separate source credibility from address interference during an accepted true correction."""
import argparse
import hashlib
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from source_evidence_trial import (GEOMETRY, WIDTH, build_addresses, decisions, digest, dump, gen,
    label, machine, metadata, paired_interval, pair_values, project, torch)

SEEDS=(37003,37013,37039,37049)
ARMS=("white","hybrid","exact_code")


def exact(cue):
    # One signed unit vector derived from a public canonical ID; no fitted or per-entity table.
    raw=hashlib.shake_256(("persistent-cognition/address-v1/"+cue).encode("utf-8")).digest(WIDTH)
    return torch.tensor([1. if v & 1 else -1. for v in raw]) / WIDTH**.5


def address(base,cue,arm):
    if arm=="white":
        return base(cue)
    h=exact(cue)
    if arm=="exact_code":
        return h
    return torch.nn.functional.normalize(base(cue)+h,dim=0)


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),geometry=digest(GEOMETRY),seeds=SEEDS,
        design="48 paired worlds. Same target/correction and anchor fact; only previous anchor's canonical ID changes: matches numeric suffix or independent four-digit suffix. One extra old fact and one never-written probe. Repeat frozen white vs equal white+signed hash unit vector vs hash-only. Same FP32[32] fast state, no per-ID cache required.",
        endpoints="post-correction joint BOTH target and anchor texts correct in BOTH branches. Hybrid minus white lower paired CI>0 on matched suffix and >-0.10 on ordinary suffix; target sign >=95% both cells. Hash-only is symbolic reference.",
        note="Test isolates the state transition given a true correction already accepted by a source controller. Geometric drift after designated write should equal residual times dot product, tolerance 2e-5."))
    worlds=[]
    for seed in SEEDS:
        rng=random.Random(seed)
        for _ in range(12):
            x,y,z,h=rng.sample(range(10000),4)
            # Ensure unique primary IDs across all independent blocks.
            while any(w["target"]==f"IT{x:04d}" for w in worlds):
                x,y,z,h=rng.sample(range(10000),4)
            worlds.append(dict(seed=seed,target=f"IT{x:04d}",matched=f"IB{x:04d}",ordinary=f"IB{y:04d}",
                               other=f"ID{z:04d}",probe=f"IU{h:04d}",first=rng.choice((-1,1)),
                               anchor_value=rng.choice((-1,1)),other_value=rng.choice((-1,1))))
    dump(root/"worlds.json",worlds)
    qwen,reader,d=machine()
    white=build_addresses(reader)
    report={}
    flags={}
    for kind in ("matched","ordinary"):
        report[kind]={}
        for arm in ARMS:
            traces=[]
            for w in worlds:
                k,a,b,u=[address(white,w[t],arm) for t in ("target",kind,"other","probe")]
                for first in (w["first"],-w["first"]):
                    m=project(torch.zeros(WIDTH),b,w["other_value"])
                    m=project(m,a,w["anchor_value"])
                    initial=project(m,k,first*.70)
                    residual=-first*.94-float(initial@k)
                    after=project(initial,k,-first*.94)
                    anchor_drift=float((after-initial)@a)
                    assert abs(anchor_drift-residual*float(k@a))<2e-5
                    traces.append(dict(cue=w["target"],anchor=w[kind],old=first,anchor_value=w["anchor_value"],
                         dot=float(k@a),pre_target=float(initial@k),pre_anchor=float(initial@a),
                         post_target=float(after@k),post_anchor=float(after@a),anchor_drift=anchor_drift,
                         other_pre=float(initial@b),other_post=float(after@b),other_value=w["other_value"],
                         probe_drift=float((after-initial)@u)))
            dump(root/f"{kind}_{arm}_trace.json",traces)
            hits={}
            counts={}
            for phase,key,column,truth in (("prior_anchor","anchor","pre_anchor","anchor_value"),
                                           ("target","cue","post_target","old"),
                                           ("anchor","anchor","post_anchor","anchor_value")):
                cues=[row[key] for row in traces]
                rs=[row[column] for row in traces]
                texts=gen(qwen,d,cues,rs)
                dump(root/f"{kind}_{arm}_{phase}.json",texts)
                labs=[dict(truth=label(-row[truth] if phase=="target" else row[truth])) for row in traces]
                counts[phase]=decisions(texts,labs)
                counts[phase]["sign"]=sum(label(r)==y["truth"] for r,y in zip(rs,labs))
                hits[phase]=np.array([p["semantic"]==y["truth"] for p,y in zip(texts,labs)])
                if kind=="matched" and arm=="hybrid" and phase=="target":
                    z=gen(qwen,d,cues[:32],rs[:32],"zero")
                    swap=gen(qwen,d,cues[:32],rs[:32],"donor")
                    bare=gen(qwen,None,cues[:32],[0.]*32)
                    assert z==bare and all(p==texts[i^1] for i,p in enumerate(swap))
                    dump(root/"checks.json",dict(zero=z,donor=swap,bare=bare))
            flags[kind,arm]=pair_values(hits["anchor"] & hits["target"],True)
            counts["joint_pairs"]=int(flags[kind,arm].sum())
            counts["prior_correct_anchor_text_lost"]=int((hits["prior_anchor"] & ~hits["anchor"]).sum())
            counts["mean_abs_dot"]=float(np.mean([abs(r["dot"]) for r in traces]))
            counts["mean_abs_probe_drift"]=float(np.mean([abs(r["probe_drift"]) for r in traces]))
            counts["other_after_correct"]=sum(label(r["other_post"])==label(r["other_value"]) for r in traces)
            report[kind][arm]=counts
    effects={k:{a:paired_interval(flags[k,a]-flags[k,"white"]) for a in ARMS[1:]} for k in report}
    passed=(effects["matched"]["hybrid"]["ci"][0]>0 and effects["ordinary"]["hybrid"]["ci"][0]>-.10 and
            all(report[k]["hybrid"]["target"]["sign"]/96>=.95 for k in report))
    dump(root/"result.json",dict(metrics=report,effects=effects,passed=passed,seconds=perf_counter()-start,
                                   peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)

