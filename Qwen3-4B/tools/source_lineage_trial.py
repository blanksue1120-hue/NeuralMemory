"""Prospective noisy source streams with incomplete provenance and independently scored outcomes."""
import argparse
from collections import defaultdict
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from source_evidence_trial import (GEOMETRY, PRIOR, WIDTH, build_addresses, decisions, digest, dump, fit_sources,
    gen, initial_state, label, logit, machine, metadata, paired_interval, pair_values, probability, project,
    scalar, source_history, torch, weights)

SEEDS=(35107,35129,35141,35159)
ARMS=("prior","flat_packets","learned_packets","visible_tags","linked","bounded","oracle_roots","permuted_oracle")


def components(packets):
    # Packet and origin namespaces are separate. Later root attestations may merge earlier components.
    parent={}
    def find(x):
        while parent.setdefault(x,x)!=x:
            x=parent[x]
        return x
    def unite(x,y):
        parent[find(x)]=find(y)
    for p in packets:
        node=("message",p["id"])
        find(node)
        if p["tag"] is not None:
            unite(node,("origin",p["tag"]))
        if p["parent"] is not None:
            unite(node,("message",p["parent"]))
    groups=defaultdict(list)
    for p in packets:
        groups[find(("message",p["id"]))].append(p)
    return list(groups.values())


def evidence(packets,arm):
    if arm=="prior":
        return []
    if arm in ("learned_packets","flat_packets"):
        return list(packets)
    if arm in ("oracle_roots","permuted_oracle","visible_tags"):
        seen=set()
        kept=[]
        for p in packets:
            key=("root",p["tag"]) if p["tag"] is not None else ("packet",p["id"])
            if key not in seen:
                seen.add(key)
                kept.append(p)
        return kept
    groups=components(packets)
    if arm=="linked":
        return [g[0] for g in groups]
    if arm!="bounded":
        raise ValueError(arm)
    # Distinct attested roots remain separate even when the same observer reports the same value.
    confirmed=[g for g in groups if any(p["tag"] is not None for p in g)]
    kept=[g[0] for g in confirmed]
    seen={(p["source"],p["value"]) for p in kept}
    for group in groups:
        p=group[0]
        signature=(p["source"],p["value"])
        if not any(x["tag"] is not None for x in group) and signature not in seen:
            kept.append(p)
            seen.add(signature)
    return kept


def posterior(old,packets,w,arm):
    odds=old*logit(PRIOR)+sum(w[p["source"]]*p["value"] for p in evidence(packets,arm))
    return (1+scalar(odds))/2


def simulate(prefix,seeds,per_seed,packets_n=8):
    blocks=[]
    for seed in seeds:
        rng=random.Random(seed)
        for j in range(per_seed):
            i=len(blocks)
            ids,groups,latent,history=source_history(rng,i,n=32)
            old=rng.choice((-1,1))
            truth=old if rng.random()<PRIOR else -old
            density=.30 if j%2==0 else .75
            stream=[]
            for t in range(packets_n):
                code=f"m{rng.getrandbits(64):016x}"
                if t and rng.random()<density:
                    donor=rng.choice(stream)
                    root,source,val,parent=donor["tag"],donor["source"],donor["value"],donor["id"]
                else:
                    root=f"o{rng.getrandbits(64):016x}"
                    source=rng.choice(ids)
                    val=truth if rng.random()<latent[source] else -truth
                    parent=None
                stream.append(dict(id=code,tag=root,parent=parent,source=source,value=val))
            visible=[dict(p,tag=p["tag"] if rng.random()<.5 else None,
                          parent=p["parent"] if rng.random()<.6 else None) for p in stream]
            permutation=ids[1:]+ids[:1]
            blocks.append(dict(cue=f"{prefix}{i:04d}",anchor=f"{prefix}S{i:04d}",old=old,truth=truth,
                anchor_sign=rng.choice((-1,1)),ids=ids,calibration=history,permutation=permutation,
                visible=visible,full=stream,copy_rate=density,seed=seed))
    return blocks


def metrics(probabilities,ys):
    p=np.array(probabilities)
    y=np.array(ys)>0
    return dict(brier=float(np.mean((p-y)**2)),accuracy=float(np.mean((p>.5)==y)))


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),geometry=digest(GEOMETRY),seeds=SEEDS,
        design="160 independent source populations, mirror worlds. Prior genuine change probability .15; source observations sampled from empirical-world reliability, copies faithful. 8 packets, copy probability .30 or .75. Mask ~50% root tags and ~40% parent pointers independently. Original source ID always visible.",
        primary="on prospective cleanly generated test outcomes: linked Brier improvement vs learned_packets 95% lower >0; oracle source identity vs cyclically permuted source weights likewise; generate endpoint text on all branches.",
        secondary="bounded vs linked and oracle; split by copy rate and true change; counts of false independent or dropped evidence roots; prior/zero/swap.",
        visibility="only oracle variants get unmasked root identities. Beta counts based on disjoint prior cases per anonymous source (32 each); no test truths consulted by controller."))
    blocks=simulate("PX",SEEDS,40)
    dump(root/"worlds.json",blocks)
    qwen,reader,d=machine()
    addr=build_addresses(reader)
    values={a:[] for a in ARMS}
    calibration=[]
    truth=[]
    old=[]
    cues=[]
    for b in blocks:
        counts,pre=fit_sources(b["calibration"],b["ids"])
        calibration.append(dict(counts=counts,prequential=pre))
        learned=weights(counts,"learned")
        flat=weights(counts,"flat")
        permuted={s:learned[t] for s,t in zip(b["ids"],b["permutation"])}
        k=addr(b["cue"])
        for mirror in (1,-1):
            old.append(b["old"]*mirror)
            truth.append(b["truth"]*mirror)
            cues.append(b["cue"])
            before=initial_state(addr,b["cue"],b["anchor"],old[-1],b["anchor_sign"])
            for arm in ARMS:
                packets=b["full"] if arm in ("oracle_roots","permuted_oracle") else b["visible"]
                packets=[dict(p,value=p["value"]*mirror) for p in packets]
                ws=permuted if arm=="permuted_oracle" else flat if arm=="flat_packets" else learned
                prob=posterior(old[-1],packets,ws,arm)
                state=project(before,k,2*prob-1)
                chosen=evidence(packets,arm)
                full_ids={p["id"]:p["tag"] for p in b["full"]}
                roots={full_ids[p["id"]] for p in chosen}
                values[arm].append(dict(prob=prob,r=float(state@k),used=len(chosen),
                    extra=len(chosen)-len(roots),dropped=len(set(full_ids.values())-roots)))
    dump(root/"calibration.json",calibration)
    scores,losses={},{}
    labels=[dict(truth=label(y)) for y in truth]
    for arm in ARMS:
        rows=values[arm]
        rs=[v["r"] for v in rows]
        text=gen(qwen,d,cues,rs)
        dump(root/f"{arm}.json",dict(rows=rows,text=text))
        ps=[v["prob"] for v in rows]
        losses[arm]=pair_values([(p-int(y>0))**2 for p,y in zip(ps,truth)],False)
        scores[arm]=dict(**metrics(ps,truth),text=decisions(text,labels),
            stable_false_switch=sum(label(v["r"])!=label(y) for v,y,o in zip(rows,truth,old) if y==o),
            genuine_change_accepted=sum(label(v["r"])==label(y) for v,y,o in zip(rows,truth,old) if y!=o),
            extra_roots=sum(v["extra"] for v in rows[::2]),dropped_roots=sum(v["dropped"] for v in rows[::2]),
            brier_by_copy={str(density):float(np.mean([l for l,b in zip(losses[arm],blocks) if b["copy_rate"]==density])) for density in (.30,.75)})
        if arm=="linked":
            z=gen(qwen,d,cues[:32],rs[:32],"zero")
            bare=gen(qwen,None,cues[:32],[0.]*32)
            donor=gen(qwen,d,cues[:32],rs[:32],"donor")
            assert z==bare and all(p==text[i^1] for i,p in enumerate(donor))
            dump(root/"checks.json",dict(zero=z,bare=bare,donor=donor))
    effects={f"{base}_minus_{new}":paired_interval(losses[base]-losses[new])
             for base,new in (("learned_packets","linked"),("visible_tags","linked"),("linked","bounded"),
                              ("permuted_oracle","oracle_roots"),("learned_packets","oracle_roots"))}
    dump(root/"result.json",dict(metrics=scores,brier_reductions=effects,
        changed=sum(x!=y for x,y in zip(truth,old)),branches=len(truth),seconds=perf_counter()-start,
        peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)

