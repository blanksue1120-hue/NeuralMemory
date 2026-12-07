"""Source reliability from past verified feedback and independent-root evidence in a frozen Qwen memory."""
import argparse
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from memory_lifecycle_trial import FORMS, GEOMETRY, build_addresses
from retention_curve_trial import (WIDTH, digest, dump, isolated_rows, machine, metadata,
                                  paired_interval, pair_values, predict, read, torch)
from retention_writer_trial import decisions

SEEDS = (34019, 34039, 34057, 34079)
ARMS = ("flat_all", "flat_roots", "learned_all", "learned_roots")
CASES = ("weak_independent", "strong_independent", "medium_echo", "medium_independent")
PRIOR = .85


def logit(p):
    return math.log(p / (1-p))


def project(state, key, signed_value):
    return state + (signed_value - state.dot(key)) * key


def initial_state(addr, cue, anchor, old, anchor_sign):
    state = project(torch.zeros(WIDTH), addr(anchor), anchor_sign)
    return project(state, addr(cue), old * (2*PRIOR-1))


def source_history(rng, block, n=48):
    ids = [f"station-{block:03d}-{i:02d}" for i in range(12)]
    shuffled = ids.copy()
    rng.shuffle(shuffled)
    groups = {g:shuffled[i*4:(i+1)*4] for i,g in enumerate(("weak","medium","strong"))}
    latent = {s:p for group,p in (("weak",.53),("medium",.72),("strong",.90)) for s in groups[group]}
    events = []
    for step in range(n):
        order = ids.copy()
        rng.shuffle(order)
        for s in order:
            truth = rng.choice((-1,1))
            report = truth if rng.random()<latent[s] else -truth
            events.append([f"verified-{block}-{len(events)}",s,report,truth])
    return ids,groups,latent,events


def probability(hits,total):
    return (hits+2)/(total+4)


def fit_sources(history, ids):
    counts = {s:[0,0] for s in ids}
    all_hits = total = 0
    curve = []
    for episode,source,claim,feedback in history:
        hit,n = counts[source]
        # Predictions are committed before revealing this episode's verified outcome.
        own,pooled = probability(hit,n), probability(all_hits,total)
        good = int(claim==feedback)
        curve.append([episode,source,own,pooled,good])
        counts[source] = [hit+good,n+1]
        total += 1
        all_hits += good
    return counts,curve


def weights(counts,mode):
    if mode=="flat":
        pooled = probability(sum(x for x,n in counts.values()),sum(n for x,n in counts.values()))
        return {s:logit(pooled) for s in counts}
    return {s:logit(max(.5,min(.98,probability(x,n)))) for s,(x,n) in counts.items()}


def advance(ledger,event,w,roots):
    if event["id"] in ledger["delivery"]:
        return False
    ledger["delivery"].add(event["id"])
    if roots and event["root"] in ledger["roots"]:
        return False
    ledger["roots"].add(event["root"])
    ledger["odds"] += event["value"]*w[event["source"]]
    return True


def scalar(odds):
    return math.tanh(odds/2)


def make_worlds():
    out=[]
    for seed in SEEDS:
        rng=random.Random(seed)
        for _ in range(12):
            i=len(out)
            ids,groups,latent,history=source_history(rng,i)
            first=rng.choice((-1,1))
            pools={g:rng.sample(v,len(v)) for g,v in groups.items()}
            # Packet names are opaque. Carriers do not add evidence of their own.
            packets={}
            for case in CASES:
                sources=pools[case.split("_")[0]]
                stream=[]
                for j in range(4):
                    copy=case=="medium_echo" and j>0
                    stream.append(dict(id=f"msg-{rng.getrandbits(64):016x}",root=stream[0]["root"] if copy else f"obs-{rng.getrandbits(64):016x}",
                        source=sources[0 if copy else j],carrier=f"relay-{j}",value=-first))
                packets[case]=stream
            out.append(dict(seed=seed,cue=f"SR{i:04d}",anchor=f"SB{i:04d}",first=first,
                            anchor_sign=rng.choice((-1,1)),ids=ids,calibration=history,latent=latent,packets=packets))
    return out


def label(x):
    return "B" if x>0 else "A"


def gen(qwen,d,cues,rs,mode="own"):
    return predict(qwen,d,isolated_rows(cues,rs),lambda c:FORMS["teammate"].format(cue=c),mode)


def evaluate(root):
    root.mkdir(exist_ok=False,parents=True)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),geometry=digest(GEOMETRY),seeds=SEEDS,prior=PRIOR,
        design="48 independent paired worlds; balanced constructed conflict stress with four packets; mirror claims/old routes, anchor fixed. 12 anonymous station qualities randomly assigned per world. Source calibration 48 separate verified events per station. Test feedback never trains these weights.",
        primary="learned_roots minus flat_roots averaged over weak/strong independent worlds, and learned_roots minus learned_all on medium echoes; require lower 95% paired interval >0 for both sign and generated both-correct endpoint in both contrasts",
        secondary="four-right before/after; cumulative correction delay (never=5), first correct step after which verdict remains correct, damage to independent anchor; pointwise, conditional on this generator",
        boundary="Evaluator constructs stress conditions with prescribed outcome; controller sees prior observation and individual packets, no case name, test truth or raw history in the LM. Carrier and root/original source explicitly provided."))
    worlds=make_worlds()
    dump(root/"worlds.json",worlds)
    qwen,reader,d=machine()
    addr=build_addresses(reader)
    provenance=[]
    held=[]
    anchors=[]
    cues=[]
    anchor_cues=[]
    prior_truth=[]
    anchor_truth=[]
    by_case={case:[] for case in CASES}
    by_arm={(arm,case):[] for arm in ARMS for case in CASES}
    calib=[]
    for world in worlds:
        counts,curve=fit_sources(world["calibration"],world["ids"])
        calib.append(dict(counts=counts,prequential=curve))
        for mirror in (1,-1):
            old=world["first"]*mirror
            cue,a=world["cue"],world["anchor"]
            k,ak=addr(cue),addr(a)
            state=initial_state(addr,cue,a,old,world["anchor_sign"])
            held.append(float(state@k))
            anchors.append(float(state@ak))
            cues.append(cue)
            anchor_cues.append(a)
            prior_truth.append(dict(truth=label(old)))
            anchor_truth.append(dict(truth=label(world["anchor_sign"])))
            for case in CASES:
                changed=case in ("strong_independent","medium_independent")
                by_case[case].append(dict(truth=label(-old if changed else old)))
                for arm in ARMS:
                    mode,unit=arm.split("_")
                    ws=weights(counts,mode)
                    active=state.clone()
                    ledger=dict(odds=old*logit(PRIOR),delivery=set(),roots=set())
                    trace=[]
                    for raw in world["packets"][case]:
                        ev=dict(raw,value=raw["value"]*mirror)
                        accepted=advance(ledger,ev,ws,unit=="roots")
                        if accepted:
                            active=project(active,k,scalar(ledger["odds"]))
                        trace.append(dict(r=float(active@k),anchor=float(active@ak),accepted=accepted))
                    by_arm[arm,case].append(trace)
    dump(root/"calibration.json",calib)
    prior_gen=gen(qwen,d,cues,held)
    anchor_gen=gen(qwen,d,anchor_cues,anchors)
    dump(root/"prior.json",dict(target=prior_gen,anchor=anchor_gen,r=held,anchor_r=anchors))
    bare=gen(qwen,None,cues,[0.]*len(cues))
    stats={}
    flags={}
    for case in CASES:
        stats[case]={}
        lab=by_case[case]
        for arm in ARMS:
            traces=by_arm[arm,case]
            rs=[row[-1]["r"] for row in traces]
            texts=gen(qwen,d,cues,rs)
            hits=[x["semantic"]==y["truth"] for x,y in zip(texts,lab)]
            signs=[label(r)==y["truth"] for r,y in zip(rs,lab)]
            old_hits=[x["semantic"]==y["truth"] for x,y in zip(prior_gen,prior_truth)]
            anchor_losses=sum(label(before)==truth["truth"] and label(row[-1]["anchor"])!=truth["truth"]
                              for before,row,truth in zip(anchors,traces,anchor_truth))
            item=dict(**decisions(texts,lab),sign=sum(signs),
                      four_correct=int(pair_values([a and b for a,b in zip(hits,old_hits)],True).sum()),
                      anchor_sign_lost=anchor_losses)
            if case in ("strong_independent","medium_independent"):
                delays=[next((t+1 for t in range(4) if all(label(s["r"])==y["truth"] for s in row[t:])),5)
                        for row,y in zip(traces,lab)]
                item["stable_correction_at_1_2_3_4_never"]=[delays.count(i) for i in range(1,6)]
            flags[arm,case]=(pair_values(signs,False),pair_values(hits,True))
            if arm=="learned_roots":
                ag=gen(qwen,d,anchor_cues,[row[-1]["anchor"] for row in traces])
                item["anchor_text_lost"]=sum(a["semantic"]==y["truth"] and b["semantic"]!=y["truth"]
                                             for a,b,y in zip(anchor_gen,ag,anchor_truth))
                dump(root/f"{case}_anchor.json",ag)
                if case=="medium_echo":
                    z=gen(qwen,d,cues,rs,"zero")
                    donor=gen(qwen,d,cues,rs,"donor")
                    assert z==bare and all(v==texts[i^1] for i,v in enumerate(donor))
                    dump(root/"checks.json",dict(bare=bare,zero=z,donor=donor))
            stats[case][arm]=item
            dump(root/f"{arm}_{case}.json",dict(trace=traces,text=texts))
    effects={}
    for name,cases,base in (("source",CASES[:2],"flat_roots"),("lineage",("medium_echo",),"learned_all")):
        effects[name]={m:paired_interval(np.mean([flags["learned_roots",c][j]-flags[base,c][j] for c in cases],axis=0))
                       for j,m in enumerate(("sign","text_pairs"))}
    dump(root/"result.json",dict(stats=stats,effects=effects,
        passed=all(v["ci"][0]>0 for a in effects.values() for v in a.values()),
        anchor_initial_sign=sum(label(r)==y["truth"] for r,y in zip(anchors,anchor_truth)),
        anchor_initial_text=decisions(anchor_gen,anchor_truth),seconds=perf_counter()-start,
        peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    evaluate(p.parse_args().root)

