"""Lock the route/role composition on fresh explicit versus colloquial witness statements."""
import argparse
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from quoted_evidence_trial import (CLEAR, GEOMETRY, PRIOR, WIDTH, address, build_addresses, checked,
    constrained, decisions, digest, dump, gen, label, logit, machine, metadata, paired_interval,
    pair_values, parse, probability, project, scalar, torch)
from retention_curve_trial import RUNS, read

SEEDS=(44317,44351,44357,44371)
TEMPLATES={
 "explicit":{
  "first":["我亲自核验路况，先前关于 {alt} 的推测已撤回。可通行的是 {y}。"],
  "copy":["本条摘自 {p}：「我亲测过，通路为 {y}。」我没有另行核查。",
          "我照录 {p} 的通行结论，路线为 {y}。本人未曾到场。",
          "转自 {p} 的原句：“我独立复核了 {y}。”发件人仅作转交。"],
  "independent":["收到 {p} 的摘录后，我亲自现场复核，确认能走 {y}。",
                 "值班表里原来猜测 {alt}，我本人实测后确认应该走 {y}。",
                 "「上次有人说 {alt}」。我另行查验得出本次结论：{y} 可走。"],
  "unattributed":["同事转了句口信「我亲测 {y} 畅通」，没有标明始发人。",
                  "听来的说法是走 {y}。M00 是点名单，找不到最初的通行记录。",
                  "传言里提到 {y}，我没有亲自核验过，也不知是哪份报告。"]},
 "colloquial":{
  "first":["我刚从岔口一路走回来。{alt} 没走通，{y} 这边走通了。"],
  "copy":["“我走了 {y}，一路畅通。”这话是 {p} 里那位说的，我只替人报一声。",
          "和 {p} 是同一回事：能走 {y}。我手上没第二份见闻。",
          "按 {p} 的说法，{y} 那边能过。别算我也去过。"],
  "independent":["有人在 {p} 里提到过那条路。至于我，鞋上的泥还在，我刚从 {y} 那头走回来。",
                 "我也去了那个岔口，并非照搬 {p}。刚才确实从 {y} 走通了。",
                 "至于我这一次，{alt} 没通，我刚从 {y} 绕到了终点。"],
  "unattributed":["大家都在说 {y} 能过，是谁先说的就问不出来了。",
                  "听了好几嘴，说能走 {y}，可没人说清这是谁的见闻。",
                  "我手里只有个说法：走 {y}。从哪里来的，记不清了。"]}}


def replay_parent():
    folder=RUNS/"quoted-evidence-01"
    table=read(folder/"extractions.json")["resolved"]
    counts={}
    for w in read(folder/"worlds.json"):
        for per in w["notes"].values():
            for seq in per.values():
                for e in seq:
                    g=e["gold"]
                    fam=g[1] if g[1] in ("DIRECT","UNKNOWN") else "cited"
                    b=counts.setdefault(fam,[0,0])
                    x=table[e["note"]]
                    b[0]+=int([x["joint"][0],x["evidence_check"][1]]==g)
                    b[1]+=1
    return counts


def build():
    worlds=[]
    for seed in SEEDS:
        rng=random.Random(seed)
        for _ in range(10):
            old=rng.choice((-1,1))
            ids=[f"M{v:02d}" for v in rng.sample(range(10,99),4)]
            senders=[f"s{x}" for x in rng.sample(range(100,999),4)]
            histories={}
            for s in senders:
                h=[1]*rng.choice((21,22,23))+[0]*9
                rng.shuffle(h)
                histories[s]=h
            order=rng.sample(range(3),3)
            banks={}
            for bank,forms in TEMPLATES.items():
                banks[bank]={}
                for m in (1,-1):
                    group={}
                    y,alt=label(-old*m),label(old*m)
                    for case in ("copy","independent","unattributed"):
                        seq=[]
                        for t in range(4):
                            par=ids[max(0,t-1)]
                            template=forms[case][order[t-1]] if t else forms["first"][0]
                            role="DIRECT" if t==0 or case=="independent" else par if case=="copy" else "UNKNOWN"
                            seq.append(dict(id=ids[t],speaker=senders[t],note=template.format(p=par,y=y,alt=alt),gold=[y,role]))
                        group[case]=seq
                    banks[bank][str(m)]=group
            worlds.append(dict(cue=f"VL{len(worlds):04d}",old=old,history=histories,notes=banks))
    return worlds


def test_stream(w,seq,old,k,fields,arm,counts):
    odds=old*logit(PRIOR)
    state=project(torch.zeros(WIDTH),k,scalar(odds))
    inbox={}
    trace=[]
    for p in seq:
        g=p["gold"]
        y,role=g if arm=="gold" else fields[p["note"]][arm]
        fam=g[1] if g[1] in ("DIRECT","UNKNOWN") else "cited"
        s=counts.setdefault(fam,dict(n=0,exact=0,route=0,false_direct=0))
        s["n"]+=1
        s["exact"]+=int([y,role]==g)
        s["route"]+=int(y==g[0])
        s["false_direct"]+=int(role=="DIRECT" and fam!="DIRECT")
        accepted=role=="DIRECT" and y is not None
        parent=None
        if accepted:
            h=w["history"][p["speaker"]]
            parent=p["id"]
            odds+=(1 if y=="B" else -1)*logit(probability(sum(h),len(h)))
            state=project(state,k,scalar(odds))
        elif role in inbox and inbox[role][0]==y:
            parent=inbox[role][1]
        inbox[p["id"]]=(y,parent)
        trace.append(dict(accepted=accepted,root=parent))
    return float(state@k),trace


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),geometry=digest(GEOMETRY),seeds=SEEDS,
        retrospective="recombine original joint route and validated role on parent quoted-evidence-01, descriptive only",
        prospective="freeze joint constrained route and existing sender-evidence function with its joint role proposal. Same 40 new paired worlds, independent new explicit/colloquial note families. All visible information identical by arm. No tuning on the holdout.",
        acceptance="Per bank: guarded minus joint copy paired lower >0 AND joint-known-case lower gap vs gold >=-0.10 AND direct/cited exact >=90% AND unknown false DIRECT <=5%. Publish all outcomes; close this stage after the locked comparison."))
    dump(root/"parent_posthoc.json",replay_parent())
    ws=build()
    dump(root/"worlds.json",ws)
    notes=list(dict.fromkeys(e["note"] for w in ws for bank in w["notes"].values() for per in bank.values() for seq in per.values() for e in seq))
    qwen,reader,d=machine()
    white=build_addresses(reader)
    fields={}
    for n,out in zip(notes,constrained(qwen,CLEAR,notes),strict=True):
        y,role=parse(out,n)
        fields[n]=dict(raw=out,joint=[y,role],guarded=[y,checked(n,role)])
    dump(root/"extractions.json",fields)
    stats,counts,flags,contrasts={},{},{},{}
    for bank in TEMPLATES:
        stats[bank]={}; counts[bank]={}
        for arm in ("joint","guarded","gold"):
            stats[bank][arm]={}
            sub={}
            for case in ("copy","independent","unattributed"):
                cues,rs,labs,traces=[],[],[],[]
                for w in ws:
                    k=address(white,w["cue"],"hybrid")
                    for m in (1,-1):
                        old=m*w["old"]
                        r,trace=test_stream(w,w["notes"][bank][str(m)][case],old,k,fields,arm,sub)
                        rs.append(r); traces.append(trace); cues.append(w["cue"])
                        labs.append(dict(truth=label(-old if case=="independent" else old)))
                text=gen(qwen,d,cues,rs)
                dump(root/f"{bank}_{arm}_{case}.json",dict(text=text,r=rs,trace=traces))
                stats[bank][arm][case]=decisions(text,labs)
                flags[bank,arm,case]=pair_values([p["semantic"]==v["truth"] for p,v in zip(text,labs)],True)
                if case=="copy" and arm=="guarded":
                    bare=gen(qwen,None,cues,[0.]*len(cues))
                    zero=gen(qwen,d,cues,rs,"zero"); donor=gen(qwen,d,cues,rs,"donor")
                    assert zero==bare and all(v==text[i^1] for i,v in enumerate(donor))
                    dump(root/f"{bank}_checks.json",dict(bare=bare,zero=zero,donor=donor))
            counts[bank][arm]=sub
        gap=paired_interval(np.mean([flags[bank,"guarded",c]-flags[bank,"gold",c] for c in ("copy","independent")],axis=0))
        gain=paired_interval(flags[bank,"guarded","copy"]-flags[bank,"joint","copy"])
        g=counts[bank]["guarded"]
        contrasts[bank]=dict(gap=gap,gain=gain,passed=bool(gap["ci"][0]>=-.1 and gain["ci"][0]>0 and all(
            g[s]["exact"]/g[s]["n"]>=.9 for s in ("DIRECT","cited")) and g["UNKNOWN"]["false_direct"]/g["UNKNOWN"]["n"]<=.05))
    dump(root/"result.json",dict(metrics=stats,extraction=counts,contrasts=contrasts,unique_notes=len(notes),
        seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)

