"""Read Chinese witness/relay notes before updating identity-weighted state. Test invisible origins explicitly."""
import argparse
from pathlib import Path
import random
import re
from time import perf_counter

import numpy as np
from natural_observation_trial import decode
from source_anchor_trial import address
from source_evidence_trial import (GEOMETRY, PRIOR, WIDTH, decisions, digest, dump, gen, label, logit,
    machine, metadata, paired_interval, pair_values, probability, project, scalar, torch)
from memory_lifecycle_trial import build_addresses

SEEDS=(41113,41141,41149,41161)
RULE=("你在整理巡检报告。第一项抄写本条报告主张可通行的路线 A 或 B。第二项判断这名发信人的证据。"
      "亲自在场核实用 DIRECT；明确转载较早消息时抄其 M 加两位数字的消息编号；无法证实来源用 UNKNOWN。"
      "转发别人写的“我亲测”仍是转发。仅输出两个空格分隔的字段，例如 A DIRECT、B M07、A UNKNOWN。")
ARMS=("count_messages","text_lineage","gold_visible")
SCENES=("copy","independent","unattributed")
DIRECT=("我本人刚走完这里，实测路线 {y} 能通行。","我到场复查过，现场确认可以走 {y}。",
        "我自己带队实际走了一遍，当场核实通路是 {y}。")
COPY=("转发 {parent}，里面说“我亲测可走 {y}”。我本人没有去过。",
      "我只摘录消息 {parent} 的结论：可走 {y}，没有额外观察。",
      "路线 {y} 通畅。这条来自前面的 {parent}，我没有现场证据。")
OPAQUE=("群里都说可以走 {y}，已经记不得是哪条消息先说的。",
        "听来的结论是 {y}；我无法说清谁去现场看过。",
        "综合手头说法，据说 {y} 能走。没有能追溯的原始记录。")


def make():
    result=[]
    for seed in SEEDS:
        rng=random.Random(seed)
        for _ in range(10):
            i=len(result)
            first=rng.choice((-1,1))
            ids=rng.sample(range(10,99),4)
            staff=rng.sample(range(100,999),4)
            # Compute trust only from past verified outcomes; no true current route in these records.
            histories={}
            for s in staff:
                bits=[1]*rng.choice((21,22,23))+[0]*9
                rng.shuffle(bits)
                histories[str(s)]=bits
            forms=[rng.randrange(3) for _ in range(4)]
            sequences={}
            for mirror in (1,-1):
                claim=label(-first*mirror)
                per={}
                for case in SCENES:
                    notes=[]
                    for t in range(4):
                        borrowed=case=="copy" and t>0
                        role="DIRECT" if t==0 or case=="independent" else "UNKNOWN" if case=="unattributed" else f"M{ids[t-1]:02d}"
                        template=DIRECT if role=="DIRECT" else COPY if borrowed else OPAQUE
                        note=template[forms[t]].format(y=claim,parent=f"M{ids[max(0,t-1)]:02d}")
                        notes.append(dict(id=f"M{ids[t]:02d}",speaker=str(staff[t]),text=note,gold=[claim,role]))
                    per[case]=notes
                sequences[str(mirror)]=per
            result.append(dict(cue=f"WP{i:04d}",old=first,histories=histories,notes=sequences,seed=seed))
    return result


def parse(answer,note):
    m=re.fullmatch(r"([AB])\s+(DIRECT|UNKNOWN|M[0-9]{2})",answer.strip())
    if not m:
        return [None,"UNKNOWN"]
    ref=m[2]
    if ref.startswith("M") and ref not in note:
        return [m[1],"UNKNOWN"]
    return [m[1],ref]


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),geometry=digest(GEOMETRY),seeds=SEEDS,prompt=RULE,
         design="40 paired fresh cases. Pinned canonical target, verified envelope speaker IDs. Decode direction plus DIRECT, cited previous message ID or UNKNOWN. Validate that a referenced message exists in the current note and prior same-case mailbox, and claim matches original. Faithful testimony in identifiable cases.",
         tests="copy vs independent known scenes: text_lineage minus message counting pooled both-right text lower paired CI >0; text_lineage within 10pp of gold (lower CI >=-0.10).",
         unknown="two counterfactual truths with byte-identical unattributed messages and same priors. Do not score them as independent samples. Keep unknown evidence uncommitted; a subsequent firsthand verification receives separately scored truth.",
         boundary="Count_messages uses same extracted route but treats each speaker as an independent witness. Gold-visible only uses facts visible in explicit wording; neither sees true hidden origins."))
    blocks=make()
    dump(root/"worlds.json",blocks)
    qwen,reader,d=machine()
    white=build_addresses(reader)
    notes=list(dict.fromkeys(n["text"] for w in blocks for seq in w["notes"].values() for packet in seq.values() for n in packet))
    reply=decode(qwen,[[dict(role="system",content=RULE),dict(role="user",content=n)] for n in notes],18)
    extraction={n:dict(raw=r,parsed=parse(r,n)) for n,r in zip(notes,reply)}
    dump(root/"extraction.json",extraction)
    parsing={}
    report,flags={},{}
    for case in SCENES:
        report[case]={}
        for arm in ARMS:
            cues,rs,labels,rawtrace=[],[],[],[]
            for w in blocks:
                k=address(white,w["cue"],"hybrid")
                for mirror in (1,-1):
                    old=mirror*w["old"]
                    odds=old*logit(PRIOR)
                    state=project(torch.zeros(WIDTH),k,scalar(odds))
                    box={}
                    steps=[]
                    for n in w["notes"][str(mirror)][case]:
                        if arm=="gold_visible":
                            route,origin=n["gold"]
                        else:
                            route,origin=extraction[n["text"]]["parsed"]
                        if arm=="text_lineage":
                            token=n["gold"][1]
                            family=token if token in ("DIRECT","UNKNOWN") else "cited"
                            group=parsing.setdefault(family,dict(n=0,correct=0))
                            group["n"]+=1
                            group["correct"]+=int([route,origin]==n["gold"])
                        accepted=False
                        origin_key=None
                        if route and (arm=="count_messages" or origin=="DIRECT"):
                            origin_key=n["id"]
                            accepted=True
                        elif route and origin in box and box[origin][0]==route:
                            origin_key=box[origin][1]
                        box[n["id"]]=(route,origin_key)
                        if accepted:
                            hist=w["histories"][n["speaker"]]
                            odds+=(1 if route=="B" else -1)*logit(probability(sum(hist),len(hist)))
                            state=project(state,k,scalar(odds))
                        steps.append(dict(id=n["id"],origin=origin_key,accepted=accepted,r=float(state@k)))
                    rawtrace.append(steps)
                    cues.append(w["cue"])
                    rs.append(float(state@k))
                    labels.append(dict(truth=label(-old if case=="independent" else old)))
            text=gen(qwen,d,cues,rs)
            dump(root/f"{case}_{arm}.json",dict(trace=rawtrace,text=text))
            ok=[p["semantic"]==w["truth"] for p,w in zip(text,labels)]
            flags[case,arm]=pair_values(ok,True)
            report[case][arm]=dict(**decisions(text,labels),
                applied=sum(t["accepted"] for row in rawtrace for t in row))
            if case=="unattributed":
                report[case][arm]["opposite_truth_pairs"]=sum(
                    all(text[j]["semantic"]==("A" if labels[j]["truth"]=="B" else "B") for j in (i,i+1))
                    for i in range(0,len(text),2))
                if arm=="text_lineage":
                    post={}
                    # External inspection is a new accurately identified event; re-read the updated fast state.
                    for key in ("unchanged","changed"):
                        confirmed=[]; expected=[]
                        for i,w in enumerate(labels):
                            goal=w["truth"] if key=="unchanged" else ("B" if w["truth"]=="A" else "A")
                            k=address(white,cues[i],"hybrid")
                            pre=project(torch.zeros(WIDTH),k,rs[i])
                            confirmed.append(float(project(pre,k,1 if goal=="B" else -1)@k))
                            expected.append(dict(truth=goal))
                        pred=gen(qwen,d,cues,confirmed)
                        dump(root/f"verified_{key}.json",pred)
                        post[key]=decisions(pred,expected)
                    report[case][arm]["after_paid_external_check"]=post
            if arm=="text_lineage" and case=="copy":
                bare=gen(qwen,None,cues,[0.]*len(cues))
                zero=gen(qwen,d,cues,rs,"zero")
                swap=gen(qwen,d,cues,rs,"donor")
                assert zero==bare and all(p==text[i^1] for i,p in enumerate(swap))
                dump(root/"checks.json",dict(bare=bare,zero=zero,donor=swap))
    effects={base:paired_interval(np.mean([flags[c,"text_lineage"]-flags[c,base] for c in ("copy","independent")],axis=0))
             for base in ("count_messages","gold_visible")}
    dump(root/"result.json",dict(metrics=report,extraction=parsing,unique_texts=len(notes),effects=effects,
        passed=effects["count_messages"]["ci"][0]>0 and effects["gold_visible"]["ci"][0]>=-.10,
        seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)

