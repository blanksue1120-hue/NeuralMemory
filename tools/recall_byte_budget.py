"""Same maximum byte allowance for full-text and compressed neural episode stores."""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from safetensors.torch import load_file
from memory_trial import read,dump,digest
from one_question_trial import init_model,torch
from record_activation_trial import norm
from record_codec_trial import unpack
from unindexed_recall_trial import UNKNOWN,choose,common_read
from scoped_revision_trial import BASE

BUDGETS=(144*1024,576*1024,2304*1024)
PAYLOAD=56*(2560+2)


def card_cost(card):
    return len(json.dumps(card,ensure_ascii=False,separators=(",",":")).encode())


def retained(ids,costs,budget):
    keep=[];used=0
    for s in sorted(ids,reverse=True):
        if costs[s]+used>budget:break
        used+=costs[s];keep.append(s)
    return keep,used


def run(root):
    root.mkdir(parents=True,exist_ok=False);start=perf_counter()
    dump(root/"protocol.json",dict(base_sha=digest(BASE/"ranking.json"),budgets=BUDGETS,
        design="Post-hoc capacity sensitivity on the 16-record workload of 41. Equal maximum bytes, public card per stored episode, 8-byte local handle, plus actual UTF-8 body or 143472-byte int8 tensor. Shared runtime, container headers and transient caches excluded. Same FIFO retention, same lookup method and fixed thresholds; individual pair scores are independent of the candidate set, restrict stored rankings to eligible retained cards before recomputing both thresholds and top choice. No persistent key or identity survives eviction. Fixed public descriptors; no use of a scoring label to retain an entry.",
        endpoints="Number of retained episodes, bytes, existing both-name accuracy, unknown/ambiguous rejection for three classes. Keep all original errors and costs. Native generation from the corresponding selected original text or layer-6 neural record. No independent holdout; comparative resource diagnostic."))
    cards=read(BASE/"cards.json");text=read(BASE/"text_store.json")
    tasks=read(BASE/"questions.json");views=read(BASE/"views.json");ranks=read(BASE/"ranking.json");settings=read(BASE/"settings.json")["matched"]
    costs={"int8":[PAYLOAD+8+card_cost(c) for c in cards],
           "text":[len(t.encode())+8+card_cost(c) for c,t in zip(cards,text,strict=True)]}
    details={};by_cost={}
    for budget in BUDGETS:
        for arm,bytes_ in costs.items():
            key=str(budget)+"/"+arm
            used={v:retained(slots,bytes_,budget) for v,slots in views.items() if v.endswith("-16")}
            by_cost[key]={v:dict(count=len(ids),bytes=n,slots=ids) for v,(ids,n) in used.items()}
            details[key]=[dict(index=i,pick=choose([p for p in ranks[i]["matched"] if p[0] in used[q["view"]][0]],*settings))
                          for i,q in enumerate(tasks) if q["view"] in used]
    dump(root/"capacity.json",by_cost);dump(root/"commit.json",details)
    qwen=init_model();memory=unpack(load_file(BASE/"episodes.safetensors"),8)
    req=[(z["pick"],f) for lst in details.values() for z in lst for f in (0,1)]
    decoded=dict(int8=common_read(qwen,memory,req),text=common_read(qwen,None,req,text))
    truth=read(BASE/"scoring_only.json")
    report={};raw={}
    for key,lst in details.items():
        table=decoded[key.split("/")[1]];scores={};outs=[]
        for z in lst:
            s=z["pick"];g=truth["gold"][z["index"]];gold=g["slot"]
            out=[table[s,f] for f in (0,1)] if s is not None else [UNKNOWN]*2;outs.append(out)
            expect=truth["values"][gold] if gold is not None else [UNKNOWN]*2
            c=scores.setdefault(g["kind"],Counter());c["n"]+=1;c["both"]+=int(list(map(norm,out))==expect);c["address"]+=int(s==gold)
        report[key]=scores;raw[key]=outs
    dump(root/"native.json",raw);dump(root/"result.json",report)
    dump(root/"runtime.json",dict(seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    run(p.parse_args().root)
