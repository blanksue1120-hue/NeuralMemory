"""Factor the extraction instruction and a finite output grammar on fresh Chinese provenance notes."""
import argparse
from pathlib import Path
import random
import re
from time import perf_counter

import numpy as np
from correspondence_trial import inputs
from text_source_chain_trial import (RULE, GEOMETRY, PRIOR, WIDTH, address, build_addresses, decode, decisions,
    digest, dump, gen, label, logit, machine, metadata, paired_interval, pair_values, parse, probability,
    project, scalar, torch)

SEEDS=(42101,42139,42157,42169)
CLEAR=("把这条现场消息转换成一条记录。只写一行，恰好两个字段，以一个空格分开。"
       "字段一写这条消息最后主张的通路字母（A或B）。字段二只写一种证据标识："
       "发信人自己独立实测写 DIRECT；明确转发有编号的报告写被转发的编号；来源不能确定写 UNKNOWN。"
       "只提到一份排班或签到单不算引用它的路线证据。即使看过别人报告，发信人后来自己实测仍算 DIRECT。"
       "从本条消息取实际内容，不列候选、不重复、不解释。")
MODES=("legacy_free","legacy_grammar","clear_free","clear_grammar")


@torch.no_grad()
def constrained(qwen,rule,notes):
    outputs=[]
    eos=qwen.tokenizer.eos_token_id
    if not isinstance(eos,int):
        raise RuntimeError("Expected one tokenizer EOS for finite grammar")
    for start in range(0,len(notes),16):
        batch=notes[start:start+16]
        msgs=[[dict(role="system",content=rule),dict(role="user",content=n)] for n in batch]
        tok=inputs(qwen,msgs)
        length=tok.input_ids.shape[1]
        tries=[]
        for note in batch:
            trie={}
            refs=sorted(set(re.findall(r"\bM[0-9]{2}\b",note,re.ASCII)))
            for y in "AB":
                for provenance in ("DIRECT","UNKNOWN",*refs):
                    seq=qwen.tokenizer.encode(y+" "+provenance,add_special_tokens=False)+[eos]
                    for j,token in enumerate(seq):
                        trie.setdefault(tuple(seq[:j]),set()).add(token)
            tries.append(trie)
        def allowed(index,ids):
            tail=tuple(ids[length:].tolist())
            if eos in tail:
                return [eos]
            return sorted(tries[index][tail])
        seq=qwen.model.generate(**tok,use_cache=True,do_sample=False,max_new_tokens=18,prefix_allowed_tokens_fn=allowed,
                                top_k=50,temperature=1.,top_p=1.)
        outputs.extend(x.strip() for x in qwen.tokenizer.batch_decode(seq[:,length:],skip_special_tokens=True))
    return outputs


def samples():
    worlds=[]
    for seed in SEEDS:
        rng=random.Random(seed)
        for _ in range(10):
            i=len(worlds)
            ids=[f"M{n:02d}" for n in rng.sample(range(10,99),4)]
            who=[f"w{n}" for n in rng.sample(range(100,999),4)]
            past={}
            for s in who:
                bits=[1]*rng.choice((21,22,23))+[0]*9
                rng.shuffle(bits)
                past[s]=bits
            first=rng.choice((-1,1))
            variants=rng.sample(range(3),3)
            doc={}
            for mirror in (1,-1):
                y=label(-first*mirror)
                other=label(first*mirror)
                base=f"之前有人猜能走 {other}。我刚在现场查清，实际能通行的是 {y}。"
                per={}
                for case in ("copy","independent","unattributed"):
                    sequence=[dict(id=ids[0],speaker=who[0],note=base,gold=[y,"DIRECT"])]
                    for j in range(1,4):
                        par=ids[j-1]
                        decoy="M00"
                        variant=variants[j-1]
                        texts={
                            "copy":(f"我照抄 {par} 的通行结论：{y}。自己没有复查。",
                                    f"{decoy} 是排班清单。我转发的是 {par} 的现场结论：可以走 {y}。",
                                    f"以下引自 {par}：“我独立现场确认 {y} 通行。”以上引文是对方的话。"),
                            "independent":(f"我听过 {par} 的说法，随后我也独立到场，实测可以从 {y} 通过。",
                                           f"早先的猜测是 {other}，我另外亲自查过，实测通路为 {y}。",
                                           f"我自己的现场复核已经结束：可通行方向是 {y}。结论来自我这次检查。"),
                            "unattributed":(f"传言称可走 {y}，是谁先说的已经无法追溯。",
                                            f"{decoy} 只是签到单。我仅听说此处能走 {y}，没有找到通行报告。",
                                            f"大家口头给的方向是 {y}。没有消息编号，我也没去现场。")}
                        role={"copy":par,"independent":"DIRECT","unattributed":"UNKNOWN"}[case]
                        sequence.append(dict(id=ids[j],speaker=who[j],note=texts[case][variant],gold=[y,role]))
                    per[case]=sequence
                doc[str(mirror)]=per
            worlds.append(dict(cue=f"WX{i:04d}",old=first,past=past,notes=doc))
    return worlds


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),geometry=digest(GEOMETRY),test=SEEDS,
        design="Fresh WX worlds and phrasings, including negation, cited reports in truly independent witnesses, two visible possible IDs, a decoy schedule ID and quoted firsthand speech. 2x2: previous vs clarified instruction, native greedy vs token-prefix grammar with exactly route and ONE admissible origin field.",
        information="grammar permits A/B crossed with DIRECT/UNKNOWN and every Mxx occurring in the public note; no gold role, truth, parent map or world label included. All arms use the same downstream reference-validation policy and pretrained directions; preserve raw output.",
        gate="clear_grammar known cases pooled paired lower bound vs gold >=-0.10, positive improvement in independent case vs legacy_free lower bound >0, cited-role exact >=85%, unknown falsely admitted as new firsthand <=5%."),
        )
    worlds=samples()
    dump(root/"worlds.json",worlds)
    qwen,reader,d=machine()
    white=build_addresses(reader)
    notes=list(dict.fromkeys(p["note"] for w in worlds for group in w["notes"].values() for seq in group.values() for p in seq))
    results,metrics,counts,flags={}, {}, {}, {}
    for mode in MODES:
        rule=RULE if mode.startswith("legacy") else CLEAR
        if mode.endswith("free"):
            generated=decode(qwen,[[dict(role="system",content=rule),dict(role="user",content=n)] for n in notes],18)
        else:
            generated=constrained(qwen,rule,notes)
        results[mode]={n:dict(raw=v,fields=parse(v,n)) for n,v in zip(notes,generated)}
        dump(root/f"{mode}_parse.json",results[mode])
    for mode in (*MODES,"gold"):
        metrics[mode]={}
        groups={}
        for case in ("copy","independent","unattributed"):
            cues,rs,labs,traces=[],[],[],[]
            for w in worlds:
                k=address(white,w["cue"],"hybrid")
                for mirror in (1,-1):
                    old=mirror*w["old"]
                    odds=old*logit(PRIOR)
                    state=project(torch.zeros(WIDTH),k,scalar(odds))
                    memo={}
                    trace=[]
                    for p in w["notes"][str(mirror)][case]:
                        gold=p["gold"]
                        val,role=gold if mode=="gold" else results[mode][p["note"]]["fields"]
                        category=gold[1] if gold[1] in ("DIRECT","UNKNOWN") else "cited"
                        stats=groups.setdefault(category,dict(n=0,exact=0,invalid=0,false_direct=0))
                        stats["n"]+=1
                        stats["exact"]+=int([val,role]==gold)
                        stats["invalid"]+=int(val is None)
                        stats["false_direct"]+=int(role=="DIRECT" and gold[1]!="DIRECT" and val is not None)
                        origin=None
                        accepted=val is not None and role=="DIRECT"
                        if accepted:
                            origin=p["id"]
                            h=w["past"][p["speaker"]]
                            odds+=(1 if val=="B" else -1)*logit(probability(sum(h),len(h)))
                            state=project(state,k,scalar(odds))
                        elif val and role in memo and memo[role][0]==val:
                            origin=memo[role][1]
                        memo[p["id"]]=(val,origin)
                        trace.append(dict(root=origin,accepted=accepted))
                    traces.append(trace)
                    cues.append(w["cue"])
                    rs.append(float(state@k))
                    labs.append(dict(truth=label(-old if case=="independent" else old)))
            text=gen(qwen,d,cues,rs)
            dump(root/f"{mode}_{case}.json",dict(text=text,r=rs,trace=traces))
            metrics[mode][case]=decisions(text,labs)
            flags[mode,case]=pair_values([v["semantic"]==y["truth"] for v,y in zip(text,labs)],True)
            if mode=="clear_grammar" and case=="independent":
                bare=gen(qwen,None,cues,[0.]*len(cues))
                zero=gen(qwen,d,cues,rs,"zero")
                swap=gen(qwen,d,cues,rs,"donor")
                assert zero==bare and all(p==text[i^1] for i,p in enumerate(swap))
                dump(root/"checks.json",dict(bare=bare,zero=zero,donor=swap))
        counts[mode]=groups
    gap=paired_interval(np.mean([flags["clear_grammar",c]-flags["gold",c] for c in ("copy","independent")],axis=0))
    gain=paired_interval(flags["clear_grammar","independent"]-flags["legacy_free","independent"])
    g=counts["clear_grammar"]
    dump(root/"result.json",dict(metrics=metrics,extraction=counts,gold_gap=gap,independent_gain=gain,unique_notes=len(notes),
        passed=gap["ci"][0]>=-.10 and gain["ci"][0]>0 and g["cited"]["exact"]/g["cited"]["n"]>=.85 and g["UNKNOWN"]["false_direct"]/g["UNKNOWN"]["n"]<=.05,
        seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)

