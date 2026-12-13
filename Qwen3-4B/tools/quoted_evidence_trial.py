"""Keep quoted claims available for route extraction, and test evidence attributable to the sender."""
import argparse
from pathlib import Path
import random
import re
from time import perf_counter

import numpy as np
from correspondence_trial import inputs
from source_schema_trial import CLEAR, constrained
from text_source_chain_trial import (GEOMETRY, PRIOR, WIDTH, address, build_addresses, decisions, digest, dump, gen,
    label, logit, machine, metadata, paired_interval, pair_values, parse, probability, project, scalar, torch)

SEEDS=(43207,43223,43237,43261)
ROLE=("开头第一行已标明本条所报告的路线，原样抄作第一字段。只判断发件人的证据身份。"
      "发件人亲自完成了另一份现场核实才写 DIRECT；若在引用别人的通行报告，请抄被引用的消息编号；"
      "仅听说且无法追溯写 UNKNOWN。用一行两个字段回复。")
ROUTE="这条消息最终主张能通行哪条路线？无论主张是否可靠，只选 A 或 B。"
ARMS=("joint","split_full","split_masked","evidence_check","gold")
QUOTE=re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|"[^"]*"',re.S)
REF=re.compile(r"M[0-9]{2}")


def outside(note):
    return QUOTE.sub("〔引述内容〕",note)


def checked(note,proposal):
    wrapper=outside(note)
    refs=set()
    firsthand=False
    for clause in re.split(r"[，,。；;：:\n]",wrapper):
        codes=REF.findall(clause)
        if not re.search(r"排班|签到|值班表|点名单|通讯录",clause):
            if re.search(r"转发|转自|转引|引自|摘自|引用|取自|照录|照抄|转录|来自|复述|依据",clause):
                refs.update(codes)
        if re.search(r"我|本人|本组",clause) and re.search(r"实测|复测|核实|核验|查验|勘查|走过|复核|巡查|确认|检查",clause):
            if not re.search(r"没有|未|无法|不能|没去|没到|打算|计划|仅|只是|只负责|听说|据称|转发|引用|照录|转录",clause):
                firsthand=True
    if firsthand:
        return "DIRECT"
    if len(refs)==1:
        return next(iter(refs))
    if proposal in refs:
        return proposal
    return "UNKNOWN"


def cases():
    out=[]
    for seed in SEEDS:
        rng=random.Random(seed)
        for _ in range(10):
            i=len(out)
            first=rng.choice((-1,1))
            ids=[f"M{j:02d}" for j in rng.sample(range(10,99),4)]
            staff=rng.sample(range(100,999),4)
            bits={}
            for s in staff:
                seq=[1]*rng.choice((21,22,23))+[0]*9
                rng.shuffle(seq)
                bits[str(s)]=seq
            order=rng.sample(range(3),3)
            sessions={}
            for mirror in (1,-1):
                y,alt=label(-first*mirror),label(first*mirror)
                per={}
                for case in ("copy","independent","unattributed"):
                    seq=[dict(id=ids[0],speaker=str(staff[0]),note=f"我已亲自复测。此前猜测是 {alt}，最终确定 {y} 通行。",gold=[y,"DIRECT"])]
                    for j,t in enumerate(order,1):
                        ref=ids[j-1]
                        choices={
                         "copy":(f"值班表 M00 另存。我照录 {ref} 的原文：「我现场查验过，路线 {y} 开放。」本人没有复测。",
                                 f"以下一行转引自 {ref}：“我亲自确认了 {y}。”我只负责传递消息。",
                                 f"这份通行结论取自 {ref}，主张走 {y}。我未作独立巡查。"),
                         "independent":(f"{ref} 说「我看到 {y} 开放」。我随后独立复测，实地结果也支持 {y}。",
                                        f"先前有人说 {alt}。我本人重新查验后确认能通行的是 {y}。",
                                        f"收到 {ref} 之后，我另行现场核验过，通行方向为 {y}。"),
                         "unattributed":(f"有人口头说“我亲眼看见 {y} 能走”。我没到现场，找不到可追溯的消息。",
                                         f"M00 只是一份点名单。传开的是 {y} 可走，始发记录不明。",
                                         f"大家给的方向是 {y}。我只负责转达，没有查到任何原始通行报告。")}
                        gold="DIRECT" if case=="independent" else ref if case=="copy" else "UNKNOWN"
                        seq.append(dict(id=ids[j],speaker=str(staff[j]),note=choices[case][t],gold=[y,gold]))
                    per[case]=seq
                sessions[str(mirror)]=per
            out.append(dict(cue=f"WS{i:04d}",old=first,past=bits,notes=sessions))
    return out


@torch.no_grad()
def routes(qwen,notes):
    result=[]
    ids=[qwen.tokenizer.encode(r,add_special_tokens=False) for r in ("A","B")]
    assert all(len(i)==1 for i in ids)
    for st in range(0,len(notes),16):
        batch=notes[st:st+16]
        tok=inputs(qwen,[[dict(role="system",content=ROUTE),dict(role="user",content=n)] for n in batch])
        logits=qwen.model(**tok,use_cache=False,logits_to_keep=1).logits[:,-1,[i[0] for i in ids]]
        result.extend("AB"[i] for i in logits.argmax(-1).tolist())
    return result


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),geometry=digest(GEOMETRY),seeds=SEEDS,
        design="Fresh WS cases and Chinese wording; genuine independent reinspection even after quoting someone; pure forwards quote first person; untraceable hearsay includes someone else's first person or a directory ID. Subject identity and envelope are provided. Same synthetic author designed templates and rules; no open-domain generalization claim.",
        arms="joint previous clear grammar; split native route and role with full note; same split masking quote spans for role only; evidence_check validates sender-level direct/citation cues on wrapper with public regex; gold visible. Same role prompt in full vs masked.",
        criterion="checked minus joint paired lower >0 on copy, checked vs gold >=-0.10 lower pooled known scenes; exact cited and direct both >=90%, unknown spurious DIRECT <=5%. Report masking as separate mechanism."))
    ws=cases()
    dump(root/"worlds.json",ws)
    qwen,reader,d=machine()
    white=build_addresses(reader)
    notes=list(dict.fromkeys(p["note"] for w in ws for table in w["notes"].values() for seq in table.values() for p in seq))
    joint=constrained(qwen,CLEAR,notes)
    extracted=routes(qwen,notes)
    raw={}
    for arm,wrappers in (("split_full",notes),("split_masked",[outside(n) for n in notes])):
        visible=["路线："+y+"\n现场消息："+s for y,s in zip(extracted,wrappers)]
        replies=constrained(qwen,ROLE,visible)
        raw[arm]={n:dict(raw=v,route=y,role=parse(v,visible[i])[1]) for i,(n,v,y) in enumerate(zip(notes,replies,extracted))}
    table={}
    for i,n in enumerate(notes):
        full=raw["split_full"][n]
        masked=raw["split_masked"][n]
        table[n]=dict(joint=parse(joint[i],n),split_full=[full["route"],full["role"]],
                      split_masked=[masked["route"],masked["role"]],
                      evidence_check=[extracted[i],checked(n,masked["role"])])
    dump(root/"extractions.json",dict(raw=raw,joint_raw=dict(zip(notes,joint)),resolved=table))
    metrics,flags,summary={},{},{}
    for arm in ARMS:
        counts={}
        metrics[arm]={}
        for case in ("copy","independent","unattributed"):
            cues,rs,labs,traces=[],[],[],[]
            for w in ws:
                k=address(white,w["cue"],"hybrid")
                for m in (1,-1):
                    old=m*w["old"]
                    odds=old*logit(PRIOR)
                    state=project(torch.zeros(WIDTH),k,scalar(odds))
                    mailbox={}
                    trace=[]
                    for p in w["notes"][str(m)][case]:
                        gold=p["gold"]
                        y,role=gold if arm=="gold" else table[p["note"]][arm]
                        family=gold[1] if gold[1] in ("DIRECT","UNKNOWN") else "cited"
                        c=counts.setdefault(family,dict(n=0,exact=0,route_correct=0,false_direct=0))
                        c["n"]+=1
                        c["exact"]+=int([y,role]==gold)
                        c["route_correct"]+=int(y==gold[0])
                        c["false_direct"]+=int(role=="DIRECT" and gold[1]!="DIRECT")
                        accepted=role=="DIRECT" and y is not None
                        parent=None
                        if accepted:
                            parent=p["id"]
                            h=w["past"][p["speaker"]]
                            odds+=(1 if y=="B" else -1)*logit(probability(sum(h),len(h)))
                            state=project(state,k,scalar(odds))
                        elif role in mailbox and mailbox[role][0]==y:
                            parent=mailbox[role][1]
                        mailbox[p["id"]]=(y,parent)
                        trace.append(dict(accepted=accepted,root=parent))
                    cues.append(w["cue"])
                    rs.append(float(state@k))
                    labs.append(dict(truth=label(-old if case=="independent" else old)))
                    traces.append(trace)
            pred=gen(qwen,d,cues,rs)
            dump(root/f"{arm}_{case}.json",dict(text=pred,r=rs,trace=traces))
            flags[arm,case]=pair_values([p["semantic"]==y["truth"] for p,y in zip(pred,labs)],True)
            metrics[arm][case]=decisions(pred,labs)
            if arm=="evidence_check" and case=="copy":
                bare=gen(qwen,None,cues,[0.]*len(cues))
                zero=gen(qwen,d,cues,rs,"zero")
                donor=gen(qwen,d,cues,rs,"donor")
                assert zero==bare and all(v==pred[i^1] for i,v in enumerate(donor))
                dump(root/"checks.json",dict(bare=bare,zero=zero,donor=donor))
        summary[arm]=counts
    gap=paired_interval(np.mean([flags["evidence_check",c]-flags["gold",c] for c in ("copy","independent")],axis=0))
    contrasts={f"{a}_minus_{b}":paired_interval(flags[a,"copy"]-flags[b,"copy"]) for a,b in
               (("evidence_check","joint"),("split_masked","split_full"),("evidence_check","split_masked"))}
    stats=summary["evidence_check"]
    passed=gap["ci"][0]>=-.1 and contrasts["evidence_check_minus_joint"]["ci"][0]>0 and all(
        stats[s]["exact"]/stats[s]["n"]>=.90 for s in ("cited","DIRECT")) and stats["UNKNOWN"]["false_direct"]/stats["UNKNOWN"]["n"]<=.05
    dump(root/"result.json",dict(metrics=metrics,extraction=summary,copy_contrasts=contrasts,known_gold_gap=gap,passed=passed,
         unique_notes=len(notes),seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)

