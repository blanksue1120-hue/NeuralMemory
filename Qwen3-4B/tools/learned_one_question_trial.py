"""Locked transfer test for a small question selector learned from earlier verified outcomes."""
import argparse
import os
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from safetensors.torch import save_file, load_file
from one_question_trial import (GAPS, QUESTIONS, build, dump, fixed_actions, inputs, menu, metadata,
        paired_interval, score_decisions, summarize, torch)
from question_gap_trial import diagnose
from source_evidence_trial import GEOMETRY, WIDTH, build_addresses, decisions, digest, gen, machine, project, read
from source_anchor_trial import address
from retention_curve_trial import RUNS

SEEDS=(48311,48337,48353,48371)
PARENTS=("one-question-01","question-gap-01")
BANKS={
 "plain":{
  "route":("我独自完成巡查，把能通行那条道的字母写在单子的第二页。你只收到第一页。",
           "我从通路走到了集合点。我用手在牌旁边打的勾，你从这段录音里看不见。",
           "这是我自己的现场结论，我走的那头是通的；传给你的那段文字把路名截掉了。",
           "昨晚我一人步行穿过岔口。终点的戳还在我手里，方向在我随身那张地图上。"),
  "source":("新口信上的路线写得很清楚，应走 {claim}。消息上没有记是谁去的。",
            "请把 {claim} 记在通路那栏。来历是另一回事，这句话里没交代。",
            "我现在报的是 {claim}，这字母我肯定没有念错。",
            "传给队里的文字只有‘{claim} 路开放’这一句。")},
 "distractors":{
  "route":("表上印着‘A / B’，是固定表头。我刚在现场走通了一边，选中的那格没有传过来。",
           "A 和 B 两块牌都是真牌。我自己走到了终点，我指给同伴看的才是能走的那条。",
           "岔口的牌子一个 A、一个 B。我本人做了实地测试，结论写在没拍进照片的那一栏。",
           "旧档既提过 B 也提过 A。我刚自己穿过通路，只顾着报平安，漏报了路名。"),
  "source":("表头列 A / B，新消息里实际填的是 {claim}。这份结果从谁那儿得来，记录上没落字。",
            "我认得 A 和 B 两块牌，报给你的结论明确是 {claim}。先别把我认得字当作我去过现场。",
            "原栏里 A、B 的笔迹都看得见。真正要转交给你的一句是走 {claim}，事情经过在另一页。",
            "有人刚才把 A 和 B 听反了，我再说一遍：这份消息主张 {claim}。来龙去脉我尚未说。")}}


def previous():
    samples=[]; hashes={}
    for name in PARENTS:
        folder=RUNS/name
        data={s:read(folder/(s+".json")) for s in ("public","evaluation_only","final_route","final_source")}
        hashes[name]={s:digest(folder/(s+".json")) for s in data}
        for i,(w,h) in enumerate(zip(data["public"],data["evaluation_only"],strict=True)):
            rewards={k:sum(x["route"]==y["truth"] for x,y in zip(data["final_"+k][i],h["twins"]))/2 for k in GAPS}
            samples.append(dict(note=w["note"],utility_route=rewards["route"],utility_source=rewards["source"],
                                template=f"{name}/{h['gap']}/{h['style']}"))
    return samples,hashes


@torch.no_grad()
def features(qwen,notes):
    unique=list(dict.fromkeys(notes))
    out={}
    for i in range(0,len(unique),16):
        batch=unique[i:i+16]
        msgs=[[dict(role="user",content="阅读以下新报告，准备用一次追问帮助队友做决定。\n"+n)] for n in batch]
        tok=inputs(qwen,msgs)
        h=qwen.model.model(**tok,use_cache=False,output_hidden_states=True).hidden_states[18][:,-1].float().cpu().double()
        h=torch.nn.functional.normalize(h,dim=1)
        out.update(dict(zip(batch,h)))
    return out


def train(samples,feature):
    x=torch.stack([feature[s["note"]] for s in samples])
    delta=torch.tensor([s["utility_route"]-s["utility_source"] for s in samples],dtype=torch.float64)
    center=x.mean(0)
    x=x-center
    gram=x@x.T
    penalty=.25*float(gram.diag().mean())
    reg=gram+penalty*torch.eye(len(x),dtype=x.dtype)
    def fit(y):
        bias=y.mean()
        return x.T@torch.linalg.solve(reg,y-bias),bias
    # Shuffle whole template groups, keeping within-family repetitions together.
    groups=list(dict.fromkeys(s["template"] for s in samples))
    grouped=[np.array([i for i,s in enumerate(samples) if s["template"]==g]) for g in groups]
    perm=np.random.default_rng(48049).permutation(len(grouped))
    shuffled=delta.clone()
    for i,ix in enumerate(grouped):
        shuffled[ix]=delta[grouped[perm[i]]]
    normal,bias=fit(delta)
    null,nullbias=fit(shuffled)
    return dict(center=center,weight=normal,bias=bias,shuffled_weight=null,shuffled_bias=nullbias),penalty


def earned(weights,h,perm=False):
    key="shuffled_" if perm else ""
    score=float((h-weights["center"])@weights[key+"weight"]+weights[key+"bias"])
    return score,"route" if score>0 else "source"


def letter_rule(note):
    found=set(re.findall(r"[AB]",note))
    return "source" if len(found)==1 else "route"


def shape_data():
    public=[]; hidden=[]
    for bank,forms in BANKS.items():
        p,h=build(forms,SEEDS,"VQ",8)
        public.extend([dict(x,bank=bank) for x in p])
        hidden.extend([dict(x,bank=bank) for x in h])
    return public,hidden


def live(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    samples,hashes=previous()
    dump(root/"protocol.json",dict(metadata=metadata(),geometry=digest(GEOMETRY),seeds=SEEDS,parents=hashes,
         training="256 public histories, 32 old template groups across trials 26 and 28. Target is realized difference between final route accuracy after the two questions in earlier verified branches, no gap label in regression. No tuning on holdout. Ridge centered L2-normalized frozen layer-18 last-prompt vectors. lambda=.25*mean training Gram diagonal, 2560 linear weights + bias and stored centering vector.",
         holdout="32 fresh locations, both gaps and opposite-truth twins. Run two wording banks on the SAME cases, separately scored. Second bank explicitly includes both A and B in every note regardless of gap. Report both banks; intervals conditional on four new template pairs per bank. No test ID, style or payout in selector. No online access to alternative answer.",
         primary="trained final accuracy vs expected random and both fixed policies positive paired 95% lower bounds separately in each bank; compare unfitted letter heuristic and labels shuffled by historical template (single fixed negative control). Menu and internal four-probe baseline evaluated identically.",
         memory="Only the final action actually stated by Qwen after its selected single clarification is written into 32 float32 numbers. Cold query sees only opaque cue and that state. This separately tests inheritance of a decision, not preservation of all evidence. Repeat no-question baseline, zero, donor and live/cold equality.",
         templates=BANKS))
    public,hidden=shape_data()
    dump(root/"public.json",public)
    dump(root/"training_examples.json",samples)
    qwen,reader,d=machine()
    # No test features contribute to fitted normalization, labels or ridge penalty.
    weights,penalty=train(samples,features(qwen,[s["note"] for s in samples]))
    save_file(weights,root/"selector.safetensors")
    test_features=features(qwen,[w["note"] for w in public])
    decisions_before=[]
    probe,diag=diagnose(qwen,public)
    menus=menu(qwen,public)
    for w,k,m,pr in zip(public,diag,menus,probe):
        x=test_features[w["note"]]
        value,pick=earned(weights,x)
        svalue,shuffle=earned(weights,x,True)
        decisions_before.append(dict(learned=pick,score=value,shuffled=shuffle,null_score=svalue,
            rule=letter_rule(w["note"]),diagnostic=k,probe=pr,menu=m["kind"],
            question=QUESTIONS[pick]))
    dump(root/"committed.json",decisions_before)
    dump(root/"evaluation_only.json",hidden)
    checkpoint=root/"checkpoint"
    checkpoint.mkdir()
    cues_flat=[w["cue"] for w in public for _ in range(2)]
    dump(checkpoint/"queries.json",cues_flat)
    white=build_addresses(reader)
    tensors={}
    result={}
    for bank in BANKS:
        indices=[i for i,w in enumerate(public) if w["bank"]==bank]
        p=[public[i] for i in indices]; h=[hidden[i] for i in indices]
        fixed={k:score_decisions(qwen,p,h,fixed_actions(len(p),k)) for k in ("route","source","none")}
        kinds={arm:[decisions_before[i][arm] for i in indices] for arm in ("learned","shuffled","rule","diagnostic","menu")}
        kinds.update(oracle=[s["gap"] for s in h],coin=[GAPS[w["coin"]] for w in p])
        arms=dict(fixed)
        for arm,seq in kinds.items():
            arms[arm]=[fixed[k][j] for j,k in enumerate(seq)]
        for arm,rows in arms.items():
            dump(root/f"{bank}_{arm}.json",rows)
        counts,effects=summarize(arms,h,"learned")
        qscore={a:{g:sum(k==g and s["gap"]==g for k,s in zip(ks,h)) for g in GAPS} for a,ks in kinds.items()}
        result[bank]=dict(metrics=counts,effects=effects,questions=qscore,
                          passed=all(effects[k]["accuracy"]["ci"][0]>0 for k in ("random_expected","route","source")))
        for arm in ("learned","none"):
            states=[]
            for w,row in zip(p,arms[arm]):
                k=address(white,w["cue"],"hybrid")
                for pred in row:
                    action=pred["route"]
                    signed=1. if action=="B" else -1. if action=="A" else 0.
                    states.append(project(torch.zeros(WIDTH),k,signed))
            tensors[bank+"_"+arm]=torch.stack(states)
    save_file(tensors,checkpoint/"decisions.safetensors")
    dump(checkpoint/"manifest.json",dict(geometry=digest(GEOMETRY), model_files=digest(RUNS.parents[1]/"models/Qwen3-4B/SHA256SUMS.txt"),
        heads=digest(RUNS/"correspondence-02/read_heads.safetensors"),directions=digest(RUNS/"correspondence-02/directions_15011.safetensors"),
        files={n:digest(checkpoint/n) for n in ("decisions.safetensors","queries.json")}))
    replay_outputs(qwen,reader,d,cues_flat,tensors,root/"live",False)
    dump(root/"result_live.json",dict(banks=result,penalty=penalty,seconds=perf_counter()-start,
         pid=os.getpid(),peak_gib=torch.cuda.max_memory_allocated()/2**30))


def replay_outputs(qwen,reader,d,flat,tensors,out,controls):
    out.mkdir(exist_ok=False)
    white=build_addresses(reader)
    for n,(bank,_) in enumerate(BANKS.items()):
        size=len(flat)//len(BANKS)
        cues=flat[n*size:(n+1)*size]
        for arm in ("learned","none"):
            name=bank+"_"+arm
            states=tensors[name]
            rs=[float(s@address(white,c,"hybrid")) for s,c in zip(states,cues,strict=True)]
            pred=gen(qwen,d,cues,rs)
            dump(out/(name+".json"),dict(r=rs,text=pred))
            if controls and arm=="learned":
                bare=gen(qwen,None,cues,[0.]*len(cues))
                zero=gen(qwen,d,cues,rs,"zero")
                donor=gen(qwen,d,cues,rs,"donor")
                assert bare==zero and all(v==pred[i^1] for i,v in enumerate(donor))
                dump(out/(bank+"_checks.json"),dict(bare=bare,zero=zero,donor=donor))


def restore(checkpoint,out):
    start=perf_counter()
    m=read(checkpoint/"manifest.json")
    assert all(digest(checkpoint/n)==v for n,v in m["files"].items())
    assert m["geometry"]==digest(GEOMETRY)
    assert m["heads"]==digest(RUNS/"correspondence-02/read_heads.safetensors")
    assert m["directions"]==digest(RUNS/"correspondence-02/directions_15011.safetensors")
    assert m["model_files"]==digest(RUNS.parents[1]/"models/Qwen3-4B/SHA256SUMS.txt")
    qwen,reader,d=machine()
    # A safetensors view may have 8-byte rather than allocator alignment.
    # Match the live stacked tensors so CPU FP32 dot products use the same reduction path.
    mapped=load_file(checkpoint/"decisions.safetensors")
    aligned={name:value.clone() for name,value in mapped.items()}
    assert all(torch.equal(aligned[name],value) for name,value in mapped.items())
    replay_outputs(qwen,reader,d,read(checkpoint/"queries.json"),aligned,out,True)
    dump(out/"execution.json",dict(pid=os.getpid(),seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


def score(root):
    result=read(root/"result_live.json")
    cold=read(root/"cold/execution.json")
    assert result["pid"]!=cold["pid"]
    hidden=read(root/"evaluation_only.json")
    count=0
    for bank in BANKS:
        gold=[t["truth"] for h in hidden if h["bank"]==bank for t in h["twins"]]
        cold_stats={}
        for arm in ("learned","none"):
            n=bank+"_"+arm+".json"
            assert (root/"live"/n).read_bytes()==(root/"cold"/n).read_bytes()
            pred=read(root/"cold"/n)["text"]
            original=[p["route"] for row in read(root/f"{bank}_{arm}.json") for p in row]
            cold_stats[arm]=dict(**decisions(pred,[dict(truth=v) for v in gold]),
                same_as_written=sum(x["semantic"]==y for x,y in zip(pred,original)))
            count+=len(pred)
        result["banks"][bank]["cold"]=cold_stats
    dump(root/"result.json",dict(**result,cold_execution=cold,exact_restored_texts=count))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="phase",required=True)
    for mode in ("live","score"):
        sub.add_parser(mode).add_argument("root",type=Path)
    cold=sub.add_parser("restore")
    cold.add_argument("checkpoint",type=Path);cold.add_argument("out",type=Path)
    a=p.parse_args()
    if a.phase=="live":
        live(a.root)
    elif a.phase=="restore":
        restore(a.checkpoint,a.out)
    else:
        score(a.root)

