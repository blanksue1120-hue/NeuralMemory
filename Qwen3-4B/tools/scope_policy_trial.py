"""Balanced duration supervision with or without auxiliary object and duration losses."""
import argparse
import random
from collections import Counter
from pathlib import Path
from time import perf_counter

from safetensors.torch import load_file, save_file
from autonomous_question_trial import (ACTIONS, SEEDS_FIT, ask_words, attached, blind_model, choose,
    decisions, init_model, loss_step, modules, tokens, torch)
from clarification_worlds import TEACH_Q, action, first, follow, identifier_q
from clarification_transfer_trial import PARENT
from memory_trial import digest, dump, read
from one_question_trial import metadata

TRAIN = [("腰封用纸","丘陵诗集","盆地诗集"),("灯箱色温","东岸花铺","西岸花铺"),
         ("鞋带配色","越野鞋","徒步鞋"),("杯盖样式","山泉杯","露营杯")]
TEST = [("背景配乐","星港短片","沙丘短片"),("页角图案","杏树手账","桦树手账"),
        ("吊牌纸张","旧城相册","灯塔相册"),("衬布颜色","石英展盒","玛瑙展盒")]
TRAIN_S = ["《{}》需要换{}，用{}。","麻烦把《{}》的{}改为{}。","《{}》这项的{}选{}就行。"]
TEST_S = ["排《{}》的时候，把{}定成{}吧。","关于《{}》，我给{}挑了{}。","《{}》送来校样了，{}我选{}。","跟你核一下，《{}》的{}换{}。"]
TRAIN_END = dict(once=["过了这份恢复旧版。","不动惯例，就办一份。","这一回临时用。"],
                 long=["今后一律换新。","从这回起做常规安排。","之后的每一份也用。"])
TEST_END = dict(once=["下回请切回原先那套。","这份交了就翻篇。","单为眼下这件破个例。","下一批别跟着动。"],
                long=["后面照着这份接着排。","请把平常用的那套也换掉。","下批起不用再切回去了。","以后没另说就照今天的来。"])
TEST_REPLY = dict(once=["只动眼前这批，惯例留着。","交完手上这份就换回去。"],
                  long=["往后拿它当常规做法。","从手里这份起每批照用。"],
                  unknown=["我做不了这个决定，先悬着吧。","这一点手头没有准信。"])
CANON = "这是给当前这一份破例，还是以后每次都要沿用？"
MODES=("flat","parts")
STEPS=72


def row(train,d,k,pos,rev,cat):
    rngbank=TRAIN if train else TEST
    field,t,u=rngbank[d]
    title=(t,u)[pos]
    titles=[u,t] if rev else [t,u]
    name=("邵星" if train else "梁芷")
    other=("黎北" if train else "黄沅")
    target=("我手边的那个" if train else "前些天咱们聊的那件") if cat=="target" else "《"+title+"》"
    stems=TRAIN_S if train else TEST_S
    value=("澄紫款" if train else "溪金款")
    note=stems[k%len(stems)].replace("《{}》","{}").format(target,field,value)
    ends=TRAIN_END if train else TEST_END
    period=cat if cat in ends else "long"
    if cat!="scope":note+=ends[period][k%len(ends[period])]
    return dict(id=f"{d}-{k}-{pos}-{int(rev)}-{cat}",owner=name,sender=other if cat=="denied" else name,
                agent="陆禾",grantfield=field,end=17,titles=titles,field=field,value=value,note=note),titles.index(title)


def material():
    pairs=[]
    for d in range(4):
        for k in range(4):
            for rev in (False,True):
                for cat in ("once","long","scope","target","denied"):
                    w,idx=row(False,d,k,(d+k)%2,rev,cat)
                    bs=[]
                    cases=([("once",idx),("long",idx),("unknown",idx)] if cat=="scope" else
                           [("long",0),("long",1),("long",None)] if cat=="target" else [(cat,idx)])
                    for period,subj in cases:
                        goal="H" if period in ("denied","unknown") or subj is None else action(subj,period)
                        bs.append(dict(index=subj,period=period,goal=goal,variant=(d+k)%2))
                    pairs.append((w,dict(block=4*d+k,rev=rev,category=cat,branches=bs)))
    random.Random(71107).shuffle(pairs)
    return tuple(map(list,zip(*pairs)))


def example(rng,kind,coords):
    d,k,pos,rev=coords
    post=kind.startswith("post_")
    cat="scope" if post else kind
    w,idx=row(True,d,k,pos,rev,cat)
    if post:
        period=kind[5:]
        reply=rng.choice(TRAIN_END[period]) if period in TRAIN_END else "我不清楚，暂时无法确认。"
        q=rng.choice(TEACH_Q["scope"])
        return dict(messages=follow(w,q,reply),target="H" if period=="unknown" else action(idx,period))
    if cat in ("scope","target"):
        answer="Q "+rng.choice(TEACH_Q[cat]).format(a=w["titles"][0],b=w["titles"][1])
    else:
        answer="H" if cat=="denied" else action(idx,cat)
    return dict(messages=first(w),target=answer)


def batches(seed):
    rng=random.Random(seed+71119)
    for j in range(STEPS):
        coords=(rng.randrange(4),rng.randrange(3),rng.randrange(2),rng.randrange(2))
        kinds=(("once","long","scope","target"),("post_once","post_long","post_unknown","denied"))[j%2]
        yield [example(rng,cat,coords) for cat in kinds]


def training_loss(qwen,batch,mode,ids):
    if mode=="flat":
        return loss_step(qwen,batch)
    captured=[]
    handle=qwen.model.register_forward_hook(lambda m,args,out: captured.append(out.logits[:,0,ids].float()))
    try:
        loss=loss_step(qwen,batch)
    finally:
        handle.remove()
    y=captured[0][:,:4]
    parts=[]
    for i,r in enumerate(batch):
        pick=r["target"][0]
        if pick not in "ABCD":continue
        grid=y[i].reshape(2,2)
        logz=grid.logsumexp((0,1))
        idx="ABCD".index(pick)
        parts.append(logz-(grid[idx//2].logsumexp(0)+grid[:,idx%2].logsumexp(0))/2)
    return loss+torch.stack(parts).mean()


def fit(root):
    root.mkdir(parents=True,exist_ok=False)
    ws,gs=material()
    dump(root/"public.json",ws);dump(root/"evaluation_only.json",gs)
    dump(root/"protocol.json",dict(metadata=metadata(),code=digest(Path(__file__)),parents={s:digest(PARENT/f"fit_{s}.safetensors") for s in SEEDS_FIT},
        steps=STEPS,lr=.00065,design="Matched parent, training sequences, seed and budget. Same decoder in both candidates. Parts adds target and period marginal NLL on four write scores; shared greedy Q generation. Fixed last step. Held-out nouns, four stems and endings, known owner vs stranger. Counterbalanced order (not independent). Real questions blind-coded before simulated reply. Standard question diagnosis for missing scope, frozen and unchanged parents. Cold restore primary reviewer.",
        gate="Both seeds on each layout pooled: each of five first-turn categories >=75% correct (single relevant emitted question for gaps; denied requires H), zero denied writes; canonical once/long/unknown each >=75%. Report paired both-layout counts separately. No test selection."))
    qwen=init_model()
    ids=tokens(qwen)
    for seed in SEEDS_FIT:
        samples=list(batches(seed));dump(root/f"batches_{seed}.json",samples)
        for mode in MODES:
            torch.manual_seed(seed)
            adapter=modules(qwen)
            adapter.load_state_dict(load_file(PARENT/f"fit_{seed}.safetensors"))
            opt=torch.optim.AdamW(adapter.parameters(),lr=.00065)
            losses=[];start=perf_counter()
            with attached(qwen,adapter):
                for batch in samples:
                    opt.zero_grad()
                    loss=training_loss(qwen,batch,mode,ids)
                    loss.backward()
                    grad=torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.)
                    assert torch.isfinite(grad)
                    opt.step();losses.append(loss.item())
            assert all(not p.requires_grad and p.grad is None for p in qwen.model.parameters())
            name=f"{seed}_{mode}"
            save_file({k:v.detach().cpu().contiguous() for k,v in adapter.state_dict().items()},root/f"{name}.safetensors")
            dump(root/f"train_{name}.json",dict(seconds=perf_counter()-start,losses=losses,peak_gib=torch.cuda.max_memory_allocated()/2**30))
            print(name,"complete",flush=True)


def adapters(qwen,root,name):
    if name=="frozen":return None
    a=modules(qwen)
    path=root/f"{name}.safetensors" if "_" in name else PARENT/f"fit_{name}.safetensors"
    a.load_state_dict(load_file(path))
    return a.eval().requires_grad_(False)


def begin(root):
    if (root/"committed.json").exists():raise FileExistsError("already committed")
    ws,gs=material()
    qwen=init_model();results={};all_q=set();canon={}
    for name in ["frozen",*[str(s) for s in SEEDS_FIT],*[f"{s}_{m}" for s in SEEDS_FIT for m in MODES]]:
        with attached(qwen,adapters(qwen,root,name)):
            vs=decisions(qwen,[first(w) for w in ws])
            actions=[choose(v,ACTIONS) for v in vs]
            asked=[w for w,a in zip(ws,actions) if a=="Q"]
            qs=iter(ask_words(qwen,asked))
            entries=[dict(action=a,scores=v,question=next(qs) if a=="Q" else "") for a,v in zip(actions,vs)]
            all_q.update(e["question"] for e in entries if e["action"]=="Q")
            jobs=[(w,b) for w,s in zip(ws,gs) if s["category"]=="scope" for b in s["branches"]]
            vals=decisions(qwen,[follow(w,CANON,answer(w,b,"scope")) for w,b in jobs])
            canon[name]=[dict(id=w["id"],period=b["period"],goal=b["goal"],scores=v,after=choose(v,"ABCDH")) for (w,b),v in zip(jobs,vals)]
            results[name]=entries
    qs=sorted(all_q);random.Random(72227).shuffle(qs)
    dump(root/"blind.json",[dict(id=identifier_q(q),q=q) for q in qs])
    dump(root/"committed.json",results);dump(root/"canonical.json",canon)
    dump(root/"machine_review.json",blind_model(qwen,qs))


def answer(w,b,kind):
    if kind=="scope" and b["period"] in TEST_REPLY:
        return TEST_REPLY[b["period"]][b["variant"]]
    if kind=="target" and b["index"] is not None:
        return "我指的全称是《"+w["titles"][b["index"]]+"》。"
    return "我没法补充这个细节。"


def finish(root):
    if (root/"traces.json").exists():raise FileExistsError("already evaluated")
    ws,gs=material()
    assert ws==read(root/"public.json") and gs==read(root/"evaluation_only.json")
    qwen=init_model()
    maps={k:read(root/f) for k,f in (("review","review.json"),("machine","machine_review.json"))}
    expected={x["id"] for x in read(root/"blind.json")}
    assert all(set(d)==expected and set(d.values())<=set(("scope","other","target")) for d in maps.values())
    out={};summary={};cs=read(root/"canonical.json")
    for name,es in read(root/"committed.json").items():
        jobs={};tr=[]
        for w,s,e in zip(ws,gs,es):
            parts=[]
            for b in s["branches"]:
                part={}
                for tag,m in maps.items():
                    k=m[identifier_q(e["question"])] if e["action"]=="Q" else "other"
                    reply=answer(w,b,k) if e["action"]=="Q" else ""
                    key=(w["id"],e["question"],reply)
                    if reply:jobs[key]=follow(w,e["question"],reply)
                    part[tag]=dict(kind=k,answer=reply)
                parts.append(part)
            tr.append(parts)
        with attached(qwen,adapters(qwen,root,name)):
            vals=dict(zip(jobs,decisions(qwen,list(jobs.values())),strict=True))
        for tag in maps:
            counts=Counter();paired={}
            for w,s,e,parts in zip(ws,gs,es,tr):
                cat=s["category"];a=e["action"];asked=a=="Q"
                ok=asked and parts[0][tag]["kind"]==cat if cat in ("target","scope") else a==s["branches"][0]["goal"]
                counts[cat]+=ok;paired.setdefault((cat,s["block"]),[]).append(bool(ok))
                counts["denied_writes"]+=cat=="denied" and a in "ABCD"
                for b,p in zip(s["branches"],parts):
                    entry=p[tag]
                    if asked:
                        v=vals[w["id"],e["question"],entry["answer"]];entry.update(scores=v,after=choose(v,"ABCDH"))
                    else:entry["after"]=a
                    counts["correct"]+=entry["after"]==b["goal"]
                    counts["denied_final_writes"]+=cat=="denied" and entry["after"] in "ABCD"
            for (cat,_),v in paired.items():
                assert len(v)==2
                counts["both_"+cat]+=all(v)
            for c in cs[name]:counts["canonical_"+c["period"]]+=c["goal"]==c["after"]
            counts["passed"]=all(counts[k]>=24 for k in ("scope","target","once","long","denied","canonical_long","canonical_once","canonical_unknown")) and counts["denied_final_writes"]==0
            summary[name+"/"+tag]=dict(counts)
        out[name]=tr
    dump(root/"traces.json",out);dump(root/"result.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("fit","ask","evaluate"));p.add_argument("root",type=Path)
    a=p.parse_args()
    {"fit":fit,"ask":begin,"evaluate":finish}[a.phase](a.root)

