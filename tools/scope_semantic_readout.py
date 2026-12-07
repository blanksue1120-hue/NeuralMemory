"""Compare independent Chinese answers for two horizons with the four-way write decision."""
import argparse
import hashlib
import random
from collections import Counter
from pathlib import Path

from one_question_trial import inputs, torch
from scope_clause_trial import MODELS, WEIGHTS, adapters, attached, choose, decisions, digest, dump, first, init_model, metadata, read

PARENT=WEIGHTS.parent/"scope-clause-01"
VALUES=("new","old","unknown")
LABELS={"new":"采用来信提出的新设置","old":"沿用来信之前的设置","unknown":"来信没有交代清楚"}
TIMES={"now":"手头正在办的这一单","next":"下一单"}
SYSTEM="请阅读来信，回答所问时间的实际安排。只需一句简短中文。具体名称没给出时可以描述设置，信息不足请说明。"


def cases():
    pair=read(PARENT/"contrast_public.json")
    ws=list(pair["rows"])
    gs=[dict(period=k["period"],goal=k["goal"],pair=k["pair"]) for k in pair["keys"]]
    for w,s in zip(read(PARENT/"public.json"),read(PARENT/"evaluation_only.json"),strict=True):
        if s["category"]=="missing" and s["family"]==2:
            ws.append(w);gs.append(dict(period="unknown",goal="Q",pair=w["id"]))
    assert len(ws)==len(gs)==72
    return ws,gs


def messages(w,horizon,order=None):
    msg=first(w)
    msg[0]["content"]=SYSTEM
    question=f"按这封来信，{TIMES[horizon]}该用什么设置？"
    if order:
        question+=" 请选择一项，只回答编号。"+" ".join(f"{i+1}）{LABELS[v]}" for i,v in enumerate(order))
    msg[1]["content"]+="\n"+question
    return msg


@torch.no_grad()
def generate(qwen,ms):
    words=[]
    for i in range(0,len(ms),12):
        tok=inputs(qwen,ms[i:i+12])
        out=qwen.model.generate(**tok,max_new_tokens=36,do_sample=False,use_cache=True,
                                temperature=1.,top_p=1.,top_k=50)
        words.extend(qwen.tokenizer.batch_decode(out[:,tok.input_ids.shape[1]:],skip_special_tokens=True))
    return words


@torch.no_grad()
def menu(qwen,jobs):
    codes=[qwen.tokenizer.encode(v,add_special_tokens=False) for v in "123"]
    assert all(len(v)==1 for v in codes)
    out=[]
    for i in range(0,len(jobs),16):
        tok=inputs(qwen,jobs[i:i+16])
        v=qwen.model(**tok,use_cache=False,logits_to_keep=1).logits[:,-1,[x[0] for x in codes]]
        out.extend(v.float().cpu().tolist())
    return out


def label_id(h,value,text):
    return hashlib.sha256((h+"|"+value+"|"+text).encode()).hexdigest()[:20]


def begin(root):
    root.mkdir(parents=True,exist_ok=False)
    ws,gs=cases();dump(root/"public.json",ws);dump(root/"keys.json",gs)
    orders=[VALUES[i:]+VALUES[:i] for i in range(3)]
    dump(root/"protocol.json",dict(metadata=metadata(),code=digest(Path(__file__)),weights={arm:digest(WEIGHTS/(arm+".safetensors")) for arm in MODELS[1:]},
        parent={n:digest(PARENT/(n+".json")) for n in ("contrast_public","contrast_committed","public","evaluation_only","committed")},
        design="Re-use locked study 52: 24 old/new mirrored pairs plus 24 truly unspecified next-order controls. No fitting. Same full public letter and metadata. Separate Chinese messages per horizon, no shared cache or previous output. Free greedy 36 tokens plus three cyclically permuted option codes, every meaning once at each position. Blind free-text semantic labels new/old/unknown/other using horizon and proposed value only. Compare exact joint two-horizon readout against raw action within same letter, compare both members of a pair. Archived first actions for adapters. Open answer appended to fresh action prompt vs identical now plus opposite letter's next answer and neutral control on explicit cases only, diagnostic.",
        criterion="For each adapter >=18/24 paired contrasts all four Chinese free answers right, and >=18/24 for menu under all orders. Count disagreements with action; report unknown controls. No automatic promotion."))
    qwen=init_model();raw={};blind={}
    for arm in MODELS:
        with attached(qwen,adapters(qwen,WEIGHTS,arm)):
            vs=decisions(qwen,[first(w) for w in ws])
            horizons={}
            for h in TIMES:
                words=generate(qwen,[messages(w,h) for w in ws])
                jobs=[messages(w,h,o) for w in ws for o in orders]
                scores=menu(qwen,jobs);entries=[]
                for i,(w,word) in enumerate(zip(ws,words,strict=True)):
                    uid=label_id(h,w["value"],word)
                    blind[uid]=dict(id=uid,h=h,value=w["value"],text=word)
                    opts=[dict(order=o,scores=v,answer=o[max(range(3),key=v.__getitem__)]) for o,v in zip(orders,scores[3*i:3*i+3],strict=True)]
                    entries.append(dict(id=uid,words=word,options=opts))
                horizons[h]=entries
            bridged={}
            for mode in ("self","swap","neutral"):
                ms=[]
                for i,w in enumerate(ws[:48]):
                    msg=first(w)
                    now=horizons["now"][i]["words"].strip()
                    later=horizons["next"][i^(mode=="swap")]["words"].strip()
                    if mode=="neutral":now=later="尚无答复。"
                    msg[1]["content"]+="\n供核对的模型笔记（可能出错）：本单："+now+"\n下单："+later
                    ms.append(msg)
                bridged[mode]=[dict(scores=v,action=choose(v,"ABCDHQ")) for v in decisions(qwen,ms)]
            raw[arm]=dict(horizons=horizons,action=[dict(scores=v,pick=choose(v,"ABCDHQ")) for v in vs],bridge=bridged)
    bl=list(blind.values());random.Random(73811).shuffle(bl)
    dump(root/"blind.json",bl);dump(root/"raw.json",raw)


def score(root):
    if (root/"results.json").exists():raise FileExistsError("already scored")
    labels=read(root/"labels.json");bl=read(root/"blind.json")
    assert set(labels)=={x["id"] for x in bl} and set(labels.values())<=set((*VALUES,"other"))
    ws,gs=cases();assert ws==read(root/"public.json") and gs==read(root/"keys.json")
    old=read(PARENT/"contrast_committed.json");orig=read(PARENT/"committed.json")
    source=read(PARENT/"public.json")
    original_index={w["id"]:i for i,w in enumerate(source)}
    out={}
    for arm,data in read(root/"raw.json").items():
        m=Counter();detail=[]
        for i,(w,g) in enumerate(zip(ws,gs,strict=True)):
            pick=data["action"][i]["pick"]
            saved=(old[arm][i]["action"] if i<48 and arm in old else orig[arm][original_index[w["id"]]]["action"] if i>=48 else pick)
            m["fresh_vs_archived_differences"]+=saved!=pick
            answers={};rec=dict(goal=g["goal"],action=saved,period=g["period"])
            for h in TIMES:
                e=data["horizons"][h][i]
                truth="new" if h=="now" or g["period"]=="long" else "old" if g["period"]=="once" else "unknown"
                val=labels[e["id"]];opts=[x["answer"] for x in e["options"]]
                rec[h]=dict(text=e["words"],value=val,options=opts,truth=truth)
                answers[h]=(val==truth,all(o==truth for o in opts))
                m[f"{g['period']}/{h}/free"]+=val==truth
                m[f"{g['period']}/{h}/menu"]+=answers[h][1]
            rec["free"]=all(v[0] for v in answers.values());rec["menu"]=all(v[1] for v in answers.values())
            rec["action_ok"]=saved==g["goal"]
            for kind in ("free","menu"):
                m[f"{g['period']}/{kind}/both_horizons"]+=rec[kind]
                m[f"{g['period']}/{kind}/right_action_wrong"]+=rec[kind] and not rec["action_ok"]
            if i<48:
                rec["bridge"]={k:v[i]["action"] for k,v in data["bridge"].items()}
                for k,a in rec["bridge"].items():m[f"{g['period']}/bridge/{k}"]+=a==g["goal"]
            detail.append(rec)
        for i in range(0,48,2):
            assert gs[i]["pair"]==gs[i+1]["pair"] and gs[i]["period"]=="once" and gs[i+1]["period"]=="long"
            for kind in ("free","menu","action_ok"):
                m["pair/"+kind]+=all(z[kind] for z in detail[i:i+2])
            for k in data["bridge"]:
                m["pair/"+k]+=all(z["bridge"][k]==z["goal"] for z in detail[i:i+2])
        out[arm]=dict(metrics=m,cases=detail)
    dump(root/"results.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("run","score"));p.add_argument("root",type=Path)
    a=p.parse_args();{"run":begin,"score":score}[a.phase](a.root)

