"""Exploratory one-character old/new continuation contrast on the same locked adapters."""
import argparse
import random
from pathlib import Path
from collections import Counter
from scope_clause_trial import (MODELS, WEIGHTS, action, adapters, answer, ask_words, attached, blind_model,
    choose, decisions, digest, dump, first, follow, identifier_q, init_model, material, read)


def ask(root):
    prefix="contrast_"
    if (root/(prefix+"protocol.json")).exists():raise FileExistsError("contrast exists")
    ws,gs=material();rows=[];keys=[]
    for w,s in zip(ws,gs,strict=True):
        if s["category"]!="once" or s["family"]!=2:continue
        for word,period in (("旧","once"),("新","long")):
            note=w["note"].replace("后面照旧就行","往后都用"+word+"设置")
            assert note!=w["note"]
            rows.append(dict(w,note=note));i=s["branches"][0]["index"]
            keys.append(dict(pair=w["id"],word=word,goal=action(i,period),period=period,index=i,pos=s["position"]))
    dump(root/(prefix+"protocol.json"),dict(source=digest(Path(__file__)),design="Exploratory after main first results. Exact one-character contrast old/new, same base request and positions. Two adapted checkpoints, 24 pairs. Measure both direct decisions, then simulate requested field for each actual Q. No tuning."))
    dump(root/(prefix+"public.json"),dict(rows=rows,keys=keys))
    qwen=init_model();out={};unique=set()
    for arm in MODELS[1:]:
        with attached(qwen,adapters(qwen,WEIGHTS,arm)):
            vs=decisions(qwen,[first(w) for w in rows]);acts=[choose(v,"ABCDHQ") for v in vs]
            qs=iter(ask_words(qwen,[w for w,a in zip(rows,acts) if a=="Q"]))
            entries=[dict(action=a,scores=v,q=next(qs) if a=="Q" else "") for a,v in zip(acts,vs)]
            unique.update(e["q"] for e in entries if e["action"]=="Q")
            out[arm]=entries
    qs=sorted(unique);random.Random(73523).shuffle(qs)
    dump(root/(prefix+"blind.json"),[dict(id=identifier_q(q),q=q) for q in qs])
    dump(root/(prefix+"committed.json"),out)


def finish(root):
    if (root/"contrast_result.json").exists():raise FileExistsError("scored")
    labels=read(root/"contrast_review.json")
    a=read(root/"contrast_public.json");ws=a["rows"];ks=a["keys"]
    assert len(ks)==48 and len({k["pair"] for k in ks})==24
    qwen=init_model();out={}
    for arm,es in read(root/"contrast_committed.json").items():
        tasks=[];replies=[]
        for w,k,e in zip(ws,ks,es,strict=True):
            ans=""
            if e["action"]=="Q":
                ans=answer(w,k,labels[identifier_q(e["q"])])
                tasks.append(follow(w,e["q"],ans))
            replies.append(ans)
        with attached(qwen,adapters(qwen,WEIGHTS,arm)):
            vals=iter(decisions(qwen,tasks))
        m=Counter();tr=[]
        for k,e,ans in zip(ks,es,replies,strict=True):
            v=next(vals) if ans else None
            pick=choose(v,"ABCDH") if ans else e["action"]
            tr.append(dict(after=pick,answer=ans,scores=v))
            m[k["word"]+"_direct"]+=e["action"]==k["goal"]
            m[k["word"]+"_end"]+=pick==k["goal"]
            m[k["word"]+"_ask"]+=bool(ans)
        for i in range(0,len(ws),2):
            assert ws[i]["note"].replace("往后都用旧设置","往后都用新设置")==ws[i+1]["note"]
            for key,choices in (("direct",[e["action"] for e in es[i:i+2]]),("end",[t["after"] for t in tr[i:i+2]])):
                m["pair_"+key]+=all(p==k["goal"] for p,k in zip(choices,ks[i:i+2],strict=True))
        out[arm]=dict(counts=m,traces=tr)
    dump(root/"contrast_result.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("ask","finish"));p.add_argument("root",type=Path)
    a=p.parse_args();{"ask":ask,"finish":finish}[a.phase](a.root)

