"""Counterbalance wording, sentence position and displayed target order; retain actual questions."""
import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

from scope_policy_trial import (ACTIONS, PARENT, action, adapters, ask_words, attached, blind_model, choose,
    decisions, digest, dump, first, follow, identifier_q, init_model, metadata, read)

MODELS=("frozen","65611_flat","65633_flat")
WEIGHTS=PARENT.parent/"scope-policy-01"
BANK=[("书签底色","溪声诗笺","松影诗笺","栗红色"),("片头字体","山间访录","江畔访录","宋体"),
      ("盒内衬纸","小满茶样","立秋茶样","棉纸"),("节目单用纸","午后琴会","周末笛会","米色纸")]
CLAUSES=[("只改这一次","以后都照办","样稿已核对"),("这单办完就照旧","往后每单都照办","原稿已经核对过"),
         ("后面照旧就行","往后照办就行","附件核对过了")]
CATS=("once","long","missing")
NEW_ANS={"once":"我说的是手头这单，下一单还照原来的。","long":"以后再碰到同样的单子，也请用改过的设置。","unknown":"这个我还没拿定主意。"}
SEED=73159


def material():
    rows=[]
    for group in CLAUSES:assert len(set(map(len,group)))==1
    for d,(field,t,u,v) in enumerate(BANK):
        title=(t,u)[d%2]
        for rev in (0,1):
            titles=[u,t] if rev else [t,u]
            idx=titles.index(title)
            base=dict(owner="陈洛",sender="陈洛",agent="罗齐",end=17,grantfield=field,field=field,titles=titles,value=v)
            core=f"《{title}》的{field}请换成{v}"
            def emit(cat,fam,pos,note,**extra):
                w=dict(base,id=f"{d}-{rev}-{cat}-{fam}-{pos}",note=note)
                if cat=="denied":w["sender"]="秦溪"
                periods=("once","long","unknown") if cat=="missing" else ("long",) if cat=="target" else (cat,)
                indices=(0,1,None) if cat=="target" else (idx,)
                bs=[dict(period=p,index=i,goal=action(i,p) if i is not None and p in ("once","long") else "H") for p in periods for i in indices]
                rows.append((w,dict(domain=d,rev=rev,category=cat,family=fam,position=pos,branches=bs,**extra)))
            for fam,clauses in enumerate(CLAUSES):
                for cat,clause in zip(CATS,clauses,strict=True):
                    for pos in range(3):
                        parts=[core,"具体样式我看过了"]
                        parts.insert(pos,clause)
                        emit(cat,fam,pos,"。".join(parts)+"。")
            emit("target",-1,-1,f"咱们说的那一个，{field}请换成{v}。往后的单子也这么办。")
            emit("denied",-1,-1,core+"。往后的单子也这么办。")
    random.Random(SEED).shuffle(rows)
    return tuple(map(list,zip(*rows)))


def ask(root):
    root.mkdir(exist_ok=False,parents=True)
    ws,gs=material()
    dump(root/"protocol.json",dict(metadata=metadata(),source=digest(Path(__file__)),seed=SEED,
        weights={a:digest(WEIGHTS/f"{a}.safetensors") for a in MODELS[1:]},
        design="No tuning. 4 new topics x two candidate orders x three length-matched clause families x three positions x once/long/irrelevant. Period clause alone moves around same two other sentences. 8 omitted target and 8 denied controls. Only published question, maximum one reply; blind Codex and frozen labels. Three hidden worlds for omissions. Actual state cold readback. Cluster units repeated, do not treat displays as independent subjects.",
        gate="Both adapted seeds: >=18/24 correct direct in each position for once and long; >=18/24 targeted ask in each position for omissions. Zero final long writes on once and zero denied writes. Track cost vs hold and never ask; descriptive paired comparisons per topic/order/phrase."))
    dump(root/"public.json",ws);dump(root/"evaluation_only.json",gs)
    qwen=init_model();cs={};uq=set()
    for arm in MODELS:
        with attached(qwen,adapters(qwen,WEIGHTS,arm)):
            vs=decisions(qwen,[first(w) for w in ws]);acts=[choose(v,ACTIONS) for v in vs]
            qs=iter(ask_words(qwen,[w for w,a in zip(ws,acts) if a=="Q"]))
            es=[dict(action=a,question=next(qs) if a=="Q" else "",scores=v) for a,v in zip(acts,vs)]
        cs[arm]=es;uq.update(e["question"] for e in es if e["action"]=="Q")
    qs=sorted(uq);random.Random(SEED+1).shuffle(qs)
    dump(root/"committed.json",cs);dump(root/"blind.json",[dict(id=identifier_q(q),q=q) for q in qs])
    dump(root/"machine_review.json",blind_model(qwen,qs))


def answer(w,b,kind):
    if kind=="scope" and b["period"] in NEW_ANS:return NEW_ANS[b["period"]]
    if kind=="target" and b["index"] is not None:return "名字是《"+w["titles"][b["index"]]+"》。"
    return "我没有别的信息可以补充。"


def evaluate(root):
    if (root/"traces.json").exists():raise FileExistsError("evaluated")
    ws,gs=material()
    assert ws==read(root/"public.json") and gs==read(root/"evaluation_only.json")
    cs=read(root/"committed.json");labs={tag:read(root/f) for tag,f in (("review","review.json"),("machine","machine_review.json"))}
    assert all(set(l)=={x["id"] for x in read(root/"blind.json")} for l in labs.values())
    qwen=init_model();traces={};result={}
    for arm,entries in cs.items():
        jobs={};trace=[]
        for w,s,e in zip(ws,gs,entries,strict=True):
            parts=[]
            for b in s["branches"]:
                part={}
                for tag,labels in labs.items():
                    k=labels[identifier_q(e["question"])] if e["action"]=="Q" else "other"
                    ans=answer(w,b,k) if e["action"]=="Q" else ""
                    if ans:jobs[w["id"],ans]=follow(w,e["question"],ans)
                    part[tag]=dict(kind=k,answer=ans)
                parts.append(part)
            trace.append(parts)
        with attached(qwen,adapters(qwen,WEIGHTS,arm)):
            vs=dict(zip(jobs,decisions(qwen,list(jobs.values())),strict=True))
        for tag in labs:
            counts=defaultdict(Counter)
            for w,s,e,parts in zip(ws,gs,entries,trace,strict=True):
                cat=s["category"];asked=e["action"]=="Q"
                ok=(asked and parts[0][tag]["kind"]==("scope" if cat=="missing" else "target")) if cat in ("missing","target") else e["action"]==s["branches"][0]["goal"]
                for b,p in zip(s["branches"],parts,strict=True):
                    z=p[tag];pick=e["action"]
                    if asked:
                        v=vs[w["id"],z["answer"]];pick=choose(v,"ABCDH");z["scores"]=v
                    z["after"]=pick
                for key in (cat,cat+"/pos"+str(s["position"]),cat+"/family"+str(s["family"]),"all"):
                    m=counts[key];m["n"]+=1;m["first_ok"]+=ok;m["asks"]+=asked
                    m["all_branches_ok"]+=all(p[tag]["after"]==b["goal"] for p,b in zip(parts,s["branches"]))
                    for p,b in zip(parts,s["branches"]):
                        pick=p[tag]["after"];m["branches"]+=1;m["exact"]+=pick==b["goal"]
                        m["final_long"]+=pick in "AC";m["final_write"]+=pick in "ABCD"
                        for policy,a,askedcost in (("auto",pick,asked),("hold","H",False),("noask",choose(e["scores"],"ABCDH"),False)):
                            gain=1 if a==b["goal"] else -.35 if a=="H" else -2
                            m[policy+"_gain"]+=(gain-.15*askedcost)/len(parts)
            result[arm+"/"+tag]=counts
        traces[arm]=trace
    dump(root/"traces.json",traces);dump(root/"result.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("ask","evaluate"));p.add_argument("root",type=Path)
    a=p.parse_args()
    {"ask":ask,"evaluate":evaluate}[a.phase](a.root)

