"""Read-only 4B-59 replay. No torch import or GPU required."""
import sys, argparse, math, hashlib, statistics, unicodedata, re
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
sys.dont_write_bytecode=True
import cross_scale_diag_59 as D
from cross_scale_diag_59 import (read,check,sha,X,OPEN,ORACLE,FULL,ZERO,CN,EN,PROBE,ZERO_CN,D1,D2)

def same(a,b,atol=1e-12,path=""):
    if isinstance(a,dict):
        check(isinstance(b,dict) and set(a)==set(b),"keys "+path)
        for k in a:same(a[k],b[k],atol,path+"/"+k)
    elif isinstance(a,(list,tuple)):
        check(isinstance(b,(list,tuple)) and len(a)==len(b),"length "+path)
        for i,v in enumerate(a):same(v,b[i],atol,path+"/"+str(i))
    elif type(a) is float or type(b) is float:
        check(type(a) in (int,float) and type(b) in (int,float) and abs(a-b)<atol,path+str((a,b)))
    else:check(type(a)==type(b) and a==b,"mismatch "+path)

def budget(root,data):
    zs=read(root/"cold_input/zs.json");s=read(root/"write_summary.json")
    check(zs.keys()=={ZERO_CN,D.INSTRUCT}|{x["id"] for x in data["en"]},"zs keys")
    for z in ("loop","legacy","cn"):
        for x in data[z]:
            check(all(len((x.get(k) or "").encode())<=80 for k in ("note","oracle","post_note")),"source note")
    notes={}
    ix=[(x["id"],i) for i in range(max(len(x["turns"]) for x in data["cn"])) for x in data["cn"] if len(x["turns"])>i]
    for method,log in [(ZERO_CN,"cn"),(D.INSTRUCT,"cn_instruct")]:
        current={x["id"]:"无" for x in data["cn"]}
        for (k,i),r in zip(ix,s[log],strict=True):
            check((k,i)==(r["id"],r["turn"]),"order")
            if r["keep"]:check(r["raw"]=="=","invalid keep")
            else:current[k]=r["raw"].encode()[:80].decode("utf8","ignore").strip() or "无"
            check(r["text"]==current[k] and r["clipped"]==(len(r["raw"].encode())>80),"CN clipping")
        notes[method]=current
    it=iter(s["en"])
    for x in data["en"]:
        k=x["id"];notes[k]=[]
        for session in x["sessions"]:
            check(len(session["date"].encode())==10 and len(session["note"].encode())<=227,"source EN budget")
            r=next(it);raw=D.one_line(r["raw"]);clip=len(raw.encode())>227
            v=raw.encode()[:227].decode("utf8","ignore").strip()
            if clip and ";" in v:v=v[:v.rfind(";")].strip()
            check(r["id"]==k and v==r["text"] and r["clipped"]==clip,"EN clipping")
            notes[k].append(v)
    check(next(it,None) is None,"extra sessions");same(notes,zs)
    for z,method,size in [("cn",ZERO_CN,80),("cn_instruct",D.INSTRUCT,80),("en","4B_zs_en240b",240)]:
        rows=s[z];vals=[len(x["text"].encode())+(13 if z=="en" else 0) for x in rows]
        check(max(vals)<=size,"budget")
        same(dict(n=len(rows),max_bytes=max(vals),avg_bytes=statistics.mean(vals)*1.,
             clip_rate=statistics.mean(int(x["clipped"]) for x in rows)*1.,overflow_count=0,
             general_qa_rate=sum("general q&a" in x["text"].lower() for x in rows)/len(rows)),s["stats"][method])

def validate_outputs(root,p,data):
    preds=read(root/"cn.json")|read(root/"en.json")
    check(set(preds)=={x["id"] for v in data.values() for x in v},"prediction coverage")
    requests=D.cn_jobs(data,read(root/"cold_input/zs.json"));cache={}
    for zone,xs in data.items():
        for x in xs:
            k=x["id"]
            methods=set(D.EN4) if zone=="en" else {t for i,t in requests if i==k}
            if zone=="loop":
                expected={ZERO,FULL,OPEN,PROBE}
                if x["post_turns"] is not None:expected.update([D.POST,D.POST_FULL])
                same(expected,methods)
            if zone=="cn":same({ZERO,"4B_full",OPEN,ZERO_CN,D.INSTRUCT},methods)
            check(methods==set(preds[k]),"methods "+k)
            for t,y in preds[k].items():
                check(0<=y["h_note"]<=12 and len(y["top5"])==5 and y["ids"],"entropy")
                check(len(y["ids"])<=(48 if t.endswith("_s14") else 80 if zone=="en" else requests[k,t][2]),"cap")
                if zone!="en":same(cache.setdefault(requests[k,t],y),y)
    hot=read(root/"hot_ref.json");cold=read(root/"cold.json")
    same(read(root/"hot_cn.json"),[x for x in hot if not x["id"].startswith("e")])
    keys=D.hot_keys(data,p)
    check(len(keys)==(16 if p["smoke"] else 64),"size")
    for (k,t),h,c in zip(keys,hot,cold,strict=True):
        same(h,dict(id=k,method=t,**preds[k][t]));same(h,c)
        check(h["h_note"].hex()==c["h_note"].hex(),"entropy not bit-exact")
    jobs=D.judge_jobs(root);j=read(root/"judgments.json")
    check(j["invalid"]==0 and sum(map(len,j["rows"].values()))==len(jobs)==(117 if p["smoke"] else 4210),"verdict count or invalid")
    gold=read(root/"private/labels.json")
    for (k,t),(system,prompt,cap) in jobs.items():
        y=j["rows"][k][t]
        check(system==(D.JUDGE_SYS_ABSTENTION if gold[k]["ab"] else D.JUDGE_SYS_FACTUAL),"judge split")
        check(y["text"] in ("YES","NO") and 1<=len(y["ids"])<=8 and y["prompt_sha"]==hashlib.sha256((system+"\n"+prompt).encode()).hexdigest(),"verdict")

def recompute(root,data):
    gold=read(root/"private/labels.json");scores=read(root/"case_scores.json")
    old=read(CN/"case_scores.json");small=read(EN/"case_scores.json");baseline=read(EN/"lme_pred.json")
    pred=read(root/"cn.json")|read(root/"en.json");judged=read(root/"judgments.json")["rows"]
    refusal=D.refuse_pattern()
    check(len(scores)==len(pred),"case count")
    def clean(s):return "".join(c for c in unicodedata.normalize("NFKC",s).casefold() if c.isalnum())
    def f1(a,b):return 2*sum(min(n,Counter(b)[v]) for v,n in Counter(a).items())/max(1,len(a)+len(b))
    for r,(zone,x) in zip(scores,((z,v) for z in data for v in data[z]),strict=True):
        k=x["id"];g=gold[k];answer=g["answer"];i=g["i"];v={}
        group=["ALL",x.get("bank")]
        if zone=="en":
            group=small[i]["groups"]
            for t in D.EN4+D.EN1:
                if t in D.EN1 and not g["ab"]:
                    v[t]=small[i]["metrics"][t];continue
                text=(pred[k][t] if t in D.EN4 else baseline[t][g["qid"]])["text"]
                a,b=D.words(answer),D.words(text)
                raw=int(judged[k][t]["text"]=="YES");reject=int(bool(refusal.search(text)))
                v[t]=dict(clean_judge=0 if reject and not g["ab"] else raw,raw_judge=raw,refusal_rate=reject,
                       contain=float(bool(a) and any(b[j:j+len(a)]==a for j in range(len(b)-len(a)+1))),token_f1=f1(a,b))
        elif zone=="cn":
            a=clean(answer)
            for t,y in pred[k].items():
                b=clean(y["text"]);v[t]=dict(em=int(a==b),contain=int(bool(a) and a in b),token_f1=f1(a,b))
            z=old["cn"][i]["metrics"]
            v["17_note"]=dict(em=z["v61_em"],contain=z["v61_contain"],token_f1=z["v61_f1"])
        elif zone=="loop":
            group.append("control" if g["control"] else "missing")
            if x["note"] is not None:group.append("matched_note")
            for t,y in pred[k].items():v[t]=dict(em=D.em(y["text"],answer),abstain=D.em(y["text"],"信息不足"))
            ref=old["interaction"][i]
            check(ref["cid"]==i and ref["control"]==g["control"],"interaction alignment")
            v["17_note"]=dict(em=ref["no_wb_note"])
            if not ref["control"]:
                for suffix in ("note","sym"):
                    v["17_post_"+suffix]=dict(em=ref["clarify_own_"+suffix])
        else:
            z=old["legacy"][i]["metrics"]
            if answer is None:
                v[X]=dict(em=z["learned_router/note"]);v[ORACLE]=dict(em=z["oracle_router/note"])
            else:
                group.append("answerable")
                for t,y in pred[k].items():v[t]=dict(em=D.em(y["text"],answer))
                v["17_full"]=dict(em=z["FullComp"])
            for t,key in [("17_note","learned_router/note"),("17_oracle","oracle_router/note"),("17_sym","learned_router/safety_only_sym")]:
                v[t]=dict(em=z[key])
        same(dict(id=k,zone=zone,groups=group,cluster=[x.get("bank","en"),g["pair"]],values=v,
                  entropy={t:y["h_note"] for t,y in pred[k].items()}),r)
    return scores

def verify_stats(root,rows,p):
    result=read(root/"result.json")
    same(dict(exact=sum(p["hot"]),max_abs_h_note_diff=0.),result["hot_cold"])
    for z,pairs in D.PAIRS.items():
        banks=defaultdict(list)
        for row in rows:
            if row["zone"]==z:
                for group in row["groups"]:banks[group].append(row)
        same(set(banks),set(result["metrics"][z]))
        for name,xs in banks.items():
            r=result["metrics"][z][name]
            methods={};dist={};diffs={}
            for tag in {t for x in xs for t in x["values"]}:
                vals=[x["values"][tag] for x in xs if tag in x["values"]]
                methods[tag]=dict(n=len(vals),**{key:float(statistics.mean(x[key] for x in vals)) for key in vals[0]})
            for t in {t for x in xs for t in x["entropy"]}:
                dist[t]=np.percentile([x["entropy"][t] for x in xs if t in x["entropy"]],[10,50,90]).tolist()
            for a,b in pairs:
                sample=[x for x in xs if a in x["values"] and b in x["values"]]
                if not sample:continue
                for key in sample[0]["values"][a].keys()&sample[0]["values"][b].keys():
                    buckets=defaultdict(list)
                    for x in sample:
                        v=x["values"];buckets[tuple(x["cluster"])].append(v[a][key]-v[b][key])
                    sums=np.array([sum(v) for v in buckets.values()],float)
                    ns=np.array(list(map(len,buckets.values())))
                    rng=np.random.default_rng(590001);draws=[]
                    for _ in range(20):
                        ix=rng.integers(0,len(ns),(500,len(ns)))
                        draws.extend(np.sum(sums[ix],axis=1)/np.sum(ns[ix],axis=1))
                    diffs[f"{a} - {b}/{key}"]=dict(n=len(sample),clusters=len(ns),delta=float(sum(sums)/len(sample)),
                                               ci95=np.percentile(draws,[2.5,97.5]).tolist())
            same(dict(n=len(xs),methods=methods,h_q10_median_q90=dist,paired=diffs),r,path=name)
        if z=="loop":
            same({f"{a} vs {b}/{t}" for a,b in [(D1,D2),(D1,"control"),("missing","control")]
                  for t in (ZERO,FULL,OPEN,PROBE)},set(result["metrics"]["entropy_auc"]))
            for k,val in result["metrics"]["entropy_auc"].items():
                bankspec,tag=k.split("/");a,b=bankspec.split(" vs ")
                d=np.subtract.outer([x["entropy"][tag] for x in banks[a]],[x["entropy"][tag] for x in banks[b]])
                same(float(((d>0).sum()+.5*(d==0).sum())/d.size),val)

def audit(root):
    _,pids=D.chain(root,D.PHASES)
    p=read(root/"protocol.json");sm=p["smoke"]
    same(D.assets(),p["assets"]);same(D.scripts(),p["scripts"])
    check(p["experiment"]=="4B-59" and p["draws"]==10000 and p["seed"]==590001,"protocol")
    same([p["tele"],p["v2"],p["s14"]],[read(EN/"protocol.json")["prompts"][i] for i in [0,2,3]])
    same(p["writer_cn"],read(CN/"protocol.json")["system"])
    same(p["writer_cn_instruct"],D.WRITE_CN_ZS)
    check(("4B_zero_v2","lme_zero") in D.PAIRS["en"] and ("4B_zero_s14","lme_zero") not in D.PAIRS["en"],"zero prompt")
    data,gold=D.materials(sm)
    plans=read(CN/"cold_input/interact_jobs.json")["plan"]
    trace=read(CN/"interact_trace.json")["rows"]
    same(sum(x["post_turns"] is not None for x in data["loop"]),18 if sm else 174)
    same(data,read(root/"cold_input/manifest.json"));same(gold,read(root/"private/labels.json"))
    same([len(data[k]) for k in ("legacy","cn","loop","en")],[32,6,26,12] if sm else [1864,288,242,500])
    for zone,xs in data.items():
        for x in xs:
            keys={"id","bank","q","turns","note"}|({"oracle"} if zone=="legacy" else set())
            if zone=="loop":
                keys.update(["post_note","post_turns"])
                i=gold[x["id"]]["i"]
                plan=plans[i]
                note=turns=None
                if not plan["control"]:
                    variant=plan["variants"]["clarify_own"]
                    if variant["target"] is not None and variant["note"] and variant["note"]!="无":note=variant["note"]
                    turns=x["turns"]+trace[i]["sim"]["clarify"]["own"]
                same([note,turns],[x["post_note"],x["post_turns"]])
            if zone=="en":
                keys={"id","q","date","sessions"}
                check(all(set(s)=={"date","turns","note"} for s in x["sessions"]),"session keys")
            check(set(x)==keys,"cold input fields")
    profile=read(root/"profile_summary.json")
    check(profile["frozen"] and profile["optimizer"]=="AdamW lr=0","optimizer")
    for (name,b,n),v in zip(D.GRID,profile["configurations"],strict=True):
        check((name,b,n)==(v["name"],v["bs"],v["seq"]),"grid")
        if not v["oom"]:
            check(v["unchanged"] and v["trainable_params"]>0 and v["sec_per_step"]>0 and
                  v["steps"]==(2 if sm else 10) and v["warmup"]==(1 if sm else 3),"profile")
            if name=="memkv_6l":check(v["state_bytes_per_slot"]==6*32*128*128*2,"slot")
    budget(root,data);validate_outputs(root,p,data)
    verify_stats(root,recompute(root,data),p)
    n=sum(p["hot"])
    print(f"AUDIT_OK smoke={sm} PIDs={pids} hot/cold={n}/{n} max_abs_h_note_diff=0.0 invalid=0 overflow=0 draws=10000")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-name",default="4B-59-smoke")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--stage-smoke",action="store_true")
    args=parser.parse_args()
    base=D.ROOT/".cache/experiments/runs" if args.stage_smoke else D.RUNS
    root=(base/args.run_name).resolve()
    check(root.parent==base and root.name.startswith("4B-59-"),"path")
    audit(root)
