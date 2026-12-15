"""Read-only replay of 14b inputs, provenance, budgets, judgments and paired estimates."""
import sys, json, math, argparse, re, unicodedata
sys.dont_write_bytecode=True
from pathlib import Path
from collections import Counter
import numpy as np
import en_session_14b as E
from en_session_14b import R,M14,U,T,require

def same(a,b,path=""):
    if isinstance(a,dict):
        require(isinstance(b,dict) and a.keys()==b.keys(),"keys "+path)
        for k,x in a.items():same(x,b[k],path+"/"+k)
    elif isinstance(a,(list,tuple)):
        require(isinstance(b,(list,tuple)) and len(a)==len(b),"length "+path)
        for i,x in enumerate(a):same(x,b[i],path+"/"+str(i))
    elif type(a) is float or type(b) is float:
        require(type(a) in (int,float) and type(b) in (int,float) and abs(a-b)<1e-12,path+" "+str((a,b)))
    else:require(type(a)==type(b) and a==b,path+" mismatch")

def chain(root,p,prep):
    prior={};files=set();pids=[]
    for phase in E.PHASES:
        path=root/(phase+".manifest.json")
        if prep and prior and not path.exists():break
        m=R.read(path)
        require(m["phase"]==phase and m["previous"]==prior and m["pid"] not in pids and m["seconds"]>=0,"chain "+phase)
        require(set(m["files"])==E.expected(phase,p) and not files.intersection(m["files"]),"file ownership")
        R.verify(root,m["files"]);files.update(m["files"]);files.add(path.name)
        prior[phase]=R.digest(path);pids.append(m["pid"])
    require(files==E.inventory(root) and (prep or len(pids)==7),"unsealed or missing files")
    return pids

def prepared(root,p):
    E.check_protocol(root,p)
    tiny=p["config"]["tiny"]
    same(E.official(),p["assets"])
    same({str(v):R.digest(v) for v in E.FILES.values()},p["corpus"])
    if not tiny:R.verify(root,E.LOCK)
    require(len(p["assets"]["small"])==11 and len(p["assets"]["large"])==12,"official inventory")
    data,report=E.build(tiny)
    same(report,p["split"])
    for k,x in data.items():same(x,R.read(root/k),k)
    rows=data["private/distill_inputs.json"];dev=data["private/dev_en.json"];sy=data["private/synth_train.json"]
    require(all(4<=len(x["turns"])<=7 and len(x["target"].encode())<=220 for x in sy),"synth")
    require([len(rows),len(sy),len(dev),len(data[E.PUB])]==([36,24,12,12] if tiny else [3200,1800,120,500]),"sizes")
    require(all(len(x["turns"])>=2 and len("\n".join(x["turns"]))<=2500 for x in rows if "tree" in x),"oasst")
    if not tiny:
        same(dict(Counter(x["kind"] for x in sy)),E.SYN)
        require(len(M14.streams(data[E.PUB]))==948 and report["personal"]==850,"split counts")
    # Independent canonical exact and contiguous word checks, including the unscaled holdout for tiny.
    def bag(ss):
        texts=set();grams=set()
        for s in ss:
            w=re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",str(s)).casefold())
            if w:texts.add(tuple(w))
            for i in range(len(w)-7):grams.add(tuple(w[i:i+8]))
        return texts,grams
    qs=R.read(E.SOURCE/E.PUB)
    banks=[bag(E.lines(rows+sy)),bag(E.lines(dev)),bag([x["question"] for x in qs]+[x["answer"] for x in R.read(E.SOURCE/E.GOLD)]+
        [v for x in qs for s in x["sessions_user"] for v in s["turns"]])]
    for i,a in enumerate(banks):
        for b in banks[:i]:require(all(x.isdisjoint(y) for x,y in zip(a,b)),"leak")
    return report

def training(root,p):
    c=p["config"];tiny=c["tiny"]
    def read(name):return R.read(root/name)
    d=read("distill_summary.json");tr=read("train_summary.json");wr=read("write_summary.json")
    cold=read("cold_summary.json");judge=read("lme_judge.json")
    for item in (d,tr,wr,cold,judge):require(item["before"]==item["after"],"weight drift")
    require(d["before"]==judge["before"] and tr["before"]==wr["before"]==cold["before"],"model identity")
    require(tiny or tr["before"]==T.OFFICIAL and tr["params"]==17432576,"official")
    pool,counts=E.pool(read("private/distill_inputs.json"),read("private/teacher.json"),tiny)
    same(pool+read("private/synth_train.json"),read("private/train_pool.json"))
    same(d["passed"],counts);same(d["kept"],len(pool))
    same(tr["no_lora_diff"],0.);require(0<=tr["ce"]<=.01,"CE")
    logs=[json.loads(s) for s in (root/"train.jsonl").read_text("utf8").splitlines()]
    same([x["step"] for x in logs],list(range(1,c["steps"]+1)))
    for x in logs:
        same(x["lr"],E.B.learning_rate(x["step"],c));require(math.isfinite(x["loss"]),"loss")
    same([x["step"] for x in tr["curve"]],list(range(c["eval_every"],c["steps"]+1,c["eval_every"])))
    for v in tr["curve"]:
        require(len(v["notes"])==len(v["answers"])==sum(p["split"]["dev"].values()) and
                all(len(s.encode())<=240 for s in v["notes"]),"dev notes")
        for k,z in E.dev_score(read("private/dev_en.json"),v["answers"]).items():same(z,v[k])
    best=max(tr["curve"],key=lambda x:x["accuracy"])
    saved=R.load_file(root/E.ADAPTER)
    require(best["step"]==tr["selected_step"] and best["digest"]==U.adapter_digest(saved)
            and R.digest(root/E.ADAPTER)==tr["sha256"] and sum(w.numel() for w in saved.values())==tr["params"],"checkpoint")
    q=read(E.PUB);ss=M14.streams(q)
    notes=read("cold_input/session_notes.json");raw=read("private/write_raw.json")
    require(set(notes)==set(raw)==set(E.WRITERS) and wr["overflow"]==0,"writers")
    for k in notes:
        sizes=[];clips=0
        for s,n,y in zip(ss,notes[k],raw[k],strict=True):
            prefix=M14.dated(s);b=(E.one_line(y["text"]) if k!=E.ZS else y["text"]).encode()
            require(len(prefix.encode())==13 and n==b[:227].decode("utf8","ignore").strip(),"clip")
            sizes.append(len((prefix+n).encode()));clips+=int(len(b)>227)
        require(max(sizes)<=240,"budget")
        for field,z in dict(clip_rate=clips/len(ss),avg_bytes=sum(sizes)/len(ss),max_bytes=max(sizes)).items():
            same(z,wr["methods"][k][field])
    require(cold["private_open_blocked"] is True,"blind")
    same(cold["blocked"],list(map(str,[root/E.GOLD,root/"hot_ref.json",E.SOURCE/E.GOLD,E.SOURCE/"case_scores.json"])))
    for i,j in enumerate(cold["donor"]):
        bank=[a for a,x in enumerate(q) if x["question_type"]==q[i]["question_type"]]
        require(j==bank[bank.index(i)-1] and j!=i,"donor")

def replay(root):
    q=R.read(root/E.PUB);g=R.read(root/E.GOLD);pred=R.read(root/"lme_pred.json")
    hot=R.read(root/"hot_ref.json");n=min(64,len(q))
    same(hot,[pred[E.EN][x["question_id"]] for x in q[:n]])
    judge=R.read(root/"lme_judge.json")
    require(set(pred)==set(E.METHODS) and all(len(z)==len(q) for z in pred.values()),"predictions")
    require(len(judge["rows"])==9*len(q),"verdict count")
    invalid=0;cases=[]
    for i,(x,y) in enumerate(zip(q,g,strict=True)):
        key=x["question_id"];kind=x["question_type"];ab=x["is_abs"]
        require(key==y["question_id"],"misaligned")
        groups=["ALL_500",kind]
        if ab:groups.append("Abstention_30")
        if kind=="single-session-assistant":groups.append("Assistant_56")
        else:
            groups.append("Core_User_444")
            if not ab:
                groups.append("Core_User_NonAbs_414")
                if kind!="single-session-preference":groups.append("Core_Factual_384")
        scores={}
        for j,k in enumerate(E.METHODS):
            v=judge["rows"][j*len(q)+i];ans=pred[k][key]["text"]
            require(v["method"]==k and v["qid"]==key and v["prompt_sha"]==E.A.digest(E.judge_prompt(x,y["answer"],ans)),"judge binding")
            raw=v["output"]["text"];invalid+=int(raw not in ("YES","NO"))
            refusal=int(bool(E.REFUSE.search(ans)));yes=int(raw=="YES")
            a,b=E.words(ans),E.words(y["answer"])
            overlap=sum((Counter(a)&Counter(b)).values())
            hit=bool(b) and any(a[t:t+len(b)]==b for t in range(len(a)-len(b)+1))
            scores[k]=dict(raw_judge=yes,clean_judge=yes if ab or not refusal else 0,contain=float(hit),
                           token_f1=2*overlap/max(1,len(a)+len(b)),refusal_rate=refusal)
        cases.append(dict(qid=key,groups=groups,metrics=scores))
    same(invalid,judge["invalid"]);same(cases,R.read(root/"case_scores.json"))
    rng=np.random.default_rng(171429);results={}
    for group in sorted(set(g for x in cases for g in x["groups"])):
        sub=[x["metrics"] for x in cases if group in x["groups"]];l=len(sub)
        values={k:np.asarray([[x[k][m] for m in E.METRICS] for x in sub],dtype=float) for k in E.METHODS}
        averages={k:dict(zip(E.METRICS,v.mean(axis=0).tolist())) for k,v in values.items()}
        contrast={};idx=rng.integers(l,size=(10000,l))
        for a,b in E.CONTRASTS:
            delta=values[a]-values[b]
            metrics={}
            for j,m in enumerate(E.METRICS):
                samples=delta[:,j][idx].mean(axis=1)
                metrics[m]=dict(delta=float(delta[:,j].mean()),ci95=np.percentile(samples,[2.5,97.5]).tolist())
            contrast[a+" - "+b]=metrics
        results[group]=dict(n=l,means=averages,paired=contrast)
    if len(q)==500:
        for group,num in zip(("ALL_500","Core_User_444","Core_User_NonAbs_414","Core_Factual_384","Assistant_56","Abstention_30"),(500,444,414,384,56,30)):
            same(results[group]["n"],num)
    same(dict(groups=results,hot_cold=dict(n=n,exact=n,max_abs=0.),draws=10000,seed=171429,invalid=invalid),R.read(root/"result.json"))
    return n,invalid

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args();root=args.run_dir.resolve();E.validate_root(root)
    R.libraries()
    p=R.read(root/"protocol.json")
    pids=chain(root,p,args.prepare_only)
    report=prepared(root,p)
    if args.prepare_only:
        print("PREPARE_AUDIT_OK violations=0 overflow=0",report);return
    training(root,p);n,bad=replay(root)
    print(f"AUDIT_OK 7 distinct PIDs {pids} hot/cold={n}/{n} max_abs=0.0 private_open_blocked=true overflow=0 invalid={bad} bootstrap=10000 tiny={p['config']['tiny']}")
if __name__=="__main__":main()
