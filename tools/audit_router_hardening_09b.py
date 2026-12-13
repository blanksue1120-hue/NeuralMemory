"""Read-only reconstruction of the 09b router, sealed factorial comparison and paired intervals."""
import sys
sys.dont_write_bytecode=True
import argparse, json, re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path.cwd()/"tools"))
import router_hardening_09b as H
import audit_multislot_route_a1_09 as Z
from router_hardening_09b import A,R,V,U,B,S,T,W,L,require


def manifests(root,prep):
    previous={}
    seen=set()
    pids=set()
    for phase in H.PHASES[:1] if prep else H.PHASES:
        m=W.verify_stage(root,phase)
        require(m["previous"]==previous and m["pid"] not in pids and m["seconds"]>0,"process chain")
        pids.add(m["pid"])
        require(not seen.intersection(m["files"]),"overwritten files")
        seen.update(m["files"])
        previous[phase]=R.digest(root/f"{phase}.manifest.json")
    if not prep:
        expected=seen|{f"{k}.manifest.json" for k in previous}
        require(expected=={x.relative_to(root).as_posix() for x in root.rglob("*") if x.is_file()},"unsealed outputs")
    return pids


def strip_key(text):
    t=text.strip()
    return t[1:-1].strip() if len(t)>1 and t[0]+t[-1] in ("[]","【】") else t


def verify_prepare(root,p):
    c=p["config"]
    require(p["experiment"]=="1.7B-09b" and c==H.config(c["tiny"]) and H.scripts()==p["scripts"],"script/config")
    require(p["assets"]==H.pins() and p["official"]==T.OFFICIAL,"pinned upstream")
    official=T.official_pins()
    require(R.model_manifest(Path(p["model_dir"]))==p["model_files"] and
            (c["tiny"] or p["model_files"]==official),"model bytes")
    R.verify(W.FOUR,S.SEALED_EVAL_02|V.V3_SEAL)
    R.verify(W.SEVEN,W.P07)
    R.verify(A.EIGHT,A.P08)
    R.verify(H.NINE,H.P09)
    require(p["seals"]==H.SEALS and p["budget"]==dict(bytes=80,cap=48)
            and p["bootstrap"]==dict(draws=10000,seed=170909,cluster="mirror trajectory pair",strata="bank"),"protocol")
    require(p["writer_sha256"]==R.digest(H.writer_path(root,c)) and p["router_rank"]==8 and p["router_alpha"]==16,"LoRA")
    if not c["tiny"]:
        require(c["steps"]==800 and c["batch_size"]==16 and c["lr"]==.00015 and c["eval_every"]==200,"fit plan")
        require(p["writer_sha256"]==H.P09["cold_input/writer.safetensors"],"writer not frozen")
        R.verify(root,{k:H.P09[k] for k in ("private/episodes.json","private/full.json")})
        require(p["memkv"]["hashes"]==B.PIN and p["memkv"]["source"]==str(T.RUNS/"1.7B-02b-full-1600"),"memkv")
    rows,full,ix=H.source_cases(c["tiny"])
    require(rows==R.read(root/"private/episodes.json") and full==R.read(root/"private/full.json") and
            ix==R.read(root/"private/v1_indices.json") and ix==sorted(set(ix)),"source ordering")
    require(p["rows"]==A.digest(rows) and p["counts"]==A.overview(rows) and len(p["counts"])==16,"exam alignment")
    if not c["tiny"]:
        require(ix==list(range(1864)),"missing questions")
    # Check structural cleaning against every archived question. Scope markers and public
    # question text must survive, while answer wrappers cannot enter the router.
    for e in R.read(H.NINE/"private/episodes.json"):
        for q in e["questions"]:
            src=q["question"]
            core=H.router_question_core(src)
            require(core and "规则：" not in core and "（候选：" not in core and "只输出" not in core,"rule injection")
            require(re.findall("【[^】]+】",src)==re.findall("【[^】]+】",core),"scope loss")
    for probe in (" 【 示例 】 "," [示例] "," 示例 ","引导示例","示例后缀"):
        require(H.SlotRouter.normalized(probe,[],False)==strip_key(probe),"forbidden key substitution")
    pools=[list(H.router_samples_v2(dev)) for dev in (False,True)]
    for label,items in zip(("train","dev"),pools):
        stats=p["router"][label]
        require(H.distribution(items)==stats and stats["n"]==(10000 if label=="train" else 300),"sample inventory")
        require(.30<=stats["default_writes"]/stats["writes"]<=.35 and stats["overflow"]==0,"default balance")
        expected={"default","page","place","report","transition","warning_fact","warning_meta","skip",
                  "retrieve","alias","reuse","create","missing","ambiguous","ordinary","default_read","wrapped"}
        require(set(stats["counts"])==expected,"coverage")
        answers={}
        for r in items:
            key=r["gold"]
            inp=A.router_prompt(r["keys"],r["text"],r["read"])
            require(answers.setdefault(inp,key)==key,"inconsistent supervision")
            require(1<=V.official_size(key)[1]<=6,"token budget")
            if r["read"]:
                require(key in r["keys"]+[A.MISS,A.AMB] and
                        (r["keys"]!=[A.DEFAULT] or key==A.DEFAULT),"invalid read")
                if r["kind"]=="wrapped":
                    require("「" in r["text"] and "\n" in r["text"],"fake wrapper absent")
                    require(H.router_question_core(r["text"])==r["text"].splitlines()[-1].split("：",1)[1],
                            "wrapper swallowed the actual question")
            elif r["kind"] in ("skip","warning_meta"):
                require(key=="=","meta")
            elif r["kind"] in ("page","place","report","transition","default"):
                require(key==A.DEFAULT,"incidental")
            else:
                require((key in r["text"] or r["kind"]=="alias" and key[:2] in r["text"]) and
                        key in A.lex(H.DEV if label=="dev" else H.TRAIN)[1],"unclean slot")
    checks=H.split_checks(*pools)
    require(checks==p["splits"] and not any(n for g in checks["checks"].values() for n in g.values()),"overlap")
    for k in p["counts"]:
        require(all(pool+"/exam_"+k in checks["checks"] for pool in ("router_train_v2","router_dev_v2")),"omitted bank")
    print("PREPARE_AUDIT_OK",*p["seals"],"questions",len(ix),"comparisons",len(checks["checks"]),
          "violations=0 overflow=0",flush=True)


def training(root,p):
    c=p["config"]
    rec=R.read(root/"router_summary.json")
    state=R.load_file(A.lora(root,"router"))
    require(rec["base_before"]==rec["base_after"] and (c["tiny"] or rec["base_before"]==T.OFFICIAL),"base")
    require(0<=rec["ce"]<=.01 and sum(x.numel() for x in state.values())==rec["params"]
            and (c["tiny"] or rec["params"]==8716288),"router fit")
    for key,x in state.items():
        require(key.endswith((".A",".B")) and x.dtype==torch.float32 and torch.isfinite(x).all()
                and x.shape[0 if key.endswith(".A") else 1]==8,"r=8")
    logs=[json.loads(s) for s in (root/"router.jsonl").read_text(encoding="utf8").splitlines()]
    require(len(logs)==c["steps"] and all(r["step"]==i and np.isfinite(r["loss"]) and
            r["lr"]==B.learning_rate(i,c) for i,r in enumerate(logs,1)),"optimizer log")
    dev=list(H.router_samples_v2(True))
    require([v["step"] for v in rec["curve"]]==list(range(c["eval_every"],c["steps"]+1,c["eval_every"])),"dev cadence")
    for v in rec["curve"]:
        acc=defaultdict(list)
        for q,y in zip(dev,v["outputs"],strict=True):
            hit=int(y["text"]==q["gold"])
            acc[q["kind"]].append(hit)
            if q["kind"] in ("alias","reuse","create","retrieve","missing","ambiguous"):
                acc["multi"].append(hit)
            if q["kind"] in ("page","place","report","transition"):
                acc["incidental"].append(hit)
        scores={k:sum(a)/len(a) for k,a in acc.items()}
        exact=sum(y["text"]==q["gold"] for q,y in zip(dev,v["outputs"]))/len(dev)
        log=logs[v["step"]-1]
        require(v["breakdown"]==log["breakdown"]==scores and exact==v["accuracy"]==log["dev"],"dev recompute")
    best=max(rec["curve"],key=lambda v:(v["accuracy"],-v["step"]))
    require(best["step"]==rec["selected_step"] and best["weight_digest"]==U.adapter_digest(state),"selection")
    return rec["base_before"]


def audit_bank(root,k,eps,info):
    src=R.read(root/f"cold_input/{k}.json")
    trace=R.read(root/f"private/{k}_trace.json")
    pred=R.read(root/f"{k}_pred.json")
    require(set(src)=={"queries","dirs","notes"},"cold schema")
    qs=src["queries"]
    require(qs==A.public(eps,src["dirs"]),"public fields")
    for log,e in zip(trace["log"],eps,strict=True):
        require(len(log)==len(e["turns"]),"turn count")
        for y in log:
            raw=strip_key(y["raw"]["text"])
            require(y["key"]==("=" if raw in ("",A.AMB,A.MISS) else raw),"write command")
    dirs,units=A.plans(eps,trace["log"])
    require(dirs==src["dirs"] and len(units)==info["unique_streams"],"directory replay")
    for tag in ("writer","v5"):
        for u,seq,note in zip(units,trace["traces"][tag],src["notes"][tag],strict=True):
            require(len(u["turns"])==len(seq),"wrong slot")
            old=u["seed"] or "无"
            for record in seq:
                old=Z.trace_note(old,record)
            require(old==note and len(note.encode())<=80,"final note")
    bank=W.bank(root,k)
    require(len(bank)==6 and all(v.dtype==torch.bfloat16 and len(v)==len(units) for v in bank.values()),"matrix rows")
    size=sum(t[0].numel()*2 for t in bank.values())
    require(size==info["state_bytes"] and info["disk"]==W.state_path(root,k).stat().st_size and
            info["storage"]==A.storage(dirs,src["notes"],size),"state footprint")
    del bank
    expected={}
    for mode in A.MODES:
        for q,raw,out in zip(qs,pred["router"],pred["selected"],strict=True):
            require(raw["routing_input"]==H.router_question_core(q["question"]),"wrong router prompt")
            d=dirs[q["row"]][mode]
            key={A.FLAT:A.DEFAULT,A.ORACLE:q["oracle"],A.LEARN:strip_key(raw["text"])}[mode]
            if key not in d and key!=A.AMB:
                key=A.MISS
            y=out[mode]
            require(key==y["key"],"route")
            if key in d:
                slot=d[key]
                rid=expected.setdefault((q["question"],slot["index"]),len(expected))
                require(slot["write_count"]>0 and y["index"]==slot["index"] and y["rid"]==rid,"single slot")
            else:
                require(y["index"] is None and "rid" not in y,"missing leaked")
    require(len(pred["signals"])==len(pred["v5"])==len(expected),"request count")
    cut,old=W.thresholds()
    for s in pred["signals"]:
        actions={"05b_router":"ANSWER_NOTE" if s["p_old"]>=old["tau_router"] else "ANSWER_MEMKV"}
        for suffix,tag in (("","05b"),("_v6","sym")):
            hit=s["p_old"]>=old["tau_router"] if not suffix else s["p_note"]>=cut["tau_note_v6"]
            action="ANSWER_MEMKV"
            if not s["empty"] and hit:
                action="ANSWER_NOTE"
            elif s["p_mem"]<cut["tau_mem"+suffix] and not s["empty"] and s["h_note"]<s["h_mem"]:
                action="REVERT_NOTE"
            actions["safety_only_"+tag]=action
        require(actions==s["actions"] and s["interactive"]==L.decision(T.POLICIES[-1],s,cut,old),"frozen decisions")



def verify_paired(root,result):
    archive=R.read(H.NINE/"case_scores.json")
    cases=R.read(root/"case_scores.json")
    indices=R.read(root/"private/v1_indices.json")
    groups=defaultdict(list)
    metrics=["router_exact","raw_exact"]+[A.LEARN+"/"+m for m in A.METHODS]
    labels=[m+" v2 - "+base for m in metrics for base in ("v1","oracle")]
    for case,j in zip(cases,indices,strict=True):
        old=archive[j]
        require(all(old[k]==case[k] for k in ("bank","pair","side","shape","answerable","target")),"v1 pairing")
        ds=[]
        for m in metrics:
            v=case["metrics"][m]
            oracle=case["metrics"][A.ORACLE+"/"+m.split("/")[-1]] if "/" in m else 1
            ds.extend([v-old["metrics"][m],v-oracle])
        for key in ("all",case["bank"],case["bank"]+"/"+case["shape"]):
            groups[key].append((case["bank"],case["pair"],ds))
    require(set(groups)==set(result["paired"]),"CI coverage")
    for key,items in groups.items():
        g=result["paired"][key]
        require(g["n"]==len(items) and set(g["contrasts"])==set(labels),"CI comparisons")
        rng=np.random.default_rng(170909)
        draws=np.zeros((10000,len(labels)+1),dtype=np.int64)
        npairs=0
        for k in dict.fromkeys(r[0] for r in items):
            subset=[(pair,ds) for bank,pair,ds in items if bank==k]
            ids=list(dict.fromkeys(pair for pair,_ in subset))
            npairs+=len(ids)
            r=rng.integers(len(ids),size=(10000,len(ids)))
            mult=np.zeros_like(r)
            np.add.at(mult,(np.arange(10000)[:,None],r),1)
            blocks=np.zeros((len(ids),len(labels)+1),dtype=np.int64)
            for pair,ds in subset:
                blocks[ids.index(pair)]+=ds+[1]
            draws+=mult@blocks
        require(g["pairs"]==npairs,"mirror count")
        for j,label in enumerate(labels):
            obs=sum(r[-1][j] for r in items)/len(items)
            ci=np.percentile(draws[:,j]/draws[:,-1],[2.5,97.5]).tolist()
            require(g["contrasts"][label]==dict(delta=obs,ci95=ci),"paired CI "+key+" "+label)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    root=args.run_dir.resolve()
    R.libraries()
    pids=manifests(root,args.prepare_only)
    p=R.read(root/"protocol.json")
    verify_prepare(root,p)
    if args.prepare_only:
        return
    w,c=[R.read(root/f"{name}_summary.json") for name in ("write","cold")]
    require(w["frozen"]==c["frozen"] and c["private_open_blocked"] and
            c["blocked"]==["episodes.json","full.json","case_scores.json","hot_ref.json"],"isolation")
    require(training(root,p)==c["frozen"]["base"],"frozen reader")
    if not p["config"]["tiny"]:
        require(w["frozen"]==R.read(H.NINE/"write_summary.json")["frozen"],"09 reader drift")
    for bank,eps in A.grouped(R.read(root/"private/episodes.json")).items():
        audit_bank(root,bank,eps,w["banks"][bank])
        if bank in (*A.NEW,"S2"):
            require(set(c["banks"][bank]["lazy"])==set(T.POLICIES[1:]),"lazy timing")
    Z.audit_score(root,p)
    result=R.read(root/"result.json")
    require(result["write"]==w["banks"] and result["read"]==c["banks"] and
            result["v1_sha256"]==H.P09["case_scores.json"] and result["fixture_only"]==p["config"]["tiny"],"telemetry")
    for k,command in ((A.ABS,A.MISS),("S2",A.AMB)):
        ys=[q["key"] for e in R.read(root/"private/episodes.json") if e["bank"]==k for q in e["questions"]]
        out=R.read(root/f"{k}_pred.json")["router"]
        d=result["raw_detection"][k]
        require(d["command"]==command,"raw command")
        for pos,rate in ((True,"tar"),(False,"far")):
            rates=[r["text"]==command for y,r in zip(ys,out,strict=True) if (y==command)==pos]
            require(sum(rates)/len(rates)==d[rate],"raw detection")
    verify_paired(root,result)
    print(f"AUDIT_OK: {len(pids)} distinct PIDs; hot/cold=64/64 max_abs=0.0; private_open_blocked=true; "
          f"overflow=0; 10000 mirror-cluster draws (v2-v1, v2-oracle); tiny={p['config']['tiny']}")


if __name__=="__main__":
    main()

