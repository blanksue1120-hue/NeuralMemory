"""Read-only reconstruction of the v3 router, sealed factorial comparison and paired intervals."""
import sys
sys.dont_write_bytecode=True
import argparse, json, re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path.cwd()/"tools"))
import router_open_13 as H
from audit_router_hardening_09b import audit_bank
import audit_multislot_route_a1_09 as Z
from router_hardening_09b import A,R,V,U,B,S,T,W,L,require


def manifests(root,prep):
    protocol=R.read(root/"protocol.json")
    expected_files={
        "prepare":{"protocol.json","private/episodes.json","private/full.json","private/train_dev.json",
                   "private/v2_indices.json","private/open_stress_gold.json","cold_input/open_stress.json"},
        "train-router":{"cold_input/router.safetensors","router.jsonl","router_summary.json"},
        "write":{"write_summary.json","hot_ref.json"},
        "cold-eval":{"cold_summary.json","open_stress_pred.json"},
        "score":{"case_scores.json","result.json"}}
    if protocol["config"]["tiny"]:
        expected_files["prepare"].update("cold_input/"+n+".safetensors" for n in
            ("frozen_05b","loop_gates","memkv_adapter","note_lora","router_v2_fixture","writer"))
        expected_files["prepare"].update("tiny_model/"+n for n in
            ("chat_template.jinja","config.json","generation_config.json","model.safetensors","SHA256SUMS.txt",
             "special_tokens_map.json","tokenizer.json","tokenizer_config.json"))
    for bank in protocol["counts"]:
        expected_files["write"].update((f"cold_input/{bank}.json",f"cold_input/{bank}.safetensors",f"private/{bank}_trace.json"))
        expected_files["cold-eval"].add(f"{bank}_pred.json")
    previous={}
    seen=set()
    pids=set()
    for phase in H.PHASES[:1] if prep else H.PHASES:
        m=W.verify_stage(root,phase)
        require(set(m["files"])==expected_files[phase],"unexpected stage content "+phase)
        require(m["previous"]==previous and m["pid"] not in pids and m["seconds"]>0,"process chain")
        pids.add(m["pid"])
        require(not seen.intersection(m["files"]),"overwritten files")
        seen.update(m["files"])
        previous[phase]=R.digest(root/f"{phase}.manifest.json")
    if not prep or not (root/'train-router.manifest.json').exists():
        expected=seen|{f"{k}.manifest.json" for k in previous}
        require(expected=={x.relative_to(root).as_posix() for x in root.rglob("*") if x.is_file()},"unsealed outputs")
    return pids


def strip_key(text):
    t=text.strip()
    return t[1:-1].strip() if len(t)>1 and t[0]+t[-1] in ("[]","【】") else t


def verify_prepare(root,p):
    c=p["config"]
    require(p["experiment"]=="1.7B-13" and c==H.config(c["tiny"]) and H.scripts()==p["scripts"],"script/config")
    require(p["assets"]==H.pins() and p["official"]==T.OFFICIAL,"pinned upstream")
    official=T.official_pins()
    require(R.model_manifest(Path(p["model_dir"]))==p["model_files"] and
            (c["tiny"] or p["model_files"]==official),"model bytes")
    R.verify(W.FOUR,S.SEALED_EVAL_02|V.V3_SEAL)
    R.verify(W.SEVEN,W.P07)
    R.verify(A.EIGHT,A.P08)
    R.verify(H.NINE,H.P09)
    R.verify(H.NINEB,H.P09B)
    require(p["seals"]==H.SEALS and p["budget"]==dict(bytes=80,cap=48)
            and p["bootstrap"]==dict(draws=10000,seed=171309,cluster="mirror trajectory pair",strata="bank"),"protocol")
    require(p["writer_sha256"]==R.digest(H.writer_path(root,c)) and p["router_rank"]==8 and p["router_alpha"]==16,"LoRA")
    if not c["tiny"]:
        require(c["steps"]==1200 and c["batch_size"]==16 and c["lr"]==.00015 and c["eval_every"]==200,"fit plan")
        require(p["writer_sha256"]==H.P09["cold_input/writer.safetensors"],"writer not frozen")
        R.verify(root,{k:H.P09[k] for k in ("private/episodes.json","private/full.json")})
        require(p["memkv"]["hashes"]==B.PIN and p["memkv"]["source"]==str(T.RUNS/"1.7B-02b-full-1600"),"memkv")
    rows,full,ix=H.source_cases(c["tiny"])
    require(rows==R.read(root/"private/episodes.json") and full==R.read(root/"private/full.json") and
            ix==R.read(root/"private/v2_indices.json") and ix==sorted(set(ix)),"source ordering")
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
    checks=check_data(root,p)
    for k in p["counts"]:
        require(all(pool+"/exam_"+k in checks["checks"] for pool in ("router_train_v2","router_dev_v2")),"omitted bank")
    print("PREPARE_AUDIT_OK",*p["seals"],"questions",len(ix),"comparisons",len(checks["checks"]),
          "violations=0 overflow=0",p["router"]["train"]["n"],p["router"]["dev"]["n"],p["open_counts"],flush=True)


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
    dev=H.router_samples_v3(True)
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



def check_data(root,p):
    tiny=p["config"]["tiny"]
    require(p["corpus"]==H.corpus_hashes() and len(p["corpus"])==13,"offline sources")
    require(p["open_bootstrap"]==dict(draws=10000,seed=171313) and p["router_system"]==H.ROUTER_SYS,"open plan")
    pools=[H.router_samples_v3(i) for i in (False,True)]
    require(R.read(root/"private/train_dev.json")==pools,"training data")
    samples,gold=H.stress(tiny)
    require(samples==R.read(root/"cold_input/open_stress.json") and
            gold==R.read(root/"private/open_stress_gold.json"),"open data")
    counts=Counter(x["bank"] for x in samples)
    require(counts==p["open_counts"]==dict(zip(H.BANKS,[10]*5 if tiny else [100,100,60,120,120])),"open sizes")
    require(len({r["case_id"] for r in samples})==len(samples) and
            all(set(r)=={"case_id","bank","keys","text","read"} for r in samples),"blind schema")
    exposure=set()
    for i,rows in enumerate([*pools,H.additions(2,tiny)]):
        n=(10000,300,0)[i]
        if i<2:
            stats=p["router"][("train","dev")[i]]
            require(H.distribution(rows)==stats and len(rows)==(15250,480)[i],"train/dev reconstruction")
        sub=rows[n:]
        counts=Counter(r["kind"] for r in sub)
        expected=((1400,400,1200,900,250,450,250,400),(40,16,40,24,8,20,16,16),
                  (10,2,10,6,4,4,4,10) if tiny else (100,24,100,80,40,48,48,60))[i]
        names="kdconv_fact_default kdconv_fact_scoped real_chatter_skip open_topic_prefix_default open_topic_read".split()
        actual=[counts[k] for k in names]+[sum(counts["dir_"+k] for k in group) for group in
              (("create","reuse","alias"),("retrieve","missing","wrapped"))]+[counts["anaphoric_meta_skip"]]
        require(tuple(actual)==expected and sum(actual)==len(sub),"added bucket balance")
        chatter=Counter(r["source"] for r in sub if r["kind"]=="real_chatter_skip")
        require(chatter==dict(NC=expected[2]//2,KD=expected[2]//2),"chatter sources")
        for kind in names[:2]:
            sizes=[sum(r["kind"]==kind and r["source"]==d for r in sub) for d in H.DOM]
            require(max(sizes)-min(sizes)<=1,"KD domain balance")
        allowed={k:set(v) for k,v in H.pools()[H.SPLITS[i]].items()}
        for r in sub:
            if r["raw"]:
                raw=r["raw"]
                require(raw in allowed[r["source"]] and raw in r["text"] and T.canon(raw) not in exposure,"raw overlap")
                exposure.add(T.canon(raw))
                if r["kind"]=="real_chatter_skip":
                    require(H.is_pure_chatter(raw) and r["gold"]=="=","invalid skip")
            if r["kind"].startswith("dir_"):
                require(r["gold"]==A.MISS or r["gold"] in H.VOC[i][2],"directional key")
                if r["read"]:
                    require((r["gold"]==A.MISS)==(r["kind"]=="dir_missing"),"read label")
    checks=H.split_checks_v3(*pools,gold)
    require(checks==p["splits"] and checks["violations"]==0 and
            not any(n for g in checks["checks"].values() for n in g.values()),"overlap")
    return checks

def verify_open(root,result):
    queries=R.read(root/"cold_input/open_stress.json")
    gold=R.read(root/"private/open_stress_gold.json")
    pred=R.read(root/"open_stress_pred.json")
    require(set(pred)=={"v2","v3"} and set(result)=={"O_ALL",*H.BANKS},"comparison scope")
    groups=defaultdict(list)
    for q,g,y,z in zip(queries,gold,pred["v2"],pred["v3"],strict=True):
        vector=[]
        for r in (y,z):
            require(r["case_id"]==q["case_id"]==g["case_id"] and
                    r["routing_input"]==(H.router_question_core(q["text"]) if q["read"] else q["text"]),"router copy")
            key=strip_key(r["text"])
            if q["read"]:
                if key not in q["keys"] and key!=A.AMB:
                    key=A.MISS
            elif key in ("",A.AMB,A.MISS):
                key="="
            vector.extend([int(r["text"]==g["gold"]),int(key==g["gold"])])
        for name in ("O_ALL",q["bank"]):
            groups[name].append(vector)
    for name,rows in groups.items():
        n=len(rows)
        data=np.array(rows)
        rng=np.random.default_rng(171313)
        indices=rng.integers(n,size=(10000,n))
        require(result[name]["n"]==n,"open n")
        for j,metric in enumerate(("raw_exact","norm_exact")):
            for k,tag in enumerate(("v2","v3")):
                require(result[name][tag][metric]==sum(r[j+2*k] for r in rows)/n,"open exact")
            d=data[:,2+j]-data[:,j]
            ci=np.percentile(d[indices].sum(axis=1)/n,[2.5,97.5]).tolist()
            require(result[name]["v3 - v2"][metric]==dict(delta=float(d.sum()/n),ci95=ci),"open bootstrap")
def verify_paired(root,result):
    archive=R.read(H.NINEB/"case_scores.json")
    cases=R.read(root/"case_scores.json")
    indices=R.read(root/"private/v2_indices.json")
    groups=defaultdict(list)
    metrics=["router_exact","raw_exact"]+[A.LEARN+"/"+m for m in A.METHODS]
    labels=[m+" v3 - "+base for m in metrics for base in ("v2","oracle")]
    for case,j in zip(cases,indices,strict=True):
        old=archive[j]
        require(all(old[k]==case[k] for k in ("bank","pair","side","shape","answerable","target")),"v2 pairing")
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
        rng=np.random.default_rng(171309)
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
            result["v2_sha256"]==H.P09B["case_scores.json"] and result["fixture_only"]==p["config"]["tiny"],"telemetry")
    for k,command in ((A.ABS,A.MISS),("S2",A.AMB)):
        ys=[q["key"] for e in R.read(root/"private/episodes.json") if e["bank"]==k for q in e["questions"]]
        out=R.read(root/f"{k}_pred.json")["router"]
        d=result["raw_detection"][k]
        require(d["command"]==command,"raw command")
        for pos,rate in ((True,"tar"),(False,"far")):
            rates=[r["text"]==command for y,r in zip(ys,out,strict=True) if (y==command)==pos]
            require(sum(rates)/len(rates)==d[rate],"raw detection")
    verify_paired(root,result)
    verify_open(root,result["open_stress"])
    print(f"AUDIT_OK: {len(pids)} distinct PIDs; hot/cold=64/64 max_abs=0.0; private_open_blocked=true; "
          f"overflow=0; 10000 mirror-cluster draws (v3-v2, v3-oracle; 10000 open pairs); tiny={p['config']['tiny']}")


if __name__=="__main__":
    main()
