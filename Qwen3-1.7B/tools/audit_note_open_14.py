"""Read-only 1.7B-14 reconstruction, provenance checks and paired resampling."""
import sys
sys.dont_write_bytecode=True
import argparse,json,re
from pathlib import Path
from collections import Counter,defaultdict
import torch
import numpy as np
import note_open_14 as M
from note_open_14 import A,H,W,R,T,U,V,B,S,L,require,CT,LT
import audit_multislot_route_a1_09 as Z
from audit_router_hardening_09b import strip_key

def manifests(root,p,prep):
    schema={
        "prepare":{"protocol.json","private/episodes.json","private/full.json","private/indices.json",
                   "private/additions.json","private/dev.json","private/kd_holdout.json","private/c_open_gold.json",
                   "private/longmemeval_gold.json","cold_input/c_open.json","cold_input/longmemeval.json"},
        "train-writer":{"cold_input/writer.safetensors","writer.jsonl","writer_summary.json"},
        "write":{"write_summary.json","hot_ref.json","private/open_traces.json","cold_input/open_notes.json"},
        "cold-eval":{"cold_summary.json","cn_pred.json","lme_pred.json"},
        "judge-lme":{"lme_judge.json"},"score":{"case_scores.json","result.json"}}
    if p["config"]["tiny"]:
        schema["prepare"].update("cold_input/"+n+".safetensors" for n in
            ("frozen_05b","loop_gates","memkv_adapter","note_lora","router","v51"))
        schema["prepare"].update("tiny_model/"+n for n in
            ("chat_template.jinja","config.json","generation_config.json","model.safetensors","SHA256SUMS.txt",
             "special_tokens_map.json","tokenizer.json","tokenizer_config.json"))
    for k in p["counts"]:
        schema["write"].update([f"private/{k}_trace.json",f"cold_input/{k}.json",f"cold_input/{k}.safetensors"])
        schema["cold-eval"].add(k+"_pred.json")
    prior={}
    seen=set()
    pids=set()
    for phase in M.PHASES:
        if prep and not (root/f"{phase}.manifest.json").exists():
            break
        m=W.verify_stage(root,phase)
        require(m["pid"] not in pids and m["previous"]==prior and m["seconds"]>0,"PID/manifest ancestry")
        require(not seen.intersection(m["files"]) and set(m["files"])==schema[phase],"stage files "+phase)
        seen.update(m["files"])
        pids.add(m["pid"])
        prior[phase]=R.digest(root/f"{phase}.manifest.json")
    require("prepare" in prior and seen|{k+".manifest.json" for k in prior}==
            {x.relative_to(root).as_posix() for x in root.rglob("*") if x.is_file()},"unsealed files")
    return pids

def verify_prepare(root,p):
    c=p["config"]
    tiny=c["tiny"]
    require("1.7B-14" in root.name and p["experiment"]=="1.7B-14" and c==M.config(tiny),"configuration")
    require(p["scripts"]==M.scripts() and p["assets"]==M.pins() and p["seals"]==M.SEALS,"upstream")
    require(p["official"]==T.OFFICIAL and p["system"]==V.NOTE_SYSTEM_V4 and
            p["budget"]==dict(bytes=80,cap=48) and p["bootstrap"]==M.BOOT and p["allocation"]==M.ALLOC,"protocol")
    R.verify(M.THIRTEEN,M.P13)
    official=T.official_pins()
    require(p["model_files"]==R.model_manifest(Path(p["model_dir"])) and (tiny or p["model_files"]==official),"base files")
    require(p["judge_files"]==(p["model_files"] if tiny else M.judge_files()),"judge snapshot")
    require(p["corpus"]==M.corpus() and len(p["corpus"])==20,"raw corpora")
    require(p["writer_sha256"]==R.digest(M.v51(root,c)) and p["router_sha256"]==R.digest(M.router(root,c)),"frozen paths")
    if not tiny:
        require(p["memkv"]["hashes"]==B.PIN and p["writer_sha256"]==H.P09["cold_input/writer.safetensors"]
                and p["router_sha256"]==M.P13["cold_input/router.safetensors"],"checkpoint bindings")
    rows,refs,indices=H.source_cases(tiny)
    require(rows==R.read(root/"private/episodes.json") and refs==R.read(root/"private/full.json") and
            indices==R.read(root/"private/indices.json") and p["counts"]==A.overview(rows) and len(p["counts"])==16,"sealed cases")
    files,rep=M.build(c)
    for f,x in files.items():
        # The training API uses tuple transitions. JSON persists them as arrays.
        disk=R.read(root/f)
        require(A.digest(x)==A.digest(disk) and json.loads(json.dumps(x,ensure_ascii=False))==disk,"rebuild "+f)
    require(rep==p["splits"] and not any(rep["checks"].values()) and rep["entities"]==192,"overlap")
    extra=files["private/additions.json"]
    stats,_=M.training_data(c,extra)
    require(stats==p["training"] and all(s["max_bytes"]<=80 and not s["overflow"] for s in stats.values()),"budget")
    require({k:len(v) for k,v in extra.items()}==dict(kdconv_roll=6000,open_mrc_roll=2500,
            overflow_latest_fix=1200,real_chatter_keep=600),"extra pool sizes")
    require(all(y=="=" and old!="无" and M.R13.is_pure_chatter(t[0]) for old,t,y in extra["real_chatter_keep"]),"skip")
    dev=files["private/dev.json"]
    require(list(map(len,dev.values()))==[40,32,24,24] and all(W.fits_v5(x["old"]) and W.fits_v5(x.get("target","="))
            for v in dev.values() for x in v),"dev budget")
    kd=files["private/kd_holdout.json"]
    src=M.kd_data()
    require(len(set(x["entity"] for x in kd))==len(kd)==192 and
            set(Counter((x["source"],x["bank"]) for x in kd).values())=={32},"KD split")
    catalog=defaultdict(set)
    lookup={}
    for d,i,ms in src["test"]:
        lookup[d,i]=ms
        for m in ms:
            for e,a,v in M.triples(m):
                catalog[a].add(v)
    for x in kd:
        ms=lookup[x["source"],x["idx"]]
        triple=x["entity"],x["attr"],x["original"]
        facts=[t for m in ms for t in M.triples(m)]
        require(triple in facts and len(facts)>=2 and 3<=len(x["turns"])<=8 and x["answer"] in "".join(x["turns"]),"KD support")
        if x["bank"]==M.CN[1]:
            require(x["answer"] in catalog[x["attr"]] and x["answer"] not in "".join(m["message"] for m in ms),"counterfactual")
    q=files["cold_input/c_open.json"]
    lm=files["cold_input/longmemeval.json"]
    require(len({x["question"] for x in q})==len(q) and Counter(x["bank"] for x in q)=={k:6 if tiny else 96 for k in M.CN} and
            all(set(x)=={"case_id","bank","turns","question"} for x in q),"C_OPEN public")
    require(len(lm)==(12 if tiny else 500) and all("answer" not in x and
            ("sessions_full_text" in x)==(x["question_type"]==M.ASSIST) for x in lm),"LME public")
    print("PREPARE_AUDIT_OK",*p["seals"],"legacy",len(indices),"C_OPEN",len(q),"LME",len(lm),
          "KD_entities=192 checks",len(rep["checks"]),"violations=0 overflow=0",flush=True)

def training(root,p):
    c=p["config"]
    s=R.read(root/"writer_summary.json")
    state=R.load_file(A.lora(root,"writer"))
    require(s["base_before"]==s["base_after"] and (c["tiny"] or s["base_before"]==T.OFFICIAL),"base drift")
    require(s["params"]==sum(x.numel() for x in state.values()) and (c["tiny"] or s["params"]==17432576)
            and s["initial"]==U.adapter_digest(R.load_file(M.v51(root,c))),"private clone")
    require(all(k.endswith((".A",".B")) and t.dtype==torch.float32 and torch.isfinite(t).all()
            and t.shape[0 if k.endswith(".A") else 1]==16 for k,t in state.items()),"LoRA schema")
    require(0<=s["ce"]<=.01 and s["probe"]["initial"]["no_lora_diff"]==0 and
            all(x["fast_decode_exact_match"]==1 and x["gen_cap"]==48 for x in s["probe"].values()),"probes")
    logs=[json.loads(line) for line in (root/"writer.jsonl").read_text().splitlines()]
    require(len(logs)==c["steps"] and s["counts"]=={k:v*c["steps"] for k,v in M.ALLOC.items()} and
            all(x["step"]==i and np.isfinite(x["loss"]) and x["lr"]==B.learning_rate(i,c)
                for i,x in enumerate(logs,1)),"fit schedule")
    dev=R.read(root/"private/dev.json")
    require([x["step"] for x in s["curve"]]==list(range(c["eval_every"],c["steps"]+1,c["eval_every"])),"cadence")
    for v in s["curve"]:
        scores={}
        for k,items in dev.items():
            total=0
            for q,y in zip(items,v["outputs"][k],strict=True):
                t=q["old"]
                require(len(q["turns"])==len(y["trace"]),"dev length")
                for step in y["trace"]:
                    t=Z.trace_note(t,step)
                if k=="chatter_keep":
                    total+=int(t==q["old"] and y["trace"][-1]["noop_skip"])
                elif k=="kdconv_dev":
                    total+=M.contain(y["answer"]["text"],q["gold"])
                else:
                    correct=t==q["target"] if k=="patches" else q["gold"] in t
                    total+=(int(correct)+T.em(y["answer"],q["gold"]))/2
            scores[k]=total/len(items)
        require(v["scores"]==scores and sum(scores.values())/4==v["accuracy"]==logs[v["step"]-1]["dev"],"dev score")
    best=max(s["curve"],key=lambda v:(v["accuracy"],-v["step"]))
    require(s["selected_step"]==best["step"] and best["weight_digest"]==U.adapter_digest(state),"selection")
    return s["base_before"]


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
    for tag in ("writer",):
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
            info["storage"]==M.storage(dirs,src["notes"],size),"state footprint")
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
    require(len(pred["signals"])==len(expected),"request count")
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
    archive=R.read(M.THIRTEEN/"case_scores.json")
    cases=R.read(root/"case_scores.json")
    indices=R.read(root/"private/indices.json")
    groups=defaultdict(list)
    metrics=[mode+"/"+m for mode in (A.LEARN,A.FLAT) for m in ("note","memkv",*A.DUAL)]
    labels=[m+" V6+v3 - "+base for m in metrics for base in ("V5.1+v3","Oracle(V6)")]
    for case,j in zip(cases,indices,strict=True):
        old=archive[j]
        require(all(old[k]==case[k] for k in ("bank","pair","side","shape","answerable","target")),"V5.1 pairing")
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
        rng=np.random.default_rng(171409)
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




def judge_digest():
    """Reproduce frozen_digest in sorted named-parameter order, without a GPU model."""
    from hashlib import sha256
    from safetensors import safe_open
    from contextlib import ExitStack
    paths=R.read(M.QWEN4B/"model.safetensors.index.json")["weight_map"]
    require("lm_head.weight" not in paths and R.read(M.QWEN4B/"config.json")["tie_word_embeddings"],"judge tying")
    h=sha256()
    with ExitStack() as stack:
        shards={f:stack.enter_context(safe_open(M.QWEN4B/f,framework="pt",device="cpu")) for f in set(paths.values())}
        for name,f in sorted(paths.items()):
            tensor=shards[f].get_tensor(name).to(torch.bfloat16)
            h.update(f"{name}:{tuple(tensor.shape)}:{tensor.dtype}\n".encode())
            h.update(memoryview(tensor.contiguous().reshape(-1).view(torch.uint8).numpy()))
    return h.hexdigest()

def audit_predictions(root,p):
    cn=R.read(root/"cold_input/c_open.json")
    lm=R.read(root/"cold_input/longmemeval.json")
    ss=M.streams(lm)
    notes=R.read(root/"cold_input/open_notes.json")
    traces=R.read(root/"private/open_traces.json")
    require(traces["base"]==R.read(root/"cold_summary.json")["frozen"]["base"],"open writer")
    require(set(notes)==set(CT[2:5]+LT[2:5]) and set(traces["steps"])==set(notes)-{LT[2]},"open branches")
    for k,seqs in traces["steps"].items():
        for x,seq,note in zip(ss if k in LT else cn,seqs,notes[k],strict=True):
            require(len(seq)==len(x["turns"]),"turn replay")
            old="无"
            for record in seq:
                old=Z.trace_note(old,record)
            require(note==old,"note mismatch")
    for session,y,t in zip(ss,traces["zs"],notes[LT[2]],strict=True):
        prefix=M.dated(session)
        require(len(y["ids"])<=72 and len((prefix+t).encode())<=240 and
                t==M.clip_utf8(y["text"],240-len(prefix.encode())),"zs budget")
    cp=R.read(root/"cn_pred.json")
    lp=R.read(root/"lme_pred.json")
    require(set(cp)==set(CT) and all(len(v)==len(cn) for v in cp.values()),"CN cases")
    for k in LT:
        require(set(lp[k])=={q["question_id"] for q in lm if k!=LT[5] or q["question_type"]==M.ASSIST}
                and all(1<=len(v["ids"])<=48 for v in lp[k].values()),"LME cases")
    judge=R.read(root/"lme_judge.json")
    tiny=p["config"]["tiny"]
    require(len(judge["rows"])==(62 if tiny else 2556) and judge["files"]==p["judge_files"]
            and re.fullmatch("[0-9a-f]{64}",judge["weights"]),"judge assets")
    tk=R.AutoTokenizer.from_pretrained(p["model_dir"] if tiny else M.QWEN4B,local_files_only=True)
    for (k,q,prompt),v in zip(M.judge_jobs(root),judge["rows"],strict=True):
        ids=v["output"]["ids"]
        text=tk.decode(ids,skip_special_tokens=True).strip()
        require((v["method"],v["qid"],v["prompt_sha"])==(k,q,A.digest(prompt)) and 1<=len(ids)<=6
                and v["output"]["text"]==(text.replace(" ","") if tiny else text),"judge alignment")
    if tiny:
        require(judge["weights"]==traces["base"],"tiny judge fingerprint")
    else:
        require(judge["weights"]==judge_digest(),"4B judge fingerprint")
    return sum(r["output"]["text"] not in ("YES","NO") for r in judge["rows"])

def audit_open(root,result):
    # Independently resample with count weights and aggregate by question.
    groups=M.metrics(root)
    require(set(groups)==set(result),"QA groups")
    for k,rows in groups.items():
        cn=k.startswith("C_OPEN")
        n=len(rows)
        methods=set.intersection(*(set(r) for r in rows))
        out=result[k]
        require(n==out["n"] and set(out["means"])==methods,"denominator")
        fields=("em","contain","char_f1") if cn else ("judge_acc","contain","token_f1")
        for tag in methods:
            vals=[r[tag] for r in rows]
            means={f:sum(r[f] for r in vals)/n for f in fields}
            if "steps" in vals[0]:
                means["mean_bytes"]=sum(r["bytes"] for r in vals)/n
                means["noop_rate"]=sum(r["skips"] for r in vals)/sum(r["steps"] for r in vals)
            if not cn:
                den=sum(r["abs_n"] for r in vals)
                means["abs_acc"]=sum(r["abs_hit"] for r in vals)/den if den else None
            require(means==out["means"][tag],"means "+k)
        labels={}
        tags=CT if cn else LT
        for baseline in tags[:4]:
            for field in fields:
                labels[tags[4]+" - "+baseline+"/"+field]=[r[tags[4]][field]-r[baseline][field] for r in rows]
        require(set(labels)==set(out["contrasts"]),"contrast coverage")
        rng=np.random.default_rng(171411 if cn else 171413)
        x=np.array(list(labels.values())).T
        results=[]
        for _ in range(10):
            mult=np.zeros((1000,n),dtype=np.float64)
            np.add.at(mult,(np.arange(1000)[:,None],rng.integers(n,size=(1000,n))),1)
            results.append(mult@x/n)
        ci=np.percentile(np.vstack(results),[2.5,97.5],axis=0)
        for j,label in enumerate(labels):
            y=out["contrasts"][label]
            require(abs(y["delta"]-x[:,j].mean())<1e-12 and
                    np.allclose(y["ci95"],ci[:,j],atol=1e-12,rtol=0),"QA CI "+label)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-dir",required=True,type=Path)
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    root=args.run_dir.resolve()
    R.libraries()
    p=R.read(root/"protocol.json")
    ids=manifests(root,p,args.prepare_only)
    verify_prepare(root,p)
    if args.prepare_only:
        return
    w,c=[R.read(root/(s+"_summary.json")) for s in ("write","cold")]
    require(len(ids)==6 and w["frozen"]==c["frozen"] and c["private_open_blocked"] and
            c["blocked"]==["episodes.json","full.json","case_scores.json","hot_ref.json"],"blind isolation")
    require(training(root,p)==c["frozen"]["base"],"reader drift")
    if not p["config"]["tiny"]:
        require(w["frozen"]==R.read(M.THIRTEEN/"write_summary.json")["frozen"],"13 drift")
    for k,eps in A.grouped(R.read(root/"private/episodes.json")).items():
        audit_bank(root,k,eps,w["banks"][k])
    result=R.read(root/"result.json")
    hot=R.read(root/"hot_ref.json")
    require(len(hot)==64 and hot==R.read(root/f"{A.HOT_BANK}_pred.json")["signals"][:64]
            and result["hot_cold"]==dict(exact=64,max_abs=0.),"hot/cold")
    cases=R.read(root/"case_scores.json")
    require(cases==M.records(root) and result["write_accuracy"]==A.write_accuracy(root) and
            result["detection"]==A.detection(cases) and result["raw_detection"]==H.raw_detection(root),"legacy")
    for k,rows in A.groups(cases).items():
        require(result["legacy"][k]=={m:sum(x["metrics"][m] for x in rows)/len(rows)
                for m in set.intersection(*(set(x["metrics"]) for x in rows))},"bank score")
    verify_paired(root,result)
    invalid=audit_predictions(root,p)
    audit_open(root,result["open"])
    print("AUDIT_OK: 6 distinct PIDs; hot/cold=64/64 max_abs=0.0; private_open_blocked=true; overflow=0;",
          "3 x 10000 paired draws; invalid judge outputs",invalid,"tiny",p["config"]["tiny"])

if __name__=="__main__":
    main()
