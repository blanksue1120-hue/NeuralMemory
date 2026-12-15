"""Read-only 1.7B-15 replay. No model generation or writes."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,argparse
import numpy as np
import torch
from collections import Counter,defaultdict
import polish_closeout_15 as M
from polish_closeout_15 import A,H,W,R,T,U,V,B,S,L,require,C10,R13,M14
import audit_multislot_route_a1_09 as Z
from audit_router_hardening_09b import strip_key

def same(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return isinstance(b,(list,tuple)) and len(a)==len(b) and all(same(i,j) for i,j in zip(a,b))
    if isinstance(a,float) or isinstance(b,float):
        return type(a) in (int,float) and type(b) in (int,float) and abs(a-b)<1e-12
    return type(a)==type(b) and a==b

def manifests(root,p,prep):
    schema={
       "prepare":{"protocol.json","private/train_dev.json","private/dev.json","private/additions.json","private/episodes.json",
                  "private/indices.json","private/full.json","private/cases.json","private/gate_candidates.json",
                  "private/open_stress_gold.json","private/c_open_gold.json","cold_input/open_stress.json","cold_input/c_open.json",
                  "cold_input/public_cases.json"},
       "train-components":{"router.jsonl","writer.jsonl","router_summary.json","writer_summary.json","gate_summary.json",
                 "private/gate_evidence.json","cold_input/router.safetensors","cold_input/writer.safetensors",
                 "cold_input/gates_v2.safetensors","cold_input/thresholds_v2.json"},
       "write":{"write_summary.json","hot_ref.json","private/open_traces.json","cold_input/open_notes.json"},
       "interact":{"interact_summary.json","interact_trace.json","interact_hot.json","cold_input/interact_jobs.json",
                   "cold_input/interact_states.safetensors"},
       "cold-eval":{"cold_summary.json","cold_preds.json","open_stress_pred.json","cn_pred.json"},
       "score":{"case_scores.json","result.json"}}
    if p["config"]["tiny"]:
        schema["prepare"].update("cold_input/"+n+".safetensors" for n in
            ("frozen_05b","loop_gates","memkv_adapter","note_lora","v3","v51"))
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



def prepare(root,p):
    c=p["config"]
    require(root.parent==T.RUNS and "1.7B-15" in root.name and p["experiment"]=="1.7B-15","experiment")
    require(same(c,M.config(c["tiny"])) and same(p["router_config"],M.rc(c)) and p["scripts"]==M.scripts(),"code drift")
    require(p["assets"]==M.pins() and p["seals"]==M.SEALS and p["bootstrap"]==M.BOOT,"upstream")
    require(p["official"]==T.OFFICIAL and p["model_files"]==R.model_manifest(Path(p["model_dir"])) and
            (c["tiny"] or p["model_files"]==T.official_pins()),"base")
    require(p["writer_sha256"]==R.digest(M.v51(root,c)) and p["router_sha256"]==R.digest(M.start_router(root,c)),"start")
    require(p["system"]==V.NOTE_SYSTEM_V4 and p["router_system"]==H.ROUTER_SYS and p["budget"]==dict(bytes=80,cap=48),"prompt")
    files,split=M.build(c)
    for k,x in files.items():
        require(A.digest(x)==A.digest(R.read(root/k)),k)
    require(same(split,p["splits"]) and not any(split["checks"].values()) and not split["overflow"],"leak")
    require(A.overview(files["private/episodes.json"])==p["counts"],"banks")
    require(same(p["training"],M.training_data(c,files["private/additions.json"])[0]) and p["allocation"]==M.ALLOC,"pool drift")
    if not c["tiny"]:
        for folder,k in ((M.THIRTEEN,"cold_input/open_stress.json"),(M.FOURTEEN,"cold_input/c_open.json"),(M.TEN,"private/cases.json")):
            require(R.digest(folder/k)==R.digest(root/k),k)
        require(split["sizes"]==[1864,500,288,242],"bank sizes")
    for old,_,new in files["private/additions.json"]["overflow_latest_fix"]:
        vals=[v.split(":")[-1] for v in old.split(";")]
        packed=new.split(";")
        require(len(packed)>=4 and len(new.encode())<=80,"bad pack")
        if len(packed)<=len(vals):
            dropped=len(vals)+1-len(packed)
            require(vals[dropped:]==[z.split(":")[-1] for z in packed[:-1]],"LRU order")
            # Restore the *last* evicted field, never skip over it to fit a shorter one.
            require(len(new.encode())+8+len(vals[dropped-1].encode())>80,"premature eviction")
    print("PREPARE_AUDIT_OK",*p["seals"],split["sizes"],"checks",len(split["checks"]),"violations=0 overflow=0",flush=True)

def router_check(root,p):
    c=M.rc(p["config"])
    state=R.load_file(A.lora(root,"router"))
    s=R.read(root/"router_summary.json")
    require(s["initial"]==p["router_sha256"] and s["base_before"]==s["base_after"] and 0<=s["ce"]<=.01,"router pin")
    require(sum(x.numel() for x in state.values())==s["params"] and (c["tiny"] or s["params"]==8716288),"rank 8")
    dev=R.read(root/"private/train_dev.json")[1]
    logs=[json.loads(v) for v in (root/"router.jsonl").read_text().splitlines()]
    require(len(logs)==c["steps"] and all(r["step"]==i and same(r["lr"],B.learning_rate(i,c)) and np.isfinite(r["loss"]) for i,r in enumerate(logs,1)),"router logs")
    require([v["step"] for v in s["curve"]]==list(range(c["eval_every"],c["steps"]+1,c["eval_every"])),"router cadence")
    for v in s["curve"]:
        ok=[int(x["gold"]==y["text"]) for x,y in zip(dev,v["outputs"],strict=True)]
        scores=dict(base=sum(ok[:480])/480,intro=sum(ok[480:])/24)
        require(same(v["breakdown"],scores) and same(v["accuracy"],sum(scores.values())/2)
                and same(v["accuracy"],logs[v["step"]-1]["dev"]),"router curve")
    best=max(s["curve"],key=lambda x:x["accuracy"])
    require(s["selected_step"]==best["step"] and U.adapter_digest(state)==best["weight_digest"],"router checkpoint")
    return s["base_before"]

def gate_check(root,p):
    s=R.read(root/"gate_summary.json")
    data=R.read(root/"private/gate_evidence.json")
    require(s["sha"]==R.digest(M.gate_file(root)),"gate hash")
    weights=R.load_file(M.gate_file(root))
    for name,curve in s["fit"].items():
        require(sum(t.numel() for k,t in weights.items() if k.startswith(name+"."))==s["parameters"][name]
                and (p["config"]["tiny"] or s["parameters"][name]==266690),"gate width")
        selected={k.split(".",1)[1]:t for k,t in weights.items() if k.startswith(name+".")}
        require(curve["selected_digest"]==U.adapter_digest(selected),"head digest")
        epochs=curve["epochs"]
        require(len(epochs)==p["config"]["epochs"] and min(epochs,key=lambda r:r["dev_bce"])["epoch"]==curve["selected_epoch"],"minimum dev BCE")
        for e in epochs:
            x=np.array(e["logits"])
            y=np.array(data["pools"]["dev"][name+"_labels"])
            require(np.isfinite(x).all() and same(float(np.mean(np.logaddexp(0,x)-x*y)),e["bce64"]),"FP32 BCE")
    for k,count in (("train",160),("dev",48)):
        if p["config"]["tiny"]:count=4
        rows=data["pools"][k]["extra"]
        require(len(rows)==2*count and sum(x["label"] for x in rows)==count*3//2 and
                all(W.fits_v5(x["note"]) and (p["config"]["tiny"] or not x["label"] or x["evidence"] in x["note"]) for x in rows),"gate targets")
    tau,cal=L.calibrate(data["dev_note"],data["dev_mem"],W.thresholds()[1])
    require(same(M.v7(tau),R.read(M.threshold_file(root))) and same(cal,s["calibration"]),"gate calibration")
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
            all(x["step"]==i and np.isfinite(x["loss"]) and same(x["lr"],B.learning_rate(i,c))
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
                    total+=M14.contain(y["answer"]["text"],q["gold"])
                elif k=="d1_avoid_dev":
                    total+=int("避用:"+q["target"].split("避用:")[-1] in t and T.em(y["answer"],q["gold"]))
                elif k=="overflow_latest":
                    total+=int(q["gold"] in t and len(t.split(";"))>=min(len(q["target"].split(";")),4) and T.em(y["answer"],q["gold"]))
                else:
                    correct=t==q["target"] if k=="patches" else q["gold"] in t
                    total+=(int(correct)+T.em(y["answer"],q["gold"]))/2
            scores[k]=total/len(items)
        require(same(v["scores"],scores) and same(sum(scores.values())/5,v["accuracy"]) and same(v["accuracy"],logs[v["step"]-1]["dev"]),"dev score")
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


    audit_signals(root,pred["signals"])

def audit_signals(root,rows):
    tau=R.read(M.threshold_file(root))
    for r in rows:
        old=W.route(r|dict(p_note=r["p_note_v1"],p_mem=r["p_mem_v1"]))
        old["safe_v1"]=old["safety_only_sym"]
        note=not r["empty"] and r["p_note"]>=tau["tau_note_v7"]
        refuse=r["p_mem"]<tau["tau_mem_v7"]
        static=refuse and not r["empty"] and r["h_note"]<r["h_mem"] and (r["p_note"]>=.15 or r["h_mem"]>=tau["tau_hmem_clueless"])
        old["safety_only_sym"]="ANSWER_NOTE" if note else "REVERT_NOTE" if static else "ANSWER_MEMKV"
        dynamic=not r["empty"] and r["p_note"]>=.15 and r["h_note"]<=tau["tau_revert_v7"] and r["h_mem"]>=tau["tau_hmem_clueless"]
        require(r["actions"]==old and r["interactive"]==("ANSWER_NOTE" if note else "ANSWER_MEMKV" if not refuse else "REVERT_NOTE" if dynamic else "ASK_CLARIFY"),"gate action")

def replay(root,p,pids):
    base=training(root,p)
    require(base==router_check(root,p),"base")
    gate_check(root,p)
    write=R.read(root/"write_summary.json")
    cold=R.read(root/"cold_summary.json")
    inter=R.read(root/"interact_summary.json")
    require(cold["private_open_blocked"] and len(cold["blocked"])==6 and len(inter["blocked"])==3,"guard")
    require(base==write["frozen"]["base"] and write["frozen"]==cold["frozen"]==inter["frozen"]==R.read(root/"gate_summary.json")["frozen"],"freeze")
    for k,eps in A.grouped(R.read(root/"private/episodes.json")).items():
        audit_bank(root,k,eps,write["banks"][k])
    hot=R.read(root/"hot_ref.json")
    require(len(hot)==64 and A.digest(hot)==A.digest(R.read(root/f"{A.HOT_BANK}_pred.json")["signals"][:64]),"64 exact")
    for ts,t,x in zip(R.read(root/"private/open_traces.json"),R.read(root/"cold_input/open_notes.json"),R.read(root/"cold_input/c_open.json"),strict=True):
        old="无"
        require(len(ts)==len(x["turns"]),"CN count")
        for v in ts:old=Z.trace_note(old,v)
        require(old==t,"CN carry")
    trace=R.read(root/"interact_trace.json")
    tickets=R.read(M.TEN/"private/tickets.json")
    byid={x["cid"]:x for x in tickets}
    require(inter["simulator_pid"] not in pids and inter["simulator_pid"]==trace["simulator"]["pid"] and
            same(inter["simulator_checks"],C10.simulator_self_checks(tickets)),"simulator")
    jobs=R.read(root/"cold_input/interact_jobs.json")
    bank=R.load_file(root/"cold_input/interact_states.safetensors")
    require(len(bank)==6 and all(len(x)==len(jobs["notes"]) and x.dtype==torch.bfloat16 for x in bank.values()) and
            all(W.fits_v5(n) for n in jobs["notes"]),"interaction storage")
    out=R.read(root/"cold_preds.json")["signals"]
    require(len(out)==len(jobs["jobs"]) and A.digest(out[:min(len(out),64)])==A.digest(R.read(root/"interact_hot.json")),"loop parity")
    audit_signals(root,out)
    for tr,x,pl in zip(trace["rows"],R.read(root/"private/cases.json"),jobs["plan"],strict=True):
        require(tr["cid"]==x["cid"]==pl["cid"],"ticket pairing")
        trigger=tr["trigger"]
        if trigger["mode"]=="IN_SLOT":
            row=trigger|dict(empty=trigger["note"]=="无")
            act=M.decision_v2(T.POLICIES[-1],row,R.read(M.threshold_file(root)),W.thresholds()[1])
            require(trigger["act_sym"]==act and trigger["trigger_sym"]==(act=="ASK_CLARIFY"),"interaction threshold")
        else:require(trigger["trigger_sym"],"unresolved")
        if not x["control"]:
            for tag,q in tr["asks"].items():
                require(same(C10.simulate_reply(q,byid[x["cid"]]),tr["sim"][tag]),"simulator response")
    return inter["simulator_pid"]

def bootstrap(pairs,seed):
    rng=np.random.default_rng(seed)
    groups=defaultdict(lambda:defaultdict(list))
    for bank,pair,a,b in pairs:groups[bank][pair].append(a-b)
    num=np.zeros(10000)
    den=np.zeros(10000)
    for clusters in groups.values():
        sums=np.array([sum(x) for x in clusters.values()])
        sizes=np.array([len(x) for x in clusters.values()])
        for j in range(0,10000,500):
            ix=rng.integers(len(sums),size=(500,len(sums)))
            num[j:j+500]+=sums[ix].sum(1)
            den[j:j+500]+=sizes[ix].sum(1)
    a,b=zip(*[(r[2],r[3]) for r in pairs])
    return dict(n=len(a),current=sum(a)/len(a),baseline=sum(b)/len(b),delta=(sum(a)-sum(b))/len(a),
                ci95=np.percentile(num/den,[2.5,97.5]).tolist())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    R.libraries()
    root=args.run_dir.resolve()
    p=R.read(root/"protocol.json")
    pids=manifests(root,p,args.prepare_only)
    prepare(root,p)
    if args.prepare_only:return
    sim=replay(root,p,pids)
    raw=M.raw_scores(root)
    require(same(raw,R.read(root/"case_scores.json")),"case scores")
    result=R.read(root/"result.json")
    require(same(result,dict(zones=M.summarize(raw,bootstrap),bootstrap=M.BOOT,hot_cold=dict(exact=64,max_abs=0.),
            detection=A.detection(raw["legacy"]),write_accuracy=A.write_accuracy(root),raw_detection=H.raw_detection(root))),"results/CI")
    require(len(pids)==6,"distinct phases")
    print("AUDIT_OK: 6 distinct PIDs; simulator",sim,"hot/cold=64/64 max_abs=0.0 private_open_blocked=true 4 x 10000 paired draws tiny",p["config"]["tiny"])

if __name__=="__main__":main()

