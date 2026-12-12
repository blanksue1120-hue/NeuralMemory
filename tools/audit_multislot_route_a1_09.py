"""Read-only audit for A1. No fitting, inference, calibration or artifact rewriting."""
import sys
sys.dont_write_bytecode=True
import argparse, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
import multislot_route_a1_09 as A
from multislot_route_a1_09 import R,W,T,U,B,S,V,L,require


def manifests(root,prepare_only):
    stages=A.PHASES[:1] if prepare_only else A.PHASES
    prior,seen,pids={},{},set()
    for name in stages:
        manifest=W.verify_stage(root,name)
        require(manifest["previous"]==prior and manifest["pid"] not in pids and manifest["seconds"]>0,"chain or PID")
        pids.add(manifest["pid"])
        prior[name]=R.digest(root/f"{name}.manifest.json")
        require(not seen.keys()&manifest["files"].keys(),"nonexclusive files")
        seen.update(manifest["files"])
    if not prepare_only:
        expected=set(seen)|{f"{k}.manifest.json" for k in stages}
        require(expected=={f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file()},"unsealed files")
    return pids


def check_prepare(root,p):
    c=p["config"]
    require(p["experiment"]=="1.7B-09" and c==A.config(c["tiny"]) and A.scripts()==p["scripts"],"code/config")
    require(p["assets"]==A.pins() and p["official"]==T.OFFICIAL,"frozen assets")
    model=T.official_pins()
    require(p["model_files"]==R.model_manifest(Path(p["model_dir"])) and (c["tiny"] or p["model_files"]==model),"weights")
    require(p["seals"]==["SEALED_EVAL_02_MATCH","SEALED_LEGACY_03_MATCH","SEALED_B4_03B_MATCH","SEALED_07_MATCH","SEALED_08_MATCH"],"seals")
    R.verify(W.FOUR,S.SEALED_EVAL_02|V.V3_SEAL)
    R.verify(W.SEVEN,W.P07)
    R.verify(A.EIGHT,A.P08)
    require(p["bootstrap"]==dict(draws=10000,seed=170909,cluster="mirror trajectory pair",strata="bank") and
            p["budget"]==dict(bytes=80,cap=48) and p["full_min"]==.85,"protocol drift")
    split=A.inventory_checks(c)
    require(split==p["splits"] and all(not any(v.values()) for v in split["checks"].values()),"split violation")
    require(A.writer_pool(c)[0]==p["training"] and all(not v["overflow"] and v["max_bytes"]<=80
            for v in p["training"].values()),"replay budget")
    for dev in (False,True):
        rs=list(A.router_samples(dev))
        ws=list(A.patches(dev))
        require(A.digest(rs)==p["router_dev" if dev else "router_train"] and
                A.digest(ws)==p["writer_dev" if dev else "writer_patch"],"training set")
        for x in rs:
            require(1<=V.official_size(x["gold"])[1]<=6 and (not x["read"] or x["gold"] in x["keys"]+[A.MISS,A.AMB]),"route target")
        for x in ws:
            require(len(x["old"].encode())<=80 and len(x["target"].encode())<=80 and x["gold"] in x["target"],"patch")
            if x["kind"]=="avoid":
                require(" 避用:"+x["gold"] in x["target"] and ":避用" not in x["target"],"polarity")
            if x["kind"]=="replace":
                require("日常记录" not in x["target"] and "习惯:" not in x["target"],"stale key")
    rows=R.read(root/"private/episodes.json")
    require(A.digest(rows)==p["rows"] and rows==A.test_rows(c) and A.overview(rows)==p["counts"],"case lineage")
    if not c["tiny"]:
        require(sum(p["counts"].values())==1864 and [p["counts"][k] for k in A.NEW]==[72,48,48,48],"size")
    for bank,eps in A.grouped(rows).items():
        if bank in A.NEW:
            for a,b in zip(eps[::2],eps[1::2],strict=True):
                require(a["pair"]==b["pair"] and a["writes"]==b["writes"] and (a["side"],b["side"])==(0,1),"pair")
                for x,y in zip(a["questions"],b["questions"],strict=True):
                    require(x["question"]==y["question"] and x["key"]==y["key"] and
                            (x["gold"]!=y["gold"] if x["key"]!=A.MISS else x["gold"]==y["gold"]==None),"mirror")
            for e in eps:
                if bank==A.H:
                    require(sorted(Counter(e["writes"]).values())==[6,6,6],"crowding")
                    for a in S.TOPICS:
                        require(len({v["value"] for v in e["meta"] if v["attr"]==a})==3,"topic collision")
                if bank==A.TRUST:
                    require({q["gold"] for q in e["questions"]}=={"采信","核实"},"polarity")
                if bank==A.ABS:
                    require(sum(q["key"]==A.MISS for q in e["questions"])==1,"absent balance")
    print("PREPARE_AUDIT_OK",*p["seals"],"comparisons",len(split["checks"]),"violations=0 overflow=0",flush=True)


def audit_training(root,p,tag):
    c=p["config"]
    rec=R.read(root/f"{tag}_summary.json")
    router=tag=="router"
    steps=c["router_steps" if router else "steps"]
    logs=[json.loads(t) for t in (root/f"{tag}.jsonl").read_text().splitlines()]
    require([x["step"] for x in logs]==list(range(1,steps+1)) and all(np.isfinite(x["loss"]) for x in logs),"steps")
    require(rec["base_before"]==rec["base_after"] and (c["tiny"] or rec["base_before"]==T.OFFICIAL),"frozen")
    require(0<=rec["ce"]<=1e-2 and (router or rec["probe"]["initial"]["no_lora_diff"]==0),"CE")
    state=R.load_file(A.lora(root,tag))
    require(rec["params"]==sum(w.numel() for w in state.values()) and
            (c["tiny"] or rec["params"]==(8716288 if router else 17432576)),"size")
    for k,v in state.items():
        require(k.endswith((".A",".B")) and v.dtype==torch.float32 and torch.isfinite(v).all()
                and v.shape[0 if k.endswith(".A") else 1]==(8 if router else 16),"rank")
    if not router:
        for x in rec["probe"].values():
            require(x["fast_decode_exact_match"]==1 and x["gen_cap"]==48 and x["controlled_active_widths"]==[3,2,1],"fast parity")
    dev=list(A.router_samples(True) if router else A.patches(True))
    require([v["step"] for v in rec["curve"]]==[i for i in range(1,steps+1) if i%c["eval_every"]==0 or i==steps],"curve")
    for v in rec["curve"]:
        n=len(dev)
        if router:
            score=sum(y["text"]==x["gold"] for x,y in zip(dev,v["outputs"],strict=True))/n
        else:
            score=sum(T.em(y,x["gold"]) for x,y in zip(dev,v["outputs"],strict=True))/n
            exact=sum(y[-1]["text"]==x["target"] for x,y in zip(dev,v["trace"],strict=True))/n
            require(v["reader"]==score and v["exact"]==exact,"writer dev")
            score=(score+exact)/2
        require(score==v["accuracy"]==logs[v["step"]-1]["dev"],"dev criterion")
    best=max(rec["curve"],key=lambda x:x["accuracy"])
    require(best["step"]==rec["selected_step"] and best["weight_digest"]==U.adapter_digest(state),"checkpoint")
    return rec["base_before"]


def trace_note(old,record):
    require(record["input_turns"]==1 and 1<=len(record["ids"])<=48,"stream/cap")
    fields=record["raw"].split(";")
    if record["cap_hit"]:
        require(len(record["ids"])==48,"cap")
        fields.pop()
    while fields:
        tail=fields[-1].strip()
        if tail and not tail.endswith((":","：","�")) and tail.count("(")==tail.count(")") and tail.count("[")==tail.count("]"):
            break
        fields.pop()
    while fields and len(";".join(fields).strip().encode())>80:
        fields.pop()
    expected=old if record["noop_skip"] else (";".join(fields).strip() or old)
    require(expected==record["text"] and len(expected.encode())==record["bytes"]<=80,"80-byte carry")
    return expected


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
            raw=y["raw"]["text"].strip()
            require(y["key"]==("=" if raw in ("",A.AMB,A.MISS) else raw),"write command")
    dirs,units=A.plans(eps,trace["log"])
    require(dirs==src["dirs"] and len(units)==info["unique_streams"],"directory replay")
    for tag in ("writer","v5"):
        for u,seq,note in zip(units,trace["traces"][tag],src["notes"][tag],strict=True):
            require(len(u["turns"])==len(seq),"wrong slot")
            old=u["seed"] or "无"
            for record in seq:
                old=trace_note(old,record)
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
            d=dirs[q["row"]][mode]
            key={A.FLAT:A.DEFAULT,A.ORACLE:q["oracle"],A.LEARN:raw["text"].strip()}[mode]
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


def audit_score(root,p):
    rows=R.read(root/"case_scores.json")
    result=R.read(root/"result.json")
    require(rows==A.records(root) and len(rows)==sum(p["counts"].values()),"per-case labels")
    require(result["write_accuracy"]==A.write_accuracy(root) and result["bootstrap"]==p["bootstrap"],"write metrics")
    require(set(result["summary"])==set(A.groups(rows)),"groups")
    for k,subset in A.groups(rows).items():
        bank=result["summary"][k]
        pairs=list(dict.fromkeys(x["pair"] for x in subset))
        require(len(pairs)==bank["pairs"] and bank["n"]==len(subset),"bootstrap unit")
        metrics=sorted(set.intersection(*(set(x["metrics"]) for x in subset)))
        mat=np.array([[r["metrics"][m] for m in metrics] for r in subset],dtype=np.int64)
        require(dict(zip(metrics,mat.mean(0)))==bank["means"],"means")
        # Resample entire mirrored trajectory blocks via multiplicities, including both query roles.
        rng=np.random.default_rng(170909)
        draws=rng.integers(len(pairs),size=(10000,len(pairs)))
        counts=np.zeros_like(draws)
        np.add.at(counts,(np.arange(len(draws))[:,None],draws),1)
        rid=[pairs.index(x["pair"]) for x in subset]
        w=counts[:,rid]
        totals=w@mat
        denom=w.sum(axis=1)
        require(len(bank["ci"])==len(A.contrasts()),"missing contrasts")
        for a,b in A.contrasts():
            diff=(totals[:,metrics.index(a)]-totals[:,metrics.index(b)])/denom
            require(np.array_equal(np.percentile(diff,[2.5,97.5]),bank["ci"][a+" - "+b]),"CI")
    for name,d in result["detection"].items():
        key,method=name.split("/")
        sub=[x for x in rows if x["bank"]==key]
        for flag,rate,count in ((True,"far","negative"),(False,"tar","positive")):
            selected=[x["routes"][method] for x in sub if x["answerable"]==flag]
            target="ASK" if method=="flat_sym" else A.MISS if key==A.ABS else A.AMB
            require(len(selected)==d[count] and selected.count(target)/len(selected)==d[rate],"TAR/FAR")
    hot=R.read(root/"hot_ref.json")
    require(len(hot)==64 and hot==R.read(root/f"{A.HOT_BANK}_pred.json")["signals"][:64] and
            result["hot_cold"]==dict(exact=64,max_abs=0.),"hot/cold exact")
    if not p["config"]["tiny"]:
        for bank in (A.H,A.TRUST,A.ABS+"/present",A.OPEN):
            require(result["summary"][bank]["means"]["FullComp"]>=.85,bank+" gate")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    root=args.run_dir.resolve()
    R.libraries()
    pids=manifests(root,args.prepare_only)
    p=R.read(root/"protocol.json")
    check_prepare(root,p)
    if args.prepare_only:
        return
    w,c=[R.read(root/f"{k}_summary.json") for k in ("write","cold")]
    require(c["private_open_blocked"] and w["frozen"]==c["frozen"],"cold isolation")
    for tag in ("router","writer"):
        require(audit_training(root,p,tag)==w["frozen"]["base"],"frozen base mismatch")
    if not p["config"]["tiny"]:
        require(w["frozen"]==R.read(A.EIGHT/"write_summary.json")["frozen"],"unfrozen")
    for bank,eps in A.grouped(R.read(root/"private/episodes.json")).items():
        audit_bank(root,bank,eps,w["banks"][bank])
    audit_score(root,p)
    print(f"AUDIT_OK: {len(pids)} distinct PIDs; fast_decode_exact_match=1.0; hot/cold=64/64 max_abs=0.0; "
          f"private_open_blocked=true; overflow=0; 10000 mirror-cluster bootstrap draws; tiny={p['config']['tiny']}")


if __name__=="__main__":
    main()

