"""Independent read-only audit for 1.7B-08."""
import sys
sys.dont_write_bytecode = True
import learned_80b_note_08 as W
from learned_80b_note_08 import R, S, B, D, T, U, V, L, require
from pathlib import Path
import argparse
import itertools
import numpy as np
import torch


def audit_prepare(root,p):
    c = p["config"]
    require(c==W.config(c["tiny"]) and W.CAP==48 and p["budget"]==dict(bytes=80,gen_cap=48,token_filter=False),"config")
    require(p["assets"]==W.sources() and p["scripts"]==W.scripts() and p["official"]==T.OFFICIAL,"pins")
    official = T.official_pins()
    require(R.model_manifest(Path(p["model_dir"]))==p["model_files"] and
            (c["tiny"] or p["model_files"]==official),"model weights")
    R.verify(W.FOUR,S.SEALED_EVAL_02 | V.V3_SEAL)
    R.verify(W.SEVEN,W.P07)
    require(W.NOTE_SYSTEM_V4=="极简中文便签更新器。不变回=，否则<=80B：" and
            U.official_tokenizer().encode("=",add_special_tokens=False)==[28],"system")
    data = W.datasets(c)
    split,evals,dev = W.split_report(c,data)
    require(split==p["separation"] and not any(v for row in split["comparisons"].values() for v in row.values()),"leakage")
    for k,v in dev.items():
        require(v==R.read(root/f"private/{k}.json"),f"dev {k}")
    for k,v in evals.items():
        require(v==p["evaluation"][k] and v["max_bytes"]<=80 and not v["overflow"],f"eval {k}")
    require(p["evaluation"]["stress_07_initial"]["n"]==240 and
            all(len((e["seed"] or "无").encode())<=80 for e in R.read(W.SEVEN/"private/cases.json")),"07 seeds")
    for task,episodes in data.items():
        count = max_b = max_t = above = 0
        for seq in episodes:
            prev = "无"
            for event,(bucket,stage,(old,turns,target),text) in zip(seq,W.windows(seq),strict=True):
                require(turns==(event["text"],) and prev==old and target==("=" if old==text!="无" else text),"transition")
                if bucket in ("chat","wait","scope_intro","scope_outro"):
                    require(target==("无" if old=="无" else "="),"noise")
                if bucket in ("correct","tail","settled","ban"):
                    require(event["entity"] in text and "(近" not in text,"pragmatic update")
                if event.get("scope"):
                    require("["+event["scope"]+"]" in text,"scope")
                b,t = V.official_size(target)
                count += 1
                max_b,max_t = max(b,max_b),max(t,max_t)
                above += t>24
                prev = text
        summary = p["training"][task]
        require((count,max_b,max_t,above)==tuple(summary[k] for k in ("n","max_bytes","max_tokens","above24"))
                and max_b<=80 and not summary["overflow"],"target budget")
    require(p["training"]["open_compact"]["above24"]>0,"long-note coverage")
    require(len(W.diagnostic())==48 and all(x["question"]==y["question"] and x["gold"]!=y["gold"]
            for x,y in zip(W.diagnostic()[::2],W.diagnostic()[1::2])),"diagnostic mirrors")
    print("PREPARE_AUDIT_OK",*p["seal"],"comparisons",len(split["comparisons"]),"violations=0 overflow=0",flush=True)


def audit_train(root,p):
    summary = R.read(root/"train_summary.json")
    c = p["config"]
    R.verify(root,summary["sha256"])
    require(summary["base_before"]==summary["base_after"] and (c["tiny"] or
            (summary["base_before"]==T.OFFICIAL and summary["trainable_parameters"]==17432576)),"base or trainable count")
    for v in (summary["initial_probe"],summary["selected_probe"]):
        require(v["fast_decode_exact_match"]==1 and v["gen_cap"]==48 and v["controlled_active_widths"]==[3,2,1],"decode")
    require(summary["initial_probe"]["no_lora_diff"]==0 and
            0<=summary["initial_probe"]["teacher_loss_full_logits_ce_max_abs"]<=.01,"loss slice")
    logs = [W.json.loads(line) for line in (root/"train_log.jsonl").read_text(encoding="utf8").splitlines()]
    curve = [item["validation"] for item in logs if "validation" in item]
    require(len(logs)==c["steps"] and curve==summary["curve"] and
            [v["step"] for v in curve]==[s for s in range(1,c["steps"]+1) if s%c["eval_every"]==0 or s==c["steps"]],"curve")
    gold = {k:v[2] for k,v in U.validation_inputs(root).items()}
    for k in ("dev_scoped","dev_compact"):
        gold[k]=[a for x in R.read(root/f"private/{k}.json") for a in x["gold"]]
    for v in curve:
        acc=[]
        for k,answers in gold.items():
            d = v[k]
            audit_traces(d["traces"])
            hits=sum(S.normalize(a)==b for a,b in zip(d["predictions"],answers,strict=True))
            acc.append(hits/len(answers))
            require(acc[-1]==d["accuracy"],"dev metric")
        require(len(acc)==4 and v["selection_score"]==sum(acc)/4,"selection accuracy")
    best = max(curve,key=lambda v:v["selection_score"])
    require(best["step"]==summary["selected_step"] and best["lora_tensor_sha256"]==summary["selected_lora_tensor_sha256"]
            ==U.adapter_digest(R.load_file(W.selected_path(root,c))),"selected checkpoint")
    return summary


def audit_traces(traces,cap=48,initial=None):
    for i,seq in enumerate(traces):
        old = initial[i] if initial else "无"
        for row in seq:
            ids,raw = row["ids"],row["raw"]
            text = row["text"]
            require(len(text.encode())==row["bytes"]<=80 and len(ids)==row["gen_tokens"]<=cap,"generated overflow")
            if row["noop_skip"]:
                require(text==old and len(ids)==1 and raw=="=","keep")
            elif cap==48:
                fields=raw.split(";")
                if row["cap_hit"]:
                    require(len(ids)==48,"false cap")
                    fields.pop()
                while fields:
                    tail=fields[-1].strip()
                    if tail and not tail.endswith(("：",":","�")) and tail.count("[")==tail.count("]") and tail.count("(")==tail.count(")"):
                        break
                    fields.pop()
                while len(";".join(fields).strip().encode())>80:
                    fields.pop()
                require(text==(";".join(fields).strip() or old),"V5 trimmed a complete field")
            old=text


def audit_write(root,p,train):
    t = R.read(root/"private/traces.json")
    notes = R.read(root/"cold_input/notes.json")
    streams,qs,cases = W.banks(p["config"])
    require(qs==R.read(root/"cold_input/questions.json"),"blind questions")
    frozen=R.read(root/"write_summary.json")["frozen"]
    cold=R.read(root/"cold_summary.json")
    require(cold["private_open_blocked"] and frozen==cold["frozen"] and frozen["base"]==train["base_after"],"frozen reader")
    for k in qs:
        states=W.bank(root,k)
        require(len(states)==6 and all(x.dtype==torch.bfloat16 and len(x)==len(streams[k]) for x in states.values()),"states")
        if not p["config"]["tiny"] and k in (*V.MIRRORED,W.STRESS):
            original=W.SEVEN/"cold_input/states.safetensors" if k==W.STRESS else W.FOUR/f"cold_input/memkv_bf16_{k}.safetensors"
            require(all(torch.equal(v,R.load_file(original)[str(i)]) for i,v in states.items()),"source state changed")
    for k in V.SUITES:
        for method in (W.ZERO,W.TURN):
            tr=t[k][method]
            audit_traces(tr)
            require(W.final(tr)==notes[k][method] and list(map(len,tr))==list(map(len,streams[k])),"rollout")
    audit_traces(t[W.DIAG])
    require(notes[W.DIAG]==dict(initial=[s[0]["text"] for s in t[W.DIAG]],final=W.final(t[W.DIAG])),"diagnostic")
    tickets = {e["iid"]:e for e in R.read(W.SEVEN/"private/simulator.json")}
    for key in (W.OLD,W.FIX,W.NEW):
        tr=t[W.STRESS][key]
        cap=24 if key==W.OLD else 48
        audit_traces(tr["base"],cap)
        initial=[x["seed"] or seq[-1]["text"] for x,seq in zip(cases,tr["base"],strict=True)]
        ids=tr["index"]
        require(ids==[i for i,x in enumerate(cases) if x["bank"]==T.BANKS[-1] or x["shape"] in T.FORCED],"intervention")
        audit_traces(tr["reply"],cap,[initial[i] for i in ids])
        new=initial.copy()
        scopes=[None]*len(cases)
        for j,i in enumerate(ids):
            ticket=tickets[cases[i]["iid"]]
            require(len(ticket["own"])==len(tr["reply"][j]),"reply turns")
            new[i]=tr["reply"][j][-1]["text"]
            scopes[i]=ticket["scopes"][0]
        require(notes[W.STRESS][key]==dict(initial=initial,final=new,scope=scopes),"stress note transfer")
    hot=R.read(root/"hot_ref.json")
    require(len(hot)==64 and hot==R.read(root/"blind.json")[B.A][W.TURN][:64],"token or score mismatch")


def audit_results(root,p):
    # Rebuild cases from the sealed answers, then independently perform the paired resampling
    # using one scalar series per contrast instead of the producer's matrix reduction.
    cases = R.read(root/"case_scores.json")
    require(W.measured(root)==cases,"case scoring")
    out=R.read(root/"result.json")
    require(out["hot_cold"]==dict(exact=64,max_abs=0.0),"hot summary")
    stats=out["stats"]
    groups=W.defaultdict(list)
    for r in cases:
        groups[r["bank"]].append(r)
        groups[r["bank"]+"/"+r["shape"]].append(r)
    require(set(groups)==set(stats),"missing breakdown")
    for name,items in groups.items():
        result=stats[name]
        n=len(items)
        keys=set.intersection(*(set(x["metrics"]) for x in items))
        require(set(result["means"])==keys and result["n"]==n,"metric coverage")
        for key in keys:
            require(abs(np.mean([x["metrics"][key] for x in items])-result["means"][key])<1e-10,"mean")
        clusters=W.defaultdict(list)
        for item in items:
            clusters[item["pair"]].append(item)
        require(len(clusters)==result["clusters"],"mirror clusters")
        strata=W.defaultdict(list)
        for group in clusters.values():
            strata[tuple(sorted(x["shape"] for x in group))].append(group)
        rng=np.random.default_rng(170808)
        ix={k:rng.choice(len(strata[k]),size=(10000,len(strata[k]))) for k in sorted(strata)}
        require(set(result["paired"])=={a+" - "+b for a,b in W.contrasts(items[0]["bank"])},"contrasts")
        for label,cell in result["paired"].items():
            a,b=label.split(" - ")
            dist=np.zeros(10000)
            for k,units in strata.items():
                diff=np.asarray([sum(x["metrics"][a]-x["metrics"][b] for x in unit) for unit in units])
                dist += diff[ix[k]].sum(axis=1)
            require(np.allclose(np.percentile(dist/n,[2.5,97.5]),cell["ci95"],rtol=0,atol=1e-12)
                    and abs(result["means"][a]-result["means"][b]-cell["delta"])<1e-12,"bootstrap")
    for key in (W.D1,W.D2):
        d=stats[W.DIAG+"/"+key]
        require(d["n"]==24 and (p["config"]["tiny"] or d["means"]["FullComp"]>=.85),key)
    if not p["config"]["tiny"]:
        require(len(cases)==1696,"official coverage")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    R.libraries()
    root=args.run_dir.resolve()
    phases=W.PHASES[:1] if args.prepare_only else W.PHASES
    hashes={}
    pids=set()
    files=set()
    for phase in phases:
        m=W.verify_stage(root,phase)
        require(m["previous"]==hashes and not files.intersection(m["files"]),"stage chain")
        files.update(m["files"])
        hashes[phase]=R.digest(root/(phase+".manifest.json"))
        pids.add(m["pid"])
    require(len(pids)==len(phases),"PID reuse")
    p=R.read(root/"protocol.json")
    audit_prepare(root,p)
    if args.prepare_only:
        return
    require(files=={f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file() and
                    f.name not in {x+".manifest.json" for x in phases}},"unmanifested output")
    summary=audit_train(root,p)
    audit_write(root,p,summary)
    audit_results(root,p)
    print("AUDIT_OK: 5 distinct PIDs; fast_decode_exact_match=1.0; hot/cold=64/64 max_abs=0.0; "
          "private_open_blocked=true; overflow=0; 10000 paired bootstrap draws; tiny="+str(p["config"]["tiny"]))


if __name__=="__main__":
    main()
