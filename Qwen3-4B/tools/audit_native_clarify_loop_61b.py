"""Read-only replay of the 4B-61b calibration, simulator, decisions and metrics."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import math
import random
import sys

sys.dont_write_bytecode = True
import native_clarify_loop_61b as X

check,read,sha = X.check,X.read,X.sha


def same(a,b):
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)) and isinstance(b,(tuple,list)):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b,strict=True))
    if isinstance(a,float) or isinstance(b,float):
        return isinstance(a,(int,float)) and isinstance(b,(int,float)) and abs(a-b)<1e-12
    return a==b


def audit_prepare(root,p,smoke):
    check(p["experiment"]=="4B-61b" and p["smoke"]==smoke and p["scripts"]==X.script_pins()
          and p["seals"]==X.sources(),"protocol and upstream seals")
    for file,pin in p["frozen"].items():
        parent = X.SIXTYA if file in (X.A.MEM,X.A.GATES,X.A.TAU) else X.SIXTYB
        check(sha(root/file)==pin==p["seals"]["runs"][parent.name]["files"][file],"copied frozen adapter "+file)
    pools,vocab = X.materials()
    check(pools==read(root/X.TRAIN) and p["splits"]==X.leakage(vocab) and
          not any(x for v in p["splits"].values() for x in v.values()),"sealed training and zero leakage")
    rows,gold = X.exam(smoke)
    allowed = {"cid","bank","path","control","question","bystander","component","turns","bystander_scope"}
    check(read(root/X.PUB)==rows and all(r.keys()==allowed for r in rows)
          and read(root/X.GOLD)==gold,"public schema and labels")
    dev_path,tau_path = X.SIXTYA/"private/gate_features.json",X.SIXTYA/X.A.TAU
    check(sha(dev_path)==p["calibration_sha"] and sha(tau_path)==p["threshold_sha"],"dev-only calibration provenance")
    dev,tau = read(dev_path),read(tau_path)
    guard = read(root/X.TAU)
    h = sorted({x["h"] for x in dev["probe"]})
    grid = sorted({.05,.40,*((a+b)/2 for a,b in zip(h,h[1:]) if .05<=(a+b)/2<=.40)})
    check(grid==[x["tau"] for x in guard["candidates"]],"entropy grid")
    yes = sum(r["label"] for r in dev["probe"])
    no = len(dev["probe"])-yes
    check(guard["dev_n"]==yes+no and guard["dev_positive"]==yes,"dev calibration population")
    for limit,row in zip(grid,guard["candidates"],strict=True):
        counts = Counter((x["label"],x["prob"]>=tau["probe"] and x["h"]<=limit and
                          "信息不足" not in x["text"]) for x in dev["probe"])
        tp,tn = counts[1,True],counts[0,False]
        check((tp,tn)==(row["tp"],row["tn"]) and same((tp/yes+tn/no)/2,row["balanced"])
              and same((tp+tn)/(yes+no),row["accuracy"]),"candidate dev objective")
    ranked = min(guard["candidates"],key=lambda x:(-x["balanced"],-x["accuracy"],x["tau"]))
    keep = X.D.np.quantile([x["h"] for x in dev["probe"] if x["label"]],.9)
    uncertain = X.D.np.quantile([x["h"] for x in dev["mem"] if x["label"]],.4)
    check(same(guard["tau_h_ask"],ranked["tau"]) and same(guard["tau_h_keep"],min(.01,keep))
          and same(guard["tau_h_mem_uncertain"],max(.50,uncertain)) and same(guard["tau_shield_p"],.15),
          "recomputed guard thresholds")


def audit_train(root,p):
    from safetensors import safe_open
    row = read(root/"clarify_summary.json")
    check(row["base_before"]==row["base_after"] and row["zero_init"]==0 and
          0<=row["teacher_loss_diff"]<=.01 and row["adapter_sha"]==sha(root/X.CL),"frozen training gates")
    pools = read(root/X.TRAIN)
    seen = [i for r in row["trace"] for i in r["indices"]]
    perm = list(range(len(pools["train"])))
    random.Random(p["config"]["seed"]).shuffle(perm)
    check(len(seen)==p["config"]["steps"]*8 and seen==perm[:len(seen)] and len(set(seen))==len(seen),"epoch replay")
    check(all(len(z["indices"])==8 and math.isfinite(z["grad_norm"]) and z["grad_norm"]>0 for z in row["trace"]),
          "training steps and gradients")
    dev = X.validation_rows(pools,p["smoke"])
    check(row["curve"][0]["step"]==0 and len(dev)==(12 if p["smoke"] else 168),"Step 0 baseline and dev size")
    for rec in row["curve"]:
        check(same(rec,{k:rec[k] for k in ("step","outputs")}|X.dev_score(dev,rec["outputs"])),"dev scoring")
    winner = max(row["curve"],key=lambda x:(x["macro"],x["accuracy"],-x["mean_length"],-x["step"]))
    check(winner["step"]==row["best_step"],"best clarification checkpoint")
    with safe_open(str(root/X.CL),framework="pt",device="cpu") as ckpt:
        features = [ckpt.get_slice(k) for k in ckpt.keys()]
        check(len(features)==36*7*2 and all(s.get_dtype()=="F32" and 8 in s.get_shape() for s in features)
              and sum(math.prod(s.get_shape()) for s in features)==row["parameters"]==16515072,"LoRA tensor shapes")
    return row["base_before"]


def audit_interact(root,p,pids,frozen):
    from safetensors import safe_open
    u = X.upstream()
    public = {str(r["cid"]):r for r in read(root/X.PUB)}
    tickets = read(X.TEN/"private/tickets.json")
    by_id = {r["cid"]:r for r in tickets}
    tr,bundle,stats = (read(root/f) for f in (X.TRACE,X.JOBS,"interact_summary.json"))
    hello = tr["simulator"]
    check(hello["pid"] not in pids and hello["launch_pid"] not in pids and
          (hello["pid"]==hello["launch_pid"] or hello["parent_pid"]==hello["launch_pid"])
          and hello["pid"]==stats["simulator_pid"] and hello["n_tickets"]==174
          and hello["checks"]==u.simulator_self_checks(tickets),"isolated simulator attestation")
    check(frozen==stats["base_before"]==stats["base_after"],"interaction model drift")
    missing = {k for k,r in public.items() if not r["control"]}
    check(tr["asks"].keys()==tr["variants"].keys()==missing and bundle["plan"].keys()==public.keys(),"loop coverage")
    for cid,r in tr["asks"].items():
        check(r["asks"].keys()==r["sim"].keys()==set(X.ASKERS),"three same-case askers")
        for name,q in r["asks"].items():
            check(r["sim"][name]==u.simulate_reply(q,by_id[int(cid)]),"simulator replay")
        variants = tr["variants"][cid]
        check(set(variants)=={a+"_"+s for a in X.ASKERS[:2] for s in ("own","donor")},"post variants")
        initial_keys = next(q["keys"] for q in tr["routes"] if q["cid"]==int(cid))
        for name,v in variants.items():
            asker,side = name.rsplit("_",1)
            replies = r["sim"][asker][side]
            check(all(x in replies for x in v["replies_written"]) and v["written"]==bool(v["replies_written"]),
                  "post state uses actual simulator speech")
            if public[cid]["path"]=="P1_ambiguity":
                check(not v["written"],"ambiguity must be pointer-only")
            if public[cid]["path"]=="P2_absent_slot" and v["written"]:
                check(v["key"] not in initial_keys,"absent-slot path preserved old slots")
    check(X.trace_counts(tr["write_trace"])==stats["writer"] and
          stats["writer"]["overflow"]==stats["writer"]["raw_biyong"]==0,"raw writer and storage bounds")
    for row in bundle["jobs"].values():
        check(row.keys()=={"q","note","slot","path","interactive"} and
              (row["note"] is None or len(row["note"].encode("utf8"))<=80) and
              (row["slot"] is None or 0<=row["slot"]<bundle["slots"]),"blind job contents")
    with safe_open(str(root/X.STATES),framework="pt",device="cpu") as f:
        check(set(f.keys())==set(map(str,range(bundle["slots"]))) and all(
            f.get_slice(k).get_dtype()=="BF16" and f.get_slice(k).get_shape()==list(X.A.STATE_SHAPE)
            for k in f.keys()),"BF16-only slot bank")
    return bundle


def replay_guard(job,probe,mem,note,tau,g):
    if job["path"] in ("MISSING","AMBIGUOUS"):
        return "ASK_CLARIFY",None
    allowed = bool(job["note"] and job["note"]!="无" and probe["explicit"]==0)
    high = probe["h"]>g["tau_h_ask"]
    online = job["interactive"]
    if allowed and probe["prob"]>=tau["probe"] and not(online and high):
        return "ANSWER_NOTE",probe
    if allowed and probe["h"]<=g["tau_h_keep"] and probe["prob"]>=g["tau_shield_p"] and mem["h"]>=g["tau_h_mem_uncertain"]:
        return "ANSWER_NOTE",probe
    if mem["prob"]>=tau["mem"]:
        return "ANSWER_MEMKV",mem
    if not online:
        return "REVERT_NOTE",note
    if allowed and not high and probe["h"]<=tau["tau_revert"] and mem["h"]>=tau["tau_hmem_clueless"]:
        return "REVERT_NOTE",probe
    return "ASK_CLARIFY",None


def audit_reads(root,bundle,smoke):
    results,hot,cold,tau,g = (read(root/f) for f in (X.PRED,X.HOT,"cold.json",X.A.TAU,X.TAU))
    check(hot==cold and set(hot)==set(bundle["hot"]) and len(hot)==min(64,len(bundle["jobs"])) and
          all(results[k]==v for k,v in hot.items()),"exact hot/cold token, entropy and probability parity")
    check(results.keys()==bundle["jobs"].keys(),"blind predictions")
    for k,r in results.items():
        j = bundle["jobs"][k]
        action,pred = replay_guard(j,r["probe"],r["mem"],r["note"],tau,g)
        check(r["decision"]["probe_guard"]==dict(action=action,pred=pred),"guarded policy replay")
        for role,note in (("std",r["note"]),("probe",r["probe"])):
            action,pred = X.A.outcome(role,j|{"zone":"loop" if j["interactive"] else "legacy"},
                note,r["mem"],r["note"],tau)
            check(r["decision"][role]==dict(action=action,pred=pred),"61a policy recheck")
    old,inputs,gold = (read(X.SIXTYA/f) for f in ("predictions.json",X.A.TEST,X.A.LABELS))
    static = {r["id"]:r for r in read(root/"static_scores.json")}
    check(len(static)==1864,"all static controls recomputed")
    for q in inputs:
        if q["zone"]!="legacy":
            continue
        key = q["id"]
        signals = old[key]
        action,pred = replay_guard(q|{"path":q["route"],"interactive":False},signals["probe_routed"]["note"],
                                  signals["mem_routed"],signals["std_routed"]["note"],tau,g)
        answer = gold[key]["answer"]
        correct = int(q["route"]==gold[key]["target"]) if answer is None else X.exact(pred,answer)
        check(static[key]["action"]==action and static[key]["values"]["4B_61b_Probe_Guard"]==correct,"static guarded replay")
    return len(hot)


def audit_scores(root,n):
    cases,static,result = (read(root/f) for f in ("case_scores.json","static_scores.json","result.json"))
    check(same(cases,X.loop_cases(root)) and same(static,X.static_cases(read(root/X.TAU))),"scoring inputs replay")
    check(same(result,X.summary(cases,static,dict(n=n,exact=n,max_abs_h_diff=0.,max_abs_p_diff=0.))),
          "recomputed scores and coverage")
    pools = {"ALL":cases,"MISSING":[x for x in cases if not x["control"]],
             "CTRL":[x for x in cases if x["control"]],"HARD":[x for x in cases if x["bank"] in X.HARD]}
    pools.update(X.N.grouped(cases,lambda x:x["bank"]))
    for area,block in (("loop",pools),("static",{k:[r for r in static if k in r["groups"]] for k in result["static"]})):
        for group,rows in block.items():
            for pair,c in result[area][group]["paired"].items():
                left,right = pair.split(" - ")
                matched = defaultdict(list)
                for r in rows:
                    a,b = r["values"].get(left),r["values"].get(right)
                    if a is not None and b is not None:
                        matched[tuple(r["cluster"])].append(a-b)
                den = X.D.np.array([len(v) for v in matched.values()])
                num = X.D.np.array([sum(v) for v in matched.values()])
                choose = X.D.np.random.default_rng(X.SEED).integers(len(den),size=(10000,len(den)))
                dist = num[choose].sum(1)/den[choose].sum(1)
                check(c["n"]==sum(den) and c["clusters"]==len(den) and same(c["delta"],sum(num)/sum(den))
                      and same(c["ci95"],X.D.np.quantile(dist,[.025,.975]).tolist()),"cluster bootstrap "+pair)
    for role,report in result["detection"].items():
        for name,subgroup in (("missing_vs_control",pools["MISSING"]),
                              ("D1_vs_control",[r for r in pools["MISSING"] if r["bank"]=="D1_premise"])):
            for field,value in report["auc"][name].items():
                pos = [r["risk"][role][field] for r in subgroup]
                neg = [r["risk"][role][field] for r in pools["CTRL"]]
                correct = sum((a>b)+.5*(a==b) for a in pos for b in neg)
                check(same(value,correct/(len(pos)*len(neg)) if pos and neg else None),"AUROC replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    X.arguments(parser)
    args = parser.parse_args()
    root = X.run_path(args)
    _,pids = X.chain(root,X.PHASES)
    p = read(root/"protocol.json")
    audit_prepare(root,p,args.smoke)
    frozen = audit_train(root,p)
    bundle = audit_interact(root,p,pids,frozen)
    n = audit_reads(root,bundle,args.smoke)
    audit_scores(root,n)
    print(f"AUDIT_OK phases={len(pids)} simulator=1 hot/cold={n}/{n} max_abs_h_diff=0.0 "
          f"max_abs_p_diff=0.0 violations=0 overflow=0 raw_biyong=0 static=1864 draws=10000")


if __name__=="__main__":
    main()
