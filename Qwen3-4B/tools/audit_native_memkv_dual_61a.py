"""Read-only audit of Round 61a data, checkpoints, blind predictions and scores."""
from __future__ import annotations

import argparse
from collections import defaultdict
import math
import sys

sys.dont_write_bytecode = True
import native_memkv_dual_61a as X

check, read, sha = X.check,X.read,X.sha


def same(a,b):
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b,strict=True))
    if isinstance(a,float) or isinstance(b,float):
        return isinstance(a,(int,float)) and isinstance(b,(int,float)) and abs(a-b)<1e-12
    return a==b


def audit_prepare(root,p,smoke):
    check(p["experiment"]=="4B-61a" and p["smoke"]==smoke and p["seed"]==X.SEED and
          p["scripts"]==X.script_pins() and p["assets"]==X.sources(),"source pins")
    check(sha(root/X.WRITER)==p["assets"]["writer_sha"],"writer pin")
    train = read(root/X.TRAIN)
    check(same(train,X.materials(smoke)),"training/dev generation")
    check(p["zero_leakage"]==X.zero_leakage(train) and not any(p["zero_leakage"].values()),"data splits")
    streams,queries = X.exam(smoke)
    check(same(streams,read(root/X.PLAN)) and queries==read(root/X.TEST),"routed streams/query schema")
    check(all(set(x)<=set("id bank zone q route routed note oracle oracle_note donor".split()) for x in queries),
          "public query field outside allowlist")
    labels = read(X.SOURCE/X.C.LABELS)
    check(read(root/X.LABELS)=={r["id"]:labels[r["id"]] for r in queries},"labels")
    check(p["equivalence"]==X.EQUIV and p["state_bytes"]==2*math.prod(p["state_shape"])==X.STATE_BYTES
          and p["layers"]==list(X.LAYERS) and p["draws"]==X.DRAWS,"geometry")


def shapes(path):
    from safetensors import safe_open
    with safe_open(str(path),framework="pt",device="cpu") as f:
        return {name:(f.get_slice(name).get_dtype(),f.get_slice(name).get_shape()) for name in f.keys()}


def audit_models(root,p):
    mem,gate = (read(root/f) for f in ("memkv_summary.json","gate_summary.json"))
    check(mem["base_before"]==mem["base_after"]==gate["base_before"]==gate["base_after"],
          "frozen base drift")
    check(len(mem["trace"])==p["config"]["steps"] and mem["adapter_sha"]==sha(root/X.MEM)==gate["memkv_sha"]
          and gate["writer_sha"]==sha(root/X.WRITER),"adapter provenance")
    check(mem["equivalence"].keys()==X.EQUIV.keys() and
          all(0<=mem["equivalence"][k]<=v for k,v in X.EQUIV.items()),"six equivalence gates")
    check(all(set(r["w_v_grad"])==set(map(str,X.LAYERS)) and
              all(math.isfinite(x) and x>0 for x in r["w_v_grad"].values()) for r in mem["trace"]),"six gradients")
    check(all(same(r["score"],math.fsum(r["accuracy"].values())/len(r["accuracy"])) for r in mem["curve"])
          and mem["best_step"]==max(mem["curve"],key=lambda r:(r["score"],-r["step"]))["step"],"dev selection")
    memory_shapes = shapes(root/X.MEM)
    check(all(typ=="F32" for typ,_ in memory_shapes.values())
          and sum(math.prod(s) for _,s in memory_shapes.values())==mem["parameters"]==X.PARAMETERS,"native memory size")
    expected = {}
    for role,scalars in (("mem",4),("std",4),("probe",6)):
        for key,shape in {"hidden.0.weight":[2560],"hidden.0.bias":[2560],
            "hidden.1.weight":[128,2560],"hidden.1.bias":[128],"hidden.4.weight":[1,128],
            "hidden.4.bias":[1],"uncert.0.weight":[32,scalars],"uncert.0.bias":[32],
            "uncert.2.weight":[1,32],"uncert.2.bias":[1]}.items():
            expected[role+"."+key] = ("F32",shape)
    check(shapes(root/X.GATES)==expected and sum(math.prod(s) for _,s in expected.values())==gate["parameters"]<1100000,
          "SplitGate geometry")
    dev = read(root/"private/gate_features.json")
    expected = {}
    for role,rows in dev.items():
        log = gate["curves"][role]
        for rec in log["epochs"]:
            terms = [max(x,0)-x*r["label"]+math.log1p(math.exp(-abs(x)))
                     for x,r in zip(rec["logits"],rows,strict=True)]
            check(abs(math.fsum(terms)/len(terms)-rec["dev_bce"])<2e-6,"FP32 development BCE")
        best = min(log["epochs"],key=lambda r:(r["dev_bce"],r["epoch"]))
        check(best["epoch"]==log["selected_epoch"] and all(
            abs(1/(1+math.exp(-z))-r["prob"])<2e-7 for z,r in zip(best["logits"],rows,strict=True)),
              "gate checkpoint / development probabilities")
        values = sorted({r["prob"] for r in rows})
        candidates = {0.,.5,1.,*((a+b)/2 for a,b in zip(values,values[1:]))}
        expected[role] = max(candidates,key=lambda x:(
            sum(int(r["prob"]>=x)==r["label"] for r in rows),-abs(x-.5),-x))
    positives = [r["h"] for r in dev["mem"] if r["label"]]
    supported = [r["h"] for r in dev["std"] if r["label"]]
    expected.update(tau_revert=min(.05,float(X.D.np.quantile(supported,.25))) if supported else .02,
                    tau_hmem_clueless=max(.5,float(X.D.np.quantile(positives,.9))))
    check(same(expected,read(root/X.TAU)),"dev-only threshold calibration")


def audit_states(root,p):
    index = read(root/X.INDEX)
    st = shapes(root/X.STATES)
    check(len(index)==p["unique_slots"] and index=={str(i):str(i) for i in range(p["unique_slots"])}
          and st=={k:("BF16",list(X.STATE_SHAPE)) for k in index},"BF16-only state store")
    report = read(root/"write_summary.json")
    check(report["slots"]==len(index) and report["payload_bytes"]==len(index)*X.STATE_BYTES
          and report["disk_bytes"]==(root/X.STATES).stat().st_size,"state size")
    hot,cold = (read(root/f) for f in (X.HOT,"cold.json"))
    check(hot==cold and set(hot)==set(p["hot"]) and (p["smoke"] or len(hot)==64),"exact hot/cold replay")
    raw = read(root/"predictions.json")
    check(all(same(raw[k],v) for k,v in hot.items()),"hot cases in main evaluation")
    return len(hot)


def audit_actions(root):
    tau = read(root/X.TAU)
    cases = read(root/X.TEST)
    output = read(root/"predictions.json")
    check(output.keys()=={r["id"] for r in cases},"prediction coverage")
    for r in cases:
        predictions = output[r["id"]]
        views = ("routed","oracle") if r["zone"]=="legacy" else ("routed",)
        expected_tags = {k+"_"+v for k in ("std","probe") for v in views}
        if r["zone"]=="legacy":
            expected_tags |= {"mem_routed","mem_oracle"}
        if r.get("donor") is not None:
            expected_tags.add("mem_donor")
        check(expected_tags==predictions.keys(),"condition coverage")
        for view in views:
            known = r["note"] if view=="routed" else r["oracle_note"]
            empty = known in (None,"","无")
            miss = r["route"] in X.MISSING if view=="routed" else r["oracle"] is None
            for role in ("std","probe"):
                row = predictions[role+"_"+view]
                n,m = row["note"],row["mem"]
                accepts = not miss and not empty and n["prob"]>=tau[role] and not (
                    role=="probe" and n["explicit"])
                check(row["route_missing"]==miss and row["consulted_mem"]==(not (miss or accepts)) and
                      (m is not None)==row["consulted_mem"],"lazy memory accounting")
                for item in (n,m):
                    if item is not None:
                        check(0<=item["prob"]<=1 and item["explicit"]==int("信息不足" in item["text"]),
                              "read probability/abstention")
                if miss:
                    action,pred = "ASK_CLARIFY",None
                elif accepts:
                    action,pred = "ANSWER_NOTE",n
                elif m["prob"]>=tau["mem"]:
                    action,pred = "ANSWER_MEMKV",m
                elif r["zone"]=="legacy":
                    if role=="probe":
                        fb = predictions["std_"+view]["note"]
                        if not empty and (fb["h"]<m["h"] or m["h"]>=tau["tau_hmem_clueless"]):
                            action,pred = "REVERT_NOTE",fb
                        else:
                            action,pred = "ANSWER_MEMKV",m
                    elif not empty and n["h"]<m["h"] and (n["prob"]>=.15 or m["h"]>=tau["tau_hmem_clueless"]):
                        action,pred = "REVERT_NOTE",n
                    else:
                        action,pred = "ANSWER_MEMKV",m
                elif (role=="probe" and n["explicit"]) or empty or n["h"]>tau["tau_revert"] or m["h"]<tau["tau_hmem_clueless"]:
                    action,pred = "ASK_CLARIFY",None
                else:
                    action,pred = "REVERT_NOTE",n
                check(action==row["action"] and same(pred,row["pred"]),"policy replay "+r["id"])


def audit_scores(root,n):
    cases = read(root/"case_scores.json")
    check(same(cases,X.case_table(root)),"paired cases")
    result = read(root/"result.json")
    check(result["draws"]==10000 and result["hot_cold"]==dict(n=n,exact=n,max_abs_h_diff=0.0,max_abs_p_diff=0.0)
          and same(result["runtime"],read(root/"eval_summary.json")),"reported run metrics")
    check(same(result["groups"],X.groups(cases)) and same(result["missing_detection"],X.missing_detection(cases)),
          "score/Bootstrap reconstruction")
    for zone,groups in result["groups"].items():
        for group,report in groups.items():
            cohort = [r for r in cases if r["zone"]==zone and group in r["groups"]]
            for pair,record in report["paired"].items():
                left,right = pair.split(" - ")
                members = defaultdict(list)
                for row in cohort:
                    if left in row["values"] and right in row["values"]:
                        members[tuple(row["cluster"])].append(row["values"][left]["em"]-row["values"][right]["em"])
                num = X.D.np.asarray([sum(x) for x in members.values()])
                den = X.D.np.asarray([len(x) for x in members.values()])
                rows = X.D.np.random.default_rng(X.SEED).integers(len(num),size=(X.DRAWS,len(num)))
                interval = X.D.np.quantile(num[rows].sum(1)/den[rows].sum(1),[.025,.975]).tolist()
                check(record["clusters"]==len(num) and record["n"]==sum(den) and
                      same(record["ci95"],interval) and same(record["delta"],sum(num)/sum(den)),"paired bootstrap")
    for policy,detection in result["missing_detection"].items():
        for name,aucs in detection["auc"].items():
            positive,negative = name.split(" vs ")
            for field,value in aucs.items():
                pool = [[r["scores"][policy][field] for r in cases if r["zone"]=="loop"
                         and tag in r["groups"] and field in r["scores"].get(policy,{})]
                        for tag in (positive,negative)]
                a,b = pool
                expected = (sum((x>y)+.5*(x==y) for x in a for y in b)/(len(a)*len(b)) if a and b else None)
                check(same(value,expected),"AUROC recomputation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    X.arguments(parser)
    args = parser.parse_args()
    root = X.run_path(args)
    _,pids = X.chain(root,X.PHASES)
    p = read(root/"protocol.json")
    audit_prepare(root,p,args.smoke)
    audit_models(root,p)
    n = audit_states(root,p)
    audit_actions(root)
    audit_scores(root,n)
    print(f"AUDIT_OK phases={len(pids)} hot/cold={n}/{n} max_abs_h_diff=0.0 max_abs_p_diff=0.0 "
          f"violations=0 equivalence={len(X.EQUIV)}/6 draws={X.DRAWS}")


if __name__=="__main__":
    main()
