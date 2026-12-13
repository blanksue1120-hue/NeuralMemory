"""Audit the source-learning stage from saved outputs. No GPU, model inference or third-party packages."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
EXPERIMENTS=ROOT/"experiments"
RUNS=EXPERIMENTS/"runs"
ENTRIES=(
    ("source-evidence","source_evidence","source_evidence_trial"),
    ("source-lineage","source_lineage","source_lineage_trial"),
    ("online-source-trust","online_source_trust","online_source_trust_trial"),
    ("source-anchor","source_anchor","source_anchor_trial"),
    ("source-lifecycle","source_lifecycle","source_lifecycle_trial"),
    ("source-verification-loop","source_verification_loop","source_verification_loop"),
    ("source-audit-budget","source_audit_budget","source_audit_budget_trial"),
    ("text-source-chain","text_source_chain","text_source_chain_trial"),
    ("source-schema","source_schema","source_schema_trial"),
    ("quoted-evidence","quoted_evidence","quoted_evidence_trial"),
    ("source-composition","source_composition","source_composition_holdout"),
)


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def same(a,b):
    assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-9), (a,b)


def decision(pred,labels,record):
    assert len(pred)==len(labels)
    ok=[p["semantic"]==y for p,y in zip(pred,labels)]
    assert sum(ok)==record["correct"]
    assert sum(a and b for a,b in zip(ok[::2],ok[1::2]))==record["pairs"]
    return ok


def tags(values):
    return ["B" if x>0 else "A" for x in values]


def sources(entry):
    seen=set()
    def walk(path):
        if path in seen:
            return
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node,ast.Import):
                names=[x.name for x in node.names]
            elif isinstance(node,ast.ImportFrom) and node.module:
                names=[node.module]
            else:
                continue
            for name in names:
                candidate=path.parent/(name.split(".")[0]+".py")
                if candidate.exists():
                    walk(candidate)
    walk(entry)
    return seen


def audit_evidence(f,r):
    ws=load(f/"worlds.json")
    for case,arms in r["stats"].items():
        truth=[b["first"]*m*(-1 if case in ("strong_independent","medium_independent") else 1)
               for b in ws for m in (1,-1)]
        for arm,s in arms.items():
            dat=load(f/f"{arm}_{case}.json")
            decision(dat["text"],tags(truth),s)
            assert sum((steps[-1]["r"]>0)==(y>0) for steps,y in zip(dat["trace"],truth))==s["sign"]
    for w,trace in zip(ws,load(f/"calibration.json")):
        counts={source:[0,0] for source in w["ids"]}
        for (case,s,v,y),row in zip(w["calibration"],trace["prequential"],strict=True):
            h,n=counts[s]
            assert [case,s]==row[:2]
            same((h+2)/(n+4),row[2])
            counts[s]=[h+int(v==y),n+1]
        assert counts==trace["counts"]


def audit_lineage(f,r):
    ws=load(f/"worlds.json")
    truth=[w["truth"]*m for w in ws for m in (1,-1)]
    for arm,s in r["metrics"].items():
        a=load(f/f"{arm}.json")
        decision(a["text"],tags(truth),s["text"])
        same(mean((d["prob"]-int(y>0))**2 for d,y in zip(a["rows"],truth)),s["brier"])
        assert sum(x["extra"] for x in a["rows"][::2])==s["extra_roots"]


def audit_neural(f,r):
    rows=load(f/"worlds.json")
    for arm,forecast in load(f/"forecasts.json").items():
        for mode in ("stable","switch"):
            use=[i for i,v in enumerate(rows) if (v["old"]==v["new"])==(mode=="stable")]
            for n,entry in r["metrics"][arm][mode].items():
                ix=24+int(n)
                same(mean((forecast[i][ix]-rows[i]["observations"][ix])**2 for i in use),entry["brier"])
    for group,arms in r["actions"].items():
        for arm,s in arms.items():
            d=load(f/f"{group}_{arm}.json")
            decision(d["text"],[x["truth"] for x in d["target"]],s)


def audit_anchor(f,r):
    for kind,arms in r["metrics"].items():
        for arm,m in arms.items():
            rows=load(f/f"{kind}_{arm}_trace.json")
            at=decision(load(f/f"{kind}_{arm}_target.json"),tags([-w["old"] for w in rows]),m["target"])
            aa=decision(load(f/f"{kind}_{arm}_anchor.json"),tags([w["anchor_value"] for w in rows]),m["anchor"])
            ok=[p and q for p,q in zip(at,aa)]
            assert sum(a and b for a,b in zip(ok[::2],ok[1::2]))==m["joint_pairs"]
            for w in rows:
                assert abs(w["anchor_drift"]-(-w["old"]*.94-w["pre_target"])*w["dot"])<2e-5


def audit_cold(f,r):
    scoring=load(f/"scoring_only.json")
    checkpoint=f/"checkpoint"
    for name,digest in load(checkpoint/"manifest.json")["sha256"].items():
        assert sha(checkpoint/name)==digest
    assert r["live"]["pid"]!=r["cold"]["pid"]
    for branch,s in r["metrics"].items():
        name=branch+".json"
        assert sha(f/"live"/name)==sha(f/"cold"/name)
        key="changed" if branch in ("independent","good_feedback") else "old"
        decision(load(f/"cold"/name)["text"],[x[key] for x in scoring],s)
    # safetensors header key order is not semantic; compare byte ranges for each named tensor.
    def tensors(p):
        raw=p.read_bytes()
        header_len=int.from_bytes(raw[:8],"little")
        h=json.loads(raw[8:8+header_len])
        payload=raw[8+header_len:]
        return {k:(v["shape"],v["dtype"],payload[slice(*v["data_offsets"])]) for k,v in h.items() if k!="__metadata__"}
    assert tensors(f/"live/descendants.safetensors")==tensors(f/"cold/descendants.safetensors")


def evidence_leaders(packets):
    # Independent graph traversal, grouping delivered messages with the same root or known parent.
    graph={}
    def link(a,b):
        graph.setdefault(a,set()).add(b)
        graph.setdefault(b,set()).add(a)
    for p in packets:
        mid=("packet",p["id"])
        graph.setdefault(mid,set())
        if p["parent"] is not None:
            link(mid,("packet",p["parent"]))
        if p["tag"] is not None:
            link(mid,("origin",p["tag"]))
    seen=set()
    leaders=[]
    for p in packets:
        node=("packet",p["id"])
        if node in seen:
            continue
        leaders.append(p)
        pending=[node]
        while pending:
            x=pending.pop()
            if x not in seen:
                seen.add(x)
                pending.extend(graph[x]-seen)
    return leaders


def audit_feedback(f,r,budget):
    public=load(f/"public.json")
    truth=load(f/"evaluation_only.json")
    arms=("active","mixed","uniform") if budget else ("linked_online","packet_online","linked_frozen","prior")
    record=r["summary"] if budget else r["metrics"]
    for arm in arms:
        counts=[]
        spent=[0]*len(public)
        pay=[]
        for w in public:
            cs={s:[0,0] for s in w["ids"]}
            for _,source,v,y in w["history" if budget else "verified_history"]:
                cs[source][0]+=int(v==y)
                cs[source][1]+=1
            counts.append(cs)
        for t in range(24):
            predictions=load(f/f"{t:02d}_committed.json")[arm]
            receipts=load(f/(f"{t:02d}_receipts.json" if budget else f"{t:02d}_feedback.json"))[arm]
            for i,(w,secret,x) in enumerate(zip(public,truth,receipts)):
                y=secret["truth"][t]
                scene=w["scenes" if budget else "stream"][t]
                if budget:
                    buy=predictions[i]["inspect"]
                    earned=.75 if buy else float(scene["old"]==y)
                else:
                    action=predictions["text"][i]["action"]
                    buy=action=="inspect"
                    earned=.75 if buy else float(scene["old"]==y) if action=="follow" else 0.
                assert x["revealed" if budget else "visible_feedback"]==(y if buy else None)
                same(x["earned" if budget else "scored_payoff"],earned)
                spent[i]+=int(buy)
                pay.append(earned)
                if buy and (budget or arm.endswith("online")):
                    for p in evidence_leaders(scene["packets"]):
                        cs=counts[i][p["source"]]
                        cs[0]+=int(p["value"]==y)
                        cs[1]+=1
        same(mean(pay),record[arm]["utility"])
        mse_per_world=[mean(((h+2)/(n+4)-priv["rates" if budget else "source_rates"][s])**2
                            for s,(h,n) in cs.items()) for priv,cs in zip(truth,counts)]
        same(mean(mse_per_world),record[arm]["source_mse" if budget else "source_probability_mse"])
        if budget:
            assert all(v==r["budget"] for v in spent)
            probe=load(f/f"{arm}_probes.json")
            assert probe["counts"]==counts
            same(mean((p-int(y>0))**2 for row,secret in zip(probe["p"],truth)
                      for p,y in zip(row,secret["truth"][24:],strict=True)),record[arm]["probe_brier"])
        else:
            assert load(f/"final_source_counts.json")[arm]==counts
            assert sum(spent)==record[arm]["inspected"]


def audit_text(f,r):
    ws=load(f/"worlds.json")
    check=load(f/"checks.json")
    assert check["zero"]==check["bare"]
    for case,arms in r["metrics"].items():
        truth=tags([w["old"]*mirror*(-1 if case=="independent" else 1) for w in ws for mirror in (1,-1)])
        for arm,s in arms.items():
            output=load(f/f"{case}_{arm}.json")
            decision(output["text"],truth,s)
            assert sum(y["accepted"] for trace in output["trace"] for y in trace)==s["applied"]
            if case=="copy" and arm=="text_lineage":
                assert all(p==output["text"][i^1] for i,p in enumerate(check["donor"]))
        if case=="unattributed":
            for key,met in arms["text_lineage"]["after_paid_external_check"].items():
                labels=truth if key=="unchanged" else ["B" if y=="A" else "A" for y in truth]
                decision(load(f/f"verified_{key}.json"),labels,met)


def audit_schema(f,r):
    ws=load(f/"worlds.json")
    for mode,scenes in r["metrics"].items():
        for case,s in scenes.items():
            truth=tags([w["old"]*mirror*(-1 if case=="independent" else 1) for w in ws for mirror in (1,-1)])
            rec=load(f/f"{mode}_{case}.json")
            decision(rec["text"],truth,s)
        if mode=="gold":
            continue
        fields=load(f/f"{mode}_parse.json")
        stats={}
        for w in ws:
            for cells in w["notes"].values():
                for sequence in cells.values():
                    for p in sequence:
                        expected=p["gold"]
                        kind=expected[1] if expected[1] in ("UNKNOWN","DIRECT") else "cited"
                        out=fields[p["note"]]["fields"]
                        counts=stats.setdefault(kind,[0,0,0,0])
                        counts[0]+=1
                        counts[1]+=int(out==expected)
                        counts[2]+=int(out[0] is None)
                        counts[3]+=int(out[0] is not None and out[1]=="DIRECT" and expected[1]!="DIRECT")
        for kind,v in stats.items():
            assert v==[r["extraction"][mode][kind][key] for key in ("n","exact","invalid","false_direct")]
    check=load(f/"checks.json")
    own=load(f/"clear_grammar_independent.json")["text"]
    assert check["zero"]==check["bare"] and all(p==own[i^1] for i,p in enumerate(check["donor"]))


def audit_quoted(f,r):
    ws=load(f/"worlds.json")
    extracted=load(f/"extractions.json")["resolved"]
    for arm,scenes in r["metrics"].items():
        groups={}
        for case,stats in scenes.items():
            truth=tags([w["old"]*mirror*(-1 if case=="independent" else 1) for w in ws for mirror in (1,-1)])
            data=load(f/f"{arm}_{case}.json")
            decision(data["text"],truth,stats)
            for w in ws:
                for per in w["notes"].values():
                    for p in per[case]:
                        gold=p["gold"]
                        y,t=gold if arm=="gold" else extracted[p["note"]][arm]
                        key=gold[1] if gold[1] in ("DIRECT","UNKNOWN") else "cited"
                        c=groups.setdefault(key,dict(n=0,exact=0,route_correct=0,false_direct=0))
                        c["n"]+=1
                        c["exact"]+=int([y,t]==gold)
                        c["route_correct"]+=int(y==gold[0])
                        c["false_direct"]+=int(t=="DIRECT" and gold[1]!="DIRECT")
        assert groups==r["extraction"][arm]
    x=load(f/"checks.json")
    own=load(f/"evidence_check_copy.json")["text"]
    assert x["bare"]==x["zero"] and all(p==own[i^1] for i,p in enumerate(x["donor"]))


def audit_composition(f,r):
    ws=load(f/"worlds.json")
    fields=load(f/"extractions.json")
    parent=RUNS/"quoted-evidence-01"
    prior=load(parent/"extractions.json")["resolved"]
    observed={}
    for w in load(parent/"worlds.json"):
        for per in w["notes"].values():
            for seq in per.values():
                for p in seq:
                    g=p["gold"]
                    fam=g[1] if g[1] in ("DIRECT","UNKNOWN") else "cited"
                    row=observed.setdefault(fam,[0,0])
                    x=prior[p["note"]]
                    row[0]+=int([x["joint"][0],x["evidence_check"][1]]==g)
                    row[1]+=1
    assert observed==load(f/"parent_posthoc.json")
    for bank,arms in r["metrics"].items():
        for arm,scenes in arms.items():
            counts={}
            for case,s in scenes.items():
                labels=tags([w["old"]*m*(-1 if case=="independent" else 1) for w in ws for m in (1,-1)])
                rec=load(f/f"{bank}_{arm}_{case}.json")
                decision(rec["text"],labels,s)
                for w in ws:
                    for per in w["notes"][bank].values():
                        for p in per[case]:
                            g=p["gold"]
                            y,t=g if arm=="gold" else fields[p["note"]][arm]
                            fam=g[1] if g[1] in ("DIRECT","UNKNOWN") else "cited"
                            c=counts.setdefault(fam,dict(n=0,exact=0,route=0,false_direct=0))
                            c["n"]+=1
                            c["exact"]+=int([y,t]==g)
                            c["route"]+=int(y==g[0])
                            c["false_direct"]+=int(t=="DIRECT" and fam!="DIRECT")
            assert counts==r["extraction"][bank][arm]
        check=load(f/f"{bank}_checks.json")
        own=load(f/f"{bank}_guarded_copy.json")["text"]
        assert check["zero"]==check["bare"] and all(p==own[i^1] for i,p in enumerate(check["donor"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,help="Write verified hashes to a new file only.")
    args=parser.parse_args()
    audits=(audit_evidence,audit_lineage,audit_neural,audit_anchor,audit_cold,
            lambda f,r:audit_feedback(f,r,False),lambda f,r:audit_feedback(f,r,True),audit_text,audit_schema,audit_quoted,audit_composition)
    records=[]
    for (name,slug,script),verify in zip(ENTRIES,audits,strict=True):
        folder=RUNS/(name+"-01")
        protocol=load(folder/"protocol.json")
        result=load(folder/"result.json")
        verify(folder,result)
        entry=ROOT/"tools"/(script+".py")
        required=sources(entry)
        sha_list=protocol["metadata"]["sha256"]
        for p in required:
            assert sha(p)==sha_list[str(p.relative_to(ROOT))],p
        for filename,expected in sha_list.items():
            if not filename.endswith(".py"):
                assert sha(ROOT/filename)==expected
        geometry=protocol.get("geometry") or protocol["metadata"].get("geometry")
        if geometry:
            assert geometry==sha(RUNS/"address-geometry-01/geometry.safetensors")
        if name in ("source-verification-loop","source-audit-budget"):
            action_hash=protocol.get("directions") or protocol.get("direction")
            assert action_hash==sha(RUNS/"verification-policy-01/directions_24071.safetensors")
        if name=="source-audit-budget":
            assert protocol["budget_source"]==sha(RUNS/"source-verification-loop-01/result.json")
        if name=="source-lifecycle":
            assert protocol["selection_result_sha"]==sha(RUNS/"source-anchor-01/result.json")
        report=EXPERIMENTS/("2026-12-02_"+slug+".md")
        assert report.name in (EXPERIMENTS/"RESEARCH_LOG.md").read_text(encoding="utf-8")
        files=sorted(p for p in folder.rglob("*") if p.is_file())
        tree=hashlib.sha256()
        for p in files:
            tree.update((p.relative_to(folder).as_posix()+" "+sha(p)+"\n").encode("utf-8"))
        records.append(dict(run=folder.name,raw_files=len(files),raw_bytes=sum(p.stat().st_size for p in files),
            tree_sha256=tree.hexdigest(),script_sha256=sha(entry),report=report.name,report_sha256=sha(report),
            result_sha256=sha(folder/"result.json"),protocol_sha256=sha(folder/"protocol.json"),
            verified_transitive_python_files=len(required)))
    if args.manifest:
        with args.manifest.open("x",encoding="utf-8") as f:
            json.dump(dict(runs=records,audit_sha256=sha(Path(__file__))),f,indent=2)
            f.write("\n")
    print(f"Verified {len(records)} research runs, {sum(r['raw_files'] for r in records)} raw files.")


if __name__=="__main__":
    main()

