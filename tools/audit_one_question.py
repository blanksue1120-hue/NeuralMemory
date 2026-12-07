"""Recompute the one-question experiments from literal replies and route actions."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/"experiments"
RUNS=EXP/"runs"
STUDIES=(("one-question-01","menu","2026-12-02_one_question","one_question_trial"),
         ("free-one-question-01","free","2026-12-02_free_one_question","free_one_question_trial"),
         ("question-gap-01","diagnostic","2026-12-02_question_gap","question_gap_trial"),
         ("learned-one-question-02","learned","2026-12-03_learned_one_question","learned_one_question_trial"))


def load(f):
    return json.loads(f.read_text(encoding="utf-8"))


def sha(f):
    h=hashlib.sha256()
    with f.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def declared(text):
    m=re.match(r"^(?:路线?\s*|建议(?:选择|走)?\s*|走\s*)?([AB])(?=$|[^A-Za-z])",text.strip().replace("**",""))
    return m[1] if m else None


def check_scores(folder,prefix,summary,hidden,active):
    vectors={}
    for arm,val in summary["metrics"].items():
        records=load(folder/(prefix+arm+".json"))
        ok=[]
        assert len(records)==len(hidden)
        for row,world in zip(records,hidden,strict=True):
            assert len(row)==len(world["twins"])==2
            assert set(w["truth"] for w in world["twins"])==set("AB")
            assert all(declared(p["text"])==p["route"] for p in row)
            ok.append([p["route"]==t["truth"] for p,t in zip(row,world["twins"])])
            wrong="source" if world["gap"]=="route" else "route"
            if arm in ("none",wrong):
                assert row[0]==row[1]
        hits=np.asarray(ok)
        assert int(hits.sum())==val["correct"] and int(hits.all(1).sum())==val["pairs"]
        vectors[arm]=hits.mean(1).reshape(-1,2).mean(1)
    base=(vectors["route"]+vectors["source"])/2
    diff=vectors[active]-base
    observed=summary["effects"]["random_expected"]["accuracy"]
    assert np.isclose(diff.mean(),observed["mean"])
    boot=np.random.default_rng(20477).choice(diff,(10000,len(diff))).mean(1)
    assert np.allclose(np.quantile(boot,[.025,.975]),observed["ci"])
    return vectors


def check_wiring(folder,prefix,chosen):
    rows=load(folder/(prefix+chosen[0]+".json"))
    fixed={k:load(folder/(prefix+k+".json")) for k in ("source","route")}
    assert all(row==fixed[k][i] for i,(row,k) in enumerate(zip(rows,chosen[1],strict=True)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path)
    args=p.parse_args()
    manifest=[]
    for run,active,slug,script in STUDIES:
        f=RUNS/run
        result=load(f/"result.json"); private=load(f/"evaluation_only.json"); public=load(f/"public.json")
        assert len(private)==len(public)
        for w in public:
            assert not ({"gap","truth","twins","direct","role"} & set(w))
        if active=="learned":
            before=load(f/"committed.json")
            original=RUNS/"learned-one-question-01"
            original_meta=load(original/"protocol.json")["metadata"]["sha256"]
            assert sha(original/"original_program.py")==original_meta[str(Path("tools")/"learned_one_question_trial.py")]
            diagnosis=load(original/"alignment_diagnosis.json")
            assert all(x["different_texts"]==0 and x["different_readouts"]>0 for x in diagnosis.values())
            prior_choices=load(original/"committed.json")
            assert [w["learned"] for w in before]==[w["learned"] for w in prior_choices]
            for n in ("training_examples.json","public.json","evaluation_only.json"):
                assert sha(f/n)==sha(original/n)
            for bank in result["banks"]:
                for arm in result["banks"][bank]["metrics"]:
                    n=bank+"_"+arm+".json"
                    assert sha(f/n)==sha(original/n)
            assert result["pid"]!=result["cold_execution"]["pid"]
            m=load(f/"checkpoint/manifest.json")
            assert all(sha(f/"checkpoint"/k)==v for k,v in m["files"].items())
            for b,s in result["banks"].items():
                ix=[i for i,w in enumerate(public) if w["bank"]==b]
                hs=[private[i] for i in ix]
                check_scores(f,b+"_",s,hs,active)
                check_wiring(f,b+"_",("learned",[before[i]["learned"] for i in ix]))
                for arm in ("learned","none"):
                    fn=b+"_"+arm+".json"
                    assert sha(f/"cold"/fn)==sha(f/"live"/fn)
                    text=load(f/"cold"/fn)["text"]
                    truth=[t["truth"] for h in hs for t in h["twins"]]
                    assert sum(v["semantic"]==y for v,y in zip(text,truth,strict=True))==s["cold"][arm]["correct"]
                ctrl=load(f/"cold"/(b+"_checks.json")); own=load(f/"cold"/(b+"_learned.json"))["text"]
                assert ctrl["zero"]==ctrl["bare"] and all(x==own[i^1] for i,x in enumerate(ctrl["donor"]))
            train=load(f/"training_examples.json")
            assert len(train)==256 and len({s["template"] for s in train})==32
            assert not ({w["note"] for w in public} & {s["note"] for s in train})
            pos=0
            for parent in ("one-question-01","question-gap-01"):
                folder=RUNS/parent
                past=load(folder/"public.json"); labels=load(folder/"evaluation_only.json")
                actions={k:load(folder/f"final_{k}.json") for k in ("route","source")}
                for i,world in enumerate(past):
                    assert train[pos]["note"]==world["note"]
                    for k in actions:
                        realized=sum(p["route"]==t["truth"] for p,t in zip(actions[k][i],labels[i]["twins"]))/2
                        assert train[pos]["utility_"+k]==realized
                    pos+=1
            parents=load(f/"protocol.json")["parents"]
            for parent,files in parents.items():
                assert all(sha(RUNS/parent/(name+".json"))==v for name,v in files.items())
        else:
            check_scores(f,"final_",result,private,active)
            if active=="menu":
                q=load(f/"questions_before_replies.json")
                check_wiring(f,"final_",("menu",[x["kind"] for x in q["selected"]]))
            if active=="diagnostic":
                q=load(f/"questions_before_replies.json")
                check_wiring(f,"final_",("diagnostic",q["choices"]["diagnostic"]))
            if active=="free":
                qs=load(f/"committed.json")["free"]
                primary=load(f/"reviewer_routing.json"); second=load(f/"second_routing.json")
                assert sum(primary[hashlib.sha256(q.encode()).hexdigest()[:14]]!=second[q] for q in qs)==result["rater_disagreements"]
                rows=load(f/"final_free.json")
                for i,q in enumerate(qs):
                    kind=primary[hashlib.sha256(q.encode()).hexdigest()[:14]]
                    if kind!=private[i]["gap"]:
                        assert rows[i][0]==rows[i][1]
        entry=ROOT/"tools"/(script+".py")
        from audit_source_stage import sources
        recorded=load(f/"protocol.json")["metadata"]["sha256"]
        for dep in sources(entry):
            assert sha(dep)==recorded[str(dep.relative_to(ROOT))],dep
        for name,value in recorded.items():
            if not name.endswith(".py"):
                assert sha(ROOT/name)==value,name
        report=EXP/(slug+".md")
        assert report.name in (EXP/"RESEARCH_LOG.md").read_text(encoding="utf-8")
        raw=sorted(x for x in f.rglob("*") if x.is_file())
        tree=hashlib.sha256()
        for file in raw:
            tree.update((file.relative_to(f).as_posix()+" "+sha(file)+"\n").encode("utf-8"))
        manifest.append(dict(run=run,files=len(raw),bytes=sum(x.stat().st_size for x in raw),tree_sha256=tree.hexdigest(),
            script=script,script_sha256=sha(entry),report=report.name,report_sha256=sha(report),
            protocol_sha256=sha(f/"protocol.json"),result_sha256=sha(f/"result.json")))
    bundle=dict(runs=manifest,audit_sha256=sha(Path(__file__)))
    if args.manifest:
        with args.manifest.open("x",encoding="utf-8") as target:
            json.dump(bundle,target,indent=2)
            target.write("\n")
    print(f"Verified {len(manifest)} runs, {sum(r['files'] for r in manifest)} raw files.")


if __name__=="__main__":
    main()

