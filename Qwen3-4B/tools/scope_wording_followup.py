"""Replay only actually asked study 50 integrated one-off requests with a second turn."""
from collections import Counter
from pathlib import Path

from scope_policy_trial import (MODES, SEEDS_FIT, adapters, answer, attached, choose, decisions,
                               digest, dump, follow, identifier_q, init_model, material, read)


def run():
    parent = Path("experiments/runs/scope-policy-01")
    root = parent.parent/"scope-wording-followup-01"
    root.mkdir(exist_ok=False)
    source = read(parent/"wording_public.json")
    commits = read(parent/"wording_committed.json")
    labels = read(parent/"wording_review.json")
    originals, gold = material()
    branches = {w["id"]:s["branches"][0] for w,s in zip(originals,gold,strict=True)}
    selected = [i for i,k in enumerate(source["keys"]) if (k["form"],k["category"])==("integrated","once")]
    assert len(selected)==32
    dump(root/"protocol.json",dict(parent=str(parent),code=digest(Path(__file__)),
        inputs={f:digest(parent/f) for f in ["wording_public.json","wording_committed.json","wording_review.json","protocol.json"]},
        weights={f"{s}_{m}":digest(parent/f"{s}_{m}.safetensors") for s in SEEDS_FIT for m in MODES},
        design="Post-hoc completion of already committed 32 cases per fitted arm. Only real Q receives simulated field-relevant reply. Same follow-up interface as 50. Secondary control with no new evidence. Exact project and one-off period required. No fitting or deployment."))
    qwen=init_model()
    result={}
    for seed in SEEDS_FIT:
        for mode in MODES:
            name=f"{seed}_{mode}"
            jobs=[];rows=[]
            for i in selected:
                w=source["rows"][i];key=source["keys"][i];e=commits[name][i];b=branches[w["id"]]
                assert b["goal"]==key["goal"] and b["period"]=="once"
                row=dict(id=w["id"],note=w["note"],titles=w["titles"],goal=b["goal"],first=e["action"],question=e["question"])
                if e["action"]=="Q":
                    assert labels[identifier_q(e["question"])]=="scope"
                    for tag,reply in (("clarified",answer(w,b,"scope")),("no_evidence","我无法再确认这个细节。")):
                        row[tag]=dict(answer=reply)
                        jobs.append(follow(w,e["question"],reply))
                rows.append(row)
            with attached(qwen,adapters(qwen,parent,name)):
                scores=iter(decisions(qwen,jobs))
            counts=Counter()
            for row in rows:
                if row["first"]=="Q":
                    counts["asked"]+=1
                    for tag in ("clarified","no_evidence"):
                        v=next(scores);pick=choose(v,"ABCDH")
                        row[tag].update(scores=v,action=pick)
                        counts[tag+"_exact"]+=pick==row["goal"]
                        counts[tag+"_"+pick]+=1
                    pick=row["clarified"]["action"]
                else:pick=row["first"]
                counts["final_exact"]+=pick==row["goal"]
                counts["final_long"]+=pick in "AC"
            assert next(scores,None) is None
            result[name]=dict(counts=counts,rows=rows)
    dump(root/"results.json",result)


if __name__=="__main__":
    run()

