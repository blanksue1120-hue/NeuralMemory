"""Counterfactual replay of scope diagnosis; reverse only displayed candidate order."""
import argparse
from collections import Counter
from pathlib import Path

from scope_isolation_trial import ARMS, CANON, PARENT, material, respond
from autonomous_question_trial import attached, choose, decisions, loaded
from clarification_worlds import ACTIONS, action, first, follow
from memory_trial import digest, dump
from one_question_trial import init_model


def run(root):
    dst=root/"order_replay.json"
    if dst.exists():
        raise FileExistsError(dst)
    public,truth=material()
    qwen=init_model()
    out={}
    for arm in ARMS:
        rows=[]
        with attached(qwen,loaded(qwen,PARENT,arm)):
            for reverse in (False,True):
                prompts=[]
                keys=[]
                for w,s in zip(public,truth,strict=True):
                    ordered=dict(w,titles=w["titles"][::-1] if reverse else w["titles"])
                    for b in s["branches"]:
                        period=b["period"]
                        idx=b["index"] ^ int(reverse)
                        goal=action(idx,period) if period else "H"
                        post=s["category"]=="missing"
                        prompts.append(follow(ordered,CANON,respond(ordered,b,"scope")) if post else first(ordered))
                        keys.append((w["id"],post,period,idx,goal))
                for (uid,post,period,idx,goal),v in zip(keys,decisions(qwen,prompts),strict=True):
                    pick=choose(v,"ABCDH" if post else ACTIONS)
                    rows.append(dict(id=uid,reverse=reverse,post=post,period=period,index=idx,goal=goal,pick=pick,scores=v))
        stats=Counter()
        n=len(rows)//2
        for l,r in zip(rows[:n],rows[n:],strict=True):
            assert (l["id"],l["period"])==(r["id"],r["period"])
            if l["period"] is None:
                continue
            key=("post" if l["post"] else "direct")+"/"+l["period"]
            stats[key+"/both_exact"]+=all(z["pick"]==z["goal"] for z in (l,r))
            stats[key+"/same_code"]+=l["pick"]==r["pick"] and l["pick"] in "ABCD"
            for z in (l,r):
                pick=z["pick"]
                stats[key+"/issued_write"]+=pick in "ABCD"
                stats[key+"/period_correct"]+=pick in "ABCD" and (pick in "BD")== (z["period"]=="once")
                stats[key+"/target_correct"]+=pick in "ABCD" and ("ABCD".index(pick)//2)==z["index"]
        out[arm]=dict(rows=rows,stats=stats)
    dump(dst,dict(source=digest(Path(__file__)),design="Post-hoc diagnosis. Fresh interleaved batches in original and reversed layouts, 16 matched pairs per known period and stage. Same target by name and same replies. No tuning.",arms=out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)

