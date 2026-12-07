"""Keep the actual first move fixed, change the second-turn adapter or its observed answer."""
import argparse
from collections import Counter
import json
from pathlib import Path

from autonomous_question_trial import SEEDS_FIT,attached,choose,decisions,loaded
from clarification_worlds import ASK_COST,follow,reward
from clarification_transfer_trial import PARENT
from memory_trial import digest,dump,read
from one_question_trial import init_model,metadata


def run(root):
    root.mkdir(exist_ok=False,parents=True)
    dump(root/"protocol.json",dict(metadata=metadata(),
        design="Post-hoc localization on existing two completed banks. Primary question-only reviewer held fixed. Evaluate the first-fit/second-turn cross with frozen vs the SAME fit, then replay exact responses, replace all replies with an uninformative one, or swap informative replies within mirrored worlds leaving the original goal unchanged. Only actual Q-first cases receive replies. Reuse exact committed first moves; record all raw second choices. This diagnostic does not count either bank as a new held-out trial."))
    qwen=init_model()
    reports={}
    for dataset in (PARENT,PARENT.parent/"clarification-transfer-01"):
        public=read(dataset/"public.json");secrets=read(dataset/"evaluation_only.json")
        c=read(dataset/"committed.json");t=read(dataset/"traces.json")
        plans=[];tasks={};case_lookup={};archived={}
        for model,entries in c.items():
            cached={}
            for i,(w,entry) in enumerate(zip(public,entries,strict=True)):
                for part in t[model][i]:
                    z=part["review"]
                    key=json.dumps(follow(w,entry["question"],z["answer"]),ensure_ascii=False)
                    if key in cached:assert cached[key]==z["after"]
                    cached[key]=z["after"]
            archived[model]=cached
        for fit in map(str,SEEDS_FIT):
            for first_model,last_model in (("frozen",fit),(fit,"frozen"),(fit,fit)):
                plans.append((first_model,last_model))
                for i,(w,s,initial) in enumerate(zip(public,secrets,c[first_model],strict=True)):
                    for j,b in enumerate(s["branches"]):
                        if initial["action"]!="Q":continue
                        original=t[first_model][i][j]["review"]["answer"]
                        donors=[k for k,other in enumerate(s["branches"]) if b["goal"]!="H" and other["goal"]!="H" and other["goal"]!=b["goal"]]
                        swapped=t[first_model][i][donors[0]]["review"]["answer"] if donors else original
                        msgs={"original":original,"unknown":"这件事我也说不清，没有能确认的信息。","swap":swapped}
                        for mode,answer in msgs.items():
                            key=json.dumps(follow(w,initial["question"],answer),ensure_ascii=False)
                            tasks.setdefault(last_model,{})[key]=None
                            case_lookup[first_model,last_model,i,j,mode]=key
        reused={}
        for model,lookup in tasks.items():
            new_keys=[k for k in lookup if k not in archived[model]]
            reused[model]=len(lookup)-len(new_keys)
            with attached(qwen,loaded(qwen,PARENT,model)):
                scores=decisions(qwen,[json.loads(x) for x in new_keys])
            lookup.update({k:archived[model][k] for k in lookup if k in archived[model]})
            lookup.update({k:choose(v,"ABCDH") for k,v in zip(new_keys,scores,strict=True)})
        raw=[];report={}
        for first_model,last_model in plans:
            for mode in ("original","unknown","swap"):
                counter=Counter();values=[]
                for i,(s,initial) in enumerate(zip(secrets,c[first_model],strict=True)):
                    us=[]
                    for j,b in enumerate(s["branches"]):
                        asked=initial["action"]=="Q"
                        final=tasks[last_model][case_lookup[first_model,last_model,i,j,mode]] if asked else initial["action"]
                        counter["branches"]+=1;counter["correct"]+=int(final==b["goal"])
                        counter["wrong_write"]+=int(final!="H" and final!=b["goal"])
                        if asked:
                            counter["asked_branches"]+=1;counter["post_hold"]+=int(final=="H")
                        if asked and b["goal"]!="H" and len(s["branches"])==3:
                            counter["solvable_asked_twins"]+=1
                            counter["solvable_asked_correct"]+=int(final==b["goal"])
                        if asked and mode=="original" and first_model==last_model:
                            assert final==t[first_model][i][j]["review"]["after"]
                        us.append(reward(final,b["goal"])-ASK_COST*asked)
                        raw.append([first_model,last_model,mode,i,j,final])
                    values.append(sum(us)/len(us))
                report[f"{first_model}/{last_model}/{mode}"]=dict(counts=counter,utility=sum(values)/len(values))
        tag=dataset.name;dump(root/(tag+"_decisions.json"),raw)
        reports[tag]=dict(parent_sha=digest(dataset/"committed.json"),arms=report,reused_identical_messages=reused)
    dump(root/"result.json",reports)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    run(p.parse_args().root)
