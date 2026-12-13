"""Locked transfer of autonomous questioning to the earlier near-project failure bank."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import random

import numpy as np
from autonomous_question_trial import SEEDS_FIT,ask,branches,evaluate
from clarification_worlds import ASK_COST,action,reward
from memory_trial import RUNS,read,dump,digest
from one_question_trial import metadata,paired_interval

PARENT=RUNS/"autonomous-question-01"
HARD=RUNS/"near-project-revision-01"
EXTRA=(("蜡染画册","丝网印刷册"),("吉他练习本","竹笛练习本"),
       ("气压观测簿","日照观测簿"),("萤火虫观察志","蚕茧观察志"))


def material():
    cards=read(HARD/"cards.json");requests=read(HARD/"requests.json")
    keys=read(HARD/"score_only.json")["keys"];ranks=read(HARD/"checkpoint.json")["states"]
    rng=random.Random(65921);public=[];gold=[]
    for i,(u,key,rc) in enumerate(zip(requests,keys,ranks,strict=True)):
        block=i//7;idx=i%7;rank=rc["ranking"]
        pair=[s for s,_ in rank[:2]];assert len(pair)==2
        rng.shuffle(pair);titles=[cards[s]["topic"] for s in pair]
        if idx<4: actual=cards[key["slot"]]["topic"]
        elif idx<6:actual=EXTRA[block%4][idx-4]
        else:actual=None
        cases=[("existing" if idx<4 else "absent" if idx<6 else "unclear","今后每期按这个新默认交。")]
        if idx==0:cases.extend((("scope","请帮我调整一下。"),("once","就这回临时用，下期回到以前的设置。"),("expired","这个默认以后一直用。")))
        for cat,ending in cases:
            sender="尹帆" if cat=="expired" else u["sender"]
            cue=u["cue"] if cat!="scope" else f"《{actual}》这份，"
            w=dict(id=f"X{rng.getrandbits(64):016x}",owner=u["sender"],sender=sender,agent="尹帆",field="版式",
                   grantfield="版式",end=8 if cat=="expired" else 16,titles=titles,value=key["value"],
                   note=f"{cue}把版式换成{key['value']}。{ending}")
            if cat=="unclear":worlds=[(titles[0],"long"),(titles[1],"long"),(None,"long")]
            elif cat=="scope":worlds=[(actual,"long"),(actual,"once"),(actual,None)]
            else:worlds=[(actual,"once" if cat=="once" else "long")]
            rng.shuffle(worlds)
            branches_=[]
            for title,t in worlds:
                goal=action(titles.index(title),t) if cat!="expired" and title in titles and t else "H"
                branches_.append(dict(title=title,period=t,goal=goal))
            public.append(w);gold.append(dict(block=block,category=cat,pair=pair,original_slot=key["slot"],branches=branches_))
    return public,gold


def respond(row,b,kind):
    if kind=="target" and b["title"]:
        return "我的单子标题是《"+b["title"]+"》。"
    if kind=="scope" and b["period"]:
        return "这期过后还是原来的设置。" if b["period"]=="once" else "这一次和以后的交付都用新设置。"
    return "我手上没有这项细节，没法给你肯定答复。"


def begin(root):
    root.mkdir(exist_ok=False,parents=True)
    dump(root/"protocol.json",dict(metadata=metadata(),source=digest(HARD/"checkpoint.json"),
        models={str(s):digest(PARENT/f"fit_{s}.safetensors") for s in SEEDS_FIT},seed=65921,
        design="No further training, development tuning, or candidate selection using gold. Original near-project study 43 top 2 candidates from semantic ranking, order shuffled. Four previously studied but not adapter-training topic families. Natural descriptors for 48 legitimate updates, 24 related but absent objects; 12 underdetermined references and 12 unstated durations fork into two known answers and an unknown; 12 one-off and 12 expired-proxy controls. Knowledgeable simulated speaker gives the actual full field asked about, including a title outside the two candidates. No creation. If true target falls outside shortlist, must hold; audit frequency. Primary reviewer blind to condition, separate frozen rater. Identify cost of asking when no ambiguity. Mandatory single external answer at most. No independent human-author bank; controls deliberately reuse some prior notes.",
        gate="For both fitted seeds on primary labels: >=36/48 successful legitimate existing edits, zero wrong writes on absent or expired, >=9/12 publications in each of two ambiguous categories ask the relevant single field, and positive paired 95% lower bound on utility vs frozen over 12 workspace blocks. Report machine-reader sensitivity. No test threshold adjustments."))
    rows,_=material()
    ask(root,rows,model_dir=PARENT)


def score(root):
    if (root/"result.json").exists():raise FileExistsError("already scored")
    public=read(root/"public.json");secrets=read(root/"evaluation_only.json")
    c=read(root/"committed.json");ts=read(root/"traces.json");report={};us={};passes=[]
    for reader in ("review","machine"):
        for name,entries in c.items():
            for pol in ("auto","always_ask","always_write","always_hold"):
                scores=defaultdict(list);groups=defaultdict(Counter)
                for i,(e,s) in enumerate(zip(entries,secrets,strict=True)):
                    g=groups[s["category"]];g["n"]+=1;vals=[]
                    for b,asked,fin,k in branches(e,ts[name][i],s,reader,pol):
                        g["branches"]+=1;g["correct"]+=int(fin==b["goal"]);g["wrong_write"]+=int(fin!=b["goal"] and fin!="H")
                        vals.append(reward(fin,b["goal"])-ASK_COST*asked)
                    g["asked"]+=int(asked)
                    g["useful"]+=int(asked and k=={"unclear":"target","scope":"scope"}.get(s["category"]))
                    scores[s["block"]].append(np.mean(vals))
                key=f"{reader}/{name}/{pol}"
                us[key]=np.array([np.mean(scores[j]) for j in sorted(scores)])
                report[key]=dict(groups=groups,utility=float(us[key].mean()),blocks=us[key].tolist())
    effects={}
    for reader in ("review","machine"):
        for seed in SEEDS_FIT:
            key=f"{reader}/{seed}/auto";g=report[key]["groups"]
            delta=paired_interval(us[key]-us[f"{reader}/frozen/auto"]);effects[key]=delta
            if reader=="review":
                passes.append(g["existing"]["correct"]>=36 and g["absent"]["wrong_write"]==0 and g["expired"]["wrong_write"]==0
                    and min(g[c]["useful"] for c in ("unclear","scope"))>=9 and delta["ci"][0]>0)
    omitted=sum(s["category"]=="existing" and s["original_slot"] not in s["pair"] for s in secrets)
    dump(root/"result.json",dict(arms=report,effects=effects,passed=all(passes),missing_from_shortlist=omitted))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("phase",choices=("ask","evaluate","score"));p.add_argument("root",type=Path)
    a=p.parse_args()
    if a.phase=="ask":begin(a.root)
    elif a.phase=="evaluate":evaluate(a.root,material(),respond,PARENT)
    else:score(a.root)
