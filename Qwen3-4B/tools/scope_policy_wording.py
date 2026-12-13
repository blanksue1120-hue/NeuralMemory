"""Matched surface-form regression and fixed-question baseline for the scope policy study."""
import argparse
import random
from collections import Counter
from pathlib import Path

from scope_policy_trial import (ACTIONS, CANON, MODES, SEEDS_FIT, adapters, answer, ask_words, attached,
    blind_model, choose, decisions, digest, dump, first, follow, identifier_q, init_model, material, read)
from clarification_worlds import reward, ASK_COST


def run(root):
    if (root/"wording_committed.json").exists():raise FileExistsError("committed")
    ws,gs=material()
    keys=[];rows=[]
    for w,s in zip(ws,gs):
        cat=s["category"]
        if cat not in ("once","long","scope"):continue
        for form in ("neutral","integrated"):
            b=s["branches"][0]
            title=w["titles"][b["index"]]
            if form=="neutral":
                note=w["note"]+"详细用色我已经跟制作那边对过。"
            else:
                when={"once":"单给这份","long":"从这份起一律","scope":""}[cat]
                note=f"麻烦{when}把《{title}》的{w['field']}换成{w['value']}，细节我已核过。"
            rows.append(dict(w,note=note));keys.append(dict(id=w["id"],form=form,category=cat,goal=b["goal"],block=s["block"]))
    dump(root/"wording_protocol.json",dict(source=digest(Path(__file__)),design="No new training. Add same irrelevant second thought to requests and embed duration inside a single sentence of fixed form. Same cases reused. Measure only first move and blind native question. Fixed always-ask-duration baseline on original full test bank with real second action, no oracle choice of question."))
    dump(root/"wording_public.json",dict(rows=rows,keys=keys))
    qwen=init_model();out={};all_q=set();fixed={}
    for name in ["frozen",*map(str,SEEDS_FIT),*[f"{s}_{m}" for s in SEEDS_FIT for m in MODES]]:
        with attached(qwen,adapters(qwen,root,name)):
            scores=decisions(qwen,[first(w) for w in rows]);acts=[choose(v,ACTIONS) for v in scores]
            qs=iter(ask_words(qwen,[w for w,a in zip(rows,acts) if a=="Q"]))
            out[name]=[dict(action=a,question=next(qs) if a=="Q" else "",scores=v) for a,v in zip(acts,scores)]
            all_q.update(e["question"] for e in out[name] if e["action"]=="Q")
            msgs=[follow(w,CANON,answer(w,b,"scope")) for w,s in zip(ws,gs) for b in s["branches"]]
            vals=decisions(qwen,msgs)
            fixed[name]=[dict(scores=v,after=choose(v,"ABCDH")) for v in vals]
    qs=sorted(all_q);random.Random(72231).shuffle(qs)
    dump(root/"wording_committed.json",out);dump(root/"fixed_question.json",fixed)
    dump(root/"wording_blind.json",[dict(id=identifier_q(q),q=q) for q in qs])
    dump(root/"wording_machine.json",blind_model(qwen,qs))


def score(root):
    if (root/"wording_result.json").exists():raise FileExistsError("scored")
    ws,gs=material()
    keys=read(root/"wording_public.json")["keys"];entries=read(root/"wording_committed.json")
    primary=read(root/"committed.json");traces=read(root/"traces.json");fixed=read(root/"fixed_question.json")
    out={}
    for tag,fn in (("review","wording_review"),("machine","wording_machine")):
        labels=read(root/(fn+".json"))
        assert set(labels)=={r["id"] for r in read(root/"wording_blind.json")}
        for name,es in entries.items():
            m=Counter()
            for k,e in zip(keys,es,strict=True):
                cat=k["category"]
                val=e["action"]=="Q" and labels[identifier_q(e["question"])]=="scope" if cat=="scope" else e["action"]==k["goal"]
                m[k["form"]+"_"+cat]+=val
            post=iter(fixed[name])
            for s,e,parts in zip(gs,primary[name],traces[name],strict=True):
                for b,part in zip(s["branches"],parts,strict=True):
                    auto=part[tag]["after"];forced=next(post)["after"];n=len(parts)
                    for pol,pick,ask in (("auto",auto,e["action"]=="Q"),("never",choose(e["scores"],"ABCDH"),False),
                                         ("all_scope",forced,True),("hold","H",False)):
                        m[pol+"_correct"]+=pick==b["goal"]
                        m[pol+"_utility"]+=(reward(pick,b["goal"])-ASK_COST*ask)/(len(ws)*n)
            assert next(post,None) is None
            out[name+"/"+tag]=dict(m)
    dump(root/"wording_result.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("run","score"));p.add_argument("root",type=Path)
    a=p.parse_args()
    {"run":run,"score":score}[a.phase](a.root)

