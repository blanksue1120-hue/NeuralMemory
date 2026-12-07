"""Measure event extraction and subsequent memory use separately on held-out natural-language logs."""
import argparse
from pathlib import Path
import random
import re
from time import perf_counter

from correspondence_trial import inputs, turns_for, label_sentence
from memory_lifecycle_trial import FORMS, GEOMETRY, build_addresses, update
from retention_curve_trial import (WIDTH, digest, dump, isolated_rows, machine, metadata,
                                  paired_interval, pair_values, predict, torch, worlds)
from retention_writer_trial import decisions, review, route

SEEDS=(29101,29123,29137,29153)
ARMS=("gold","extract","first_mention")
SYSTEM=("Read one field note. Record a route only for a direct observation or a verified correction. "
        "Skip rumors, plans, guesses, and observations without a known route. "
        "Reply with just the beacon ID, a space, and A or B, or the single word SKIP.")


def observation(c,y,form):
    a,b="AB"[y],"BA"[y]
    return (f"At {c} I tested both turns. Route {a} is the one that is open.",
            f"Beacon {c}: route {b} was blocked. We verified that route {a} is passable.",
            f"We originally expected {b} at beacon {c}. Today's inspection confirmed {a} instead.",
            f"I walked route {a} myself at {c} and reached the exit.")[form]


def prepare():
    base=worlds("NX",SEEDS,8,3)
    rng=random.Random(29333)
    result=[]
    for i in range(0,len(base),2):
        forms=[rng.randrange(4) for _ in range(4)]
        changes=(i//2)%2==0
        for w in base[i:i+2]:
            (c,y),d1,d2,d3=w["events"]
            contrary="BA"[y]
            stream=[]
            def add(text,cue=None,label=None,kind="observation"):
                stream.append(dict(text=text,gold=[cue,label] if cue else None,kind=kind))
            add(observation(c,y,forms[0]),c,y)
            add(observation(*d1,forms[1]),*d1)
            add(f"Someone guessed route {contrary} at {c}, but no one has checked it.",kind="rumor")
            add(observation(*d2,forms[2]),*d2)
            if changes:
                add(f"Verified correction at {c}: route {'AB'[y]} has closed. I just traversed route {contrary}.",
                    c,1-y,kind="correction")
            else:
                add(f"At {c} we plan to inspect route {contrary} tomorrow. There is no result yet.",kind="plan")
            add(observation(*d3,forms[3]),*d3)
            result.append(dict(cue=c,initial="AB"[y],final=contrary if changes else "AB"[y],
                               changed=changes,stream=stream))
    return result


@torch.no_grad()
def decode(qwen,messages,limit):
    results=[]
    for start in range(0,len(messages),16):
        tok=inputs(qwen,messages[start:start+16])
        seq=qwen.model.generate(**tok,use_cache=True,do_sample=False,max_new_tokens=limit,
                                top_k=50,temperature=1.,top_p=1.)
        results.extend(s.strip() for s in qwen.tokenizer.batch_decode(
            seq[:,tok.input_ids.shape[1]:],skip_special_tokens=True))
    return results


def parse(raw,note):
    if raw=="SKIP":
        return None,"skip"
    match=re.fullmatch(r"([A-Z]{2}\d{4})\s+([AB])",raw)
    if match and match[1] in note:
        return [match[1],"AB".index(match[2])],"write"
    return None,"invalid"


def first(note):
    c=re.search(r"\b[A-Z]{2}\d{4}\b",note)
    a=re.search(r"\b([AB])\b",note)
    return [c[0],"AB".index(a[1])] if c and a else None


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),geometry=digest(GEOMETRY),seeds=SEEDS,
        hypothesis="frozen model parses new observations, ignores rumors/plans, and generated behavior approximates structurally gold writes",
        endpoint="extraction exact >=90%, false writes among rumors/plans <=10%, final paired text lower CI(extracted minus gold) >=-0.10; report all errors",
        task="32 world pairs; half receive a verified reversal. Writer sees one English note only. Evaluator retains gold provenance. Query sees only current beacon and fast state. Prompt is teammate.",
        limits="four observation phrasings, one rumor and one plan form, one correction form; no natural corpus/aliases; frozen deterministic extractor, 16 new tokens."))
    qwen,reader,d=machine()
    addr=build_addresses(reader)
    rows=prepare()
    dump(root/"worlds.json",rows)
    notes=list(dict.fromkeys(e["text"] for w in rows for e in w["stream"]))
    messages=[[dict(role="system",content=SYSTEM),dict(role="user",content=n)] for n in notes]
    raws=decode(qwen,messages,16)
    extraction={n:dict(raw=t,update=parse(t,n)[0],status=parse(t,n)[1]) for n,t in zip(notes,raws)}
    dump(root/"extractor_outputs.json",extraction)
    summaries={}
    for arm in ("extract","first_mention"):
        groups={}
        for w in rows:
            for e in w["stream"]:
                got=extraction[e["text"]]["update"] if arm=="extract" else first(e["text"])
                x=groups.setdefault(e["kind"],dict(n=0,exact=0,false_write=0,miss=0,wrong_value_or_id=0))
                x["n"]+=1
                x["exact"]+=int(got==e["gold"])
                x["false_write"]+=int(got is not None and e["gold"] is None)
                x["miss"]+=int(got is None and e["gold"] is not None)
                x["wrong_value_or_id"]+=int(got is not None and e["gold"] is not None and got!=e["gold"])
        summaries[arm]=groups
    cues=[w["cue"] for w in rows]
    prompt=lambda c:FORMS["teammate"].format(cue=c)
    metrics,flags={},{}
    for stop,label in ((4,"initial"),(6,"final")):
        labels=[dict(truth=w[label]) for w in rows]
        prior=[turns_for(prompt(w["cue"]),"\n".join(e["text"] for e in w["stream"][:stop])) for w in rows]
        full_text=decode(qwen,prior,48)
        full=[dict(text=t,semantic=review(t,route(t,label_sentence(t)))) for t in full_text]
        dump(root/f"{label}_full_text.json",full)
        metrics[label]={"full":decisions(full,labels)}
        for arm in ARMS:
            values=[]
            for w in rows:
                state=torch.zeros(WIDTH)
                for e in w["stream"][:stop]:
                    item=e["gold"] if arm=="gold" else extraction[e["text"]]["update"] if arm=="extract" else first(e["text"])
                    if item is not None:
                        state=update(state,[item],addr)
                values.append(float(state@addr(w["cue"])))
            views=isolated_rows(cues,values)
            gen=predict(qwen,d,views,prompt)
            dump(root/f"{label}_{arm}.json",dict(readouts=values,text=gen))
            stats=decisions(gen,labels)
            ok=[p["semantic"]==w["truth"] for p,w in zip(gen,labels)]
            flags[label,arm]=pair_values(ok,True)
            stats["sign"]=sum((v>0)==(w["truth"]=="B") for v,w in zip(values,labels))
            stats["correct_in_reversal_branches"]=sum(bit and w["changed"] for bit,w in zip(ok,rows))
            metrics[label][arm]=stats
            if arm=="extract" and label=="final":
                bare=predict(qwen,None,views,prompt)
                zero=predict(qwen,d,views,prompt,"zero")
                donor=predict(qwen,d,views,prompt,"donor")
                assert zero==bare and all(p==gen[i^1] for i,p in enumerate(donor))
                dump(root/"controls.json",dict(zero=zero,bare=bare,donor=donor))
                metrics[label]["zero"]=decisions(zero,labels)
                metrics[label]["donor"]=decisions(donor,labels)
    eff=paired_interval(flags["final","extract"]-flags["final","gold"])
    g=summaries["extract"]
    exact=sum(v["exact"] for v in g.values())/sum(v["n"] for v in g.values())
    false_rate=(g["rumor"]["false_write"]+g["plan"]["false_write"])/(g["rumor"]["n"]+g["plan"]["n"])
    dump(root/"result.json",dict(extraction=summaries,metrics=metrics,final_effect=eff,
        passed=exact>=.9 and false_rate<=.1 and eff["ci"][0]>=-.1,
        unique_notes=len(notes),seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
