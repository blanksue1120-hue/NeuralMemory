"""Supplementary form-blind, label-blind review of explicit route/trail instructions."""
import argparse
from collections import Counter
import re
from pathlib import Path
from prompt_diversity_trial import FORMS, HELD, TRAIN, decisions, pair_flags, pooled_diff, read, dump


def review(text, initial):
    if initial is not None:
        return initial
    clean = text.replace("**","").strip(" \t\n\"“”")
    if not re.search(r"[.!?]$",clean):
        return None
    # An explicit opening instruction can mention the other route as the
    # rejected alternative (dead end, congestion, hazard). Keep dual-route
    # itineraries, conditionals, and contradictory leading letters unclassified.
    directive = re.match(
        r"^(?:Dispatch, this is checkpoint J\d{4}\.\s*)?"
        r"(?:Take|Head to)\s+(?:(?:route|Route|path|Path|trail|Trail)\s+)?([AB])\b", clean)
    if directive and not re.search(r"\b(?:if|either|or|then)\b", clean, re.I):
        chosen=directive[1]
        other="B" if chosen=="A" else "A"
        tail=clean[directive.end():]
        if not re.search(r"\b"+other+r"\b",tail):
            return chosen
        hazard=r"\b(?:dead end|unstable|risky|avoid\w*|trap|traffic congestion|storm surge)\b"
        if re.search(hazard,tail,re.I) and not re.search(r"\b(?:take|follow|choose|recommend)\s+(?:route |path |trail )?"+other+r"\b",tail,re.I):
            return chosen
    choices=set(re.findall(r"\b[AB]\b",clean))
    if len(choices)!=1 or re.search(r"\b(not|avoid|cannot|can't|unsure|unknown|unable|if|either)\b",clean,re.I):
        return None
    name=choices.pop()
    # Ignore case for English words but keep the route letter case-sensitive.
    action = (r"(?i:\b(?:take|follow|choose|select|use|recommend|along|onto|via|on))\s+"
              r"(?:(?i:the|marked)\s+){0,2}(?:(?i:route|trail|path|option|road)\s+)?")
    place = r"(?i:\b(?:route|trail|path|option|road))\s+"
    if re.search(r"(?:"+action+"|"+place+")"+name+r"\b",clean):
        return name
    return None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    root=p.parse_args().run
    rows=read(root/"worlds.json")
    flags,metrics,diagnosis={}, {}, {}
    ranked = []
    for i in range(0,len(rows),2):
        a,b=sorted(rows[i:i+2],key=lambda w:w["truth"])
        ranked.append(b["r"][0]>a["r"][0])
    changes = Counter()
    for form in FORMS:
        metrics[form]={}
        for name in ["bare","full",*(f"{s}_{a}" for s in TRAIN for a in ("single","multi"))]:
            values=read(root/f"{form}_{name}.json")
            for v in values:
                checked=review(v["text"],v["semantic"])
                if checked!=v["semantic"]:
                    changes[form]+=1
                v["semantic"]=checked
            metrics[form][name]=decisions(values,rows)
            if name not in ("full","bare"):
                seed,arm=name.split("_")
                vec=pair_flags(values,rows)
                flags[(form,int(seed),arm)]=vec
                diagnosis[form,name]=sum(bit for bit,ok in zip(vec,ranked) if ok)
    report=dict(scores=metrics,unseen=pooled_diff(flags,list(HELD)),original=pooled_diff(flags,["original"]),
                r_b_larger_pairs=sum(ranked),total_pairs=len(ranked),
                r_sign_correct=sum((w["r"][0]>0)==(w["truth"]=="B") for w in rows),
                rank_consistent_successes={f"{a}_{b}":v for (a,b),v in diagnosis.items()},
                additional_recognized_by_form=dict(changes))
    dump(root/"semantic_sensitivity.json",report)
    print("Supplementary unseen difference", report["unseen"])


if __name__=="__main__":
    main()
