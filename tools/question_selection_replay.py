"""Post-hoc paired diagnosis of attribution framing and punctuation on the two spoken banks."""
import argparse
from pathlib import Path
import re
from time import perf_counter

from safetensors.torch import load_file
from audit_question_signal import raters
from learned_one_question_trial import earned,features
from memory_trial import RUNS,digest,dump,read
from one_question_trial import GAPS,decode,init_model,paired_interval
from question_evidence_aid import EXTRACT
from question_signal_trial import SELECTOR


def explicit_field(text):
    # Only a complete single field is permitted, with optional sentence-ending punctuation.
    match=re.fullmatch(r"\s*([AB缺])\s*[。.!！]?\s*",text)
    return match[1] if match else None


def run(root):
    root.mkdir(exist_ok=False,parents=True)
    start=perf_counter()
    dump(root/"protocol.json",dict(kind="Post-hoc component replay. Both original results were known. No new independent test, no downstream route rescore. No changes to completed trials.",
        process="Remove only the quoting envelope added by our own simulator; arbitrary natural text not supported. Replay learned selector on body vs original. Also replay single-field extraction and tolerate one trailing punctuation mark. Outcomes from actual parent free questions and two frozen, pre-existing blind labels. Report both field counts and by-site paired intervals for source gap. Compare logged test 33 strict extraction to ensure replay.",
        code=digest(Path(__file__)),selector=digest(SELECTOR)))
    qwen=init_model()
    weights=load_file(SELECTOR)
    results={}
    for tag,folder in (("32",RUNS/"question-signal-transfer-01"),("33",RUNS/"question-evidence-aid-02")):
        p=read(folder/"public.json"); commit=read(folder/"committed.json")
        from one_question_trial import build
        template=read(folder/"protocol.json")
        _,hidden=build(template["notes"],template["seeds"],"VZ" if tag=="32" else "WY",6)
        bodies=[]
        for w in p:
            if tag=="32":
                head,sep,tail=w["note"].partition("捎来一句话：“")
                assert sep and tail.endswith("”")
                bodies.append(tail[:-1])
            else:
                bodies.append(w["body"])
        fs=features(qwen,[s for w,body in zip(p,bodies) for s in (w["note"],body)])
        texts=decode(qwen,[[dict(role="system",content=EXTRACT),dict(role="user",content=b)] for b in bodies],8)
        outputs=[]; choices={k:[] for k in ("wrapped","body","strict","punctuation")}
        for w,b,raw in zip(p,bodies,texts,strict=True):
            _,wrap=earned(weights,fs[w["note"]])
            _,body=earned(weights,fs[b])
            field=explicit_field(raw)
            for a,s in dict(wrapped=wrap,body=body,
                 strict="source" if raw in ("A","B") else "route" if raw=="缺" else wrap,
                 punctuation="source" if field in ("A","B") else "route" if field=="缺" else wrap).items():
                choices[a].append(s)
            outputs.append(dict(cue=w["cue"],body=b,raw=raw,parsed=field))
        if tag=="33":
            assert [x["extracted"] for x in commit["selection"]]==texts
            assert commit["policies"]["extract"]==choices["strict"]
            assert commit["policies"]["body"]==choices["body"]
            assert commit["policies"]["old"]==choices["wrapped"]
        else:
            assert [k for _,k in commit["picks"]]==choices["wrapped"]
        words={"route":commit["qs"]["plus"],"source":commit["qs"]["minus"]} if tag=="32" else commit["qs"]
        rr={}
        for r,labels in raters(folder).items():
            picks={a:[labels[words[k][i]] for i,k in enumerate(vals)] for a,vals in choices.items()}
            rr[r]={}
            for a,v in picks.items():
                counts={g:sum(s==g and h["gap"]==g for h,s in zip(hidden,v)) for g in GAPS}
                effects={g:paired_interval([int(s==g)-int(base==g) for s,base,h in zip(v,picks["wrapped"],hidden) if h["gap"]==g]) for g in GAPS}
                rr[r][a]=dict(counts=counts,delta_to_wrapped=effects)
        dump(root/(tag+"_raw.json"),dict(extraction=outputs,choices=choices))
        results[tag]=dict(readers=rr,punctuation_accepted=sum(x["raw"]!=x["parsed"] and x["parsed"] is not None for x in outputs),
            hashes={k:digest(folder/k) for k in ("public.json","committed.json","reviewer.json","model_routing.json")})
    dump(root/"result.json",dict(banks=results,seconds=perf_counter()-start))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("root",type=Path)
    run(p.parse_args().root)
