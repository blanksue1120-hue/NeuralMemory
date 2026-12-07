"""Separate decoding budget from route scoring on new held-out handover and sign prompts."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import re
from time import perf_counter

from correspondence_trial import attach, inputs, turns_for, history, label_sentence
from cross_prompt_benchmark import FORMS
from retention_curve_trial import F, WIDTH, dump, isolated_rows, machine, metadata, torch, worlds, writer_for
from retention_writer_trial import decisions, review, route

FORMS_TO_CHECK = ("handover", "sign")


def completed_action(text, strict):
    if strict is not None:
        return strict
    clean = text.replace("**","")
    names = set(re.findall(r"(?i:\b(?:route|trail|path))\s+([AB])\b", clean))
    if len(names) != 1 or re.search(r"\b(if|unless|either|instead|not|avoid|unsure|unable)\b",clean,re.I):
        return None
    name = next(iter(names))
    for sentence in re.findall(r"[^.!?\n]+[.!?]",clean):
        directive = r"(?i:\b(?:take|follow|choose|select|recommend)\s+(?:the\s+)?(?:marked\s+)?(?:route|trail|path))\s+"+name+r"\b"
        judgement = r"(?i:\b(?:route|trail|path))\s+"+name+r"\s+(?i:is\s+(?:the\s+)?(?:recommended|correct|best|preferred|safest|designated))\b"
        if re.search(directive,sentence) or re.search(judgement,sentence):
            return name
    return None


@torch.no_grad()
def outputs(qwen, d, views, form, full):
    result = []
    eos = qwen.model.generation_config.eos_token_id
    stop = {eos} if isinstance(eos,int) else set(eos)
    for i in range(0,len(views),16):
        batch = views[i:i+16]
        prompt = [turns_for(FORMS[form].format(cue=v["cue"]),history(v["events"]) if full else None)
                  for v in batch]
        tok = inputs(qwen,prompt)
        r = torch.tensor([v["r"] for v in batch],device="cuda")
        with (attach(qwen,r,d,"shared") if d is not None else nullcontext()):
            seq = qwen.model.generate(**tok,use_cache=True,max_new_tokens=112,do_sample=False,
                                      top_k=50,temperature=1.,top_p=1.)
        for generated in seq[:,tok.input_ids.shape[1]:].tolist():
            end = next((j for j,v in enumerate(generated) if v in stop), None)
            ids = generated if end is None else generated[:end]
            pair = {}
            for limit in (48,112):
                text = qwen.tokenizer.decode(ids[:limit],skip_special_tokens=True).strip()
                strict = review(text, route(text,label_sentence(text)))
                pair[limit] = dict(text=text, strict=strict, complete=completed_action(text,strict),
                                   stopped=end is not None and end<limit, visible_ids=min(limit,len(ids)))
            result.append(pair)
    return result


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    dump(root / "protocol.json",dict(metadata=metadata(), seeds=[25013,25031,25057,25073],
         parent="cross-prompt-01", forms=FORMS_TO_CHECK, writer="18101_protected",
         outcome="2x2 contrast: strict past scorer vs completed unambiguous directive, 48-token prefix vs same trajectory to 112",
         safety_check="supplementary rule only when all explicitly named routes agree, a completed direct recommendation exists, and no uncertainty/negation; initially scorable outputs unchanged",
         vote="all 32 paired worlds. Replication of diagnostic if handover sensitivity improves and sign oracle remains weak; no revision of old primary scores."))
    qwen,reader,d=machine()
    writer=writer_for(reader,"18101_protected")
    rows=worlds("G",(25013,25031,25057,25073),8,2)
    dump(root/"worlds.json",rows)
    actual=[]
    for w in rows:
        state=torch.zeros(WIDTH)
        for c,y in w["events"]:
            state=writer.write(state,qwen.feature(c,"write"),2*y-1)
        actual.append(float(state @ F.normalize(reader.heads[0](reader.query(w["cue"])[0]),dim=0)))
    cues=[w["cue"] for w in rows]
    views={"real":isolated_rows(cues,actual),"zero":isolated_rows(cues,[0.]*len(rows)),
           "oracle":isolated_rows(cues,[1. if w["truth"]=="B" else -1. for w in rows]),
           "full":[dict(cue=w["cue"],r=[0.,0.],events=w["events"]) for w in rows]}
    dump(root/"readouts.json",actual)
    result={}
    for form in FORMS_TO_CHECK:
        result[form]={}
        for arm,view in views.items():
            rec=outputs(qwen,None if arm=="full" else d,view,form,arm=="full")
            dump(root/f"{form}_{arm}.json",rec)
            metrics={}
            for lim in (48,112):
                metrics[lim]={"eos":sum(g[lim]["stopped"] for g in rec)}
                for method in ("strict","complete"):
                    pred=[dict(semantic=g[lim][method]) for g in rec]
                    metrics[lim][method]=decisions(pred,rows)
            result[form][arm]=metrics
        print(form,flush=True)
    dump(root/"result.json",dict(metrics=result,seconds=perf_counter()-start,
                                 peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
