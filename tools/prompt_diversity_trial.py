"""Controlled trial of training-question diversity using one frozen memory readout."""
import argparse
from collections import Counter
import random
import re
from time import perf_counter
from uuid import uuid4

from memory_trial import read
from correspondence_trial import (
    FrozenQwen, Readouts, RUNS, Path, TRAIN, STEPS, attach, train_batch,
    inputs, turns_for, free_prompt, generate, torch, F, dump, digest,
    save_file, load_file,
)

ORIGINAL = free_prompt("{cue}")
TRAIN_FORMS = [
    ORIGINAL,
    "The signpost reads {cue}. Which route do you recommend, A or B? Answer in a sentence.",
    "I must choose A or B at {cue}. Please tell me which way to go in one sentence.",
    "Recommend a route for someone arriving at beacon {cue}. The options are A and B. Use one sentence.",
]
HELD = {
    "arrival": "I've just reached {cue} and see two trails, A and B. Where should I go from here? One sentence, please.",
    "note": "Leave a one-sentence note for the next traveler at beacon {cue} telling them which of A or B to take.",
    "dispatch": "Dispatch, this is checkpoint {cue}. Send a one-sentence instruction choosing between routes A and B.",
    "map": "My map offers A and B at marker {cue}. In one sentence, what would you advise?",
}
FORMS = {"original": ORIGINAL, **HELD}
TEST_SEEDS = (17107, 17117, 17123, 17137)
PARENT = RUNS / "correspondence-02"


def schedule_for(seed):
    order = list(range(len(TRAIN_FORMS))) * (STEPS // len(TRAIN_FORMS))
    random.Random(90000 + seed).shuffle(order)
    return order


def with_question(qwen, rows, batch, template):
    """Exchange only prompt tokens; preserve every supervised answer token and r."""
    seq, att, _, y, pos, r = batch
    new = inputs(qwen, [turns_for(template.format(cue=w["cue"])) for w in rows])
    old_len = seq.shape[1] - y.shape[1] + 1
    combined = torch.cat((new.input_ids, seq[:, old_len:]), dim=1)
    attention = torch.cat((new.attention_mask, att[:, old_len:]), dim=1)
    mask = (torch.arange(combined.shape[1], device="cuda") >= new.input_ids.shape[1]-1).expand_as(combined)
    return combined, attention, mask, y, pos, r


def fit(qwen, seed, root):
    rows = read(PARENT / f"train_{seed}.json")
    assert len(rows) == STEPS*4
    schedule = schedule_for(seed)
    trace = {}
    directions = {}
    for arm in ("single", "multi"):
        d = torch.nn.Parameter(torch.zeros(2,2560,device="cuda"))
        opt = torch.optim.AdamW([d],lr=0.004)
        losses, prompt_tokens = [], 0
        for step in range(STEPS):
            cases = rows[step*4:step*4+4]
            batch = train_batch(qwen,cases)
            form = schedule[step] if arm == "multi" else 0
            if form:
                batch = with_question(qwen,cases,batch,TRAIN_FORMS[form])
            seq, att, mask, y, pos, r = batch
            prompt_tokens += int(att.sum()) - y.shape[0]*(y.shape[1]-1)
            with attach(qwen,r,d,"shared",mask):
                out = qwen.model(input_ids=seq,attention_mask=att,use_cache=False,logits_to_keep=y.shape[1])
                ce = F.cross_entropy(out.logits.float().transpose(1,2),y,reduction="none")
                loss = ce.mean()+ce[range(len(y)),pos].mean()
            opt.zero_grad()
            loss.backward()
            assert torch.isfinite(d.grad).all()
            opt.step()
            losses.append(float(loss.detach()))
        directions[arm] = d.detach().cpu()
        trace[arm] = dict(losses=losses, training_prompt_tokens=prompt_tokens)
        print("Trained",seed,arm,flush=True)
    ref = load_file(PARENT / f"directions_{seed}.safetensors")["shared"]
    trace["previous_single_max_abs_diff"] = (ref-directions["single"]).abs().max().item()
    dump(root/f"fit_{seed}.json",dict(trace=trace,multi_schedule=schedule))
    save_file(directions,root/f"directions_{seed}.safetensors")
    return {k:v.to("cuda") for k,v in directions.items()}


def route(text, strict):
    # A short, explicit instruction still conveys a route. Discard ambiguous,
    # negated and multiple-route text under the previous conservative rules.
    if strict is not None:
        return strict
    cleaned = text.strip().replace("**","")
    m = re.fullmatch(r"(?:[Rr]oute |[Pp]ath |[Tt]rail )?([AB])[.!]?",cleaned)
    return m[1] if m else None


def decisions(preds,rows):
    ok = [a["semantic"] == w["truth"] for a,w in zip(preds,rows,strict=True)]
    return dict(n=len(ok), correct=sum(ok),
                pairs=sum(ok[i] and ok[i+1] for i in range(0,len(ok),2)),
                unclear=sum(a["semantic"] is None for a in preds))


def pair_flags(preds,rows):
    return [int(all(preds[k]["semantic"] == rows[k]["truth"] for k in (i,i+1)))
            for i in range(0,len(rows),2)]


def pooled_diff(flags, names):
    by_form, by_fit, arrays = {}, Counter(), []
    for form in names:
        fits = []
        for seed in TRAIN:
            a,b = [flags[(form,seed,k)] for k in ("multi","single")]
            diff = [x-y for x,y in zip(a,b)]
            by_fit[seed] += sum(diff)/(len(diff)*len(names))
            fits.append(diff)
        av = [(x+y)/2 for x,y in zip(*fits)]
        by_form[form] = sum(av)/len(av)
        arrays.append(av)
    paired = [sum(g)/len(g) for g in zip(*arrays)]
    rng=random.Random(457)
    boot=sorted(sum(rng.choices(paired,k=len(paired)))/len(paired) for _ in range(10000))
    return dict(delta=sum(paired)/len(paired),ci=[boot[249],boot[9749]],
                by_form=by_form,by_training_seed=dict(by_fit))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    root=args.out or RUNS/("prompt-diversity-"+uuid4().hex)
    root.mkdir(parents=True,exist_ok=False)
    artifacts=[PARENT/"read_heads.safetensors",RUNS/"initial-01/interface.safetensors",
               *(PARENT/f"train_{s}.json" for s in TRAIN)]
    dump(root/"protocol.json",dict(training=TRAIN_FORMS,held=HELD,train_seeds=TRAIN,
         test_seeds=TEST_SEEDS,pairs_per_seed=24,steps=STEPS,lr=0.004,output_layers=[18,30],
         primary="multi minus single fraction of pairs both semantically correct; average four unseen forms and two fits; same 96 paired worlds",
         support="95% paired bootstrap lower bound > 0; both training replicates improve; at least three of four unseen prompts improve; donor and zero checks pass",
         scoring="inherited affirmative sentence rule plus unambiguous short route reply; unclassified counts wrong",
         diagnosis="rank the B branch r relative to its A sibling; do not treat sign as a hard information bound",
         source_hashes={str(f):digest(f) for f in [Path(__file__),Path(__file__).with_name("correspondence_trial.py"),
                                                  Path(__file__).with_name("steering_trial.py"),*artifacts]}))
    start=perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(17003)
    qwen=FrozenQwen()
    qwen.tokenizer.padding_side="left"
    reader=Readouts(qwen)
    reader.heads.load_state_dict(load_file(PARENT/"read_heads.safetensors"))
    reader.heads.eval().requires_grad_(False)
    ds={s:fit(qwen,s,root) for s in TRAIN}
    assert all(p.grad is None for p in qwen.model.parameters())
    ids=[f"J{i:04d}" for i in range(1000)]
    random.Random(17039).shuffle(ids)
    rows=[]
    for seed in TEST_SEEDS:
        rng=random.Random(seed)
        for _ in range(24):
            pair=reader.pair([ids.pop() for _ in range(3)],rng)
            for w in pair:
                w["seed"]=seed
            rows.extend(pair)
    dump(root/"worlds.json",rows)
    flags, scores, checks = {}, {}, {}
    for tag,template in FORMS.items():
        def prompt(cue):
            return template.format(cue=cue)
        def run(name,d,mode,cases=rows):
            answers=generate(qwen,cases,d,"shared",prompt,mode)
            for a in answers:
                a["semantic"]=route(a["text"],a["route"])
            dump(root/f"{tag}_{name}.json",answers)
            return answers
        bare=run("bare",None,"own")
        full=run("full",None,"full")
        scores[tag]={"bare":decisions(bare,rows),"full":decisions(full,rows)}
        checks[tag]={}
        for seed in TRAIN:
            for arm in ("single","multi"):
                name=f"{seed}_{arm}"
                own=run(name,ds[seed][arm],"own")
                flags[(tag,seed,arm)] = pair_flags(own,rows)
                scores[tag][name]=decisions(own,rows)
                # Two full, contiguous inference minibatches, covering test seeds
                # 1 and 3; same padding and shape as the full run.
                idx=list(range(16))+list(range(96,112))
                sub=[rows[i] for i in idx]
                z=run(name+"_zero",ds[seed][arm],"zero",sub)
                swap=run(name+"_swap",ds[seed][arm],"donor",sub)
                checks[tag][name]=dict(n=len(idx),zero_exact=sum(a==bare[i] for a,i in zip(z,idx)),
                    donor_exact=sum(a==own[i^1] for a,i in zip(swap,idx)),
                    zero_pairs=decisions(z,sub)["pairs"],own_pairs=decisions([own[i] for i in idx],sub)["pairs"],
                    swapped_pairs=decisions(swap,sub)["pairs"])
        print(tag,scores[tag],flush=True)
        dump(root/"interim.json",dict(scores=scores,checks=checks))
    unseen=pooled_diff(flags,list(HELD))
    passed=all(v["zero_exact"]==v["donor_exact"]==v["n"] for group in checks.values() for v in group.values())
    supported=(unseen["ci"][0]>0 and min(unseen["by_training_seed"].values())>0 and
               sum(v>0 for v in unseen["by_form"].values())>=3 and passed)
    dump(root/"result.json",dict(scores=scores,checks=checks,controls_pass=passed,
         unseen=unseen,original=pooled_diff(flags,["original"]),supports_improvement=supported,
         seconds=perf_counter()-start,gpu=torch.cuda.get_device_name(),
         torch=str(torch.__version__),peak_alloc_gib=torch.cuda.max_memory_allocated()/1024**3))
    print("Unseen difference",unseen,"supported",supported,flush=True)


if __name__=="__main__":
    main()
