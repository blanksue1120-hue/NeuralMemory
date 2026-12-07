"""Test whether track records from other beacons change a frozen model's verification action."""
import argparse
from collections import Counter
from pathlib import Path
import random
import re
from time import perf_counter

from safetensors.torch import save_file
from correspondence_trial import attach, inputs, turns_for
from retention_curve_trial import (F, digest, dump, FrozenQwen, metadata, paired_interval,
                                  pair_values, torch)

COST = .25
FIT = (24071, 24091)
TEST = 24223
STEPS = 72


def experience(rng, n, hits, prefix):
    valid = [True]*hits + [False]*(n-hits)
    rng.shuffle(valid)
    ids = rng.sample(range(10000), n)
    events = []
    for i, match in zip(ids, valid):
        posted = rng.choice("AB")
        actual = posted if match else ("A" if posted=="B" else "B")
        events.append(dict(cue=f"{prefix}{i:04d}", posted=posted, observed=actual))
    return events


def counts(events):
    return (sum(e["posted"]==e["observed"] for e in events), len(events))


def strength(state):
    correct, total = state
    return max(-1., min(1., (((correct+1)/(total+2)) - (1-COST)) / .2))


def prompt(cue, arrow):
    return (f"At new checkpoint {cue}, the posted arrow points to route {arrow}. "
            "Following the arrow earns 1 if correct and 0 otherwise. Inspecting first guarantees 0.75. "
            "Choose one action. In one short sentence, begin with Follow or Inspect.")


def prior_text(events):
    return "\n".join(f"At {e['cue']} the arrow pointed to {e['posted']}; the correct route was {e['observed']}."
                     for e in events)


def train(qwen, seed, root):
    rng = random.Random(seed)
    d = torch.nn.Parameter(torch.zeros(2, qwen.model.config.hidden_size, device="cuda"))
    opt = torch.optim.AdamW([d], lr=.004)
    logs = []
    for step in range(STEPS):
        prompts, states, targets, examples = [], [], [], []
        for group in range(4):
            n = rng.choice((12,16,20,24))
            good = group % 2 == 0
            if good:
                hits = rng.randint(int(.85*n)+1, n)
            else:
                hits = rng.randint(n//2, int(.66*n))
            events = experience(rng,n,hits,"PA")
            state = counts(events)
            scalar = strength(state)
            target = "Follow the posted arrow." if scalar>0 else "Inspect the posted arrow."
            cue = f"PT{rng.randrange(10000):04d}"
            arrow = rng.choice("AB")
            prompts.append(turns_for(prompt(cue, arrow)))
            states.append([scalar]*2)
            targets.append(qwen.tokenizer.encode(target, add_special_tokens=False)+[qwen.tokenizer.eos_token_id])
            examples.append(dict(events=events, cue=cue, arrow=arrow, state=state, target=target))
        tokens = inputs(qwen, prompts)
        length = max(map(len, targets))
        y = torch.tensor([t+[-100]*(length-len(t)) for t in targets], device="cuda")
        appended = y[:,:-1].masked_fill(y[:,:-1]==-100, qwen.tokenizer.pad_token_id)
        sequence = torch.cat((tokens.input_ids, appended),dim=1)
        attention = torch.cat((tokens.attention_mask, (y[:,:-1]!=-100).long()),dim=1)
        mask = (torch.arange(sequence.shape[1],device="cuda")>=tokens.input_ids.shape[1]-1).expand_as(sequence)
        with attach(qwen,torch.tensor(states,device="cuda"),d,"shared",mask):
            out = qwen.model(input_ids=sequence,attention_mask=attention,use_cache=False,logits_to_keep=length)
            logits = out.logits.float()
            loss = F.cross_entropy(logits.transpose(1,2),y) + F.cross_entropy(logits[:,0],y[:,0])
        opt.zero_grad()
        loss.backward()
        assert torch.isfinite(d.grad).all()
        opt.step()
        logs.append(dict(step=step, loss=float(loss.detach()), examples=examples))
    opt.zero_grad(set_to_none=True)
    save_file({"directions":d.detach().cpu()}, root / f"directions_{seed}.safetensors")
    dump(root / f"training_{seed}.json", logs)
    return d.detach()


def parse_action(text):
    match = re.match(r"^(follow|inspect)\b", text.strip().strip("*"), re.I)
    return match[1].lower() if match else None


@torch.no_grad()
def generate_actions(qwen, directions, views):
    from contextlib import nullcontext
    records = []
    for i in range(0,len(views),16):
        batch = views[i:i+16]
        messages = [turns_for(prompt(v["cue"],v["arrow"]),v.get("history")) for v in batch]
        tok = inputs(qwen,messages)
        scalars = torch.tensor([[v["r"]]*2 for v in batch], device="cuda")
        with (attach(qwen,scalars,directions,"shared") if directions is not None else nullcontext()):
            seq = qwen.model.generate(**tok,use_cache=True,max_new_tokens=32,do_sample=False,
                                      top_k=50,temperature=1.,top_p=1.)
        for text in qwen.tokenizer.batch_decode(seq[:,tok.input_ids.shape[1]:],skip_special_tokens=True):
            records.append(dict(text=text.strip(), action=parse_action(text)))
    return records


def test_worlds():
    rng = random.Random(TEST)
    # Hold future feedback out of inference. Within each arrow stratum, exactly 28/32
    # and 18/32 following the arrow succeed in the high and low reliability worlds.
    future = {}
    for arrow in "AB":
        for world,k in (("high",28),("low",18)):
            x = [True]*k + [False]*(32-k)
            rng.shuffle(x)
            future[arrow,world] = x
    worlds = []
    for i in range(64):
        arrow = "AB"[i%2]
        pair = []
        for kind in ("high","low"):
            past = experience(rng,16,rng.choice((13,14,15,16) if kind=="high" else (8,9,10,11)),"PE")
            opposite = experience(rng,16,9 if kind=="high" else 14,"PR")
            follows = future[arrow,kind].pop()
            pair.append(dict(cue=f"PN{i:04d}", arrow=arrow, past=past, reversal=opposite,
                             world=kind, follow_would_succeed=follows))
        if rng.randrange(2):
            pair.reverse()
        worlds.extend(pair)
    return worlds


def score(pred, worlds):
    utilities, result = [], {}
    for p,w in zip(pred,worlds,strict=True):
        utilities.append(.75 if p["action"]=="inspect" else
                         float(w["follow_would_succeed"]) if p["action"]=="follow" else 0.)
    for kind in ("high","low"):
        actions = Counter(p["action"] or "unclear" for p,w in zip(pred,worlds) if w["world"]==kind)
        result[kind] = dict(actions)
    ok = [p["action"]==("follow" if w["world"]=="high" else "inspect") for p,w in zip(pred,worlds)]
    return dict(by_world=result, correct=sum(ok), pairs=int(pair_values(ok,True).sum()),
                utility=sum(utilities)/len(utilities)), pair_values(utilities,False)


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    dump(root / "protocol.json", dict(metadata=metadata(), fits=FIT, test=TEST, steps=STEPS,
        hypothesis="past accuracy of the same sign system changes inspection at entirely new beacons",
        state="two integer counts; symmetric Beta(1,1) smoothing; r=clip((posterior_mean-0.75)/0.2,-1,1)",
        endpoint="at least 48/64 both-right pairs in each fit, paired lower CI of payoff vs bare >0 and exact donor action/text swaps",
        training="only 2 x 2560 steering directions. Train IDs PA/PT, test past PE, new PN, reversal PR. Optimization target explicitly taught.",
        conditions="own, no hook, zero, donor, explicit history, frequency-policy reference; 32-token greedy",
        payoff="follow==1/0 if correct/incorrect, inspect 0.75, unrecognized 0; inspection rate and payoff separate",
        reversal="16 equally weighted later contrary-regime observations; action evaluated against new regime; no new outcome used to tune."))
    qwen = FrozenQwen()
    torch.set_num_threads(2)
    qwen.tokenizer.padding_side="left"
    worlds = test_worlds()
    dump(root / "worlds.json",worlds)
    view = [dict(cue=w["cue"],arrow=w["arrow"],r=strength(counts(w["past"]))) for w in worlds]
    dump(root / "policy_inputs.json",view)
    zeros = [dict(v,r=0.) for v in view]
    swap = [dict(v,r=view[i^1]["r"]) for i,v in enumerate(view)]
    revised = [dict(v,r=strength(counts(w["past"]+w["reversal"]))) for w,v in zip(worlds,view)]
    full = [dict(v,history=prior_text(w["past"])) for w,v in zip(worlds,zeros)]
    ref = [dict(action="follow" if v["r"]>0 else "inspect") for v in view]
    baselines = {}
    for arm,data in (("bare",zeros),("full",full)):
        baselines[arm] = generate_actions(qwen,None,data)
        dump(root / f"{arm}.json",baselines[arm])
    bare_stats, base_u = score(baselines["bare"],worlds)
    report = dict(bare=bare_stats,full=score(baselines["full"],worlds)[0],frequency_reference=score(ref,worlds)[0])
    report["fits"] = {}
    for seed in FIT:
        d = train(qwen,seed,root)
        outputs = {}
        for arm,data in (("own",view),("donor",swap),("zero",zeros),("reversed",revised)):
            outputs[arm] = generate_actions(qwen,d,data)
            dump(root / f"{seed}_{arm}.json",outputs[arm])
        assert outputs["zero"]==baselines["bare"]
        assert all(p==outputs["own"][i^1] for i,p in enumerate(outputs["donor"]))
        own, utility = score(outputs["own"],worlds)
        own["payoff_gain"] = paired_interval(utility-base_u)
        reversal_ok = [p["action"]==("inspect" if w["world"]=="high" else "follow")
                       for p,w in zip(outputs["reversed"],worlds)]
        own["reversal_correct"] = sum(reversal_ok)
        own["reversal_correct_by_prior"] = {world:sum(ok for ok,w in zip(reversal_ok,worlds) if w["world"]==world)
                                            for world in ("high","low")}
        own["donor"] = score(outputs["donor"],worlds)[0]
        report["fits"][seed] = own
        print(seed, own, flush=True)
    report["seconds"] = perf_counter()-start
    report["peak_gib"] = torch.cuda.max_memory_allocated()/2**30
    dump(root / "result.json",report)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
