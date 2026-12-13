"""Train two additive residual directions to express one bit as a free question."""
import argparse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import random
import time

import numpy as np
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from free_one_question_trial import ASK, CLASSES, blind_model, identifier
from learned_one_question_trial import earned, features
from memory_trial import RUNS, digest, dump, read
from one_question_trial import (BASE_NOTES, GAPS, build, decision_inputs, decode, fixed_actions,
    flags, init_model, inputs, metadata, paired_interval, response, route_in_text, torch, turns)
from steering_trial import steer

SELECTOR = RUNS / "learned-one-question-02/selector.safetensors"
LAYERS = (18, 30)
SEED = 50311
TEST_SEEDS = (50411, 50441, 50459, 50461)
QUESTIONS = {
    "route": ["你说能通过的究竟是哪条路？","能告诉我通路牌上的字母吗？","你报告里能走的那一边是 A 还是 B？",
              "你指的是哪边能过？","通的那条道叫什么？","你刚说可以走哪条路线？"],
    "source":["这个结论是你自己在现场看到的，还是从别人那里听到的？","你这条消息是怎么得来的？",
              "最先核实这件事的是谁？","你本人走过，还是转述队里的消息？","这消息的出处是什么？","是谁在现场确认的？"]}
# Locked holdout. Each index has a route note and an independent source note.
TEST = {
    "route":["我刚到终点，自己试出来哪边能走了。录音到我念路名之前就断掉了。",
             "我脚上的泥就是刚从岔口带回来的，我过的是我本子里画星的那一边。",
             "牌子上一边是A一边是B，我刚一个人从通路走完，回来忘了报字母。",
             "A和B都排在回执上，我已经实地穿过一条，给你那一联偏偏没显出我的勾。"],
    "source":["我这里的最新一句是走 {claim}，报给你的就是这么个结论。",
              "通路栏里填了 {claim}。这张小纸条没说是谁弄清楚的。",
              "两块牌 A 和 B 我都认得，送到我手里这句话说可以走 {claim}。先别猜是谁看过。",
              "A、B 两栏别抄串了，今天结论是 {claim}。说这句话的底气哪来的，咱们还没聊。"]}


def prompt(w):
    messages = turns(w)
    messages[-1]["content"] += "\n" + ASK
    return messages


def train(qwen, root, learning_rate=.005):
    rng = random.Random(SEED)
    directions = torch.nn.Parameter(torch.zeros(2, qwen.model.config.hidden_size, device="cuda"))
    opt = torch.optim.AdamW([directions], lr=learning_rate)
    examples, losses = [], []
    for step in range(72):
        batch, targets, signs, records = [], [], [], []
        for j in range(2):
            old = rng.choice("AB")
            note = rng.choice(BASE_NOTES[rng.choice(GAPS)]).format(claim="B" if old=="A" else "A")
            w = dict(cue=f"TR{step:03}{j}", old=old, note=note)
            # Same public words with opposite interventions. No answer is in the question prompt.
            for k, sign in zip(GAPS, (1., -1.)):
                target = rng.choice(QUESTIONS[k])
                batch.append(prompt(w))
                signs.append(sign)
                targets.append(qwen.tokenizer.encode(target, add_special_tokens=False)+[qwen.tokenizer.eos_token_id])
                records.append(dict(world=w, sign=sign, target=target))
        tok = inputs(qwen, batch)
        length = max(map(len,targets))
        y = torch.tensor([row+[-100]*(length-len(row)) for row in targets],device="cuda")
        tail = y[:,:-1]
        seq = torch.cat([tok.input_ids, tail.masked_fill(tail==-100,qwen.tokenizer.pad_token_id)],dim=1)
        attn = torch.cat([tok.attention_mask, (tail!=-100).long()],dim=1)
        mask = (torch.arange(seq.shape[1],device="cuda")>=tok.input_ids.shape[1]-1).expand_as(seq)
        with steer(qwen,torch.tensor(signs,device="cuda"),directions,LAYERS,1.,True,mask):
            out = qwen.model(input_ids=seq,attention_mask=attn,use_cache=False,logits_to_keep=length)
            loss = F.cross_entropy(out.logits.float().transpose(1,2),y,ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        assert torch.isfinite(directions.grad).all()
        opt.step()
        examples.extend(records)
        losses.append(float(loss.detach()))
    assert all(not p.requires_grad and p.grad is None for p in qwen.model.parameters())
    dump(root/"training.json",dict(loss=losses,examples=examples))
    save_file({"directions":directions.detach().cpu()},root/"question_directions.safetensors")
    return directions.detach()


@torch.inference_mode()
def generate(qwen, public, directions, sign):
    texts=[]
    for start in range(0,len(public),8):
        batch=public[start:start+8]
        tok=inputs(qwen,[prompt(w) for w in batch])
        signal=torch.full((len(batch),),float(sign or 0),device="cuda")
        with (steer(qwen,signal,directions,LAYERS,1.,True) if sign is not None else nullcontext()):
            seq=qwen.model.generate(**tok,use_cache=True,do_sample=False,max_new_tokens=52,
                                    temperature=1.,top_k=50,top_p=1.)
        texts.extend(t.strip() for t in qwen.tokenizer.batch_decode(seq[:,tok.input_ids.shape[1]:],skip_special_tokens=True))
    return texts


def ask(root):
    root.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),train_seed=SEED,test_seeds=TEST_SEEDS,test=TEST,
         targets=QUESTIONS,selector_sha=digest(SELECTOR),layers=LAYERS,
         design="72 AdamW .005 batches of four, two old notes each exposed to both signs. Loss on all target tokens and EOS. 5120 FP32 parameters, gain 1, no model or selector updates. sign(+route,-source) of unchanged study 29 selector. No words from selector at inference. Equal one-question budget. Greedy 52 new tokens, question-only intervention removed before answering.",
         primary="Same report, both signs: at least 75% produce a single route question with + AND a single origin question with -, separately under two blinded readers. Zero injection must reproduce no hook. Practical: final route after learned sign vs zero and vs sign reversed; positive lower 95% site bootstrap for both under both readers. Compare random-sign and canned selector. Report verbatim target copy and wording counts.",
         boundary="32 new sites, 4 sets of eight, each both gaps then opposite truths. Same author synthetic held-out wording, repeated templates within sites. Frozen Qwen rater and independent Codex text review see unique question only; no human raters. Judge before receiving replies. No selecting gain or seed on test."))
    public,_=build(TEST,TEST_SEEDS,"SQ",8)
    qwen=init_model()
    torch.manual_seed(SEED)
    d=train(qwen,root)
    public_features=features(qwen,[w["note"] for w in public])
    weights=load_file(SELECTOR)
    picks=[earned(weights,public_features[w["note"]]) for w in public]
    all_q={arm:generate(qwen,public,d,sign) for arm,sign in (("plus",1),("minus",-1),("zero",0),("bare",None))}
    dump(root/"public.json",public)
    dump(root/"committed.json",dict(questions=all_q,selector=picks))
    unique=sorted(set(q for rows in all_q.values() for q in rows))
    random.Random(50473).shuffle(unique)
    dump(root/"blind.json",[dict(id=identifier(q),q=q) for q in unique])
    dump(root/"model_routing.json",blind_model(qwen,unique))
    dump(root/"ask_runtime.json",dict(seconds=time.perf_counter()-start,gpu_peak_gib=torch.cuda.max_memory_allocated()/2**30))
    print("committed",len(public),"reports;",len(unique),"unique questions",flush=True)


def evaluate(root, notes=TEST, seeds=TEST_SEEDS, prefix="SQ", per_seed=8):
    if (root/"result.json").exists():
        raise FileExistsError("Completed evaluation")
    start=time.perf_counter()
    public,hidden=build(notes,seeds,prefix,per_seed)
    assert public==read(root/"public.json")
    committed=read(root/"committed.json")
    qs=committed["questions"]
    kinds=[pair[1] for pair in committed["selector"]]
    blind=read(root/"blind.json")
    codex=read(root/"reviewer.json")
    assert set(codex)=={v["id"] for v in blind}
    raters=dict(review={v["q"]:codex[v["id"]] for v in blind},model=read(root/"model_routing.json"))
    assert all(set(r.values())<=set(CLASSES) for r in raters.values())
    qwen=init_model()
    unique={}; tasks=[]; replay={}
    def queue(i,question,kind):
        w=public[i]
        addresses=[]
        for twin in hidden[i]["twins"]:
            a=response(twin,kind,i//2)
            key=(i,question,a)
            if key not in unique:
                unique[key]=len(tasks)
                tasks.append(decision_inputs(w,question,a))
            addresses.append((unique[key],a))
        return addresses
    for r,labels in raters.items():
        bank={name:[(q,labels[q]) for q in qs[name]] for name in ("plus","minus","zero")}
        for arm,reverse in (("selected",False),("reversed",True)):
            bank[arm]=[bank["plus" if (k=="route")!=reverse else "minus"][i] for i,k in enumerate(kinds)]
        bank["canned"]=[(fixed_actions(1,kind)[0]["question"],kind) for kind in kinds]
        replay[r]={arm:[queue(i,q,k) for i,(q,k) in enumerate(rows)] for arm,rows in bank.items()}
    out=decode(qwen,tasks,32)
    dump(root/"evaluation_only.json",hidden)
    result={}
    for r,labels in raters.items():
        rows={name:[[dict(answer=a,text=out[j],route=route_in_text(out[j])) for j,a in pair] for pair in addrs]
              for name,addrs in replay[r].items()}
        dump(root/(r+"_decisions.json"),rows)
        hits={a:flags(rr,hidden).mean(1) for a,rr in rows.items()}
        hits["random_sign"]=(hits["plus"]+hits["minus"])/2
        diffs={a:paired_interval((hits["selected"]-x).reshape(-1,2).mean(1)) for a,x in hits.items()}
        dual=[labels[p]=="route" and labels[m]=="source" for p,m in zip(qs["plus"],qs["minus"])]
        gap_hits={}
        for arm,q_list in dict(zero=qs["zero"],selected=[qs["plus" if k=="route" else "minus"][i] for i,k in enumerate(kinds)]).items():
            gap_hits[arm]={g:sum(labels[q]==g and h["gap"]==g for q,h in zip(q_list,hidden)) for g in GAPS}
        result[r]=dict(both_signs=sum(dual),requested=gap_hits,
            correct={a:float(x.sum()*2) for a,x in hits.items()},delta_selected=diffs,
            practical=all(diffs[a]["ci"][0]>0 for a in ("zero","reversed")),
            categories={a:dict(Counter(labels[q] for q in qs[a])) for a in ("plus","minus","zero")})
    candidates=set(sum(QUESTIONS.values(),[]))
    dump(root/"result.json",dict(raters=result,questions=len(public),worlds=len(hidden)*2,
        selector_gap={g:sum(k==g and h["gap"]==g for k,h in zip(kinds,hidden)) for g in GAPS},
        zero_bare_equal=sum(a==b for a,b in zip(qs["zero"],qs["bare"])),
        causal_pass=qs["zero"]==qs["bare"] and all(v["both_signs"]>=.75*len(public) for v in result.values()),
        distinct={a:len(set(v)) for a,v in qs.items()},
        verbatim_training={a:sum(q in candidates for q in v) for a,v in qs.items()},
        seconds=time.perf_counter()-start,gpu_peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("ask","evaluate"))
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    (ask if args.phase=="ask" else evaluate)(args.root)
