"""Higher-step-size fit and development-only gain selection for two question directions."""
import argparse
from collections import Counter
from pathlib import Path
import random
import time

from safetensors.torch import load_file,save_file
from free_one_question_trial import blind_model,identifier
from learned_one_question_trial import earned,features
from memory_trial import digest,dump
from one_question_trial import build,init_model,metadata,torch
from question_signal_trial import SELECTOR,SEED,evaluate,generate,train

DEV={"route":["我自己走了一趟。说起地名来，我把能通的那条忘记告诉你了。",
              "岔口那边我今天刚穿过来，是我自己仔细查过的，电话里没法给你指。"],
     "source":["最新记录是通路 {claim}。关于来历你可不能乱猜。","通车的是 {claim}，电台只播到这里。"]}
TEST={"route":["我去过，从入口一直走到了出口。我画在背面的那条线，你翻不到。",
               "我自个儿刚走了一遭，说了一大通，倒忘记说是哪条线通。",
               "A和B的牌子我都见过，我是从通的那边过来的，但录音缺了我指路的那句。",
               "我人已经到对面，A跟B我走成了一边。表背后选的是啥，你手里这张没印出来。"],
      "source":["你记成 {claim} 就行。这条口信谁最早经手，我前面还没提。",
                "路名我念清楚了，{claim} 可以过。这话的来头刚好没录进去。",
                "A、B俩名字都好认，现在的说法是 {claim} 通。怎么得来的，你只听这句可听不出。",
                "两块牌印着 A 和 B，给你的口信落在 {claim}。至于是谁去看的，得另说。"]}
DEV_SEEDS=(52201,52223)
TEST_SEEDS=(52301,52321,52343,52363)
GAINS=(.5,1.,1.5)


def ask(root):
    root.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),selector_sha=digest(SELECTOR),train_seed=SEED,
        test_seeds=TEST_SEEDS,dev_seeds=DEV_SEEDS,dev=DEV,test=TEST,
        fit="Same 72 steps, batches, initialization, questions, training seed, decoder and both layers as 30. AdamW step size .06 (old .005). Only gain chosen on separate development. Preserve raw direction and the scaled selected copy.",
        selection="Dev 8 public notes. For gains .5,1,1.5 rank by both-sign successes from blind frozen text classifier, then minimum distinct questions across signs, then lowest gain. No evaluation on actual final worlds until this choice is saved.",
        tests="Same 75% paired sign criterion, zero/no hook equality and realized accuracy superiority vs zero and reversed with two text-only readers as study 30. New test sites and new note wordings. Also disclose stock wording: distinct phrases, max frequency, exact training targets. No improvement claim relative to study 30 on different test sets."))
    qwen=init_model()
    torch.manual_seed(SEED)
    d=train(qwen,root,learning_rate=.06)
    dev,_=build(DEV,DEV_SEEDS,"QDEV",2)
    scores=[]
    for gain in GAINS:
        plus=generate(qwen,dev,d*gain,1)
        minus=generate(qwen,dev,d*gain,-1)
        labels=blind_model(qwen,list(dict.fromkeys(plus+minus)))
        both=sum(labels[a]=="route" and labels[b]=="source" for a,b in zip(plus,minus))
        scores.append(dict(gain=gain,plus=plus,minus=minus,labels=labels,both=both,
                           min_distinct=min(len(set(plus)),len(set(minus)))))
    best=max(scores,key=lambda x:(x["both"],x["min_distinct"],-x["gain"]))
    d=d*best["gain"]
    dump(root/"dev_selection.json",dict(winner=best["gain"],scores=scores,public=dev))
    save_file({"directions":d.cpu()},root/"selected_directions.safetensors")
    public,_=build(TEST,TEST_SEEDS,"XR",8)
    f=features(qwen,[w["note"] for w in public]); weights=load_file(SELECTOR)
    picks=[earned(weights,f[w["note"]]) for w in public]
    all_q={arm:generate(qwen,public,d,sign) for arm,sign in (("plus",1),("minus",-1),("zero",0),("bare",None))}
    dump(root/"public.json",public)
    dump(root/"committed.json",dict(questions=all_q,selector=picks))
    unique=sorted(set(q for v in all_q.values() for q in v))
    random.Random(52379).shuffle(unique)
    dump(root/"blind.json",[dict(id=identifier(q),q=q) for q in unique])
    dump(root/"model_routing.json",blind_model(qwen,unique))
    dump(root/"ask_runtime.json",dict(seconds=time.perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))
    print("committed",len(public),len(unique),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("ask","evaluate"))
    p.add_argument("root",type=Path)
    a=p.parse_args()
    if a.phase=="ask":
        ask(a.root)
    else:
        evaluate(a.root,TEST,TEST_SEEDS,"XR",8)
