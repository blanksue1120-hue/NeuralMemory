"""Matched writer training with/without a retention penalty on unrelated writes."""
import argparse
from copy import deepcopy
from functools import lru_cache
import random
from time import perf_counter
from uuid import uuid4

from prompt_diversity_trial import HELD, decisions, route, pair_flags
from prompt_diversity_audit import review
from correspondence_trial import generate, free_prompt
from write_replay import (Path, FrozenQwen, RUNS, F, torch, load_file, digest, dump,
                          read, WIDTH, load_readers, trace, sign, stage_summary)
from memory_trial import save_file

TRAIN_SEEDS=(18101,18121)
TEST_SEEDS=(19121,19139,19141,19157)
STEPS=240
BATCH=64
PENALTY=2.0


def make_worlds(prefix,seeds,count):
    ids=[f"{prefix}{n:04d}" for n in range(1000)]
    random.Random(seeds[0]+73).shuffle(ids)
    rows=[]
    for seed in seeds:
        rng=random.Random(seed)
        for _ in range(count):
            cue,d1,d2=(ids.pop() for _ in range(3))
            first=rng.randrange(2)
            noise=[(d1,rng.randrange(2)),(d2,rng.randrange(2))]
            for label in (first,1-first):
                rows.append(dict(cue=cue,truth="AB"[label],seed=seed,
                                 events=[(cue,label),*noise]))
    return rows


def training_batches(num_cues,seed):
    rng=torch.Generator().manual_seed(seed)
    for _ in range(STEPS):
        ix=torch.rand(BATCH,num_cues,generator=rng).argsort(1)[:,:3].clone()
        labels=torch.randint(2,(BATCH,3),generator=rng).float()*2-1
        # Include legitimate same-beacon revisions, shared by both arms.
        revised=torch.rand(BATCH,generator=rng)<0.25
        ix[revised,2]=ix[revised,0]
        labels[revised,2]=-labels[revised,0]
        yield ix,labels


def fit(writer,keys,queries,seed,weight):
    model=deepcopy(writer)
    model.key.requires_grad_(True)
    optimizer=torch.optim.AdamW(model.key.parameters(),lr=0.0005)
    losses=[]
    for ix,labels in training_batches(len(keys),seed):
        state=torch.zeros(BATCH,WIDTH)
        current_losses=[]
        drift_losses=[]
        for t in range(3):
            old=state
            state=model.write(state,keys[ix[:,t]],labels[:,t])
            now=(state*queries[ix[:,t]]).sum(-1)
            current_losses.append(F.mse_loss(now,labels[:,t]))
            if t:
                keep=ix[:,:t]!=ix[:,t,None]
                previous_q=queries[ix[:,:t]]
                before=(old[:,None,:]*previous_q).sum(-1).detach()
                after=(state[:,None,:]*previous_q).sum(-1)
                drift_losses.append(((after-before)[keep]**2).mean())
        # Both arms additionally require correct final recall for each current fact.
        truths=labels.clone()
        truths[:,0]=torch.where(ix[:,2]==ix[:,0],labels[:,2],labels[:,0])
        final=(state[:,None,:]*queries[ix]).sum(-1)
        task=torch.stack(current_losses).mean()+F.mse_loss(final,truths)
        retention=torch.stack(drift_losses).mean()
        loss=task+weight*retention
        optimizer.zero_grad()
        loss.backward()
        assert torch.isfinite(model.key.weight.grad).all()
        optimizer.step()
        losses.append([task.item(),retention.item()])
    optimizer.zero_grad(set_to_none=True)
    return model.eval().requires_grad_(False),losses


def pick_threshold(dev):
    candidates=[i/100 for i in range(-150,151)]
    return max(candidates,key=lambda t:(
        sum((w["steps"][2]["score"]>t)==(w["truth"]=="B") for w in dev),-abs(t)))


def summary(records,threshold):
    stages=stage_summary(records)
    final=[w["steps"][2] for w in records]
    flips=[w["steps"][3] for w in records]
    current_correct=sum(sign(t["new_item_score"])=="AB"[w["events"][2][1]]
                        for w,t in zip(records,final))
    return dict(stages=stages,threshold=threshold,
                calibrated=sum((t["score"]>threshold)==(w["truth"]=="B") for w,t in zip(records,final)),
                latest_write=current_correct,
                revised_correct=sum(sign(t["score"])!=w["truth"] for w,t in zip(records,flips)),
                mean_final_abs_drift=sum(abs(w["steps"][2]["score"]-w["steps"][0]["score"])
                                         for w in records)/len(records))


def interval(diff_by_seed):
    # Average training replicas before resampling the same paired test worlds.
    d=[sum(v)/len(v) for v in zip(*diff_by_seed)]
    rng=random.Random(922)
    boot=sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(10000))
    return dict(delta=sum(d)/len(d),ci=[boot[249],boot[9749]],
                by_fit=[sum(v)/len(v) for v in diff_by_seed])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    root=args.out or RUNS/("retention-"+uuid4().hex)
    root.mkdir(parents=True,exist_ok=False)
    direction=RUNS/"correspondence-02/directions_15011.safetensors"
    dump(root/"protocol.json",dict(train=TRAIN_SEEDS,test=TEST_SEEDS,dev=[18701],steps=STEPS,
         batch=BATCH,lr=0.0005,lambda_retention=PENALTY,lambda_control=0,
         primary="zero-threshold sign accuracy after two distractors, protection minus matched control",
         support="positive lower paired 95% interval and positive effect in both training repetitions",
         secondary="newest distractor accuracy, post-revision target, global dev threshold, free paired-correct rates for original and note",
         thresholds="each arm fixed from separate 32-pair development set; never used in generation",
         source=digest(Path(__file__)),direction_sha=digest(direction),
         writer_sha=digest(RUNS/"initial-01/interface.safetensors"),
         read_heads_sha=digest(RUNS/"correspondence-02/read_heads.safetensors")))
    start=perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(18101)
    qwen=FrozenQwen()
    qwen.tokenizer.padding_side="left"
    qwen.feature=lru_cache(maxsize=None)(qwen.feature)
    reader=load_readers(qwen)
    ds=load_file(direction)["shared"].to("cuda")
    training_cues=[f"U{n:04d}" for n in range(240)]
    keys=torch.stack([qwen.feature(c,"write") for c in training_cues])
    qs=torch.stack([F.normalize(reader.heads[0](reader.query(c)[0]),dim=0) for c in training_cues])
    arms={"parent":reader.writer}
    for seed in TRAIN_SEEDS:
        for arm,weight in (("control",0.),("protected",PENALTY)):
            name=f"{seed}_{arm}"
            arms[name],losses=fit(reader.writer,keys,qs,seed,weight)
            save_file({"key.weight":arms[name].key.weight.detach()},root/f"{name}.safetensors")
            dump(root/f"{name}_loss.json",losses)
            print("Trained",name,flush=True)
    dev=make_worlds("V",[18701],32)
    test=make_worlds("K",TEST_SEEDS,24)
    dump(root/"dev_worlds.json",dev)
    dump(root/"worlds.json",test)
    # A fourth, corrective write is measured separately. Generation uses step 3.
    revised=[dict(w,events=[*w["events"],(w["cue"],int(w["truth"]=="A"))]) for w in test]
    thresholds={}
    all_records={}
    summaries={}
    for name,model in arms.items():
        dev_rec=trace(qwen,reader,model,dev)
        dump(root/f"{name}_dev.json",dev_rec)
        thresholds[name]=pick_threshold(dev_rec)
    for name,model in arms.items():
        rec=trace(qwen,reader,model,revised)
        dump(root/f"{name}_test.json",rec)
        all_records[name]=rec
        summaries[name]=summary(rec,thresholds[name])
        print(name,[s["correct"] for s in summaries[name]["stages"]],flush=True)
    diffs=[]
    for seed in TRAIN_SEEDS:
        hits=[]
        for arm in ("protected","control"):
            rec=all_records[f"{seed}_{arm}"]
            hits.append([int(sign(w["steps"][2]["score"])==w["truth"]) for w in rec])
        d=[a-b for a,b in zip(*hits)]
        diffs.append([(x+y)/2 for x,y in zip(d[::2],d[1::2])])
    readout_effect=interval(diffs)
    dump(root/"readout_report.json",dict(arms=summaries,effect=readout_effect))
    prompts={"original":free_prompt,"note":lambda c:HELD["note"].format(cue=c)}
    generation={}
    for tag,prompt in prompts.items():
        def run(name,rows,mode,d):
            preds=generate(qwen,rows,d,"shared",prompt,mode)
            for p in preds:
                p["semantic"]=review(p["text"],route(p["text"],p["route"]))
            dump(root/f"{tag}_{name}.json",preds)
            return preds
        bare_rows=[dict(w,r=[0.,0.]) for w in test]
        bare=run("bare",bare_rows,"own",None)
        full=run("full",bare_rows,"full",None)
        scores={k:decisions(v,test) for k,v in (("bare",bare),("full",full))}
        paired={}
        checks={}
        for name,rec in all_records.items():
            rows=[dict(w,r=[v["steps"][2]["score"]]*2) for w,v in zip(test,rec)]
            own=run(name,rows,"own",ds)
            scores[name]=decisions(own,test)
            paired[name]=pair_flags(own,test)
            idx=list(range(16))+list(range(96,112))
            sub=[rows[i] for i in idx]
            z=run(name+"_zero",sub,"zero",ds)
            donor=run(name+"_swap",sub,"donor",ds)
            checks[name]=dict(n=len(idx),zero=sum(v==bare[i] for v,i in zip(z,idx)),
                              swap=sum(v==own[i^1] for v,i in zip(donor,idx)))
        effect=interval([[a-b for a,b in zip(paired[f"{s}_protected"],paired[f"{s}_control"])]
                         for s in TRAIN_SEEDS])
        generation[tag]=dict(scores=scores,checks=checks,effect=effect)
        print(tag,scores,effect,flush=True)
    dump(root/"result.json",dict(readout=summaries,readout_effect=readout_effect,
         generation=generation,seconds=perf_counter()-start,device=torch.cuda.get_device_name(),
         peak_alloc_gib=torch.cuda.max_memory_allocated()/1024**3,torch=str(torch.__version__)))
    assert all(c["zero"]==c["swap"]==c["n"] for g in generation.values() for c in g["checks"].values())


if __name__=="__main__":
    main()
