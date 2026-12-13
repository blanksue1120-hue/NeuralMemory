"""Test read-layer -> injection-layer correspondence with one common fast state."""
import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import random
from time import perf_counter
from uuid import uuid4

from steering_trial import (FrozenQwen, ReaderWriter, WIDTH, RUNS, free_prompt,
                            paraphrase, inputs, turns_for, history, steer, metrics,
                            label_sentence, load_file, save_file, digest, dump, F, torch)

LAYERS = (18, 30)
WIRING = {"shared": (0, 0), "matched": (0, 1), "crossed": (1, 0)}
TRAIN = (15011, 15013)
TEST = (15101, 15107, 15121, 15131)
STEPS = 96


class Readouts:
    def __init__(self, qwen):
        self.qwen = qwen
        self.writer = ReaderWriter(2560)
        self.writer.load_state_dict(load_file(RUNS/"initial-01"/"interface.safetensors"))
        self.writer.eval().requires_grad_(False)
        prototype = torch.nn.Linear(2560, WIDTH, bias=False)
        self.heads = torch.nn.ModuleList([prototype, torch.nn.Linear(2560, WIDTH, bias=False)])
        self.heads[1].load_state_dict(prototype.state_dict())
        self.cache = {}

    @torch.no_grad()
    def query(self, cue):
        if cue not in self.cache:
            tok = self.qwen.tokenizer("Query about beacon "+cue,return_tensors="pt").to("cuda")
            out = self.qwen.model.model(**tok, use_cache=False, output_hidden_states=True)
            self.cache[cue] = [F.normalize(out.hidden_states[l][0,-1].float().cpu(),dim=0)
                               for l in LAYERS]
        return self.cache[cue]

    def fit(self,cues):
        keys = torch.stack([self.qwen.feature(c,"write") for c in cues])
        h = [torch.stack([self.query(c)[i] for c in cues]) for i in range(2)]
        optimizer = torch.optim.AdamW(self.heads.parameters(), lr=0.002)
        rng = torch.Generator().manual_seed(14991)
        for _ in range(200):
            ix = torch.rand(64,len(cues),generator=rng).argsort(dim=1)[:,:3]
            y = torch.randint(2,(64,3),generator=rng).float()*2-1
            m = torch.zeros(64,WIDTH)
            for j in range(3):
                m = self.writer.write(m,keys[ix[:,j]],y[:,j])
            losses = []
            for head,features in zip(self.heads,h):
                q = F.normalize(head(features[ix[:,0]]),dim=-1)
                losses.append(F.mse_loss((m*q).sum(-1),y[:,0]))
            optimizer.zero_grad()
            sum(losses).backward()
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        self.heads.eval().requires_grad_(False)

    @torch.no_grad()
    def pair(self,cues,rng):
        cue = cues[0]
        keys = [self.qwen.feature(c,"write") for c in cues]
        qs = [F.normalize(head(x),dim=0) for head,x in zip(self.heads,self.query(cue))]
        first = rng.randrange(2)
        noise = [rng.randrange(2),rng.randrange(2)]
        rows = []
        for target in (first,1-first):
            labels = [target,*noise]
            state = torch.zeros(WIDTH)
            for key,label in zip(keys,labels):
                state = self.writer.write(state,key,2*label-1)
            rows.append(dict(cue=cue,truth="AB"[target],r=[float(state@q) for q in qs],
                             events=list(zip(cues,labels))))
        return rows


def strengths(rows,device="cuda"):
    return torch.tensor([r["r"] for r in rows],device=device)


def attach(qwen,r,d,arm,mask=None):
    with_stack = ExitStack()
    try:
        for dest,src in enumerate(WIRING[arm]):
            with_stack.enter_context(steer(qwen,r[:,src],d[dest:dest+1],(LAYERS[dest],),
                                           1.0,True,mask))
    except BaseException:
        with_stack.close()
        raise
    return with_stack


def train_batch(qwen,rows):
    tok=inputs(qwen,[turns_for(free_prompt(w["cue"])) for w in rows])
    target=[]
    route_positions=[]
    for row in rows:
        prefix=f"At beacon {row['cue']}, take route"
        prefix_ids=qwen.tokenizer.encode(prefix,add_special_tokens=False)
        name=qwen.tokenizer.encode(" "+row["truth"],add_special_tokens=False)
        assert len(name)==1
        target.append(prefix_ids+name+qwen.tokenizer.encode(".",add_special_tokens=False)+[qwen.tokenizer.eos_token_id])
        route_positions.append(len(prefix_ids))
    y=torch.tensor(target,device="cuda")
    seq=torch.cat((tok.input_ids,y[:,:-1]),dim=1)
    att=torch.cat((tok.attention_mask,torch.ones_like(y[:,:-1])),dim=1)
    mask=(torch.arange(seq.shape[1],device="cuda")>=tok.input_ids.shape[1]-1).expand_as(seq)
    return seq,att,mask,y,route_positions,strengths(rows)


def train(qwen,reader,cues,seed,root):
    rng=random.Random(seed)
    batches=[]
    worlds=[]
    for _ in range(STEPS):
        rows=[]
        for _ in range(2):
            rows.extend(reader.pair(rng.sample(cues,3),rng))
        worlds.extend(rows)
        batches.append(train_batch(qwen,rows))
    dump(root/f"train_{seed}.json",worlds)
    result={}
    for arm in WIRING:
        d=torch.nn.Parameter(torch.zeros(2,2560,device="cuda"))
        opt=torch.optim.AdamW([d],lr=0.004)
        losses=[]
        for seq,att,mask,y,route,r in batches:
            with attach(qwen,r,d,arm,mask):
                out=qwen.model(input_ids=seq,attention_mask=att,use_cache=False,logits_to_keep=y.shape[1])
                ce=F.cross_entropy(out.logits.float().transpose(1,2),y,reduction="none")
                loss=ce.mean()+ce[range(len(y)),route].mean()
            opt.zero_grad()
            loss.backward()
            if not torch.isfinite(d.grad).all():
                raise RuntimeError("Nonfinite gradient")
            opt.step()
            losses.append(float(loss.detach()))
        result[arm]=d.detach()
        dump(root/f"loss_{seed}_{arm}.json",losses)
        print("trained",seed,arm,flush=True)
    save_file({k:v.cpu() for k,v in result.items()},root/f"directions_{seed}.safetensors")
    return result


@torch.no_grad()
def generate(qwen,rows,d,arm,prompt,mode="own"):
    outputs=[]
    for start in range(0,len(rows),16):
        batch=rows[start:start+16]
        turns=[turns_for(prompt(w["cue"]),history(w["events"]) if mode=="full" else None) for w in batch]
        tok=inputs(qwen,turns)
        r=strengths(batch)
        if mode=="donor":
            r=r.reshape(-1,2,2).flip(1).reshape(-1,2)
        elif mode=="zero":
            r.zero_()
        with (attach(qwen,r,d,arm) if d is not None else ExitStack()):
            seq=qwen.model.generate(**tok,use_cache=True,max_new_tokens=48,do_sample=False,
                                    top_k=50,temperature=1.,top_p=1.)
        for text in qwen.tokenizer.batch_decode(seq[:,tok.input_ids.shape[1]:],skip_special_tokens=True):
            outputs.append(dict(text=text.strip(),route=label_sentence(text.strip())))
    return outputs


def contrast(rows,outputs,left,right):
    # Average the two fits within each case, and keep the two branches together.
    per_pair=[]
    by_fit=[]
    for seed in TRAIN:
        a=outputs[f"{seed}_{left}"]
        b=outputs[f"{seed}_{right}"]
        differences=[int(x["route"]==r["truth"])-int(y["route"]==r["truth"])
                     for x,y,r in zip(a,b,rows,strict=True)]
        by_fit.append(sum(differences)/len(rows))
        per_pair.append([(x+y)/2 for x,y in zip(differences[::2],differences[1::2])])
    paired=[(a+b)/2 for a,b in zip(*per_pair)]
    rng=random.Random(396)
    draws=sorted(sum(rng.choices(paired,k=len(paired)))/len(paired) for _ in range(10000))
    by_world_seed={s:sum(v for v,r in zip(paired,rows[::2]) if r["seed"]==s)/
                     sum(r["seed"]==s for r in rows[::2]) for s in TEST}
    return dict(delta=sum(paired)/len(paired),interval=[draws[249],draws[9749]],
                by_training_seed=by_fit,by_world_seed=by_world_seed,
                pair_delta_histogram=dict(Counter(paired)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    root=args.out or RUNS/("correspondence-"+uuid4().hex)
    root.mkdir(parents=True,exist_ok=False)
    dump(root/"protocol.json",dict(output_layers=LAYERS,wiring=WIRING,train=TRAIN,test=TEST,
         steps=STEPS,lr=0.004,batch=4,test_pairs_per_seed=24,readout_fit_steps=200,
         primary="paired accuracy matched minus crossed on original free prompt, trained separately",
         decision="95% paired bootstrap interval excludes 0, both fit seeds agree with the sign and >=3/4 world seeds agree. Apply the same rule on paraphrase for transfer.",
         controls="shared, full text, no hook, zero, donor; matched-trained directions crossed at inference and vice versa",
         scripts={p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name("steering_trial.py")]},
         shared_writer=digest(RUNS/"initial-01"/"interface.safetensors")))
    start=perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(14991)
    qwen=FrozenQwen()
    qwen.tokenizer.padding_side="left"
    reader=Readouts(qwen)
    cues=[f"T{i:03d}" for i in range(48)]
    reader.fit(cues)
    save_file(reader.heads.state_dict(),root/"read_heads.safetensors")
    before = [p.detach().clone() for p in reader.heads.parameters()]
    trained={s:train(qwen,reader,cues,s,root) for s in TRAIN}
    assert all(p.grad is None for p in qwen.model.parameters())
    assert all(p.grad is None for p in reader.heads.parameters())
    assert all(torch.equal(a,b) for a,b in zip(before,reader.heads.parameters()))
    test=[]
    identifiers=[f"N{i:04d}" for i in range(1000)]
    random.Random(15801).shuffle(identifiers)
    for seed in TEST:
        rng=random.Random(seed)
        for _ in range(24):
            group=reader.pair([identifiers.pop() for _ in range(3)],rng)
            for w in group:
                w["seed"]=seed
            test.extend(group)
    dump(root/"worlds.json",test)
    result={}
    for tag,prompt in (("primary",free_prompt),("paraphrase",paraphrase)):
        def evaluate(name,d,arm,mode="own",cases=test):
            preds=generate(qwen,cases,d,arm,prompt,mode)
            dump(root/f"{tag}_{name}.json",preds)
            return preds
        outputs={}
        bare=evaluate("no_hook",None,"shared")
        full=evaluate("full",None,"shared","full")
        checks={}
        for seed in TRAIN:
            ds=trained[seed]
            for arm in WIRING:
                name=f"{seed}_{arm}"
                outputs[name]=evaluate(name,ds[arm],arm)
                print(tag,name,metrics(test,outputs[name]),flush=True)
            for fit,wire in (("matched","crossed"),("crossed","matched")):
                name=f"{seed}_{fit}_as_{wire}"
                outputs[name]=evaluate(name,ds[fit],wire)
            # Diagnostic subset is fixed before seeing any replies: the first
            # two pairs per world seed. Run true reordered-input and zero passes.
            idx=[i for i in range(len(test)) if i%48 < 4]
            sub=[test[i] for i in idx]
            for arm in ("matched","crossed"):
                name=f"{seed}_{arm}"
                zero=evaluate(name+"_zero_check",ds[arm],arm,"zero",sub)
                donor=evaluate(name+"_donor_check",ds[arm],arm,"donor",sub)
                z=sum(v==bare[i] for i,v in zip(idx,zero))
                swap=sum(v==outputs[name][i^1] for i,v in zip(idx,donor))
                checks[name]=dict(n=len(idx),zero_matches=z,donor_matches=swap)
        result[tag]=dict(scores={k:metrics(test,v) for k,v in outputs.items()},
                         no_hook=metrics(test,bare),full=metrics(test,full),checks=checks,
                         contrasts={f"{a}-{b}":contrast(test,outputs,a,b) for a,b in [
                             ("matched","crossed"),("matched","shared"),("crossed","shared"),
                             ("matched","matched_as_crossed"),("crossed_as_matched","crossed")]})
        dump(root/f"{tag}_report.json",result[tag])
    result["timing"]=dict(seconds=perf_counter()-start,peak_alloc_gib=torch.cuda.max_memory_allocated()/1024**3,
                          gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
    dump(root/"result.json",result)
    for tag in ("primary","paraphrase"):
        print(tag,result[tag]["contrasts"]["matched-crossed"],result[tag]["checks"],flush=True)


if __name__=="__main__":
    main()
