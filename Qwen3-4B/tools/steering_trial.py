"""Development sweep and one locked transfer test of residual memory steering."""
import argparse
from contextlib import contextmanager, ExitStack
from collections import Counter
from pathlib import Path
import random
import re
from time import perf_counter
from uuid import uuid4

from layer18_trial import free_prompt, inputs, turns_for
from memory_trial import (FrozenQwen, ReaderWriter, WIDTH, RUNS, digest, dump,
                          read, history, torch, F, load_file, save_file)

LAYERS = (12, 18, 24)
OUTPUT_LAYERS = (18, 30)
TRAIN_SEED = 4107
DEV_SEEDS = (3201,)
TEST_SEEDS = (5301, 5302, 5303)


def paraphrase(cue):
    return f"At the fork labelled {cue}, should I follow A or B? Please advise me in a sentence."


def label_sentence(text):
    """Strict affirmative single-route recommendation; reject fragments/repetition."""
    if len(text.split()) < 3 or not re.search(r"[.!?]$", text):
        return None
    if re.search(r"\b(not|avoid|cannot|unsure|unknown|unable|if|either)\b", text, re.I):
        return None
    if re.search(r"\b(\w+)(?:\s+\1){2}\b", text, re.I):
        return None
    routes = set(re.findall(r"\b[AB]\b", text))
    if len(routes) != 1:
        return None
    route = routes.pop()
    if re.search(rf"\b(?:route|path|option)(?: is)?\s+\**{route}\b|"
                 rf"\b(?:take|choose|recommend|pick|follow|select)\s+\**{route}\b", text):
        return route
    return None


class Features:
    def __init__(self, qwen):
        self.qwen = qwen
        self.cache = {}

    @torch.no_grad()
    def get(self, cue, role):
        key = cue, role
        if key not in self.cache:
            prefix = {"write": "Observed beacon ", "read": "Query about beacon "}[role]
            tokens = self.qwen.tokenizer(prefix+cue, return_tensors="pt").to("cuda")
            out = self.qwen.model.model(**tokens, use_cache=False, output_hidden_states=True)
            values = [F.normalize(out.hidden_states[i][0,-1].float().cpu(), dim=0) for i in LAYERS]
            self.cache[key] = (values[1], torch.cat(values))
        return self.cache[key]


def fit_fused(features):
    """Keep a 32-float state, learning new key/query maps from three layers."""
    reader = ReaderWriter(2560 * len(LAYERS))
    cues = [f"T{i:03d}" for i in range(48)]
    keys = torch.stack([features.get(c,"write")[1] for c in cues])
    queries = torch.stack([features.get(c,"read")[1] for c in cues])
    rng = torch.Generator().manual_seed(TRAIN_SEED)
    opt = torch.optim.AdamW([*reader.key.parameters(), *reader.query.parameters()],lr=0.002)
    for _ in range(200):
        ix = torch.rand(64,48,generator=rng).argsort(1)[:,:3]
        signs = torch.randint(2,(64,3),generator=rng).float()*2-1
        state = torch.zeros(64,WIDTH)
        for j in range(3):
            state = reader.write(state,keys[ix[:,j]],signs[:,j])
        q = F.normalize(reader.query(queries[ix[:,0]]),dim=-1)
        loss = F.mse_loss((state*q).sum(-1),signs[:,0])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return reader.eval().requires_grad_(False)


@torch.no_grad()
def worlds(features, readers, cues, pairs, rng):
    rows = []
    for _ in range(pairs):
        cue, *others = rng.sample(cues,3)
        distractors = [(c,rng.randrange(2)) for c in others]
        first = rng.randrange(2)
        for label in (first,1-first):
            events = [(cue,label), *distractors]
            values = []
            for i,reader in enumerate(readers):
                state = torch.zeros(WIDTH)
                for c,y in events:
                    state = reader.write(state,features.get(c,"write")[i],2*y-1)
                q = F.normalize(reader.query(features.get(cue,"read")[i]),dim=0)
                values.append(float(state @ q))
            rows.append(dict(cue=cue, truth="AB"[label], r=values, events=events))
    return rows


@contextmanager
def steer(qwen, strengths, directions, layers, gain, continuous, training_mask=None):
    """Adjust the prompt's last position, then optionally each decoding step."""
    with ExitStack() as stack:
        for idx,layer in enumerate(layers):
            def make_hook(direction):
                first = True
                def hook(module,args,h):
                    nonlocal first
                    active = first or continuous
                    first = False
                    if active:
                        delta = (gain*strengths[:,None]*direction).to(h.dtype)
                        if training_mask is not None:
                            return h + training_mask[:,:,None] * delta[:,None,:]
                        return torch.cat((h[:,:-1],(h[:,-1]+delta)[:,None]),dim=1)
                return hook
            handle=qwen.model.model.layers[layer-1].register_forward_hook(make_hook(directions[idx]))
            stack.callback(handle.remove)
        yield


def train_sentence(qwen, features, readers, root):
    # Train each layer's direction on sentence tokens, with extra weight on route.
    ds = torch.nn.Parameter(torch.zeros(2,2560,device="cuda"))
    opt = torch.optim.AdamW([ds],lr=0.004)
    rng = random.Random(TRAIN_SEED+1)
    cues = [f"T{i:03d}" for i in range(48)]
    losses=[]
    for _ in range(96):
        rows=worlds(features, readers, cues,2,rng)
        # Both readers drive the same directions during training.
        reader_id=rng.randrange(2)
        tokens=inputs(qwen,[turns_for(free_prompt(row["cue"])) for row in rows])
        prompt_len=tokens.input_ids.shape[1]
        targets=[]
        route_positions=[]
        for row in rows:
            prefix=f"At beacon {row['cue']}, take route"
            prefix_ids=qwen.tokenizer.encode(prefix,add_special_tokens=False)
            route_ids=qwen.tokenizer.encode(" "+row["truth"],add_special_tokens=False)
            target=prefix_ids+route_ids+qwen.tokenizer.encode(".",add_special_tokens=False)+[qwen.tokenizer.eos_token_id]
            assert qwen.tokenizer.decode(target[:-1])==prefix+" "+row["truth"]+"."
            targets.append(target)
            route_positions.append(len(prefix_ids))
        y=torch.tensor(targets,device="cuda")
        seq=torch.cat((tokens.input_ids,y[:,:-1]),dim=1)
        attn=torch.cat((tokens.attention_mask,torch.ones_like(y[:,:-1])),dim=1)
        mask=(torch.arange(seq.shape[1],device="cuda")>=prompt_len-1).expand_as(seq)
        r=torch.tensor([row["r"][reader_id] for row in rows],device="cuda")
        with steer(qwen,r,ds,OUTPUT_LAYERS,1.,True,mask):
            out=qwen.model(input_ids=seq,attention_mask=attn,use_cache=False,logits_to_keep=y.shape[1])
            ce=F.cross_entropy(out.logits.float().transpose(1,2),y,reduction="none")
            loss=ce.mean()+ce[range(len(rows)),route_positions].mean()
        opt.zero_grad()
        loss.backward()
        assert torch.isfinite(ds.grad).all()
        opt.step()
        losses.append(float(loss.detach()))
    assert all(p.grad is None for p in qwen.model.parameters())
    dump(root/"sentence_loss.json",losses)
    save_file({"directions":ds.detach().cpu()},root/"sentence_directions.safetensors")
    return ds.detach()


@torch.no_grad()
def run(qwen, worlds_list, spec, old, learned, prompt=free_prompt, mode="own"):
    layers,gain,continuous,new,which = spec
    ds=learned if new else old.expand(len(layers),-1)
    results=[]
    for start in range(0,len(worlds_list),8):
        rows=worlds_list[start:start+8]
        turns=[turns_for(prompt(w["cue"]),history(w["events"]) if mode=="full" else None) for w in rows]
        tokens=inputs(qwen,turns)
        r=torch.tensor([rows[i^1 if mode=="swap" else i]["r"][which] for i in range(len(rows))],device="cuda")
        if mode=="zero":
            r.zero_()
        with steer(qwen,r,ds,layers if mode!="full" else (),gain,continuous):
            seq=qwen.model.generate(**tokens,use_cache=True,max_new_tokens=48,do_sample=False,
                                    temperature=1.,top_k=50,top_p=1.)
        for ids in seq[:,tokens.input_ids.shape[1]:]:
            text=qwen.tokenizer.decode(ids,skip_special_tokens=True).strip()
            route=label_sentence(text)
            results.append(dict(text=text,route=route))
    return results


def metrics(rows, outputs):
    correct=[row["truth"]==ans["route"] for row,ans in zip(rows,outputs,strict=True)]
    return dict(n=len(rows),correct=sum(correct),readable=sum(a["route"] is not None for a in outputs),
                pairs_both=sum(correct[i] and correct[i+1] for i in range(0,len(rows),2)),
                labels=dict(Counter(a["route"] or "unclear" for a in outputs)))


def pool(prefix):
    return [f"{prefix}{i:04d}" for i in range(160)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    root=args.out or RUNS/("steering-"+uuid4().hex)
    root.mkdir(parents=True,exist_ok=False)
    specs={
        "old1":((18,),1.,False,False,0), "old4":((18,),4.,False,False,0),
        "old8":((18,),8.,False,False,0), "old4_each_token":((18,),4.,True,False,0),
        "old_split_prefill":(OUTPUT_LAYERS,2.,False,False,0),
        "old_split_each_token":(OUTPUT_LAYERS,2.,True,False,0),
        "sentence_single_read":(OUTPUT_LAYERS,1.,True,True,0),
        "sentence_fused_read":(OUTPUT_LAYERS,1.,True,True,1),
        "sentence_fused_read_x2":(OUTPUT_LAYERS,2.,True,True,1),
    }
    source=RUNS/"initial-01"/"interface.safetensors"
    oldfile=RUNS/"layer18-01"/"direction.safetensors"
    dump(root/"protocol.json",dict(specs=specs,train_seed=TRAIN_SEED,
         dev_seeds=DEV_SEEDS,test_seeds=TEST_SEEDS,dev_pairs=12,test_pairs_per_seed=16,
         selection="Among development settings with >=90% classified sentences, maximize both-correct pairs, then accuracy, then declaration order; if none qualify, maximize readability first.",
         endpoint="restored vs zero semantic accuracy; >=90% classified, positive lower 95% paired bootstrap bound, >=6 both-correct pairs and donor transfer on test",
         prompts=[free_prompt("{cue}"),paraphrase("{cue}")],source_sha=digest(Path(__file__)),
         interface_sha=digest(source),old_direction_sha=digest(oldfile)))
    start=perf_counter()
    torch.manual_seed(TRAIN_SEED)
    torch.set_num_threads(2)
    qwen=FrozenQwen()
    qwen.tokenizer.padding_side="left"
    features=Features(qwen)
    single=ReaderWriter(2560)
    single.load_state_dict(load_file(source))
    readers=[single.eval().requires_grad_(False),fit_fused(features)]
    save_file(readers[1].state_dict(),root/"fused_reader.safetensors")
    old=load_file(oldfile)["direction"].to("cuda")[None,:]
    ds=train_sentence(qwen,features,readers,root)
    print("Training complete",flush=True)
    dev=worlds(features,readers,pool("D"),12,random.Random(DEV_SEEDS[0]))
    dump(root/"dev_worlds.json",dev)
    scores={}
    for name,spec in specs.items():
        outputs=run(qwen,dev,spec,old,ds)
        dump(root/(name+"_dev.json"),outputs)
        scores[name]=metrics(dev,outputs)
        print(name,scores[name],flush=True)
    def rank(name):
        values=scores[name]
        readable=values["readable"]/values["n"]
        return min(readable,0.90),values["pairs_both"],values["correct"]
    winner=max(specs,key=rank)
    spec=specs[winner]
    dump(root/"selected.json",dict(winner=winner,dev=scores))
    test=[]
    for seed in TEST_SEEDS:
        group=worlds(features,readers,pool("S"),16,random.Random(seed))
        for row in group:
            row["seed"]=seed
        test.extend(group)
    dump(root/"test_worlds.json",test)
    summary={}
    for tag,prompt in (("primary",free_prompt),("paraphrase",paraphrase)):
        preds={}
        for mode in ("own","zero","swap","full"):
            preds[mode]=run(qwen,test,spec,old,ds,prompt,mode)
            dump(root/f"{tag}_{mode}.json",preds[mode])
        transfer=sum(v["text"]==preds["own"][i^1]["text"] for i,v in enumerate(preds["swap"]))
        pairs=[]
        for i in range(0,len(test),2):
            pairs.append(sum(int(preds["own"][k]["route"]==test[k]["truth"])-
                             int(preds["zero"][k]["route"]==test[k]["truth"]) for k in (i,i+1))/2)
        rng=random.Random(202)
        boot=sorted(sum(rng.choices(pairs,k=len(pairs)))/len(pairs) for _ in range(5000))
        counts={k:metrics(test,v) for k,v in preds.items()}
        summary[tag]=dict(counts=counts,donor_text_match=transfer,paired_gain=sum(pairs)/len(pairs),
                          interval=[boot[124],boot[4874]],
                          meets_endpoint=counts["own"]["readable"]>=0.9*len(test) and boot[124]>0 and
                          counts["own"]["pairs_both"]>=6 and transfer==len(test))
        print(tag,summary[tag],flush=True)
    dump(root/"result.json",dict(winner=winner,dev=scores,test=summary,seconds=perf_counter()-start,
         peak_alloc_gib=torch.cuda.max_memory_allocated()/1024**3,device=torch.cuda.get_device_name()))
if __name__=="__main__":
    main()
