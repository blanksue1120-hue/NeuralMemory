"""Fresh-record comparison of earlier reinstatement and fixed-budget tail slots."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import random
from time import perf_counter

from safetensors.torch import load_file,save_file
from memory_trial import digest,dump,read
from one_question_trial import init_model,metadata,paired_interval,torch
from record_activation_trial import (ENDS,GEN,TASKS,WIDTH,answer,blocks,envelope,norm)

SEED=57193
FORMS={
 "road":["我跟你再对一遍：碰头亭的名字是{b}，可以走的支路叫{a}。","复查记录把通路记作{a}，会合的那座亭写的是{b}。","那条能过的小路就叫{a}。我们最后去{b}这个亭子碰头。"],
 "stock":["{b}在交班簿上签了字，这回把展品存到{a}。","请抄下库位{a}，再填上本次经手人的名字{b}。","实物找到了，就在{a}这个柜里，经手签收的是{b}。"],
 "preference":["收件昵称是{b}。订户自己选的长用版式有个名字，叫{a}。","本人定了，版式填{a}，收件时用的昵称填{b}。","订户把两栏都补齐了，收件昵称{b}，默认用的版式{a}。"]}
LAYERS=(6,18)
ARMS={"layer6_full":(6,WIDTH),"layer18_full":(18,WIDTH),"layer6_last16":(6,16),"layer18_last16":(18,16)}


def material():
    rng=random.Random(SEED);cases=[]
    for domain in TASKS:
        pieces=[x+y for x in "墨绯烟苍云霜澄浅晴雾" for y in "莲蕨栎芹藤菊荻芥柏芍"]
        rng.shuffle(pieces)
        for pair in range(12):
            for _ in range(2):
                a=pieces.pop()+ENDS[domain][0];b=pieces.pop()+ENDS[domain][1]
                cases.append(dict(id=f"{rng.getrandbits(60):015x}",domain=domain,values=[a,b],body=FORMS[domain][pair%3].format(a=a,b=b)))
    return cases


@torch.inference_mode()
def write(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),seed=SEED,arms=ARMS,
        design="New template triplets and new name stems. Same blank receiver, memory slot count, greedy exact names, full text, zero and donor controls as 38. No retraining, no future questions during write. Full factorial: patch at layer 6 or 18, either last 16 or all 56 positions. Cold worker loads physically separate BF16 files. Equal-budget layer comparison at each width. Last positions selected without reading facts or questions.",
        primary="Same target and donor gates as 38 for a usable configuration: >=18/24 episodes both answers correct, in each domain separately, full text >=18/24, and positive paired 95% lower bound vs blank. For layer effect report paired difference over 12 episode pairs (fixed wording) at matched width; if earlier helps in all three with positive lower bounds report consistent improvement at that width. Retain compression tradeoff."))
    qwen=init_model();cases=material();head,_=envelope(qwen,"")
    buffers={key:[] for key in ARMS}
    for start_i in range(0,len(cases),8):
        batch=cases[start_i:start_i+8]
        ids=torch.tensor([head+blocks(qwen,w["body"]) for w in batch],device="cuda")
        states=qwen.model.model(input_ids=ids,output_hidden_states=True,use_cache=False).hidden_states
        for name,(level,keep) in ARMS.items():
            buffers[name].append(states[level][:,-keep:,:].detach().cpu())
    for name,parts in buffers.items():
        save_file({"record":torch.cat(parts).contiguous()},root/(name+".safetensors"))
    jobs=[dict(id=c["id"],domain=c["domain"],field=f,question=q,mem=i,donor=i^1)
          for i,c in enumerate(cases) for f,q in enumerate(TASKS[c["domain"]][:2])]
    full=[dict(j,body=cases[j["mem"]]["body"]) for j in jobs]
    dump(root/"queries.json",jobs);dump(root/"scoring_records.json",cases)
    dump(root/"full_text.json",answer(qwen,full))
    dump(root/"write_runtime.json",dict(seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


@contextmanager
def reinstate(qwen,layer,positions,memory):
    first=True
    def hook(_module,_args,h):
        nonlocal first
        if not first:return
        first=False;out=h.clone()
        for i,end in enumerate(positions):
            out[i,end-memory.shape[1]:end]=memory[i]
        return out
    handle=qwen.model.model.layers[layer-1].register_forward_hook(hook)
    try: yield
    finally: handle.remove()


@torch.inference_mode()
def read_memory(qwen,jobs,level,memory):
    outputs=[]
    for start_i in range(0,len(jobs),12):
        batch=jobs[start_i:start_i+12]
        tokens=[];ends=[]
        for j in batch:
            head,tail=envelope(qwen,j["question"])
            tokens.append(head+blocks(qwen,"")+tail);ends.append(len(head)+WIDTH)
        n=max(map(len,tokens))
        ids=[];masks=[]
        for i,seq in enumerate(tokens):
            pad=n-len(seq);ends[i]+=pad
            ids.append([qwen.tokenizer.pad_token_id]*pad+seq);masks.append([0]*pad+[1]*len(seq))
        with reinstate(qwen,level,ends,memory[[j["mem"] for j in batch]].cuda()):
            out=qwen.model.generate(input_ids=torch.tensor(ids,device="cuda"),attention_mask=torch.tensor(masks,device="cuda"),
                use_cache=True,do_sample=False,max_new_tokens=GEN,temperature=1.,top_k=50,top_p=1.)
        outputs.extend(x.strip() for x in qwen.tokenizer.batch_decode(out[:,n:],skip_special_tokens=True))
    return outputs


def cold(root):
    if (root/"cold.json").exists():raise FileExistsError("Existing readback")
    start=perf_counter();qwen=init_model();jobs=read(root/"queries.json")
    bare=answer(qwen,jobs)
    result={"blank":bare}
    donor=[dict(j,mem=j["donor"]) for j in jobs]
    for arm,(level,keep) in ARMS.items():
        memory=load_file(root/(arm+".safetensors"))["record"]
        assert memory.shape[1]==keep
        result[arm]=read_memory(qwen,jobs,level,memory)
        result[arm+"_donor"]=read_memory(qwen,donor,level,memory)
    dump(root/"cold.json",result)
    dump(root/"cold_runtime.json",dict(seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


def paired_delta(a,b):
    v=[int(x)-int(y) for x,y in zip(a,b,strict=True)]
    return paired_interval([(x+y)/2 for x,y in zip(v[::2],v[1::2])])


def score(root):
    if (root/"result.json").exists():raise FileExistsError("Already scored")
    cases=read(root/"scoring_records.json");jobs=read(root/"queries.json")
    outputs=read(root/"cold.json");outputs["full"]=read(root/"full_text.json")
    results={}
    for domain in TASKS:
        stats={};episode={}
        for arm,arr in outputs.items():
            hits=[];donor_original=0
            for raw,j in zip(arr,jobs,strict=True):
                if j["domain"]!=domain:continue
                gold=cases[j["donor"] if arm.endswith("_donor") else j["mem"]]["values"][j["field"]]
                hits.append(norm(raw)==gold)
                donor_original+=int(norm(raw)==cases[j["mem"]]["values"][j["field"]])
            episode[arm]=[a and b for a,b in zip(hits[::2],hits[1::2])]
            stats[arm]=dict(both=sum(episode[arm]),exact=sum(hits),own_exact=donor_original)
        effects={size:paired_delta(episode["layer6_"+size],episode["layer18_"+size]) for size in ("full","last16")}
        passes={arm:min(stats[arm]["both"],stats[arm+"_donor"]["both"],stats["full"]["both"])>=18 and
                paired_delta(episode[arm],episode["blank"])["ci"][0]>0 for arm in ARMS}
        results[domain]=dict(stats=stats,effects=effects,passed=passes)
    dump(root/"result.json",results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("phase",choices=("write","cold","score"));p.add_argument("root",type=Path)
    a=p.parse_args();{"write":write,"cold":cold,"score":score}[a.phase](a.root)
