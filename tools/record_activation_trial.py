"""Cold, query-independent layer-18 record activations with two delayed questions per episode."""
import argparse
from contextlib import nullcontext,contextmanager
from pathlib import Path
import random
import re
from time import perf_counter

from safetensors.torch import load_file,save_file
from memory_trial import digest,dump,read
from one_question_trial import init_model,metadata,paired_interval,torch

SEED=56219
LAYER=18
WIDTH=56
MARK="\n交接资料结束。"
TOKEN="<MEMTEXT>"
TASKS={
 "road":("可通行的支路叫什么？","约好碰头的亭子叫什么？",
         ["回单里写着，通路叫{a}，碰头的亭子叫{b}。","刚核过那个岔口，能走的是{a}。我们约在{b}见面。",
          "记清，{b}是碰头用的亭子，路要走{a}。"]),
 "stock":("展品放在哪个柜位？","经手交接的人叫什么？",
          ["盘点完成，柜位是{a}，经手人叫{b}。","这件东西由{b}办妥交接，存的是{a}。",
           "我在{a}找到了这件展品。交接人的名字核成了{b}。"]),
 "preference":("这位订户选定的版式名称是什么？","订户指定的收件昵称是什么？",
               ["订户亲自选了名为{a}的版式，收件昵称写成{b}。","本人刚确认，用{b}这个昵称收稿，版式今后选{a}。",
                "以后的版式我选{a}，请用{b}这个昵称给我发。"])}
PREFIXES=("青","银","栗","浅","砂","白","灰","碧","杏","松","淡","深")
CORES=("榆","枫","槐","棠","柳","桐","梅","樟","桦","兰","桃","荷")
ENDS={"road":("径","亭"),"stock":("柜","生"),"preference":("版","客")}
GEN=14


def encode(qwen,text):
    return qwen.tokenizer.encode(text,add_special_tokens=False)


def envelope(qwen,question):
    system="你会读到一份交接资料。随后根据资料回答具体问题，只写原文中的所问名称。资料不足就写未知。"
    turns=[dict(role="system",content=system),dict(role="user",content=TOKEN+MARK+"\n"+question)]
    rendered=qwen.tokenizer.apply_chat_template(turns,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    head,tail=rendered.split(TOKEN)
    assert tail.startswith(MARK)
    return encode(qwen,head),encode(qwen,tail[len(MARK):])


def blocks(qwen,body):
    fill=encode(qwen,"·");mark=encode(qwen,MARK);data=encode(qwen,body)
    assert len(fill)==1 and len(data)+len(mark)<=WIDTH
    return fill*(WIDTH-len(data)-len(mark))+data+mark


def material():
    rng=random.Random(SEED);cases=[]
    for domain,(_,_,forms) in TASKS.items():
        combos=[a+b for a in PREFIXES for b in CORES]
        rng.shuffle(combos)
        for pair in range(12):
            for member in range(2):
                a=combos.pop()+ENDS[domain][0];b=combos.pop()+ENDS[domain][1]
                cases.append(dict(id=f"{rng.getrandbits(60):015x}",domain=domain,values=[a,b],
                                  body=forms[pair%len(forms)].format(a=a,b=b)))
    return cases


@contextmanager
def patch(qwen,positions,memory,single):
    first=True
    def hook(_module,_args,h):
        nonlocal first
        if not first:return
        first=False
        out=h.clone()
        for i,pos in enumerate(positions):
            if single:
                out[i,pos+WIDTH-1]=memory[i,-1]
            else:
                out[i,pos:pos+WIDTH]=memory[i]
        return out
    handle=qwen.model.model.layers[LAYER-1].register_forward_hook(hook)
    try: yield
    finally: handle.remove()


@torch.inference_mode()
def answer(qwen,jobs,memory=None,single=False):
    outputs=[]
    for start in range(0,len(jobs),12):
        batch=jobs[start:start+12]
        seqs=[];positions=[]
        for j in batch:
            head,tail=envelope(qwen,j["question"])
            seqs.append(head+blocks(qwen,j.get("body",""))+tail)
            positions.append(len(head))
        n=max(map(len,seqs));card=[];mask=[]
        for i,ids in enumerate(seqs):
            pad=n-len(ids);positions[i]+=pad
            card.append([qwen.tokenizer.pad_token_id]*pad+ids)
            mask.append([0]*pad+[1]*len(ids))
        hook=nullcontext() if memory is None else patch(qwen,positions,memory[[j["mem"] for j in batch]].cuda(),single)
        with hook:
            arr=qwen.model.generate(input_ids=torch.tensor(card,device="cuda"),attention_mask=torch.tensor(mask,device="cuda"),
                use_cache=True,do_sample=False,max_new_tokens=GEN,temperature=1.,top_k=50,top_p=1.)
        outputs.extend(t.strip() for t in qwen.tokenizer.batch_decode(arr[:,n:],skip_special_tokens=True))
    return outputs


@torch.inference_mode()
def write(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),seed=SEED,layer=LAYER,width=WIDTH,
         design="Three domains, 12 pairs of independent episodes per domain, two distinct facts per episode, both values novel generated names. Greedy exact open answer; no answer choices. Same head and fixed 56-position record plus delimiter. No query in encoding pass: last delimiter vs all 56 residuals at layer 18; layer 19 onward can attend to the patch at recall. Same neutral symbols and slot count for every case. No learned weights. Independent process reads activations, public questions, arbitrary donor index only; no raw record, target names, original KV or text at recall.",
         controls="Same literal blank input, no intervention; same-record vs paired donor residuals for both widths; full-text source with identical tokenization, same blank padding before body. Native output single name. Query-specific answer indexing only in offline scoring. Donor should reproduce donor's corresponding value; mere loss of own answer is insufficient.",
         gates="Per domain and width: both fields recovered for >=18/24 episodes; donor's own two values recovered >=18/24; positive site-pair bootstrap lower bound vs blank, and full raw text >=18/24 episodes both. Count exact names after stripping terminal punctuation and quotes, record relaxed containment separately. 56 residuals are an activation cache with high storage cost; last-marker output is the actual compact bottleneck."))
    qwen=init_model();cases=material()
    head,_=envelope(qwen,"")
    reps=[]
    for start_i in range(0,len(cases),8):
        batch=cases[start_i:start_i+8]
        ids=torch.tensor([head+blocks(qwen,c["body"]) for c in batch],device="cuda")
        h=qwen.model.model(input_ids=ids,use_cache=False,output_hidden_states=True).hidden_states[LAYER]
        reps.append(h[:,len(head):].detach().cpu().contiguous())
    memory=torch.cat(reps)
    assert memory.shape==(len(cases),WIDTH,qwen.model.config.hidden_size) and memory.dtype==torch.bfloat16
    # Distinct files so the single-vector arm physically reads only one vector per episode.
    save_file({"record":memory},root/"span.safetensors")
    save_file({"record":memory[:,-1:,:].contiguous()},root/"single.safetensors")
    queries=[];full=[]
    for i,c in enumerate(cases):
        for field,q in enumerate(TASKS[c["domain"]][:2]):
            row=dict(id=c["id"],domain=c["domain"],field=field,question=q,mem=i,donor=i^1)
            queries.append(row);full.append(dict(row,body=c["body"]))
    dump(root/"scoring_records.json",cases);dump(root/"queries.json",queries)
    dump(root/"full_text.json",answer(qwen,full))
    dump(root/"write_runtime.json",dict(seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30,
        single_bytes=memory.shape[-1]*2,span_bytes=WIDTH*memory.shape[-1]*2))


def cold(root):
    if (root/"cold.json").exists():raise FileExistsError("Existing readback")
    start=perf_counter();qwen=init_model();queries=read(root/"queries.json")
    unique=list(dict.fromkeys(x["question"] for x in queries))
    empty=dict(zip(unique,answer(qwen,[dict(question=q) for q in unique]),strict=True))
    outputs={"blank":[empty[x["question"]] for x in queries]}
    swapped=[dict(j,mem=j["donor"]) for j in queries]
    for name in ("single","span"):
        memory=load_file(root/(name+".safetensors"))["record"]
        outputs[name]=answer(qwen,queries,memory,name=="single")
        outputs[name+"_donor"]=answer(qwen,swapped,memory,name=="single")
    dump(root/"cold.json",outputs)
    dump(root/"cold_runtime.json",dict(seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


def norm(raw):
    return raw.strip().strip("。.!！“”「」\"' ").strip()


def score(root):
    if (root/"result.json").exists():raise FileExistsError("Already scored")
    cases=read(root/"scoring_records.json");queries=read(root/"queries.json")
    outputs=read(root/"cold.json");outputs["full"]=read(root/"full_text.json")
    report={}
    for domain in TASKS:
        indices=[i for i,q in enumerate(queries) if q["domain"]==domain]
        stats={};flags={}
        for arm,arr in outputs.items():
            correct=[];contained=0;own=0
            for i in indices:
                q=queries[i];check=cases[q["donor"] if arm.endswith("_donor") else q["mem"]]["values"][q["field"]]
                raw=norm(arr[i]);correct.append(raw==check);contained+=check in raw
                own+=raw==cases[q["mem"]]["values"][q["field"]]
            pair=[a and b for a,b in zip(correct[::2],correct[1::2])]
            flags[arm]=pair
            stats[arm]=dict(exact=sum(correct),contains=contained,both=sum(pair),own_exact=own,n=len(correct))
        diffs={}
        for arm in ("single","span"):
            delta=[int(a)-int(b) for a,b in zip(flags[arm],flags["blank"])]
            diffs[arm]=paired_interval([(a+b)/2 for a,b in zip(delta[::2],delta[1::2])])
        report[domain]=dict(stats=stats,delta=diffs,passed={k:min(stats[k]["both"],stats[k+"_donor"]["both"],stats["full"]["both"])>=18 and diffs[k]["ci"][0]>0 for k in diffs})
    dump(root/"result.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("phase",choices=("write","cold","score"));p.add_argument("root",type=Path)
    a=p.parse_args();{"write":write,"cold":cold,"score":score}[a.phase](a.root)
