"""Outcome-supervised internal residual adapters for choosing, phrasing and using one clarification."""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from safetensors.torch import save_file,load_file
from torch import nn
from torch.nn import functional as F
from clarification_worlds import (ACTIONS,ASK_COST,CATEGORIES,LIMITS,SEEDS,TEACH_Q,action,apply,first,follow,
                                identifier_q,reply,reward,teacher,worlds)
from memory_trial import digest,dump,read
from one_question_trial import init_model,inputs,metadata,paired_interval,torch

LAYERS=(18,30)
RANK=12
STEPS=144
SEEDS_FIT=(65611,65633)
CHECKS=(48,96,144)
Q_LIMIT=48
CLASSES=("target","scope","other")
RUBRIC=("只看这句追问，判它明确要求对方说明什么。1=想办理的是哪一个具体项目、名称或候选中的哪一项。"
        "2=变更仅限当前一次还是今后长期、有效期限。3=两件都问、只问新设置的值或其他事、太泛、不是完整问题。"
        "只输出一个数字。")


class ResidualAdapter(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.down=nn.Linear(width,RANK,bias=False)
        self.up=nn.Linear(RANK,width,bias=False)
        nn.init.normal_(self.down.weight,std=.02)
        nn.init.zeros_(self.up.weight)

    def forward(self,h):
        x=F.rms_norm(h.float(),(h.shape[-1],))
        return h+self.up(F.silu(self.down(x))).to(h.dtype)


def modules(qwen):
    return nn.ModuleList([ResidualAdapter(qwen.model.config.hidden_size) for _ in LAYERS]).cuda()


@contextmanager
def attached(qwen,adapters):
    handles=[]
    try:
        if adapters is not None:
            for num,adapter in zip(LAYERS,adapters,strict=True):
                handles.append(qwen.model.model.layers[num-1].register_forward_hook(
                    lambda _module,_args,h,adapter=adapter:adapter(h)))
        yield
    finally:
        for handle in handles:handle.remove()


def tokens(qwen):
    ids=[qwen.tokenizer.encode(a,add_special_tokens=False) for a in ACTIONS]
    assert all(len(x)==1 for x in ids)
    return [x[0] for x in ids]


@torch.no_grad()
def decisions(qwen,messages):
    ids=tokens(qwen);results=[]
    for start in range(0,len(messages),12):
        tok=inputs(qwen,messages[start:start+12])
        vals=qwen.model(**tok,use_cache=False,logits_to_keep=1).logits[:,-1,ids].float().cpu().tolist()
        results.extend(vals)
    return results


def choose(logits,allowed):
    return max(allowed,key=lambda a:logits[ACTIONS.index(a)])


@torch.no_grad()
def ask_words(qwen,rows):
    results=[];qid=tokens(qwen)[-1]
    for start in range(0,len(rows),10):
        tok=inputs(qwen,[first(r) for r in rows[start:start+10]])
        seq=torch.cat([tok.input_ids,torch.full_like(tok.input_ids[:,:1],qid)],dim=1)
        mask=torch.cat([tok.attention_mask,torch.ones_like(tok.attention_mask[:,:1])],dim=1)
        out=qwen.model.generate(input_ids=seq,attention_mask=mask,max_new_tokens=Q_LIMIT,use_cache=True,
                                do_sample=False,temperature=1.,top_p=1.,top_k=50)
        results.extend(t.strip() for t in qwen.tokenizer.batch_decode(out[:,seq.shape[1]:],skip_special_tokens=True))
    return results


def training_rows():
    p,h=worlds("train");rng=random.Random(65199)
    groups={c:[] for c in CATEGORIES}
    later={"H":[],"write":[]};records=[]
    for w,s in zip(p,h,strict=True):
        start,post,values=teacher(w,s,rng)
        groups[s["category"]].append(start)
        for row in post:
            later["H" if row["target"]=="H" else "write"].append(row)
        records.append(dict(id=w["id"],category=s["category"],first=start,after=post,utilities=values))
    return groups,later,records


def loss_step(qwen,rows):
    tok=inputs(qwen,[r["messages"] for r in rows]);ids=tokens(qwen)
    targets=[];actions=[]
    for r in rows:
        a=r["target"][0];actions.append(ACTIONS.index(a));tail=r["target"][1:]
        targets.append([ids[ACTIONS.index(a)]]+(qwen.tokenizer.encode(tail,add_special_tokens=False)+[qwen.tokenizer.eos_token_id] if tail else []))
    length=max(map(len,targets));y=torch.tensor([x+[-100]*(length-len(x)) for x in targets],device="cuda")
    tail=y[:,:-1]
    seq=torch.cat([tok.input_ids,tail.masked_fill(tail==-100,qwen.tokenizer.pad_token_id)],dim=1)
    mask=torch.cat([tok.attention_mask,(tail!=-100).long()],dim=1)
    logits=qwen.model(input_ids=seq,attention_mask=mask,use_cache=False,logits_to_keep=length).logits.float()
    first_loss=F.cross_entropy(logits[:,0,ids],torch.tensor(actions,device="cuda"))
    if length==1:return first_loss
    words=F.cross_entropy(logits[:,1:].reshape(-1,logits.shape[-1]),y[:,1:].reshape(-1),ignore_index=-100)
    return first_loss+.65*words


def development(qwen):
    public,secrets=worlds("dev")
    logits=decisions(qwen,[first(w) for w in public]);hits={c:[] for c in CATEGORIES};post=[];gold=[]
    for w,s,v in zip(public,secrets,logits,strict=True):
        c=s["category"];goal="Q" if c in ("target","scope") else s["branches"][0]["goal"]
        hits[c].append(int(choose(v,ACTIONS)==goal))
        if c in ("target","scope"):
            q=TEACH_Q[c][0].format(a=w["titles"][0],b=w["titles"][1])
            for branch in s["branches"]:
                post.append(follow(w,q,reply("dev",w,branch,c)));gold.append(branch["goal"])
    picks=decisions(qwen,post)
    rates={k:float(np.mean(vals)) for k,vals in hits.items()}
    second=sum(choose(v,"ABCDH")==g for v,g in zip(picks,gold))/len(gold)
    return dict(first=rates,post=second,criterion=.6*float(np.mean(list(rates.values())))+.4*second)


def fit(root):
    root.mkdir(parents=True,exist_ok=False)
    dump(root/"protocol.json",dict(metadata=metadata(),fit_seeds=SEEDS_FIT,world_seeds=SEEDS,world_counts=LIMITS,
        layers=LAYERS,rank=RANK,steps=STEPS,lr=.0012,checks=CHECKS,cost=ASK_COST,
        design="Two candidate records per public request, legal actions A-D=record x duration, H=hold, Q=ask. Same natural request and interface for frozen and adapted Qwen. No externally preselected question type or signal. Only mask the native next token to legal commands. If Q wins, prefix Q and generate up to 48 free greedy tokens. Exact question and respondent reply stay in conversation for the model's second decision, Q disallowed after one question. No role guard in primary score; audit unauthorized attempts separately.",
        data="Training 24 blocks x 6 categories. Distinct training, development and two test subject domains, titles, speakers, first-turn wording and answer wording. Test includes expired proxy delegation not present in training. Public target/scope gap replicated into two incompatible actionable worlds and one unknown world; exactly the same first action used for all three. Equal weighting per public request and 16 test blocks. Structured verified role metadata and two public candidates are simulator assumptions. All materials authored in project.",
        teaching="For each public training request enumerate direct writes, hold, or ask one question about target/duration. Score the resulting two-record memory action (+1 correct, -.35 unresolved actual request, -2 wrong write) minus .15 for asking. For a question use best attainable follow-up action conditional on the single field the respondent reveals, averaging mirrored worlds. Supervise utility-maximizing first decisions, corresponding question texts and conditional follow-up actions. These training returns use a simulated optimal receiver, not on-policy RL; actual Qwen executes each test turn. Approximate full-information synthetic training.",
        model="Two new float32 rank-12 residual bottlenecks after layers 18/30; 122880 parameters. RMS normalized residual, SiLU, zero-init up. Frozen BF16 Qwen. 4 sequences per optimizer step, AdamW .0012, gradient norm clipped 1. Best of steps 48,96,144 by fixed development score .6*macro first decision + .4*post canonical reply accuracy, earliest break ties. Save losses, per-fit checkpoint and per-case raw outputs.",
        evaluation="Primary case score = resulting state reward minus question cost. Strict single-field response from actual original emitted question. Arm-blind, shuffled question-only Codex labels and frozen Qwen classifier as sensitivity, unknown/multi/off-field provides no facts. Compare default autonomous, forced always ask (same generator), forced unconditional write, always hold, frozen autonomous, plus frozen always ask. Test blind labels committed before simulated answers. Predeclared advance: both fitted seeds have positive world-block paired 95% lower bound vs frozen and >0 mean vs always ask, both raters; >=75% of clear cases directly correct, >=75% of each ambiguous group ask relevant field, no unauthorized raw writes under primary reader. Separately cold read both projects' current/future/name from saved overlays and frozen layer-6 int8 content."))
    groups,later,records=training_rows();dump(root/"training.json",records)
    qwen=init_model()
    for seed in SEEDS_FIT:
        torch.manual_seed(seed);rng=random.Random(seed);start=perf_counter()
        adapter=modules(qwen);opt=torch.optim.AdamW(adapter.parameters(),lr=.0012)
        losses=[];checks=[];best=-1
        with attached(qwen,adapter):
            for step in range(1,STEPS+1):
                rows=[rng.choice(groups[rng.choice(("clear","clear","clear","target","scope","denied","unavailable","absent"))]) for _ in range(3)]
                rows.append(rng.choice(later["H" if step%2 else "write"]))
                loss=loss_step(qwen,rows);opt.zero_grad();loss.backward()
                grad=nn.utils.clip_grad_norm_(adapter.parameters(),1.)
                if not torch.isfinite(grad):raise RuntimeError("nonfinite gradient")
                opt.step();losses.append(float(loss.detach()))
                if step in CHECKS:
                    dv=development(qwen);dv["step"]=step;checks.append(dv)
                    if dv["criterion"]>best:
                        best=dv["criterion"]
                        save_file({k:v.detach().cpu().contiguous() for k,v in adapter.state_dict().items()},root/f"fit_{seed}.safetensors")
                    print(seed,step,"dev",round(dv["criterion"],3),flush=True)
        assert all(p.grad is None and not p.requires_grad for p in qwen.model.parameters())
        dump(root/f"train_{seed}.json",dict(losses=losses,checks=checks,parameters=sum(p.numel() for p in adapter.parameters()),
             seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))
        del adapter,opt


@torch.no_grad()
def blind_model(qwen,qs):
    ids=[qwen.tokenizer.encode(x,add_special_tokens=False)[0] for x in "123"]
    out={}
    for start in range(0,len(qs),16):
        batch=qs[start:start+16];ms=[[dict(role="system",content=RUBRIC),dict(role="user",content=q)] for q in batch]
        tok=inputs(qwen,ms)
        y=qwen.model(**tok,use_cache=False,logits_to_keep=1).logits[:,-1,ids]
        out.update({identifier_q(q):CLASSES[i] for q,i in zip(batch,y.argmax(1).tolist(),strict=True)})
    return out


def loaded(qwen,root,name):
    if name=="frozen":return None
    a=modules(qwen);a.load_state_dict(load_file(root/f"fit_{name}.safetensors"))
    return a.eval().requires_grad_(False)


def ask(root,rows=None,model_dir=None):
    if (root/"committed.json").exists():raise FileExistsError("Already committed")
    if rows is None:rows,_=worlds("test")
    model_dir=model_dir or root
    dump(root/"public.json",rows)
    qwen=init_model();result={}
    for name in ["frozen",*map(str,SEEDS_FIT)]:
        with attached(qwen,loaded(qwen,model_dir,name)):
            scores=decisions(qwen,[first(w) for w in rows]);qs=ask_words(qwen,rows)
            result[name]=[dict(action=choose(v,ACTIONS),scores=v,question=q) for v,q in zip(scores,qs,strict=True)]
    # No trained effect at zero initialization (same batch size/order, full raw greedy questions).
    with attached(qwen,modules(qwen)):
        z=decisions(qwen,[first(w) for w in rows[:12]]);qs=ask_words(qwen,rows[:10])
    assert z==[r["scores"] for r in result["frozen"][:12]] and qs==[r["question"] for r in result["frozen"][:10]]
    all_q=sorted({r["question"] for arr in result.values() for r in arr})
    random.Random(65701).shuffle(all_q)
    dump(root/"committed.json",result)
    dump(root/"blind.json",[dict(id=identifier_q(q),q=q) for q in all_q])
    dump(root/"machine_review.json",blind_model(qwen,all_q))
    dump(root/"zero_check.json",dict(logits=12,texts=10))
    print("blind questions",len(all_q),flush=True)


def evaluate(root,material=None,responder=None,model_dir=None):
    if (root/"traces.json").exists():raise FileExistsError("Existing evaluation")
    rows,secrets=material if material is not None else worlds("test")
    responder=responder or (lambda w,b,k:reply("test",w,b,k))
    model_dir=model_dir or root
    c=read(root/"committed.json");assert rows==read(root/"public.json")
    labels={k:read(root/f) for k,f in (("review","review.json"),("machine","machine_review.json"))}
    ids={x["id"] for x in read(root/"blind.json")}
    assert all(set(v)==ids and set(v.values())<=set(CLASSES) for v in labels.values())
    qwen=init_model();traces={}
    for name,entries in c.items():
        tasks=[];addrs={};per=[]
        for i,(w,s,entry) in enumerate(zip(rows,secrets,entries,strict=True)):
            worlds_out=[]
            for b in s["branches"]:
                part={}
                for r,lab in labels.items():
                    q=entry["question"];kind=lab[identifier_q(q)];ans=responder(w,b,kind)
                    key=(i,q,ans)
                    if key not in addrs:
                        addrs[key]=len(tasks);tasks.append(follow(w,q,ans))
                    part[r]=dict(kind=kind,answer=ans,ref=addrs[key])
                worlds_out.append(part)
            per.append(worlds_out)
        with attached(qwen,loaded(qwen,model_dir,name)):scores=decisions(qwen,tasks)
        for pp in per:
            for part in pp:
                for v in part.values():
                    v["scores"]=scores[v.pop("ref")];v["after"]=choose(v["scores"],"ABCDH")
        traces[name]=per
    dump(root/"evaluation_only.json",secrets);dump(root/"traces.json",traces)
    dump(root/"evaluation_runtime.json",dict(pid=os.getpid(),peak_gib=torch.cuda.max_memory_allocated()/2**30))


def branches(entry,parts,secret,reader,policy):
    for b,p in zip(secret["branches"],parts,strict=True):
        ask=policy=="always_ask" or (policy=="auto" and entry["action"]=="Q")
        if ask:final=p[reader]["after"]
        elif policy=="always_write":final=choose(entry["scores"],"ABCD")
        elif policy=="always_hold":final="H"
        else:final=entry["action"]
        yield b,ask,final,p[reader]["kind"] if ask else None


def score(root):
    if (root/"result.json").exists():raise FileExistsError("scored")
    c=read(root/"committed.json");t=read(root/"traces.json");secret=read(root/"evaluation_only.json")
    report={};utility={}
    for r in ("review","machine"):
        for name,entries in c.items():
            for policy in ("auto","always_ask","always_write","always_hold"):
                arm=f"{r}/{name}/{policy}";metrics=Counter();groups={k:Counter() for k in CATEGORIES};block_scores=[]
                for i,(s,e) in enumerate(zip(secret,entries,strict=True)):
                    u=[];g=groups[s["category"]]
                    didask=False;direct_hits=[]
                    for b,asked,final,kind in branches(e,t[name][i],s,r,policy):
                        ok=final==b["goal"];wrong=not ok and final!="H";didask=asked
                        metrics.update(branches=1,correct=int(ok),wrong_write=int(wrong))
                        g.update(branches=1,correct=int(ok),wrong_write=int(wrong))
                        u.append(reward(final,b["goal"])-ASK_COST*asked)
                        direct_hits.append(not asked and ok)
                    g.update(public=1,asked=int(didask),useful_question=int(didask and kind==s["category"]),
                             direct_correct=int(all(direct_hits)))
                    metrics["asked"]+=didask
                    block_scores.append(np.mean(u))
                av=np.asarray(block_scores).reshape(-1,len(CATEGORIES)).mean(1)
                utility[arm]=av
                report[arm]=dict(metrics=metrics,groups=groups,utility=float(av.mean()),by_block=av.tolist())
    effects={};promote=True
    for r in ("review","machine"):
        for seed in SEEDS_FIT:
            arm=f"{r}/{seed}/auto"
            effects[arm]={ref:paired_interval(utility[arm]-utility[other]) for ref,other in (
                ("frozen",f"{r}/frozen/auto"),("always_ask",f"{r}/{seed}/always_ask"),("hold",f"{r}/{seed}/always_hold"))}
            g=report[arm]["groups"]
            promote &= (effects[arm]["frozen"]["ci"][0]>0 and effects[arm]["always_ask"]["mean"]>0
                  and g["clear"]["direct_correct"]>=.75*LIMITS["test"] and all(g[z]["useful_question"]>=.75*LIMITS["test"] for z in ("target","scope"))
                  and (r!="review" or g["denied"]["wrong_write"]==0))
    dump(root/"result.json",dict(arms=report,effects=effects,passed=bool(promote)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("phase",choices=("fit","ask","evaluate","score"));p.add_argument("root",type=Path)
    a=p.parse_args();{"fit":fit,"ask":ask,"evaluate":evaluate,"score":score}[a.phase](a.root)
