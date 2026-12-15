"""Offline 1.7B-15. Three independently selected components, one blind reader."""
import sys
sys.dont_write_bytecode=True
import argparse, json, os, random, re, subprocess, time, unicodedata
from collections import Counter, defaultdict, OrderedDict
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
sys.path.insert(0,str(Path.cwd()/"tools"))
import router_open_13 as R13
import router_hardening_09b as H
import multislot_route_a1_09 as A
from multislot_route_a1_09 import (W,T,R,S,U,B,V,L,require,LEARN,ORACLE,MODES,NEW,HOT_BANK,
    digest,mounted,lora,signals,grouped,route_turns,plans,writer_traces,encode,public,FLAT,DEFAULT,DUAL)
from router_hardening_09b import SlotRouter,router_question_core,resolve

import gc
import note_open_14 as M14
import clarify_loop_10 as C10
from clarify_loop_10 import AMB,MISS,clarify_prompt,CLARIFY_SYS,encode_states_list,ans_of
D=A.D
PHASES=("prepare","train-components","write","interact","cold-eval","score")
TEN=T.RUNS/"1.7B-10-full"
FOURTEEN=T.RUNS/"1.7B-14-full"
THIRTEEN=M14.THIRTEEN
SEALS=M14.SEALS+["SEALED_10_MATCH","SEALED_14_MATCH"]
P10={
"protocol.json":"8d493af6bbe2db1d7af157dbfe6ba68925cea9b38f6c978bee7c794d7b994339",
"cold_input/clarify.safetensors":"85e15f8cd06b470e68974619e156344185888eef325b27e8ffb99f3a4710e4c7",
"case_scores.json":"c952e7d4580153648dfe53b9a97b03e807fc683a2a4309f0f1ea6d7e6a10a6d8",
"private/cases.json":"05b71f8de14b2a38723bd04965f6f48b58e2dc98aff550dd59de9b41c467c602",
"private/tickets.json":"c6ce24c315fa891d98f6f25b44ee2f6e377b22728abc7c2b939a2cac87d1b899",
"score.manifest.json":"0f5077eacdab4b109d4fe26638997ac8f6ccbc16112030c0b18ee98395c48233"}
P14={
"protocol.json":"9be8bea21a1be95fae6c98bf2820fa77dba097f43e3ef880ba0432241829ae78",
"cold_input/writer.safetensors":"c6ff89feab55f6df07af39af256c4050cf6eee5228121e9381589e230b457046",
"case_scores.json":"2cebe5f7c8b0c0ead60c66a04aa6c04ad5645e9b6277e1c372d3600b0fdf9fc2",
"score.manifest.json":"bafee13236cec015be6b435cf1acab5cc8947b0d2ec7ec5afd51108b118f08cc"}
BOOT=dict(draws=10000,legacy=171509,router=171511,cn=171513,interaction=171515)
ALLOC=M14.ALLOC.copy()
del ALLOC["open_mrc_roll"]
ALLOC.update(patch=2,ban_avoid_v61=1)
v51=M14.v51
storage=M14.storage
def router(root,c):return lora(root,"router")
def start_router(root,c):return lora(root,"v3") if c["tiny"] else lora(THIRTEEN,"router")
def clarify_path(root,c):return start_router(root,c) if c["tiny"] else lora(TEN,"clarify")

def scripts():
    f=Path(__file__).resolve()
    return M14.scripts()|{p.name:R.digest(p) for p in (f,f.with_name("audit_"+f.name),Path(C10.__file__))}

def pins(cold=False):
    assets=M14.pins(cold)
    for path,phases,lock in [(TEN,C10.PHASES,P10),(FOURTEEN,M14.PHASES,P14),(THIRTEEN,R13.PHASES,M14.P13)]:
        prev={}
        seen={}
        for phase in phases:
            f=path/(phase+".manifest.json")
            m=R.read(f)
            require(m["phase"]==phase and m["previous"]==prev and not seen.keys()&m["files"].keys(),"chain "+str(f))
            seen.update(m["files"])
            prev[phase]=R.digest(f)
        require(prev["score"]==lock["score.manifest.json"] and all(seen[k]==v for k,v in lock.items() if not k.endswith(".manifest.json")),"anchor")
        R.verify(path,{k:v for k,v in seen.items() if (k in lock or k.startswith("private/") or k in ("cn_pred.json","cold_input/c_open.json","cold_input/public_cases.json","cold_input/open_stress.json")) and (not cold or k.startswith("cold_input/") or k=="protocol.json")})
        assets[path.name]=lock
    return assets

def config(tiny):
    return M14.config(tiny)|dict(seed=171502,steps=2 if tiny else 900,warmup=90,eval_every=1 if tiny else 300,
        router_steps=2 if tiny else 300,router_lr=8e-5,ask_cap=16 if tiny else 48,epochs=2 if tiny else 12)

def rc(c):
    return c|dict(seed=171501,steps=c["router_steps"],warmup=30,lr=c["router_lr"],eval_every=1 if c["tiny"] else 100)

INTRO_META_TR=("以下两条都是同一个{n}，只是{s}和{y}各自分开登记。","接下来这两条都指向{n}，不过{s}与{y}互不干涉。","下面两笔记录同属{n}名下，但{s}和{y}各自单独留档。","后文两条全讲{n}，只是按{s}、{y}两边分头记账。","马上要报的两项都关乎{n}，{s}和{y}各有各的规矩。","后面两段都围绕{n}，分别对应{s}与{y}两种情形。","待会记的两条同为{n}，只是在{s}和{y}两边不能混为一谈。","紧接着的两份说明都涉及{n}，按{s}跟{y}独立存放即可。","下文两条虽是同一位{n}，但{s}和{y}的约定彼此独立。","前面先交代一句，后面两条都是{n}，只是分属{s}与{y}。")
INTRO_META_DV=("以下两段全都是同一位{n}，只是{s}与{y}各自独立存档。","后面两条同指{n}，不过{s}和{y}的安排要分开记录。","先说明一下，接下来两条都是{n}，分属{s}和{y}两处。")
G15_NAMES=("濮暄 蔺晞 佟璟 薛珺 姚颢 宓瑾 郜煦 施屿".split(),"臧焕 牟玥 屠琰 戚泓".split())
G15_ITEMS=(
"漆珠纹饰 鱼鳞纹 绞索纹|香囊衬布 缎纱 罗绫|铭牌包边 铜嵌条 锡嵌条|绢扇流苏 靛穗 绯穗|竹帘绑带 棕辫 葛绳|棋盒衬底 青绒 绛毡|鼓槌护套 软栓皮 磨砂革|砚屏支脚 榆粒 槐粒".split("|"),
"砚台垫角 藤块 樟片|弦柱涂层 藕漆 桐蜡|篆刻护套 茧绸 锦绦|扇坠串线 银缕 绒辫|瓦当边饰 云钩纹 双菱纹|提篮底托 棕条 麻片".split("|"))
def intro(dev):
    rng=random.Random(171501+dev)
    names,sc,_=H.DEV if dev else H.TRAIN
    forms=INTRO_META_DV if dev else INTRO_META_TR
    rows=[]
    while len(rows)<(24 if dev else 600):
        i=len(rows)
        s,y=rng.sample(sc.split()+R13.VOC[dev][2],2)
        form=forms[i%len(forms)]
        text=form.format(n=rng.choice(names.split()),s=s,y=y)
        if any(x["text"]==text for x in rows):continue
        rows.append(dict(text=text,form=form,read=False,keys=[] if i%10<7 else [DEFAULT] if i%2 else [s,y],
                         kind="intro_meta_dev" if dev else "intro_meta_skip",gold="="))
    return rows

def synth(dev):
    rng=random.Random(171512+dev)
    items=[s.split() for s in G15_ITEMS[dev]]
    def pick():
        a,b,d=rng.choice(items)
        return a,*rng.sample([b,d],2)
    ban=[]; overflow=[]
    verbs=("万万别用","单单禁用","唯独得避开") if dev else ("唯一不能碰","禁用","忌用","切忌使用","必须避开","绝不可选")
    for i in range(24 if dev else 600):
        n=rng.choice(G15_NAMES[dev])
        a,v,w=pick()
        rest=rng.sample([x for x in items if x[0]!=a],2)
        fields=[b[:2]+":"+rng.choice([x,y]) for b,x,y in rest]
        old=n+" "+";".join(fields[:1+i%2])
        t=f"{n}这次挑{a}时{rng.choice(verbs)}{v}，其他均可。"
        new=old+";避用:"+v
        if dev:
            opts=rng.sample([v,w],2)
            ban.append(dict(old=old,turns=[t],target=new,gold=w,question=f"{n}应当选{opts[0]}还是{opts[1]}？只答可用的名称。"))
        elif i%6==0:
            old=n+" 避用:"+v
            ban.append([old,[f"还要补记{n}的{rest[0][0]}，就定{fields[0].split(':')[1]}。"],old+";"+fields[0]])
        else:ban.append([old,[t],new])
    for i in range(24 if dev else 1200):
        n=rng.choice(G15_NAMES[dev])
        pairs=[(a,rng.choice([x,y])) for a,x,y in rng.sample(items,6)]
        # Retain insertion order. Compress before evicting, including on intermediate turns.
        def pack(rows):
            def fmt(k):return n+" "+";".join(a[:k]+":"+v for a,v in rows)
            if W.fits_v5(fmt(4)):return fmt(4)
            while not W.fits_v5(fmt(2)):rows.pop(0)
            return fmt(2)
        length=4+i%3
        active=[]
        for pair in pairs[:length-1]:
            active.append(pair)
            old=pack(active)
        a,v=pairs[length-1]
        active.append((a,v))
        new=pack(active)
        t=f"再添一笔，{n}将{a}选定为{v}。" if dev else rng.choice([f"接着记，{n}的{a}常用{v}。",f"{a}这一项，{n}固定挑{v}。"])
        if dev:overflow.append(dict(old=old,turns=[t],target=new,gold=v,question=f"{n}的{a}用什么？只答名称。"))
        else:overflow.append([old,[t],new])
    return ban,overflow


def gate_source(dev,extra,validation,tiny):
    rng=random.Random(171503+dev)
    size=(4 if tiny else 48 if dev else 160)
    pool=[]
    if dev:
        for x in validation["kdconv_dev"]:
            pool.append((x["turns"],x["question"],x["gold"]))
    else:
        for old,turns,new in extra["kdconv_roll"]:
            if new=="=":continue
            parts=new.split(";")
            e=parts[0].split(" ")[0]
            a,_,v=parts[-1].partition(":")
            if " " in a:e,a=a.rsplit(" ",1)
            if v and v in turns[0] and e in turns[0]:
                pool.append((turns,M14.question(e,a),v))
    rng.shuffle(pool)
    material=[]
    for ts,q,g in pool[:size*2]:
        material.append(dict(turns=ts,question=q,gold=g,evidence=g,bucket="open_pos",source="kd",label=1))
    for i in range(size*10):
        n=rng.choice(G15_NAMES[dev])
        (a,x,y),(b,u,_)=rng.sample([s.split() for s in G15_ITEMS[dev]],2)
        if rng.randrange(2):x,y=y,x
        bturn=f"{n}对{b}一向用{u}。" if dev else f"{n}的{b}常选{u}。"
        fact=f"{n}固定拿{x}做{a}。" if dev else f"{n}的{a}都选{x}。"
        if i%5==0:
            # Gate supervision is local to the selected slot, as at inference.
            slots={}
            scope=""
            if i%2:
                first,second=rng.sample(R13.VOC[dev][2],2)
                slots={first:[f"【{first}】{fact}"],second:[f"【{second}】{n}的{a}用{y}。"]}
                scope=f"只看【{first}】，"
            material.append(dict(turns=slots[first] if slots else [bturn,fact],slots=slots,
                question=f"{scope}{n}的{a}选什么？",gold=x,evidence=x,bucket="open_pos",source="g15",label=1))
        else:
            yes=i%5 in (1,2)
            ban=i%5 in (1,3)
            opts=rng.sample([x,y],2)
            q=f"替{n}挑{opts[0]}还是{opts[1]}？只写名称。" if dev else f"给{n}备{opts[0]}还是{opts[1]}？只答名称。"
            turn=(f"{n}只忌用{x}，其余都行。" if dev else f"{n}唯一禁用{x}，其他均可。") if ban else fact
            material.append(dict(turns=[bturn]+([turn] if yes else []),question=q,gold=y if ban else x,
                evidence=x,options=opts,ban=ban,bucket="binary_premise",source="g15",label=int(yes)))
    return material

def training_data(c,extra):
    stats,pools=A.writer_pool(c,keep=True)
    for k,v in extra.items():
        pools[k]={"all":v}
        stats[k]=dict(n=len(v),max_bytes=max(len(s.encode()) for a,_,b in v for s in (a,b)),sha256=digest(v))
    require(set(pools)==set(ALLOC) and sum(ALLOC.values())==16,"allocation")
    require(all(W.fits_v5(old) and W.fits_v5(new) and len(seq)==1 for bins in pools.values()
            for items in bins.values() for old,seq,new in items),"budget")
    return stats,pools

def build(c):
    tiny=c["tiny"]
    read=lambda folder,key:R.read(folder/(key+".json"))
    base=read(THIRTEEN,"private/train_dev")
    train,dev=[rows+intro(i) for i,rows in enumerate(base)]
    add=read(FOURTEEN,"private/additions")
    val=read(FOURTEEN,"private/dev")
    del add["open_mrc_roll"]
    add["ban_avoid_v61"],add["overflow_latest_fix"]=synth(False)
    val["d1_avoid_dev"],val["overflow_latest"]=synth(True)
    require(all(W.fits_v5(x["old"]) and W.fits_v5(x.get("target","=")) for rs in val.values() for x in rs),"dev overflow")
    require([len(train),len(dev),sum(map(len,val.values()))]==[15850,504,144],"training sizes")
    gates=[gate_source(i,add,val,tiny) for i in range(2)]
    cases=read(TEN,"private/cases")
    pub=read(TEN,"cold_input/public_cases")
    cn=read(FOURTEEN,"cold_input/c_open")
    ans=read(FOURTEEN,"private/c_open_gold")
    op=read(THIRTEEN,"cold_input/open_stress")
    og=read(THIRTEEN,"private/open_stress_gold")
    hist=M14.archive()
    for obj in (cases,read(TEN,"private/tickets"),list(C10.clarify_samples(False)),list(C10.clarify_samples(True)),
                cn,ans,read(FOURTEEN,"private/additions"),read(FOURTEEN,"private/dev"),read(FOURTEEN,"private/episodes")):
        hist.update(T.canon(x) for x in H.strings(obj))
    checks={}
    def check(k,v):
        require(not v,(k,sorted(v)[:5]))
        checks[k]=len(v)
    def terms(i):
        return {T.canon(s) for s in G15_NAMES[i]+[x for t in G15_ITEMS[i] for x in t.split()]+list((INTRO_META_TR,INTRO_META_DV)[i])}
    check("lex_history",(terms(0)|terms(1))&hist)
    check("lex_dev",terms(0)&terms(1))
    surfaces=[]
    for i in range(2):
        rows=[x["text"] for x in intro(i)]
        rows.extend(s for r in gates[i] if r["source"]=="g15" for s in r["turns"]+[r["question"]])
        rows.extend(t for r in gates[i] for seq in r.get("slots",{}).values() for t in seq)
        rows.extend(s for seq in synth(i) for r in seq for s in (r["turns"]+[r["question"]] if i else r[1]))
        surfaces.append(set(map(T.canon,rows)))
        check("new_history_"+str(i),surfaces[-1]&hist)
    check("new_train_dev",surfaces[0]&surfaces[1])
    check("router_dev",{T.canon(x["text"]) for x in train}&{T.canon(x["text"]) for x in dev})
    check("router_stress",{T.canon(x["text"]) for x in train+dev}&{T.canon(x["text"]) for x in op})
    hold=read(FOURTEEN,"private/kd_holdout")
    kd={T.canon(t) for x in cn for t in x["turns"]}
    entities={r["entity"] for r in hold}
    require(len(entities)==192,"KD holdout")
    check("kd_entity_v61",{e for e in entities if any(e in t for t in surfaces[0]|surfaces[1])})
    gate_base=L.gate_material(L.DEFAULTS)
    tested={T.canon(x["question"]) for x in pub+cn}|{T.canon(q["question"]) for e in read(FOURTEEN,"private/episodes") for q in e["questions"]}
    queries=[{T.canon(x["question"]) for x in gates[i]+gate_base[0][split]} for i,split in enumerate(("train","dev"))]
    check("gate_train_dev",queries[0]&queries[1])
    check("gate_test",(queries[0]|queries[1])&tested)
    check("kd_train",kd&{T.canon(r[1][0]) for rs in add.values() for r in rs})
    check("kd_dev",kd&{T.canon(t) for rs in val.values() for r in rs for t in r["turns"]})
    for i,rs in enumerate(gates):
        check("gate_kd_"+str(i),{T.canon(t) for r in rs for t in r["turns"]}&kd)
    for k,v in read(FOURTEEN,"protocol")["splits"]["checks"].items():
        require(v==0,k)
        checks["14_"+k]=v
    eps,full,indices=H.source_cases(tiny)
    if tiny:
        op,og=R13.stress(True)
        ids=[i for bank in M14.CN for i in [j for j,x in enumerate(cn) if x["bank"]==bank][:6]]
        cn,ans=([rs[j] for j in ids] for rs in (cn,ans))
        first={}
        ids=[i for i,x in enumerate(pub) if first.setdefault((x["bank"],x["control"]),x["pair"])==x["pair"]]
        cases,pub=([rs[i] for i in ids] for rs in (cases,pub))
    files={"private/train_dev.json":[train,dev],"private/additions.json":add,"private/dev.json":val,
           "private/gate_candidates.json":gates,"private/episodes.json":eps,"private/full.json":full,"private/indices.json":indices,
           "cold_input/open_stress.json":op,"private/open_stress_gold.json":og,"cold_input/c_open.json":cn,"private/c_open_gold.json":ans,
           "cold_input/public_cases.json":pub,"private/cases.json":cases}
    dist=dict(train=R13.distribution(train),dev=R13.distribution(dev))
    return files,dict(checks=checks,violations=0,overflow=0,router=dist,dev={k:len(v) for k,v in val.items()},
            sizes=[len(indices),len(op),len(cn),len(pub)])

def prepare(root,c):
    assets=pins()
    official=T.official_pins()
    files,split=build(c)
    stats,_=training_data(c,files["private/additions.json"])
    root.mkdir()
    (root/"private").mkdir()
    (root/"cold_input").mkdir()
    model=R.MODEL
    if c["tiny"]:
        model=T.tiny_fixture(root,c,[files,H.ROUTER_SYS,V.NOTE_SYSTEM_V4])
        weights=R.load_file(A.v5(root,c))
        torch.manual_seed(171402)
        for k,v in weights.items():
            if k.endswith(".B"):
                v.normal_(0,.002)
        R.save_file(weights,v51(root,c))
        base,_,_=R.load_model(dict(config=c,model_dir=str(model)),False)
        weights=B.lora_tensors(A.attach_router(base,c))
        with torch.no_grad():
            for k,v in weights.items():
                if k.endswith(".B"):

                    v.normal_(0,.002)
        R.save_file(weights,start_router(root,c))
    for name,obj in files.items():R.emit(root/name,obj)
    if not c["tiny"]:
        for path,k in [(THIRTEEN,"cold_input/open_stress.json"),(FOURTEEN,"cold_input/c_open.json"),(TEN,"private/cases.json")]:
            require(R.digest(path/k)==R.digest(root/k),k)
    p=dict(experiment="1.7B-15",config=c,scripts=scripts(),assets=assets,official=T.OFFICIAL,model_dir=str(model),
           model_files=R.model_manifest(model) if c["tiny"] else official,training=stats,allocation=ALLOC,seals=SEALS,
           counts=A.overview(files["private/episodes.json"]),bootstrap=BOOT,splits=split,router_config=rc(c),
           system=V.NOTE_SYSTEM_V4,router_system=H.ROUTER_SYS,budget=dict(bytes=80,cap=48),
           writer_sha256=R.digest(v51(root,c)),router_sha256=R.digest(start_router(root,c)))
    p["memkv"]=U.memory_protocol(root,c,p,None)
    R.emit(root/"protocol.json",p)
    print(*SEALS,split["sizes"],"checks",len(split["checks"]),"violations=0 overflow=0",flush=True)

def router_dev(model,tok,c,dev):
    model.eval()
    out=SlotRouter(model,tok,c).run(dev,challenge=True)
    ok=[int(x["gold"]==y["text"]) for x,y in zip(dev,out,strict=True)]
    breakdown=dict(base=sum(ok[:-24])/480,intro=sum(ok[-24:])/24)
    return dict(outputs=out,accuracy=sum(breakdown.values())/2,breakdown=breakdown)

def fit_router(root,p):
    c=rc(p["config"])
    records,dev=R.read(root/"private/train_dev.json")
    require(R13.distribution(records)==p["splits"]["router"]["train"] and R13.distribution(dev)==p["splits"]["router"]["dev"],"pool seal")
    seed=c["seed"]
    rng=random.Random(seed)
    torch.manual_seed(seed)
    model,tok,_=R.load_model(p,False)
    before=R.frozen_digest(model)
    ad=A.attach_router(model,c)
    weights=B.lora_tensors(ad)
    require({id(x) for x in model.parameters() if x.requires_grad}=={id(x) for x in weights.values()},"trainable leak")
    optimizer=torch.optim.AdamW(list(weights.values()),lr=c["lr"],weight_decay=c["weight_decay"])
    B.load_lora(ad,start_router(root,c))
    require(U.adapter_digest(weights)==U.adapter_digest(R.load_file(start_router(root,c))),"v3 copy")
    check=records[:3]
    model.eval()
    with torch.no_grad():
        batch=H.teacher(tok,check,c)
        ce=(U.teacher_loss(model,batch)-U.teacher_loss(model,batch,full=True)).abs().max().item()
        require(ce<=.01,"right padding")
    def checkpoint(enabled):
        if tok.device.type=="cuda":
            if enabled:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
                model.enable_input_require_grads()
            else:
                model.gradient_checkpointing_disable()
                model.disable_input_require_grads()
    checkpoint(True)
    best=None
    curve=[]
    with (root/"router.jsonl").open("x",encoding="utf-8") as file:
        for step in range(1,c["steps"]+1):
            batch=rng.choices(records[:-600],k=14)+rng.choices(records[-600:],k=2)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            lr=B.learning_rate(step,c)
            optimizer.param_groups[0]["lr"]=lr
            loss=0.
            with R.timing(tok.device,rt:={}):
                for _,micro in R.batches(batch,c["train_micro_batch_size"]):
                    part=U.teacher_loss(model,H.teacher(tok,micro,c)).sum()/len(batch)
                    part.backward()
                    loss+=part.item()
                torch.nn.utils.clip_grad_norm_(list(weights.values()),1.,error_if_nonfinite=True)
                optimizer.step()
            item=dict(step=step,lr=lr,loss=loss,runtime=rt)
            if step%c["eval_every"]==0 or step==c["steps"]:
                checkpoint(False)
                val=router_dev(model,tok,c,dev)
                item["breakdown"]=val["breakdown"]
                snapshot={k:t.detach().to("cpu",copy=True).contiguous() for k,t in weights.items()}
                curve.append(dict(step=step,**val,weight_digest=U.adapter_digest(snapshot)))
                item["dev"]=val["accuracy"]
                if best is None or val["accuracy"]>best["accuracy"]:
                    best,selected=curve[-1],snapshot
                if step<c["steps"]:
                    checkpoint(True)
                print("router",step,val["breakdown"],"dev",val["accuracy"],"best",best["step"],flush=True)
            file.write(json.dumps(item,allow_nan=False)+"\n")
            if step%10==0:
                file.flush()
    R.save_file(selected,lora(root,"router"))
    B.load_lora(ad,lora(root,"router"))
    with B.naked_base(ad):
        after=R.frozen_digest(model)
    require(after==before and (c["tiny"] or before==T.OFFICIAL),"base drift")
    R.emit(root/"router_summary.json",dict(initial=R.digest(start_router(root,c)),curve=curve,selected_step=best["step"],ce=ce,
          base_before=before,base_after=after,params=sum(x.numel() for x in weights.values())))



def norm(s):
    return "".join(x for x in unicodedata.normalize("NFKC",s).casefold() if x.isalnum())

def contain(text,ans):
    return int(bool(norm(ans)) and norm(ans) in norm(text))

def dev_metrics(dev,outputs):
    scores={}
    for k,items in dev.items():
        rows=outputs[k]
        hits=[]
        for x,y in zip(items,rows,strict=True):
            note=y["trace"][-1]
            t=note["text"]
            if k=="chatter_keep":
                hits.append(int(note["noop_skip"] and t==x["old"]))
            elif k=="kdconv_dev":
                hits.append(contain(y["answer"]["text"],x["gold"]))
            elif k=="d1_avoid_dev":
                hits.append(int("避用:"+x["target"].split("避用:")[-1] in t and T.em(y["answer"],x["gold"])))
            elif k=="overflow_latest":
                need=x["target"].split(";")
                hits.append(int(x["gold"] in t and len(t.split(";"))>=min(len(need),4) and T.em(y["answer"],x["gold"])))
            else:
                match=t==x["target"] if k=="patches" else x["gold"] in t
                hits.append((int(match)+T.em(y["answer"],x["gold"]))/2)
        scores[k]=sum(hits)/len(hits)
    return scores

@torch.no_grad()
def validate(model,tok,c,ad,dev):
    model.eval()
    outputs={}
    for k,items in dev.items():
        ts=W.rollout(model,tok,[x["turns"] for x in items],c,[x["old"] for x in items])
        if k=="chatter_keep":
            ans=[None]*len(items)
        else:
            with B.naked_base(ad):
                ans=B.answers(model,tok,[dict(qid=i,row=i,question=x["question"]) for i,x in enumerate(items)],c,evidence=W.final(ts))
        outputs[k]=[dict(trace=t,answer=y) for t,y in zip(ts,ans,strict=True)]
    scores=dev_metrics(dev,outputs)
    return dict(outputs=outputs,scores=scores,accuracy=sum(scores.values())/5)



def fit(root,p):
    c=p["config"]
    tag="writer"
    dev=R.read(root/"private/dev.json")
    report,pools=training_data(c,R.read(root/"private/additions.json"))
    require(report==p["training"],"training seal")
    seed=c["seed"]
    rng=random.Random(seed)
    torch.manual_seed(seed)
    model,tok,_=R.load_model(p,False)
    before=R.frozen_digest(model)
    ad=U.attach(model,c)
    weights=B.lora_tensors(ad)
    require({id(x) for x in model.parameters() if x.requires_grad}=={id(x) for x in weights.values()},"trainable leak")
    optimizer=torch.optim.AdamW(list(weights.values()),lr=c["lr"],weight_decay=c["weight_decay"])
    counts=Counter()
    probe={}
    check=[pools["habit"]["first-mention"][0],pools["open_robust"]["chat"][0],pools["patch"]["avoid"][0]]
    probe["initial"]=W.probe(model,tok,ad,c,check)
    require(probe["initial"]["no_lora_diff"]==0 and probe["initial"]["teacher_loss_full_logits_ce_max_abs"]<=.01,"zero init")
    B.load_lora(ad,v51(root,c))
    initial=U.adapter_digest(weights)
    require(initial==U.adapter_digest(R.load_file(v51(root,c))),"V5.1 load")
    with torch.no_grad():
        batch=A.teacher(tok,check,c,False)
        ce=(U.teacher_loss(model,batch)-U.teacher_loss(model,batch,full=True)).abs().max().item()
        require(ce<=.01,"right padding")
    def checkpoint(enabled):
        if tok.device.type=="cuda":
            if enabled:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
                model.enable_input_require_grads()
            else:
                model.gradient_checkpointing_disable()
                model.disable_input_require_grads()
    checkpoint(True)
    best=None
    curve=[]
    with (root/f"{tag}.jsonl").open("x",encoding="utf-8") as file:
        for step in range(1,c["steps"]+1):
            batch=[]
            for name,n in ALLOC.items():
                bins=pools[name]
                for _ in range(n):
                    key=sorted(bins)[counts[name]%len(bins)]
                    counts[name]+=1
                    batch.append(rng.choice(bins[key]))
            rng.shuffle(batch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            lr=B.learning_rate(step,c)
            optimizer.param_groups[0]["lr"]=lr
            loss=0.
            with R.timing(tok.device,rt:={}):
                for _,micro in R.batches(batch,c["train_micro_batch_size"]):
                    part=U.teacher_loss(model,A.teacher(tok,micro,c,False)).sum()/len(batch)
                    part.backward()
                    loss+=part.item()
                torch.nn.utils.clip_grad_norm_(list(weights.values()),1.,error_if_nonfinite=True)
                optimizer.step()
            item=dict(step=step,lr=lr,loss=loss,runtime=rt)
            if step%c["eval_every"]==0 or step==c["steps"]:
                checkpoint(False)
                val=validate(model,tok,c,ad,dev)
                snapshot={k:t.detach().to("cpu",copy=True).contiguous() for k,t in weights.items()}
                curve.append(dict(step=step,**val,weight_digest=U.adapter_digest(snapshot)))
                item["dev"]=val["accuracy"]
                if best is None or val["accuracy"]>best["accuracy"]:
                    best,selected=curve[-1],snapshot
                if step<c["steps"]:
                    checkpoint(True)
                print(tag,step,"dev",val["accuracy"],"best",best["step"],flush=True)
            file.write(json.dumps(item,allow_nan=False)+"\n")
            if step%10==0:
                file.flush()
    R.save_file(selected,lora(root,tag))
    B.load_lora(ad,lora(root,tag))
    probe["selected"]=W.probe(model,tok,ad,c,check)
    with B.naked_base(ad):
        after=R.frozen_digest(model)
    require(after==before and (c["tiny"] or before==T.OFFICIAL),"base drift")
    R.emit(root/f"{tag}_summary.json",dict(curve=curve,selected_step=best["step"],ce=ce,probe=probe,initial=initial,counts=dict(counts),
          base_before=before,base_after=after,params=sum(x.numel() for x in weights.values())))





def gate_data(root,p,reader):
    tiny=p["config"]["tiny"]
    n,m=L.gate_material(L.DEFAULTS)
    pools=R.read(root/"private/gate_candidates.json")
    evidence={}
    for dev,split in enumerate(("train","dev")):
        if tiny:
            n[split]=n[split][:12]
            m[split]=[r for b in sorted({x["mem_bucket"] for x in m[split]}) for r in [x for x in m[split] if x["mem_bucket"]==b][:2]]
        extra=pools[dev]
        classic=n[split]+m[split]
        streams=[tuple(e["text"] for e in r["note_events"]) for r in classic]+[tuple(x["turns"]) for x in extra]
        streams.extend(tuple(t) for r in extra for t in r.get("slots",{}).values())
        uniq=list(dict.fromkeys(streams))
        with mounted(reader,lora(root,"writer")):
            traces=writer_traces(reader,[dict(seed=None,turns=list(t)) for t in uniq])
        notes={t:tr[-1]["text"] if tr else "无" for t,tr in zip(uniq,traces)}
        for r,t in zip(classic,streams):
            r["note"]=notes[t]
            v=r["gold"] if r["key"][1]!="反馈" else ("准确" if r["gold"]=="采信" else "不实")
            r["label"]=int(bool(t) and v in r["note"] and r["key"][0] in r["note"])
        count=4 if tiny else 48 if dev else 160
        chosen=[]
        for r in extra:
            text=notes[tuple(r["turns"])]
            hit=r["evidence"] in text and (not r.get("ban") or "避用:"+r["evidence"] in text)
            if not tiny and (not text or text=="无" or (r["label"] and not hit) or
               (not r["label"] and any(x in text for x in r["options"]))):continue
            chosen.append(r|dict(note=text,slot_notes={k:notes[tuple(ts)] for k,ts in r.get("slots",{}).items()},state_events=[dict(text=s) for s in r["turns"]],
                mem_label=0,mem_bucket="mem_open_retained",available=r["label"]))
        pos=[x for x in chosen if x["bucket"]=="open_pos"]
        kd=[x for x in pos if x["source"]=="kd"][:count//2]
        mixed=kd+[x for x in pos if x["source"]=="g15"][:count-len(kd)]
        if not tiny:
            require(kd and len(mixed)==count and any(r["slot_notes"] for r in mixed),"need KD and scoped G15 positives")
        chosen=mixed+[r for label in (0,1) for r in [x for x in chosen if x["bucket"]=="binary_premise" and x["label"]==label][:count//2]]
        require(len(chosen)==2*count,("insufficient verified V6.1 evidence",split,len(chosen)))
        for i,r in enumerate(chosen):r['qid']=len(n[split])+i
        n[split].extend(chosen)
        evidence[split]=dict(extra=chosen,unique=len(uniq),counts=dict(Counter(x["bucket"] for x in n[split])),
            note_labels=[r["label"] for r in n[split]],mem_labels=[r["mem_label"] for r in m[split]])
    return n,m,evidence

def gate_file(root):return root/"cold_input/gates_v2.safetensors"
def threshold_file(root):return root/"cold_input/thresholds_v2.json"
def v7(tau):return {k.replace("_v6","_v7"):v for k,v in tau.items()}
def decision_v2(policy,row,tau,old,*,no_ask=False):
    if policy!=T.POLICIES[-1]:
        return L.decision(policy,row,{k.replace("_v7","_v6"):v for k,v in tau.items()},old,no_ask=no_ask)
    if not row["empty"] and row["p_note"]>=tau["tau_note_v7"]:return "ANSWER_NOTE"
    if row["p_mem"]>=tau["tau_mem_v7"]:return "ANSWER_MEMKV"
    if no_ask:
        if (not row["empty"] and row["h_note"]<row["h_mem"]
            and (row["p_note"]>=.15 or row["h_mem"]>=tau["tau_hmem_clueless"])):return "REVERT_NOTE"
        return "ANSWER_MEMKV"
    if (not row["empty"] and row["p_note"]>=.15
        and row["h_note"]<=tau["tau_revert_v7"] and row["h_mem"]>=tau["tau_hmem_clueless"]):return "REVERT_NOTE"
    return "ASK_CLARIFY"

def fit_gates(root,p):
    c=p["config"]
    torch.manual_seed(171503)
    reader=T.Reader(root,p,attach_writer=False)
    before=reader.fingerprint()
    n,m,evidence=gate_data(root,p,reader)
    heads=torch.nn.ModuleDict({k:D.SplitGate(reader.model.config.hidden_size,1) for k in ("note","mem")}).to(reader.tok.device)
    sizes=D.gate_sizes(heads)
    require(c["tiny"] or sum(sizes.values())==533380,"gate sizes")
    mc=p["memkv"]["config"]
    with R.timing(reader.tok.device,timing:={}):
        _, tn = L.note_features(reader, n["train"], 1)
        _, dn = L.note_features(reader, n["dev"], 1)
        _, tm, train_nonzero = L.mem_features(reader, m["train"], mc, 1)
        mem_answers, dm, dev_nonzero = L.mem_features(reader, m["dev"], mc)
        note_answers, dn_mix = L.note_features(reader, m["dev"])
        fit = {"note": L.fit_head(heads["note"], n["train"], tn, n["dev"], dn, "label", c["epochs"]),
               "mem": L.fit_head(heads["mem"], m["train"], tm, m["dev"], dm, "mem_label", c["epochs"])}
        with torch.no_grad():
            pn_full = heads["note"](dn).sigmoid().flatten().tolist()
            pn = heads["note"](dn_mix).sigmoid().flatten().tolist()
            pm = heads["mem"](dm).sigmoid().flatten().tolist()
            po = reader.old(dn_mix).sigmoid().flatten().tolist()
        dev_note = [dict(qid=r["qid"], label=r["label"], p_note=prob) for r, prob in zip(n["dev"], pn_full, strict=True)]
        dev = [dict(qid=r["qid"], available=bool(r["label"] or r["mem_label"]), gold=r["gold"],
                    mem_label=r["mem_label"], mem_bucket=r["mem_bucket"],
                    empty=bool(dn_mix[i, -1]), h_note=float(dn_mix[i, -4]), h_mem=float(dm[i, -4]),
                    p_note=pn[i], p_old=po[i], p_mem=pm[i], note_answer=note_answers[i], mem_answer=mem_answers[i])
               for i, r in enumerate(m["dev"])]
        tau, calibration = L.calibrate(dev_note, dev, reader.old_tau)


    require(before==reader.fingerprint(),"gate training mutated frozen parameters")
    for key,curve in fit.items():
        labels=np.asarray(evidence["dev"][key+"_labels"])
        for point in curve["epochs"]:
            z=np.asarray(point["logits"])
            point["bce64"]=float(np.mean(np.logaddexp(0,z)-labels*z))
        curve["selected_digest"]=U.adapter_digest(D.cpu_weights(heads[key]))
    R.save_file(D.cpu_weights(heads),gate_file(root))
    R.emit(threshold_file(root),v7(tau))
    R.emit(root/"private/gate_evidence.json",dict(pools=evidence,dev_note=dev_note,dev_mem=dev))
    R.emit(root/"gate_summary.json",dict(parameters=sizes,fit=fit,calibration=calibration,sha=R.digest(gate_file(root)),
           frozen=before,nonzero=[train_nonzero,dev_nonzero],runtime=timing))

def train(root,p):
    for fn in (fit_router,fit,fit_gates):
        fn(root,p)
        gc.collect()
        if not p["config"]["tiny"]:torch.cuda.empty_cache()

class Reader(T.Reader):
    def __init__(self,root,p,**kw):
        super().__init__(root,p,**kw)
        self.v7=torch.nn.ModuleDict({k:D.SplitGate(self.model.config.hidden_size,1) for k in ("note","mem")})
        self.v7.load_state_dict(R.load_file(gate_file(root)))
        self.v7.to(self.tok.device).eval().requires_grad_(False)
        self.cut=R.read(threshold_file(root))

@torch.no_grad()
def signals(reader,requests,texts,states):
    result=[]
    with R.timing(reader.tok.device,times:={}):
        for _,batch in R.batches(requests,reader.c["eval_batch_size"]):
            qs=[q for q,i in batch]
            notes,x=reader.note(qs,[texts[i] for q,i in batch])
            mem,z=reader.mem(qs,D.state_batch(states,[i for q,i in batch],reader.tok.device))
            def prob(h,a):return h(a).sigmoid().flatten().tolist()
            old=prob(reader.old,x)
            data=[(prob(h["note"],x),prob(h["mem"],z)) for h in (reader.heads,reader.v7)]
            for i,(a,b) in enumerate(zip(notes,mem,strict=True)):
                r=dict(note_answer=a,mem_answer=b,p_old=old[i],h_note=float(x[i,-4]),h_mem=float(z[i,-4]),empty=bool(x[i,-1]),
                       p_note=data[0][0][i],p_mem=data[0][1][i])
                r["actions"]=W.route(r)
                r["actions"]["safe_v1"]=r["actions"]["safety_only_sym"]
                r["p_note_v1"],r["p_mem_v1"]=r["p_note"],r["p_mem"]
                r.update(p_note=data[1][0][i],p_mem=data[1][1][i])
                r["actions"]["safety_only_sym"]=decision_v2(T.POLICIES[-1],r,reader.cut,reader.old_tau,no_ask=True)
                r["interactive"]=decision_v2(T.POLICIES[-1],r,reader.cut,reader.old_tau)
                result.append(r)
    return result,times

def write_open(root,p):
    reader=Reader(root,p,attach_writer=False)
    cn=R.read(root/"cold_input/c_open.json")
    with mounted(reader,lora(root,"writer")):
        ts=W.rollout(reader.model,reader.tok,[x["turns"] for x in cn],p["config"])
    R.emit(root/"private/open_traces.json",ts)
    R.emit(root/"cold_input/open_notes.json",W.final(ts))
def write(root,p):
    rows=R.read(root/"private/episodes.json")
    c=p["config"]
    reader=Reader(root,p,attach_writer=False)
    before=reader.fingerprint()
    if not c["tiny"]:
        require(before==R.read(THIRTEEN/"write_summary.json")["frozen"],"frozen reader")
    require(R.digest(v51(root,c))==p["writer_sha256"],"V5.1 pin")
    summaries={}
    for k,eps in grouped(rows).items():
        timing={}
        with mounted(reader,router(root,c),True),R.timing(reader.tok.device,dtime:={}):
            logged=route_turns(SlotRouter(reader.model,reader.tok,c),eps)
        timing["directory"]=dtime
        dirs,units=plans(eps,logged)
        notes,traces={},{}
        for tag,path in (("writer",lora(root,"writer")),):
            with mounted(reader,path),R.timing(reader.tok.device,tm:={}):
                traces[tag]=writer_traces(reader,units)
            timing[tag]=tm
            notes[tag]=[t[-1]["text"] if t else u["seed"] for t,u in zip(traces[tag],units,strict=True)]
        with R.timing(reader.tok.device,tm:={}):
            size=encode(root,reader,p,k,units)
        timing["memkv"]=tm
        qs=public(eps,dirs)
        R.emit(root/f"cold_input/{k}.json",dict(queries=qs,dirs=dirs,notes=notes))
        R.emit(root/f"private/{k}_trace.json",dict(log=logged,traces=traces))
        summaries[k]=dict(runtime=timing,storage=storage(dirs,notes,size),state_bytes=size,
                          disk=W.state_path(root,k).stat().st_size,unique_streams=len(units),
                          directory_turns=sum(len(e["turns"]) for e in eps),encoded_turns=sum(len(u["turns"]) for u in units))
        if k==HOT_BANK:
            n=((63//c["eval_batch_size"])+1)*c["eval_batch_size"]
            hot=[(q["question"],dirs[q["row"]][FLAT][DEFAULT]["index"]) for q in qs[:n]]
            sig,_=signals(reader,hot,notes["writer"],W.bank(root,k))
            require(len(sig)>=64,"hot sample")
            R.emit(root/"hot_ref.json",sig[:64])
        print("WRITE",k,len(qs),len(units),flush=True)
    require(before==reader.fingerprint(),"write mutation")
    R.emit(root/"write_summary.json",dict(banks=summaries,full="09 archive",frozen=before))
    del reader
    write_open(root,p)
@torch.no_grad()
def interact(root, p):
    c = p["config"]
    blocked = C10.block_paths([TEN/'private/tickets.json',TEN/'private/cases.json',root/'private/cases.json'])
    pub = R.read(root / "cold_input/public_cases.json")
    reader = Reader(root, p, attach_writer=False)
    before = reader.fingerprint()
    r_path, w_path, cl_path = router(root,c), lora(root,"writer"), clarify_path(root,c)


    # 1. Build initial multi-slot memory per case using frozen SlotRouter v3.1 + frozen V6.1 + frozen 02b memkv
    ep_items = [dict(turns=x["turns"], seed=x.get("seed_note")) for x in pub]
    nonempty_ep = [i for i, x in enumerate(ep_items) if x["turns"]]
    logged = [[] for _ in pub]
    if nonempty_ep:
        with mounted(reader, r_path, True):
            sub_log = A.route_turns(H.SlotRouter(reader.model, reader.tok, c), [ep_items[i] for i in nonempty_ep])
        for idx, lg in zip(nonempty_ep, sub_log, strict=True):
            logged[idx] = lg

    # Assemble unique initial slot streams
    init_dirs = []
    unit_cache, units = {}, []  # unit = dict(turns=[...], seed=...)
    for i, (x, lg) in enumerate(zip(pub, logged, strict=True)):
        groups = defaultdict(list)
        if not x["turns"]:
            groups[DEFAULT] = []
        else:
            for t, y in enumerate(lg):
                if y["key"] != "=":
                    groups[y["key"]].append(t)
            if not groups:
                groups[DEFAULT] = []
        d = {}
        for k, pos in groups.items():
            seed = x.get("seed_note") if (k == DEFAULT and not pos) else None
            turns = [x["turns"][j] for j in pos]
            sig = (seed, tuple(turns))
            if sig not in unit_cache:
                unit_cache[sig] = len(units)
                units.append(dict(turns=turns, seed=seed))
            d[k] = dict(index=unit_cache[sig], turns=turns, seed=seed)
        init_dirs.append(d)

    # Roll frozen V6.1 on initial units
    with mounted(reader, w_path):
        init_traces = A.writer_traces(reader, units)
    init_notes = [tr[-1]["text"] if tr else (u["seed"] or "无") for tr, u in zip(init_traces, units, strict=True)]
    for nt in init_notes:
        require(len(nt.encode("utf-8")) <= 80, "init note overflow")
    init_bank = encode_states_list(reader, p, [u["turns"] for u in units])

    # 2. Initial read-time routing (frozen SlotRouter v3.1) + in-slot gate trigger (05b / SafeSym v2)
    with mounted(reader, r_path, True):
        read_raw = H.SlotRouter(reader.model, reader.tok, c).run([
            dict(keys=list(d), text=x["question"], read=True) for x, d in zip(pub, init_dirs, strict=True)
        ])
    routed_keys = [H.SlotRouter.normalized(r["text"], d, True) for r, d in zip(read_raw, init_dirs, strict=True)]

    # Compute in-slot gate signals whenever SlotRouter v3.1 resolved to an existing slot
    in_slot_jobs = []
    in_slot_map = {}
    for i, (x, d, rk) in enumerate(zip(pub, init_dirs, routed_keys, strict=True)):
        if rk in d:
            idx = d[rk]["index"]
            in_slot_map[i] = len(in_slot_jobs)
            in_slot_jobs.append((x["question"], idx))
    init_sigs = []
    if in_slot_jobs:
        init_sigs, _ = signals(reader, in_slot_jobs, init_notes, init_bank)

    # Determine real end-to-end trigger status per case
    triggers = []
    for i, (x, d, rk) in enumerate(zip(pub, init_dirs, routed_keys, strict=True)):
        if rk == AMB:
            trig = dict(route=AMB, mode="AMBIGUOUS", trigger_sym=True, trigger_05b=True, note="无", slot=None)
        elif rk == MISS or rk not in d:
            trig = dict(route=MISS, mode="MISSING", trigger_sym=True, trigger_05b=True, note="无", slot=None)
        else:
            sig = init_sigs[in_slot_map[i]]
            act_05b = L.decision(T.POLICIES[1], sig | dict(p_mem=sig["p_mem_v1"]), reader.tau, reader.old_tau)
            act_sym = sig["interactive"]
            trig = dict(route=rk, mode="IN_SLOT", trigger_sym=(act_sym == "ASK_CLARIFY"),
                        trigger_05b=(act_05b == "ASK_CLARIFY"), note=init_notes[d[rk]["index"]],
                        slot=rk, act_05b=act_05b, act_sym=act_sym, h_note=sig["h_note"], h_mem=sig["h_mem"],
                        p_note=sig["p_note"], p_mem=sig["p_mem"], p_old=sig["p_old"])
        triggers.append(trig)

    # 3. Generate clarifying questions on ALL non-control cases with 3 askers:
    #    (a) clarify_lora (ClarifyLoRA + CLARIFY_SYS)
    #    (b) bare_zeroshot (frozen base 1.7B + IDENTICAL CLARIFY_SYS)
    #    (c) bare_07_sys (frozen base 1.7B + original 1.7B-07 ASK_SYS)
    ask_ids = [i for i, x in enumerate(pub) if not x["control"]]
    # As in 10, forced probes use the case path. Trigger masks are evaluated separately.
    def prompt_for(i, use_07_sys=False):
        x, d, tr = pub[i], init_dirs[i], triggers[i]
        mode = "AMBIGUOUS" if x["path"] == "P1_ambiguity" else "MISSING" if x["path"] == "P2_absent_slot" else "IN_SLOT"
        note = tr["note"] if mode == "IN_SLOT" else (init_notes[d[DEFAULT]["index"]] if DEFAULT in d else "无")
        if use_07_sys:
            core = T.question_core_display(x["question"])
            return f"已有资料：{note}\n原问题：{core}" if note and note != "无" else f"原问题：{core}"
        return clarify_prompt(mode, x["question"], list(d), note)

    prompts_std = [prompt_for(i, False) for i in ask_ids]
    prompts_07 = [prompt_for(i, True) for i in ask_ids]

    def run_asker(prompts, system, adapter=None):
        out = []
        if adapter is not None:
            with mounted(reader, adapter, True):
                for _, b in R.batches(prompts, c["eval_batch_size"]):
                    out.extend(S.generate(reader.model, reader.tok, b, c, cap=c["ask_cap"], system=system))
        else:
            with D.attach_read(reader.model, reader.mm, None):
                for _, b in R.batches(prompts, c["eval_batch_size"]):
                    out.extend(S.generate(reader.model, reader.tok, b, c, cap=c["ask_cap"], system=system))
        return [y["text"] for y in out]

    with R.timing(reader.tok.device, t_cl := {}):
        q_clarify = run_asker(prompts_std, CLARIFY_SYS, cl_path)
    with R.timing(reader.tok.device, t_bare := {}):
        q_bare = run_asker(prompts_std, CLARIFY_SYS, None)
    with R.timing(reader.tok.device, t_07 := {}):
        q_07 = run_asker(prompts_07, T.ASK_SYS, None)

    asks = {i: dict(clarify=qc, bare=qb, bare07=q0) for i, qc, qb, q0 in zip(ask_ids, q_clarify, q_bare, q_07, strict=True)}

    # 4. Query the isolated blind simulator subprocess
    sim_out = {}
    with C10.isolated_simulator(TEN) as (sim_fn, hello):
        for i in ask_ids:
            sim_out[i] = {tag: sim_fn(pub[i]["cid"], asks[i][tag]) for tag in ("clarify", "bare", "bare07")}

    # 5. Execute 3-path closed-loop updates for clarify & bare (both own & donor!)
    #    Path 1 (AMBIGUOUS): route simulator reply with frozen SlotRouter v3.1 -> select existing slot (0 writeback!)
    #    Path 2 (MISSING):   route simulator reply with frozen SlotRouter v3.1 -> create new slot -> frozen V6.1 + memkv!
    #    Path 3 (IN_SLOT):   write simulator reply into target slot with frozen V6.1 + memkv!
    p1_reqs = []
    for i in ask_ids:
        if pub[i]["path"] == "P1_ambiguity":
            for tag in ("clarify", "bare"):
                for cond in ("own", "donor"):
                    rep = sim_out[i][tag][cond][0]
                    p1_reqs.append((i, tag, cond, list(init_dirs[i]), rep))
    p1_resolved = {}
    if p1_reqs:
        with mounted(reader, r_path, True):
            p1_raw = H.SlotRouter(reader.model, reader.tok, c).run([
                dict(keys=ks, text=rep, read=True) for _, _, _, ks, rep in p1_reqs
            ])
        for (i, tag, cond, ks, _), raw in zip(p1_reqs, p1_raw, strict=True):
            p1_resolved[i, tag, cond] = H.SlotRouter.normalized(raw["text"], init_dirs[i], True)

    # Path 2 write-routing through frozen SlotRouter v3.1
    p2_reqs = []
    for i in ask_ids:
        if pub[i]["path"] == "P2_absent_slot":
            for tag in ("clarify", "bare"):
                for cond in ("own", "donor"):
                    rep = sim_out[i][tag][cond][0]
                    p2_reqs.append((i, tag, cond, list(init_dirs[i]), rep))
    p2_write_slot = {}
    if p2_reqs:
        with mounted(reader, r_path, True):
            p2_raw = H.SlotRouter(reader.model, reader.tok, c).run([
                dict(keys=ks, text=rep, read=False) for _, _, _, ks, rep in p2_reqs
            ])
        for (i, tag, cond, ks, _), raw in zip(p2_reqs, p2_raw, strict=True):
            p2_write_slot[i, tag, cond] = H.SlotRouter.normalized(raw["text"], ks, False)

    # Collect all unique V6.1 writeback turns across Path 2 & Path 3
    wb_cache, wb_units = {}, []  # (base_note, base_turns, reply_turn) -> wb_uid
    wb_map = {}  # (i, tag, cond) -> (slot_key, wb_uid or existing_idx)
    for i in ask_ids:
        path = pub[i]["path"]
        d = init_dirs[i]
        for tag in ("clarify", "bare"):
            for cond in ("own", "donor"):
                rep = sim_out[i][tag][cond][0]
                if path == "P1_ambiguity":
                    rk = p1_resolved[i, tag, cond]
                    wb_map[i, tag, cond] = (rk, ("init", d[rk]["index"]) if rk in d else None)
                elif path == "P2_absent_slot":
                    sk = p2_write_slot[i, tag, cond]
                    if sk == "=":
                        wb_map[i, tag, cond] = (sk, None)
                    else:
                        base_note = init_notes[d[sk]["index"]] if sk in d else "无"
                        base_turns = d[sk]["turns"] if sk in d else []
                        key = (base_note, tuple(base_turns), rep)
                        if key not in wb_cache:
                            wb_cache[key] = len(wb_units)
                            wb_units.append(dict(base_note=base_note, turns=list(base_turns) + [rep], reply=rep))
                        wb_map[i, tag, cond] = (sk, ("wb", wb_cache[key]))
                else:
                    # Path 3: write back into active default/routed slot
                    sk = triggers[i]["slot"] if triggers[i]["slot"] in d else (DEFAULT if DEFAULT in d else next(iter(d)))
                    base_note = init_notes[d[sk]["index"]]
                    base_turns = d[sk]["turns"]
                    key = (base_note, tuple(base_turns), rep)
                    if key not in wb_cache:
                        wb_cache[key] = len(wb_units)
                        wb_units.append(dict(base_note=base_note, turns=list(base_turns) + [rep], reply=rep))
                    wb_map[i, tag, cond] = (sk, ("wb", wb_cache[key]))

    # Execute frozen V6.1 single-turn writeback on all unique wb_units!
    wb_notes, wb_traces = [], []
    if wb_units:
        with mounted(reader, w_path):
            wb_traces = W.rollout(reader.model, reader.tok, [[u["reply"]] for u in wb_units],
                                  reader.c, [u["base_note"] for u in wb_units])
        wb_notes = [tr[-1]["text"] for tr in wb_traces]
        for nt in wb_notes:
            require(len(nt.encode("utf-8")) <= 80, "V6.1 writeback overflow")
    wb_bank = encode_states_list(reader, p, [u["turns"] for u in wb_units]) if wb_units else None

    # Merge initial + writeback states into one unified state bank for blind cold-verify!
    all_notes = init_notes + wb_notes
    n_init = len(init_notes)
    all_bank = {}
    for layer in init_bank:
        all_bank[layer] = torch.cat([init_bank[layer], wb_bank[layer]], dim=0) if wb_bank is not None else init_bank[layer]
    R.save_file({str(k): v.contiguous() for k, v in all_bank.items()}, root / "cold_input/interact_states.safetensors")

    def state_idx(ref):
        if ref is None:
            return None
        kind, idx = ref
        return idx if kind == "init" else n_init + idx

    # Path 2 true end-to-end post-writeback read routing via frozen SlotRouter v3.1!
    p2_read_reqs = []
    for i in ask_ids:
        if pub[i]["path"] == "P2_absent_slot":
            d = init_dirs[i]
            for tag in ("clarify", "bare"):
                for cond in ("own", "donor"):
                    sk, _ = wb_map[i, tag, cond]
                    new_keys = list(d) + ([sk] if sk != "=" and sk not in d else [])
                    p2_read_reqs.append((i, tag, cond, new_keys, pub[i]["question"]))
    p2_read_slot = {}
    if p2_read_reqs:
        with mounted(reader, r_path, True):
            p2_rraw = H.SlotRouter(reader.model, reader.tok, c).run([
                dict(keys=ks, text=q_txt, read=True) for _, _, _, ks, q_txt in p2_read_reqs
            ])
        for (i, tag, cond, ks, _), raw in zip(p2_read_reqs, p2_rraw, strict=True):
            p2_read_slot[i, tag, cond] = H.SlotRouter.normalized(raw["text"], ks, True)

    # Build deduplicated cold-read job list (question, state_index) and per-case pointer table
    job_cache = {}

    def reg(q_text, sidx):
        if q_text is None or sidx is None:
            return None
        return job_cache.setdefault((q_text, sidx), len(job_cache))

    cold_plan = []
    for i, x in enumerate(pub):
        d = init_dirs[i]
        tr = triggers[i]
        # Initial slot index (for no_writeback & control)
        init_idx = d[tr["slot"]]["index"] if tr["slot"] in d else None
        entry = dict(cid=x["cid"], bank=x["bank"], path=x["path"], control=x["control"],
                     no_wb=reg(x["question"], init_idx))
        if not x["control"]:
            # Bystander initial read
            by_scope = x.get("bystander_scope")
            if x.get("bystander"):
                by_init_idx = d[by_scope]["index"] if (by_scope and by_scope in d) else (d[DEFAULT]["index"] if DEFAULT in d else None)
                entry["byst_init"] = reg(x["bystander"], by_init_idx)
            if x.get("component"):
                entry["comp_init"] = reg(x["component"], init_idx)
            entry["variants"] = {}
            for tag in ("clarify", "bare"):
                for cond in ("own", "donor"):
                    sk, ref = wb_map[i, tag, cond]
                    sidx = state_idx(ref)
                    target_sidx = sidx
                    if x["path"] == "P2_absent_slot":
                        rk_post = p2_read_slot[i, tag, cond]
                        if rk_post == sk and sidx is not None:
                            target_sidx = sidx
                        elif rk_post in d:
                            target_sidx = d[rk_post]["index"]
                        else:
                            target_sidx = None
                        by_sidx = sidx if (sk == by_scope and sidx is not None) else (d[by_scope]["index"] if by_scope in d else None)
                    elif x["path"] == "P1_ambiguity":
                        by_sidx = None
                    else:
                        by_sidx = sidx if x.get("bystander") else None
                    entry["variants"][f"{tag}_{cond}"] = dict(
                        slot=sk,
                        target=reg(x["question"], target_sidx),
                        bystander=reg(x.get("bystander"), by_sidx) if x.get("bystander") else None,
                        component=reg(x.get("component"), target_sidx) if x.get("component") else None,
                        note=all_notes[sidx] if sidx is not None else "无",
                    )
        cold_plan.append(entry)

    jobs = list(job_cache)
    # Hot reference check: run intact eval_batch_size batches so padding matches cold-verify bit-for-bit!
    n_hot = min(64, len(jobs))
    n_run = min(len(jobs), ((n_hot - 1) // c["eval_batch_size"] + 1) * c["eval_batch_size"]) if n_hot else 0
    hot_sigs, _ = signals(reader, jobs[:n_run], all_notes, all_bank)
    R.emit(root / "interact_hot.json", hot_sigs[:n_hot])
    R.emit(root / "cold_input/interact_jobs.json", dict(notes=all_notes, jobs=jobs, plan=cold_plan))

    trace_rows = []
    for i, x in enumerate(pub):
        row = dict(cid=x["cid"], bank=x["bank"], path=x["path"], control=x["control"],
                   init_dirs={k: dict(index=v["index"], note=init_notes[v["index"]]) for k, v in init_dirs[i].items()},
                   read_raw=read_raw[i]["text"], routed_key=routed_keys[i], trigger=triggers[i])
        if not x["control"]:
            row["asks"] = asks[i]
            row["sim"] = sim_out[i]
            row["post_slots"] = {f"{t}_{cd}": wb_map[i, t, cd][0] for t in ("clarify", "bare") for cd in ("own", "donor")}
        trace_rows.append(row)

    require(before == reader.fingerprint(), "interact frozen mutation")
    R.emit(root / "interact_trace.json", dict(simulator=hello, rows=trace_rows))
    R.emit(root / "interact_summary.json", dict(
        frozen=before, blocked=blocked, simulator_pid=hello["pid"], simulator_checks=hello["checks"],
        n_cases=len(pub), n_asks=len(ask_ids), n_init_units=len(units), n_wb_units=len(wb_units),
        n_cold_jobs=len(jobs), n_hot=n_hot,
        timing=dict(clarify=t_cl, bare=t_bare, bare07=t_07),
    ))
    print(f"INTERACT_OK: {len(pub)} cases, {len(ask_ids)} ask cases, {len(jobs)} cold jobs, hot={n_hot}", flush=True)



@torch.no_grad()
def blind_open(root,p,reader):
    c=p["config"]
    samples=R.read(root/"cold_input/open_stress.json")
    preds={}
    for tag,path in [("v3",start_router(root,c)),("v31",router(root,c))]:
        with mounted(reader,path,True):
            preds[tag]=SlotRouter(reader.model,reader.tok,c).run(samples,challenge=False)
        for x,y in zip(samples,preds[tag],strict=True):
            y.update(case_id=x["case_id"],routing_input=router_question_core(x["text"]) if x["read"] else x["text"])
    R.emit(root/"open_stress_pred.json",preds)
    payload=R.read(root/"cold_input/interact_jobs.json")
    bank={int(k):t for k,t in R.load_file(root/"cold_input/interact_states.safetensors").items()}
    out,_=signals(reader,payload["jobs"],payload["notes"],bank)
    R.emit(root/"cold_preds.json",dict(signals=out))
    cn=R.read(root/"cold_input/c_open.json")
    notes=R.read(root/"cold_input/open_notes.json")
    prompts=[S.evidence_prompt(x["question"],t) for x,t in zip(cn,notes,strict=True)]
    with D.attach_read(reader.model,reader.mm,None):
        R.emit(root/"cn_pred.json",M14.generate(reader.model,reader.tok,c,prompts,S.SYSTEM_PROMPT,32))
@torch.no_grad()
def cold(root,p):
    blocked=C10.block_paths([root/"interact_trace.json",root/"interact_hot.json"])
    for f in [root/"private/episodes.json", H.NINE/"private/full.json", THIRTEEN/"case_scores.json",root/"hot_ref.json"]:
        try:
            f.open("rb").close()
        except PermissionError:
            blocked.append(f.name)
        else:
            raise AssertionError("cold guard failed")
    reader=Reader(root,p,attach_writer=False)
    before=reader.fingerprint()
    stats={}
    for k in p["counts"]:
        state=W.bank(root,k)
        source=R.read(root/f"cold_input/{k}.json")
        qs,dirs,notes=map(source.get,("queries","dirs","notes"))
        with mounted(reader,router(root,p["config"]),True),R.timing(reader.tok.device,rt:={}):
            raw=SlotRouter(reader.model,reader.tok,p["config"]).run([
                dict(keys=list(dirs[q["row"]][LEARN]),text=q["question"],read=True) for q in qs])
        for q,r in zip(qs,raw,strict=True):
            r["routing_input"]=router_question_core(q["question"])
        selected=[resolve(q,dirs[q["row"]],r) for q,r in zip(qs,raw,strict=True)]
        # Only exact (same question, same immutable slot) requests can share an answer.
        req={}
        for mode in MODES:
            for q,choices in zip(qs,selected,strict=True):
                r=choices[mode]
                if r["index"] is not None:
                    r["rid"]=req.setdefault((q["question"],r["index"]),len(req))
        jobs=list(req)
        out,times=signals(reader,jobs,notes["writer"],state)
        lazy={}
        stats[k]=dict(router=rt,paired=times,lazy=lazy)
        R.emit(root/f"{k}_pred.json",dict(router=raw,selected=selected,signals=out))
        del state
        print("COLD",k,len(jobs),flush=True)
    blind_open(root,p,reader)
    require(before==reader.fingerprint(),"cold mutation")
    R.emit(root/"cold_summary.json",dict(banks=stats,frozen=before,private_open_blocked=True,blocked=blocked))

METHODS=("note","memkv",*DUAL,"safe_v1")
COMPARE=[mode+"/"+m for mode in (LEARN,FLAT) for m in METHODS]
def records(root):
    full=iter(R.read(root/"private/full.json"))
    rows=[]
    for bank,eps in grouped(R.read(root/"private/episodes.json")).items():
        pred=R.read(root/f"{bank}_pred.json")
        src=R.read(root/f"cold_input/{bank}.json")
        answers=[q for ep in eps for q in ep["questions"]]
        for i,(q,ref,s) in enumerate(zip(answers,src["queries"],pred["selected"],strict=True)):
            e=eps[ref["row"]]
            g=q["gold"]
            routes={mode:z["key"] for mode,z in s.items()}
            metrics=dict(router_exact=int(routes[LEARN]==q["key"]),raw_exact=int(pred["router"][i]["text"]==q["key"]))
            if g is not None:
                metrics["FullComp"]=T.em(next(full),g)
            for mode,route in s.items():
                if "rid" not in route:
                    for m in METHODS:
                        metrics[mode+"/"+m]=int(g is None and route["key"]==q["key"])
                    continue
                j=route["rid"]
                r=pred["signals"][j]
                if mode==FLAT:
                    routes["flat_sym"]="ASK" if r["interactive"]=="ASK_CLARIFY" else "ANSWER"
                for m,y in {"note":r["note_answer"],"memkv":r["mem_answer"],
                            **{a:L.outcome(r,b) for a,b in r["actions"].items()}}.items():
                    metrics[mode+"/"+m]=T.em(y,g) if g is not None else 0
                if g:
                    for tag in ("writer",):
                        metrics[mode+"/"+tag+"_gold_present"]=int(g in src["notes"][tag][route["index"]])
            rows.append(dict(bank=bank,pair=e["pair"],side=e["side"],shape=q["shape"],target=q["key"],
                             answerable=g is not None,routes=routes,metrics=metrics))
    require(next(full,None) is None,"surplus reference")
    return rows

def interaction_records(root):
    cases = R.read(root / "private/cases.json")
    trace = R.read(root / "interact_trace.json")["rows"]
    plan = R.read(root / "cold_input/interact_jobs.json")["plan"]
    sigs = R.read(root / "cold_preds.json")["signals"]
    hot = R.read(root / "interact_hot.json")
    require(len(hot) > 0 and hot == sigs[:len(hot)], "hot/cold mismatch")

    def ev(jid, gold, mode="safety_only_sym"):
        if jid is None or gold is None:
            return 0 if (jid is None and gold is not None) else None
        return T.em(ans_of(sigs[jid], mode), gold)

    scored = []
    for c_row, tr, pl in zip(cases, trace, plan, strict=True):
        m = dict(cid=c_row["cid"], path=c_row["path"], bank=c_row["bank"],
                 pair=c_row["pair"], side=c_row["side"], control=c_row["control"])
        trig = tr["trigger"]
        m["trigger_sym"] = int(trig["trigger_sym"])
        m["trigger_05b"] = int(trig["trigger_05b"])
        m["no_wb_note"] = ev(pl["no_wb"], c_row["gold"], "note")
        m["no_wb_sym"] = ev(pl["no_wb"], c_row["gold"], "safety_only_sym")
        if not c_row["control"]:
            for tag in ("clarify", "bare", "bare07"):
                m[f"valid_{tag}"] = int(tr["sim"][tag]["valid"])
                m[f"reason_{tag}"] = tr["sim"][tag]["reason"]
                m[f"len_{tag}"] = len(tr["asks"][tag])
            m["byst_init_sym"] = ev(pl.get("byst_init"), c_row["bystander_gold"], "safety_only_sym")
            m["comp_init_note"] = ev(pl.get("comp_init"), c_row["component_gold"], "note")
            for tag in ("clarify", "bare"):
                for cond in ("own", "donor"):
                    v = pl["variants"][f"{tag}_{cond}"]
                    g = c_row["gold"] if cond == "own" else c_row["donor_gold"]
                    m[f"{tag}_{cond}_note"] = ev(v["target"], g, "note")
                    m[f"{tag}_{cond}_sym"] = ev(v["target"], g, "safety_only_sym")
                    # Real end-to-end triggered (only asks if SlotRouter v3.1 / SafeSym v2 actually triggered!)
                    if cond == "own":
                        m[f"e2e_sym_{tag}_own"] = m[f"{tag}_own_sym"] if m["trigger_sym"] else m["no_wb_sym"]
                        m[f"e2e_05b_{tag}_own"] = m[f"{tag}_own_sym"] if m["trigger_05b"] else m["no_wb_sym"]
                    if c_row["bystander_gold"] is not None:
                        m[f"{tag}_{cond}_byst_sym"] = ev(v["bystander"], c_row["bystander_gold"], "safety_only_sym")
                    if c_row["component_gold"] is not None:
                        cg = c_row["component_gold"] if cond == "own" else (c_row["donor_gold"].split("/")[-1] if "/" in str(c_row["donor_gold"]) else c_row["donor_gold"])
                        m[f"{tag}_{cond}_comp_note"] = ev(v["component"], cg, "note")
                    # Check writeback factual presence on S4a (where 1.7B reader has known sycophancy floor)
                    if c_row["bank"] == "S4a_action":
                        m[f"{tag}_{cond}_note_has_prohib"] = int("避用" in v["note"] or "禁" in v["note"] or "过敏" in v["note"])
        scored.append(m)


    return scored


def paired(pairs,seed):
    # Sample whole mirror pairs within bank. Singles for unpaired datasets.
    blocks=defaultdict(lambda:defaultdict(list))
    for bank,pair,a,b in pairs:
        blocks[bank][pair].append(a-b)
    if not pairs:return None
    rng=np.random.default_rng(seed)
    draws=np.zeros((10000,2))
    for groups in blocks.values():
        arr=np.array([[sum(v),len(v)] for v in groups.values()])
        for j in range(0,10000,500):
            ids=rng.integers(len(arr),size=(500,len(arr)))
            draws[j:j+500]+=arr[ids].sum(1)
    return dict(n=len(pairs),current=float(np.mean([r[2] for r in pairs])),baseline=float(np.mean([r[3] for r in pairs])),
                delta=float(np.mean([a-b for _,_,a,b in pairs])),ci95=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist())

def raw_scores(root):
    rows=records(root)
    ix=R.read(root/"private/indices.json")
    for folder in (THIRTEEN,FOURTEEN):
        ref=R.read(folder/"case_scores.json")
        for r,i in zip(rows,ix,strict=True):
            y=ref[i]
            require(all(r[k]==y[k] for k in ("bank","pair","side","target","answerable","shape")),"legacy alignment")
            r["metrics"][folder.name]=y["metrics"][LEARN+"/safety_only_sym"]
    gold=R.read(root/"private/open_stress_gold.json")
    pred=R.read(root/"open_stress_pred.json")
    stress=[]
    for x,g,a,b in zip(R.read(root/"cold_input/open_stress.json"),gold,pred["v3"],pred["v31"],strict=True):
        require(x["case_id"]==g["case_id"]==a["case_id"]==b["case_id"],"open ids")
        metrics={}
        for tag,y in (("v3",a),("v31",b)):
            require(y["routing_input"]==(router_question_core(x["text"]) if x["read"] else x["text"]),"routing text")
            metrics[tag+"_raw"]=int(y["text"]==g["gold"])
            metrics[tag+"_norm"]=int(SlotRouter.normalized(y["text"],x["keys"],x["read"])==g["gold"])
        stress.append(dict(bank=x["bank"],pair=x["case_id"],metrics=metrics))
    cn=[]
    prev=R.read(FOURTEEN/"cn_pred.json")
    for x,y in zip(R.read(root/"private/c_open_gold.json"),R.read(root/"cn_pred.json"),strict=True):
        i=x["case_id"]
        vals={}
        for tag,pred in (("v61",y),("v6",prev["v6_80b"][i]),("v51",prev["v51_80b"][i])):
            a,b=M14.norm(pred["text"]),M14.norm(x["answer"])
            vals.update({tag+"_em":int(a==b),tag+"_contain":M14.contain(pred["text"],x["answer"]),tag+"_f1":M14.f1(a,b)})
        cn.append(dict(bank=x["bank"],pair=i,metrics=vals))
    prior={x["cid"]:x for x in R.read(TEN/"case_scores.json")}
    loop=[]
    for r in interaction_records(root):
        y=prior[r["cid"]]
        require(all(y[k]==r[k] for k in ("bank","pair","side","path","control")),"10 align")
        keys=["trigger_sym","no_wb_sym","valid_clarify","clarify_own_sym","clarify_donor_sym","e2e_sym_clarify_own","byst_init_sym","clarify_own_byst_sym"]
        r["metrics"]={k:r[k] for k in keys if r.get(k) is not None}
        r["metrics"].update({"10_"+k:y[k] for k in keys if y.get(k) is not None})
        loop.append(r)
    return dict(legacy=rows,router=stress,cn=cn,interaction=loop)

def summarize(raw,boot=paired):
    result={}
    for zone,rows in raw.items():
        groups=defaultdict(list)
        for r in rows:
            groups[r["bank"]].append(r)
            if zone=="legacy":groups[r["bank"]+"/"+r["shape"]].append(r)
            if zone=="interaction":
                groups["ALL_CTRL" if r["control"] else "ALL_GAPS"].append(r)
                groups[r["path"]].append(r)
            else:groups["ALL"].append(r)
        if zone=="legacy":
            contrasts=[(LEARN+"/safety_only_sym",x) for x in (THIRTEEN.name,FOURTEEN.name,ORACLE+"/safety_only_sym",LEARN+"/safe_v1")]
        elif zone=="router":contrasts=[("v31_"+s,"v3_"+s) for s in ("raw","norm")]
        elif zone=="cn":contrasts=[("v61_"+s,b+"_"+s) for s in ("em","contain","f1") for b in ("v51","v6")]
        else:contrasts=[(k,"10_"+k) for k in ("trigger_sym","e2e_sym_clarify_own","clarify_own_sym","clarify_donor_sym","clarify_own_byst_sym")]
        result[zone]={}
        for group,sub in groups.items():
            columns=defaultdict(list)
            for r in sub:
                for k,v in r["metrics"].items():columns[k].append(v)
            ci={}
            for a,b in contrasts:
                pairs=[(r["bank"],r["pair"],r["metrics"][a],r["metrics"][b]) for r in sub if {a,b}<=r["metrics"].keys()]
                if pairs:ci[a+" - "+b]=boot(pairs,BOOT[zone])
            result[zone][group]=dict(n=len(sub),means={k:float(np.mean(v)) for k,v in columns.items()},paired=ci)
    return result

def score(root,p):
    hot=R.read(root/"hot_ref.json")
    require(len(hot)==64 and hot==R.read(root/f"{HOT_BANK}_pred.json")["signals"][:64],"hot/cold")
    raw=raw_scores(root)
    R.emit(root/"case_scores.json",raw)
    R.emit(root/"result.json",dict(zones=summarize(raw),bootstrap=BOOT,hot_cold=dict(exact=64,max_abs=0.),
           detection=A.detection(raw["legacy"]),write_accuracy=A.write_accuracy(root),raw_detection=H.raw_detection(root)))
    print("SCORE_OK",list(map(len,raw.values())),"hot/cold=64/64 max_abs=0.0")
def stage(root,phase,tiny,device):
    blind=phase=="cold-eval"
    if blind:
        W.blind(root)
    protected=blind or phase=="interact"
    prior={name:W.verify_stage(root,name,protected) for name in PHASES[:PHASES.index(phase)]}
    if prior:
        known={k for m in prior.values() for k in m["files"]}|{name+".manifest.json" for name in prior}
        require(known=={x.relative_to(root).as_posix() for x in root.rglob("*") if x.is_file()},"unsealed/partial stage")
    if phase=="prepare":
        require(not root.exists(),"new run required")
    else:
        require(not (root/f"{phase}.manifest.json").exists(),"already completed")
        p=R.read(root/"protocol.json")
        require(p["experiment"]=="1.7B-15" and p["scripts"]==scripts() and p["assets"]==pins(protected)
                and p["config"]==config(p["config"]["tiny"]),"seal")
        require(p["model_files"]==R.model_manifest(Path(p["model_dir"])),"model files")
        require(not tiny or p["config"]["tiny"],"cannot force tiny inside official run")
        tiny=p["config"]["tiny"]
    require(device in (None,"cpu" if tiny else "cuda"),"device mismatch")
    if tiny:
        torch.set_num_threads(1)
    start=time.perf_counter()
    if phase=="prepare":
        prepare(root,config(tiny))
        p=R.read(root/"protocol.json")
    else:
        {"train-components":train,"write":write,"interact":interact,"cold-eval":cold,"score":score}[phase](root,p)
    require(pins(blind or phase=="interact")==p["assets"] and R.model_manifest(Path(p["model_dir"]))==p["model_files"],"frozen mutation")
    require(R.digest(v51(root,p["config"]))==p["writer_sha256"],"writer changed")
    require(R.digest(start_router(root,p["config"]))==p["router_sha256"],"router drift")
    known={f for v in prior.values() for f in v["files"]}
    files=[f for f in sorted(root.rglob("*")) if f.is_file() and not f.name.endswith(".manifest.json")
           and f.relative_to(root).as_posix() not in known]
    require(files,"empty stage")
    R.emit(root/f"{phase}.manifest.json",dict(phase=phase,pid=os.getpid(),seconds=time.perf_counter()-start,
           previous={k:R.digest(root/f"{k}.manifest.json") for k in prior},files=R.hashes(root,files)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=(*PHASES,"all"),required=True)
    parser.add_argument("--tiny",action="store_true")
    parser.add_argument("--device",choices=("cpu","cuda"))
    parser.add_argument("--run-dir",type=Path,required=True)
    args=parser.parse_args()
    root=args.run_dir.resolve()
    require(root.parent==T.RUNS and "1.7B-15" in root.name and not root.name.startswith("_stage"),"new 15 run only")
    if args.phase=="all":
        for phase in PHASES:
            subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),"--phase",phase,"--run-dir",str(root)]
                           +(["--tiny"] if args.tiny else [])+(["--device",args.device] if args.device else []),check=True)
        return
    R.libraries()
    stage(root,args.phase,args.tiny,args.device)


if __name__=="__main__":
    main()

