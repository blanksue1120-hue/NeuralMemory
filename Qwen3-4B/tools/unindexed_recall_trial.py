"""Retrieve a frozen 8-bit Qwen memory from a natural reference with no supplied target slot."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import itertools
import json
from pathlib import Path
import random
import re
from time import perf_counter

import numpy as np
from safetensors.torch import load_file,save_file
from one_question_trial import init_model,inputs,metadata,torch
from memory_trial import dump,read,digest
from record_activation_trial import answer,blocks,envelope,norm
from record_codec_trial import encode,unpack
from record_layer_transfer import read_memory

TOPICS={
 "dev":[("观星笔记","夜里抬头辨认星座的那份资料"),("剪纸小册","拿剪刀把红纸剪出花样的那本"),
        ("园艺札记","教阳台种花的册子"),("茶道周报","讲冲泡茶叶的那份周刊"),
        ("陶艺图集","用泥捏器皿的那套图")],
 "test":[("木偶戏册","靠提线让小人登台演出的那本"),("皮影戏册","隔着白幕让剪影动起来的那本"),
         ("风筝手册","用线把纸鸢送上天的那份"),("帆船手册","张开船帆借风航行的那份"),
         ("折纸手册","把方纸折成小船和纸鹤的那本")]}
OWNERS={"dev":["蒋蕾","蒋蕊","路简","路笛","曹静"],
        "test":["顾晴","顾清","沈栗","沈粟","邹禾"]}
TEST_SEED=61231
METHODS=("dense","lex","matched")
LOADS=(1,4,16)
QUESTIONS=("这位订户选定的版式名称是什么？","订户指定的收件昵称是什么？")
UNKNOWN="未知"


def names(rng):
    stems=[a+b for a in "雪棕碧苍枣苍浅绯素金" for b in "荻芋柚苔楠芹桦栎堇葛"]
    stems=sorted(set(stems));rng.shuffle(stems)
    return iter(stems)


def unique_id(rng):
    return f"{rng.getrandbits(64):016x}"


def make(split,num,seed):
    cards=[];docs=[];answers=[];tasks=[];gold=[];views={}
    pool=TOPICS[split];people=OWNERS[split];rng=random.Random(seed)
    for block in range(num):
        owner=people[:4].copy();topics=pool[:4].copy()
        rng.shuffle(owner);rng.shuffle(topics)
        words=names(rng)
        order=list(itertools.product(range(2),repeat=2));rng.shuffle(order)
        tail=[(i,j) for i,j in itertools.product(range(4),repeat=2) if (i,j) not in order]
        rng.shuffle(tail);order+=tail
        slots=[];coords={}
        for i,j in order:
            fmt=next(words)+"版";nick=next(words)+"客"
            slot=len(cards);slots.append(slot);coords[i,j]=slot
            person=owner[i];topic=topics[j][0]
            cards.append(dict(owner=person,topic=topic))
            body=f"{person}的{topic}交班：本人选的版式叫{fmt}，收件昵称是{nick}。"
            docs.append(body);answers.append([fmt,nick])
        for size in LOADS:
            view=f"{split}-{block}-{size}"
            live=slots[:size].copy();rng.shuffle(live);views[view]=live
            picks=slots[:size] if size<=4 else [coords[i,(i+block)%4] for i in range(4)]
            def add(cue,truth,kind):
                tasks.append(dict(id=unique_id(rng),view=view,cue=cue))
                gold.append(dict(slot=truth,kind=kind))
            for s in picks:
                c=cards[s];p=c["owner"];t=c["topic"];par=next(x[1] for x in topics if x[0]==t)
                if split=="dev":
                    add(f"我找{p}那份《{t}》。",s,"literal")
                    add(f"给{p}做的，{par}。",s,"paraphrase")
                else:
                    add(f"想核一下{p}的《{t}》。",s,"literal")
                    add(f"给{p}交接的，{par}。",s,"paraphrase")
            p=cards[picks[0]]["owner"]
            add(f"给{p}交接的，{pool[4][1]}。",None,"absent_topic")
            add(f"给{people[4]}交接的，{topics[0][1]}。",None,"absent_owner")
            if size>1:
                add(f"我想找{p}手里那一份，项目名我想不起来。",None,"ambiguous")
    return cards,docs,answers,tasks,gold,views


def grams(text):
    clean="".join(re.findall(r"[\u3400-\u9fffA-Za-z0-9]",text))
    return Counter(list(clean)+[clean[i:i+2] for i in range(len(clean)-1)])


def cosine(a,b):
    overlap=sum(n*b[k] for k,n in a.items())
    return overlap/(sum(n*n for n in a.values())*sum(n*n for n in b.values()))**.5


@torch.inference_mode()
def dense_features(qwen,texts):
    texts=list(dict.fromkeys(texts));out={}
    for start in range(0,len(texts),20):
        batch=texts[start:start+20]
        tok=qwen.tokenizer(batch,return_tensors="pt",padding=True).to("cuda")
        h=qwen.model.model(**tok,output_hidden_states=True,use_cache=False).hidden_states[18].float()
        mean=(h*tok.attention_mask[:,:,None]).sum(1)/tok.attention_mask.sum(1)[:,None]
        h=torch.nn.functional.normalize(mean,dim=1).cpu()
        out.update(zip(batch,h,strict=True))
    return out


@torch.inference_mode()
def score_pairs(qwen,pairs):
    pairs=list(dict.fromkeys(pairs));out={}
    vocab=[qwen.tokenizer.encode(x,add_special_tokens=False) for x in ("是","否")]
    assert all(len(v)==1 for v in vocab)
    for start in range(0,len(pairs),16):
        batch=pairs[start:start+16]
        msgs=[[dict(role="system",content="判断一段请求是否明确指向候选主题。具体含义一致即可。只提到人、意思模糊或是不同事物，回答否。只答是或否。"),
               dict(role="user",content=f"请求原文：{cue}\n候选主题：{topic}")] for cue,topic in batch]
        tok=inputs(qwen,msgs)
        logits=qwen.model(**tok,use_cache=False,logits_to_keep=1).logits[:,-1,[v[0] for v in vocab]].float()
        out.update(zip(batch,(logits[:,0]-logits[:,1]).cpu().tolist(),strict=True))
    return out


def rank_all(qwen,cards,docs,tasks,views):
    # Lex is a separate full-text baseline. The two neural strategies use only the public address.
    addr=[v["owner"]+"的"+v["topic"] for v in cards]
    embeds=dense_features(qwen,addr+[q["cue"] for q in tasks])
    lexical=[grams(t) for t in docs]
    pairs=[(q["cue"],cards[s]["topic"]) for q in tasks for s in views[q["view"]]
           if cards[s]["owner"] in q["cue"]]
    matches=score_pairs(qwen,pairs)
    all_rows=[]
    for q in tasks:
        cue=q["cue"];eligible=views[q["view"]];g=grams(cue)
        scores=dict(dense=[(s,float(embeds[cue]@embeds[addr[s]])) for s in eligible],
                    lex=[(s,cosine(g,lexical[s])) for s in eligible],
                    matched=[(s,matches[cue,cards[s]["topic"]]) for s in eligible if cards[s]["owner"] in cue])
        all_rows.append({a:sorted(v,key=lambda x:-x[1]) for a,v in scores.items()})
    return all_rows


def choose(ranking,threshold,margin):
    if not ranking or ranking[0][1]<threshold:return None
    if len(ranking)>1 and ranking[0][1]-ranking[1][1]<=margin:return None
    return ranking[0][0]


def calibrate(rows,labels):
    by_kind={k:[i for i,g in enumerate(labels) if g["kind"]==k] for k in sorted({g["kind"] for g in labels})}
    settings={}
    for arm in METHODS:
        if arm=="matched":
            thresholds=(-8,-4,0,2,4,8,12);margins=(0,.5,2,4,8)
        elif arm=="lex":
            thresholds=(0,.05,.1,.15,.2,.3,.4);margins=(0,.01,.03,.06,.1)
        else:
            thresholds=(0,.25,.4,.55,.65,.75,.85,.9);margins=(0,.005,.015,.03,.06)
        best=None
        for t,m in itertools.product(thresholds,margins):
            pred=[choose(row[arm],t,m) for row in rows]
            rates=[sum(pred[i]==labels[i]["slot"] for i in ix)/len(ix) for ix in by_kind.values()]
            rank=(sum(rates)/len(rates),min(rates),-t,-m)
            if best is None or rank>best[0]:best=(rank,[t,m])
        settings[arm]=best[1]
    return settings


@torch.inference_mode()
def store_bodies(qwen,bodies,path):
    head,_=envelope(qwen,"");parts=[]
    for start in range(0,len(bodies),8):
        ids=torch.tensor([head+blocks(qwen,b) for b in bodies[start:start+8]],device="cuda")
        h=qwen.model.model(input_ids=ids,output_hidden_states=True,use_cache=False).hidden_states[6]
        parts.append(h[:,len(head):].cpu())
    save_file(encode(torch.cat(parts),8),path)


def prepare(root):
    root.mkdir(parents=True,exist_ok=False);start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),seeds=[61121,TEST_SEED],dev_worlds=4,test_worlds=12,
        design="One isolated agent workspace per world, same 4 recipients x 4 topics, nested loads 1/4/16. New topic families, names and positive query phrasing in test. On each public natural reference select a record once before seeing either field question. Negative cases include missing owner, absent topic of a known owner, or multiple topics with no distinguishing detail. Semantic labels and names are provided at ingestion; no target number in query. Counterbalance random insertion/list order; only eligible view supplied. No weight training.",
        methods="Frozen layer-18 mean hidden cosine on visible address; character unigram/bigram cosine on stored full source text; authenticated-name spelling match to public cue then frozen Qwen scores semantic topic match. Development only tunes absolute and margin rejection thresholds, maximizing equal mean of five query classes. Fixed controls oracle, random eligible slot, adjacent same-person or nearest available peer, blank. Full-text baseline constraint: same maximum memory bytes as neural arm; retain actual input text bytes without padding. Both neural methods use separate address metadata; report overhead and sample counts.",
        gates="At load 16: >=80% retrieval for EACH literal and paraphrase, >=80% correct reject for EACH of three negatives, and >=75% both names exactly recalled among all answerable queries. Same native greedy decoder vs oracle and full-text retrieval. Two questions per reference not independent. Equal weight by world for paired interval. Post-hoc contamination: another record's or another field's name counts as wrong. Rejection externally returns 未知; native blank independently measured."))
    qwen=init_model()
    cards,docs,_,tasks,gold,views=make("dev",4,61121)
    rankings=rank_all(qwen,cards,docs,tasks,views)
    settings=calibrate(rankings,gold)
    dump(root/"dev.json",dict(tasks=tasks,gold=gold,rankings=rankings,settings=settings))
    cards,docs,values,tasks,gold,views=make("test",12,TEST_SEED)
    store_bodies(qwen,docs,root/"episodes.safetensors")
    dump(root/"cards.json",cards);dump(root/"text_store.json",docs);dump(root/"views.json",views)
    dump(root/"questions.json",tasks);dump(root/"scoring_only.json",dict(values=values,gold=gold))
    dump(root/"settings.json",settings)
    dump(root/"write_runtime.json",dict(seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30,
         codec_file_bytes=(root/"episodes.safetensors").stat().st_size,utf8_source_bytes=sum(len(s.encode()) for s in docs),
         public_card_bytes=len(json.dumps(cards,ensure_ascii=False,separators=(",",":")).encode()),
         dense_fp32_key_bytes=len(cards)*qwen.model.config.hidden_size*4))


def retrieve(root):
    if (root/"commit.json").exists():raise FileExistsError("committed")
    qwen=init_model();cards=read(root/"cards.json");docs=read(root/"text_store.json")
    tasks=read(root/"questions.json");views=read(root/"views.json");settings=read(root/"settings.json")
    ranks=rank_all(qwen,cards,docs,tasks,views)
    picks=[{a:choose(row[a],*settings[a]) for a in METHODS} for row in ranks]
    dump(root/"ranking.json",ranks);dump(root/"commit.json",picks)


def common_read(qwen,memory, requests, texts=None):
    # Cache identical (slot, field) calls only; address selection has already been committed.
    keys=sorted({(s,f) for s,f in requests if s is not None})
    jobs=[dict(question=QUESTIONS[f],mem=s) for s,f in keys]
    if texts is None:
        outs=read_memory(qwen,jobs,6,memory)
    else:
        outs=answer(qwen,[dict(j,body=texts[j["mem"]]) for j in jobs])
    return dict(zip(keys,outs,strict=True))


def probe(root):
    if (root/"outputs.json").exists():raise FileExistsError("completed")
    qwen=init_model();questions=read(root/"questions.json");views=read(root/"views.json")
    cards=read(root/"cards.json");docs=read(root/"text_store.json");picks=read(root/"commit.json")
    truth=read(root/"scoring_only.json")["gold"]
    rng=random.Random(61307)
    for q,p,g in zip(questions,picks,truth,strict=True):
        slots=views[q["view"]];s=g["slot"]
        others=[i for i in slots if i!=s]
        near=[i for i in others if s is not None and cards[i]["owner"]==cards[s]["owner"]]
        p.update(oracle=s,coin=rng.choice(slots),near=(near or others or [None])[0],blank=None)
    memory=unpack(load_file(root/"episodes.safetensors"),8)
    requests=[(s,f) for p in picks for s in p.values() for f in (0,1)]
    neural=common_read(qwen,memory,requests)
    textual=common_read(qwen,None,requests,docs)
    blank=answer(qwen,[dict(question=q) for q in QUESTIONS])
    out=[]
    for p in picks:
        row={}
        for a,s in p.items():
            table=textual if a=="lex" else neural
            row[a]=dict(slot=s,text=[table[s,f] for f in (0,1)] if s is not None else (blank if a=="blank" else [UNKNOWN]*2))
        for a,source in (("full_oracle","oracle"),("selected_text","matched")):
            s=p[source];row[a]=dict(slot=s,text=[textual[s,f] for f in (0,1)] if s is not None else [UNKNOWN]*2)
        out.append(row)
    dump(root/"outputs.json",out)
    dump(root/"blank.json",blank)


def summarize(root):
    if (root/"result.json").exists():raise FileExistsError("scored")
    qs=read(root/"questions.json");s=read(root/"scoring_only.json");rows=read(root/"outputs.json")
    views=read(root/"views.json");stats=defaultdict(Counter);contrasts=defaultdict(lambda:defaultdict(list))
    for q,g,r in zip(qs,s["gold"],rows,strict=True):
        view=q["view"];world,size=view.rsplit("-",1);slot=g["slot"]
        target=s["values"][slot] if slot is not None else [UNKNOWN]*2
        foreign={v for i in views[view] if i!=slot for v in s["values"][i]}
        for arm,z in r.items():
            texts=list(map(norm,z["text"]))
            x=stats["/".join((size,arm,g["kind"]))]
            x["n"]+=1;x["address"]+=int(z["slot"]==slot);x["both"]+=int(texts==target)
            x["reject"]+=int(z["slot"] is None)
            x["foreign"]+=int(any(t in foreign for t in texts))
            if slot is not None:
                contrasts[size,arm][world].append(int(texts==target))
    from one_question_trial import paired_interval
    delta={}
    for (size,arm),values in contrasts.items():
        ref=contrasts[size,"coin"]
        delta[size+"/"+arm]=paired_interval([np.mean(v)-np.mean(ref[w]) for w,v in values.items()])
    gate={}
    for arm in METHODS:
        a=[stats[f"16/{arm}/{k}"] for k in ("literal","paraphrase","absent_topic","absent_owner","ambiguous")]
        gate[arm]=all(x["address"]>=.8*x["n"] for x in a) and sum(x["both"] for x in a[:2])>=.75*sum(x["n"] for x in a[:2])
    dump(root/"result.json",dict(stats=stats,delta_vs_coin=delta,gate=gate,settings=read(root/"settings.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("phase",choices=("prepare","retrieve","probe","score"))
    p.add_argument("root",type=Path);a=p.parse_args()
    {"prepare":prepare,"retrieve":retrieve,"probe":probe,"score":summarize}[a.phase](a.root)
