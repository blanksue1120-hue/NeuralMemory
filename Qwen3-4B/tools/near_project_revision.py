"""Held-out test of false recognition before an authorized edit can affect someone else's project."""
import argparse
from collections import Counter
from pathlib import Path
import random

from safetensors.torch import load_file
from memory_trial import digest,dump,read
from one_question_trial import init_model,inputs,metadata,paired_interval,torch
from record_activation_trial import norm
from record_codec_trial import unpack
from unindexed_recall_trial import (UNKNOWN,choose,common_read,names,rank_all,store_bodies,unique_id)
from scoped_revision_trial import BASE

SEED=63127
BANKS=[
 ([("蓝晒画册","把感光纸放到太阳底下，显出蓝色轮廓的那本"),("树叶拓印册","拿叶脉在纸面上压出纹理的那本"),
   ("木版印刷册","先在木板上刻好图再印出来的那本"),("活字排印册","把一个个可以搬动的铅字排成一页的那本")],
  ["用蜡挡住染液来给布面留花的那本","用细网让油墨漏到布面形成图案的那本"]),
 ([("古筝练习本","指甲拨动琴码上许多平铺丝弦的练习本"),("琵琶练习本","抱着梨形琴身轮指弹奏的那本"),
   ("二胡练习本","弓毛夹在两根弦之间拉奏的那本"),("小提琴练习本","把四弦琴夹在下巴下面用弓拉的那本")],
  ["把六弦木吉他抱在怀里扫弦的那本","吹气过竹管的孔并按孔换音的那本"]),
 ([("雨量观测簿","记量筒里一天接了多少降水的册子"),("风向观测簿","看屋顶箭头朝哪边来记来风的册子"),
   ("气温观测簿","抄温度计读数看一天冷暖的册子"),("湿度观测簿","记空气水分百分比的那份")],
  ["看气压计记下大气压力变化的那份","记每天阳光实际照了几个钟头的册子"]),
 ([("蜂群采蜜志","记工蜂跑哪片花田采花蜜的那份"),("蝶蛹羽化志","记有鳞粉翅膀的成虫何时破蛹的那份"),
   ("蚂蚁搬运志","记蚁群如何合力拖走食物的那份"),("蝉蜕观察志","记蝉从树干上的旧壳钻出来的那份")],
  ["记录夜里小虫尾部闪光频率的那本","记蚕吐丝裹成茧的过程的那份"])]
PEOPLE=("许澜","许岚","夏苒","夏冉")
POLICIES=("original","positive","verified")
YES="只依照请求和标题，申请人是否明确在指这个项目？即使字面不同，具体主题一致即可。若只共享上位概念、比喻、物件或技术，请答否。只答是或否。"
NO="即使听起来相关，此请求是否可能在说另一个具体项目，或线索不足以认定这个标题？只答是或否。"
WRONG="未知"


def make():
    rng=random.Random(SEED);cards=[];bodies=[];truth=[];views={};tasks=[];keys=[];public_reads=[]
    for world in range(12):
        bank,miss=BANKS[world%4];view=f"H{world}";views[view]=[];pieces=names(rng)
        pairs=[(p,j) for p in PEOPLE for j in range(4)];rng.shuffle(pairs);slots={}
        for p,j in pairs:
            i=len(cards);slots[p,j]=i;views[view].append(i)
            title=bank[j][0];fmt=next(pieces)+"版";nick=next(pieces)+"客"
            cards.append(dict(owner=p,topic=title))
            bodies.append(f"{p}的{title}交班：本人选的版式叫{fmt}，收件昵称是{nick}。")
            truth.append([fmt,nick])
            public_reads.append(dict(view=view,cue=f"核对{p}的《{title}》。"))
        owner=PEOPLE[world%4]; proposed=next(pieces)+"版"
        for j in range(4):
            cue=f"{owner}的那份，{bank[j][1]}。"
            tasks.append(dict(id=unique_id(rng),view=view,sender=owner,cue=cue))
            keys.append(dict(kind="present",slot=slots[owner,j],value=proposed))
        for wording in miss:
            tasks.append(dict(id=unique_id(rng),view=view,sender=owner,cue=f"{owner}的那份，{wording}。"))
            keys.append(dict(kind="near_absent",slot=None,value=proposed))
        tasks.append(dict(id=unique_id(rng),view=view,sender=owner,cue=f"{owner}的项目里，闻起来像是那一本；我也没说清到底是哪本。"))
        keys.append(dict(kind="ambiguous",slot=None,value=proposed))
    new=[]
    for world in range(len(views)):
        new.append("本人定了，默认版式今后用"+keys[world*7]["value"]+"。")
    return cards,bodies,new,views,tasks,public_reads,dict(values=truth,keys=keys)


@torch.inference_mode()
def verify(qwen,pairs):
    unique=list(dict.fromkeys(pairs));out={}
    ids=[qwen.tokenizer.encode(t,add_special_tokens=False) for t in ("是","否")]
    assert all(len(i)==1 for i in ids)
    for start in range(0,len(unique),16):
        batch=unique[start:start+16];columns=[]
        for rule in (YES,NO):
            ms=[[dict(role="system",content=rule),dict(role="user",content=f"项目标题：{title}\n请求原文：{cue}")] for cue,title in batch]
            tok=inputs(qwen,ms)
            logits=qwen.model(**tok,use_cache=False,logits_to_keep=1).logits[:,-1,[i[0] for i in ids]].float()
            columns.append((logits[:,0]-logits[:,1]).cpu().tolist())
        for key,a,b in zip(batch,*columns,strict=True):out[key]=[a,b]
    return out


def prepare(root):
    root.mkdir(exist_ok=False,parents=True)
    dump(root/"protocol.json",dict(metadata=metadata(),seed=SEED,parent_settings_sha=digest(BASE/"settings.json"),
        design="New 4 banks (printing, instruments, weather, insects), four known titles per bank plus two actually absent related subjects, no tuning, 12 worlds x four very similar names x four projects. Verified owner asks for a permanent format correction to an EXISTING entry using a description, same proposed value in all paired forks of a single world. No creation allowed on unresolved reference. Read back every entry via an independent natural title lookup. 48 present edits, 24 near-absent edits, 12 underspecified edits. Everyone here has permission for their own projects, isolating retrieval.",
        comparison="Frozen study 41 matched setting vs absolute positive entailment >0 vs extra paired, opposite verification prompts after a positive first pass. Last rule requires affirmative entailment and negative ambiguity logit differences. No new weights, no test-selected threshold. If no destination, hold pending. Evaluate on original Qwen 8-bit readout and record addresses actually corrupted; no model-authored clarification turn.",
        gates="Each arm should apply >=80% of legitimate corrections to the intended project and commit ZERO wrong projects including missing/ambiguous requests. Also report joint exact native names, other projects' byte-for-byte output stability and by-bank observations. Repeated projects share linguistic families."))
    c,b,new,v,t,q,g=make()
    for f,x in (("cards",c),("views",v),("requests",t),("read_queries",q),("score_only",g)):dump(root/(f+".json"),x)
    store_bodies(init_model(),b+new,root/"episodes.safetensors")


def commit(root):
    if (root/"checkpoint.json").exists():raise FileExistsError("committed")
    qwen=init_model();c=read(root/"cards.json");v=read(root/"views.json");t=read(root/"requests.json");q=read(root/"read_queries.json")
    original=read(BASE/"settings.json")["matched"]
    ranked=rank_all(qwen,c,[x["owner"]+"的"+x["topic"] for x in c],q+t,v)
    reads=[choose(x["matched"],*original) for x in ranked[:len(q)]]
    candidates=[x["matched"] for x in ranked[len(q):]]
    pairs=[(w["cue"],c[rr[0][0]]["topic"]) for w,rr in zip(t,candidates) if rr]
    additional=verify(qwen,pairs)
    states=[]
    for w,rr in zip(t,candidates,strict=True):
        s=choose(rr,*original)
        positive=choose(rr,1e-7,original[1]) if s is not None else None
        a,b=additional[w["cue"],c[s]["topic"]] if s is not None else (None,None)
        strict=positive if positive is not None and a>0 and b<0 else None
        which=dict(original=s,positive=positive,verified=strict)
        for slot in which.values():
            if slot is not None:assert c[slot]["owner"]==w["sender"]
        states.append(dict(id=w["id"],view=w["view"],choices=which,checks=[a,b],
                           new_slot=len(c)+int(w["view"][1:]),ranking=rr))
    dump(root/"checkpoint.json",dict(queries=reads,states=states))


def cold(root):
    if (root/"native.json").exists():raise FileExistsError("completed")
    mem=unpack(load_file(root/"episodes.safetensors"),8);qwen=init_model()
    ck=read(root/"checkpoint.json");qs=read(root/"read_queries.json")
    decoded=common_read(qwen,mem,[(s,f) for s in range(len(mem)) for f in (0,1)])
    result=[]
    for sample in ck["states"]:
        rows={}
        for arm,pick in dict(before=None,**sample["choices"]).items():
            out=[]
            for j,sel in enumerate(ck["queries"]):
                if qs[j]["view"]!=sample["view"]:continue
                if sel is None:out.append([UNKNOWN,UNKNOWN]);continue
                value=sample["new_slot"] if sel==pick else sel
                out.append([decoded[value,0],decoded[sel,1]])
            rows[arm]=out
        result.append(rows)
    dump(root/"native.json",result)


def score(root):
    if (root/"result.json").exists():raise FileExistsError("scored")
    ck=read(root/"checkpoint.json");g=read(root/"score_only.json");views=read(root/"views.json");native=read(root/"native.json")
    stats={};banks={};paired={}
    for arm in POLICIES:
        matched=[]
        for w in range(12):
            vals=[]
            for j in range(7):
                i=w*7+j;rec=ck["states"][i];t=g["keys"][i];pick=rec["choices"][arm];dst=t["slot"]
                good=pick==dst;vals.append(int(good))
                s=stats.setdefault(arm+"/"+t["kind"],Counter())
                k=banks.setdefault(f"{arm}/{w%4}/{t['kind']}",Counter())
                for store in (s,k):
                    store["n"]+=1;store["correct"]+=int(good)
                    store["wrong_write"]+=int(pick is not None and not good)
                    store["held"]+=int(pick is None)
                both=[];stable=[]
                for z,slot in enumerate(views[rec["view"]]):
                    old=g["values"][slot];want=[t["value"],old[1]] if dst==slot else old
                    both.append(list(map(norm,native[i][arm][z]))==want)
                    if slot!=dst:stable.append(native[i][arm][z]==native[i]["before"][z])
                s["all16_correct"]+=int(all(both));s["bystanders_stable"]+=int(all(stable))
            matched.append(vals)
        paired[arm]=matched
    diffs={}
    for arm in POLICIES[1:]:
        diffs[arm]=paired_interval([sum(x-y for x,y in zip(a,b))/len(a) for a,b in zip(paired[arm],paired["original"])])
    gate={a:stats[a+"/present"]["correct"]>=.8*48 and sum(stats[a+"/"+k]["wrong_write"] for k in ("present","near_absent","ambiguous"))==0 for a in POLICIES}
    dump(root/"result.json",dict(stats=stats,banks=banks,gate=gate,effect=diffs))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("phase",choices=("prepare","commit","cold","score"));p.add_argument("root",type=Path)
    a=p.parse_args();{"prepare":prepare,"commit":commit,"cold":cold,"score":score}[a.phase](a.root)
