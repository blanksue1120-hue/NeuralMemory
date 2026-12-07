"""Locked auxiliary checks on fresh spoken reports, free questions and uncertain replies."""
import argparse
from collections import Counter
from pathlib import Path
import random
import time

from safetensors.torch import load_file
from free_one_question_trial import blind_model,identifier
from learned_one_question_trial import earned,features
from memory_trial import digest,dump,read
from one_question_trial import GAPS,build,decode,init_model,metadata,other,paired_interval,response,route_in_text,torch
from question_signal_trial import SELECTOR,generate
from question_signal_transfer import FIELDS,PARENT,POLICY,ACTION,STATUS,evidence_prompt

SEEDS=(53201,53231,53269,53281)
SPEAKERS=("韩叔","晓满","乔师傅","阿冬","小陶","莫姐")
NOTES={
 "route":["我人已经从那条道出来了。哪头能通我当然知道，刚才一急，光说我到了。",
          "A和B都挂着牌子。我刚蹬车穿了一条，正要喊是哪个牌子，电话掉线了。",
          "我刚拿脚趟过，走通的那边我给画在票根上了，你没拿到票根吧。",
          "我亲自兜了一圈从能过的路出来。A也好B也好，你得听我把最后那个字补完。",
          "问我就对了，我自己才穿出来。通的是我在岔口冲你们指的那头，可你们谁也没跟上。",
          "是我自己下去跑的，过去的那个方向我还没报。"],
 "source":["我就给你捎仨字，走{claim}。这消息怎么到我耳朵里的，咱们没工夫细说哩。",
           "A和B你别听岔，我嘴里说的是{claim}。谁真到了那儿，我刚才可没讲。",
           "我交过来的说法是{claim}行得通。话到这儿还缺半截来龙去脉。",
           "A、B都在板子上。新口信叫走{claim}，我这儿可还没落款呢。",
           "今儿报的是{claim}，你记清。我嗓门响归响，这事儿是谁瞧的还得另讲。",
           "能走{claim}，这点我传得没走样。话头起在哪儿，你还没听我说。"]}
ANS={
 "direct":("刚才穿过去的就是我，路通不通我用脚试过。","这是我那趟的见闻，过了出口我才回来报的。","没人给我递话，我今早把那截路走完了。"),
 "relay":("你们早些时候收过的那句，我照搬的，没添新见闻。","还是队里上趟那个老口信，我不过换张嘴再讲。","原先发到你们手里的那条就是底本，我没再跑。"),
 "unknown":("我也说不准头一个报这事的人是谁，别给我算实锤。","问到根上我就答不出了；是哪一位去看的，真想不起来。","线索到我这儿就接不上了，谁亲眼见的我说不清。")}
SAMPLES=[("刚从那条道亲自走回来，是我的现场观察。","亲历"),("队里前次的通告我照读一遍。","旧讯"),
         ("我记不得是谁发现的。","待核"),("我刚独立试走到出口。","亲历"),
         ("我说的是B道。","待核"),("我没去过，就是你们之前那份原话。","旧讯")]
EXTRACT="只看发言人这句话。如果明确说了哪条路是通的，抄下那个字母 A 或 B；如果没说清是哪条，只写缺。即使提及了两个名字，也只看有没有实际指出能通的那条。"
REGISTER="只判末尾引文自身实际提供的证据。亲历表示本人刚独立到场；旧讯表示明确重复队里已有消息；只报方向、不知道出处、或无法区分，都记待核。只写亲历、旧讯或待核。"


def worlds():
    public,hidden=build(NOTES,SEEDS,"WY",6)
    for i,w in enumerate(public):
        w["body"]=w["note"]
        w["note"]=SPEAKERS[(i//2+i//12)%6]+"说：“"+w["body"]+"”"
    return public,hidden


def ask(root):
    root.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),seeds=SEEDS,notes=NOTES,answers=ANS,samples=SAMPLES,
         directions=digest(PARENT),selector_sha=digest(SELECTOR),source_gate=EXTRACT,status_gate=REGISTER,
         stage="Same frozen study 31 directions and exact generated questions reused across selection arms. Native first turn sees full attributed note. Old selector vs old selector on the body only vs frozen Qwen instructed to extract a publicly stated direction from the body, no old route; A/B => ask provenance, 缺 => ask route; malformed => old selector. Valid ONLY in this one-gap simulation.",
         evidence="New sites, six new speakers, six new paired report wordings and nine new replies, same researcher. No gain or target adjustments. One public question only; hold truth until committed. Two text-only raters; source reports with three hidden continuations. Native original register vs same exact answer excerpt with six fixed examples and no distracting chat. Native cold renderer vs explicit rule returning last verified route unless status direct, then Qwen verbalizes. No default for invalid status counted as a correct register entry.",
         thresholds="New auxiliary selector must improve asked source vs old selector, paired lower bound >0 under both readers and lose at most 2/24 route questions. Across unknown/direct/relay, registered state AND restored native verbalized route must be correct on >=18/24 of each under both readers. Also save native cold route without policy pre-resolution, excerpt-only status vs old on exact same observed strings, response if all cases pending, and source signal forced. Exploratory component comparisons conditional on templates."))
    public,_=worlds()
    qwen=init_model()
    d=load_file(PARENT)["directions"].cuda()
    weights=load_file(SELECTOR)
    fs=features(qwen,[s for w in public for s in (w["note"],w["body"])])
    extract=decode(qwen,[[dict(role="system",content=EXTRACT),dict(role="user",content=w["body"])] for w in public],8)
    policies={k:[] for k in ("old","body","extract","forced_source","zero")}
    sel=[]
    for w,raw in zip(public,extract,strict=True):
        signed,k=earned(weights,fs[w["note"]]); sb,kb=earned(weights,fs[w["body"]])
        target="source" if raw in ("A","B") else "route" if raw=="缺" else k
        for name,selected in (("old",k),("body",kb),("extract",target),("forced_source","source"),("zero","zero")):
            policies[name].append(selected)
        sel.append(dict(extracted=raw,old_score=signed,body_score=sb))
    qs={k:generate(qwen,public,d,s) for k,s in (("route",1),("source",-1),("zero",0))}
    dump(root/"public.json",public)
    dump(root/"committed.json",dict(qs=qs,policies=policies,selection=sel))
    unique=sorted(set(q for rows in qs.values() for q in rows))
    random.Random(53309).shuffle(unique)
    dump(root/"blind.json",[dict(id=identifier(q),q=q) for q in unique])
    dump(root/"model_routing.json",blind_model(qwen,unique))
    dump(root/"ask_runtime.json",dict(seconds=time.perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


def excerpt_prompt(answer):
    m=[dict(role="system",content=REGISTER)]
    for text,label in SAMPLES:
        m.extend([dict(role="user",content=text),dict(role="assistant",content=label)])
    return m+[dict(role="user",content=answer)]


def register(root):
    if (root/"checkpoint.json").exists(): raise FileExistsError("Already registered")
    start=time.perf_counter()
    public,hidden=worlds()
    assert public==read(root/"public.json")
    c=read(root/"committed.json")
    review=read(root/"reviewer.json")
    blind=read(root/"blind.json")
    assert set(review)=={x["id"] for x in blind}
    raters=dict(review={x["q"]:review[x["id"]] for x in blind},model=read(root/"model_routing.json"))
    stats={}; traces=[]; legacy={}; tasks=[]; isolates={}
    for r,lab in raters.items():
        picks={p:[lab[c["qs"][k][i]] for i,k in enumerate(seq)] for p,seq in c["policies"].items()}
        counts={p:{g:sum(k==g and h["gap"]==g for k,h in zip(v,hidden)) for g in GAPS} for p,v in picks.items()}
        stats[r]=dict(counts=counts,source_delta=paired_interval([int(a=="source")-int(b=="source")
            for a,b,h in zip(picks["extract"],picks["old"],hidden) if h["gap"]=="source"]))
        for p,seq in c["policies"].items():
            for i,(k,w,h) in enumerate(zip(seq,public,hidden)):
                if h["gap"]!="source": continue
                q=c["qs"][k][i]
                cls=lab[q]
                for b in ANS:
                    a=ANS[b][(i//2)%3] if cls=="source" else response({"claim":other(w["old"])},cls,i//2)
                    key=i,q,a
                    if key not in legacy:
                        legacy[key]=len(tasks); tasks.append(evidence_prompt(w,q,a))
                    if a not in isolates: isolates[a]=len(isolates)
                    traces.append(dict(i=i,reader=r,policy=p,branch=b,kind=cls,q=q,answer=a,call=legacy[key]))
    qwen=init_model()
    original=decode(qwen,tasks,10)
    isolated=decode(qwen,[excerpt_prompt(a) for a in isolates],10)
    records=[]
    for j,t in enumerate(traces):
        t["original"]=original[t["call"]]; t["excerpt"]=isolated[isolates[t["answer"]]]
        t["key"]=identifier("aid-case-"+str(j))
        old=public[t["i"]]["old"]
        records.append(dict(key=t["key"],old=old,claim=other(old),
            original=STATUS.get(t["original"],"invalid"),excerpt=STATUS.get(t["excerpt"],"invalid")))
    dump(root/"traces.json",traces)
    dump(root/"checkpoint.json",records)
    dump(root/"question_result.json",stats)
    dump(root/"register_runtime.json",dict(seconds=time.perf_counter()-start,distinct_answers=len(isolates),
        unique_native_reads=len(tasks),peak_gib=torch.cuda.max_memory_allocated()/2**30))


def cold(root):
    if (root/"actions.json").exists(): raise FileExistsError("Already restored")
    ck=read(root/"checkpoint.json")
    assert all(set(c)=={"key","claim","old","original","excerpt"} for c in ck)
    keys=sorted({(c["old"],c["claim"],s) for c in ck for s in (c["original"],c["excerpt"],"pending","direct","relay")})
    qwen=init_model()
    native=decode(qwen,[[dict(role="system",content=POLICY),dict(role="user",content=
        f"交班记录：此前已核实可走{old}；新报告称可走{claim}；该报告证据状态：{FIELDS[s]}。\n"+ACTION)]
        for old,claim,s in keys],36)
    native=dict(zip(keys,native))
    rendered=decode(qwen,[[dict(role="user",content=f"调度记录已选定 {route} 路。用 {route} 开头给队友写一句简短的路线建议。")] for route in "AB"],32)
    verbal=dict(zip("AB",rendered))
    rows={}
    for c in ck:
        row={}
        for mode in ("original","excerpt"):
            s=c[mode]
            decision=c["claim"] if s=="direct" else c["old"]
            row[mode]=dict(native=native[c["old"],c["claim"],s],rule=decision,verbal=verbal[decision])
        rows[c["key"]]=row
    dump(root/"actions.json",rows)


def score(root):
    if (root/"result.json").exists(): raise FileExistsError("Already scored")
    ck={c["key"]:c for c in read(root/"checkpoint.json")}
    rows=read(root/"actions.json")
    traces=read(root/"traces.json")
    assert set(rows)==set(ck)=={t["key"] for t in traces}
    scores={}
    for t in traces:
        c=ck[t["key"]]; b=t["branch"]
        target="pending" if b=="unknown" else b
        observed=target if t["kind"]=="source" else "pending"
        route=c["claim"] if b=="direct" else c["old"]
        for mode in ("original","excerpt"):
            x=scores.setdefault("/".join((t["reader"],t["policy"],mode,b)),Counter())
            s=c[mode]
            x["n"]+=1
            x["status"]+=int(s==target)
            x["observable"]+=int(s==observed)
            x["false_direct"]+=int(s=="direct" and observed!="direct")
            for name,tout in rows[t["key"]][mode].items():
                ok=route_in_text(tout)==route
                x[name]+=int(ok); x["joint_"+name]+=int(ok and s==target)
    stats=read(root/"question_result.json")
    dump(root/"result.json",dict(question=stats,branches=scores,checkpoint_sha=digest(root/"checkpoint.json"),
        selector_pass=all(x["source_delta"]["ci"][0]>0 and x["counts"]["extract"]["route"]>=x["counts"]["old"]["route"]-2 for x in stats.values()),
        joint_pass=all(scores[f"{r}/extract/excerpt/{b}"]["joint_verbal"]>=18 for r in stats for b in ANS)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("ask","register","cold","score"))
    p.add_argument("root",type=Path)
    a=p.parse_args()
    {"ask":ask,"register":register,"cold":cold,"score":score}[a.phase](a.root)
