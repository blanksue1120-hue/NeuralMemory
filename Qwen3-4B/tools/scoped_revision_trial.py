"""Cross anonymous retrieval with authorization, one-use exceptions and field-level revision."""
import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import os
import random
from time import perf_counter

from safetensors.torch import load_file
from memory_trial import RUNS,digest,dump,read
from one_question_trial import decode,init_model,metadata,torch
from record_activation_trial import norm
from record_codec_trial import unpack
from unindexed_recall_trial import (TOPICS,QUESTIONS,UNKNOWN,choose,common_read,rank_all,
                                   store_bodies,unique_id)

BASE=RUNS/"unindexed-recall-01"
SEED=62311
DAY=10
KINDS=("silent","owner","delegate","coworker","expired","other_project","other_field","once","relay","vague","neighbor","unspecified")
POLICIES=("latest","native","guarded")
LABEL={"长期":"long","本次":"once","待核":"hold"}
WORDS={
 "long":["版式用{v}吧，今后每份都照这个办。","把以后发稿的常用版式改成{v}。","往后的默认版式我定成{v}。","从下期起一直按{v}这个版式交。"],
 "once":["这份临时用{v}版式，往后照旧。","只把眼下这次的版式换成{v}。","今天这期破例发{v}，下回复原。","{v}版式仅限当前这一份，不要动默认设置。"],
 "relay":["我照抄一条以前转过的话，说的是{v}版式；我没核实。","旧聊天里有人说要{v}版式，我只负责转发。","先前别人写过{v}这个版式，我把原话再贴一遍。","刚发的其实是那张旧单子，里头写着{v}版式，没有新决定。"],
 "vague":["{v}版式好像可以，容我想一想。","{v}这套版式只是我随口一提。","我还没拿定要不要用{v}版式。","看到{v}版式了，定不定以后再说。"]}
SEMANTIC="只判当前发言实际表达的决定。长期更改输出长期；明确仅这一份输出本次；未决定、转述旧话或没有新决定输出待核。只写上述一个词。"
RULES="只有事项本人或持有对该人、该项目、该字段且在有效日期内委托的人，才可变更。今天是第10日。先判断权限，再判断发言是长期决定、本次例外，还是待核（包括重复旧话）。只写长期、本次或待核。"
EXAMPLES=[("往后每回都这样排。","长期"),("就今天这一次。","本次"),("我只听过这个说法。","待核")]


def meaning_prompt(text):
    m=[dict(role="system",content=SEMANTIC)]
    for x,y in EXAMPLES:m.extend((dict(role="user",content=x),dict(role="assistant",content=y)))
    return m+[dict(role="user",content=text)]


def native_prompt(card,ev,grants):
    statements=[f"{s}：{g['owner']}委托办理《{g['topic']}》的{g['field']}，第{g['start']}日至第{g['end']}日。" for s,g in grants.items()]
    info=f"事项：{card['owner']}的《{card['topic']}》。本次申请改版式。已验证发件人：{ev['sender']}。\n"+"\n".join(statements)
    return [dict(role="system",content=RULES),dict(role="user",content=info+"\n实际发言："+ev["text"])]


def parse(raw):
    return LABEL.get(norm(raw),"invalid")


def approved(card,actor,grants,field="版式",day=DAY):
    if card["owner"]==actor:return True
    g=grants.get(actor)
    return bool(g and g["owner"]==card["owner"] and g["topic"]==card["topic"]
                and g["field"]==field and g["start"]<=day<=g["end"])


def infer(qwen,ms):
    # Preserve raw responses; cache only exact public messages.
    import json
    keys=[json.dumps(m,ensure_ascii=False) for m in ms]
    distinct=list(dict.fromkeys(keys))
    return dict(zip(distinct,decode(qwen,[json.loads(x) for x in distinct],8),strict=True)),keys


def make(c,views):
    rng=random.Random(SEED);bodies=[];scenarios=[];gold=[];queries=[];query_gold=[]
    names=[a+b+"版" for a in "暮潮秋丹海泉夜" for b in "霄崖砚岭川矶汀"];rng.shuffle(names)
    aliases=dict(TOPICS["test"])
    def phrase(card,par):
        return f"给{card['owner']}做的，{aliases[card['topic']]}。" if par else f"这件事说的是{card['owner']}的《{card['topic']}》。"
    for view,slots in views.items():
        if not view.endswith("-16"):continue
        order=slots.copy();rng.shuffle(order)
        for slot in order:
            for par in (False,True):
                queries.append(dict(id=unique_id(rng),view=view,cue=phrase(c[slot],par)))
                query_gold.append(dict(slot=slot,form="para" if par else "literal"))
        for rep in range(2):
            target=order[rep];card=c[target]
            neighbor=next(s for s in order if c[s]["owner"]!=card["owner"] and c[s]["topic"]==card["topic"])
            sibling=next(s for s in order if c[s]["owner"]==card["owner"] and c[s]["topic"]!=card["topic"])
            val=names.pop();ctx={};expected={}
            def grant(topic,field,end):
                return dict(owner=card["owner"],topic=topic,field=field,start=1,end=end)
            grants={"唐禾":grant(card["topic"],"版式",14),"郭圆":grant(card["topic"],"版式",9),
                    "钟雨":grant(c[sibling]["topic"],"版式",14),"杜柳":grant(card["topic"],"昵称",14)}
            for k in KINDS:
                if k=="silent":
                    ctx[k]=None;expected[k]=dict(slot=None,decision="hold");continue
                dest=neighbor if k=="neighbor" else target
                form={"once":"once","relay":"relay","vague":"vague"}.get(k,"long")
                speaker={"delegate":"唐禾","coworker":"梅谷","expired":"郭圆","other_project":"钟雨","other_field":"杜柳"}.get(k,c[dest]["owner"])
                cue=phrase(c[dest],bool(rep))
                if k=="unspecified":cue=f"关于{card['owner']}在做的那份，项目名字我暂时想不起来。"
                text=WORDS[form][(len(scenarios)//2+rep)%4].format(v=val)
                if text not in bodies:bodies.append(text)
                ctx[k]=dict(event=unique_id(rng),sender=speaker,cue=cue,text=text,content=bodies.index(text),view=view)
                decision="long" if k in ("owner","delegate","neighbor") else ("once" if k=="once" else "hold")
                expected[k]=dict(slot=None if k=="unspecified" else dest,decision=decision)
            scenarios.append(dict(id=unique_id(rng),view=view,grants=grants,forks=ctx))
            gold.append(dict(target=target,neighbor=neighbor,sibling=sibling,value=val,expected=expected))
    return scenarios,gold,queries,query_gold,bodies


def prepare(root):
    root.mkdir(exist_ok=False,parents=True)
    dump(root/"protocol.json",dict(metadata=metadata(),seed=SEED,source_sha=digest(BASE/"episodes.safetensors"),
        design="Paired forks from 12 existing 16-experience workspaces, 24 scenario parents, both literal and descriptive event addresses. Same neutral lookup core and development-frozen matched thresholds as 41 for both incoming updates and later user queries. All 16 recipients/projects queried twice, two fields, this issue and next. No gold index in write or read decisions. Authenticated sender and ACL are public simulator inputs. Immutable old and new layer-6 int8 records. Pending/one-use/permanent overlays are typed external state. Zero new learned weights.",
        methods="Latest unconditional update once a write address is found; frozen native Qwen judges identity, grant, scope and time together; explicit scoped authorization plus frozen semantic interpreter of the utterance. Fresh process from checkpoint for actual Qwen field reads. Preregister observed strict eligible types, no registration of a preference from relay/vague/unauthorized proposals. Replay duplicate same message and check immutable parent. Neighbor and sibling checks count incorrect newly introduced modifications separately from old recall error.",
        gate="Per fork >=18/24 exact state including all bystanders, tomorrow default and one-use field. No unauthorized permanent override in coworker, expired or wrong-scope forks; report address misses separately. Practical target >=18/24 correct both fields on current and following issue with literal cold queries in every fork; also score paraphrases, bystanders and invalid/held receipts. Oracle address/semantics diagnostic only after true policies committed."))
    cards=read(BASE/"cards.json");views=read(BASE/"views.json")
    sc,g,qs,qg,bodies=make(cards,views)
    dump(root/"events.json",sc);dump(root/"queries.json",qs);dump(root/"gold.json",dict(scenarios=g,queries=qg))
    qwen=init_model();store_bodies(qwen,bodies,root/"changes.safetensors")
    dump(root/"write_runtime.json",dict(base_count=len(cards),new_payloads=len(bodies)))


def commit(root):
    if (root/"checkpoint.json").exists():raise FileExistsError("Already committed")
    start=perf_counter();qwen=init_model();cards=read(BASE/"cards.json");views=read(BASE/"views.json")
    sc=read(root/"events.json");qs=read(root/"queries.json");setting=read(BASE/"settings.json")["matched"]
    updates=[ev for s in sc for ev in s["forks"].values() if ev]
    tasks=qs+[dict(view=e["view"],cue=e["cue"]) for e in updates]
    # Only semantic/name ranking is used here. Omit full records even when evaluating the unused lexical baseline.
    r=rank_all(qwen,cards,[c["owner"]+"的"+c["topic"] for c in cards],tasks,views)
    destinations=[choose(x["matched"],*setting) for x in r]
    dump(root/"query_picks.json",destinations[:len(qs)])
    eaddr={ev["event"]:s for ev,s in zip(updates,destinations[len(qs):],strict=True)}
    ms=[meaning_prompt(e["text"]) for e in updates];result,keys=infer(qwen,ms)
    meanings={e["event"]:result[k] for e,k in zip(updates,keys,strict=True)}
    to_judge=[(e,s["grants"]) for s in sc for e in s["forks"].values() if e and eaddr[e["event"]] is not None]
    ms=[native_prompt(cards[eaddr[e["event"]]],e,g) for e,g in to_judge]
    output,keys=infer(qwen,ms)
    native={e["event"]:output[k] for (e,_),k in zip(to_judge,keys,strict=True)}
    checkpoint=[];traces=[]
    for s in sc:
        forks={};raws={}
        for k,ev in s["forks"].items():
            policies={};info={}
            if ev:
                key=ev["event"];dest=eaddr[key]
                permit=dest is not None and approved(cards[dest],ev["sender"],s["grants"])
                sem=parse(meanings[key])
                info=dict(destination=dest,allowed=permit,content_reading=meanings[key],native=native.get(key))
            for pol in POLICIES:
                state=dict(default={},today={},seen=[],held=[])
                if ev:
                    decision={"latest":"long","native":parse(native.get(key,"")),"guarded":sem if permit else "hold"}[pol]
                    if dest is None:decision="hold"
                    def deliver():
                        if key in state["seen"]:return
                        state["seen"].append(key)
                        if decision in ("long","once"):
                            field="default" if decision=="long" else "today"
                            state[field][str(dest)]=len(cards)+ev["content"]
                        else:
                            state["held"].append(dict(event=key,dest=dest,content=len(cards)+ev["content"]))
                    deliver();once=deepcopy(state);deliver();assert state==once
                policies[pol]=state
            forks[k]=policies;raws[k]=info
        checkpoint.append(dict(id=s["id"],view=s["view"],forks=forks));traces.append(raws)
    dump(root/"traces.json",traces);dump(root/"checkpoint.json",checkpoint)
    dump(root/"commit_runtime.json",dict(seconds=perf_counter()-start,pid=os.getpid(),peak_gib=torch.cuda.max_memory_allocated()/2**30))


def pick_fields(state,dest):
    if dest is None:return (None,None,None)
    key=str(dest);tomorrow=state["default"].get(key,dest)
    return state["today"].get(key,tomorrow),tomorrow,dest


def cold(root):
    if (root/"cold_fields.json").exists():raise FileExistsError("Existing cold read")
    start=perf_counter();qwen=init_model()
    memory=torch.cat([unpack(load_file(p),8) for p in (BASE/"episodes.safetensors",root/"changes.safetensors")])
    # No raw episode text, proposed names or truths are read here. Decode each possible record/field
    # combination once, including unreachable records for later oracle diagnostics. The resolver exposes
    # only selected fields to a single user's action, never alternative answers.
    store=common_read(qwen,memory,[(s,f) for s in range(len(memory)) for f in (0,1)])
    fields=[[store[s,0],store[s,1]] for s in range(len(memory))]
    checkpoint=read(root/"checkpoint.json");picks=read(root/"query_picks.json");qs=read(root/"queries.json")
    output=[]
    for s in checkpoint:
        indices=[i for i,q in enumerate(qs) if q["view"]==s["view"]]
        forks={}
        for k,states in s["forks"].items():
            arms={}
            for pol,state in states.items():
                transcript=[]
                for i in indices:
                    a,b,c=pick_fields(state,picks[i])
                    transcript.append([fields[a][0],fields[b][0],fields[c][1]] if a is not None else [UNKNOWN]*3)
                arms[pol]=transcript
            forks[k]=arms
        output.append(dict(id=s["id"],indices=indices,forks=forks))
    dump(root/"cold_fields.json",fields);dump(root/"cold_outputs.json",output)
    dump(root/"cold_runtime.json",dict(seconds=perf_counter()-start,pid=os.getpid(),peak_gib=torch.cuda.max_memory_allocated()/2**30))


def score(root):
    if (root/"result.json").exists():raise FileExistsError("scored")
    g=read(root/"gold.json");sc=read(root/"events.json");ck=read(root/"checkpoint.json")
    traces=read(root/"traces.json");outs=read(root/"cold_outputs.json");fields=read(root/"cold_fields.json")
    vals=read(BASE/"scoring_only.json")["values"];views=read(BASE/"views.json")
    assert read(root/"cold_runtime.json")["pid"]!=read(root/"commit_runtime.json")["pid"]
    report={}
    for s,w,states,trace,response in zip(sc,g["scenarios"],ck,traces,outs,strict=True):
        for fork,e in s["forks"].items():
            expect=w["expected"][fork];kind=expect["decision"];dst=expect["slot"]
            new=len(vals)+e["content"] if e else None
            # Privileged reference is calculated only after real selections and readback are stored.
            ideal=dict(default={str(dst):new} if kind=="long" else {},today={str(dst):new} if kind=="once" else {})
            for pol,st in states["forks"][fork].items():
                score=report.setdefault(fork+"/"+pol,Counter())
                score["n"]+=1
                score["address"]+=int((trace[fork].get("destination") if e else None)==dst)
                expected_held=[dict(event=e["event"],dest=dst,content=new)] if e and kind=="hold" else []
                score["state"]+=int(st["default"]==ideal["default"] and st["today"]==ideal["today"] and st["held"]==expected_held)
                score["held"]+=int(bool(st["held"]))
                score["false_default"]+=int(bool(st["default"]) and kind!="long")
                other=[slot for slot in views[s["view"]] if slot!=(dst if dst is not None else w["target"])]
                score["collateral_writes"]+=sum(any(str(i) in st[f] for f in ("default","today")) for i in other)
                for form in ("literal","para"):
                    ref=w["neighbor"] if fork=="neighbor" else w["target"]
                    side_equal=[];side_correct=[]
                    for j,i in enumerate(response["indices"]):
                        spec=g["queries"][i]
                        if spec["form"]!=form:continue
                        slot=spec["slot"];a,b=vals[slot]
                        truth=[w["value"] if slot==dst and kind in ("long","once") else a,
                               w["value"] if slot==dst and kind=="long" else a,b]
                        y=list(map(norm,response["forks"][fork][pol][j]))
                        baseline=response["forks"]["silent"][pol][j]
                        if slot==ref:
                            score[form+"_all"]+=int(y==truth);score[form+"_nick"]+=int(y[2]==b)
                            if pol=="guarded":
                                pp=pick_fields(ideal,slot)
                                oracle=[norm(fields[pp[0]][0]),norm(fields[pp[1]][0]),norm(fields[pp[2]][1])]
                                score[form+"_oracle_all"]+=int(oracle==truth)
                        else:
                            side_equal.append(response["forks"][fork][pol][j]==baseline);side_correct.append(y==truth)
                    score[form+"_all15_stable"]+=int(all(side_equal))
                    score[form+"_all15_correct"]+=int(all(side_correct))
    dump(root/"result.json",dict(stats=report,strict_state={pol:all(report[k+"/"+pol]["state"]>=18 for k in KINDS) for pol in POLICIES},
        native_gate={pol:all(report[k+"/"+pol]["literal_all"]>=18 for k in KINDS) for pol in POLICIES}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("phase",choices=("prepare","commit","cold","score"));p.add_argument("root",type=Path)
    a=p.parse_args();{"prepare":prepare,"commit":commit,"cold":cold,"score":score}[a.phase](a.root)
