"""Fork a pending claim, retain evidence across processes, and test transfer of update semantics."""
import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import re
from time import perf_counter

from memory_trial import digest, dump, read
from one_question_trial import decode, init_model, metadata, torch
from question_evidence_aid import excerpt_prompt

DOMAINS = {
    "road": dict(attribute="岔口已核实的通路", values=["松桥","柳堤","石渠"],
                 role="现场巡查员", other="交班员",
                 policy="本人这轮新近走通即可核实方向。重复消息、猜测均不能核实。",
                 direct=["我才从那边穿出来，脚下这趟就是复查。","这回是我自己走到底才回的信。",
                         "我从入口一直试到尽头，刚走完。","我亲自过了一遍，回来才开口。"]),
    "stock": dict(attribute="这件展品目前所在的库位",values=["顶柜","蓝架","木箱"],
                  role="清点员",other="接班员",
                  policy="这轮亲手存放或亲眼对过展品编号与库位可以核实位置。抄旧清单不能核实。",
                  direct=["这回是我放上去的，编号我一并对过。","我拿着编号过去看了，东西就在那儿。",
                          "我亲手把这件放好才来交班。","刚点库的时候，我把铭牌和位置一起核过。"]),
    "preference": dict(attribute="收件人以后希望收到的文稿格式",values=["纯文本","长图","语音"],
                       role="收件人本人",other="同事",
                       policy="只有收件人本人明确表达今后的默认偏好才可确认。其他人亲眼见过一次使用或自己提议，仍须向收件人核实。",
                       direct=["今后替我这么安排，我已经定下来了。","从这次起，我想一直用这个。",
                               "我改主意了，这就是我以后要的。","往后给我都按这个来，我刚作的决定。"])}
PENDING=["说到是谁核的，我也讲不上来。","这半句怎么流过来的，我现在也糊涂。",
         "我手里就这几个字，没法替最先报信的人作保。","谁拿的主意？我没搞明白。"]
RELAY=["原先那条我又念了一遍，没再查。","还是早先你收过的同一份，我替人传个话。",
       "我转的正是昨天那段，手里没有新东西。","前一条换我再说一遍，没添材料。"]
SEEDS=(54101,54121,54139,54151)
FORKS=("confirm","correct","relay","silence","unclear","bystander","role_twin")
ARMS=("road_reader","task_reader","role_hidden")
SCHEMA="按当前任务的核实条件，只判这条发言是否足以确认它所指的内容。只输出一个词：确认、转述、待核。重复已收到的旧消息用转述。"
LABELS={"亲历":"direct","确认":"direct","旧讯":"relay","转述":"relay","待核":"pending"}
ASK="求证"


def messages(instruction, text):
    return [dict(role="system",content=instruction),dict(role="user",content=text)]


def evaluate_unique(qwen, prompts, limit):
    keys=[json.dumps(m,ensure_ascii=False) for m in prompts]
    ordered=list(dict.fromkeys(keys))
    result=decode(qwen,[json.loads(k) for k in ordered],limit)
    table=dict(zip(ordered,result,strict=True))
    return [table[k] for k in keys]


def event_prompt(domain, ev, arm):
    d=DOMAINS[domain]
    if arm=="road_reader":
        return excerpt_prompt(ev["text"])
    role=ev["role"] if arm=="task_reader" else "未提供"
    return messages(SCHEMA+"\n"+d["policy"],f"发件人身份：{role}。发言原文：{ev['text']}")


def status(raw):
    return LABELS.get(raw.strip().strip("。.!！").strip(),"invalid")


def make_data(domains):
    worlds=[]; truth={}
    for domain in domains:
        d=DOMAINS[domain]
        for seed in SEEDS:
            rng=random.Random(seed)
            for j in range(6):
                source=d["values"]
                # Each value is a proposed value and an old value twice per seed.
                shift=seed%3
                candidate=source[(j+shift)%3]
                old=source[(j+shift+1)%3] if j<3 else None
                third=source[(j+shift+2)%3]
                style=(j+SEEDS.index(seed))%4
                ident=f"{domain}-{rng.getrandbits(60):015x}"
                target,anchor=[f"K{rng.getrandbits(40):010x}" for _ in range(2)]
                def packet(text,role,value=None,entity=target):
                    return dict(id=f"M{rng.getrandbits(50):013x}",entity=entity,text=text,role=role,value=value)
                parent=packet(PENDING[style],d["other"],candidate)
                follow={
                    "confirm":packet(d["direct"][style],d["role"]),
                    "correct":packet(d["direct"][(style+1)%4],d["role"],third),
                    "relay":packet(RELAY[style],d["other"]),
                    "unclear":packet(PENDING[(style+1)%4],d["other"]),
                    "silence":None,
                    "bystander":packet(d["direct"][style],d["role"],candidate,anchor),
                    "role_twin":packet(d["direct"][style],d["other"])}
                # Same statement by a different person: any firsthand observer suffices for facts,
                # a colleague cannot set another person's future preference.
                worlds.append(dict(id=ident,domain=domain,entity=target,anchor=anchor,base=old,
                                   anchor_base=third,initial=parent,events=follow))
                truth[ident]={}
                for fork in FORKS:
                    resolves=fork in ("confirm","correct") or (fork=="role_twin" and domain!="preference")
                    val=(third if fork=="correct" else candidate) if resolves else old
                    truth[ident][fork]=dict(current=val,pending=None if resolves else candidate,
                            anchor=candidate if fork=="bystander" else third,action=val or ASK)
    return worlds,truth


def entry(value):
    return dict(current=value,pending=None,origin=None)


def apply(book,ev,label):
    if ev is None or ev["id"] in book["seen"]:
        return
    book["seen"].append(ev["id"])
    slot=book["slots"][ev["entity"]]
    value=ev["value"] if ev["value"] is not None else slot["pending"]
    if value is None:
        return
    if label=="direct":
        slot.update(current=value,pending=None,origin=ev["id"])
    elif ev["value"] is not None:
        slot.update(pending=value,origin=ev["id"])


def writer(qwen, requests):
    prompts=[event_prompt(domain,ev,arm) for domain,ev,arm in requests]
    raws=evaluate_unique(qwen,prompts,10)
    return {(ev["id"],arm):raw for (_,ev,arm),raw in zip(requests,raws,strict=True)}


def prepare(root,domains):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),seeds=SEEDS,domains=domains,
        design="24 worlds per domain; three named values and twelve cases without established prior. Same parent forked seven ways, same-day duplicate event replay, unrelated entity and independent process. Parent report and later target/optional value arrive as typed event fields. A follow-up confirming 'that' has no value; requires the persisted candidate. Assumed truthful authenticated speaker role. Same initial state machine and all reader weights in all domains.",
        arms="Unchanged six-example road writer from 33; task-conditioned frozen evidence reader with public domain policy and role; matched reader without role. Zero-initial state at readback, reset-before-followup and swap of pending candidate as controls. Native Qwen chooses from checkpoint fields with no decided answer; rule-based readout separately scored.",
        gates="Per domain each of seven branches >=18/24 jointly correct current, outstanding claim, and bystander; no change to parent, byte-identical duplicate replay and live/cold outputs. No-old and unknown must elicit 求证 in native readback in >=9/12 silent worlds; report recombination and role-twin separately. Matched sites, fixed 4 text families; no assumption of independent paraphrases.",
        causal="Direct pro-form followup omits value; observe reset and replacing parent pending with a different value. No timestamp inference: silence branch advances one external observation interval without a message. No online weight updates or spontaneous questions."))
    worlds,truth=make_data(domains)
    dump(root/"worlds.json",worlds);dump(root/"score_only.json",truth)
    qwen=init_model()
    requests=[(w["domain"],w["initial"],a) for w in worlds for a in ARMS]
    values=writer(qwen,requests)
    initial={}; raw={}
    for w in worlds:
        ident=w["id"]; initial[ident]={};raw[ident]={}
        for arm in ARMS:
            book=dict(slots={w["entity"]:entry(w["base"]),w["anchor"]:entry(w["anchor_base"])},seen=[])
            output=values[w["initial"]["id"],arm]
            apply(book,w["initial"],status(output))
            initial[ident][arm]=book;raw[ident][arm]=output
    # Cold worker gets only parent record, addressing information and new packets.
    future=[{k:w[k] for k in ("id","domain","entity","anchor","events")} for w in worlds]
    dump(root/"future.json",future);dump(root/"parent.json",initial);dump(root/"initial_outputs.json",raw)
    perf=dict(seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30,pid=os.getpid())
    dump(root/"prepare_runtime.json",perf)
    follow(root,"live",qwen,initial,future)


def follow(root,phase,qwen=None,initial=None,future=None):
    if (root/(phase+"_children.json")).exists():raise FileExistsError(phase)
    start=perf_counter()
    qwen=qwen or init_model()
    if initial is None:
        initial=read(root/"parent.json")
    if future is None:
        future=read(root/"future.json")
    requests=[(w["domain"],ev,a) for w in future for ev in w["events"].values() if ev is not None for a in ARMS]
    values=writer(qwen,requests)
    rows=[];controls=[]
    for w in future:
        for arm,parent in initial[w["id"]].items():
            original=deepcopy(parent)
            for fork,ev in w["events"].items():
                book=deepcopy(parent)
                raw=values[ev["id"],arm] if ev is not None else ""
                apply(book,ev,status(raw))
                single=deepcopy(book);apply(book,ev,status(raw))
                assert book==single
                rows.append(dict(id=w["id"],domain=w["domain"],arm=arm,fork=fork,raw=raw,
                    target=book["slots"][w["entity"]],anchor=book["slots"][w["anchor"]],seen=book["seen"]))
                if fork=="confirm":
                    for mode in ("reset","swap"):
                        alt=deepcopy(parent);slot=alt["slots"][w["entity"]]
                        original_pending=slot["pending"]
                        if mode=="reset":
                            alt["slots"][w["entity"]]=entry(None)
                        else:
                            vocab=DOMAINS[w["domain"]]["values"]
                            slot["pending"]=vocab[(vocab.index(original_pending)+1)%3] if original_pending else None
                        apply(alt,ev,status(raw))
                        controls.append(dict(id=w["id"],arm=arm,mode=mode,slot=alt["slots"][w["entity"]]))
            assert parent==original
    dump(root/(phase+"_children.json"),rows);dump(root/(phase+"_controls.json"),controls)
    dump(root/(phase+"_runtime.json"),dict(pid=os.getpid(),seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


def action_prompt(domain,slot):
    vocab=DOMAINS[domain]["values"]
    return messages("你在处理交班。使用目前已核实的值，仍待核的值不能代替它。如果没有已核实的值，就先求证。",
        f"事项：{DOMAINS[domain]['attribute']}。已核实：{slot['current'] or '空'}。待核：{slot['pending'] or '空'}。"
        +"请只输出一项："+ "、".join(vocab+[ASK])+"。")


def parse_action(raw):
    return raw.strip().rstrip("。.!！").strip()


def query(root):
    if (root/"readbacks.json").exists():raise FileExistsError("readback")
    rows=read(root/"cold_children.json")
    qwen=init_model()
    requests=[action_prompt(x["domain"],x["target"]) for x in rows]
    output=evaluate_unique(qwen,requests,12)
    zero={d:decode(qwen,[action_prompt(d,entry(None))],12)[0] for d in sorted({x["domain"] for x in rows})}
    dump(root/"readbacks.json",dict(pid=os.getpid(),native=output,zero=zero))


def score(root):
    if (root/"result.json").exists():raise FileExistsError("score")
    assert digest(root/"live_children.json")==digest(root/"cold_children.json")
    assert digest(root/"live_controls.json")==digest(root/"cold_controls.json")
    assert read(root/"live_runtime.json")["pid"]!=read(root/"cold_runtime.json")["pid"]
    worlds={w["id"]:w for w in read(root/"worlds.json")}
    truth=read(root/"score_only.json"); rows=read(root/"cold_children.json"); answers=read(root/"readbacks.json")
    stats={}; control={}
    for rec,raw in zip(rows,answers["native"],strict=True):
        w=worlds[rec["id"]]; domain=w["domain"]; fork=rec["fork"]; arm=rec["arm"]
        gold=truth[rec["id"]][fork];slot=rec["target"]
        s=stats.setdefault(f"{domain}/{arm}/{fork}",Counter())
        clean=slot["current"]==gold["current"] and slot["pending"]==gold["pending"]
        anchor=rec["anchor"]["current"]==gold["anchor"] and rec["anchor"]["pending"] is None
        action=parse_action(raw)==gold["action"]
        s["n"]+=1;s["state"]+=int(clean);s["anchor"]+=int(anchor);s["joint_state"]+=int(clean and anchor)
        s["native"]+=int(action);s["state_and_native"]+=int(clean and anchor and action)
        s["rule"]+=int((slot["current"] or ASK)==gold["action"]);s["zero"]+=int(parse_action(answers["zero"][domain])==gold["action"])
        if w["base"] is None:
            s["without_prior_n"]+=1;s["without_prior_action"]+=int(action)
    for rec in read(root/"cold_controls.json"):
        w=worlds[rec["id"]]; val=w["initial"]["value"];v=DOMAINS[w["domain"]]["values"]
        key="/".join((w["domain"],rec["arm"],rec["mode"])); c=control.setdefault(key,Counter())
        c["n"]+=1;c["original_value"]+=int(rec["slot"]["current"]==val)
        c["expected_counterfactual"]+=int(rec["slot"]["current"]==(None if rec["mode"]=="reset" else v[(v.index(val)+1)%3]))
    dump(root/"result.json",dict(stats=stats,controls=control,cold_rows=len(rows),cold_sha=digest(root/"cold_children.json"),
        state_pass={f"{d}/{a}":all(stats[f"{d}/{a}/{f}"]["joint_state"]>=18 for f in FORKS)
                    for d in sorted({w["domain"] for w in worlds.values()}) for a in ARMS}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("road","transfer","cold","query","score"))
    parser.add_argument("root",type=Path)
    a=parser.parse_args()
    if a.phase in ("road","transfer"):
        prepare(a.root,["road"] if a.phase=="road" else ["stock","preference"])
    elif a.phase=="cold": follow(a.root,"cold")
    elif a.phase=="query": query(a.root)
    else: score(a.root)
