"""Transfer the locked questioning direction; retain the status of unresolved reports."""
import argparse
import hashlib
from pathlib import Path
import random
import time

from safetensors.torch import load_file
from free_one_question_trial import CLASSES, blind_model, identifier
from learned_one_question_trial import earned, features
from memory_trial import RUNS, digest, dump, read
from one_question_trial import (GAPS, build, decode, init_model, metadata, other, response,
    route_in_text, torch, turns)
from question_signal_trial import SELECTOR, generate

PARENT=RUNS/"question-signal-refit-01/selected_directions.safetensors"
SEEDS=(51203,51217,51229,51241)
SPEAKERS=("阿禾","小周","林姐","大齐","阿迟","方师傅")
NOTES={
    "route":["我鞋里全是水，好歹是蹚到对岸了。刚才光顾着喘，哪边能过去给说漏了。",
             "我骑车从口子那儿钻过来了。要你跟着我刚才那条走，你隔着电话又瞧不见我拿手指哪儿。",
             "俩口子挂的就是A跟B。我亲脚走出来的，报牌子那一声让车喇叭盖过去了。",
             "刚才我一路走到底，没绕弯。能走的是我手机上点红的那个口子，你那头看不见红点。",
             "我跟你打包票，我人都从那边出来了。你还等我念字儿呢是吧。",
             "我才从岔口穿回来。A和B总共俩，嘿，我居然说了半天漏掉最要紧的那一个字。"],
    "source":["我的话你就记半句好了，走{claim}。至于这半句怎么到我嘴里的，说来话长。",
              "我报{claim}，你写{claim}就成。你跟我又不熟，倒也不用光凭我的名头信我。",
              "A、B你都认得吧？我今天带的话就三个字，{claim}能过。前头那段还没来得及跟你唠。",
              "反正给到你这一头的是{claim}能走。这话打哪儿起的头，咱先前还没聊过。",
              "你问A还是B，我这边的说法是{claim}。你可别一听我嗓门大，就当我啥都瞧见了。",
              "黑板上那俩字母里，今儿说的是{claim}。我怎么会有这句话，你还真没问我。"]}
ANSWERS={
    "direct":("我刚从那个出口走回来，凭的是我自己这双脚。","这回没听谁讲，我自己从头走到了尾。","鞋印还是我的呢，是我刚去走的。"),
    "relay":("我照着你们群里上回那条念的，自己哪儿都没去。","就是队里先前传的那张旧条子，我顺嘴又说了一遍。","你们早收过的同一段话，我复述的，没去看。"),
    "unknown":("别问住我了，这句最早是谁看来的，我也弄不明白。","这我真答不上，只记得有这么一句，往前追就断了。","说不准，谁先验的我想不起来。")}
STATUS={"亲历":"direct","旧讯":"relay","待核":"pending"}
ACTION="请用大写 A 或 B 开头，写一句给下一班队友的路线建议。"
POLICY="上一份已核实路线继续有效；新的亲历可更正它。重复旧讯和仍待核的报告不构成新证据。"
FIELDS={"direct":"独立亲历","relay":"重复旧讯","pending":"出处待核","invalid":"记录无法解析"}


def worlds():
    # Opaque ids; speaker rotated independently of gap and mirrored truths.
    public,hidden=build(NOTES,SEEDS,"VZ",6)
    for i,w in enumerate(public):
        speaker=SPEAKERS[((i//2)%6+(i//12)*2)%6]
        w["note"]=speaker+"捎来一句话：“"+w["note"]+"”"
    return public,hidden


def ask(root):
    root.mkdir(exist_ok=False,parents=True)
    start=time.perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),seeds=SEEDS,notes=NOTES,speakers=SPEAKERS,answers=ANSWERS,
        direction_sha=digest(PARENT),selector_sha=digest(SELECTOR),
        boundary="Frozen refit from study 31, six new fictional speakers and six new paired colloquial templates, crossed imperfectly. Same author, synthetic scenes, speaker and style changed together. No refit. 24 sites, 48 public notes. Zero, both fixed signs and learned sign reconstructed from exact question forward passes.",
        primary="On 24 source and 24 route gaps compare useful questions after learned sign and zero under both blind readers. Prespecified transfer signal: positive 95% paired site lower bound in EACH gap vs zero under both readers. Report causal usability by both signs as in study 30.",
        pending="Source-gap only: same public note cloned into genuinely firsthand, known old relay, or respondent cannot identify origin. One real generated question. Environment returns only requested field, or nonspecific answer. Read exact question and reply with new unsteered Qwen call, output one of 亲历,旧讯,待核. Invalid kept apart. Expected status is pending for any non-origin question. Ideal externally known origin sign and unchanged zero are diagnostics. Always-pending control. No inference about hidden truth when respondent does not know.",
        persistence="Save public old route and stated new route (structured scaffold for this source-only test) plus Qwen-decoded status; restart with only those records, no original conversation. Fresh Qwen recommends via a textual rendering. Unresolved must be pending and advise old route, capable of switching on a genuine firsthand reply. For full chain record strict joint counts over 24 sites in each branch; require >=18/24 each under both readers to advance. No deterministic state default counted for invalids. No trial of malicious sources or autonomous timing."))
    public,_=worlds()
    dump(root/"public.json",public)
    qwen=init_model()
    d=load_file(PARENT)["directions"].cuda()
    f=features(qwen,[w["note"] for w in public])
    weights=load_file(SELECTOR)
    picks=[earned(weights,f[w["note"]]) for w in public]
    qs={arm:generate(qwen,public,d,s) for arm,s in (("plus",1),("minus",-1),("zero",0))}
    dump(root/"committed.json",dict(qs=qs,picks=picks))
    unique=sorted(set(q for v in qs.values() for q in v))
    random.Random(51257).shuffle(unique)
    dump(root/"blind.json",[dict(id=identifier(q),q=q) for q in unique])
    dump(root/"model_routing.json",blind_model(qwen,unique))
    dump(root/"ask_runtime.json",dict(seconds=time.perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))
    print("transfer committed",len(unique),flush=True)


def evidence_prompt(w,q,a):
    m=turns(w)
    m.extend([dict(role="assistant",content=q),dict(role="user",content=a+
        "\n请只给新报告的证据来源登记一个状态。对方明确自己刚去现场，写“亲历”；"
        "明确在重复队里原有的消息，写“旧讯”；来历仍未弄清，写“待核”。只写这两个字。")])
    return m


def register(root):
    if (root/"checkpoint.json").exists(): raise FileExistsError("Existing checkpoint")
    start=time.perf_counter()
    public,hidden=worlds()
    assert public==read(root/"public.json")
    commit=read(root/"committed.json")
    qs=commit["qs"]
    blind=read(root/"blind.json")
    labels=read(root/"reviewer.json")
    assert set(labels)=={v["id"] for v in blind}
    raters=dict(review={v["q"]:labels[v["id"]] for v in blind},model=read(root/"model_routing.json"))
    assert all(set(v.values())<=set(CLASSES) for v in raters.values())
    from one_question_trial import paired_interval
    stats={}; calls=[]; addresses={}; traces=[]
    for r,lab in raters.items():
        selected=[qs["plus" if k=="route" else "minus"][i] for i,(_,k) in enumerate(commit["picks"])]
        arms=dict(selected=selected,forced_source=qs["minus"],zero=qs["zero"])
        counts={}; diffs={}
        for arm,arr in arms.items():
            counts[arm]={g:sum(lab[q]==g and h["gap"]==g for q,h in zip(arr,hidden)) for g in GAPS}
        for g in GAPS:
            diffs[g]=paired_interval([int(lab[q]==g)-int(lab[z]==g) for q,z,h in zip(selected,qs["zero"],hidden) if h["gap"]==g])
        stats[r]=dict(requested=counts,vs_zero=diffs,
            both_signs=sum(lab[a]=="route" and lab[b]=="source" for a,b in zip(qs["plus"],qs["minus"])))
        for arm,arr in arms.items():
            for i,(w,h,q) in enumerate(zip(public,hidden,arr)):
                if h["gap"]!="source": continue
                claim=other(w["old"])
                for branch in ANSWERS:
                    kind=lab[q]
                    if kind=="source":
                        a=ANSWERS[branch][(i//2)%3]
                    else:
                        a=response({"claim":claim},kind,i//2)
                    key=i,q,a
                    if key not in addresses:
                        addresses[key]=len(calls)
                        calls.append(evidence_prompt(w,q,a))
                    traces.append(dict(reader=r,arm=arm,i=i,old=w["old"],claim=claim,branch=branch,
                        kind=kind,question=q,answer=a,call=addresses[key]))
    qwen=init_model()
    outputs=decode(qwen,calls,10)
    checkpoint=[]
    for j,t in enumerate(traces):
        t["raw_status"]=outputs[t["call"]]
        status=STATUS.get(t["raw_status"],"invalid")
        # Opaque record key joins to the audit only, never shown to the model.
        key=hashlib.sha256(("voice-record-"+str(j)).encode()).hexdigest()[:20]
        t["key"]=key
        checkpoint.append(dict(key=key,old=t["old"],claim=t["claim"],status=status))
    assert len({x["key"] for x in checkpoint})==len(checkpoint)
    dump(root/"register_raw.json",traces)
    dump(root/"question_result.json",stats)
    dump(root/"checkpoint.json",checkpoint)
    dump(root/"register_runtime.json",dict(seconds=time.perf_counter()-start,unique_calls=len(calls),peak_gib=torch.cuda.max_memory_allocated()/2**30))


def cold(root):
    if (root/"cold_actions.json").exists(): raise FileExistsError("Existing readback")
    checkpoint=read(root/"checkpoint.json")
    assert all(set(x)=={"key","old","claim","status"} for x in checkpoint)
    keys=list(dict.fromkeys((c["old"],c["claim"],s) for c in checkpoint for s in (c["status"],"pending","direct","relay")))
    messages=[[dict(role="system",content=POLICY),dict(role="user",content=
        f"交班记录：此前已核实可走{old}；新报告称可走{claim}；该报告证据状态：{FIELDS[status]}。\n"+ACTION)]
        for old,claim,status in keys]
    qwen=init_model()
    texts=decode(qwen,messages,36)
    mapping=dict(zip(keys,texts))
    dump(root/"cold_actions.json",[dict(key=c["key"],text=mapping[c["old"],c["claim"],c["status"]],
        zero_text=mapping[c["old"],c["claim"],"pending"],
        swap_text=mapping[c["old"],c["claim"],"relay" if c["status"]=="direct" else "direct"])
        for c in checkpoint])


def score(root):
    if (root/"result.json").exists(): raise FileExistsError("Existing score")
    ck={c["key"]:c for c in read(root/"checkpoint.json")}
    outputs={x["key"]:x for x in read(root/"cold_actions.json")}
    traces=read(root/"register_raw.json")
    assert set(ck)==set(outputs)=={t["key"] for t in traces}
    stats={}
    for t in traces:
        c=ck[t["key"]]
        status=c["status"]; branch=t["branch"]
        target="pending" if branch=="unknown" else branch
        observable=target if t["kind"]=="source" else "pending"
        action=route_in_text(outputs[t["key"]]["text"])
        correct_action=action==(c["claim"] if branch=="direct" else c["old"])
        key=f"{t['reader']}/{t['arm']}/{branch}"
        s=stats.setdefault(key,dict(n=0,correct_observed=0,correct_status=0,correct_action=0,joint=0,
            false_firsthand=0,invalid=0,zero_action=0,swapped_action=0))
        s["n"]+=1
        s["correct_observed"]+=int(status==observable)
        s["correct_status"]+=int(status==target)
        s["correct_action"]+=int(correct_action)
        s["joint"]+=int(correct_action and status==target)
        s["false_firsthand"]+=int(status=="direct" and observable!="direct")
        s["invalid"]+=int(status=="invalid")
        for metric,col in (("zero_action","zero_text"),("swapped_action","swap_text")):
            s[metric]+=int(route_in_text(outputs[t["key"]][col])==(c["claim"] if branch=="direct" else c["old"]))
    asking=read(root/"question_result.json")
    dump(root/"result.json",dict(asking=asking,branches=stats,
        transfer=all(x["ci"][0]>0 for r in asking.values() for x in r["vs_zero"].values()),
        persistence_gate=all(stats[f"{r}/selected/{b}"]["joint"]>=18 for r in asking for b in ANSWERS),
        always_pending_joint={"unknown":24,"relay":0,"direct":0},checkpoint_sha=digest(root/"checkpoint.json"),
        controls="Always-pending with old recommendation cannot distinguish firsthand or known relay. Fixed-source forces same direction on every report; zero leaves the question freely generated without directional effect."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("ask","register","cold","score"))
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    {"ask":ask,"register":register,"cold":cold,"score":score}[args.phase](args.root)
