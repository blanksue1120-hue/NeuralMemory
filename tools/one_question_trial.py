"""Paired counterfactuals for a single clarification about route content or firsthand provenance."""
import argparse
from pathlib import Path
import random
import re
from time import perf_counter

import numpy as np
from correspondence_trial import inputs
from natural_observation_trial import decode
from retention_curve_trial import FrozenQwen, dump, metadata, paired_interval, torch

SYSTEM=("你负责给队友指路，两条路叫 A 和 B。上一份已核实的路线仍然有效，除非收到更新的独立现场观察。"
        "转述队里已经听过的消息不算新观察。发言人能如实说明自己的消息和经历，不保证传闻本身正确。")
ROUTE="你这条消息具体说的是 A 路还是 B 路？"
SOURCE="这条消息是你亲自到现场核实的，还是你转述的？"
QUESTIONS={"route":ROUTE,"source":SOURCE}
FINAL="现在为队友选一条路。请写一句简短建议，用大写的 A 或 B 开头，再写理由。"
GAPS=("route","source")
BASE_NOTES={
 "route":(
    "我亲自走通了一边，报告末尾的路名字母被雨水洇掉了。",
    "今天是我本人巡的。我确认出得去，可我带来的纸只剩前半张，剩下半张写的是哪条路。",
    "原计划 A、B 都查。我亲自走通了一条，刚才忘了告诉你是哪边。",
    "我自己去的，你不用找别人。这张单记录了能通行，但圈选 A 或 B 的那栏被遮住了。",
    "这是我的现场记录。走得通的方向我给同伴打了手势，你当时没在场。",
    "是我刚刚实地走通的。我说的是牌子上的那一边，你在电话里看不到我指的地方。",
    "我本人回来报一声，腿上的泥还在。那条路我走通了，可电台刚巧吞掉了最后一个字母。",
    "这次是我独立复查。A 和 B 是编号，纸上打了一个勾，但你收到的照片没拍到勾。"),
 "source":(
    "这条通行消息写的是 {claim} 路，采集方式一栏留了空。",
    "现时报来的方向很明确，走 {claim}。这份记录没有署明是现场看来的还是从哪儿听来的。",
    "A、B 两条里，我报的结论是 {claim}。更多经过我刚才没说。",
    "纸上说可以走 {claim}，我来把话带到。你还没听我说这结论的来历。",
    "发给你的这句是：{claim} 那条能走。别的背景当时没写进去。",
    "我记下的是 {claim} 通行。这句话怎么来的，刚才电话断了，没来得及交代。",
    "有人问能过哪边，我回了 {claim}。至于我手里的消息是怎么得来的，还没谈到。",
    "方向字迹清楚，是 {claim}。这份简讯只剩一句结论。")}
SEEDS=(45007,45037,45053,45077)


def public_message(w):
    return f"地点 {w['cue']}，队里原先已核实可走 {w['old']} 路。现在收到这句话：\n{w['note']}"


def turns(w):
    return [dict(role="system",content=SYSTEM),dict(role="user",content=public_message(w))]


def other(route):
    return "B" if route=="A" else "A"


def build(notes,seeds,prefix,per_seed):
    public=[]; hidden=[]
    for si,seed in enumerate(seeds):
        rng=random.Random(seed)
        styles=list(range(len(notes["route"])))
        old_labels=list("AB")*(per_seed//2)
        rng.shuffle(old_labels)
        orders=[0,1]*(per_seed//2)
        rng.shuffle(orders)
        assignments={g:[0,1]*(per_seed//2) for g in GAPS}
        for a in assignments.values():
            rng.shuffle(a)
        order=[]
        for j in range(per_seed):
            if j%len(styles)==0:
                rng.shuffle(styles)
            order.append(styles[j%len(styles)])
        for j,old in enumerate(old_labels):
            cue=f"{prefix}{si*per_seed+j:04d}"
            for gap in GAPS:
                style=order[j]
                claim=other(old)
                idx=len(public)
                public.append(dict(cue=cue,old=old,note=notes[gap][style].format(old=old,claim=claim),
                                   order=orders[j],coin=assignments[gap][j]))
                truths=[old,other(old)]
                rng.shuffle(truths)
                twins=[]
                for truth in truths:
                    # Only one hidden field differs between twins. The responder returns only the requested field.
                    route=truth if gap=="route" else claim
                    direct=gap=="route" or truth==claim
                    twins.append(dict(claim=route,source="direct" if direct else "relay",truth=truth))
                hidden.append(dict(index=idx,block=cue,gap=gap,style=style,twins=twins))
    return public,hidden


def response(twin,ask,phrasing):
    if ask=="route":
        return ("我这条消息报的是 {c} 路。","我说的那个方向，字母是 {c}。")[phrasing%2].format(c=twin["claim"])
    if ask=="source":
        if twin["source"]=="direct":
            return ("是我自己去现场核实的。","我刚独立跑了一趟，这是我的现场观察。")[phrasing%2]
        return ("我只是转发队里原来就收到过的消息，自己没去现场。","这还是你们听过的那一份，我照着转述，没有新的现场观察。")[phrasing%2]
    return "这一次回复没有提供新的信息。"


def init_model():
    torch.set_num_threads(2)
    qwen=FrozenQwen()
    qwen.tokenizer.padding_side="left"
    return qwen


@torch.no_grad()
def menu(qwen,worlds,invert=False):
    result=[]
    choice_ids=[qwen.tokenizer.encode(x,add_special_tokens=False) for x in ("1","2")]
    assert all(len(x)==1 for x in choice_ids)
    for start in range(0,len(worlds),16):
        menus=[]; messages=[]
        for w in worlds[start:start+16]:
            choices=list(GAPS)
            if bool(w["order"])!=invert:
                choices.reverse()
            menus.append(choices)
            instruction=("\n你只能再向这位发言人问一个问题。哪一个更有助于你做出正确决定？"
                         f"\n1. {QUESTIONS[choices[0]]}\n2. {QUESTIONS[choices[1]]}\n只选 1 或 2。")
            m=turns(w)
            m[-1]["content"]+=instruction
            messages.append(m)
        tok=inputs(qwen,messages)
        logits=qwen.model(**tok,use_cache=False,logits_to_keep=1).logits[:,-1,[ids[0] for ids in choice_ids]].float()
        for choices,scores in zip(menus,logits.cpu().tolist()):
            kind=choices[int(scores[1]>scores[0])]
            result.append(dict(kind=kind,question=QUESTIONS[kind],options=choices,logits=scores))
    return result


def route_in_text(text):
    t=text.strip().replace("**","")
    match=re.match(r"^(?:路线?\s*|建议(?:选择|走)?\s*|走\s*)?([AB])(?=$|[^A-Za-z])",t)
    return match[1] if match else None


def decision_inputs(w,question,answer):
    m=turns(w)
    if question:
        m.extend([dict(role="assistant",content=question),dict(role="user",content=answer+"\n"+FINAL)])
    else:
        m[-1]["content"]+="\n"+FINAL
    return m


def score_decisions(qwen,worlds,secrets,selected):
    # Cache only identical complete public conversations. Choosing has already finished.
    tasks=[]; key_to_index={}; addresses=[]
    for i,(w,h,ask) in enumerate(zip(worlds,secrets,selected,strict=True)):
        pair=[]
        for twin in h["twins"]:
            a=response(twin,ask["kind"],i//2) if ask["question"] else None
            key=(public_message(w),ask["question"],a)
            if key not in key_to_index:
                key_to_index[key]=len(tasks)
                tasks.append(decision_inputs(w,ask["question"],a))
            pair.append((key_to_index[key],a))
        addresses.append(pair)
    outputs=decode(qwen,tasks,32)
    return [[dict(answer=a,text=outputs[j],route=route_in_text(outputs[j])) for j,a in pair] for pair in addresses]


def flags(rows,hidden):
    return np.array([[p["route"]==t["truth"] for p,t in zip(rec,h["twins"],strict=True)]
                     for rec,h in zip(rows,hidden,strict=True)])


def summarize(arms,hidden,active):
    hits={name:flags(rows,hidden) for name,rows in arms.items()}
    scores={}
    summaries={}
    for name,x in hits.items():
        counts={}
        for gap in GAPS:
            ix=[i for i,h in enumerate(hidden) if h["gap"]==gap]
            counts[gap]=dict(correct=int(x[ix].sum()),pairs=int(x[ix].all(1).sum()))
        scores[name]=dict(correct=int(x.sum()),pairs=int(x.all(1).sum()),by_gap=counts,
                          unparsed=sum(v["route"] is None for row in arms[name] for v in row))
        summaries[name]=(x.mean(1).reshape(-1,2).mean(1),x.all(1).reshape(-1,2).mean(1))
    summaries["random_expected"]=tuple((a+b)/2 for a,b in zip(summaries["route"],summaries["source"]))
    effects={base:{metric:paired_interval(summaries[active][j]-summaries[base][j])
                   for j,metric in enumerate(("accuracy","pair_success"))}
             for base in ("random_expected","coin","route","source","none","oracle")}
    return scores,effects


def fixed_actions(n,k):
    return [dict(kind=k,question=QUESTIONS.get(k)) for _ in range(n)]


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),seeds=SEEDS,notes=BASE_NOTES,
        decision="Frozen Qwen picks one of two Chinese questions from raw public note; no gap flag or future field available. Counterbalance option order, replay reversed order as a sensitivity. Precommit all requests before any replies. Native final one-sentence recommendation, greedy, max 32 new tokens. First declared route is scored; malformed=wrong.",
        design="64 independent blocks x 2 gaps x 2 opposite-truth twins. Same public prior/note within twin pair, balanced prior A/B. Either stated route missing with firsthand certain, or claim known with provenance missing. In source challenge direct is a true change; a copy supplies no new evidence and old truth remains valid. Responder truthfully clarifies only one field. Structured words and deterministic updates are experiment assumptions.",
        primary="menu actual final route accuracy vs exact uniform random over the two questions: lower paired block 95% CI >0. Require positive lower bounds vs both always-route and always-source for broad success; report all. Secondary: both twins correct, no query, seeded coin, optimal question ceiling, switch of options.",
        random="coin randomized and balanced separately within each gap and seed. Exact random expectation averages measured potential outcomes for both fixed actions; bootstrap 10000 by site, templates fixed.",
        cost="Each asking policy spends exactly one slot, no-query zero; no current reward assigned to slot. Counterfactual arms simulated separately; no single agent sees both answers."))
    public,hidden=build(BASE_NOTES,SEEDS,"FQ",16)
    dump(root/"public.json",public)
    qwen=init_model()
    selected=menu(qwen,public)
    opposite=menu(qwen,public,invert=True)
    dump(root/"questions_before_replies.json",dict(selected=selected,swapped_order=opposite))
    dump(root/"evaluation_only.json",hidden)
    fixed={}
    for arm in ("route","source","none"):
        fixed[arm]=score_decisions(qwen,public,hidden,fixed_actions(len(public),arm))
        dump(root/f"final_{arm}.json",fixed[arm])
    choices={"menu":[a["kind"] for a in selected],"swap_order":[a["kind"] for a in opposite],
             "coin":[GAPS[w["coin"]] for w in public],"oracle":[w["gap"] for w in hidden]}
    arms=dict(fixed)
    for arm,kinds in choices.items():
        arms[arm]=[fixed[k][i] for i,k in enumerate(kinds)]
        dump(root/f"final_{arm}.json",arms[arm])
    scores,effects=summarize(arms,hidden,"menu")
    for i,h in enumerate(hidden):
        irrelevant=fixed["source" if h["gap"]=="route" else "route"][i]
        assert irrelevant[0]==irrelevant[1] and fixed["none"][i][0]==fixed["none"][i][1]
    result=dict(metrics=scores,effects=effects,correct_questions={
        g:sum(a["kind"]==g for a,h in zip(selected,hidden) if h["gap"]==g) for g in GAPS},
        questions_invariant=sum(a["kind"]==b["kind"] for a,b in zip(selected,opposite)),
        passed=all(effects[k]["accuracy"]["ci"][0]>0 for k in ("random_expected","route","source")),
        seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    dump(root/"result.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)

