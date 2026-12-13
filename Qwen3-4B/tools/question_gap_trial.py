"""Independent held-out test: identify which field is unresolved before choosing a single question."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from one_question_trial import (GAPS, QUESTIONS, build, dump, fixed_actions, init_model, inputs, menu, metadata,
                                paired_interval, public_message, score_decisions, summarize, torch)

SEEDS=(47303,47317,47339,47351)
NOTES={
 "route":("更新表是我现场填写的。能通过的是被我描了一道线的那边，可扫描件把线和字母的对应弄丢了。",
          "我本人验证有一条可走。上一栏是昨天的线路，这一栏我的新结果只剩一个勾。",
          "两块牌我都见了。我独自从其中一头进了终点，只把路牌的背面拍给你了。",
          "是我这双鞋刚从那岔口跑回来的。我给你比了个方向，可你我隔着电话。",
          "A 和 B 的牌子并排立着。我手上那张纸被揉皱了，我刚走通的是纸上圈的那一个。",
          "我自己试完就用粉笔在能通的牌旁画了星。队友不在我跟前，看不到我的星。",
          "这段情况是我亲历的。我报路名的那一声恰好被车鸣盖掉，只听到最后的“能过”。",
          "我在出口打了卡，确实是自己走的。我在岔口朝你挥手指过那条道，你当时背对着我。"),
 "source":("关于哪个方向，我填的一直是 {claim}。这份更新背面的采集说明没复印进来。",
           "我的本子写着走 {claim}。只读这一行，看不出来这句话从哪里来的。",
           "地图是 A、B 两个出口。给你的这句话说的是 {claim} 通行，前头的叙述没录到。",
           "能走的是 {claim}，我这次带给队里的就这一句话。",
           "两块牌我分得清，我这份消息指向 {claim}。话是这么个话。",
           "群里要个字母，我填了 {claim}。前因后果还没聊到。",
           "结论抄在单子最后：走 {claim}。前一页的记录被拆下来单独保存了。",
           "那天说的事我还记得，方向是 {claim}。你现在手上只有这一小段。")}
PROBES={
 "route":("只看新消息，是否足以辨认发言人报告可通行的具体字母是 A 还是 B？仅列出选项或指着你看不到的方向不算。",
          "只看新消息，为了弄清发言人声称哪条路线能通，是否还缺能区分 A 和 B 的信息？"),
 "source":("只看新消息，是否足以辨认这项结论出自发言人独立现场观察，还是出自别人已有的消息？",
           "只看新消息，为了弄清这个人是否亲身独立核实，是否还缺关于取得消息方式的信息？")}
INSPECTOR="检查新报告透露了什么。队里上一次的路线不能代替新报告中的信息。请只答 是 或 否。"


@torch.no_grad()
def binary_margins(qwen,messages):
    ids=[qwen.tokenizer.encode(c,add_special_tokens=False) for c in ("是","否")]
    assert all(len(i)==1 for i in ids)
    values=[]
    for i in range(0,len(messages),16):
        tok=inputs(qwen,messages[i:i+16])
        l=qwen.model(**tok,use_cache=False,logits_to_keep=1).logits[:,-1,[t[0] for t in ids]].float()
        values.extend((l[:,0]-l[:,1]).cpu().tolist())
    return values


def diagnose(qwen,worlds):
    evidence=[{} for _ in worlds]
    for field in GAPS:
        answers=[]
        for probe in PROBES[field]:
            messages=[[dict(role="system",content=INSPECTOR),
                       dict(role="user",content=public_message(w)+"\n"+probe)] for w in worlds]
            answers.append(binary_margins(qwen,messages))
        for row,known,missing in zip(evidence,*answers,strict=True):
            row[field]=dict(known_margin=known,missing_margin=missing,support=(known-missing)/2)
    selected=["route" if x["route"]["support"]<x["source"]["support"] else "source" for x in evidence]
    return evidence,selected


def order_neutral(one,two):
    def route_margin(x):
        return x["logits"][x["options"].index("route")]-x["logits"][x["options"].index("source")]
    return ["route" if route_margin(a)+route_margin(b)>0 else "source" for a,b in zip(one,two)]


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),seeds=SEEDS,templates=NOTES,probes=PROBES,inspector=INSPECTOR,
        design="64 entirely new sites, paired gaps and opposite-truth twins as in experiment 26. Same public prior and new note. Ground truth unavailable to question chooser. No fitting/corrections on this holdout.",
        choices="Four local frozen Qwen yes/no forward judgments. For each field subtract negative-polarity log-odds from positive and halve. Ask about lower support; tie defaults to source. Researcher supplied decomposition and exact external wording. Exactly one external clarification. Compare positional menu and menu-score order-averaging on the same cases.",
        gate="Final native route accuracy paired lower CI >0 vs uniform random expectation and BOTH fixed policies. Secondary: ask-type accuracy, two twins both right, effect of order-neutral menu, real use of reply vs no reply, by template; costs exclude internal compute from external quota."))
    public,hidden=build(NOTES,SEEDS,"DQ",16)
    dump(root/"public.json",public)
    qwen=init_model()
    probes,selected=diagnose(qwen,public)
    one,two=menu(qwen,public),menu(qwen,public,True)
    choice={"diagnostic":selected,"menu":[x["kind"] for x in one],"order_neutral":order_neutral(one,two),
            "coin":[GAPS[w["coin"]] for w in public]}
    dump(root/"questions_before_replies.json",dict(probes=probes,choices=choice,menu=one,menu_reverse=two))
    dump(root/"evaluation_only.json",hidden)
    choice["oracle"]=[v["gap"] for v in hidden]
    fixed={k:score_decisions(qwen,public,hidden,fixed_actions(len(public),k)) for k in ("route","source","none")}
    arms=dict(fixed)
    for a,c in choice.items():
        arms[a]=[fixed[k][i] for i,k in enumerate(c)]
    for arm,data in arms.items():
        dump(root/f"final_{arm}.json",data)
    stats,effects=summarize(arms,hidden,"diagnostic")
    counts={a:{k:sum(h["gap"]==k and s==k for h,s in zip(hidden,c)) for k in GAPS} for a,c in choice.items()}
    coverage={g:{j:sum(h["gap"]==g and h["style"]==j and s==g for h,s in zip(hidden,selected)) for j in range(8)} for g in GAPS}
    g=lambda arm:np.array([np.mean([p["route"]==t["truth"] for p,t in zip(rows,h["twins"])])
                            for rows,h in zip(arms[arm],hidden)]).reshape(-1,2).mean(1)
    comparisons={k:paired_interval(g("diagnostic")-g(k)) for k in ("menu","order_neutral")}
    for i,h in enumerate(hidden):
        unhelpful=fixed["route" if h["gap"]=="source" else "source"][i]
        assert unhelpful[0]==unhelpful[1] and fixed["none"][i][0]==fixed["none"][i][1]
    dump(root/"result.json",dict(metrics=stats,effects=effects,selection=counts,by_template=coverage,
         compared_to_menu=comparisons,passed=all(effects[k]["accuracy"]["ci"][0]>0 for k in ("random_expected","route","source")),
         seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)

