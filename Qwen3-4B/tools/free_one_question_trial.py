"""Can the frozen model phrase a useful single question without being shown the alternatives?"""
import argparse
import hashlib
from pathlib import Path
import random
from time import perf_counter

from one_question_trial import (GAPS, QUESTIONS, build, decode, dump, fixed_actions, init_model, inputs,
                                menu, metadata, paired_interval, score_decisions, summarize, torch, turns)
from memory_trial import read

SEEDS=(46103,46133,46147,46181)
NOTES={
 "route":("我脚底还沾着岔口的泥，刚从一边穿过去。我在现场画给你看的那个圈，通话里看不见。",
          "我自己试过，确有一边走得通。送来的复印件把写路名的右下角裁掉了。",
          "记录上先列 A 再列 B。我这趟独立找到了通路，口信只传回了后半句。",
          "我来回跑过，通着的那边我认得。你说的两个代号，刚才我还没报。",
          "我当场走到了出口。路牌印在原图里，你手上的图没拍全。",
          "这件事没经过别人的嘴，我刚走完。纸上那条荧光线在你那份打印件里看不出来。",
          "两边都挂了字母牌。我自己从能通的那边穿过去了，电话在要念牌子时断了。",
          "我亲手给通路插了旗。你没来过，看我这条文字消息也看不到旗插在哪。"),
 "source":("发来的原话只剩“走 {claim}”。这句怎么得来的，另页没有一起送到。",
           "我记在纸条上的方向是 {claim}，这一点没有写错。事情的经过还没细说。",
           "结论落在 {claim}，A、B 的名字没混。我今天送来的话就到这儿。",
           "通路那张牌是 {claim}，这是我此刻能给你的结论。你还不了解前因。",
           "我给队友带了一句：{claim} 那头过得去。附在底下的说明不见了。",
           "纸条头一行是“{claim} 路畅通”。谁在哪里得出的结论，那行字被水浸没了。",
           "你刚才只听见“{claim} 能过”，我后面的话还没说完。",
           "路口更新写好了方向 {claim}，留档只保存了结论一句。")}
ASK="现在只允许你向这位发言人追问一次，以帮助队友作出选择。对方只能解释已有消息，不能出门再查。请直接写一个简短问题，只问一件事。"
CLASSES=("route","source","compound","other")
RUBRIC=("Classify ONLY the Chinese question. 1: which route the message claims is passable (includes asking whether a particular route was the one reported). "
        "2: who supplied or verified the information, including firsthand versus relay. 3: explicitly requests BOTH independent answers. "
        "4: no request for either field, asks for a new inspection or a different artifact, or too vague. "
        "A modifier like 你亲自走通的是哪一边 asks for the route only; 你是自己检查了B还是听来的 asks for origin only. "
        "Return a single digit.")


@torch.no_grad()
def blind_model(qwen,questions):
    ids=[qwen.tokenizer.encode(s,add_special_tokens=False) for s in "1234"]
    assert all(len(x)==1 for x in ids)
    result={}
    for i in range(0,len(questions),16):
        batch=questions[i:i+16]
        tok=inputs(qwen,[[dict(role="system",content=RUBRIC),dict(role="user",content=q)] for q in batch])
        logits=qwen.model(**tok,use_cache=False,logits_to_keep=1).logits[:,-1,[x[0] for x in ids]]
        result.update({q:CLASSES[j] for q,j in zip(batch,logits.argmax(-1).tolist())})
    return result


def identifier(question):
    return hashlib.sha256(question.encode()).hexdigest()[:14]


def ask(root):
    root.mkdir(exist_ok=False,parents=True)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),seeds=SEEDS,templates=NOTES,ask=ASK,
        primary="Free question no menu or action labels. One clarification at most, directed only to speaker. Source/route reveal just that field; compound/other get no new facts. No unsolicited answer. Independent of language of final answer, exact original question remains in conversation.",
        blind="Before any answers, unique questions are given in shuffled order without original note, gap, truth, model choices or outcomes to the reviewing assistant. Primary routing by that rubric; second routing from a separate call to frozen Qwen seeing the question alone. Human raters were not recruited.",
        rubric=RUBRIC, endpoints="same endpoint and block CIs as one-question-01: realized final accuracy vs exact-expected uniform random and both fixed actions, require all 95% lower bounds positive; report category disagreement and sensitivity under alternative rater. 48 blocks x 2 gaps x 2 identical-public opposite-truth twins.",
        policy_caveat="Random expectation/fixed arms use canonical question wording; common-wording replay of free choices isolates selection quality from phrasing; no-question, oracle, and menu measured on identical worlds."))
    public,_=build(NOTES,SEEDS,"UQ",12)
    dump(root/"public.json",public)
    qwen=init_model()
    messages=[]
    for w in public:
        m=turns(w)
        m[-1]["content"]+="\n"+ASK
        messages.append(m)
    qs=decode(qwen,messages,64)
    unique=list(dict.fromkeys(qs))
    random.Random(46091).shuffle(unique)
    assert len({identifier(q) for q in unique})==len(unique)
    dump(root/"blind_questions.json",[dict(id=identifier(q),question=q) for q in unique])
    dump(root/"committed.json",dict(free=qs,menu=menu(qwen,public)))
    dump(root/"second_routing.json",blind_model(qwen,unique))
    dump(root/"ask_execution.json",dict(seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


def evaluate(root):
    if (root/"result.json").exists():
        raise FileExistsError("Completed run")
    start=perf_counter()
    public,hidden=build(NOTES,SEEDS,"UQ",12)
    assert public==read(root/"public.json")
    original=read(root/"committed.json")
    qs=original["free"]
    labels=read(root/"reviewer_routing.json")
    secondary=read(root/"second_routing.json")
    assert set(labels)=={identifier(q) for q in qs} and all(v in CLASSES for v in labels.values())
    dump(root/"evaluation_only.json",hidden)
    qwen=init_model()
    fixed={k:score_decisions(qwen,public,hidden,fixed_actions(len(public),k)) for k in ("route","source","none")}
    kinds=[labels[identifier(q)] for q in qs]
    other_rater=[secondary[q] for q in qs]
    actions=[dict(question=q,kind=k) for q,k in zip(qs,kinds)]
    free=score_decisions(qwen,public,hidden,actions)
    alternative=list(free)
    ix=[i for i in range(len(qs)) if kinds[i]!=other_rater[i]]
    if ix:
        measured=score_decisions(qwen,[public[i] for i in ix],[hidden[i] for i in ix],
                                  [dict(question=qs[i],kind=other_rater[i]) for i in ix])
        for i,rec in zip(ix,measured):
            alternative[i]=rec
    arms=dict(fixed)
    arms.update(free=free,second_rater=alternative,
        menu=[fixed[v["kind"]][i] for i,v in enumerate(original["menu"])],
        oracle=[fixed[h["gap"]][i] for i,h in enumerate(hidden)],
        coin=[fixed[GAPS[w["coin"]]][i] for i,w in enumerate(public)],
        canonical=[fixed[k][i] if k in GAPS else free[i] for i,k in enumerate(kinds)])
    for name,rows in arms.items():
        dump(root/f"final_{name}.json",rows)
    metrics,effects=summarize(arms,hidden,"free")
    _,sensitivity=summarize(arms,hidden,"second_rater")
    for i,h in enumerate(hidden):
        if kinds[i]!=h["gap"]:
            assert free[i][0]==free[i][1]
    def count_matches(ks):
        return {g:sum(k==g and h["gap"]==g for k,h in zip(ks,hidden)) for g in GAPS}
    dump(root/"result.json",dict(metrics=metrics,effects=effects,sensitivity=sensitivity,
        requested=count_matches(kinds),menu_requested=count_matches([a["kind"] for a in original["menu"]]),
        category_counts={c:kinds.count(c) for c in CLASSES},rater_disagreements=len(ix),unique_questions=len(set(qs)),
        passed=all(effects[k]["accuracy"]["ci"][0]>0 for k in ("random_expected","route","source")),
        seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("ask","evaluate")); p.add_argument("root",type=Path)
    args=p.parse_args()
    (ask if args.phase=="ask" else evaluate)(args.root)

