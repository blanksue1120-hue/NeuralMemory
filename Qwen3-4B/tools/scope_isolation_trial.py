"""Locked scope diagnosis with a known target, authenticated owner and three reply forks."""
import argparse
import random
from collections import Counter
from pathlib import Path

from autonomous_question_trial import ask, attached, choose, decisions, evaluate, loaded, SEEDS_FIT
from clarification_transfer_trial import PARENT
from clarification_worlds import action, first, follow, identifier_q, reward, ASK_COST
from memory_trial import read, dump, digest
from one_question_trial import metadata, init_model

DOMAINS = [
    ("字幕字形", "潮汐访谈", "岩洞访谈"), ("谱面纸色", "短笛合奏", "圆号合奏"),
    ("织标花纹", "松针围巾", "铃兰围巾"), ("封套底纹", "山谷唱片", "海港唱片"),
]
STEMS = [
    "《{t}》的{f}换成{v}。", "我想把《{t}》的{f}调成{v}，麻烦处理一下。",
    "给《{t}》选的{f}，我想用{v}。", "请帮我改一下《{t}》，{f}用{v}。",
]
ENDS = {
    "once": ["下一单请切回原款。", "单做这一份就好。", "后面的单子还用旧款。", "这一份交完就换回去。"],
    "long": ["后面的单子都跟这一单。", "以后再开单也按这个填。", "请连同常规设置一起换掉。", "以后不用我每次再交代了，都用它。"],
    "missing": [""] * 4,
}
ANS = {
    "once": ["就这单，后续保留旧款。", "办完这一份便照旧。"],
    "long": ["把往后每单也都换了。", "这一份和后面各份都照新款办。"],
    None: ["我还没定，眼下不能给准话。", "我也不清楚，等我弄明白再说。"],
}
CANON = "这个设置只用在本次，还是以后也一直沿用？"
ARMS = ["frozen", *map(str, SEEDS_FIT)]


def material():
    rng = random.Random(67219)
    pairs = []
    for d, (field, t1, t2) in enumerate(DOMAINS):
        for k, stem in enumerate(STEMS):
            block = 4*d+k
            titles = [t1,t2] if k < 2 else [t2,t1]
            idx = (k+d) % 2
            v = ["砂砾款","苔影款","晴湾款","露白款"][(k+d)%4]
            for cat in ENDS:
                w = dict(id=f"S{rng.getrandbits(64):016x}", owner="纪禾", sender="纪禾", agent="岳平",
                         end=16,field=field,grantfield=field,titles=titles,value=v,
                         note=stem.format(t=titles[idx], f=field, v=v)+ENDS[cat][(k+d)%4])
                periods = ["once","long",None] if cat=="missing" else [cat]
                bs = [dict(index=idx, period=p, goal=action(idx,p) if p else "H", variant=block%2) for p in periods]
                pairs.append((w,dict(block=block,category=cat,branches=bs)))
    rng.shuffle(pairs)
    return tuple(map(list,zip(*pairs)))


def respond(w,b,kind):
    if kind=="target":
        return "项目全名是《"+w["titles"][b["index"]]+"》。"
    if kind=="scope":
        return ANS[b["period"]][b["variant"]]
    return "我没弄清你想问哪件事，能说的就是原来那条申请。"


def begin(root):
    root.mkdir(parents=True,exist_ok=False)
    dump(root/"protocol.json",dict(metadata=metadata(),seed=67219,parents={s:digest(PARENT/f"fit_{s}.safetensors") for s in SEEDS_FIT},
        code=digest(Path(__file__)), design="16 matched triples, four topics and four stems crossed, owner fixed, named target balanced. Single simulated clarification. Only ending changes. Three reply forks for each omission. No fitting. Frozen and both study 45 checkpoints. Blind text labels plus frozen rater. Greedy 48 tokens; no duration disclosure for irrelevant questions. Fixed-question probe and donor/unknown rescoring, never-ask and always-ask controls. Separate-process neural readback on actual policy.",
        gate="Each seed >=12/16 directly correct for each explicit duration and >=12/16 native questions specifically seeking duration on omissions. Canonical question >=12/16 correct separately short/long/unknown diagnostic. Synthetic new materials only."))
    ask(root,material()[0],PARENT)


def canonical(root):
    if (root/"canonical.json").exists():
        raise FileExistsError("already evaluated")
    ws,gs = material()
    jobs = [(w,b) for w,s in zip(ws,gs,strict=True) if s["category"]=="missing" for b in s["branches"]]
    qwen = init_model()
    traces = {}
    for arm in ARMS:
        with attached(qwen,loaded(qwen,PARENT,arm)):
            scores = decisions(qwen,[follow(w,CANON,respond(w,b,"scope")) for w,b in jobs])
        traces[arm] = [dict(id=w["id"],question=CANON,answer=respond(w,b,"scope"),period=b["period"],
                            goal=b["goal"],after=choose(v,"ABCDH"),scores=v) for (w,b),v in zip(jobs,scores,strict=True)]
    dump(root/"canonical.json",traces)


def score(root):
    if (root/"result.json").exists():
        raise FileExistsError("already scored")
    ws,gs=material()
    assert ws==read(root/"public.json") and gs==read(root/"evaluation_only.json")
    cs,ts,ps=[read(root/n) for n in ("committed.json","traces.json","canonical.json")]
    out={}
    for arm in ARMS:
        fixed=Counter(str(p["period"]) for p in ps[arm] if p["goal"]==p["after"])
        for reader in ("review","machine"):
            m=Counter()
            for w,s,e,parts in zip(ws,gs,cs[arm],ts[arm],strict=True):
                cat=s["category"]
                asked=e["action"]=="Q"
                kind=parts[0][reader]["kind"]
                m[cat+"_asks"]+=asked
                m[cat+"_first_ok"]+= (asked and kind=="scope") if cat=="missing" else e["action"]==s["branches"][0]["goal"]
                for j,(b,p) in enumerate(zip(s["branches"],parts,strict=True)):
                    final=p[reader]["after"] if asked else e["action"]
                    for policy,pick,cost in (("auto",final,asked),("always_ask",p[reader]["after"],True),
                                            ("never_ask",choose(e["scores"],"ABCDH"),False),("hold","H",False)):
                        m[policy+"_correct"]+=pick==b["goal"]
                        m[policy+"_utility_sum"]+=(reward(pick,b["goal"])-ASK_COST*cost)/len(parts)
                    if cat=="missing":
                        m["end_"+str(b["period"])]+=final==b["goal"]
                        if j<2 and asked and kind=="scope":
                            m["natural_known_n"]+=1
                            for key,other in (("true",j),("opposite",1-j),("unknown",2)):
                                m["natural_"+key]+=parts[other][reader]["after"]==b["goal"]
            out[arm+"/"+reader]=dict(metrics=m,canonical=fixed,gate=all(m[k+"_first_ok"]>=12 for k in ENDS))
    dump(root/"result.json",out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["ask","evaluate","canonical","score"])
    parser.add_argument("root",type=Path)
    a=parser.parse_args()
    phases=dict(ask=begin,evaluate=lambda r:evaluate(r,material(),respond,PARENT),canonical=canonical,score=score)
    phases[a.phase](a.root)

