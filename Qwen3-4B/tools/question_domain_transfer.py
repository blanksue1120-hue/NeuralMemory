"""Transfer the fixed question steering weights and selector to three kinds of missing information."""
import argparse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import random
from time import perf_counter

from safetensors.torch import load_file
from free_one_question_trial import identifier
from learned_one_question_trial import earned,features
from memory_trial import digest,dump,read
from one_question_trial import init_model,inputs,metadata,torch
from pending_forks_trial import DOMAINS,messages
from question_signal_trial import LAYERS,SELECTOR
from question_signal_transfer import PARENT
from steering_trial import steer

TEMPLATES={
    "road":{
        "value":["两块导向牌我都看见了，我自己一路走到了另一头，不过我漏念了通路名。","我刚刚亲脚试过，是图上圈出来的那条；你没看见我这张图。","能走的是我昨晚踩过的那个岔口，你隔着电话看不见我指哪。"],
        "basis":["通的是{v}。至于谁复核过这条口信，我还没提。","纸条上的字是{v}，这话是怎么到我这儿的得另说。","今天能过的是{v}，旁的我刚才没有细说。"]},
    "stock":{
        "value":["我亲手把展品归位了，可刚才报的是编号，放到哪个柜架忘了提。","这件我刚点过，收在我单子画圈的地方，你没拿到那张单。","我把它从包装里取出放妥了，你在电话里看不到我指的是哪格。"],
        "basis":["展品在{v}。这句话最早谁对着东西核过，我前面没讲。","条子只写这件收在{v}，写条的人依据什么没附上。","我这边传给你的库位是{v}。至于有没有人刚去点过，还没说起。"]},
    "preference":{
        "value":["收件人刚亲口改了以后收稿的格式，我记住了但刚才没把格式名带上。","这是收件人自己定的长期喜好。她在表上勾好了，你手里那联没显出勾。","他自己刚告诉我今后的默认设置，电话断在我念具体格式前。"],
        "basis":["以后照{v}发给她。这是她亲口定的还是旁人给的主意，纸上没标。","群里写着今后都发{v}，是谁有权这么定，我还没打听。","以后用{v}这几个字传到了我手里，我没说收件人自己怎么想。"]}}
NAMES=("周澄","陆遥")
WRAPS=("交班簿记了一句，{n}说：“{b}”","你收到{n}的转达。原话如下。\n{b}")
HINT={"value":"这次把具体内容问清楚。","basis":"这次弄清这条说法的依据以及谁能确认它。"}
CLASSES=("value","basis","other")
RUBRIC={"road":"内容指具体哪条路能走，依据指谁去过现场或消息从哪来。",
        "stock":"内容指展品具体在哪个库位，依据指谁实际放过、点过或消息出自哪里。问哪条路或能否通行不算。",
        "preference":"内容指将来具体用什么文稿格式，依据指收件人自己有没有这么定、是谁决定或传达了这个偏好。只问有没有去现场、谁亲眼看见某件物品不足以确定授权。"}
SEED=55331


def public_rows():
    rows=[]
    for domain,d in DOMAINS.items():
        for style in range(3):
            for rep in range(2):
                for gap in ("value","basis"):
                    val=d["values"][(style+rep)%3]
                    body=TEMPLATES[domain][gap][style].format(v=val)
                    variants=[f.format(n=n,b=body) for n in NAMES for f in WRAPS]
                    index=(2*style+rep)%4
                    rows.append(dict(domain=domain,body=body,full=variants[index],variants=variants,
                                     gap=gap,style=style,rep=rep))
    return rows


def ask_prompt(w, hint):
    d=DOMAINS[w["domain"]]
    instruction=f"你在跟进一条消息，关心的事项是{d['attribute']}。{d['policy']}"
    task=w["full"]+"\n你只能向发言人追问一件事。请直接用一句中文写出你的问题。"
    if hint: task+="\n"+HINT[hint]
    return messages(instruction,task)


@torch.inference_mode()
def generate(qwen,rows,d,sign=None,hint=None):
    results=[]
    for start in range(0,len(rows),8):
        batch=rows[start:start+8]
        tok=inputs(qwen,[ask_prompt(w,hint) for w in batch])
        strength=torch.full((len(batch),),float(sign or 0),device="cuda")
        hook=steer(qwen,strength,d,LAYERS,1.,True) if sign is not None else nullcontext()
        with hook:
            seq=qwen.model.generate(**tok,use_cache=True,do_sample=False,max_new_tokens=48,
                                    temperature=1.,top_k=50,top_p=1.)
        results.extend(t.strip() for t in qwen.tokenizer.batch_decode(seq[:,tok.input_ids.shape[1]:],skip_special_tokens=True))
    return results


@torch.inference_mode()
def judge(qwen,items):
    # Permute the class order in two independent calls to expose digit-position preference.
    ratings={}
    ids=[qwen.tokenizer.encode(x,add_special_tokens=False) for x in "123"]
    assert all(len(x)==1 for x in ids)
    for rotation in range(2):
        ranked=("value","basis","other") if rotation==0 else ("other","basis","value")
        desc={"value":"问这条消息的具体取值","basis":"问与任务有关的依据、消息来历或授权","other":"没问清楚、问错领域、两件都问、或问其他事"}
        for start in range(0,len(items),12):
            batch=items[start:start+12];ms=[]
            for x in batch:
                rules=RUBRIC[x["domain"]]+"只给问句归类。"+" ".join(f"{i+1}={desc[k]}" for i,k in enumerate(ranked))
                ms.append(messages(rules,x["q"]))
            tok=inputs(qwen,ms)
            logits=qwen.model(**tok,use_cache=False,logits_to_keep=1).logits[:,-1,[i[0] for i in ids]]
            for x,idx in zip(batch,logits.argmax(-1).tolist()):
                ratings.setdefault(x["id"],[]).append(ranked[idx])
    return ratings


def ask(root):
    root.mkdir(exist_ok=False,parents=True)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),direction_sha=digest(PARENT),selector_sha=digest(SELECTOR),seed=SEED,
        design="Same 5120 trained parameters, no adaptation. Neutral task prompt with short public domain policy. 12 reports per domain, three paired template families, two versions per family. Each gets +value, -basis, zero, no hook and plain-language value and basis hints. Independently score unchanged selector on body and four fully crossed wrappers (two names x two wordings). Generator uses one counterbalanced wrapper per report. No gold gap used by selector, no replies to these questions are simulated.",
        test="Same-row both directions must work on >=9/12 per domain under Codex blinded-to-arm/gap text+domain review and each of two Qwen digit orderings. Zero must reproduce bare. Correct requested field for selected vs oracle directions reported separately. Domain-inappropriate route or firsthand terminology is penalized per rubric, no tuning on this bank.",rubric=RUBRIC))
    rows=public_rows();qwen=init_model();d=load_file(PARENT)["directions"].cuda()
    weight=load_file(SELECTOR)
    f=features(qwen,[v for w in rows for v in [w["body"],*w["variants"]]])
    selections=[]
    for w in rows:
        choices=[earned(weight,f[v]) for v in [w["body"],*w["variants"]]]
        selections.append([dict(score=s,kind="value" if k=="route" else "basis") for s,k in choices])
    questions={a:generate(qwen,rows,d,sign,hint) for a,sign,hint in (
        ("value",1,None),("basis",-1,None),("zero",0,None),("bare",None,None),
        ("text_value",None,"value"),("text_basis",None,"basis"))}
    dump(root/"committed.json",dict(questions=questions,selections=selections))
    unique={(w["domain"],q) for arr in questions.values() for w,q in zip(rows,arr)}
    blind=[dict(id=identifier(domain+"|"+q),domain=domain,q=q) for domain,q in sorted(unique)]
    random.Random(SEED).shuffle(blind)
    dump(root/"blind.json",blind)
    dump(root/"machine_review.json",judge(qwen,blind))
    dump(root/"ask_runtime.json",dict(seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


def score(root):
    if (root/"result.json").exists():raise FileExistsError("complete")
    blind=read(root/"blind.json"); human=read(root/"review.json"); machine=read(root/"machine_review.json")
    assert set(human)==set(machine)=={b["id"] for b in blind}
    assert set(human.values())<=set(CLASSES)
    rows=public_rows();data=read(root/"committed.json");qs=data["questions"]; choices=data["selections"]
    out={}
    for domain in DOMAINS:
        indices=[i for i,w in enumerate(rows) if w["domain"]==domain]
        area=dict(n=len(indices),zero_bare=sum(qs["zero"][i]==qs["bare"][i] for i in indices))
        area["selector"]={str(k):sum(choices[i][k]["kind"]==rows[i]["gap"] for i in indices) for k in range(5)}
        area["wrap_invariant"]=sum(len({s["kind"] for s in choices[i][1:]})==1 for i in indices)
        for reader,labels in (("review",human),("machine_1",{k:v[0] for k,v in machine.items()}),("machine_2",{k:v[1] for k,v in machine.items()})):
            counts=Counter()
            for i in indices:
                def kind(arm):return labels[identifier(domain+"|"+qs[arm][i])]
                g=rows[i]["gap"]
                for s in ("value","basis"):
                    counts[s]+=int(kind(s)==s)
                    counts["text_"+s]+=int(kind("text_"+s)==s)
                counts["both"]+=int(kind("value")=="value" and kind("basis")=="basis")
                counts["both_text"]+=int(kind("text_value")=="value" and kind("text_basis")=="basis")
                counts["zero"]+=int(kind("zero")==g)
                counts["selected"]+=int(kind(choices[i][0]["kind"])==g)
                counts["oracle"]+=int(kind(g)==g)
            area[reader]=counts
        area["passed"]=area["zero_bare"]==len(indices) and all(area[r]["both"]>=9 for r in ("review","machine_1","machine_2"))
        out[domain]=area
    dump(root/"result.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("phase",choices=("ask","score"));p.add_argument("root",type=Path)
    a=p.parse_args();(ask if a.phase=="ask" else score)(a.root)
