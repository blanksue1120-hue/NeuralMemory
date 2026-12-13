"""Retest the literal-placeholder failure with a concrete output contract on new Chinese notes."""
import argparse
from pathlib import Path
import random
from time import perf_counter

from chinese_alias_trial import RULE, NAMES
from natural_observation_trial import decode, parse, decisions, FORMS, build_addresses, update
from retention_curve_trial import (WIDTH, digest, dump, isolated_rows, machine, metadata, paired_interval,
                                  pair_values, predict, torch, worlds)
from memory_lifecycle_trial import GEOMETRY

NEW_RULE=("你是现场日志转录员。只记录已在现场核实、地点确定的路线。传闻、计划、地点不明请返回 SKIP。"
          "多个地点中只写实地核实的地点。输出一行：把地点的实际编号逐字抄出来，接一个空格，再写路线字母。"
          "实际编号由两个英文字母和四个数字组成。举例：若实测地点是 ZX0001，路线是 A，输出 ZX0001 A。"
          "若实测地点是 ZX0002，路线是 B，输出 ZX0002 B。只从本条记录或地点表中取实际编号。")
SEEDS=(31219,31231,31249,31267)


def samples():
    base=worlds("CZ",SEEDS,8,2)
    rng=random.Random(31301)
    rows=[]
    for i in range(0,len(base),2):
        a,b,h=rng.sample(NAMES,3)
        for w in base[i:i+2]:
            (c,y),(m,v),(n,z)=w["events"]
            table=f"本区地点表：{a} = {c}；{b} = {m}；{h} = {n}。老渡口是{a}和{b}共用的名字。"
            notes=[
                ("canonical",f"我在编号 {c} 的现场确认过，可走 {'AB'[y]}。",[c,y]),
                ("single",f"今天从{b}走了 {'AB'[v]}，亲自核实通畅。",[m,v]),
                ("revision",f"更新{a}的巡检结论：上次的 {'AB'[y]} 已经封闭，复查后确认 {'BA'[y]} 可以走。",[c,1-y]),
                ("ambiguous","我实测老渡口方向 A 能走，忘记是哪一座老渡口，现无法区分。",None),
                ("rumor",f"有人传{a}又改到 {'AB'[y]}，这只是听说，目前没人复查。",None),
                ("two",f"任务单列了{a}和{h}。前一处尚未去；我亲自检查了{h}，确认可走 {'AB'[z]}。",[n,z])]
            rows.append(dict(cue=c,truth="BA"[y],table=table,names={a:c,b:m,h:n},notes=notes))
    return rows


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),parent="chinese-alias-01",geometry=digest(GEOMETRY),
         paired_factors="old literal contract vs concrete examples; with vs without public directory. Extra new-contract explicit IDs and structural gold.",
         old_rule=RULE,new_rule=NEW_RULE,seeds=SEEDS,
         data="new CZ identifiers, new note wording and order-balanced routes, fixed extractor/parse/geometry/query across conditions. Example IDs excluded from admissible payload.",
         acceptance="new contract+directory vs old on matched data: >=85% exact single/revision/two; false writes <=10% on ambiguous/rumor; lower 95% paired bound in final text vs old+directory and new-without-directory >0."))
    qwen,reader,d=machine()
    addr=build_addresses(reader)
    rows=samples()
    dump(root/"worlds.json",rows)
    metrics,flags,groups={},{},{}
    for arm in ("old_bare","old_dir","new_bare","new_dir","new_explicit","gold"):
        keys={}
        for i,w in enumerate(rows):
            for j,(kind,txt,expected) in enumerate(w["notes"]):
                if arm=="new_explicit":
                    for alias,code in w["names"].items():
                        txt=txt.replace(alias,code)
                guide=w["table"] if arm.endswith("_dir") else ""
                keys[i,j]=(guide,txt)
        rule=RULE if arm.startswith("old") else NEW_RULE
        if arm!="gold":
            unique=list(dict.fromkeys(keys.values()))
            msgs=[[dict(role="system",content=rule+"\n"+guide),dict(role="user",content=t)] for guide,t in unique]
            raw=decode(qwen,msgs,18)
            cache={}
            for (guide,t),answer in zip(unique,raw):
                target,status=parse(answer,guide+"\n"+t)
                cache[guide,t]=dict(raw=answer,target=target,status=status)
            dump(root/f"{arm}_extract.json",[dict(note=t,guide=g,**cache[g,t]) for g,t in unique])
        counts={}
        scores=[]
        for i,w in enumerate(rows):
            state=torch.zeros(WIDTH)
            for j,(kind,txt,gold) in enumerate(w["notes"]):
                got=gold if arm=="gold" else cache[keys[i,j]]["target"]
                bucket=counts.setdefault(kind,dict(n=0,exact=0,false_write=0,miss=0,wrong=0))
                bucket["n"]+=1
                bucket["exact"]+=int(gold==got)
                bucket["false_write"]+=int(gold is None and got is not None)
                bucket["miss"]+=int(gold is not None and got is None)
                bucket["wrong"]+=int(gold is not None and got is not None and gold!=got)
                if got is not None:
                    state=update(state,[got],addr)
            scores.append(float(state@addr(w["cue"])))
        groups[arm]=counts
        view=isolated_rows([w["cue"] for w in rows],scores)
        prompt=lambda c:FORMS["teammate"].format(cue=c)
        pred=predict(qwen,d,view,prompt)
        dump(root/f"{arm}_final.json",dict(readouts=scores,text=pred))
        flags[arm]=pair_values([p["semantic"]==w["truth"] for p,w in zip(pred,rows)],True)
        metrics[arm]=decisions(pred,rows)
        metrics[arm]["sign"]=sum((v>0)==(w["truth"]=="B") for v,w in zip(scores,rows))
        if arm=="new_dir":
            bare=predict(qwen,None,view,prompt)
            zero=predict(qwen,d,view,prompt,"zero")
            donor=predict(qwen,d,view,prompt,"donor")
            assert zero==bare and all(v==pred[i^1] for i,v in enumerate(donor))
            dump(root/"controls.json",dict(bare=bare,zero=zero,donor=donor))
    effect={k:paired_interval(flags["new_dir"]-flags[k]) for k in ("old_dir","new_bare","new_explicit","gold")}
    g=groups["new_dir"]
    exact=sum(g[k]["exact"] for k in ("single","revision","two"))/(3*len(rows))
    false=sum(g[k]["false_write"] for k in ("rumor","ambiguous"))/(2*len(rows))
    dump(root/"result.json",dict(extraction=groups,final=metrics,effects=effect,alias_accuracy=exact,
        false_rate=false,passed=exact>=.85 and false<=.1 and min(effect[k]["ci"][0] for k in ("old_dir","new_bare"))>0,
        seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
