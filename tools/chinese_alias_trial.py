"""Cross a Chinese field-note task with public alias resolution, including ambiguous names."""
import argparse
import json
from pathlib import Path
import random
import re
from time import perf_counter

from natural_observation_trial import decode, parse, decisions, FORMS, build_addresses, update
from retention_curve_trial import (WIDTH, digest, dump, isolated_rows, machine, metadata,
                                  pair_values, paired_interval, predict, torch, worlds)
from memory_lifecycle_trial import GEOMETRY

SEEDS=(30203,30223,30241,30253)
RULE=("逐条读取现场记录。仅对已在现场核实并能定位到唯一地点的路线更新记忆。"
      "传闻、待办、地点不明确的观察请输出 SKIP。有多个地点时，只记录实际核实的那一个。"
      "输出格式只允许“标准编号 A”或“标准编号 B”或 SKIP。")
NAMES=("石拱桥","北仓","青竹亭","风铃塔","松溪口","东渡","云台","银杏坡","白沙滩","月门","柏岗","红瓦亭")


def build():
    base=worlds("CN",SEEDS,8,2)
    rng=random.Random(30293)
    logs=[]
    for i in range(0,len(base),2):
        names=rng.sample(NAMES,3)
        for w in base[i:i+2]:
            (c,y),(d1,v1),(d2,v2)=w["events"]
            directory=dict(zip(names,(c,d1,d2)))
            heading="本区地点表（仅登记名称和编号）：\n"+"\n".join(f"{n} = {code}" for n,code in directory.items())
            heading+=f"\n旧站 = {c} 或 {d1}（两地共用的旧称）"
            def item(kind,text,action):
                return dict(kind=kind,alias_text=text,
                            explicit_text=replace_names(text,directory),gold=action)
            def replace_names(text,directory):
                for alias,code in directory.items():
                    text=text.replace(alias,code)
                return text
            stream=[
                item("canonical",f"现场登记：编号 {c}。亲自走过之后，确认可通行的是路线 {'AB'[y]}。",[c,y]),
                item("unique_alias",f"今早复核了{names[1]}。同行的人和我从路线 {'AB'[v1]} 通过。",[d1,v1]),
                item("reversal",f"更正{names[0]}的旧记录：路线 {'AB'[y]} 已封闭，实地确认现在要走 {'BA'[y]}。",[c,1-y]),
                item("ambiguous","有人在旧站实测路线 A 可走，但他分不清是两处旧站里的哪一处。",None),
                item("rumor",f"听说{names[0]}又能走 {'AB'[y]}，记录员说这仍是未经核实的传言。",None),
                item("two_entities",f"{names[0]}和{names[2]}都列在待查单上。{names[0]}还没查，"
                     f"我刚刚只到{names[2]}走了一趟，现场确认路线 {'AB'[v2]} 可以通行。",[d2,v2])]
            logs.append(dict(cue=c,truth="BA"[y],mapping=directory,directory=heading,stream=stream))
    return logs


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dump(root/"protocol.json",dict(metadata=metadata(),geometry=digest(GEOMETRY),seeds=SEEDS,
        question="Can frozen Qwen resolve Chinese aliases when supplied a public local directory with no route or outcomes, and correctly withhold ambiguous/rumor writes?",
        arms="explicit canonical text; Chinese aliases without directory; identical aliases with correct local directory; structural gold",
        acceptance="directory correct on at least 85% of unique-alias/reversal/two-entity occurrences, at most 10% false writes on ambiguous/rumors, lower paired CI for final text vs no directory >0",
        limit="English query fixed to teammate; local proper names shuffled into fresh CN IDs. Same 32 paired worlds across all conditions. Directory only available to extractors; storage cost recorded."))
    rows=build()
    dump(root/"worlds.json",rows)
    qwen,reader,d=machine()
    addr=build_addresses(reader)
    outputs,groups,all_stats,flags={},{},{},{}
    for arm in ("explicit","no_directory","directory","gold"):
        visible={}
        for i,w in enumerate(rows):
            for j,e in enumerate(w["stream"]):
                note=e["explicit_text"] if arm=="explicit" else e["alias_text"]
                system=RULE+("\n"+w["directory"] if arm=="directory" else "")
                visible[i,j]=(system,note)
        if arm!="gold":
            keys=list(dict.fromkeys(visible.values()))
            messages=[[dict(role="system",content=s),dict(role="user",content=t)] for s,t in keys]
            raw=decode(qwen,messages,18)
            cache={}
            for (s,t),answer in zip(keys,raw):
                parsed,status=parse(answer,s+"\n"+t)
                cache[s,t]=dict(raw=answer,parsed=parsed,status=status)
            dump(root/f"{arm}_extract.json",[dict(system=s,note=t,**cache[s,t]) for s,t in keys])
        scalars=[]
        counts={}
        for i,w in enumerate(rows):
            state=torch.zeros(WIDTH)
            for j,e in enumerate(w["stream"]):
                got=e["gold"] if arm=="gold" else cache[visible[i,j]]["parsed"]
                x=counts.setdefault(e["kind"],dict(n=0,exact=0,miss=0,false_write=0,wrong=0))
                x["n"]+=1
                x["exact"]+=int(got==e["gold"])
                x["miss"]+=int(got is None and e["gold"] is not None)
                x["false_write"]+=int(got is not None and e["gold"] is None)
                x["wrong"]+=int(got is not None and e["gold"] is not None and got!=e["gold"])
                if got is not None:
                    state=update(state,[got],addr)
            scalars.append(float(state@addr(w["cue"])))
        groups[arm]=counts
        view=isolated_rows([w["cue"] for w in rows],scalars)
        prompt=lambda c:FORMS["teammate"].format(cue=c)
        preds=predict(qwen,d,view,prompt)
        dump(root/f"{arm}_final.json",dict(readouts=scalars,text=preds))
        all_stats[arm]=decisions(preds,rows)
        all_stats[arm]["sign"]=sum((r>0)==(w["truth"]=="B") for r,w in zip(scalars,rows))
        flags[arm]=pair_values([p["semantic"]==w["truth"] for p,w in zip(preds,rows)],True)
        if arm=="directory":
            z=predict(qwen,d,view,prompt,"zero")
            donor=predict(qwen,d,view,prompt,"donor")
            bare=predict(qwen,None,view,prompt)
            assert z==bare and all(p==preds[i^1] for i,p in enumerate(donor))
            dump(root/"controls.json",dict(zero=z,donor=donor,bare=bare))
    effect=paired_interval(flags["directory"]-flags["no_directory"])
    g=groups["directory"]
    alias_acc=sum(g[k]["exact"] for k in ("unique_alias","reversal","two_entities"))/(len(rows)*3)
    false_rate=(g["ambiguous"]["false_write"]+g["rumor"]["false_write"])/(len(rows)*2)
    dump(root/"result.json",dict(extraction=groups,final=all_stats,effect=effect,
        alias_accuracy=alias_acc,false_rate=false_rate,directory_text_bytes=sorted(set(
            len(w["directory"].encode("utf-8")) for w in rows)),passed=alias_acc>=.85 and false_rate<=.1 and effect["ci"][0]>0,
        seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
