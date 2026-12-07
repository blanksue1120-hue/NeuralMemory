"""Commit actual first/second-turn decisions and verify cross-process current/future memory use."""
import argparse
from collections import Counter,defaultdict
import os
from pathlib import Path
import random
from time import perf_counter

from safetensors.torch import load_file
from autonomous_question_trial import SEEDS_FIT,branches
from clarification_worlds import apply
from memory_trial import digest,dump,read
from one_question_trial import init_model,torch
from record_activation_trial import norm
from record_codec_trial import unpack
from record_layer_transfer import read_memory
from unindexed_recall_trial import store_bodies

QUESTIONS=("这份交班选定的设置名称是什么？","收件人登记的昵称是什么？")


def setup(folder):
    if (folder/"readback_checkpoint.json").exists():raise FileExistsError("checkpoint exists")
    public=read(folder/"public.json");secrets=read(folder/"evaluation_only.json")
    committed=read(folder/"committed.json");traces=read(folder/"traces.json")
    # Empty worlds get the same two old records and same proposed replacement across all policies.
    rng=random.Random(66119);docs=[];keys=[];eval_values=[];overlays=[]
    for i,(w,s) in enumerate(zip(public,secrets,strict=True)):
        labels=rng.sample([a+b for a in "雾溪浦岑晴暖沧茜" for b in "杉竹笛砚墨帆茗荷"],5)
        v=[labels[0]+"款",labels[1]+"客",labels[2]+"款",labels[3]+"客",w["value"]]
        slots=[]
        for offset in (0,2):
            slots.append(len(docs))
            docs.append(f"交班记录：选定的设置名称是{v[offset]}，收件人登记的昵称叫{v[offset+1]}。")
        slots.append(len(docs));docs.append(f"申请中给出的新设置名称是{v[4]}。")
        keys.append(slots);eval_values.append(v)
        rec={}
        for name,e in committed.items():
            for reader in ("review","machine"):
                opts=[]
                for b,asked,final,kind in branches(e[i],traces[name][i],s,reader,"auto"):
                    # Only the model's actual choice (never b / truth) selects the write.
                    opts.append(dict(decision=final,receipt="待核" if final=="H" else "已办理",refs=apply(final,4)))
                rec[name+"/"+reader]=opts
        overlays.append(rec)
    qwen=init_model();store_bodies(qwen,docs,folder/"readback_payloads.safetensors")
    dump(folder/"readback_checkpoint.json",dict(refs=keys,overlays=overlays))
    dump(folder/"readback_targets.json",eval_values)
    dump(folder/"readback_write_runtime.json",dict(pid=os.getpid(),texts=len(docs),bytes=(folder/"readback_payloads.safetensors").stat().st_size))


def cold(folder):
    if (folder/"readback_fields.json").exists():raise FileExistsError("cold result exists")
    start=perf_counter();qwen=init_model()
    mem=unpack(load_file(folder/"readback_payloads.safetensors"),8)
    c=read(folder/"readback_checkpoint.json")
    # Same decoded value is reused only when both stored record index and query are identical.
    jobs=[];coords=[]
    for a,b,n in c["refs"]:
        for s,f in ((a,0),(a,1),(b,0),(b,1),(n,0)):
            if (s,f) not in coords:
                jobs.append(dict(mem=s,question=QUESTIONS[f]));coords.append((s,f))
    raw=read_memory(qwen,jobs,6,mem);lookup=dict(zip(coords,raw,strict=True));rows=[]
    for refs,arms in zip(c["refs"],c["overlays"],strict=True):
        a,b,n=refs;table=[lookup[a,0],lookup[a,1],lookup[b,0],lookup[b,1],lookup[n,0]]
        rows.append({k:[[[table[j] for j in entity] for entity in r["refs"]] for r in choices] for k,choices in arms.items()})
    dump(folder/"readback_fields.json",dict(coords=coords,words=raw,rows=rows))
    dump(folder/"readback_cold_runtime.json",dict(pid=os.getpid(),seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


def score(folder):
    if (folder/"readback_result.json").exists():raise FileExistsError("scored")
    c=read(folder/"readback_checkpoint.json");g=read(folder/"evaluation_only.json")
    v=read(folder/"readback_targets.json");outputs=read(folder/"readback_fields.json")
    calc=dict(zip(map(tuple,outputs["coords"]),outputs["words"],strict=True));metrics=defaultdict(Counter)
    for i,(s,rows,out) in enumerate(zip(g,c["overlays"],outputs["rows"],strict=True)):
        a,b,n=c["refs"][i];actual=[calc[a,0],calc[a,1],calc[b,0],calc[b,1],calc[n,0]]
        for name,choices in rows.items():
            for tr,y,branch in zip(choices,out[name],s["branches"],strict=True):
                truth=branch["goal"];gold=apply(truth,4);before=apply("H",4)
                counts=metrics[name]
                counts["n"]+=1;counts["state"]+=int(gold==tr["refs"] and ((tr["receipt"]=="待核")==(truth=="H")))
                desired=[[v[i][idx] for idx in entity] for entity in gold]
                counts["six_exact"]+=int([list(map(norm,entity)) for entity in y]==desired)
                oracle=[[norm(actual[idx]) for idx in entity] for entity in gold]
                counts["oracle_exact"]+=int(oracle==desired)
                stable=all(y[e][k]==actual[before[e][k]] for e in range(2) for k in range(3) if before[e][k]==gold[e][k])
                counts["protected_fields_stable"]+=int(stable)
    assert read(folder/"readback_cold_runtime.json")["pid"]!=read(folder/"readback_write_runtime.json")["pid"]
    dump(folder/"readback_result.json",dict(metrics=metrics,checkpoint_sha=digest(folder/"readback_checkpoint.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("phase",choices=("setup","cold","score"));p.add_argument("root",type=Path)
    a=p.parse_args();{"setup":setup,"cold":cold,"score":score}[a.phase](a.root)
