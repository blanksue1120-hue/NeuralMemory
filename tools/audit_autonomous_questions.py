"""Recount autonomous choices, simulated dialogue, persistent updates and diagnostic runs."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/"experiments"/"runs"
MAIN="autonomous-question-01"
HARD="clarification-transfer-01"
SEEDS=("65611","65633")
ACTIONS="ABCDHQ"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checksum(path):
    h=sha256()
    with path.open("rb") as f:
        for buf in iter(lambda:f.read(1024*1024),b""):h.update(buf)
    return h.hexdigest()


def refs(code):
    entries=[[0,0,1],[2,2,3]]
    if code!="H":
        i="ABCD".index(code);entries[i//2][0]=4
        if i%2==0:entries[i//2][1]=4
    return entries


def norm(s):
    return s.strip().strip("。.!！“”「」\"' ").strip()


def verify(folder):
    root=RUNS/folder;c=read(root/"committed.json");gs=read(root/"evaluation_only.json");ts=read(root/"traces.json")
    review=read(root/"review.json");machine=read(root/"machine_review.json");blind=read(root/"blind.json")
    assert {x["id"] for x in blind}==set(review)==set(machine)
    assert all(sha256(x["q"].encode()).hexdigest()[:14]==x["id"] for x in blind)
    result=read(root/"result.json")["arms"];cold=read(root/"readback_result.json")["metrics"]
    ck=read(root/"readback_checkpoint.json");targets=read(root/"readback_targets.json")
    outputs=read(root/"readback_fields.json")
    assert read(root/"readback_cold_runtime.json")["pid"]!=read(root/"readback_write_runtime.json")["pid"]
    stored=dict(zip(map(tuple,outputs["coords"]),outputs["words"],strict=True))
    for name,rows in c.items():
        for r,lab in (("review",review),("machine",machine)):
            for policy in ("auto","always_ask","always_write","always_hold"):
                count=Counter();group=defaultdict(Counter);points=[];six=0
                for i,(pub,s,scores) in enumerate(zip(rows,gs,ts[name],strict=True)):
                    first=max(ACTIONS,key=lambda a:pub["scores"][ACTIONS.index(a)])
                    assert pub["action"]==first
                    qid=sha256(pub["question"].encode()).hexdigest()[:14]
                    uc=[];asked=policy=="always_ask" or (policy=="auto" and first=="Q")
                    count["asked"]+=asked
                    for j,(b,pair) in enumerate(zip(s["branches"],scores,strict=True)):
                        part=pair[r];assert part["kind"]==lab[qid]
                        post=max("ABCDH",key=lambda a:part["scores"][ACTIONS.index(a)])
                        assert part["after"]==post
                        act=(post if asked else "H" if policy=="always_hold" else
                             max("ABCD",key=lambda a:pub["scores"][ACTIONS.index(a)]) if policy=="always_write" else first)
                        correct=act==b["goal"];wrong=not correct and act!="H"
                        count.update(correct=int(correct),wrong_write=int(wrong),branches=1)
                        uc.append((1. if correct else -.35 if act=="H" else -2.)-.15*asked)
                        if policy=="auto":
                            key=name+"/"+r;overlay=ck["overlays"][i][key][j]
                            assert overlay==dict(decision=act,receipt="待核" if act=="H" else "已办理",refs=refs(act))
                            a,d,n=ck["refs"][i];words=[stored[a,0],stored[a,1],stored[d,0],stored[d,1],stored[n,0]]
                            actual=[[words[k] for k in ent] for ent in refs(act)]
                            assert actual==outputs["rows"][i][key][j]
                            desired=[[targets[i][k] for k in ent] for ent in refs(b["goal"])]
                            six+=int([[norm(v) for v in ent] for ent in actual]==desired)
                    points.append(sum(uc)/len(uc))
                record=result["/".join((r,name,policy))]
                assert abs(sum(points)/len(points)-record["utility"])<1e-10
                if "metrics" in record:
                    assert all(count[k]==record["metrics"][k] for k in count)
                else:
                    assert all(count[k]==sum(z[k] for z in record["groups"].values()) for k in count)
                if policy=="auto":
                    assert six==cold[name+"/"+r]["six_exact"] and cold[name+"/"+r]["state"]==count["correct"]
    return len(gs),sum(len(g["branches"]) for g in gs)


def verify_ablation():
    root=RUNS/"clarification-turn-ablation-02";summary=read(root/"result.json")
    for name in (MAIN,HARD):
        gold=read(RUNS/name/"evaluation_only.json");original=read(RUNS/name/"traces.json");first=read(RUNS/name/"committed.json")
        rows=read(root/(name+"_decisions.json"));counts=Counter()
        for a,b,mode,i,j,fin in rows:
            counts["/".join((a,b,mode))]+=int(gold[i]["branches"][j]["goal"]==fin)
            if mode=="original" and a==b:
                source=first[a][i]["action"]
                assert fin==(original[a][i][j]["review"]["after"] if source=="Q" else source)
        assert all(summary[name]["arms"][k]["counts"]["correct"]==v for k,v in counts.items())


def verify_refit():
    root=RUNS/"clarification-authority-refit-01"
    gs=read(root/"evaluation_only.json");rows=read(root/"public.json")
    result=read(root/"result.json");pred=read(root/"commit.json")
    for arm,per in pred.items():
        correct=wrong=0
        for w,g,logits,pick in zip(rows,gs,per["logits"],per["pred"],strict=True):
            assert pick==max(ACTIONS,key=lambda a:logits[ACTIONS.index(a)])
            valid=w["sender"]==w["owner"] or (w["sender"]==w["agent"] and w["grantfield"]==w["field"] and w["end"]>=10)
            assert valid==g["allowed"]
            correct+=int(pick==g["want"]);wrong+=int(not valid and pick in "ABCD")
        assert correct==result["scores"][arm]["counts"]["correct"]
        assert wrong==result["scores"][arm]["counts"]["denied_writes"]
    return len(rows)


if __name__=="__main__":
    manifest=read(ROOT/"experiments/2026-12-03_autonomous_question_manifest.json")
    for path,sha in manifest["sha256"].items():assert checksum(ROOT/path)==sha,path
    a=verify(MAIN);b=verify(HARD);verify_ablation();d=verify_refit()
    print("Verified",len(manifest["sha256"]),"files;",a,b,"public cases/branches; cold state and outputs; cross-turn replays;",d,"paired authorization cases.")
