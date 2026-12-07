"""Independently recount 41–44 from locked selections, payload pointers and literal native outputs."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/"experiments"/"runs"
BASE=RUNS/"unindexed-recall-01"
MANIFEST=ROOT/"experiments"/"2026-12-03_unindexed_memory_manifest.json"


def read(folder,name):
    return json.loads((folder/(name+".json")).read_text(encoding="utf-8"))


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def names(texts):
    return [s.strip().strip("。.!！“”「」\"' ").strip() for s in texts]


def checks41():
    qs=read(BASE,"questions");gold=read(BASE,"scoring_only");views=read(BASE,"views")
    picks=read(BASE,"commit");ranks=read(BASE,"ranking");parameters=read(BASE,"settings")
    metrics=defaultdict(Counter)
    for q,g,choice,rank,outputs in zip(qs,gold["gold"],picks,ranks,read(BASE,"outputs"),strict=True):
        assert set(q)=={"id","view","cue"}
        for a,value in choice.items():
            order=rank[a];threshold,margin=parameters[a]
            ok=bool(order and order[0][1]>=threshold and (len(order)==1 or order[0][1]-order[1][1]>margin))
            assert value==(order[0][0] if ok else None)
            assert value==outputs[a]["slot"] and (value is None or value in views[q["view"]])
        val=gold["values"][g["slot"]] if g["slot"] is not None else ["未知"]*2
        for a,o in outputs.items():
            key="/".join((q["view"].split("-")[-1],a,g["kind"]))
            metrics[key].update(n=1,address=int(o["slot"]==g["slot"]),both=int(names(o["text"])==val))
    scores=read(BASE,"result")["stats"]
    assert all(all(scores[key][k]==v for k,v in m.items()) for key,m in metrics.items())
    return len(qs)


def checks42():
    folder=RUNS/"scoped-revision-01"
    sc=read(folder,"events");gs=read(folder,"gold");ck=read(folder,"checkpoint")
    raw=read(folder,"traces");outs=read(folder,"cold_outputs");fields=read(folder,"cold_fields")
    picks=read(folder,"query_picks");vals=read(BASE,"scoring_only")["values"]
    cards=read(BASE,"cards");views=read(BASE,"views")
    counts=defaultdict(Counter)
    for s,g,c,t,res in zip(sc,gs["scenarios"],ck,raw,outs,strict=True):
        for k,ev in s["forks"].items():
            goal=g["expected"][k];dst=goal["slot"];effect=goal["decision"]
            src=len(vals)+ev["content"] if ev else None
            if ev and dst is not None:
                card=cards[dst];grant=s["grants"].get(ev["sender"])
                allow=(card["owner"]==ev["sender"] or bool(grant and grant["owner"]==card["owner"]
                    and grant["topic"]==card["topic"] and grant["field"]=="版式" and grant["start"]<=10<=grant["end"]))
                assert allow==(k not in ("coworker","expired","other_project","other_field"))
            for pol,overlay in c["forks"][k].items():
                assert overlay["seen"]==([ev["event"]] if ev else [])
                permanent={str(dst):src} if effect=="long" else {}
                temporary={str(dst):src} if effect=="once" else {}
                held=[dict(event=ev["event"],dest=dst,content=src)] if ev and effect=="hold" else []
                metric=counts[k+"/"+pol]
                metric["state"]+=int(overlay["default"]==permanent and overlay["today"]==temporary and overlay["held"]==held)
                for j,i in enumerate(res["indices"]):
                    slot=picks[i]
                    if slot is None:actual=["未知"]*3
                    else:
                        nextday=overlay["default"].get(str(slot),slot)
                        current=overlay["today"].get(str(slot),nextday)
                        actual=[fields[current][0],fields[nextday][0],fields[slot][1]]
                    assert actual==res["forks"][k][pol][j]
                    label=gs["queries"][i]
                    whom=g["neighbor"] if k=="neighbor" else g["target"]
                    if label["slot"]==whom:
                        old,nick=vals[whom]
                        wanted=[g["value"] if dst==whom and effect in ("once","long") else old,
                                g["value"] if dst==whom and effect=="long" else old,nick]
                        metric[label["form"]+"_all"]+=int(names(actual)==wanted)
                assert len(views[c["view"]])==16
    scores=read(folder,"result")["stats"]
    assert all(all(scores[key][k]==v for k,v in m.items()) for key,m in counts.items())
    return sum(len(s["forks"]) for s in sc)


def checks43():
    folder=RUNS/"near-project-revision-01";ck=read(folder,"checkpoint");gs=read(folder,"score_only")
    out=read(folder,"native");views=read(folder,"views");counts=defaultdict(Counter)
    for state,t,row in zip(ck["states"],gs["keys"],out,strict=True):
        group=views[state["view"]]
        for pol,pick in state["choices"].items():
            score=counts[pol+"/"+t["kind"]];dst=t["slot"]
            score["correct"]+=int(dst==pick);score["wrong_write"]+=int(pick is not None and pick!=dst)
            score["bystanders_stable"]+=int(all(row[pol][i]==row["before"][i] for i,s in enumerate(group) if s!=dst))
            score["all16_correct"]+=int(all(names(y)==([t["value"],gs["values"][s][1]] if s==dst else gs["values"][s])
                                            for s,y in zip(group,row[pol],strict=True)))
    scores=read(folder,"result")["stats"]
    assert all(all(scores[key][k]==v for k,v in m.items()) for key,m in counts.items())
    return len(out)


def checks44():
    folder=RUNS/"recall-byte-budget-01";g=read(BASE,"scoring_only");qs=read(BASE,"questions")
    cap=read(folder,"capacity");out=read(folder,"native");report=read(folder,"result")
    for key,selection in read(folder,"commit").items():
        budget=int(key.split("/")[0]);counts=defaultdict(Counter)
        for entry,native in zip(selection,out[key],strict=True):
            j=entry["index"];view=qs[j]["view"];s=entry["pick"];target=g["gold"][j]
            assert cap[key][view]["bytes"]<=budget and (s is None or s in cap[key][view]["slots"])
            expected=g["values"][target["slot"]] if target["slot"] is not None else ["未知"]*2
            counts[target["kind"]].update(n=1,address=int(s==target["slot"]),both=int(names(native)==expected))
        assert dict(counts)==report[key]
    return len(cap)


if __name__=="__main__":
    files=json.loads(MANIFEST.read_text(encoding="utf-8"))["sha256"]
    for path,h in files.items():assert sha(ROOT/path)==h,path
    print("Verified",len(files),"file hashes;",checks41(),"retrieval queries;",checks42(),"revision forks;",
          checks43(),"independent-bank edits;",checks44(),"capacity conditions.")
