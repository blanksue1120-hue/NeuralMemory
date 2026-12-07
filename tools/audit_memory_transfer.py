"""Read-only cross-check of experiments 35–40. Run at the local project root."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/"experiments"/"runs"
MANIFEST=ROOT/"experiments"/"2026-12-03_memory_transfer_manifest.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def check_forks(kind):
    root=RUNS/f"pending-forks-{kind}-02"
    old=RUNS/f"pending-forks-{kind}-01"
    assert sha(root/"live_children.json")==sha(root/"cold_children.json")==sha(old/"cold_children.json")
    assert sha(root/"live_controls.json")==sha(root/"cold_controls.json")
    assert read(root/"cold_runtime.json")["pid"]!=read(root/"live_runtime.json")["pid"]
    rows=read(root/"cold_children.json");reads=read(root/"readbacks.json")["native"]
    parent=read(root/"parent.json");future={w["id"]:w for w in read(root/"future.json")}
    worlds={w["id"]:w for w in read(root/"worlds.json")}
    stats=defaultdict(Counter);gold=read(root/"score_only.json")
    for row,raw in zip(rows,reads,strict=True):
        sid,arm,fork=row["id"],row["arm"],row["fork"]
        assert set(future[sid])=={"id","domain","entity","anchor","events"}
        w=worlds[sid];ev=future[sid]["events"][fork]
        ids=parent[sid][arm]["seen"]+([ev["id"]] if ev else [])
        assert row["seen"]==ids and len(set(ids))==len(ids)
        if fork=="confirm": assert ev["value"] is None
        if fork=="bystander": assert row["target"]==parent[sid][arm]["slots"][w["entity"]]
        else: assert row["anchor"]==parent[sid][arm]["slots"][w["anchor"]]
        g=gold[sid][fork]
        state=tuple(row["target"][k] for k in ("current","pending"))==(g["current"],g["pending"])
        anchor=(row["anchor"]["current"],row["anchor"]["pending"])==(g["anchor"],None)
        hit=raw.strip().rstrip("。.!！").strip()==g["action"]
        key="/".join((row["domain"],arm,fork))
        for k,b in dict(n=True,joint_state=state and anchor,native=hit,state_and_native=hit and state and anchor).items():
            stats[key][k]+=int(b)
    report=read(root/"result.json")
    for k,count in stats.items():
        assert all(report["stats"][k][f]==n for f,n in count.items())
    assert report["cold_rows"]==len(rows)
    return len(rows)


def check_questions():
    root=RUNS/"question-domain-transfer-01"
    blind=read(root/"blind.json");rated=read(root/"review.json");machines=read(root/"machine_review.json")
    assert {b["id"] for b in blind}==set(rated)==set(machines)
    assert all(hashlib.sha256((b["domain"]+"|"+b["q"]).encode()).hexdigest()[:14]==b["id"] for b in blind)
    data=read(root/"committed.json");qs=data["questions"];scores=read(root/"result.json")
    assert qs["zero"]==qs["bare"]
    # Public ordering is domain, template, repetition, alternating known gaps.
    for d,domain in enumerate(("road","stock","preference")):
        indices=range(d*12,(d+1)*12)
        for r,labs in (("review",rated),("machine_1",{k:l[0] for k,l in machines.items()}),
                      ("machine_2",{k:l[1] for k,l in machines.items()})):
            def kind(i,arm):return labs[hashlib.sha256((domain+"|"+qs[arm][i]).encode()).hexdigest()[:14]]
            both=sum(kind(i,"value")=="value" and kind(i,"basis")=="basis" for i in indices)
            assert scores[domain][r]["both"]==both
            selected=sum(kind(i,data["selections"][i][0]["kind"])==("basis" if i%2 else "value") for i in indices)
            assert scores[domain][r]["selected"]==selected
    return len(blind)


def check_representation(name,parent=None):
    folder=RUNS/name;data=RUNS/parent if parent else folder
    cases=read(data/"scoring_records.json");jobs=read(folder/"queries.json")
    outputs=read(folder/"cold.json");result=read(folder/"result.json")
    if parent is None:outputs["full"]=read(data/"full_text.json")
    for j in jobs:
        assert set(j)=={"id","domain","field","question","mem","donor"}
        assert j["id"]==cases[j["mem"]]["id"] and j["donor"]==j["mem"]^1
        assert all(v not in j["question"] for v in cases[j["mem"]]["values"])
    for a,arr in outputs.items():
        by=defaultdict(list)
        for j,text in zip(jobs,arr,strict=True):
            index=j["donor"] if a.endswith("_donor") else j["mem"]
            gold=cases[index]["values"][j["field"]]
            by[j["domain"]].append(text.strip().strip("。.!！“”「」\"' ").strip()==gold)
        for domain,hits in by.items():
            metric=result[domain][a] if parent else result[domain]["stats"][a]
            assert metric["exact"]==sum(hits)
            assert metric["both"]==sum(x and y for x,y in zip(hits[::2],hits[1::2]))
    return len(jobs)


if __name__=="__main__":
    files=read(MANIFEST)["sha256"]
    assert all(sha(ROOT/p)==expected for p,expected in files.items())
    print("Verified",len(files),"file hashes;",check_forks("road"),check_forks("transfer"),"fork outcomes;",
          check_questions(),"blinded questions;",
          [check_representation(n) for n in ("record-activation-01","record-layer-transfer-01")],
          check_representation("record-codec-01","record-layer-transfer-01"),"native query cases per representation study.")
