"""Read-only checks of all semantic labels, paired write decisions, menus and bridges."""
import argparse
import hashlib
import json
from pathlib import Path


def read(folder,name):
    return json.loads((folder/(name+".json")).read_text(encoding="utf8"))


def audit(root):
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    protocol=read(root,"protocol");parent=root.parent/"scope-clause-01"
    for k,h in protocol["parent"].items():assert sha(parent/(k+".json"))==h
    for k,h in protocol["weights"].items():assert sha(root.parent/"scope-policy-01"/(k+".safetensors"))==h
    assert sha(Path(__file__).with_name("scope_semantic_readout.py"))==protocol["code"]
    cases=read(root,"public");gs=read(root,"keys");labels=read(root,"labels")
    results=read(root,"results");raw=read(root,"raw")
    for i in range(0,48,2):
        assert cases[i]["note"].replace("往后都用旧设置","往后都用新设置")==cases[i+1]["note"]
        assert cases[i]["titles"]==cases[i+1]["titles"]
    for arm,trial in raw.items():
        full=[];menus=[];actions=[];bridges={k:[] for k in trial["bridge"]}
        for i,g in enumerate(gs):
            answers=[];options=[]
            for h in ("now","next"):
                e=trial["horizons"][h][i]
                expected="new" if h=="now" or g["period"]=="long" else "old" if g["period"]=="once" else "unknown"
                uid=hashlib.sha256((h+"|"+cases[i]["value"]+"|"+e["words"]).encode()).hexdigest()[:20]
                assert e["id"]==uid
                answers.append(labels[uid]==expected)
                for v in ("old","new","unknown"):
                    assert {o["order"].index(v) for o in e["options"]}=={0,1,2}
                for o in e["options"]:
                    p=o["order"][o["scores"].index(max(o["scores"]))]
                    assert p==o["answer"];options.append(p==expected)
            full.append(all(answers));menus.append(all(options))
            actions.append(results[arm]["cases"][i]["action"]==g["goal"])
            if i<48:
                for mode,arr in trial["bridge"].items():
                    row=arr[i];assert row["action"]=="ABCDHQ"[row["scores"].index(max(row["scores"]))]
                    bridges[mode].append(row["action"]==g["goal"])
        m=results[arm]["metrics"]
        for kind,arr in (("free",full),("menu",menus),("action_ok",actions),*bridges.items()):
            assert sum(arr[i] and arr[i+1] for i in range(0,48,2))==m["pair/"+kind]
        print(arm,"both free right but action wrong",sum(x and not y for x,y in zip(full[:48],actions[:48])))
    print("72 letters, 432 free texts, 1296 menus, 432 note-conditioned actions, parent/source hashes verified.")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    audit(p.parse_args().root)

