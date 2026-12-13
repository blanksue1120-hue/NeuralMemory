"""Independently aggregate paired position changes and natural follow-up outcomes."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

from scope_clause_trial import CLAUSES, CATS, MODELS, WEIGHTS, digest, read, material


def audit(root):
    ws,gs=material()
    assert (ws,gs)==(read(root/"public.json"),read(root/"evaluation_only.json"))
    protocol=read(root/"protocol.json")
    assert all(digest(WEIGHTS/(k+".safetensors"))==h for k,h in protocol["weights"].items())
    assert digest(Path(__file__).with_name("scope_clause_trial.py"))==protocol["source"]
    assert len(ws)==len({w["id"] for w in ws})==232
    assert sum(len(s["branches"]) for s in gs)==392
    cs=read(root/"committed.json");ts=read(root/"traces.json");scores=read(root/"result.json")
    rc=read(root/"readback_result.json");ck=read(root/"readback_checkpoint.json")
    assert digest(root/"readback_checkpoint.json")==rc["checkpoint_sha"]
    assert read(root/"readback_cold_runtime.json")["pid"]!=read(root/"readback_write_runtime.json")["pid"]
    for arm in MODELS:
        for tag in ("review","machine"):
            key=arm+"/"+tag;groups=defaultdict(dict);ct=defaultdict(Counter);total=0
            for i,(w,s,e,ps) in enumerate(zip(ws,gs,cs[arm],ts[arm],strict=True)):
                cat=s["category"];m=ct[cat];asked=e["action"]=="Q"
                firstok=(asked and ps[0][tag]["kind"]==("scope" if cat=="missing" else "target")) if cat in ("missing","target") else e["action"]==s["branches"][0]["goal"]
                m["direct_or_relevant"]+=firstok;m["asked"]+=asked
                m["direct_long"]+=e["action"] in "AC"
                for j,(p,b) in enumerate(zip(ps,s["branches"],strict=True)):
                    v=p[tag];a=v["after"] if asked else e["action"]
                    assert ck["overlays"][i][key][j]["decision"]==a
                    total+=a==b["goal"];m["rescued"]+=asked and a==b["goal"]
                if cat in CATS:
                    parts=w["note"].rstrip("。").split("。")
                    clause=parts.pop(s["position"]);assert clause==CLAUSES[s["family"]][CATS.index(cat)]
                    groups[(cat,s["domain"],s["rev"],s["family"])][s["position"]]=(tuple(parts),firstok)
            assert total==scores[key]["all"]["exact"]==rc["metrics"][key]["state"]
            for (cat,*_),group in groups.items():
                assert set(group)==set(range(3)) and len({v[0] for v in group.values()})==1
                ok=[group[pos][1] for pos in range(3)]
                ct[cat]["all_positions_ok"]+=all(ok);ct[cat]["position_flips"]+=len(set(ok))>1
            print(key,total,[(cat,dict(ct[cat])) for cat in CATS])
    print("232 first turns, 392 forks, six policy/reader combinations and cold decisions verified.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    audit(p.parse_args().root)

