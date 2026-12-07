"""Offline consistency checks for study 50 incl. natural forks, controls and cold outputs."""
import argparse
import hashlib
import json
from pathlib import Path


from record_activation_trial import norm


def audit(root):
    def data(name):
        return json.loads((root/(name+".json")).read_text(encoding="utf8"))
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    protocol=data("protocol")
    assert sha(Path(__file__).with_name("scope_policy_trial.py"))==protocol["code"]
    assert sha(Path(__file__).with_name("scope_policy_wording.py"))==data("wording_protocol")["source"]
    for seed,h in protocol["parents"].items():
        assert sha(root.parent/"autonomous-question-01"/f"fit_{seed}.safetensors")==h
        for mode in ("parts","flat"):
            assert len(data(f"train_{seed}_{mode}")["losses"])==protocol["steps"]==len(data(f"batches_{seed}"))
    rows=data("public");gs=data("evaluation_only");es=data("committed");tr=data("traces")
    scores=data("result");cold=data("readback_result");extra=data("wording_result")
    assert len({w["id"] for w in rows})==len(gs)==160
    assert sum(len(s["branches"]) for s in gs)==288
    assert len(es)==7 and len(data("wording_public")["keys"])==192
    assert sha(root/"readback_checkpoint.json")==cold["checkpoint_sha"]
    assert data("readback_write_runtime")["pid"]!=data("readback_cold_runtime")["pid"]
    coldrows=data("readback_fields")["rows"];goldwords=data("readback_targets")
    for name,arr in es.items():
        for tag in ("review","machine"):
            key=name+"/"+tag;correct=0;checked_words=0
            # Independently reconstruct both subjects' three reference fields from ground truth.
            for i,(s,e,parts) in enumerate(zip(gs,arr,tr[name],strict=True)):
                for j,(b,p) in enumerate(zip(s["branches"],parts,strict=True)):
                    code=p[tag]["after"] if e["action"]=="Q" else e["action"]
                    correct+=code==b["goal"]
                    goal=b["goal"]
                    refs=[[0,0,1],[2,2,3]]
                    if goal in "ABCD":
                        entity="ABCD".index(goal)//2
                        refs[entity][0]=4
                        if goal in "AC":refs[entity][1]=4
                    desired=[[goldwords[i][v] for v in rs] for rs in refs]
                    raw=coldrows[i][key][j]
                    checked_words+=[[norm(x) for x in words] for words in raw]==desired
            assert correct==scores[key]["correct"]==cold["metrics"][key]["state"]==extra[key]["auto_correct"]
            assert checked_words==cold["metrics"][key]["six_exact"]
    print("160 public requests, 288 forks, 192 surface controls, 7 model arms, 14 full score/cold checks.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    audit(p.parse_args().root)

