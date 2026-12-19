"""Read-only 4B-63 replay audit. No model inference or writes."""
from __future__ import annotations

import argparse
from collections import defaultdict
import math
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True

import stage2_fork_diag_63 as S

D, E, M = S.D,S.E,S.M
check, read = S.check,S.read


def same(a,b,path="result"):
    if isinstance(a,dict):
        check(isinstance(b,dict) and set(a)==set(b),path+" keys")
        for k,v in a.items():
            same(v,b[k],path+"/"+k)
    elif isinstance(a,(tuple,list)):
        check(isinstance(b,(list,tuple)) and len(a)==len(b),path+" length")
        for i,(x,y) in enumerate(zip(a,b,strict=True)):
            same(x,y,path+f"/{i}")
    elif isinstance(a,float):
        check(isinstance(b,(float,int)) and math.isfinite(a) and math.isfinite(b) and abs(a-b)<1e-12,
              f"{path}: {a} vs {b}")
    else:
        check(a==b,f"{path}: {a} vs {b}")


def bootstrap(records,a,b):
    # Independently resample complete trajectory clusters, preserving within-cluster multiplicity.
    groups = {}
    for r in records:
        h = r["hits"]
        if a in h and b in h:
            groups.setdefault(tuple(r["cluster"]),[]).append(h[a]-h[b])
    if not groups:
        return None
    rng = D.np.random.default_rng(S.SEED)
    choices = rng.integers(0,len(groups),size=(S.DRAWS,len(groups)))
    clusters = list(groups.values())
    total = D.np.asarray([sum(xs) for xs in clusters])
    count = D.np.asarray([len(xs) for xs in clusters])
    boot = total[choices].sum(axis=1)/count[choices].sum(axis=1)
    return dict(clusters=len(groups),n=int(count.sum()),delta=float(total.sum()/count.sum()),
                ci95=D.np.quantile(boot,[.025,.975]).tolist())


def physical_manifest(root):
    S.chain(root,S.PHASES)
    for phase in S.PHASES:
        m = read(root/(phase+".manifest.json"))
        check(isinstance(m["pid"],int) and m["pid"]>0 and m["seconds"]>0,"physical runtime")
        if phase in S.BLIND:
            check(0<m["runtime"]["peak_alloc_gib"]<=S.GIB_LIMIT,"VRAM budget")
            check(m["runtime"]["peak_reserved_gib"]>=m["runtime"]["peak_alloc_gib"],"VRAM counters")
            report = read(root/{"eval_63ab":S.AB,"eval_63cd":S.CD,"cold_verify":S.COLD}[phase])
            same({k:m[k] for k in ("base_before","base_after","oom")},report["frozen"],"producer base")


def key_boundary(x):
    forbidden = {"gold","answer","own_index","label","theta","secret"}
    if isinstance(x,dict):
        check(not forbidden.intersection(x),"private field entered public exam")
        for y in x.values():
            key_boundary(y)
    if isinstance(x,list):
        for y in x:
            key_boundary(y)


def check_dimensions(exam,gold,cd):
    h = S.h8()
    rows = {r["id"]:r for r in exam["d"]["rows"]}
    theta = {}
    for name,turns in exam["d"]["worlds"].items():
        ratings = [int(re.search(r"评分([+-]\d+)。$",t)[1]) for t in turns]
        recovered = []
        for g in range(0,len(turns),8):
            for j in range(8):
                coeff = sum(ratings[g+i]*h[i][j] for i in range(8))
                check(abs(coeff)==8,"non-binary recovered coefficient")
                recovered.append(coeff//8)
        theta[name] = recovered
    for k,r in rows.items():
        target = gold[k]
        recovered = theta[r["world"]]
        mirror = rows[target["mirror"]]
        check(r["q"]==mirror["q"] and recovered==[-s for s in theta[r["twin"]]] and
              gold[mirror["id"]]["answer"]!=target["answer"],"counterfactual world pair")
        a,b = re.findall(r"方案[甲乙]采用「(.+?)」",r["q"])
        pairs_a,pairs_b = a.split("、"),b.split("、")
        compare = [(x,y) for x,y in zip(pairs_a,pairs_b,strict=True) if x!=y]
        check(len(compare)==1,"non-atomic query contrast")
        f=S.FEATURES[target["j"]]
        va,vb=(x.removeprefix(f+"为") for x in compare[0])
        check(va!=compare[0][0] and vb!=compare[0][1],"wrong query feature changed")
        words = [r["oracle_fact"].endswith(v+"。") for v in (va,vb)]
        check(sum(words)==1 and S.CHOICES[words.index(True)]==target["answer"],"oracle fact fidelity")
        gold_choice = S.CHOICES[int(recovered[target["j"]]*target["sign"]<0)]
        check(gold_choice==target["answer"],"independent analytic score")
        check(("full_on_sample" in cd["d"][k]["predictions"])==r["think"],"thinking subset")


def check_lp(tk, candidates, values):
    check(set(values)=={"own","empty","donor"},"likelihood conditions")
    for branch in values.values():
        check(len(branch)==2,"likelihood candidates")
        for candidate,y in zip(candidates,branch,strict=True):
            check(tk.encode(candidate,add_special_tokens=False)==y["ids"] and len(y["ids"])==len(y["token_logp"])
                  and all(math.isfinite(v) and v<=0 for v in y["token_logp"]),"likelihood continuation")
            same(math.fsum(y["token_logp"]),y["total"],"likelihood sum")
            same(y["total"]/len(y["ids"]),y["normalized"],"likelihood normalization")


def check_predictions(tk,ab,cd,exam,gold):
    stops = {151645,151643}
    closing, = tk.encode("</think>",add_special_tokens=False)
    for area,raw,rows in (("a",ab,exam["a"]),("b",ab,exam["b"]),("c",cd,exam["c"]),("d",cd,exam["d"]["rows"])):
        check(set(raw[area])=={r["id"] for r in rows},"unaccounted cases")
        for r in rows:
            k = r["id"]
            row = raw[area][k]
            expected = (set(S.A_ARMS)|{"probe"} if area=="a" else set(S.B_ARMS) if area=="b" else
                        set(S.C_ARMS) if area=="c" else set(S.D_ARMS)-({"full_on_sample"} if not r["think"] else set()))
            check(set(row["predictions"])==expected,"missing method")
            for arm,out in row["predictions"].items():
                seq = out["ids"]
                content = seq[:-1] if seq and seq[-1] in stops else seq
                thinking = arm.endswith("_on") or arm=="full_on_sample"
                closed = closing in content
                if thinking:
                    after = content[content.index(closing)+1:] if closed else []
                    check(out["closed_think"]==closed and out["think_tokens"]==
                          (content.index(closing) if closed else len(content)) and len(seq)<=1024,"think accounting")
                else:
                    after = content
                check(tk.decode(after,skip_special_tokens=True).strip()==out["text"],"token/text mismatch")
            if area=="a":
                own = gold[k]["own_index"]
                check(r["candidates"][own]==gold[k]["answer"] and r["candidates"][1-own]==gold[r["donor"]]["answer"]
                      and gold[k]["answer"]!=gold[r["donor"]]["answer"],"permuted candidate truth")
                check_lp(tk,r["candidates"],row["likelihood"])
            if area=="b":
                check(row["retrieved"]==S.bm25(r["q"],r["turns"]),"retrieval witness")
            if area=="d":
                check_lp(tk,S.CHOICES,row["likelihood"])


def verify_case_scores(exam,gold,ab,cd,sealed):
    historic = {r["id"]:r["values"] for r in read(S.FINAL/"case_scores.json")}
    for area,rows,raw in (("a",exam["a"],ab),("b",exam["b"],ab),("c",exam["c"],cd),("d",exam["d"]["rows"],cd)):
        saved = {r["id"]:r for r in sealed[area]}
        check(set(saved)=={r["id"] for r in rows} and len(saved)==len(rows),"case score coverage")
        for r in rows:
            k = r["id"]
            key = D.norm(gold[k]["answer"])
            observed = raw[area][k]
            predicted = {arm:int(D.norm(v["text"])==key) for arm,v in observed["predictions"].items()
                         if arm!="probe"}
            if area=="a":
                predicted["oracle_best"] = int(predicted["note_only"] or predicted["mem_only"])
                check(saved[k]["mem_rescue"]==int(predicted["mem_only"] and not predicted["orig_stack"]),
                      "forced neural rescue")
            elif area=="c":
                predicted.update({arm:historic[k][arm]["em"] for arm in (E.NM,E.OFF,E.ON)})
                routes = observed["routes"]
                explicit = sorted((s for s in r["dir"] if s!="默认" and s in r["q"]),key=r["q"].index)
                check(routes["explicit"]==explicit and len(set(routes["masked"]))==len(routes["masked"])<=2
                      and all(slot in r["dir"] for slot in routes["masked"]),"dual retrieval evidence")
            elif area=="d":
                predicted["analytic_hadamard"] = 1  # independently checked in check_dimensions
            same(predicted,saved[k]["hits"],"independent per-case EM "+k)
            if area in ("a","d"):
                chosen = gold[k]["own_index"] if area=="a" else S.CHOICES.index(gold[k]["answer"])
                probs = observed["likelihood"]
                for branch in ("donor","empty"):
                    for field,suffix in (("total",""),("normalized","_per_token")):
                        same(probs["own"][chosen][field]-probs[branch][chosen][field],
                             saved[k][f"delta_{branch}{suffix}"],"independent causal delta "+k)


def audit(root):
    from safetensors import safe_open
    p = read(root/"protocol.json")
    check(p["experiment"]=="4B-63" and p["scripts"]==S.script_hashes() and p["base"]==S.BASE
          and p["draws"]==S.DRAWS and p["seed"]==S.SEED,"sealed protocol")
    physical_manifest(root)
    same(S.seals(),p["upstream"],"upstream seals")
    exam,gold,leak = S.material(p["smoke"])
    key_boundary(exam)
    same(exam,read(root/S.PUB),"public exam")
    same(gold,read(root/S.GOLD),"private answers")
    same(leak,p["leakage"],"leakage rebuild")
    same(S.workload(exam),p["workload"],"timing workload")
    same(S.workload(S.material(False,scan=False)[0]) if p["smoke"] else S.workload(exam),
         p["full_workload"],"full timing workload")
    check(leak["violations"]==0,"leakage")
    ab,cd = read(root/S.AB),read(root/S.CD)
    check_dimensions(exam,gold,cd)
    check_predictions(E.tokenizer(),ab,cd,exam,gold)
    bnotes, dnotes = read(root/S.B_NOTES),read(root/S.D_NOTES)
    with safe_open(root/S.D_STATE,framework="pt",device="cpu") as f:
        keys = {str(n["state"][1]) for n in dnotes.values()}
        check(set(f.keys())==keys and keys=={str(i) for i in range(len(dnotes))},"D state pointers")
        check(len(keys)*M.STATE_BYTES==cd["write"]["state_payload_bytes"]
              and (root/S.D_STATE).stat().st_size==cd["write"]["state_disk_bytes"],"state bytes")
        for i in keys:
            t = f.get_slice(i)
            check(t.get_shape()==list(M.STATE_SHAPE) and t.get_dtype()=="BF16","D tensor shape")
    for r in exam["b"]:
        for key,slot in r["slot_data"].items():
            note = r["dir"][key][0]
            stored = bnotes[r["id"]]["slots"][key]
            snaps = stored["snapshots"]
            check(snaps==S.snapshots(slot["history"],note) and len(snaps)==len(set(snaps))<=4
                  and note not in snaps,"bounded snapshot provenance")
    check(len(ab["bench"])==(32 if p["smoke"] else 144),"write benchmark samples")
    for r in ab["bench"]:
        check(r["warmup"]==(r["i"]<4) and (r["route"]!="=" or r["note_ms"]==r["memkv_ms"]==0.),
              "write skip branch")
        same(r["total_write_ms"],r["router_ms"]+r["note_ms"]+r["memkv_ms"],"write timing")
    cases = S.parse_cases(exam,gold,ab,cd)
    stored = read(root/"case_scores.json")
    verify_case_scores(exam,gold,ab,cd,stored)
    same(cases,stored,"case score recompute")
    result = S.summarize(root,p,exam,cases,ab,cd,compare=bootstrap)
    same(result,read(root/"result.json"))
    hot = result["hot_cold"]
    analytic = result["groups"]["d"]["ALL"]["arms"]["analytic_hadamard"]["acc"]
    check(analytic==1 and hot["n"]==hot["exact"] and hot["max_abs"]==0. and result["budgets"]["overflow"]==0,
          "terminal gates")
    print(f"AUDIT_OK phases=5 hot/cold={hot['exact']}/{hot['n']} tokens={hot['tokens']} max_abs=0.0 "
          f"violations=0 analytic_hadamard={analytic:.1f} OOM=0 overflow=0 draws={S.DRAWS}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    args = parser.parse_args()
    smoke = args.run_dir.name=="4B-63-smoke"
    audit(S.run_path(args.run_dir,smoke))


if __name__=="__main__":
    main()

