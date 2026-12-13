"""Cold-resume a source-aware agent with pending verifications and independent evidence forks."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import random
from time import perf_counter

from safetensors.torch import save_file, load_file
from source_anchor_trial import address
from source_evidence_trial import (GEOMETRY, PRIOR, WIDTH, build_addresses, decisions, digest, dump, gen, label,
    logit, machine, metadata, paired_interval, pair_values, probability, project, read, scalar, torch)
from retention_curve_trial import RUNS

SEEDS=(38011,38047,38053,38069)
FORKS=("silent","echo","independent","good_feedback","poor_feedback")


def encode_size(obj):
    return len(json.dumps(obj,separators=(",",":"),sort_keys=True).encode("utf-8"))


def act_on(event,ledger,state,k):
    if event["kind"]=="feedback":
        claim=ledger["pending"].pop(event["case"],None)
        if claim is None:
            return state
        source,prediction=claim
        counts=ledger["counts"][source]
        counts[0]+=int(prediction==event["observed"])
        counts[1]+=1
        return state
    if event["id"] in ledger["messages"]:
        return state
    parent=event.get("parent")
    origin=event.get("origin") or ledger["messages"].get(parent) or ("unlinked-"+event["id"])
    ledger["messages"][event["id"]]=origin
    if origin in ledger["roots"]:
        return state
    ledger["roots"].append(origin)
    good,n=ledger["counts"][event["source"]]
    trust=max(.5,min(.98,probability(good,n)))
    if trust == .5:
        return state
    ledger["odds"]+=event["value"]*logit(trust)
    return project(state,k,scalar(ledger["odds"]))


def reputation(rng,source,n,success):
    values=[1]*success+[0]*(n-success)
    rng.shuffle(values)
    archive=[]
    for match in values:
        prediction=rng.choice((-1,1))
        archive.append(dict(source=source,prediction=prediction,observed=prediction if match else -prediction))
    return archive


def versions():
    data=metadata()
    dependencies={"source_lifecycle_trial.py","source_evidence_trial.py","source_anchor_trial.py",
        "memory_lifecycle_trial.py","address_geometry_trial.py","retention_curve_trial.py","retention_writer_trial.py",
        "qwen3_local.py","memory_trial.py","write_replay.py","correspondence_trial.py","steering_trial.py",
        "layer18_trial.py","prompt_diversity_trial.py","prompt_diversity_audit.py"}
    data["sha256"]={p:s for p,s in data["sha256"].items() if not p.endswith(".py") or Path(p).name in dependencies}
    data["geometry"]=digest(GEOMETRY)
    return data


def prepare(root,addr):
    ledgers,scenarios,states,scoring,archive=[],[],[],[],[]
    for seed in SEEDS:
        rng=random.Random(seed)
        for _ in range(8):
            i=len(scoring)//2
            cue,anchor=f"RC{i:04d}",f"RB{i:04d}"
            first=rng.choice((-1,1))
            anc=rng.choice((-1,1))
            ids=[f"v-{rng.getrandbits(48):012x}" for j in range(5)]
            a,b,c,e,new=ids
            history=sum([reputation(rng,s,20,16) for s in ids[:4]],[])+reputation(rng,new,6,4)
            base_counts={s:[0,0] for s in ids}
            for obs in history:
                bucket=base_counts[obs["source"]]
                bucket[0]+=int(obs["prediction"]==obs["observed"])
                bucket[1]+=1
            pending={f"review-{rng.getrandbits(56):014x}":[new,rng.choice((-1,1))] for _ in range(16)}
            archive.append(dict(verified=history,pending=pending))
            for orientation in (first,-first):
                ledger=dict(odds=orientation*logit(PRIOR),counts=deepcopy(base_counts),messages={},roots=[],pending=deepcopy(pending))
                k=addr(cue)
                parent=project(project(torch.zeros(WIDTH),addr(anchor),anc),k,orientation*(2*PRIOR-1))
                def message(s,tag,parent_id=None):
                    return dict(kind="report",id=f"p-{rng.getrandbits(60):015x}",origin=tag,parent=parent_id,
                                source=s,value=-orientation)
                p0=message(a,f"o-{rng.getrandbits(60):015x}")
                parent=act_on(p0,ledger,parent,k)
                echo=[]
                predecessor=p0["id"]
                for _ in range(3):
                    packet=message(a,None,predecessor)
                    predecessor=packet["id"]
                    echo.append(packet)
                independent=[message(s,f"o-{rng.getrandbits(60):015x}") for s in (b,c,e)]
                next_claim=message(new,f"o-{rng.getrandbits(60):015x}")
                future={"silent":[],"echo":[*echo,echo[-1]],"independent":[*independent,independent[-1]]}
                order=list(pending)
                rng.shuffle(order)
                for fork,correct in (("good_feedback",16),("poor_feedback",2)):
                    feedback=[]
                    for j,case in enumerate(order):
                        obs=pending[case][1] * (1 if j<correct else -1)
                        feedback.append(dict(kind="feedback",case=case,observed=obs))
                    future[fork]=[*feedback,feedback[-1],next_claim,next_claim]
                ledgers.append(ledger)
                scenarios.append(dict(cue=cue,anchor=anchor,future=future))
                states.append(parent)
                scoring.append(dict(old=label(orientation),changed=label(-orientation),anchor=label(anc)))
    dump(root/"scoring_only.json",scoring)
    dump(root/"prior_audits.json",archive)
    return torch.stack(states),ledgers,scenarios


def follow(states,ledgers,scenarios,qwen,d,addr,out,controls):
    start=perf_counter()
    cues=[w["cue"] for w in scenarios]
    target,anchors={},{}
    parent_copy=states.clone()
    immutable=json.dumps(ledgers,sort_keys=True)
    saved={}
    for fork in FORKS:
        traces,ledger_out,mats=[],[],[]
        for state,stored,w in zip(states,ledgers,scenarios):
            state=state.clone()
            ledger=deepcopy(stored)
            k=addr(w["cue"])
            a=addr(w["anchor"])
            history=[]
            for ev in w["future"][fork]:
                previous=state.clone()
                before=deepcopy(ledger)
                state=act_on(ev,ledger,state,k)
                if ev["kind"]=="feedback":
                    assert torch.equal(state,previous)
                if before==ledger:
                    assert torch.equal(state,previous)
                history.append(dict(kind=ev["kind"],r=float(state@k),anchor=float(state@a),roots=len(ledger["roots"]),
                                    pending=len(ledger["pending"])))
            traces.append(history)
            ledger_out.append(ledger)
            mats.append(state)
        mats=torch.stack(mats)
        saved[fork]=mats
        rr=[float(m@addr(w["cue"])) for m,w in zip(mats,scenarios)]
        ar=[float(m@addr(w["anchor"])) for m,w in zip(mats,scenarios)]
        target[fork]=gen(qwen,d,cues,rr)
        anchors[fork]=gen(qwen,d,[w["anchor"] for w in scenarios],ar)
        dump(out/f"{fork}.json",dict(trace=traces,ledgers=ledger_out,r=rr,anchor_r=ar,
                                      text=target[fork],anchor_text=anchors[fork]))
        if controls and fork in ("echo","independent"):
            zero=gen(qwen,d,cues,rr,"zero")
            bare=gen(qwen,None,cues,[0.]*len(rr))
            donor=gen(qwen,d,cues,rr,"donor")
            assert zero==bare and all(p==target[fork][i^1] for i,p in enumerate(donor))
            dump(out/f"{fork}_controls.json",dict(zero=zero,bare=bare,donor=donor))
    assert torch.equal(states,parent_copy) and json.dumps(ledgers,sort_keys=True)==immutable
    assert torch.equal(saved["silent"],saved["echo"])
    assert torch.equal(saved["silent"],saved["poor_feedback"])
    save_file(saved,out/"descendants.safetensors")
    dump(out/"execution.json",dict(pid=os.getpid(),seconds=perf_counter()-start,
                                      peak_gib=torch.cuda.max_memory_allocated()/2**30))


def live(root):
    root.mkdir(parents=True,exist_ok=False)
    out=root/"live"
    out.mkdir()
    handoff=root/"checkpoint"
    handoff.mkdir()
    source=RUNS/"source-anchor-01/result.json"
    selected="hybrid" if read(source)["passed"] else "white"
    dump(root/"protocol.json",dict(metadata=versions(),address=selected,selection_result_sha=digest(source),
        seeds=SEEDS,design="32 opposite-history pairs, same numeric suffix across target and anchor. Stop after one contrary report. Fork on three relays, independent sources, or 16 newly returned verification outcomes for a different source before an identical new report.",
        criterion="different PID; bit-exact descendants and identical ledgers, step reads and text on all arms; duplicate feedback/reports idempotent, echo reproduces silent. Source-earned good vs poor four-right effect lower CI>0, plus at least 16/32 pairs both correct on independent fork.",
        auxiliary="32 floats per fast state, plus source counts, current case log odds, message/root IDs and outstanding source predictions. Costs reported separately. No prefix archive or target truth in resumed inputs."))
    qwen,reader,d=machine()
    white=build_addresses(reader)
    addr=lambda c:address(white,c,selected)
    states,ledgers,scenarios=prepare(root,addr)
    save_file({"states":states},handoff/"state.safetensors")
    dump(handoff/"source_state.json",ledgers)
    # Future observations are an external input, not part of checkpoint storage.
    dump(root/"next_inputs.json",scenarios)
    dump(handoff/"manifest.json",dict(versions=versions(),address=selected,
         sha256={p:digest(handoff/p) for p in ("state.safetensors","source_state.json")}))
    follow(states,ledgers,scenarios,qwen,d,addr,out,True)


def resume(handoff,future,out):
    out.mkdir(parents=True,exist_ok=False)
    m=read(handoff/"manifest.json")
    assert versions()==m["versions"]
    assert all(digest(handoff/p)==sha for p,sha in m["sha256"].items())
    qwen,reader,d=machine()
    white=build_addresses(reader)
    follow(load_file(handoff/"state.safetensors")["states"],read(handoff/"source_state.json"),read(future),
           qwen,d,lambda c:address(white,c,m["address"]),out,False)


def score(root):
    left,right=root/"live",root/"cold"
    l,r=load_file(left/"descendants.safetensors"),load_file(right/"descendants.safetensors")
    assert set(l)==set(r)==set(FORKS) and all(torch.equal(l[f],r[f]) for f in FORKS)
    lp,rp=(read(x/"execution.json") for x in (left,right))
    assert lp["pid"]!=rp["pid"]
    scoring=read(root/"scoring_only.json")
    prior=read(left/"silent.json")
    old_ok=[p["semantic"]==w["old"] for p,w in zip(prior["text"],scoring)]
    anchor_ok=[p["semantic"]==w["anchor"] for p,w in zip(prior["anchor_text"],scoring)]
    metrics={}
    source_contrast={}
    for f in FORKS:
        assert (left/f"{f}.json").read_bytes()==(right/f"{f}.json").read_bytes()
        data=read(right/f"{f}.json")
        key="changed" if f in ("good_feedback","independent") else "old"
        labs=[dict(truth=w[key]) for w in scoring]
        ok=[p["semantic"]==w[key] for p,w in zip(data["text"],scoring)]
        metrics[f]=dict(**decisions(data["text"],labs),sign=sum(label(v)==w[key] for v,w in zip(data["r"],scoring)),
            four=int(pair_values([a and b for a,b in zip(old_ok,ok)],True).sum()),
            lost_anchor_text=sum(a and p["semantic"]!=w["anchor"] for a,p,w in zip(anchor_ok,data["anchor_text"],scoring)),
            anchor_correct=sum(p["semantic"]==w["anchor"] for p,w in zip(data["anchor_text"],scoring)))
        source_contrast[f]=pair_values([a and p["semantic"]==w["changed"] for a,p,w in zip(old_ok,data["text"],scoring)],True)
    eff=paired_interval(source_contrast["good_feedback"]-source_contrast["poor_feedback"])
    ledger=read(root/"checkpoint/source_state.json")
    dump(root/"result.json",dict(metrics=metrics,good_vs_poor_new_route_four_effect=eff,live=lp,cold=rp,
         passed=eff["ci"][0]>0 and metrics["independent"]["pairs"]>=16,exact_states=64*len(FORKS),
         exact_texts=2*64*len(FORKS),aux_mean_compact_bytes=sum(encode_size(x) for x in ledger)/len(ledger),
         checkpoint_file_bytes={p.name:p.stat().st_size for p in (root/"checkpoint").iterdir()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="phase",required=True)
    for phase in ("live","score"):
        sub.add_parser(phase).add_argument("root",type=Path)
    cold=sub.add_parser("resume")
    for arg in ("handoff","future","out"):
        cold.add_argument(arg,type=Path)
    args=p.parse_args()
    if args.phase=="live":
        live(args.root)
    elif args.phase=="resume":
        resume(args.handoff,args.future,args.out)
    else:
        score(args.root)

