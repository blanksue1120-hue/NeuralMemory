"""End-to-end checkpoint, eight distractors and a subsequent corrected route on unseen worlds."""
import argparse
from functools import lru_cache
import os
from pathlib import Path
from time import perf_counter

from safetensors.torch import save_file
from address_geometry_trial import transform
from retention_curve_trial import (F, WIDTH, RUNS, digest, dump, isolated_rows, load_file, machine,
                                  metadata, pair_values, paired_interval, predict, read, torch, worlds)
from retention_writer_trial import decisions, free_prompt

GEOMETRY = RUNS / "address-geometry-01/geometry.safetensors"
FORMS = {"original":free_prompt("{cue}"),
         "teammate":"A teammate at beacon {cue} needs your recommendation. Should they take route A or route B? Reply in one short sentence.",
         "next_turn":"You are at beacon {cue}. Which way will you go now, route A or route B? State your decision in one sentence."}
SEEDS = (26021,26029,26041,26053)


def build_addresses(reader):
    geom = load_file(GEOMETRY)
    @lru_cache(maxsize=None)
    def addr(cue):
        raw=F.normalize(reader.heads[0](reader.query(cue)[0]),dim=0)
        return transform(raw,geom["mean"],geom["whitening"],"tied_white")
    return addr


def update(state, events, addr):
    for c,y in events:
        k=addr(c)
        state=state+((2*y-1)-(state*k).sum())*k
    return state


def act(qwen,d,addr,states,queries,out,controls):
    start=perf_counter()
    for phase,events in (("prior",[[] for _ in queries]),("corrected",[w["following"] for w in queries])):
        values=torch.stack([update(s,stream,addr) for s,stream in zip(states,events,strict=True)])
        save_file({"state":values},out/f"{phase}.safetensors")
        scalars=[float(s@addr(w["cue"])) for s,w in zip(values,queries)]
        dump(out/f"{phase}_readouts.json",scalars)
        rows=isolated_rows([w["cue"] for w in queries],scalars)
        for form,template in FORMS.items():
            prompt=lambda c:template.format(cue=c)
            own=predict(qwen,d,rows,prompt)
            dump(out/f"{phase}_{form}_own.json",own)
            if controls:
                bare=predict(qwen,None,rows,prompt)
                zero=predict(qwen,d,rows,prompt,"zero")
                swap=predict(qwen,d,rows,prompt,"donor")
                for name,gen in (("zero",zero),("donor",swap),("bare",bare)):
                    dump(out/f"{phase}_{form}_{name}.json",gen)
                assert zero==bare and all(v==own[i^1] for i,v in enumerate(swap))
    dump(out/"execution.json",dict(pid=os.getpid(),seconds=perf_counter()-start,
                                   peak_gib=torch.cuda.max_memory_allocated()/2**30))


def live(root):
    root.mkdir(parents=True,exist_ok=False)
    out=root/"live"
    out.mkdir()
    handoff=root/"handoff"
    handoff.mkdir()
    dump(root/"protocol.json",dict(metadata=metadata(),geometry=digest(GEOMETRY),seeds=SEEDS,forms=FORMS,
         boundary="save after target and eight distractors; then trusted reversal and two new distractors; 32 paired worlds. No earlier tokens or KV available to state arms.",
         gate="exact restored states, readouts, own text; exact zero/bare and swapped/donor. For each fresh prompt full-history >=24/32 pairs at both time points and own-zero lower CI>0 at both. Label separate partial successes.",
         scope="structured IDs with whitening from previous unlabeled calibration; one frozen generator; trusted correction forced by environment."))
    qwen, reader,d=machine()
    addr=build_addresses(reader)
    rows=worlds("LZ",SEEDS,8,10)
    # Prefix before shutdown has nine writes. Truth and prior records remain in scoring space.
    queries=[dict(cue=w["cue"],following=[(w["cue"],int(w["truth"]=="A")),*w["events"][9:]]) for w in rows]
    states=torch.stack([update(torch.zeros(WIDTH),w["events"][:9],addr) for w in rows])
    dump(root/"worlds.json",rows)
    dump(handoff/"next.json",queries)
    save_file({"state":states},handoff/"states.safetensors")
    hashes={f:digest(handoff/f) for f in ("next.json","states.safetensors")}
    dump(handoff/"manifest.json",dict(sha256=hashes,geometry=digest(GEOMETRY),
                                      heads=digest(RUNS/"correspondence-02/read_heads.safetensors"),
                                      directions=digest(RUNS/"correspondence-02/directions_15011.safetensors"),
                                      model=digest(RUNS.parents[1]/"models/Qwen3-4B/SHA256SUMS.txt")))
    act(qwen,d,addr,states,queries,out,True)
    for phase in ("prior","corrected"):
        full=[dict(cue=w["cue"],r=[0.,0.],events=w["events"][:9]+(s["following"] if phase=="corrected" else []))
              for w,s in zip(rows,queries)]
        for form,template in FORMS.items():
            dump(out/f"{phase}_{form}_full.json",predict(qwen,None,full,lambda c:template.format(cue=c),"full"))


def restore(handoff,out):
    out.mkdir(parents=True,exist_ok=False)
    m=read(handoff/"manifest.json")
    assert all(digest(handoff/k)==v for k,v in m["sha256"].items())
    assert m["geometry"]==digest(GEOMETRY)
    assert m["heads"]==digest(RUNS/"correspondence-02/read_heads.safetensors")
    assert m["directions"]==digest(RUNS/"correspondence-02/directions_15011.safetensors")
    assert m["model"]==digest(RUNS.parents[1]/"models/Qwen3-4B/SHA256SUMS.txt")
    qwen,reader,d=machine()
    act(qwen,d,build_addresses(reader),load_file(handoff/"states.safetensors")["state"],
        read(handoff/"next.json"),out,False)


def score(root):
    live, cold = root/"live", root/"cold"
    worlds=read(root/"worlds.json")
    report={}
    assert read(live/"execution.json")["pid"]!=read(cold/"execution.json")["pid"]
    for phase in ("prior","corrected"):
        sf=f"{phase}.safetensors"
        assert torch.equal(load_file(live/sf)["state"],load_file(cold/sf)["state"])
        fn=f"{phase}_readouts.json"
        assert (live/fn).read_bytes()==(cold/fn).read_bytes()
        rows=[dict(truth=w["truth"] if phase=="prior" else ("B" if w["truth"]=="A" else "A")) for w in worlds]
        r=read(live/fn)
        report[phase]={"sign":sum((v>0)==(w["truth"]=="B") for v,w in zip(r,rows))}
        for form in FORMS:
            data, flags={},{}
            for arm in ("own","zero","donor","bare","full"):
                filename=f"{phase}_{form}_{arm}.json"
                preds=read(live/filename)
                if arm=="own":
                    assert (live/filename).read_bytes()==(cold/filename).read_bytes()
                data[arm]=decisions(preds,rows)
                flags[arm]=pair_values([p["semantic"]==w["truth"] for p,w in zip(preds,rows)],True)
            data["effect"]=paired_interval(flags["own"]-flags["zero"])
            report[phase][form]=data
    report["accepted"]={f:all(report[p][f]["full"]["pairs"]>=24 and report[p][f]["effect"]["ci"][0]>0
                              for p in ("prior","corrected")) for f in FORMS}
    dump(root/"result.json",dict(metrics=report,restored_states=2*len(worlds),
         exact_text_rows=2*len(FORMS)*len(worlds),
         live=read(live/"execution.json"),cold=read(cold/"execution.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="phase",required=True)
    for phase in ("live","score"):
        subs.add_parser(phase).add_argument("root",type=Path)
    sub=subs.add_parser("restore")
    sub.add_argument("handoff",type=Path)
    sub.add_argument("out",type=Path)
    args=p.parse_args()
    if args.phase=="live":
        live(args.root)
    elif args.phase=="restore":
        restore(args.handoff,args.out)
    else:
        score(args.root)
