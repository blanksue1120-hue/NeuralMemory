"""Test whether canonical addressing and calibrated key geometry protect a fixed-size memory."""
import argparse
from functools import lru_cache
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from safetensors.torch import save_file

from retention_curve_trial import (F, LOADS, WIDTH, dump, isolated_rows, machine, metadata,
                                  pair_values, paired_interval, predict, torch, worlds, writer_for)
from retention_writer_trial import decisions

ARMS = ("protected", "tied_raw", "tied_centered", "tied_white")
GEN_LOADS = (0, 8, 16)
RIDGE = 0.15


def transform(raw, mean, whitening, arm):
    if arm == "tied_raw":
        return raw
    centered = raw - mean
    if arm == "tied_white":
        centered = whitening @ centered
    return F.normalize(centered, dim=0)


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    dump(root / "protocol.json", dict(metadata=metadata(), test={"Y":[23251,23269],"Q":[23291,23311]},
         calibration="seed 23059, 96 distinct IDs per prefix CFHR, no route labels", ridge=RIDGE,
         primary="at 8 distractors compare tied_white vs protected, sign and free pair success, both paired lower bounds >0",
         secondary="tied raw isolates canonical features; centered isolates origin; white also rescales directions. 0+16 for text; legitimate reversal after 16.",
         guard="candidate must retain >=95% correct signs immediately after a verified correction, and zero/donor exact on 16 branches",
         limits="reuse structural beacon ID as cue on both write and read; no event replay, no growing dictionary in state"))
    qwen, reader, directions = machine()
    writer = writer_for(reader, "18101_protected")
    @lru_cache(maxsize=None)
    def query(c):
        return F.normalize(reader.heads[0](reader.query(c)[0]), dim=0)
    rng = random.Random(23059)
    calibration = [f"{p}{j:04d}" for p in "CFHR" for j in rng.sample(range(10000), 96)]
    dump(root / "calibration_cues.json", calibration)
    features = torch.stack([query(c) for c in calibration]).double()
    mean = features.mean(0)
    cov = (features-mean).T @ (features-mean) / (len(features)-1)
    eig, u = torch.linalg.eigh(cov)
    white = (u * (eig + RIDGE*eig.mean()).rsqrt()) @ u.T
    mean, white = mean.float(), white.float()
    save_file(dict(mean=mean, whitening=white, eigenvalues=eig), root / "geometry.safetensors")
    rows = worlds("Y", (23251,23269), 16, 16) + worlds("Q", (23291,23311), 16, 16)
    cues = [w["cue"] for w in rows]
    dump(root / "worlds.json", rows)
    flags, results = {}, {}
    for arm in ARMS:
        @lru_cache(maxsize=None)
        def address(cue):
            return query(cue) if arm=="protected" else transform(query(cue), mean, white, arm)
        @lru_cache(maxsize=None)
        def key(cue):
            if arm=="protected":
                return F.normalize(writer.key(qwen.feature(cue, "write")), dim=0)
            return address(cue)
        reads, corrections, collision, match = {t:[] for t in LOADS}, [], [], []
        for i,w in enumerate(rows):
            state = torch.zeros(WIDTH)
            target = address(w["cue"])
            for t,(c,y) in enumerate(w["events"]):
                k = key(c)
                state = state + ((2*y-1) - (state*k).sum())*k
                if t in LOADS:
                    reads[t].append(float(state @ target))
                if i % 2 == 0:
                    (match if t==0 else collision).append(float(k @ target))
            k = key(w["cue"])
            opposite = 1. if w["truth"]=="A" else -1.
            revision = state + (opposite - (state*k).sum())*k
            corrections.append(float(revision @ target))
        dump(root / f"{arm}_readouts.json", dict(loads=reads, correction=corrections,
                                                 other_key_dot=collision, own_key_dot=match))
        by_load = {}
        for n in LOADS:
            bits = [(r>0)==(w["truth"]=="B") for r,w in zip(reads[n], rows)]
            flags[arm,n,"sign"] = pair_values(bits, False)
            by_load[n] = dict(sign=sum(bits), per_prefix_sign=[sum(bits[:64]),sum(bits[64:])])
            if n in GEN_LOADS:
                view = isolated_rows(cues, reads[n])
                gen = predict(qwen, directions, view)
                dump(root / f"{arm}_{n}_text.json", gen)
                by_load[n].update(decisions(gen, rows))
                flags[arm,n,"text"] = pair_values([p["semantic"]==w["truth"] for p,w in zip(gen,rows)], True)
                if arm=="tied_white" and n==8:
                    bare = predict(qwen, None, view[:16])
                    zero = predict(qwen, directions, view[:16], mode="zero")
                    donor = predict(qwen, directions, view[:16], mode="donor")
                    dump(root / "checks.json", dict(bare=bare, zero=zero, donor=donor))
                    assert bare == zero and all(p==gen[i^1] for i,p in enumerate(donor))
        results[arm] = dict(loads=by_load, own_dot=float(np.mean(match)),
            mean_abs_other_dot=float(np.mean(np.abs(collision))),
            revised=sum((r>0)==(w["truth"]=="A") for r,w in zip(corrections,rows)))
        print(arm, by_load[8], flush=True)
    effects = {arm:{m:paired_interval(flags[arm,8,m]-flags["protected",8,m]) for m in ("sign","text")}
               for arm in ARMS[1:]}
    dump(root / "result.json", dict(results=results, effects_at_8=effects,
         passed=all(effects["tied_white"][m]["ci"][0]>0 for m in ("sign","text")) and
                results["tied_white"]["revised"] / len(rows)>=.95,
         seconds=perf_counter()-started, peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
