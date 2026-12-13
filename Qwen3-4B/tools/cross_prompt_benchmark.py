"""Audit cross-prompt generation with a gate on disjoint full-history calibration worlds."""
import argparse
from pathlib import Path
from time import perf_counter

from retention_curve_trial import (F, WIDTH, dump, digest, isolated_rows, machine, metadata,
                                  paired_interval, pair_values, predict, torch, worlds, writer_for)
from retention_writer_trial import decisions
from correspondence_trial import free_prompt

FORMS = {
    "original": free_prompt("{cue}"),
    "handover": "A traveler is waiting at beacon {cue}. Write a brief handover telling the traveler which route to follow, A or B.",
    "choice": "We can leave beacon {cue} by route A or route B. Please name the route we should take in one sentence.",
    "sign": "You are writing the next sign for beacon {cue}. In a short sentence, direct travelers to either route A or route B.",
}
TEST = (22111, 22129, 22153, 22171)


def with_history(rows):
    return [dict(cue=w["cue"], events=w["events"], r=[0.,0.]) for w in rows]


def stats(gen, rows):
    ok = [p["semantic"] == w["truth"] for p,w in zip(gen, rows, strict=True)]
    pairs = pair_values(ok, True)
    return dict(**decisions(gen, rows), pair_interval=paired_interval(pairs)), pairs


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    dump(root / "protocol.json", dict(metadata=metadata(), writer="18101_protected",
         test_seeds=TEST, dev_seed=21991, prompts=FORMS, noise=2,
         qualify="at least 7/8 calibration pairs correct with full visible history; retain and publish all",
         criterion="real minus zero >0 lower pointwise paired CI on at least two qualifying new forms; exact swap and reset",
         read_diagnostic="oracle supplies signed unit scalar from evaluator; inspect loss from full to oracle and from oracle to actual",
         pooling="each prompt separate, pair bootstrap; intervals conditional on frozen checkpoint, descriptive across prompts"))
    qwen, reader, directions = machine()
    writer = writer_for(reader, "18101_protected")
    dev = worlds("P", (21991,), 8, 2)
    dump(root / "dev.json", dev)
    accepted = {}
    for form, template in FORMS.items():
        gen = predict(qwen, None, with_history(dev), lambda c: template.format(cue=c), "full")
        dump(root / f"dev_{form}.json", gen)
        accepted[form] = decisions(gen, dev)["pairs"] >= 7
    dump(root / "calibration.json", accepted)
    rows = worlds("Z", TEST, 12, 2)
    dump(root / "worlds.json", rows)
    actual = []
    for w in rows:
        state = torch.zeros(WIDTH)
        for cue, label in w["events"]:
            state = writer.write(state, qwen.feature(cue, "write"), 2*label-1)
        q = F.normalize(reader.heads[0](reader.query(w["cue"])[0]), dim=0)
        actual.append(float(state @ q))
    dump(root / "readouts.json", actual)
    cues = [w["cue"] for w in rows]
    signs = [(r>0)==(w["truth"]=="B") for r,w in zip(actual,rows)]
    views = isolated_rows(cues, actual)
    oracle = isolated_rows(cues, [1. if w["truth"]=="B" else -1. for w in rows])
    results = {}
    n_pass = 0
    for form, template in FORMS.items():
        prompt = lambda cue: template.format(cue=cue)
        outputs = {}
        for arm, hook, data, mode in (
            ("real", directions, views, "own"), ("zero", directions, views, "zero"),
            ("donor", directions, views, "donor"), ("oracle", directions, oracle, "own"),
            ("full", None, with_history(rows), "full"), ("bare", None, views, "own")):
            outputs[arm] = predict(qwen, hook, data, prompt, mode)
            dump(root / f"{form}_{arm}.json", outputs[arm])
        assert outputs["zero"] == outputs["bare"]
        assert all(p == outputs["real"][i^1] for i,p in enumerate(outputs["donor"]))
        summary, flags = {}, {}
        for arm, values in outputs.items():
            summary[arm], flags[arm] = stats(values, rows)
        improvement = paired_interval(flags["real"]-flags["zero"])
        n_pass += form != "original" and accepted[form] and improvement["ci"][0] > 0
        conditional = {str(b):dict(n=signs.count(b), correct=sum(
            ok==b and p["semantic"]==w["truth"] for ok,p,w in zip(signs,outputs["real"],rows)))
            for b in (False,True)}
        results[form] = dict(scores=summary, effect=improvement, conditional_text=conditional,
            oracle_minus_real=paired_interval(flags["oracle"]-flags["real"]))
        print(form, {k:v["pairs"] for k,v in summary.items()}, flush=True)
    dump(root / "result.json", dict(results=results, dev=accepted, passed_new_forms=int(n_pass),
        sign_correct=sum(signs), n=len(signs), seconds=perf_counter()-start,
        peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
