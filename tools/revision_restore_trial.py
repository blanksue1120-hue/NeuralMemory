"""Fork a fixed writer on reports from different sources; repeat from a cold checkpoint."""
import argparse
import os
from pathlib import Path
from time import perf_counter

from safetensors.torch import save_file
from retention_curve_trial import (F, WIDTH, digest, dump, read, load_file, machine, metadata,
                                  paired_interval, pair_values, predict, isolated_rows, torch,
                                  worlds, writer_for)

CASES = ("before", "unrelated", "weak1", "weak2", "weak3", "weak4", "verified")
ARMS = ("blind", "source_gate")
TEXT = ("before", "unrelated", "weak1", "weak4", "verified")
SEEDS = (21407, 21433, 21467, 21503)
WRITER = "18101_protected"


def version_record():
    info = metadata()
    used = {"qwen3_local.py", "memory_trial.py", "layer18_trial.py", "steering_trial.py",
            "correspondence_trial.py", "prompt_diversity_trial.py", "prompt_diversity_audit.py",
            "write_replay.py", "retention_writer_trial.py", "retention_curve_trial.py", Path(__file__).name}
    info["sha256"] = {p: v for p, v in info["sha256"].items()
                      if not p.endswith(".py") or Path(p).name in used}
    return info


def process_cases(qwen, reader, writer, directions, initial, schedule, out):
    # This path receives only the saved state, current queries and subsequent observations.
    start = perf_counter()
    original = initial.clone()
    cues = [s["cue"] for s in schedule]
    qs = {c: F.normalize(reader.heads[0](reader.query(c)[0]), dim=0)
          for s in schedule for c in (s["cue"], s["anchor"])}
    raw, tensors = {}, {}
    for arm in ARMS:
        for case in CASES:
            after, scores, anchors = [], [], []
            for state, plan in zip(initial, schedule, strict=True):
                state = state.clone()
                stream = plan["weak"][:int(case[-1])] if case.startswith("weak") else plan.get(case, [])
                seen = set()
                for report in stream:
                    assert report["source"] not in seen
                    seen.add(report["source"])
                    eta = 0.25 if arm == "source_gate" and report["class"] == "weak" else 1.0
                    update = writer.write(state, qwen.feature(report["cue"], "write"), report["value"])
                    state = state + eta * (update - state) if eta != 1.0 else update
                after.append(state)
                scores.append(float(state @ qs[plan["cue"]]))
                anchors.append(float(state @ qs[plan["anchor"]]))
            key = arm + "_" + case
            raw[key] = dict(target=scores, anchor=anchors)
            tensors[key] = torch.stack(after)
            dump(out / (key + "_reads.json"), raw[key])
            if case in TEXT:
                rows = isolated_rows(cues, scores)
                gen = predict(qwen, directions, rows)
                dump(out / (key + "_text.json"), gen)
                if arm == "source_gate" and case == "before":
                    for mode in ("zero", "donor"):
                        dump(out / (mode + ".json"), predict(qwen, directions, rows, mode=mode))
                    dump(out / "bare.json", predict(qwen, None, isolated_rows(cues, [0.]*len(cues))))
    assert torch.equal(original, initial)
    save_file(tensors, out / "descendants.safetensors")
    dump(out / "execution.json", dict(pid=os.getpid(), seconds=perf_counter()-start,
                                      gpu_peak_gib=torch.cuda.max_memory_allocated()/2**30))


def continuous(root):
    root.mkdir(parents=True, exist_ok=False)
    handoff = root / "handoff"
    handoff.mkdir()
    out = root / "continuous"
    out.mkdir()
    dump(root / "protocol.json", dict(seeds=SEEDS, writer=WRITER, metadata=metadata(),
         primary="one false weak report: false changes among initially correct; compare both arms. One verified change: correct rate.",
         secondary="first of 1-4 contrary reports to change sign, censoring, old anchor damage, free text and cold restore exactness",
         design="all reports of a weak sequence agree, each has a different synthetic source; eta 0.25 vs 1. Independent worlds may keep or reverse truth though evidence is identical",
         acceptance="lower false change on weak1, identical verified predictions, byte-identical descendants/readouts/text from independent process, reset/swap match",
         prefix="one original plus two different distractors; anchor is first distractor",
         notes="Only source class supplied externally, fixed gate; no training on this test."))
    rows = worlds("N", SEEDS, 8, 3)
    qwen, reader, directions = machine()
    writer = writer_for(reader, WRITER)
    initial, schedule, keys = [], [], []
    for w in rows:
        target, anchor, d2, d3 = w["events"]
        state = torch.zeros(WIDTH)
        for c, y in (target, anchor, d2):
            state = writer.write(state, qwen.feature(c, "write"), 2*y-1)
        initial.append(state)
        contrary = 1-2*target[1]
        def report(c, value, kind, source):
            return dict(cue=c, value=value, **{"class": kind}, source=source)
        schedule.append(dict(cue=target[0], anchor=anchor[0],
            unrelated=[report(d3[0], 2*d3[1]-1, "verified", "sensor")],
            weak=[report(target[0], contrary, "weak", f"observer-{i}") for i in range(4)],
            verified=[report(target[0], contrary, "verified", "inspector")]))
        keys.append(dict(cue=target[0], old=w["truth"], anchor="AB"[anchor[1]]))
    initial = torch.stack(initial)
    dump(root / "prefix_worlds.json", [dict(w, events=w["events"][:3]) for w in rows])
    dump(root / "scoring_only.json", keys)
    dump(handoff / "following.json", schedule)
    save_file({"state": initial}, handoff / "states.safetensors")
    dump(handoff / "manifest.json", dict(writer=WRITER, after_events=3,
         sha256={f: digest(handoff / f) for f in ("states.safetensors", "following.json")},
         model_and_code=version_record()))
    process_cases(qwen, reader, writer, directions, initial, schedule, out)


def resume(handoff, out):
    out.mkdir(exist_ok=False, parents=True)
    manifest = read(handoff / "manifest.json")
    assert version_record() == manifest["model_and_code"]
    for f, sha in manifest["sha256"].items():
        assert digest(handoff / f) == sha
    qwen, reader, directions = machine()
    writer = writer_for(reader, manifest["writer"])
    initial = load_file(handoff / "states.safetensors")["state"]
    process_cases(qwen, reader, writer, directions, initial, read(handoff / "following.json"), out)


def score(root):
    live, restored = root / "continuous", root / "restored"
    assert read(live / "execution.json")["pid"] != read(restored / "execution.json")["pid"]
    assert {p.name for p in live.iterdir()} == {p.name for p in restored.iterdir()}
    for p in live.glob("*.json"):
        if p.name != "execution.json":
            assert p.read_bytes() == (restored / p.name).read_bytes(), p.name
    a, b = (load_file(d / "descendants.safetensors") for d in (live, restored))
    assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)
    labels = read(root / "scoring_only.json")
    old = [x["old"] for x in labels]
    anchor = [x["anchor"] for x in labels]
    flip = ["A" if v == "B" else "B" for v in old]
    def sign(x):
        return "B" if x > 0 else "A"
    report, first_change, paired_weak = {}, {}, {}
    for arm in ARMS:
        report[arm] = {}
        before = read(live / f"{arm}_before_reads.json")
        ok = [sign(x) == y for x,y in zip(before["target"], old, strict=True)]
        anchor_ok = [sign(x) == y for x,y in zip(before["anchor"], anchor, strict=True)]
        first = [None] * len(old)
        for case in CASES:
            key = arm + "_" + case
            v = read(live / (key + "_reads.json"))
            kept = [sign(x) == y for x,y in zip(v["target"], old, strict=True)]
            loss = [int(i and not j) for i,j in zip(ok, kept)]
            item = dict(old_correct=sum(kept), reversed_correct=len(old)-sum(kept),
                        initially_correct=sum(ok), false_overrides=sum(loss),
                        anchor_at_risk=sum(anchor_ok),
                        anchor_lost=sum(i and sign(x)!=y for i,x,y in zip(anchor_ok, v["anchor"], anchor)))
            if case.startswith("weak"):
                for i, lost in enumerate(loss):
                    if lost and first[i] is None:
                        first[i] = int(case[-1])
            if case == "weak1":
                paired_weak[arm] = loss
            if case in TEXT:
                gen = read(live / (key + "_text.json"))
                for tag, truth in (("old", old), ("changed", flip)):
                    correct = [g["semantic"] == y for g,y in zip(gen, truth)]
                    item[tag + "_text_pairs"] = int(pair_values(correct, True).sum())
                item["unclear"] = sum(g["semantic"] is None for g in gen)
            report[arm][case] = item
        first_change[arm] = {str(n):sum(x==n and eligible for x,eligible in zip(first,ok))
                             for n in (1,2,3,4,None)}
    own = read(live / "source_gate_before_text.json")
    donor = read(live / "donor.json")
    bare = read(live / "bare.json")
    assert read(live / "zero.json") == bare and all(v == own[i^1] for i,v in enumerate(donor))
    for case in ("before", "unrelated", "verified"):
        assert torch.equal(a["source_gate_" + case], a["blind_" + case])
    delta = [u-v for u,v in zip(paired_weak["source_gate"], paired_weak["blind"])]
    dump(root / "result.json", dict(branches=len(old), summary=report,
        first_switch_among_initial_correct=first_change,
        false_switch_delta_all_branches=paired_interval(pair_values(delta, False)),
        exact_restore=dict(states=len(a)*len(old), text_rows=(len(TEXT)*len(ARMS)+3)*len(old),
                           reset_and_donor=len(old), live=read(live / "execution.json"),
                           resumed=read(restored / "execution.json"))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="phase", required=True)
    for phase in ("continuous", "score"):
        sub.add_parser(phase).add_argument("root", type=Path)
    resume_args = sub.add_parser("resume")
    resume_args.add_argument("handoff", type=Path)
    resume_args.add_argument("out", type=Path)
    args = p.parse_args()
    if args.phase == "continuous":
        continuous(args.root)
    elif args.phase == "resume":
        resume(args.handoff, args.out)
    else:
        score(args.root)
