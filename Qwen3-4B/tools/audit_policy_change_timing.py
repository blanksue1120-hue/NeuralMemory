"""Independent, CPU-only audit of the sealed Study 57 artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import struct

PROB = {"H": .90, "L": .55}
MODES = ("all", "last16", "confirm3", "zero")
GROUPS = ("steady", "pulse", "switch")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files(root, hashes):
    for name, value in hashes.items():
        assert sha(root / name) == value, name


def ratio(bits):
    return max(-1., min(1., ((sum(bits) + 1)/(len(bits) + 2) - .75) / .2))


def canonical(r):
    return "follow" if r == "H" else "inspect"


def gain(word, regime):
    return PROB[regime] if word == "follow" else .75 if word == "inspect" else 0.


def continuous(flags, span):
    for i, flag in enumerate(flags):
        if flag and i+span <= len(flags) and flags[i:i+span] == [True] * span:
            return i
    return None


def verify(root):
    p = read(root / "protocol.json")
    verify_files(root, p["locked"])
    warm, span, n = (p["fixed"][k] for k in ("window", "sustain", "horizon"))
    met = read(root / "results.json")
    verify_files(root, met["files"])
    execution = read(root / "execution.json")
    verify_files(root, execution["outputs"])
    pack = root / "archive_handoff"
    verify_files(pack, read(pack / "manifest.json"))
    score = read(root / "score_only.json")
    views = read(root / "observations.json")
    states = read(root / "state_traces.json")
    schedule = read(root / "schedule.json")
    assert len(views) == 192 and len(score) == 32
    assert len(schedule["queries"]) == p["schedule"]["unique"]
    intervals = []

    for b in score:
        point, split = b["onset"], b["split"]
        intervals.append(b["duration"])
        for old, refs in b["ids"].items():
            a, f, t = (views[refs[g]] for g in GROUPS)
            assert {(x["cue"], x["arrow"]) for x in (a, f, t)} == {(a["cue"], a["arrow"])}
            assert a["warmup"] == f["warmup"] == t["warmup"]
            assert a["feedback"][:point] == f["feedback"][:point] == t["feedback"][:point]
            assert f["feedback"][point:split] == t["feedback"][point:split]
            assert a["feedback"][point] != f["feedback"][point]
            assert a["feedback"][split:] == f["feedback"][split:]
            assert f["feedback"][split] != t["feedback"][split]
            for m in MODES:
                assert states[refs["pulse"]][m][:split] == states[refs["switch"]][m][:split]
                assert schedule["lookup"][refs["pulse"]][m][:split] == schedule["lookup"][refs["switch"]][m][:split]
            for uid in refs.values():
                v = views[uid]
                history = v["warmup"] + v["feedback"]
                old_strength = ratio(v["warmup"][-warm:])
                crossing = 0
                for step in range(len(v["feedback"])):
                    prefix = history[:len(v["warmup"]) + step + 1]
                    window = ratio(prefix[-warm:])
                    if (window > 0) == (old_strength > 0):
                        crossing = 0
                        old_strength = window
                    else:
                        crossing += 1
                        if crossing == p["fixed"]["confirmation"]:
                            crossing = 0
                            old_strength = window
                    exact = (ratio(prefix), window, old_strength, 0.)
                    for arm, value in zip(MODES, exact, strict=True):
                        assert states[uid][arm][step] == value
                        key = schedule["lookup"][uid][arm][step]
                        if key is not None:
                            q = schedule["queries"][key]
                            assert (q["cue"], q["arrow"]) == (v["cue"], v["arrow"])
                            assert struct.pack("<f", q["r"]) == struct.pack("<f", value)

    runs = [("statistics", met["statistics"], None)]
    runs.extend((seed, run, read(root / f"raw_{seed}.json")) for seed, run in met["native"].items())
    diagnostics = {}
    for label, summary, raw in runs:
        arms = tuple(MODES if raw is None else p["schedule"]["actual_gpu_dense"])
        diagnostics[label] = {}
        for arm in arms:
            class_payoffs = {f"{old}/{g}": [] for old in PROB for g in GROUPS}
            class_visible = {x: [] for x in class_payoffs}
            rights, single, extras, recovery, prefix_new = [], [], [], [], []
            confirmed_from_correct_entry = 0
            wrong_pulses, wrong_steady = [], []
            for b in score:
                onset, split = b["onset"], b["split"]
                for old, refs in b["ids"].items():
                    new = "L" if old == "H" else "H"
                    if raw is None:
                        acts = {g: ["follow" if v > 0 else "inspect" for v in states[uid][arm]]
                                for g, uid in refs.items()}
                    else:
                        acts = {g: [raw[x]["action"] for x in schedule["lookup"][uid][arm]]
                                for g, uid in refs.items()}
                    for g, arr in acts.items():
                        payoffs = [gain(v, new if g == "switch" and t >= onset else old)
                                   for t, v in enumerate(arr)]
                        class_payoffs[f"{old}/{g}"].append(sum(payoffs))
                        class_visible[f"{old}/{g}"].append(sum(payoffs[split:split+n]))
                    assert acts["pulse"][:split] == acts["switch"][:split]
                    cut = range(split, split+n)
                    flags = [acts["switch"][i] == canonical(new) for i in cut]
                    single.append(any(flags))
                    confirmation = continuous(flags, span)
                    rights.append(confirmation)
                    confirmed_from_correct_entry += acts["switch"][onset-1] == canonical(old) and confirmation is not None
                    prefix_new.append(any(a == canonical(new) for a in acts["switch"][onset:split]))
                    f, s = ([acts[g][i] for i in cut] for g in ("pulse", "steady"))
                    first_extra = next((i for i, (x, y) in enumerate(zip(f,s,strict=True))
                                        if x == canonical(new) and y == canonical(old)), None)
                    if first_extra is not None:
                        later = continuous([x == canonical(old) for x in f[first_extra+1:]], span)
                        recovery.append(None if later is None else 1 + later)
                    extras.append(first_extra)
                    wrong_pulses.append(sum(a == canonical(new) for a in f))
                    wrong_steady.append(sum(a == canonical(new) for a in s))
            co = summary["counts"]
            sw = co[f"{arm}/both/switch"]
            pu = co[f"{arm}/both/pulse"]
            st = co[f"{arm}/both/steady"]
            assert sw["n"] == pu["n"] == st["n"] == 64
            assert sw["sustained"] == sum(i is not None for i in rights)
            assert sw["restricted_delay_sum"] == sum(n if i is None else i for i in rights)
            assert sw["any_correct"] == sum(single) and sw["prefix_new"] == sum(prefix_new)
            assert pu["extra_any"] == sum(i is not None for i in extras)
            assert pu["recovered"] == sum(i is not None for i in recovery)
            assert pu["recovery_delay_sum"] == sum(i or 0 for i in recovery)
            assert pu["false_ticks"] == sum(wrong_pulses) and st["false_ticks"] == sum(wrong_steady)
            decomp = {f: [round(mean(class_payoffs[f]), 5), round(mean(class_visible[f]), 5)] for f in class_payoffs}
            for k, data in (("full", class_payoffs), ("visible", class_visible)):
                assert abs(summary["utility"][arm][k] - mean(mean(v) for v in data.values())) < 1.e-12
            diagnostics[label][arm] = decomp
            print(label, arm, "correct entry then sustained change:", confirmed_from_correct_entry, "/ 64")
    archived = read(root / "archive_keys.json")
    recovered = read(root / "archive_cold.json")["archive"]
    initial = read(root / "archive_initial.json")
    for phase in ("old", "split"):
        ids = [i for i in archived["expected"] if i.endswith("-"+phase)]
        assert len(ids) == met["archive"][phase]["n"]
        for mode, group in {**recovered, "full": initial["full"]}.items():
            n_ok = sum([x.strip().strip("。.!！“”「」\"' ").strip() for x in group[i]]
                       == archived["expected"][archived["donors"][i] if mode == "donor" else i] for i in ids)
            assert n_ok == met["archive"][phase]["both"][mode]
    print("Verified shared anomaly ticks:", sum(intervals)*2)
    print("Per-regime expected rewards [48-step total, 16-step post-split]:")
    print(json.dumps(diagnostics, indent=2))
    print("Verified locked inputs, per-observation states, action coverage, censoring and archival outcomes.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    verify(p.parse_args().run)

