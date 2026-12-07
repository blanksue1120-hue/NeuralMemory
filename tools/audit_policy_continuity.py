"""Re-score Study 56 from stored evidence using only the Python standard library."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_hashes(root, expected):
    for name, checksum in expected.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == checksum, name


def observed(events):
    return [int(e["posted"] == e["observed"]) for e in events]


def expected_state(flags, width):
    return dict(counts=[sum(flags), len(flags)], recent=flags[-width:])


def name(text):
    return text.strip().strip("。.!！“”「」\"' ").strip()


def action_ok(result, regime):
    return result["action"] == ("follow" if regime == "H" else "inspect")


def archive_ok(outputs, gold, uid):
    return [name(v) for v in outputs[uid]] == gold[uid]


def verify(root):
    protocol = read(root / "protocol.json")
    results = read(root / "results.json")
    restore = read(root / "cold.json")
    live = {phase: read(root / f"live_{phase}.json") for phase in ("before", "after")}
    worlds = read(root / "score_only.json")
    original = read(root / "before_input.json")
    transition = read(root / "transition_input.json")
    verify_hashes(root, protocol["locked"])
    verify_hashes(root, results["manifest"])

    states = {}
    for phase in ("before", "after"):
        location = root / "handoff" / phase
        verify_hashes(location, read(location / "manifest.json"))
        states[phase] = read(location / "states.json")
    width = protocol["window"]
    for uid, row in states["before"].items():
        assert expected_state(observed(original[uid]["stream"]), width) == row["state"]
    for uid, row in states["after"].items():
        recipe = transition["rows"][uid]
        assert row["parent"] == recipe["parent"] and row["feedback"] == recipe["feedback"]
        older = observed(original[recipe["parent"]]["stream"])
        suffix = observed(transition["feedback"][recipe["feedback"]]["stream"])
        assert expected_state(older + suffix, width) == row["state"]
        assert row["checkpoints"] == {
            tick: expected_state(older + suffix[:int(tick)], width) for tick in row["checkpoints"]
        }

    for phase, gold, bank in (("before", "pre_answers", "pre"), ("after", "post_answers", "feedback")):
        outputs = restore[phase]["archive"]
        refs = {uid: exp for block in worlds for uid, exp in block[gold].items()}
        donors = {}
        for block in worlds:
            left, right = block[bank].values()
            donors.update({left: right, right: left})
        assert len(refs) == len(outputs["own"]) == 64
        expected = dict(outputs, full=live[phase]["archive"]["full"])
        for mode, vals in expected.items():
            assert set(vals) == set(refs)
            answers = refs if mode != "donor" else {uid: refs[donors[uid]] for uid in refs}
            ok = sum(archive_ok(vals, answers, uid) for uid in refs)
            assert ok == results["archive"][phase]["results"][mode]["both"], (phase, mode)
        exactly_restored = sum(outputs["own"][i] == live[phase]["archive"]["own"][i] for i in refs)
        assert exactly_restored == results["archive"][phase]["exact_cold"]

    for seed in results["policy"]:
        before = restore["before"]["actions"]["models"][seed]["last16"]
        after = restore["after"]["actions"]["models"][seed]
        first = sum(all(action_ok(before[i], r) for r, i in w["pre"].items()) for w in worlds)
        assert first == results["policy"][seed]["before"]["last16"]["correct_pair"]
        for mode, outputs in after.items():
            for chain, regimes in (("switch", ("HL", "LH")), ("steady", ("HH", "LL"))):
                correct_blocks = [
                    w for w in worlds if all(
                        action_ok(before[w["pre"][r[0]]], r[0])
                        and action_ok(outputs[w["post"][r]], r[-1]) for r in regimes
                    )
                ]
                assert len(correct_blocks) == results["policy"][seed]["after"][mode][chain + "_chain"]
                if mode != "last16":
                    continue
                both = 0
                for w in correct_blocks:
                    historical = all(
                        archive_ok(restore["before"]["archive"]["own"], w["pre_answers"], w["pre"][r[0]])
                        and archive_ok(restore["after"]["archive"]["own"], w["post_answers"], w["feedback"][r[-1]])
                        for r in regimes
                    )
                    both += historical
                print(seed, chain, "correct decisions and both fields in both stages:", both)

    assert set(restore["interventions"]) == set(states["after"])
    stat_changes = 0
    archive_changes = 0
    for uid, variants in restore["interventions"].items():
        own, stat, archive = (variants[k] for k in ("own", "only_stat", "only_old_event"))
        assert own["stat_id"] == archive["stat_id"] == uid
        assert own["archive_id"] == stat["archive_id"] and own["archive_id"] != archive["archive_id"]
        assert own["old_event"] == stat["old_event"] and own["action"] == archive["action"]
        assert own["stat_id"] != stat["stat_id"]
        assert states["after"][stat["stat_id"]]["parent"] == own["archive_id"]
        stat_changes += all(stat["action"][s]["action"] != own["action"][s]["action"] for s in own["action"])
        archive_changes += archive["old_event"][1] != own["old_event"][1]
    counts = results["verified"]["interventions"]
    assert counts["stat_only_changed_action_both_models"] == stat_changes
    assert counts["archive_only_changed_observed_text"] == archive_changes
    print("Checkpoint state, archive recovery, paired decisions, and independent substitutions verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    verify(parser.parse_args().run)

