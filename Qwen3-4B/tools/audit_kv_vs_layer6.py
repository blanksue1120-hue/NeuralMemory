"""Read-only experiment 58 verifier and paired-score reconstruction."""

import argparse
import json
from pathlib import Path
import random
import struct

from kv_vs_layer6_trial import ROOT, RUN, digest, read


def indices(n, rng):
    return [rng.randrange(n) for _ in range(n)]


def interval(grouped, seed, draws):
    rng = random.Random(seed)
    sample = []
    count = sum(map(len, grouped))
    for _ in range(draws):
        sample.append(sum(group[i] for group in grouped for i in indices(len(group), rng)) / count)
    sample.sort()
    return dict(delta=sum(map(sum, grouped)) / count,
                ci=[sample[int((draws - 1) * q)] for q in (.025, .975)])


def state_size(path, arm, shape, lengths):
    kind, codec, slots, layers = shape
    with path.open("rb") as stream:
        header_len, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(header_len))
        expected = {}
        if kind == "kv":
            expected.update({key: ("BF16", [72, len(layers), 8, slots, 128]) for key in ("key", "value")})
        elif codec == "int8":
            expected = {"codes": ("I8", [72, slots, 2560]), "scale": ("F16", [72, slots, 1])}
        else:
            expected = {"residual": ("BF16", [72, slots, 2560])}
        if codec == "segmean":
            expected["positions"] = ("I16", [72, slots])
        assert set(header) == set(expected), arm
        payload = 0
        ranges = []
        for field, (dtype, dimensions) in expected.items():
            item = header[field]
            assert item["dtype"] == dtype and item["shape"] == dimensions, (arm, field, item)
            size = 1 if dtype == "I8" else 2
            for dim in dimensions:
                size *= dim
            a, b = item["data_offsets"]
            assert b - a == size
            ranges.append((a, b))
            payload += size
        cursor = 0
        for a, b in sorted(ranges):
            assert a == cursor
            cursor = b
        assert payload == cursor and path.stat().st_size == payload + header_len + 8
        if codec == "segmean":
            a, b = header["positions"]["data_offsets"]
            stream.seek(8 + header_len + a)
            positions = struct.unpack(f"<{72 * slots}h", stream.read(b - a))
            for row, length in enumerate(lengths):
                expect = [56 - length + ((j * length // slots) + ((j + 1) * length // slots) - 1) // 2
                          for j in range(slots)]
                observed = list(positions[row * slots:(row + 1) * slots])
                assert observed == expect and sorted(set(observed)) == observed
                assert all(56 - length <= p < 56 for p in observed)
    return dict(payload_bytes=payload, file_bytes=path.stat().st_size, header_bytes=header_len + 8,
                sha256=digest(path))


def load_outputs(root, protocol, jobs):
    all_rows = {str(i) for i in range(len(jobs))}
    outputs = {}
    for name in [*protocol["arms"], *protocol["references"][2:], "full_text"]:
        path = root / "full_text.json" if name == "full_text" else root / "cold_outputs" / (name + ".json")
        operations = read(path)
        assert set(operations) == {"own", "donor"}
        has_donor = name == "full_text" or name in protocol["arms"]
        assert (operations["donor"] is not None) == has_donor
        for action, rows in operations.items():
            if rows is not None:
                assert set(rows) == all_rows
                for row in rows.values():
                    assert set(row) == {"ids", "text"} and isinstance(row["text"], str)
                    assert 1 <= len(row["ids"]) <= protocol["greedy_max_new_tokens"]
                    assert all(isinstance(i, int) and i >= 0 for i in row["ids"])
                outputs[name if action == "own" else name + "_donor"] = [rows[str(i)] for i in range(len(jobs))]
    return outputs


def summarize(root):
    p = read(root / "protocol.json")
    jobs = read(root / "cold_input" / "queries.json")
    truth = read(root / "private" / "truth.json")
    write = read(root / "write_runtime.json")
    cold = read(root / "cold_runtime.json")
    ref = read(root / "reference_runtime.json")
    assert len({write["pid"], cold["pid"], ref["pid"]}) == 3
    assert p["records"] == len(truth) == 72 and p["queries"] == len(jobs) == 144
    inputs = read(root / "inputs.json")
    assert all(digest(root / path) == fingerprint for path, fingerprint in inputs.items())
    for path, fingerprint in p["script_sha256"].items():
        assert digest(ROOT / "tools" / path) == fingerprint
    names = [name for record in truth for name in record["names"]]
    assert len(set(names)) == 144
    assert read(root / "private" / "write_records.json") == [r["body"] for r in truth]
    assert all(all(name in r["body"] for name in r["names"]) for r in truth)
    for i, j in enumerate(jobs):
        assert set(j) == {"row", "donor", "field", "question"}
        assert j["row"] == i // 2 and j["donor"] == (i // 2) ^ 1 and j["field"] == i % 2
        source, donor = truth[j["row"]], truth[j["donor"]]
        assert source["domain"] == donor["domain"] and source["pair"] == donor["pair"]
        assert j["question"] == p["prompt"]["questions"][source["domain"]][j["field"]]
        assert not any(name in j["question"] for name in names)
    assert write["full_rope_native_exact_layers"] == 36
    lengths = write["valid_token_lengths"]
    assert len(lengths) == 72 and 16 <= min(lengths) <= max(lengths) <= 56
    disk = {}
    texts = [len(r["body"].encode("utf-8")) for r in truth]
    mean = sum(texts) / len(texts)
    for arm, config in p["arms"].items():
        entry = state_size(root / "cold_input" / (arm + ".safetensors"), arm, config, lengths)
        assert all(entry[k] == write["arms"][arm][k] for k in ("file_bytes", "payload_bytes", "sha256"))
        entry.update(file_bytes_per_record=entry["file_bytes"] / len(truth),
                     payload_bytes_per_record=entry["payload_bytes"] // len(truth),
                     file_to_utf8=entry["file_bytes"] / sum(texts))
        disk[arm] = entry
    outputs = load_outputs(root, p, jobs)
    exact_rows = {}
    flags = {}
    recorded = read(root / "case_scores.json")
    assert set(recorded) == set(outputs)
    for arm, answers in outputs.items():
        swapped = arm.endswith("_donor")
        row_marks = []
        for i, answer in enumerate(answers):
            text = answer["text"].strip()
            text = text.strip(" \u3002.!！“”「」\"'").strip()
            own = truth[i // 2]["names"][i % 2]
            target = truth[(i // 2) ^ swapped]["names"][i % 2]
            row_marks.append([text == target, text == own, target in text])
        assert recorded[arm] == row_marks, f"Independent case-score disagreement: {arm}"
        exact_rows[arm] = row_marks
        flags[arm] = [row_marks[2 * i][0] and row_marks[2 * i + 1][0] for i in range(len(truth))]
    areas = {name: [i for i, r in enumerate(truth) if r["domain"] == name] for name in p["domains"]}
    areas["all"] = list(range(len(truth)))
    areas_for_all = list(p["domains"])

    def paired(a, b, area):
        pooled = areas_for_all if area == "all" else [area]
        groups = []
        for domain in pooled:
            rows = areas[domain]
            groups.append([sum(int(flags[a][i]) - int(flags[b][i]) for i in rows[j:j + 2]) / 2
                           for j in range(0, len(rows), 2)])
        return interval(groups, p["bootstrap_seed"], p["bootstrap_draws"])

    records = {}
    for area, rows in areas.items():
        stats = {}
        for arm, marks in exact_rows.items():
            m = [marks[i * 2 + f] for i in rows for f in range(2)]
            stats[arm] = dict(exact=sum(x[0] for x in m), own_exact=sum(x[1] for x in m),
                              contains=sum(x[2] for x in m), both=sum(flags[arm][i] for i in rows),
                              questions=len(m), records=len(rows))
        pairs = {}
        controls = {}
        for name, (a, b) in p["comparisons"].items():
            pairs[name] = dict(own=paired(a, b, area), donor=paired(a + "_donor", b + "_donor", area))
        for arm, (kind, *_) in p["arms"].items():
            blank = "blank_kv" if kind == "kv" else "blank_l6"
            full = "kv_all_full" if kind == "kv" else "l6_full"
            vs_blank = paired(arm, blank, area)
            controls[arm] = dict(own_vs_blank=vs_blank, donor_vs_blank=paired(arm + "_donor", blank, area),
                                 own_vs_family_full=paired(arm, full, area),
                                 donor_vs_family_full=paired(arm + "_donor", full + "_donor", area))
            gates = p["gates"]
            if area != "all":
                controls[arm]["functional_gate"] = (
                    stats[arm]["both"] >= gates["per_domain_both_min"]
                    and stats["full_text"]["both"] >= gates["require_full_text_both_min"]
                    and stats[arm + "_donor"]["both"] >= gates["require_donor_both_min"]
                    and vs_blank["ci"][0] > gates["bootstrap_lower_vs_matching_blank_strictly_above"]
                )
                controls[arm]["preservation_gate"] = all(
                    stats[full + suffix]["both"] - stats[arm + suffix]["both"]
                    <= gates["compression_preservation_max_lost_both_per_domain"] for suffix in ("", "_donor"))
        records[area] = dict(scores=stats, paired_comparisons=pairs, controls=controls)

    hot = read(root / "hot.json")
    expect_hot = {str(i) for i, j in enumerate(jobs) if truth[j["row"]]["pair"] < 6 and j["field"] == 0}
    assert len(expect_hot) == 36 and set(hot) == set(p["arms"])
    parity = {}
    for arm, operations in hot.items():
        assert set(operations) == {"own", "donor"}
        for mode, batch in operations.items():
            name = arm if mode == "own" else arm + "_donor"
            assert set(batch) == expect_hot
            mismatch = [int(i) for i, row in batch.items() if row["ids"] != outputs[name][int(i)]["ids"]]
            parity[name] = dict(matched=len(expect_hot) - len(mismatch), n=len(expect_hot), mismatch=mismatch)
    blank_parity = {arm: sum(a["ids"] == b["ids"] for a, b in zip(outputs[arm], outputs["blank"], strict=True))
                    for arm in ("blank_l6", "blank_kv")}
    return dict(data=dict(utf8_total_bytes=sum(texts), utf8_mean=mean, valid_tokens=[min(lengths), max(lengths)]),
                disk=disk, metrics=records, hot_parity=parity, blank_token_parity=blank_parity,
                runtimes=dict(write=write, cold=cold, reference=ref))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=RUN)
    args = parser.parse_args()
    expected = read(args.root / "result.json")
    result = summarize(args.root)
    assert result == expected, "Independent recomputation disagrees with result.json"
    blanks = result["blank_token_parity"]
    blank_hits = {arm: result["metrics"]["all"]["scores"][arm]["exact"] for arm in ("blank", *blanks)}
    hot = result["hot_parity"]
    print("AUDIT_OK: 72 records / 144 queries, independent case scores, paired bootstrap, state headers and SHA-256")
    print(f"Blank token parity {blanks}; blank exact {blank_hits}")
    print(f"Hot/cold token parity {sum(r['matched'] for r in hot.values())}/{sum(r['n'] for r in hot.values())}")
    if not (all(x == 144 for x in blanks.values()) and not any(blank_hits.values())
            and all(r["matched"] == r["n"] for r in hot.values())):
        raise SystemExit("Recovery or blank acceptance gate failed; preserve the run for analysis")


if __name__ == "__main__":
    main()
