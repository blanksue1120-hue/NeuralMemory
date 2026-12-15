"""Read-only reconstruction and audit of Round 60."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import math
import random
import re
import sys

sys.dont_write_bytecode = True
import numpy as np
import native_explicit_60 as M

check, read = M.check, M.read
ATOL = 1e-12


def same(actual, expected, path="result", atol=ATOL):
    if isinstance(expected, dict):
        check(isinstance(actual, dict) and actual.keys() == expected.keys(), f"{path}: keys")
        for k, v in expected.items():
            same(actual[k], v, f"{path}/{k}", atol)
    elif isinstance(expected, (tuple, list)):
        check(isinstance(actual, (tuple, list)) and len(actual) == len(expected), f"{path}: length")
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            same(a, b, f"{path}/{i}", atol)
    elif isinstance(expected, float):
        check(isinstance(actual, (int, float)) and math.isfinite(actual)
              and abs(actual-expected) < atol, f"{path}: {actual} != {expected}")
    else:
        check(actual == expected, f"{path}: {actual} != {expected}")


def audit_prepared(root, proto):
    check(proto["assets"] == M.assets() and proto["scripts"] == M.scripts(), "pinned bytes")
    for key, value in M.configuration().items():
        same(proto[key], value, "protocol/" + key)
    data, labels, oracle = M.materials(proto["smoke"])
    same(data, read(root/M.PUB), "public provenance")
    same(labels, read(root/"private/labels.json"), "label provenance")
    same(oracle, read(root/M.ORACLE), "oracle provenance")
    allowed = {
        "legacy": {"id","bank","stream","q"}, "episodes": {"id","bank","turns"},
        "cn": {"id","bank","q","turns"}, "loop": {"id","bank","q","turns","path","reply_turns"},
        "en": {"id","q","date","sessions"}, "router": {"case_id","bank","keys","text","read"},
    }
    for zone, rows in data.items():
        check(all(set(x) == allowed[zone] for x in rows), f"{zone}: forbidden public fields")
    check(all(set(s) == {"date","turns"} for x in data["en"] for s in x["sessions"]), "public session fields")
    check(all(set(x) == {"streams","queries"} for x in oracle.values()), "oracle schedule only")
    pool = read(root/"private/train_dev.json")
    fresh = M.training_material()
    same(pool, fresh, "training material")
    same(M.preparation_report(pool), proto["split"], "leak and budget reconstruction")
    alt = pool["cn"]["ban_alt_4b"]["all"]
    same(sum(old == M.NONE for old, _, _ in alt), 100, "ban/alt cold starts")
    preserved = [(old, target) for old, _, target in alt if "禁用:" in old and ";可用:" in old]
    check(len(preserved) == 100 and all(target.startswith(old + ";") for old, target in preserved),
          "ban/alt preservation")
    same({k: len(v) for k, v in data.items()}, proto["counts"], "counts")
    return data, labels, oracle, pool


def adapter_geometry(path, rank):
    from safetensors import safe_open
    expected = {}
    for layer in range(36):
        prefix = f"model.layers.{layer}."
        groups = {"self_attn": {"q": (2560,4096), "k": (2560,1024), "v": (2560,1024), "o": (4096,2560)},
                  "mlp": {"gate": (2560,9728), "up": (2560,9728), "down": (9728,2560)}}
        for block, projs in groups.items():
            for name, (din,dout) in projs.items():
                stem = f"{prefix}{block}.{name}_proj"
                expected[stem+".A"] = [rank,din]
                expected[stem+".B"] = [dout,rank]
    with safe_open(str(path), framework="numpy") as f:
        check(set(f.keys()) == expected.keys(), "not seven projections per layer")
        digest = M.hashlib.sha256()
        for name, shape in sorted(expected.items()):
            view = f.get_slice(name)
            check(view.get_shape() == shape and view.get_dtype() == "F32", name)
            digest.update(name.encode())
            digest.update(f.get_tensor(name).tobytes())
    return digest.hexdigest(), sum(math.prod(v) for v in expected.values())


def audit_training(root, p, pool):
    evidence = {}
    for role, (rank, params) in M.RANKS.items():
        a = root/M.ADAPTER[role]
        rep = read(root/f"{role}_summary.json")
        check(rep["rank"] == rank and rep["params"] == params and rep["adapter_sha"] == M.sha(a), role)
        check(rep["base_before"] == rep["base_after"] and len(rep["base_before"]) == 64
              and rep["no_lora_diff"] == 0 and 0 <= rep["teacher_loss_diff"] <= 0.01, role+" frozen/CE")
        if role == "writer":
            check(rep["fast_decode"] == 1.0, "active batch decode")
        check(rep["base_before"] == p.get("_audit_base", rep["base_before"]),
              "different initial frozen fingerprint across adapters")
        cfg = p["hyperparameters"][role]
        n = 4 if p["smoke"] else cfg["steps"]
        check(len(rep["trace"]) == n and [r["step"] for r in rep["trace"]] == list(range(1,n+1)), "step trace")
        for r in rep["trace"]:
            same(r["lr"], M.learning_rate(r["step"], n, min(cfg["warmup"],n//2)), "LR")
            check(r["seconds"] > 0 and r["peak_alloc_gib"] > 0 and
                  r["peak_reserved_gib"] >= r["peak_alloc_gib"] and math.isfinite(r["loss"]), "training telemetry")
            expected = {"router": 4} if role == "router" else {"cn": 6, "en": 2}
            same({k: len(v) for k, v in r["lengths"].items()}, expected, "pure microbatches")
        if role == "router":
            picks = [i for row in rep["trace"] for i in row["router_indices"]]
            rows = pool["router_train"]
            rng = random.Random(p["seed"]+1)
            expected_picks = []
            total = n * cfg["effective"]
            for start in range(0, total, len(rows)):
                epoch = list(range(len(rows)))
                rng.shuffle(epoch)
                expected_picks.extend(epoch[:total-start])
            check(all(len(row["router_indices"]) == cfg["effective"] for row in rep["trace"]),
                  "router batch size")
            same(picks, expected_picks, "router shuffled epochs")
            same(rep["router_counts"], Counter(rows[i]["kind"] for i in picks), "router kind counts")
        else:
            weights = Counter({k: v*(n//4) for k, v in p["en_weights"].items()})
            observed = Counter(x for r in rep["trace"] for x in r["en_buckets"])
            check(n%4 == 0 and observed == weights, f"English scheduled counts {observed}")
            expected_cn = {k: amount*n for k, amount in p["cn_alloc"].items()}
            counts = {}
            for bucket, bins in pool["cn"].items():
                keys = sorted(bins)
                amount = p["cn_alloc"][bucket]
                counts[bucket] = dict.fromkeys(keys, 0)
                for i, row in enumerate(rep["trace"]):
                    expected = [keys[(i*amount+j) % len(keys)] for j in range(amount)]
                    check(row["cn_sub_bins"].keys() == p["cn_alloc"].keys(), "CN batch buckets")
                    same(row["cn_sub_bins"][bucket], expected, f"{bucket} round-robin step {i+1}")
                    for key in expected:
                        counts[bucket][key] += 1
            same(rep["cn_counts"], expected_cn, "CN bucket counts")
            same(rep["cn_sub_counts"], counts, "CN sub-bin counts")
        predictions = read(root/f"{role}_dev.json")
        steps = [n] if p["smoke"] else list(range(cfg["eval_every"],n+1,cfg["eval_every"]))
        check([r["step"] for r in rep["curve"]] == steps and len(predictions) == len(steps), "dev frequency")
        dev = M.validation_data(pool, role, p["smoke"])
        for evidence_row, checkpoint in zip(predictions, rep["curve"], strict=True):
            values = M.validate_router(dev, evidence_row) if role == "router" else M.validate_writer(dev, evidence_row)
            same({k: checkpoint[k] for k in values}, values, role+" dev")
            if role == "writer":
                check(all(len(y["note"].encode()) <= 80 for rows in evidence_row["cn"].values() for y in rows)
                      and all(len(y["note"].encode()) <= 240 for y in evidence_row["en"]), "dev note overflow")
        best = max(rep["curve"], key=lambda x: (x["macro"],x["total"]) if role == "router" else x["select"])
        digest, n_params = adapter_geometry(a, rank)
        check(best["step"] == rep["best_step"] and best["weight_digest"] == digest and n_params == params,
              "selected checkpoint")
        p["_audit_base"] = rep["base_before"]
        evidence[role] = rep
    return evidence


def validate_route(y, keys, text, reading):
    row = dict(keys=keys, text=text, read=reading)
    check(y["key"] == M.normalized(y["text"], keys, reading)
          and y["routing_input"] == M.router_input(row), "route replay")


def route_inventory(data, routes):
    for x in data["episodes"] + data["loop"]:
        key = x["id"]
        keys = {}
        for i, (text, y) in enumerate(zip(x["turns"], routes["turns"][key], strict=True)):
            validate_route(y, list(keys), text, False)
            if y["key"] != "=":
                keys.setdefault(y["key"], []).append(i)
        same(keys, routes["dirs"][key], "slot order")
        check(list(keys) == list(routes["dirs"][key]), "directory insertion order")
    for x in data["router"]:
        validate_route(routes["router"][x["case_id"]], x["keys"], x["text"], x["read"])
    for x in data["legacy"] + data["loop"]:
        key = x["id"]
        directory = routes["dirs"][x.get("stream", key)]
        validate_route(routes["reads"][key], list(directory), x["q"], True)
    for x in data["loop"]:
        key = x["id"]
        plan = routes["post"][key]
        root_keys = dict(routes["dirs"][key])
        check(plan["initial_key"] == routes["reads"][key]["key"], "initial slot")
        if x["path"] in ("P1_ambiguity", "P2_absent_slot"):
            for turn, y in zip(x["reply_turns"], plan["post_route"], strict=True):
                validate_route(y, list(root_keys), turn, x["path"] == "P1_ambiguity")
                if x["path"] == "P2_absent_slot" and y["key"] != "=":
                    root_keys.setdefault(y["key"], [])
        elif x["path"] == "P3_in_slot":
            key0 = plan["initial_key"]
            fallback = key0 if key0 in root_keys else M.DEFAULT if M.DEFAULT in root_keys or not root_keys else next(iter(root_keys))
            check(plan["write_key"] == fallback and not plan["post_route"], "P3 slot")
            root_keys.setdefault(fallback, [])
        else:
            check(x["reply_turns"] is None and not plan["post_route"], "control writeback")
        same(plan["post_keys"], root_keys, "post keys")
        check(list(plan["post_keys"]) == list(root_keys), "post directory order")
        if x["path"] == "P2_absent_slot":
            validate_route(plan["followup"], list(root_keys), x["q"], True)
        else:
            check(plan["followup"] is None, "unexpected second routed query")


def replay_notes(streams, initial, trace, stops):
    values = list(initial)
    counters = [0] * len(streams)
    for row in trace:
        i, step = row["unit"], row["step"]
        check(0 <= i < len(values) and step == counters[i] < len(streams[i])
              and 1 <= len(row["ids"]) <= 48, "write trace")
        state, clipped, skip, cap = M.trim_cn(values[i], {"text":row["raw"],"ids":row["ids"]}, stops)
        check((state,clipped,skip,cap) == (row["text"],row["clipped"],row["noop"],row["cap_hit"])
              and len(state.encode()) <= 80, "Chinese note replay")
        values[i] = state
        counters[i] += 1
    same(counters, [len(s) for s in streams], "write turn coverage")
    return values


def audit_write(root, data, oracle):
    routes, persisted, rep = read(root/M.ROUTES), read(root/M.NOTES), read(root/"write_summary.json")
    route_inventory(data, routes)
    units, refs, plan = M.unit_plan(data, oracle, routes)
    wi, wu = M.update_plan(plan)
    check(len(units) == rep["unique_streams"] and len(wu) == rep["unique_updates"], "stream de-duplication")
    stops = read(M.MODEL/"generation_config.json")["eos_token_id"]
    stops = {stops} if isinstance(stops,int) else set(stops)
    initial = replay_notes(units, [M.NONE]*len(units), rep["cn_trace"], stops)
    states = [initial[w["base"]] if w["base"] is not None else M.NONE for w in wu]
    after = replay_notes([w["turns"] for w in wu], states, rep["post_trace"], stops)
    updated = {k: after[i] for k, i in wi.items()}
    cursor, en = 0, {}
    for q in data["en"]:
        notes = []
        for s in q["sessions"]:
            y = rep["en_trace"][cursor]
            cursor += 1
            note = f"[{s['date']}] " + M.D.teleclip(y["raw"])
            check(y["text"] == note and 1 <= len(y["ids"]) <= 72
                  and len(note.encode()) <= 240 and y["clipped"] == (len(M.D.one_line(y["raw"]).encode()) > 227),
                  "English note replay")
            notes.append(note)
        en[q["id"]] = notes
    check(cursor == len(rep["en_trace"]), "English write coverage")
    same(persisted, M.notes_payload(data, refs, plan, initial, updated, en), "cold payload")
    for zone in ("cn", "post", "en"):
        stats = rep["stats"][zone]
        trace = rep[f"{zone}_trace"]
        check(stats["overflow_count"] == 0, "budget")
        for field, key in (("text", "forbidden_biyong_count"), ("raw", "raw_biyong_count")):
            same(stats[key], sum(bool(re.search(r"避用[:：]", row[field])) for row in trace), f"{zone}/{key}")
        same(stats, M.note_stats(trace, english=zone=="en", elapsed=stats["seconds"]), zone)
    return persisted


def audit_generation(root, p, notes, labels):
    existing = {}
    for lang, jobs in (("cn", M.cn_jobs(notes)), ("en", M.en_jobs(notes, p))):
        outputs = read(root/f"{lang}.json")
        check({(k,t) for k,ts in outputs.items() for t in ts} == jobs.keys(), lang+" job coverage")
        cache = {}
        for (k,t), request in jobs.items():
            y = outputs[k][t]
            check(math.isfinite(y["h_note"]) and y["h_note"] >= 0
                  and 1 <= len(y["ids"]) <= request[-1] and len(y["top5"]) == 5,
                  f"{lang} prediction")
            if request in cache:
                same(y, cache[request], "identical prompt reuse")
            cache[request] = y
        existing.update(outputs)
    hot, cold = read(root/"hot_ref.json"), read(root/"cold.json")
    check(len(hot) == sum(p["hot"]) and hot == cold, "hot/cold exact text/tokens/entropy")
    for (key, tag), row in zip(M.hot_keys(notes,p), hot, strict=True):
        check(row == dict(id=key, method=tag, **existing[key][tag]), "hot replay")
    jobs = M.judge_requests(notes, labels, existing, p)
    output = read(root/"judgments.json")
    count = 0
    for track, req in jobs.items():
        observed = output["tracks"][track]
        check({(k,t) for k,ts in observed.items() for t in ts} == req.keys(), track+" judge coverage")
        for (k,t), prompt in req.items():
            y = observed[k][t]
            count += 1
            verdict = y["text"].strip().rstrip(".")
            check(verdict in ("YES","NO") and y["verdict"] == verdict
                  and y["prompt_sha"] == M.prompt_digest(prompt) and 1 <= len(y["ids"]) <= prompt[-1],
                  f"{k}/{t}: judge")
            if track == "abs_clean":
                check(labels[k]["ab"] and "\nReference:" not in prompt[1], "abstention channel")
            else:
                check(not labels[k]["ab"], "factual channel")
    check(count == output["total"] == (42 if p["smoke"] else 1940) and output["invalid"] == 0
          and not output["bad_samples"], "judge totals")
    return len(hot), count


def bootstrap(group, field_a, field_b, metric):
    """Independent cluster reconstruction and resampling from case-level scores."""
    diffs = {}
    for r in group:
        left = r["values"].get(field_a, {})
        right = r["values"].get(field_b, {})
        if metric in left and metric in right:
            diffs.setdefault(tuple(r["cluster"]), []).append(left[metric] - right[metric])
    if not diffs:
        return None
    sums = np.asarray([math.fsum(d) for d in diffs.values()])
    sizes = np.asarray([len(d) for d in diffs.values()])
    mean = math.fsum(sums)/sum(sizes)
    if np.all(sums/sizes == sums[0]/sizes[0]):
        ci = [mean,mean]
    else:
        rng = np.random.default_rng(600001)
        draws = np.empty(10000)
        for start in range(0, len(draws), 250):
            ix = rng.integers(0, len(sizes), (250,len(sizes)))
            draws[start:start+250] = np.sum(sums[ix],axis=1) / np.sum(sizes[ix],axis=1)
        ci = np.percentile(draws, (2.5,97.5)).tolist()
    return {"n":int(sum(sizes)), "clusters":len(diffs), "delta":mean, "ci95":ci}


def audit_stats(rows, results):
    for zone, pairs in M.independent_pairs().items():
        groupings = results[zone] if zone == "en" else {None:results[zone]}
        subset = [r for r in rows if r["zone"] == zone]
        for track, groups in groupings.items():
            available = subset if track is None else [
                r | {"values": r["values"][track]} for r in subset if track in r["values"]
            ]
            for tag in {g for r in available for g in r["groups"]}:
                report = groups[tag]
                cases = [r for r in available if tag in r["groups"]]
                sums, h = defaultdict(list), defaultdict(list)
                for row in cases:
                    for method, values in row["values"].items():
                        for metric, value in values.items():
                            sums[method,metric].append(value)
                    for method, value in row["entropy"].items():
                        h[method].append(value)
                means = defaultdict(dict)
                for (method, metric), values in sums.items():
                    means[method].update(n=len(values), **{metric:math.fsum(values)/len(values)})
                intervals = {}
                for left,right in pairs:
                    shared = means.get(left,{}).keys() & means.get(right,{}).keys() - {"n"}
                    for metric in shared:
                        r = bootstrap(cases,left,right,metric)
                        if r is not None:
                            intervals[f"{left} - {right}/{metric}"] = r
                same(report, dict(n=len(cases),methods=dict(means),paired=intervals,
                     h_q10_median_q90={k:np.percentile(v,[10,50,90]).tolist() for k,v in h.items()}), zone+"/"+tag)


def audit(root, smoke, prepare_only=False):
    _, pids = M.chain(root, M.PHASES[:1] if prepare_only else M.PHASES)
    p = read(root/"protocol.json")
    check(p["experiment"] == "4B-60" and p["smoke"] == smoke, "run mode")
    data, labels, oracle, pool = audit_prepared(root,p)
    if prepare_only:
        print("PREPARE_AUDIT_OK", p["counts"], "violations=0 overflow=0")
        return
    audit_training(root,p,pool)
    notes = audit_write(root,data,oracle)
    n, count = audit_generation(root,p,notes,labels)
    stored = read(root/"case_scores.json")
    same(stored, M.cases(root), "case-level score replay")
    report = read(root/"result.json")
    same(report, dict(results=M.summary(root,stored), hot_cold=n, max_abs_h_note_diff=0.0,
                       judge_count=count, invalid=0, draws=10000), "score replay")
    audit_stats(stored, report["results"])
    print(f"AUDIT_OK smoke={smoke} PIDs={pids} hot/cold={n}/{n} max_abs_h_note_diff=0.0 "
          f"judgments={count} invalid=0 violations=0 overflow=0 draws=10000", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    M.arguments(parser)
    parser.add_argument("--prepare-only", action="store_true")
    a = parser.parse_args()
    audit(M.run_root(a), a.smoke, a.prepare_only)


if __name__ == "__main__":
    main()
