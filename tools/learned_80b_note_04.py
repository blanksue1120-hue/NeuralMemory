"""1.7B-04: short rolling notes with cached early exit and block refresh."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import random
import re
import sys

sys.dont_write_bytecode = True
import torch

import learned_80b_note_03 as B
import learned_80b_note_03b as U
import memkv_repro as R
import memkv_stream_behavior_02b as S


NOTE_SYSTEM_V4 = "极简中文便签更新器。不变回=，否则<=80B："
FORBIDDEN_PROMPT = U.FORBIDDEN_PROMPT
TURN = "note_lora_80b_v4_turn"
CHUNK = "note_lora_80b_v4_chunk4"
SHORT = "heuristic_80b_note_v4_short"
DONOR = "donor_note_80b_v4_turn"
HYBRID_TURN, HYBRID_CHUNK = "hybrid_v4_turn", "hybrid_v4_chunk4"
COLD = (TURN, CHUNK, SHORT, DONOR, B.ZERO, B.MEM, HYBRID_TURN, HYBRID_CHUNK)
CONTRASTS = ((TURN, CHUNK), (TURN, SHORT), (TURN, DONOR), (TURN, B.ZERO), (TURN, B.MEM),
             (CHUNK, B.MEM), (HYBRID_TURN, TURN), (HYBRID_CHUNK, CHUNK), (HYBRID_TURN, B.MEM),
             (HYBRID_CHUNK, B.MEM), (HYBRID_TURN, HYBRID_CHUNK), (B.TEXT, TURN), (B.TEXT, CHUNK),
             (B.TEXT, HYBRID_TURN), (B.TEXT, HYBRID_CHUNK))
SUITES, MIRRORED = U.SUITES, U.MIRRORED
ALLOC = dict(trust=3, habit=3, open_single=4, open_multi=2, open_compact=4)
DEFAULTS = U.DEFAULTS | dict(steps=1400, eval_batch_size=48, seed=17041)
GATES = U.GATES | dict(fast_decode_exact_match=1.)
BOOTSTRAP = U.BOOTSTRAP
V3_ROOT = R.ROOT / "runs/1.7B-03b-full-1200"
V3_SEAL = {"private/eval_extra.json": "44e104212e5050713bde291b052e9e91dcf21f2aee66200bb52eac6cbe7ff30d",
           "cold_input/queries_extra.json": "d689a46811538f868e4a62bdde639ca4dfe30f64b6d687c8cbce06ab18fbf6d2"}
V3_ADAPTER = {"cold_input/note_lora.safetensors": "2e6f769107b00a5e4ab5be7042b6f8de55b8cfd20af2490be417c25b5269aaf3"}
FILES = ("learned_80b_note_04.py", "audit_learned_80b_note_04.py", *U.FILES)
DEV_COMPACT_NAMES = ("艾遥", "滕敏", "钟沐", "施茵", "雷宇", "尹妍", "葛瑶", "华敬")
DEV_COMPACT_FORMS = (
    "{name}把{topic}这一项填成了{value}，说平日一直这样安排。",
    "前几回也照这么办，{name}在{topic}上还是采用{value}。",
    "把手里的记录接着往下写，{name}这回照例用{value}处理{topic}。",
    "{name}叫我把旧常规作废，此后{topic}固定按{value}安排。",
    "{name}说只有这回{topic}姑且改用{value}，其他时候仍按原来的来。",
)


def prompt(old, turns):
    if len(turns) == 1:
        return f"旧：{old}\n新：{turns[0]}"
    return f"旧：{old}\n新：\n" + "\n".join(f"{i + 1}.{turn}" for i, turn in enumerate(turns))


@lru_cache(maxsize=262144)
def official_size(text):
    return len(text.encode("utf-8")), len(U.official_tokenizer().encode(text, add_special_tokens=False))


def fits(text):
    b, t = official_size(text)
    return b <= 80 and t <= 24


def shortened_keys(state):
    by_person = defaultdict(set)
    for name, attr in state:
        by_person[name].add(attr)
    mapping = {}
    for name, keys in by_person.items():
        prefixes = Counter(key[:2] for key in keys)
        for key in keys:
            mapping[name, key] = key[:2] if prefixes[key[:2]] == 1 else key
    return mapping


def canonical_compact(state, tokenizer, last_touch=None, *, details=False):
    """Render whole fields; optionally report the stage and surviving original keys."""
    if last_touch is None:
        last_touch = {key: age for age, key in enumerate(state)}

    def valid(text):
        if tokenizer is U.official_tokenizer():
            return fits(text)
        return len(text.encode("utf-8")) <= 80 and len(tokenizer.encode(text, add_special_tokens=False)) <= 24

    def result(text, stage, keys):
        return (text, stage, tuple(keys)) if details else text

    plain = U.canonical(state)
    if valid(plain):
        return result(plain, "plain", state)
    aliases = shortened_keys(state)
    keys = list(state)

    def render():
        return U.canonical({(key[0], aliases[key]): state[key] for key in keys})

    note = render()
    if valid(note):
        return result(note, "short_keys", keys)
    oldest = sorted(keys, key=last_touch.__getitem__)
    for key in oldest:
        keys.remove(key)
        note = render()
        if valid(note):
            return result(note, "lru", keys)
    raise AssertionError("Empty state cannot exceed budget")


def observe(state, touched, event, step):
    key = (event["name"], event["attr"])
    previous = state.get(key)
    bucket = B.update(state, None, key, event["value"], event["kind"])
    if previous != state.get(key):
        touched[key] = step
    return bucket


def transition_windows(events):
    """Every window starts at a retained state. Facts evicted at earlier updates stay evicted."""
    state, touched, old = {}, {}, "无"
    tokenizer = U.official_tokenizer()
    for i in range(len(events)):
        work, recency = state.copy(), touched.copy()
        turns = []
        for j in range(i, min(i + 4, len(events))):
            event = events[j]
            bucket = observe(work, recency, event, j)
            turns.append(event["text"])
            note, stage, keys = ((old, "carry", tuple(state)) if work == state else
                                 canonical_compact(work, tokenizer, recency, details=True))
            target = "=" if old == note and old != "无" else note
            yield len(turns), bucket, stage, old, tuple(turns), target
            if j == i:
                state, touched, next_note = {key: work[key] for key in keys}, {key: recency[key] for key in keys}, note
        old = next_note


def trajectory_oracle(events, k):
    state, recency = {}, {}
    history = []
    note = "无"
    tokenizer = U.official_tokenizer()
    for start in range(0, len(events), k):
        before, previous_recency = state.copy(), recency.copy()
        for step, event in enumerate(events[start:start+k], start):
            observe(state, recency, event, step)
        if state == before:
            mode, keys, recency = "carry", tuple(state), previous_recency
        else:
            note, mode, keys = canonical_compact(state, tokenizer, recency, details=True)
        history.append((note, mode))
        state, recency = {key: state[key] for key in keys}, {key: recency[key] for key in keys}
    return history


def synthetic_event(name, topic, value, kind, i):
    template = S.FORMS["train"][kind][i % len(S.FORMS["train"][kind])]
    return U.event(name, topic, value, kind, template, name=name, topic=topic, value=value)


def compact_training(seed):
    rng = random.Random(seed + 404)
    topics = list(S.TOPICS)
    open_topics = U.OPEN_TRAIN_SCENARIOS
    rows = []
    for i in range(192):
        width = 4 + i % 3
        # The synthetic-only half guarantees 4–6 familiar keys. The other half mixes the two training sources.
        mixed = i % 2
        name = (U.OPEN_NAMES if mixed else S.POOLS["train"])[i % (len(U.OPEN_NAMES) if mixed else len(S.POOLS["train"]))]
        attrs = rng.sample(topics, width - mixed) + rng.sample(list(open_topics), mixed)
        rng.shuffle(attrs)
        choices = [rng.sample(S.TOPICS[attr].split() if isinstance(attr, str) else attr[1], 2) for attr in attrs]

        def make(j, kind, new=0):
            attr, vals = attrs[j], choices[j]
            if isinstance(attr, str):
                return synthetic_event(name, attr, vals[new], kind, i + j)
            selected = attr[1].index(vals[new])
            family = {"habit": "ordinary", "switch": "switch", "exception": "exception"}[kind]
            return U.open_turns(attr, name, [(family, 0)], selected)[0]

        rows.append([make(j, "habit") for j in range(width)] +
                    [make(width - 1, "habit"), make(width - 2, "exception", 1),
                     make(width - 1, "switch", 1), make(width - 1, "habit", 1),
                     make(0, "habit"), make(width - 2, "switch", 1),
                     make(width - 2, "habit", 1), make(width - 1, "exception"),
                     make(width - 2, "habit", 1), make(0, "exception", 1), make(width - 2, "habit", 1)])
    return rows


def training(c):
    data = U.training(c)
    reinforcement = (
        ("稿型", "质检复核过这批交件，{n}长期只收{v}，那个{a}的格式已经停用。"),
        ("底音", "我跟{n}核对了禁用清单，也确认背景里没有{a}，今后底音一律用{v}。"),
    )
    for i, (attr, form) in enumerate(reinforcement):
        scene = next(scene for scene in U.OPEN_TRAIN_SCENARIOS if scene[0] == attr)
        for side in (0, 1):
            name = U.OPEN_NAMES[2 * i + side]
            new, old = scene[1][side ^ 1], scene[1][side]
            first = U.open_turns(scene, name, [("implicit", 0)], side)
            first.append(U.event(name, attr, new, "switch", form, n=name, v=new, a=old))
            data["open_single"].append(first)
    return data | {"open_compact": compact_training(c["seed"])}


def compact_dev():
    rng = random.Random(17042)
    topics = ("通勤方式", "回复风格", "记录媒介", "餐食偏好")
    cases = []
    for name in DEV_COMPACT_NAMES:
        vals = [rng.sample(S.TOPICS[key].split(), 2) for key in topics]
        turns = [(j, 0, "habit", cycle) for cycle in range(3) for j in rng.sample(range(4), 4)]
        turns += [(0, 1, "switch", 3), (1, 1, "exception", 4)]
        events = [U.event(name, topics[j], vals[j][side], kind, DEV_COMPACT_FORMS[form], name=name,
                          topic=topics[j], value=vals[j][side]) for j, side, kind, form in turns]
        cases.append(dict(events=events, turns=[e["text"] for e in events],
                          questions=[S.query_for("habit", name, t) for t in topics],
                          gold=[pair[int(i == 0)] for i, pair in enumerate(vals)]))
    return cases


def split_data(c):
    a = S.material(dict(seed=1702, eval_pairs=c["eval_pairs"]))
    extra = B.extra_suites(a, c["eval_pairs"], 1702)
    extra[U.B4] = U.b4_material(c["tiny"])
    dev, a_dev, c_dev = U.heldout(U.DEV_CASES, U.DEV_NAMES), U.a_development(c), compact_dev()
    data = training(c)
    report, legacy = U.separation(data, dev, a_dev, a, extra)
    inventory = {
        "train_legacy": data["trust"] + data["habit"], "train_open": data["open_single"] + data["open_multi"],
        "dev_open": [ep["events"] for ep in dev], "dev_suite_a": [list(U.legacy_events(ep)) for ep in a_dev],
        "suite_a": [list(U.legacy_events(ep)) for ep in a], "b1_b2": legacy[B.B1] + legacy[B.B2],
        "b4": [ep["events"] for ep in extra[U.B4]], "c4_c6_b3": legacy[B.C4] + legacy[B.C6] + legacy[B.B3],
        "train_compact": data["open_compact"], "dev_compact": [ep["events"] for ep in c_dev],
    }
    late = {name: U.inventory(rows) for name, rows in inventory.items()}
    for label in ("train_compact", "dev_compact"):
        report["cardinalities"][label] = {key: len(x) for key, x in late[label].items()}
        for key, other in late.items():
            if key == label or (label, key) == ("dev_compact", "train_compact"):
                continue
            overlap = {k: len(v & other[k]) for k, v in late[label].items()}
            allowed = {"attr", "value"} if key in {"train_legacy", "dev_suite_a", "suite_a", "c4_c6_b3", "dev_compact"} else set()
            if label == "train_compact" and key in {"train_legacy", "train_open"}:
                allowed = set(overlap)  # This pool deliberately reuses training names, values, and utterances.
            if any(n and k not in allowed for k, n in overlap.items()):
                raise ValueError(f"Compact split leakage {label}/{key}: {overlap}")
            report["pairwise"][f"{label}/{key}"] = overlap
    return a, extra, dev, a_dev, c_dev, data, report, legacy


def pool_data(data, retain=False):
    pools, budget = {}, {}
    for task, episodes in data.items():
        pools[task] = {1: defaultdict(list), 2: defaultdict(list), 3: defaultdict(list), 4: defaultdict(list)}
        counters = {k: Counter() for k in range(1, 5)}
        for events in episodes:
            for k, bucket, stage, old, turns, target in transition_windows(events):
                b, t = official_size(target)
                if b > 80 or t > 24 or not fits(old) or "=" in old or (target != "=" and "=" in target):
                    raise ValueError(f"Over-budget training sample in {task}/{k}")
                if retain:
                    pools[task][k][bucket].append((old, turns, target))
                counters[k][b, t, stage, bucket, target == "="] += 1
        for k, results in counters.items():
            n = sum(results.values())
            if not n:
                raise ValueError(f"Empty training window bank {task}/{k}")
            stages, buckets, noop_buckets = Counter(), Counter(), Counter()
            for (_, _, stage, bucket, same), count in results.items():
                stages[stage] += count
                buckets[bucket] += count
                if same:
                    noop_buckets[bucket] += count
            budget[f"{task}/k{k}"] = dict(n=n, max_bytes=max(x[0] for x in results), max_tokens=max(x[1] for x in results),
                                          overflow=0, stages=dict(stages), buckets=dict(buckets), noop_buckets=dict(noop_buckets))
    cover = budget["open_compact/k1"]
    if (not {"short_keys", "lru"} <= set(cover["stages"]) or
            any(not {"steady-keep", "exception-ignore"} <= set(budget[f"open_compact/k{k}"]["noop_buckets"]) for k in range(1, 5))):
        raise ValueError("Compact training lacks key shortening, whole-field LRU, or stable no-op examples")
    return pools, budget


def evaluation_budgets(a, extra, dev, a_dev, c_dev, legacy):
    all_events = {B.A: [list(U.legacy_events(ep)) for ep in a],
                  "suite_a_dev": [list(U.legacy_events(ep)) for ep in a_dev],
                  "dev_open": [ep["events"] for ep in dev], "dev_compact": [ep["events"] for ep in c_dev],
                  U.B4: [ep["events"] for ep in extra[U.B4]]} | legacy
    report = {}
    for name, episodes in all_events.items():
        for k in (1, 4):
            notes = [item for row in episodes for item in trajectory_oracle(row, k)]
            sizes = [official_size(t) for t, _ in notes]
            overflow = sum(b > 80 or t > 24 for b, t in sizes)
            if overflow:
                raise ValueError(f"Over-budget oracle {name}/k{k}")
            if name == B.A and any(stage not in ("plain", "carry") for _, stage in notes):
                raise ValueError("Suite A must retain its two-attribute canonical format")
            report[f"{name}/k{k}"] = dict(n=len(notes), max_bytes=max(b for b, _ in sizes), max_tokens=max(t for _, t in sizes),
                                          overflow=overflow, stages=dict(Counter(stage for _, stage in notes)))
    return report


def source_seals(extra, exact):
    import hashlib

    b4 = extra[U.B4]
    contents = json.dumps(b4, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    seal = dict(legacy=U.legacy_hashes(extra), b4=hashlib.sha256(contents).hexdigest())
    if exact:
        R.verify(V3_ROOT, V3_SEAL)
        parent = R.read(V3_ROOT / "private/eval_extra.json")
        require_equal = all(parent[name] == extra[name] for name in parent)
        if not require_equal or seal["legacy"] != U.PREVIOUS:
            raise ValueError("Legacy or B4 eval bank no longer matches the sealed 03b data")
        # Both reserialized containers must match byte-for-byte after the phase writes them.
        seal["parent_files"] = V3_SEAL
    return seal


def prepare(root, args):
    c = {k: getattr(args, k) for k in DEFAULTS}
    c.update(dtype="float32" if c["tiny"] else "bfloat16", max_new_tokens=12, chunk_k=4)
    if (any(v <= 0 for k, v in c.items() if type(v) in (int, float) and k != "lora_dropout") or
            not 0 <= c["lora_dropout"] < 1 or c["train_pool"] < 36 or c["train_pool"] % 4 or c["batch_size"] < 5 or
            (c["lora_r"], c["lora_alpha"]) != (16, 32) or c["tiny"] and c["device"] != "cpu" or c["min_lr"] > c["lr"]):
        raise ValueError("Invalid 04 configuration; batch size >=5, training pool a multiple of four >=36")
    if any(word in NOTE_SYSTEM_V4 + prompt("", [""]) for word in FORBIDDEN_PROMPT):
        raise ValueError("Benchmark cue in short prompt")
    if U.official_tokenizer().encode("=", add_special_tokens=False) != [28]:
        raise ValueError("Official keep token must be exactly token 28")
    a, extra, dev, a_dev, c_dev, data, leakage, legacy = split_data(c)
    _, budget = pool_data(data)
    evaluation = evaluation_budgets(a, extra, dev, a_dev, c_dev, legacy)
    streams, queries, truth = S.seal(a)
    qs = B.public_queries(extra)
    exact = not c["tiny"] and c["eval_pairs"] == 24
    seals = source_seals(extra, exact)
    official = R.model_manifest(R.MODEL)
    root.mkdir(parents=True, exist_ok=False)
    (root / "private").mkdir()
    (root / "cold_input").mkdir()
    md = root / "fixture_model" if c["tiny"] else R.MODEL
    if c["tiny"]:
        U.fixture(md)
    p = dict(experiment="1.7B-04", config=c, train_seed=c["seed"], eval_seed=1702,
             model_dir=str(md), model_files=R.model_manifest(md) if c["tiny"] else official, official_model_files=official,
             model_manifest_sha256=R.digest(md / "SHA256SUMS.txt"), revision="tiny-fixture" if c["tiny"] else R.REVISION,
             scripts=R.hashes(R.ROOT, [R.ROOT / "tools" / f for f in FILES]),
             upstream=R.hashes(R.UPSTREAM, [R.UPSTREAM / f for f in ("memkv.py", "data.py", "train.py")]),
             suite_a_official=c["eval_pairs"] == 24, original_eval_seals=seals, official_eval_02_sha256=S.SEALED_EVAL_02,
             counts={B.A: [len(streams), len(queries)]} | {k: [len(v), len(qs[k])] for k, v in extra.items()},
             dev_counts=dict(suite_a=len(a_dev), dev_open=len(dev), dev_compact=len(c_dev)), separation=leakage,
             training_budget=budget, evaluation_budget=evaluation, budget=dict(bytes=80, tokens=24), keep_official_id=28,
             prompts=dict(writer_system=NOTE_SYSTEM_V4, reader_system=S.SYSTEM_PROMPT, single=prompt("{old}", ["{turn}"]),
                          block=prompt("{old}", ["{turn1}", "{turn2}"])), gates=GATES, bootstrap=BOOTSTRAP,
             allocation=allocation(c["batch_size"]), selection="Mean of A k1, A k4, dev_open k1, and dev_compact k4 accuracies; earliest tie.",
             speed_reference=dict(mode="tiny_simulated_long_prompt" if c["tiny"] else "pinned_03b_adapter",
                                  files={} if c["tiny"] else V3_ADAPTER),
             compaction="Preserve canonical when it fits; shorten unambiguous keys; evict whole least-recently-updated fields. "
                        "Unchanged values and one-off exceptions do not touch recency.")
    p["memkv"] = U.memory_protocol(root, c, p, args.memkv_run_dir)
    if not c["tiny"]:
        R.verify(V3_ROOT, V3_ADAPTER)
    items = {"protocol.json": p, "private/eval_streams.json": streams, "cold_input/queries.json": queries,
             "private/truth.json": truth, "private/eval_extra.json": extra, "cold_input/queries_extra.json": qs,
             "private/dev_open.json": dev, "private/suite_a_dev.json": a_dev, "private/dev_compact.json": c_dev}
    hashes = {k: R.emit(root / k, obj) for k, obj in items.items()}
    if c["tiny"]:
        hashes.update(p["memkv"]["hashes"])
    if p["suite_a_official"]:
        if any(hashes[k] != v for k, v in S.SEALED_EVAL_02.items()):
            raise ValueError("Suite A seal does not match")
        print("SEALED_EVAL_02_MATCH", flush=True)
    if exact:
        if any(hashes[k] != v for k, v in V3_SEAL.items()):
            raise ValueError("Full extra evaluation serialization does not match 03b")
        print("SEALED_LEGACY_03_MATCH; SEALED_B4_03B_MATCH", flush=True)
    R.emit(root / "inputs.json", hashes)
    print(f"ZERO_LEAKAGE_OK: {len(leakage['pairwise'])} comparisons; {p['counts']}; dev={p['dev_counts']}", flush=True)
    print(f"OFFICIAL_TOKENIZER_BUDGET_OK: {len(budget) + len(evaluation)} groups; {sum(d['n'] for d in budget.values())} windows; overflow=0", flush=True)


def stop_ids(model):
    eos = model.generation_config.eos_token_id
    return {eos} if isinstance(eos, int) else set(eos or ())


def keep_id(tok, c):
    ids = S.encode(tok, "=", c)
    if len(ids) != 1 or (not c["tiny"] and ids != [28]):
        raise ValueError(f"Unexpected keep token: {ids}")
    return ids[0]


def select_cache(cache, rows):
    if hasattr(cache, "batch_select_indices"):
        cache.batch_select_indices(rows)
        return cache
    if isinstance(cache, tuple):
        return tuple(tuple(tensor.index_select(0, rows.to(tensor.device)) for tensor in layer) for layer in cache)
    raise TypeError(f"Unsupported KV cache {type(cache).__name__}")


@torch.no_grad()
def greedy_ids(model, tok, prompts, c, *, forced=None, widths=None, cap=24):
    """Cached greedy decode with positions computed in the original left-padded coordinate system."""
    ids, mask = tok.pad([S.render_ids(tok, p, c, system=NOTE_SYSTEM_V4) for p in prompts], "left")
    pos = (mask.long().cumsum(dim=-1) - 1).masked_fill(mask == 0, 1)
    stop, keep = stop_ids(model), keep_id(tok, c)
    active = list(range(len(prompts)))
    traces = [[] for _ in active]
    cache = None
    for step in range(cap):
        if widths is not None:
            widths.append(len(active))
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache,
                    use_cache=True, logits_to_keep=1)
        tokens = out.logits[:, -1].argmax(dim=-1)
        if forced is not None:
            tokens = torch.tensor([forced[i][step] for i in active], device=ids.device)
        survivors = []
        for i, (row, token) in enumerate(zip(active, tokens.tolist(), strict=True)):
            traces[row].append(token)
            if token not in stop and (step != 0 or token != keep):
                survivors.append(i)
        if not survivors or step + 1 == cap:
            break
        cache = out.past_key_values
        if len(survivors) < len(active):
            selected = torch.tensor(survivors, device=ids.device)
            cache = select_cache(cache, selected)
            mask = mask.index_select(0, selected)
            tokens = tokens.index_select(0, selected)
            active = [active[i] for i in survivors]
        pos = mask.sum(dim=-1, keepdim=True).long()
        mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=-1)
        ids = tokens.unsqueeze(1)
    return traces


@lru_cache(maxsize=16384)
def decoded_size(text, tokenizer, tiny):
    ids = tokenizer.encode(" ".join(text) if tiny else text, add_special_tokens=False)
    b, t = official_size(text) if tiny else (len(text.encode("utf-8")), len(ids))
    return b, len(ids), t


def safe_note(tok, c, old, raw, ids, eos, noop, *, cap=24):
    if noop:
        return old | dict(clipped=False, cap_hit=False, partial_clip=False, noop_skip=True, gen_tokens=1)
    cap_hit = len(ids) == cap and ids[-1] not in eos
    fields = raw.split(";")
    # A field at the generation boundary has no evidence of completion until EOS or a semicolon.
    if cap_hit and fields[-1]:
        fields.pop()
    while fields:
        part = fields[-1].strip()
        if part and not part.endswith((":", "：")) and part.count("(") == part.count(")"):
            break
        fields.pop()
    fields = [f for f in fields if f.strip() and not f.rstrip().endswith((":", "：")) and f.count("(") == f.count(")")]
    while fields:
        text = ";".join(fields).strip()
        b, t, official = decoded_size(text, tok.tk, c["tiny"])
        if b <= 80 and max(t, official) <= 24:
            break
        fields.pop()
    if not fields:
        text, b, t = (old[k] for k in ("text", "bytes", "tokens"))
    changed = text != raw
    return dict(text=text, bytes=b, tokens=t, clipped=changed, cap_hit=cap_hit, partial_clip=changed and (bool(raw) or cap_hit),
                noop_skip=False, gen_tokens=len(ids))


def decoded(tok, tok_ids, c):
    text = tok.tk.decode(tok_ids, skip_special_tokens=True).strip()
    return text.replace(" ", "") if c["tiny"] else text


def initial_note(tok, c):
    return dict(text="无", bytes=3, tokens=len(S.encode(tok, "无", c)))


@torch.no_grad()
def fast_rollout(model, tok, streams, c, k=1):
    traces = []
    keep, eos = keep_id(tok, c), stop_ids(model)
    for _, batch in R.batches(streams, c["eval_batch_size"]):
        notes = [initial_note(tok, c) for _ in batch]
        rows = [[] for _ in batch]
        for start in range(0, max(map(len, batch)), k):
            active = [i for i, turns in enumerate(batch) if start < len(turns)]
            texts = [prompt(notes[i]["text"], batch[i][start:start+k]) for i in active]
            tokens = greedy_ids(model, tok, texts, c)
            for i, ids in zip(active, tokens, strict=True):
                noop = ids[0] == keep
                note = safe_note(tok, c, notes[i], "" if noop else decoded(tok, ids, c), ids, eos, noop)
                notes[i] = note
                rows[i].append(note | dict(input_turns=min(k, len(batch[i]) - start)))
        traces.extend(rows)
    return traces


def telemetry(traces):
    stats = B.note_stats(traces)
    flat = [note for rows in traces for note in rows]
    n = len(flat)
    return stats | dict(refreshes=n, source_turns=sum(row["input_turns"] for row in flat),
                        noop_skip_rate=sum(row["noop_skip"] for row in flat) / n,
                        mean_gen_tokens=sum(row["gen_tokens"] for row in flat) / n,
                        partial_clip_rate=sum(row["partial_clip"] for row in flat) / n)


def answer_batch(tok, rows, c):
    examples = [S.render_ids(tok, prompt(old, turns), c, target, system=NOTE_SYSTEM_V4) for old, turns, target in rows]
    ids, mask, labels = S.teacher_batch(tok, examples)
    return dict(input_ids=ids, attention_mask=mask, position_ids=S.right_positions(ids), use_cache=False), labels, min(len(p) for p, _ in examples) - 1


@torch.no_grad()
def decode_probe(model, tok, c, rows):
    from transformers import LogitsProcessor, LogitsProcessorList

    model.eval()
    prompts = [prompt(old, turns) for old, turns, _ in rows]
    eos, keep = stop_ids(model), keep_id(tok, c)

    def compare(actual, regular, old_notes):
        for ids, std, old in zip(actual, regular, old_notes, strict=True):
            noop = ids[0] == keep
            text = decoded(tok, ids, c)
            normal = safe_note(tok, c, old, std["text"], std["ids"], eos, std["text"] == "=")
            shrunk = safe_note(tok, c, old, text, ids, eos, noop)
            if shrunk["text"] != normal["text"] or noop != (std["text"] == "=") or not noop and ids != std["ids"]:
                return False
        return True

    def old_meta(text):
        b, n, _ = decoded_size(text, tok.tk, c["tiny"])
        return dict(text=text, bytes=b, tokens=n)

    actual = greedy_ids(model, tok, prompts, c)
    regular = S.generate(model, tok, prompts, c, cap=24, system=NOTE_SYSTEM_V4)
    mixed = compare(actual, regular, [old_meta(old) for old, _, _ in rows])
    # Controlled lanes prove the real cache's row removal even when the current writer never emits '='.
    ids, mask = tok.pad([S.render_ids(tok, p, c, system=NOTE_SYSTEM_V4) for p in prompts[:3]], "left")
    normal_id = S.encode(tok, "无", c)[0]
    end = min(eos)
    forced = ((keep, end, end), (normal_id, end, end), (normal_id, keep, end))

    class ForceRows(LogitsProcessor):
        def __call__(self, input_ids, scores):
            step = input_ids.shape[1] - ids.shape[1]
            scores.fill_(-torch.inf)
            scores[torch.arange(3, device=scores.device), [row[step] for row in forced]] = 0
            return scores

    cfg = R.GenerationConfig(do_sample=False, max_new_tokens=3, pad_token_id=tok.pad_id,
                             eos_token_id=model.generation_config.eos_token_id, bos_token_id=model.generation_config.bos_token_id)
    out = model.generate(input_ids=ids, attention_mask=mask, generation_config=cfg, use_model_defaults=False,
                         logits_processor=LogitsProcessorList([ForceRows()]))
    controls = []
    for seq in out[:, ids.shape[1]:].tolist():
        stop = next((i + 1 for i, t in enumerate(seq) if t in eos), len(seq))
        seq = seq[:stop]
        controls.append(dict(ids=seq, text=decoded(tok, seq, c)))
    widths = []
    forced_ids = greedy_ids(model, tok, prompts[:3], c, forced=forced, widths=widths, cap=3)
    same = compare(forced_ids, controls, [old_meta(old) for old, _, _ in rows[:3]])
    # Exercise the tuple layout independently from the current Qwen DynamicCache path.
    temp = torch.arange(12).reshape(3, 1, 4, 1)
    tuple_cache = select_cache(((temp, temp + 12),), torch.tensor([2, 0]))
    tuple_ok = torch.equal(tuple_cache[0][0], torch.stack((temp[2], temp[0]))) and torch.equal(tuple_cache[0][1], tuple_cache[0][0] + 12)
    return dict(fast_decode_exact_match=float(mixed and same and widths == [3, 2, 1] and tuple_ok),
                native_cases=len(rows), native_first_token_noops=sum(seq[0] == keep for seq in actual),
                target_noops=sum(target == "=" for _, _, target in rows), controlled_active_widths=widths,
                controlled_tuple_cache=bool(tuple_ok))


@torch.no_grad()
def writer_probe(model, tok, adapters, c, rows):
    model.eval()
    batch = answer_batch(tok, rows[:2], c)
    inputs, labels, first = batch
    keep = labels.shape[1] - first
    with B.naked_base(adapters):
        orig = model(**inputs, logits_to_keep=keep).logits
    diff = (orig - model(**inputs, logits_to_keep=keep).logits).abs().max().item()
    ce = (U.teacher_loss(model, batch) - U.teacher_loss(model, batch, full=True)).abs().max().item()
    return dict(no_lora_diff=diff, teacher_loss_full_logits_ce_max_abs=ce, **decode_probe(model, tok, c, rows))


def allocation(width):
    counts = dict.fromkeys(ALLOC, 1)
    for _ in range(width - len(counts)):
        task = max(counts, key=lambda k: width * ALLOC[k] - 16 * counts[k])
        counts[task] += 1
    return counts


def sample_descriptors(budget, quotas):
    """One quarter of each pool's draws are blocks, rotating k=2/3/4 and transition buckets."""
    order = {(task, k): sorted(budget[f"{task}/k{k}"]["buckets"]) for task in quotas for k in range(1, 5)}
    index, by_size = Counter(), Counter()
    while True:
        batch = []
        for task, n in quotas.items():
            for _ in range(n):
                t = index[task]
                index[task] += 1
                k = 2 + (t // 4) % 3 if t % 4 == 3 else 1
                labels = order[task, k]
                bucket = labels[by_size[task, k] % len(labels)]
                by_size[task, k] += 1
                batch.append((task, k, bucket))
        yield batch


def validation_inputs(root):
    legacy = U.validation_inputs(root)
    dev = R.read(root / "private/dev_compact.json")
    compact = ([ep["turns"] for ep in dev], B.public_queries({"dev": dev})["dev"],
               [g for ep in dev for g in ep["gold"]], [ep["events"] for ep in dev])
    return {"suite_a_k1": (1, legacy["suite_a"]), "suite_a_k4": (4, legacy["suite_a"]),
            "dev_open": (1, legacy["dev_open"]), "dev_compact": (4, compact)}


def evaluate_writer(model, tok, adapters, sets, c):
    model.eval()
    metrics = {}
    for key, (k, (streams, queries, gold, events)) in sets.items():
        notes = [row[-1]["text"] for row in fast_rollout(model, tok, streams, c, k)]
        with B.naked_base(adapters):
            out = B.answers(model, tok, queries, c, evidence=notes)
        oracle = [trajectory_oracle(row, k)[-1][0] for row in events]
        hits = sum(S.normalize(r["text"]) == target for r, target in zip(out, gold, strict=True))
        match = sum(left == right for left, right in zip(oracle, notes, strict=True))
        metrics[key] = dict(k=k, trajectories=len(streams), queries=len(queries), reader_hits=hits,
                            frozen_reader_accuracy=hits / len(queries), note_exact_matches=match, note_exact_match=match / len(notes))
    return metrics | {"selection_score": sum(x["frozen_reader_accuracy"] for x in metrics.values()) / 4}


def hot_ref(root, model, tok, adapters, c):
    width = c["eval_batch_size"]
    queries = R.read(root / "cold_input/queries.json")
    n = min(64, len(queries))
    queries = queries[:math.ceil(n / width) * width]
    streams = R.read(root / "private/eval_streams.json")
    limit = math.ceil((max(q["row"] for q in queries) + 1) / width) * width
    notes = [seq[-1]["text"] for seq in fast_rollout(model, tok, streams[:limit], c)]
    with B.naked_base(adapters):
        pred = B.answers(model, tok, queries, c, evidence=notes)
    return [dict(**r, note=notes[r["evidence_row"]]) for r in pred[:n]]


def train(root, p):
    c = p["config"]
    torch.manual_seed(c["seed"])
    rng = random.Random(c["seed"])
    model, tok, _ = R.load_model(p, False)
    before = R.frozen_digest(model)
    adapters = U.attach(model, c)
    tensors = B.lora_tensors(adapters)
    if {id(x) for x in model.parameters() if x.requires_grad} != {id(x) for x in tensors.values()}:
        raise ValueError("Unexpected trainable base tensors")
    optimizer = torch.optim.AdamW(list(tensors.values()), lr=c["lr"], weight_decay=c["weight_decay"])
    pools, budget = pool_data(training(c), retain=True)
    if budget != p["training_budget"]:
        raise ValueError("Training windows differ from the official-tokenized sealed inventory")
    rows = [pools["habit"][1]["first-mention"][0], pools["open_multi"][4]["steady-keep"][0],
            next(t for t in pools["open_compact"][1]["exception-ignore"] if t[2] == "=")]
    probe = writer_probe(model, tok, adapters, c, rows)
    if (probe["no_lora_diff"] != 0 or not 0 <= probe["teacher_loss_full_logits_ce_max_abs"] <= 1e-2
            or probe["fast_decode_exact_match"] != 1):
        raise ValueError(f"Writer probe failed: {probe}")
    cuda = tok.device.type == "cuda"

    def checkpointing(on):
        if cuda and on:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        if cuda and not on:
            model.gradient_checkpointing_disable()
            model.disable_input_require_grads()

    checkpointing(True)
    sets = validation_inputs(root)
    best, weights = None, None
    curve, counts = [], Counter()
    log = root / "train_log.jsonl"
    with log.open("x", encoding="utf-8") as handle:
        for step, descriptors in zip(range(1, c["steps"] + 1), sample_descriptors(budget, p["allocation"])):
            counts.update(f"{task}/k{k}/{bucket}" for task, k, bucket in descriptors)
            batch = [rng.choice(pools[task][k][bucket]) for task, k, bucket in descriptors]
            rng.shuffle(batch)
            lr = B.learning_rate(step, c)
            for group in optimizer.param_groups:
                group["lr"] = lr
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with R.timing(tok.device, runtime := {}):
                loss = 0.
                for _, mini in R.batches(batch, c["train_micro_batch_size"]):
                    mean = U.teacher_loss(model, answer_batch(tok, mini, c)).sum() / len(batch)
                    if not torch.isfinite(mean):
                        raise ValueError("Nonfinite training loss")
                    mean.backward()
                    loss += mean.item()
                grad = torch.nn.utils.clip_grad_norm_(list(tensors.values()), c["grad_clip"], error_if_nonfinite=True)
                optimizer.step()
            item = dict(step=step, loss=loss, lr=lr, grad_norm=grad.item(), runtime=runtime)
            if step % c["eval_every"] == 0 or step == c["steps"]:
                checkpointing(False)
                metrics = evaluate_writer(model, tok, adapters, sets, c)
                snapshot = {key: w.detach().to(device="cpu", copy=True).contiguous() for key, w in tensors.items()}
                v = item["validation"] = dict(step=step, lora_tensor_sha256=U.adapter_digest(snapshot), **metrics)
                curve.append(v)
                if best is None or v["selection_score"] > best["selection_score"]:
                    best, weights = v, snapshot
                if step < c["steps"]:
                    checkpointing(True)
                print(f"Step {step}: selection={v['selection_score']:.4f}, selected={best['step']}", flush=True)
            handle.write(json.dumps(item, allow_nan=False) + "\n")
            if "validation" in item or step % 10 == 0:
                handle.flush()
    with B.naked_base(adapters):
        after = R.frozen_digest(model)
    if before != after:
        raise ValueError("Training changed frozen weights")
    path = root / "cold_input/note_lora.safetensors"
    if path.exists():
        raise FileExistsError(path)
    R.save_file(weights, path)
    B.load_lora(adapters, path)
    selected_probe = decode_probe(model, tok, c, rows)
    if selected_probe["fast_decode_exact_match"] != 1.:
        raise ValueError(f"Selected adapter failed fast decode equivalence: {selected_probe}")
    hot = hot_ref(root, model, tok, adapters, c)
    R.emit(root / "hot_ref.json", hot)
    R.emit(root / "train_summary.json", dict(pid=os.getpid(), base_before=before, base_after=after, initial_probe=probe,
                                           selected_probe=selected_probe, curve=curve, samples=dict(counts), selected_step=best["step"],
                                           trainable_parameters=sum(t.numel() for t in tensors.values()),
                                           selected_lora_tensor_sha256=U.adapter_digest(weights), hot_queries=len(hot),
                                           sha256=R.hashes(root, [path, log, root / "hot_ref.json"])))
    print(f"Fast decode initial={probe['fast_decode_exact_match']} selected={selected_probe['fast_decode_exact_match']}; "
          f"no_lora={probe['no_lora_diff']}; CE={probe['teacher_loss_full_logits_ce_max_abs']}", flush=True)


def cold_banks(method):
    return SUITES if method in (TURN, CHUNK) else MIRRORED


def speed_benchmark(root, model, tok, adapters, streams, c):
    v4 = root / "cold_input/note_lora.safetensors"
    modes = {"v3_long_prompt_ref": None, "v4_turn_fast": 1, "v4_chunk4_fast": 4}
    measurements = {str(size): {} for size in (48, 1)}
    for label, k in modes.items():
        if k is None and not c["tiny"]:
            R.verify(V3_ROOT, V3_ADAPTER)
            B.load_lora(adapters, V3_ROOT / "cold_input/note_lora.safetensors")
        runner = U.rollout if k is None else lambda m, t, seq, cfg: fast_rollout(m, t, seq, cfg, k)
        for width, limit in ((48, 32), (1, 8)):
            cfg = c | {"eval_batch_size": width}
            rows = streams[:limit]
            runner(model, tok, [rows[0][:4]], cfg)
            with R.timing(tok.device, times := {}):
                trace = runner(model, tok, rows, cfg)
            turns = sum(map(len, rows))
            measurements[str(width)][label] = times | dict(streams=len(rows), turns=turns, refreshes=sum(map(len, trace)),
                                                           ms_per_turn=times["seconds"] * 1000 / turns)
        if k is None and not c["tiny"]:
            B.load_lora(adapters, v4)
    for row in measurements.values():
        baseline = row["v3_long_prompt_ref"]["ms_per_turn"]
        for cell in row.values():
            cell["speedup_vs_v3"] = baseline / cell["ms_per_turn"]
    example = streams[0][0]
    lens = {"v3_long_prompt_ref": len(S.render_ids(tok, U.note_prompt("无", example), c, system=U.NOTE_SYSTEM_V3)),
            "v4_turn_fast": len(S.render_ids(tok, prompt("无", [example]), c, system=NOTE_SYSTEM_V4)),
            "v4_chunk4_fast": len(S.render_ids(tok, prompt("无", streams[0][:4]), c, system=NOTE_SYSTEM_V4))}
    return dict(batches=measurements, first_prefill_tokens=lens,
                reference_mode="tiny_simulated_long_prompt" if c["tiny"] else "pinned_03b_adapter")


def cold_write(root, p):
    c = p["config"]
    src = [root / f for f in ("cold_input/note_lora.safetensors", "private/eval_streams.json", "private/eval_extra.json")]
    info = dict(pid=os.getpid(), methods={}, states={}, sha256={}, inputs=R.hashes(root, src))
    streams = B.read_streams(root)
    model, tok, _ = R.load_model(p, False)
    adapters = U.attach(model, c)
    B.load_lora(adapters, src[0])
    model.eval()
    info["speed_benchmark"] = speed_benchmark(root, model, tok, adapters, streams[B.A], c)
    print("Same-process speed benchmark complete", flush=True)
    (root / "note_traces").mkdir(exist_ok=False)
    for method, k in ((TURN, 1), (CHUNK, 4), (SHORT, 1)):
        info["methods"][method] = {}
        for bank in cold_banks(method):
            with R.timing(tok.device, runtime := {}):
                if method == SHORT:
                    with B.naked_base(adapters):
                        traces = fast_rollout(model, tok, streams[bank], c, k)
                else:
                    traces = fast_rollout(model, tok, streams[bank], c, k)
            for path, rows in ((B.note_file(root, method, bank), [seq[-1]["text"] for seq in traces]),
                               (B.trace_file(root, method, bank), traces)):
                info["sha256"][path.relative_to(root).as_posix()] = R.emit(path, rows)
            info["methods"][method][bank] = telemetry(traces) | dict(runtime=runtime)
        print(f"Cold wrote {method}", flush=True)
    del adapters, model, tok
    if torch.device(c["device"]).type == "cuda":
        torch.cuda.empty_cache()
    spec = p["memkv"]
    source = None if spec["mock"] else Path(spec["source"])
    if source:
        B.copy_new(source / "cold_input/adapter.safetensors", B.mem_adapter(root), B.PIN["cold_input/adapter.safetensors"])
    info["sha256"].update(R.hashes(root, [B.mem_adapter(root)]))
    model, tok, mm = B.use_memory(root, p)
    for bank in MIRRORED:
        path = B.state_file(root, bank)
        reuse = source is not None and bank == B.A and p["suite_a_official"]
        with R.timing(tok.device, runtime := {}):
            if reuse:
                B.copy_new(source / "cold_input/states_bf16.safetensors", path, B.PIN["cold_input/states_bf16.safetensors"])
            else:
                B.write_state(path, mm, tok, streams[bank], spec["config"])
        info["sha256"].update(R.hashes(root, [path]))
        info["states"][bank] = dict(file_bytes=path.stat().st_size, reused_02b=reuse, runtime=runtime)
    R.emit(root / "cold_write_runtime.json", info)


def cold_inputs(root):
    return ([B.note_file(root, method, bank) for method in (TURN, CHUNK, SHORT) for bank in cold_banks(method)] +
            [B.state_file(root, bank) for bank in MIRRORED] +
            [B.mem_adapter(root), root / "cold_input/queries.json", root / "cold_input/queries_extra.json"])


def guard(root, p, inputs):
    def norm(path):
        return os.path.normcase(os.path.abspath(path))

    reads = set(inputs) | {Path(p["model_dir"]) / file for file in p["model_files"]}
    writes = {B.output_file(root, method, bank) for method in COLD for bank in cold_banks(method)} | {root / "cold_read_runtime.json"}
    if any(path.resolve() != path for path in reads | writes):
        raise ValueError("Cold input or output crosses a filesystem link")
    readable, writable = ({norm(path) for path in paths} for paths in (reads, writes))
    prefix = norm(root) + os.sep

    def hook(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            target = norm(os.fsdecode(args[0]))
            if target.startswith(prefix):
                write = args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
                if target not in (writable if write else readable) or norm(os.path.realpath(target)) != target:
                    raise PermissionError(f"Forbidden cold reader path: {target}")

    sys.addaudithook(hook)
    paths = ["private/truth.json", "private/eval_streams.json", "private/eval_extra.json", "private/dev_open.json",
             "private/suite_a_dev.json", "private/dev_compact.json", "hot_ref.json", "cold_input/note_lora.safetensors",
             B.trace_file(root, TURN, B.A).relative_to(root).as_posix()]
    for name in paths:
        try:
            with (root / name).open("rb"):
                pass
        except PermissionError:
            continue
        raise RuntimeError(f"Cold guard failed to block {name}")
    return paths


def cold_read(root, p):
    c = p["config"]
    inputs = cold_inputs(root)
    blocked = guard(root, p, inputs)
    info = dict(pid=os.getpid(), private_open_blocked=True, guard_selftest=blocked, inputs=R.hashes(root, inputs), sha256={}, conditions={})
    queries = U.public(root, p)
    notes = {(method, bank): R.read(B.note_file(root, method, bank))
             for method in (TURN, CHUNK, SHORT) for bank in cold_banks(method)}
    if any(len(v) != p["counts"][bank][0] or any(not isinstance(t, str) for t in v) for (_, bank), v in notes.items()):
        raise ValueError("Invalid final-note bank")
    (root / "cold_outputs").mkdir(exist_ok=False)
    model, tok, _ = R.load_model(p, False)
    info["unmodified_reader_sha256"] = R.frozen_digest(model)

    def evaluate(method, bank, evidence, mm=None, handle=None):
        rows = [q["row"] ^ 1 for q in queries[bank]] if method == DONOR else None
        with R.timing(tok.device, runtime := {}):
            pred = B.answers(model, tok, queries[bank], c, evidence=evidence, rows=rows, mm=mm, handle=handle)
        path = B.output_file(root, method, bank)
        info["sha256"][path.relative_to(root).as_posix()] = R.emit(path, pred)
        info["conditions"].setdefault(method, {})[bank] = runtime

    for method in (TURN, CHUNK, SHORT, DONOR, B.ZERO):
        for bank in cold_banks(method):
            evidence = None if method == B.ZERO else notes[TURN if method == DONOR else method, bank]
            evaluate(method, bank, evidence)
    del model, tok
    if torch.device(c["device"]).type == "cuda":
        torch.cuda.empty_cache()
    model, tok, mm = B.use_memory(root, p)
    info["memkv_reader_base_sha256"] = R.frozen_digest(model)
    for method, note_method in ((B.MEM, None), (HYBRID_TURN, TURN), (HYBRID_CHUNK, CHUNK)):
        for bank in MIRRORED:
            with R.safe_open(B.state_file(root, bank), framework="pt") as handle:
                evaluate(method, bank, notes[note_method, bank] if note_method else None, mm, handle)
    R.emit(root / "cold_read_runtime.json", info)
    print(f"Cold read complete: {len(info['sha256'])} banks; private-open blocked", flush=True)


def case_scores(root):
    cases = B.case_metadata(root)
    for bank, rows in cases.items():
        methods = (TURN, CHUNK) if bank == B.B3 else (*COLD, B.TEXT)
        output = {method: R.read(B.output_file(root, method, bank)) for method in methods}
        if any(len(pred) != len(rows) for pred in output.values()):
            raise ValueError(f"Missing answers in {bank}")
        for i, row in enumerate(rows):
            if any(pred[i]["qid"] != i for pred in output.values()):
                raise ValueError(f"Incorrect answer order in {bank}/{i}")
            answer = {key: S.normalize(pred[i]["text"]) for key, pred in output.items()}
            row["conditions"] = {k: dict(answer=v, exact=v == row["gold"], donor_exact=v == row["donor_gold"])
                                 for k, v in answer.items()}
    return cases


def statistics(cases, p):
    np = R.np
    results = {}
    labels = (*COLD, B.TEXT, "donor_adoption")
    for bank, rows in cases.items():
        groups = defaultdict(list)
        for row in rows:
            for key in B.group_keys(bank, row):
                groups[key].append(row)
        results[bank] = {}
        for key, group in groups.items():
            n = len(group)
            if bank == B.B3:
                matches = {}
                for method in (TURN, CHUNK):
                    hits, old, new = [sum(r["conditions"][method]["answer"] == r[field] for r in group) for field in ("gold", "old", "new")]
                    matches[method] = dict(n=n, hits=hits, accuracy=hits/n, pred_old=old, pred_new=new,
                                           pred_old_rate=old/n, pred_new_rate=new/n)
                results[bank][key] = dict(metrics=matches)
                continue
            blocks = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
            for row in group:
                stratum = (row["task"], row["split"], row["parent_shape"]) if bank == B.A else (row["shape"],)
                blocks[stratum][row["row"] // 2][row["role"]].append(row)
            rng = np.random.default_rng(p["bootstrap"]["seed"])
            total = np.zeros((len(labels), 2), dtype=np.int64)
            bootstrap = np.zeros((p["bootstrap"]["draws"], len(labels), 2), dtype=np.int64)
            for _, clusters in sorted(blocks.items()):
                vectors = []
                for _, pairs in sorted(clusters.items()):
                    if any(len(pair) != 2 or pair[0]["row"] ^ 1 != pair[1]["row"] for pair in pairs.values()):
                        raise ValueError("Missing paired mirror")
                    tally = []
                    for label in labels:
                        m, f = (DONOR, "donor_exact") if label == "donor_adoption" else (label, "exact")
                        pair_hits = [sum(row["conditions"][m][f] for row in pair) for pair in pairs.values()]
                        tally.append((sum(pair_hits), pair_hits.count(2)))
                    vectors.append(tally)
                vectors = np.asarray(vectors, dtype=np.int32)
                total += vectors.sum(axis=0)
                draws = rng.integers(len(vectors), size=(len(bootstrap), len(vectors)), dtype=np.int32)
                bootstrap += vectors[draws].sum(axis=1)
            den = np.array((n, n // 2))
            metrics = {method: dict(hits=int(x), n=n, mirror_both=int(y), mirror_n=n//2, accuracy=int(x)/n,
                                    mirror_accuracy=int(y)/(n//2)) for method, (x, y) in zip(labels, total)}
            contrasts = {}
            for l, r in CONTRASTS:
                i, j = labels.index(l), labels.index(r)
                points = (total[i] - total[j]) / den
                bounds = np.sort((bootstrap[:, i] - bootstrap[:, j]) / den, axis=0)
                ranks = [int((len(bounds) - 1) * q) for q in (.025, .975)]
                contrasts[f"{l}_vs_{r}"] = {label: dict(delta=float(points[a]), ci=bounds[ranks, a].tolist())
                                            for a, label in enumerate(("accuracy", "mirror_accuracy"))}
            results[bank][key] = dict(metrics=metrics, comparisons=contrasts, mirror_clusters=sum(len(a) for a in blocks.values()))
    return results


def score(root, p):
    cases = case_scores(root)
    hot = R.read(root / "hot_ref.json")
    cold = R.read(B.output_file(root, TURN, B.A))
    final = R.read(B.note_file(root, TURN, B.A))
    n = min(64, len(cold))
    if len(hot) != n or any({k: v for k, v in h.items() if k != "note"} != cold[i] or
                            h["note"] != final[cold[i]["evidence_row"]] for i, h in enumerate(hot)):
        raise ValueError("Hot/cold output or retained note mismatch")
    case_hash = R.emit(root / "case_scores.json", cases)
    phases = ("train_summary", "cold_write_runtime", "cold_read_runtime", "reference_runtime")
    reference = R.read(root / "reference_runtime.json")
    result = dict(experiment=p["experiment"], hot_cold=dict(exact_ids=n, exact_notes=n, queries=n),
                  groups=statistics(cases, p), open_domain_sanity=reference["open_domain_sanity"],
                  oracle_capacity=B.capacity(root, p), case_scores_sha256=case_hash,
                  phases={key: R.digest(root / f"{key}.json") for key in phases})
    R.emit(root / "result.json", result)
    print(f"Score complete: {n}/{n} hot/cold exact", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="phase", required=True)
    phases = {"train": train, "cold-write": cold_write, "cold-read": cold_read, "reference": U.reference, "score": score}
    for name in ("prepare", *phases):
        cli = subs.add_parser(name)
        cli.add_argument("--run-dir", type=Path, required=True)
        if name == "prepare":
            for key, default in DEFAULTS.items():
                options = {"action": "store_true"} if isinstance(default, bool) else {"type": type(default)}
                cli.add_argument("--" + key.replace("_", "-"), default=default, **options)
            cli.add_argument("--memkv-run-dir", type=Path)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    R.libraries()
    if args.phase == "prepare":
        prepare(root, args)
    else:
        p = R.read(root / "protocol.json")
        if p["experiment"] != "1.7B-04":
            raise ValueError("Wrong run protocol")
        R.verify(R.ROOT, p["scripts"])
        R.verify(R.UPSTREAM, p["upstream"])
        if args.phase != "cold-read":
            R.verify(root, R.read(root / "inputs.json"))
        phases[args.phase](root, p)


if __name__ == "__main__":
    main()
