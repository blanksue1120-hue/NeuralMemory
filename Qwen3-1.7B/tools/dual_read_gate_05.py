"""1.7B-05b: calibrated dual-track read gates and a zero-refit writer transfer."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
import re
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AttentionInterface
from transformers.masking_utils import AttentionMaskInterface, ALL_MASK_ATTENTION_FUNCTIONS

import learned_80b_note_03 as B
import learned_80b_note_03b as U
import learned_80b_note_04 as V
import memkv_repro as R
import memkv_stream_behavior_02b as S


BANKS = tuple(V.MIRRORED)
OPEN_BANKS = (B.B1, B.B2, U.B4)
ABSTAIN_VARIANTS = ("paired_available", "both_erased", "open_retained_state")
EXPERIMENT = "1.7B-05b"
ARCHIVED_RUN = R.ROOT / "runs/1.7B-05-full"
CASCADE = "gate_zs_ent_cascade"
ROUTES = ("gate_zs_yn", "gate_zs_yn0", "gate_zs_entropy", "gate_zs_ent_diff", CASCADE,
          "gate_hidden_only", "gate_router_2way", "gate_router_3way")
TRACKS = ("note_only", "memkv_only", "hybrid_naive")
OTHER = ("donor_note", "memory_zero", "base_in_context", "gate_continuous_scale")
METHODS = TRACKS + OTHER + ROUTES + ("oracle_union",)
CONTRASTS = tuple((m, base) for m in (*ROUTES, OTHER[-1]) for base in TRACKS) + (
    (CASCADE, "gate_zs_entropy"), (CASCADE, "gate_router_2way"),
    ("gate_router_2way", "gate_hidden_only"), ("gate_router_3way", "gate_router_2way"),
    ("gate_continuous_scale", "gate_router_3way"), ("gate_continuous_scale", "gate_router_2way"),
    ("oracle_union", "hybrid_naive"), ("note_only", "donor_note"), ("note_only", "memory_zero"),
    ("base_in_context", "gate_router_3way"))
DEFAULTS = dict(seed=17051, device="cuda", tiny=False, eval_pairs=3, train_size=1400, batch_size=16,
                volume_batch=4, router_epochs=16, volume_epochs=3, probe_pairs=16, max_new_tokens=12)
SEAL_FILES = S.SEALED_EVAL_02 | V.V3_SEAL
SOURCE_PINS = {
    "primary": ("1.7B-04-full-1400", "88c0f353be8b25b9fe3f3ae5e06ad89e2c8daf83a944a993ee98640cd0c1e4e2",
                "03472d830a03dea95bb1b55b6709685683966f9eb31d59a5afc8dbd5f131dd2e",
                "57b1335dc3bbbe60a0df767c26957ca777b4c64fcf2104b0720dc101f7bae159"),
    "transfer": ("1.7B-03b-full-1200", "22c71ef4c7b2f24810b987b6f3cb07b06f15c70366929ce057b3199e025895c7",
                 "b75d90bc275bf9d65d478c829aea2a5d3cc6464208f01fb751946a85e65522fc",
                 "20100df4595c49d3e1c994c26470fc5550471cd5d86c015630bd9dfcfd21f9d7"),
    "memkv": ("1.7B-02b-full-1600", "bc8e0c90555f88268993c5f8c09fce9ce587053d8e181342a997c39c7054aa90",
              "8f843660658aa97826f9cb7d441e7f2c053d6df0eea76bb6159b11c5e382e6d5", None),
}
FROZEN_OFFICIAL = "2ea83f8cdec311329997b01be3e92ef4c6d6e1e67c7173f72da63b9cb2425dc7"
PUBLIC = ("cold_input/queries.json", "cold_input/queries_extra.json")
PRIVATE_EVAL = ("private/eval_streams.json", "private/eval_extra.json", "private/truth.json")
OUTPUTS = {"primary": "cold_primary.json", "transfer": "cold_transfer_03b.json"}
BOOTSTRAP = dict(draws=10000, seed=170510)
TAU = ("tau_zs", "tau_H", "tau_ent_diff", "tau_hidden", "tau_router", "tau_hyb")
SELF_CHECK = "便签能直接确定提问所需的那条信息吗？只回答「有」或「无」。"
ATTENTION_NAME = "memkv_gate_05"
DEV_FORMS = {
    "accurate": "档案员把{item}的原始凭据拿出来，认定{name}说的属实。",
    "wrong": "档案员翻查{item}的原始凭据，认定{name}传的话偏离事实。",
    "habit": "按手头的个人登记册，{name}这回在{topic}上用了{value}。",
    "switch": "给{name}的长期登记改一项：关于{topic}从如今起认准{value}。",
    "exception": "给{name}的本次{topic}单独登记成{value}，有效范围仅限眼下。",
}
DEV_COMPACT_FORMS = {
    "habit": "值班簿记下{name}平常在{topic}这栏采用{value}。",
    "switch": "请把值班簿中{name}的{topic}固定安排登记成{value}，以后都照此办理。",
    "exception": "值班簿另附一笔：{name}本次{topic}暂作{value}，常设安排继续有效。",
}
DEV_DISTRACTOR = "另外提一件：{name}在{topic}这件事上通常选{value}。"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def script_hashes():
    paths = [Path(__file__), Path(__file__).with_name("audit_dual_read_gate_05.py"),
             Path(V.__file__), Path(U.__file__), Path(B.__file__), Path(R.__file__), Path(S.__file__),
             Path(R.M.__file__)]
    return R.hashes(R.ROOT, paths)


def source_paths(label):
    return R.ROOT / "runs" / SOURCE_PINS[label][0]


def verify_sources():
    """The producing manifests themselves have hard-coded digests, independent of this run."""
    found = {}
    for label, (_, inputs, write, ref) in SOURCE_PINS.items():
        src = source_paths(label)
        pins = {"inputs.json": inputs, "cold_write_runtime.json": write}
        if ref:
            pins["reference_runtime.json"] = ref
        R.verify(src, pins)
        parent = R.read(src / "inputs.json")
        writes = R.read(src / "cold_write_runtime.json")["sha256"]
        if ref:
            extra_pins = SEAL_FILES
            note_method = V.TURN if label == "primary" else U.LORA
            names = [B.note_file(src, note_method, a) for a in BANKS]
            names += [B.mem_adapter(src), *(B.state_file(src, a) for a in BANKS)]
            files = {n.relative_to(src).as_posix(): writes[n.relative_to(src).as_posix()] for n in names}
            require(files["cold_input/memkv_adapter.safetensors"] == B.PIN["cold_input/adapter.safetensors"]
                    and files["cold_input/memkv_bf16_suite_a.safetensors"] == B.PIN["cold_input/states_bf16.safetensors"],
                    f"{label}: 02b input binding differs")
            protocol = R.read(src / "protocol.json")
            require(protocol["suite_a_official"] and protocol["model_files"] and
                    protocol["memkv"]["hashes"] == B.PIN and protocol["revision"] == R.REVISION, "Producer protocol mismatch")
            refs = R.read(src / "reference_runtime.json")
            require(refs["unmodified_reader_sha256"] == FROZEN_OFFICIAL, "Base reference fingerprint mismatch")
            files |= refs["sha256"]
            extra = R.read(src / "private/eval_extra.json")
            seal = V.source_seals(extra, False)
            require(seal["legacy"] == U.PREVIOUS, "Legacy 03 normalized seal mismatch")
        else:
            extra_pins, files = S.SEALED_EVAL_02, B.PIN
            require(writes["cold_input/states_bf16.safetensors"] == files["cold_input/states_bf16.safetensors"],
                    "02b state producer mismatch")
        require(all(parent[k] == v for k, v in extra_pins.items()), "Parent input seal mismatch")
        found[label] = pins | {"protocol.json": parent["protocol.json"]} | extra_pins | files
        R.verify(src, found[label])
    for bank in BANKS:
        path = B.state_file(source_paths("primary"), bank).relative_to(source_paths("primary")).as_posix()
        require(found["primary"][path] == found["transfer"][path], f"{bank}: transfer must share states")
    return found


def standard_question(kind, attr):
    return kind in ("habit", "trust") or kind == "open_compact" and attr in S.TOPICS


def question(key, split, kind):
    name, attr = key
    if standard_question(kind, attr):
        return S.query_for("trust" if attr == "反馈" else "habit", name, attr)
    forms = (f"我替{name}张罗{attr}，照平时该弄哪样？直接说那个就行。",
             f"帮我回忆下，{name}一贯的{attr}是哪种？说那个就好。")
    return forms[split == "dev"]


def legacy_dev(c):
    for ep in U.a_development(dict(curve_pairs=2)):
        source = list(U.legacy_events(ep))
        events = [U.event(e["name"], e["attr"], e["value"], e["kind"], DEV_FORMS[e["kind"]],
                          name=e["name"], topic=e["attr"], value=e["value"], item=S.ITEMS[i])
                  for i, e in enumerate(source)]
        yield ep["task"], events


def compact_dev():
    rng = random.Random(170520)
    for i, name in enumerate(V.DEV_COMPACT_NAMES):
        count = 4 + i % 3
        topics = rng.sample(list(S.TOPICS), count)
        choices = [rng.sample(S.TOPICS[t].split(), 2) for t in topics]
        schedule = [(j, 0, "habit") for _ in range(3) for j in rng.sample(range(count), count)]
        schedule += [(0, 1, "switch"), (1, 1, "exception")]
        yield [U.event(name, topics[j], choices[j][side], kind, DEV_COMPACT_FORMS[kind],
                       name=name, topic=topics[j], value=choices[j][side]) for j, side, kind in schedule]


def canonical_state(events):
    """Ground targets and coverage in event metadata, never in lexical matches on model inputs."""
    full, retained, recent = {}, {}, {}
    tokenizer = U.official_tokenizer()
    for i, event in enumerate(events):
        key = (event["name"], event["attr"])
        B.update(full, None, key, event["value"], event["kind"])
        before = retained.copy()
        V.observe(retained, recent, event, i)
        if retained != before:
            _, _, keys = V.canonical_compact(retained, tokenizer, recent, details=True)
            retained, recent = {k: retained[k] for k in keys}, {k: recent[k] for k in keys}
    note = V.trajectory_oracle(events, k=1)[-1][0]
    return note, full, retained


def sample(events, split, kind, key, note_events, bucket, cached=None):
    note, full, _ = cached or canonical_state(events)
    if note_events == events:
        _, _, stored = cached or canonical_state(events)
    elif note_events:
        note, _, stored = canonical_state(note_events)
    else:
        note, stored = "无", {}
    value = full[key][0]
    if key[1] == "反馈":
        value = {"准确": "采信", "不实": "核实"}[value]
    label = key in stored
    require(not label or stored[key][0] == full[key][0], "A retained key carries an outdated default")
    return dict(events=events, note_events=note_events, note=note, key=list(key), gold=value, label=int(label),
                question=question(key, split, kind), bucket=bucket, task=kind)


def candidates(generators, split):
    buckets = defaultdict(list)
    for kind, episodes in generators.items():
        for events in episodes:
            state = canonical_state(events)
            _, full, retained = state
            for key in full:
                if key in retained:
                    buckets[kind + "_hit"].append(sample(events, split, kind, key, events, kind + "_hit", state))
                elif kind == "open_compact":
                    buckets["lru_miss"].append(sample(events, split, kind, key, events, "lru_miss", state))
                if kind != "open_compact":
                    others = [e for e in events if (e["name"], e["attr"]) != key]
                    if others:
                        label = {"habit": "cross_topic", "trust": "absent_source"}.get(kind, "cross_scene")
                        buckets[label].append(sample(events, split, kind, key, others, label, state))
                    buckets["empty"].append(sample(events, split, kind, key, [], "empty", state))
    return buckets


def distinct_cases(rows):
    return list({(row["note"], row["question"], tuple(e["text"] for e in row["events"])): row
                 for row in rows}.values())


def gate_sets(c):
    seed = c["seed"]
    rng = random.Random(seed)
    training = S.material(dict(seed=seed, train_pool=min(1800, max(180, c["train_size"]))), train=True)
    open_rows = U.open_training()
    training_sets = {task: [list(U.legacy_events(e)) for e in training if e["task"] == task] for task in ("habit", "trust")}
    pools = candidates(training_sets | open_rows | {"open_compact": V.compact_training(seed)}, "train")
    # One-object open streams also get a same-person, independently rendered distractor.
    for events in open_rows["open_single"]:
        key = (events[0]["name"], events[0]["attr"])
        peer = next(scene for scene in U.OPEN_TRAIN_SCENARIOS if scene[0] != key[1])
        other = U.open_turns(peer, key[0], (("implicit", 0), ("confirm", 0)), rng.randrange(2))
        pools["cross_scene"].append(sample(events, "train", "open_single", key, other, "cross_scene"))
    hits = ("habit_hit", "trust_hit", "open_single_hit", "open_multi_hit", "open_compact_hit")
    misses = ("lru_miss", "cross_topic", "cross_scene", "absent_source", "empty")
    train = []
    for i, label in enumerate(hits + misses):
        width = c["train_size"] // 10 + int(i % 5 < (c["train_size"] % 10) // 2)
        pool = distinct_cases(pools[label])
        if label == "lru_miss":
            # Test the memory on a known attribute while retaining real note evictions.
            pool = [r for r in pool if r["key"][1] in S.TOPICS]
            if len(pool) < width:
                extra = [stream for stream in V.compact_training(seed + 9635)
                         if all(e["name"] in S.POOLS["train"] and e["attr"] in S.TOPICS for e in stream)]
                pool = distinct_cases(pool + candidates({"open_compact": extra}, "train")["lru_miss"])
        if label == "empty":
            legacy = [r for r in pool if standard_question(r["task"], r["key"][1])]
            opened = [r for r in pool if not standard_question(r["task"], r["key"][1])]
            train += rng.sample(legacy, width // 2) + rng.sample(opened, width - width // 2)
            continue
        require(len(pool) >= width, f"Insufficient distinct {label}: {len(pool)} < {width}")
        train.extend(rng.sample(pool, width))
    rng.shuffle(train)

    dev_legacy = defaultdict(list)
    for kind, events in legacy_dev(c):
        dev_legacy[kind].append(events)
    dev_pools = candidates(dev_legacy | {"open_compact": list(compact_dev())}, "dev")
    dev = []
    for kind, miss_pool in (("habit", "cross_topic"), ("trust", "absent_source")):
        pos = dev_pools[kind + "_hit"]
        by_key = {(id(row["events"]), tuple(row["key"])): row for row in dev_pools[miss_pool]}
        dev += pos + [sample(row["events"], "dev", kind, tuple(row["key"]), [], "empty") if i % 6 == 0
                      else by_key[id(row["events"]), tuple(row["key"])] for i, row in enumerate(pos)]
    open_dev = U.heldout(U.DEV_CASES, U.DEV_NAMES)
    for i, ep in enumerate(open_dev):
        events = ep["events"]
        key = (events[0]["name"], events[0]["attr"])
        peer = next(x for x in open_dev if x["events"][0]["attr"] != key[1])
        field, value = peer["events"][0]["attr"], peer["gold"][0]
        other = [U.event(key[0], field, value, "old", DEV_DISTRACTOR, name=key[0], topic=field, value=value)] if i % 2 else []
        positive = sample(events, "dev", "open_single", key, events, "open_single_hit")
        require(positive["gold"] == ep["gold"][0], "Open development answer differs from canonical history")
        dev.append(positive | {"question": ep["questions"][0]})
        dev.append(sample(events, "dev", "open_single", key, other, "cross_scene" if other else "empty") |
                   {"question": ep["questions"][0]})
    compact_hit, compact_miss = (dev_pools[k] for k in ("open_compact_hit", "lru_miss"))
    require(compact_hit and compact_miss, "Compact dev needs actual retained and evicted keys")
    n = min(len(compact_hit), len(compact_miss))
    dev += rng.sample(compact_hit, n) + rng.sample(compact_miss, n)
    rng.shuffle(dev)
    return {split: [row | {"qid": i} for i, row in enumerate(rows)]
            for split, rows in (("train", train), ("dev", dev))}


def inventory(gates, eval_events, queries):
    def canon(value):
        return re.sub(r"\s+", "", value)

    def record(streams, texts):
        report = U.inventory(streams)
        return report | {"question": set(map(canon, texts)),
                         "trajectory": {tuple(canon(e["text"]) for e in s) for s in streams if s}}

    groups = {k: record([r[field] for r in rows for field in ("events", "note_events")], [r["question"] for r in rows])
              for k, rows in gates.items()}
    groups |= {bank: record(streams, [q["question"] for q in queries[bank]]) for bank, streams in eval_events.items()}
    overlaps = {}
    for a, b in combinations(groups, 2):
        counts = {key: len(groups[a][key] & groups[b][key]) for key in groups[a]}
        if a in gates or b in gates:
            require(not any(counts[k] for k in ("name", "surface", "template", "question", "trajectory")),
                    f"Leakage {a}/{b}: {counts}")
            overlaps[f"{a}/{b}"] = counts
    return dict(pairwise=overlaps, sizes={n: {k: len(v) for k, v in x.items()} for n, x in groups.items()},
                shared_vocabulary="Old task attributes, choices and binary outcomes are task labels, not held-out cases.")


def public_data(path):
    all_queries = {B.A: R.read(path / PUBLIC[0])} | R.read(path / PUBLIC[1])
    queries = {bank: all_queries[bank] for bank in BANKS}
    for bank, rows in queries.items():
        require(all(set(q) == {"qid", "row", "question"} and q["qid"] == i and isinstance(q["question"], str)
                    for i, q in enumerate(rows)), f"Nonpublic fields in {bank}")
    return queries


def eval_inventory(path, queries):
    truth = R.read(path / "private/truth.json")
    turns = R.read(path / "private/eval_streams.json")
    a = [list(U.legacy_events(ep | {"turns": seq})) for ep, seq in zip(truth["trajectories"], turns, strict=True)]
    extra = R.read(path / "private/eval_extra.json")
    return {B.A: a} | {bank: ([row["events"] for row in extra[bank]] if bank == U.B4 else
                              U.legacy_extra(bank, extra[bank])) for bank in queries if bank != B.A}


def probe_plan(queries, metadata, events, limit):
    plan = {}
    for bank, rows in queries.items():
        clusters = defaultdict(list)
        for q, row in zip(rows, metadata[bank], strict=True):
            clusters[q["row"] // 2].append((q, row["role"]))
        grouped = defaultdict(list)
        for pair, items in sorted(clusters.items()):
            first = metadata[bank][items[0][0]["qid"]]
            grouped[strata(bank, first)].append(pair)
        selected = [pairs[i] for i in range(max(map(len, grouped.values()))) for _, pairs in sorted(grouped.items())
                    if i < len(pairs)][:limit]
        probes = []
        for pair in sorted(selected):
            for q, role in clusters[pair]:
                seq = events[bank][q["row"]]
                name = next((e["name"] for e in seq if e["name"] in q["question"]), seq[0]["name"])
                # Synthetic attribute is outside every held-out task and contains no answer.
                probes.append({"qid": q["qid"], "role": role, "distractor": "无" if pair % 2 else f"{name} 值班牌:灰色"})
        plan[bank] = probes
    return plan


def gate_counts(sets):
    counts = {}
    for split, rows in sets.items():
        lru = [r for r in rows if r["bucket"] == "lru_miss"]
        empty = [r for r in rows if r["bucket"] == "empty"]
        empty_standard = sum(standard_question(r["task"], r["key"][1]) for r in empty)
        counts[split] = dict(n=len(rows), hit=sum(r["label"] for r in rows), miss=sum(not r["label"] for r in rows),
                             buckets=dict(Counter(r["bucket"] for r in rows)),
                             lru_miss=dict(n=len(lru), standard=sum(r["key"][1] in S.TOPICS for r in lru)),
                             empty=dict(standard=empty_standard, open=len(empty)-empty_standard))
    return counts


def path_for(root, p, kind):
    return root if p["config"]["tiny"] else source_paths(kind)


def note_path(root, p, kind, bank):
    method = V.TURN if kind == "primary" else U.LORA
    return B.note_file(path_for(root, p, kind), method, bank)


def prepare(root, args):
    c = {key: getattr(args, key) for key in DEFAULTS}
    c["max_new_tokens"] = min(3, c["max_new_tokens"]) if c["tiny"] else c["max_new_tokens"]
    require(c["train_size"] >= 20 and c["train_size"] % 2 == 0 and
            all(c[k] > 0 for k in ("batch_size", "volume_batch", "router_epochs", "volume_epochs", "eval_pairs",
                                    "max_new_tokens", "probe_pairs")), "Invalid sample or training sizes")
    require(not c["tiny"] or c["device"] == "cpu", "Tiny fixture uses CPU")
    require(c["tiny"] or c["device"] == "cuda", "Official frozen BF16 configuration uses CUDA")
    c |= dict(dtype="bfloat16", eval_batch_size=c["batch_size"])
    root.mkdir(parents=True, exist_ok=False)
    for dir_name in ("private", "cold_input"):
        (root / dir_name).mkdir()
    official = R.ROOT / "model"
    model_dir = root / "tiny_model" if c["tiny"] else official
    sources = {} if c["tiny"] else verify_sources()
    if c["tiny"]:
        U.fixture(model_dir)
        a = S.material(dict(seed=1702, eval_pairs=c["eval_pairs"]))
        streams, queries, truth = S.seal(a)
        extra = B.extra_suites(a, c["eval_pairs"], 1702)
        extra[U.B4] = U.b4_material(True)
        for name, obj in zip((*PRIVATE_EVAL, *PUBLIC), (streams, extra, truth, queries, B.public_queries(extra)), strict=True):
            R.emit(root / name, obj)
    src = root if c["tiny"] else source_paths("primary")
    q = public_data(src)
    require(len(q[B.A]) >= 64 and (c["tiny"] or sum(map(len, q.values())) == 1192), "Unexpected benchmark question count")
    events = eval_inventory(src, q)
    sets = gate_sets(c)
    leakage = inventory(sets, events, q)
    for split, rows in sets.items():
        R.emit(root / f"private/{split}_gate.json", rows)
    R.emit(root / "cold_input/probe_plan.json", probe_plan(q, B.case_metadata(src), events, c["probe_pairs"]))
    files = R.model_manifest(model_dir)
    p = dict(experiment=EXPERIMENT, config=c, sources=sources, scripts=script_hashes(), model_files=files,
             model_dir=str(model_dir), model_manifest_sha256=R.digest(model_dir / "SHA256SUMS.txt"),
             revision=None if c["tiny"] else R.REVISION, bootstrap=BOOTSTRAP, leakage=leakage,
             counts=gate_counts(sets), bank_queries={b: len(v) for b, v in q.items()},
             gates=dict(score_tol=1e-4, neutral_logits_max_abs=0.0, hot_cases=64, max_gate_parameters=1_000_000),
             calibration="Only dev_gate; no transfer fit. Coverage labels from structured training events and retained LRU keys.",
             abstention="Erasures are known missing; retained out-of-domain states are a proxy, independently scored by mirror group.")
    p["memkv"] = U.memory_protocol(root, c, p, None)
    if c["tiny"]:
        (root / "reference_outputs").mkdir()
        model, tok, mm = B.use_memory(root, p)
        for bank, seqs in events.items():
            B.write_state(B.state_file(root, bank), mm, tok, [[e["text"] for e in seq] for seq in seqs], p["memkv"]["config"])
            notes = [canonical_state(seq)[0] for seq in seqs]
            R.emit(note_path(root, p, "primary", bank), notes)
            R.emit(note_path(root, p, "transfer", bank), ["无" if i % 3 == 0 else n for i, n in enumerate(notes)])
            mm.set_slots(None)
            model.config._attn_implementation = "eager"
            prompts = [S.evidence_prompt(query["question"], "\n".join(f"第{i+1}轮：{e['text']}"
                       for i, e in enumerate(seqs[query["row"]]))) for query in q[bank]]
            result = [a for _, batch in R.batches(prompts, c["batch_size"]) for a in S.generate(model, tok, batch, c)]
            R.emit(B.output_file(root, B.TEXT, bank), result)
            model.config._attn_implementation = "memkv"
    R.emit(root / "protocol.json", p)
    inputs = [path for folder in ("private", "cold_input", "reference_outputs") for path in sorted((root / folder).glob("*"))]
    R.emit(root / "inputs.json", R.hashes(root, [root / "protocol.json", *inputs]))
    if sources:
        print("SEALED_EVAL_02_MATCH SEALED_LEGACY_03_MATCH SEALED_B4_03B_MATCH", flush=True)
    print(f"ZERO_LEAKAGE_OK: {len(leakage['pairwise'])} split comparisons; {p['counts']}", flush=True)


def volume_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, softcap=None, **kwargs):
    """Upstream query-read attention with two per-example controls on the extra slot only."""
    ctx = getattr(module, "_memkv", None)
    controls = getattr(ctx, "gate_volume", None)
    if controls is None:
        return R.M.memkv_attention(module, query, key, value, attention_mask, dropout=dropout,
                                   scaling=scaling, softcap=softcap, **kwargs)
    require(ctx.state is not None and ctx.slots is None and ctx.q_unrot is not None, "Expected a query-read state")
    scaling = module.head_dim ** -0.5 if scaling is None else scaling
    real_keys = R.M.repeat_kv(key, module.num_key_value_groups)
    real_values = R.M.repeat_kv(value, module.num_key_value_groups)
    scores = torch.matmul(query, real_keys.transpose(2, 3)) * scaling
    if softcap is not None:
        scores = torch.tanh(scores / softcap) * softcap
    q_len, k_len = query.shape[2], key.shape[2]
    if attention_mask is not None:
        mask = attention_mask[..., :k_len]
        if mask.dtype == torch.bool:
            mask = torch.where(mask, 0.0, torch.finfo(scores.dtype).min).to(scores.dtype)
        scores = scores + mask
    elif q_len > 1:
        allowed = torch.ones(q_len, k_len, device=query.device, dtype=torch.bool).tril(k_len - q_len)
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    unrotated = ctx.q_unrot.transpose(1, 2)
    memory_keys, memory_values = ctx.adapter.query_read(ctx.state, unrotated)
    extra = torch.einsum("bhqd,bhqsd->bhqs", unrotated.float(), memory_keys) * scaling
    extra = extra + ctx.adapter.slot_bias.float()[None, :, None, None] + controls[:, 1, None, None, None]
    probs = torch.softmax(torch.cat((scores.float(), extra), dim=-1), dim=-1)
    mem_probs = probs[..., k_len:]
    ctx.stats["mem_mass"] = mem_probs.sum(-1).mean().detach()
    normal = torch.matmul(probs[..., :k_len].to(value.dtype), real_values)
    extra_value = memory_values * controls[:, 0, None, None, None, None]
    injected = torch.einsum("bhqs,bhqsd->bhqd", mem_probs, extra_value).to(value.dtype)
    return (normal + injected).transpose(1, 2).contiguous(), None


def adapter_path(root, p):
    return B.mem_adapter(root) if p["config"]["tiny"] else source_paths("memkv") / "cold_input/adapter.safetensors"


def load_models(root, p):
    AttentionInterface.register(ATTENTION_NAME, volume_attention)
    AttentionMaskInterface.register(ATTENTION_NAME, ALL_MASK_ATTENTION_FUNCTIONS["eager"])
    model, tok, mm = R.load_model(p | {"config": p["memkv"]["config"]}, True)
    mm.load_state_dict(R.load_file(adapter_path(root, p)))
    mm.adapters.eval().requires_grad_(False)
    return model, tok, mm


@contextmanager
def attach_read(model, mm, states, controls=None):
    old = model.config._attn_implementation
    mm.set_slots(states)
    model.config._attn_implementation = ("eager" if states is None else
                                         ATTENTION_NAME if controls is not None else "memkv")
    try:
        if controls is not None:
            for i, layer in enumerate(mm.layer_ids):
                mm.contexts[layer].gate_volume = controls[:, i]
        yield
    finally:
        for ctx in mm.contexts.values():
            ctx.gate_volume = None
        S.release(mm)
        model.config._attn_implementation = old


class Gate(nn.Sequential):
    def __init__(self, width, outputs):
        super().__init__(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU(), nn.Dropout(0.25),
                         nn.Linear(128, outputs))


class SplitGate(nn.Module):
    def __init__(self, width, outputs, *, neutral=False):
        super().__init__()
        self.hidden = Gate(width, outputs)
        self.uncert = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, outputs))
        if neutral:
            for layer in (self.hidden[-1], self.uncert[-1]):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, features):
        return self.hidden(features[..., :-4]) + self.uncert(features[..., -4:])


def make_gates(model, mm):
    hidden = model.config.hidden_size
    return nn.ModuleDict({"hidden": Gate(hidden, 1), "router": SplitGate(hidden, 1),
                          "volume": SplitGate(hidden, 2 * len(mm.layer_ids), neutral=True)}).to(model.device)


def gate_sizes(heads):
    sizes = {name: sum(p.numel() for p in head.parameters()) for name, head in heads.items()}
    require(max(sizes.values()) < 300_000 and sum(sizes.values()) < 1_000_000, "Gate exceeds parameter cap")
    return sizes


def volume(head, features):
    t = head(features).reshape(len(features), -1, 2).tanh()
    return torch.stack((1 + t[..., 0], 6 * t[..., 1]), dim=-1)


def logits_uncertainty(logits):
    log_prob = logits.float().log_softmax(dim=-1)
    prob = log_prob.exp()
    entropy = -(prob * log_prob).sum(-1)
    best = prob.topk(2, dim=-1).values
    return torch.stack((entropy, best[:, 0] - best[:, 1], best[:, 0]), dim=-1)


def prompt_tokens(tok, prompts, c):
    ids, mask = tok.pad([S.render_ids(tok, x, c) for x in prompts], "left")
    return ids, mask, (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 1)


@torch.no_grad()
def generate(model, tok, prompts, c, *, features=False):
    """Reuse the answer prefill for entropy and the final prompt token's hidden state."""
    ids, mask, pos = prompt_tokens(tok, prompts, c)
    cache, last, first_stats = None, [], None
    active = torch.ones(len(prompts), dtype=torch.bool, device=tok.device)
    out_ids = [[] for _ in prompts]
    eos = V.stop_ids(model)
    handle = model.model.norm.register_forward_hook(lambda _, args, value: last.append(value[:, -1].float())) if features else None
    try:
        for i in range(c["max_new_tokens"]):
            result = model(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache,
                           use_cache=True, logits_to_keep=1)
            logits = result.logits[:, -1]
            if i == 0:
                first_stats = logits_uncertainty(logits)
                if handle is not None:
                    handle.remove()
                    handle = None
            token = logits.argmax(-1)
            for row, (item, current) in enumerate(zip(token.tolist(), active.tolist(), strict=True)):
                if current:
                    out_ids[row].append(item)
            for stop in eos:
                active &= token.ne(stop)
            if not active.any():
                break
            cache = result.past_key_values
            pos = mask.sum(dim=-1, keepdim=True).long()
            mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=-1)
            ids = token[:, None]
    finally:
        if handle is not None:
            handle.remove()
    rows = []
    for ids in out_ids:
        answer = tok.tk.decode(ids, skip_special_tokens=True).strip()
        rows.append({"ids": ids, "text": answer.replace(" ", "") if c["tiny"] else answer})
    return rows, first_stats, last[0] if features else None


@torch.no_grad()
def yes_no(model, tok, questions, notes, c):
    words = [S.encode(tok, word, c) for word in ("有", "无")]
    require(all(len(t) == 1 for t in words) and words[0] != words[1], "Self-check answers must be distinct single tokens")
    prompts = [f"便签：{note}\n提问：{question}\n{SELF_CHECK}" for note, question in zip(notes, questions, strict=True)]
    ids, mask, pos = prompt_tokens(tok, prompts, c)
    logits = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1).logits
    return logits[:, -1, words[0][0]].float() - logits[:, -1, words[1][0]].float()


def prompt_list(queries, notes=None):
    return [S.evidence_prompt(q, None if notes is None else notes[i]) for i, q in enumerate(queries)]


@torch.no_grad()
def extract(model, tok, mm, questions, notes, states, c):
    prompt = prompt_list(questions, notes)
    with attach_read(model, mm, None):
        pred_note, u, hidden = generate(model, tok, prompt, c, features=True)
        yn = yes_no(model, tok, questions, notes, c)
    empty = torch.tensor([t == "无" for t in notes], dtype=torch.float32, device=tok.device)
    with attach_read(model, mm, states):
        pred_mem, mem_u, _ = generate(model, tok, prompt_list(questions), c)
        pred_hybrid, _, _ = generate(model, tok, prompt, c)
    return dict(features=torch.cat((hidden, u, empty[:, None]), dim=-1), h_mem=mem_u[:, 0], yn=yn,
                prompts=prompt, tracks=dict(zip(TRACKS, (pred_note, pred_mem, pred_hybrid), strict=True)))


def state_batch(bank, ids, device):
    return {layer: t[ids].to(device=device, dtype=torch.float32) for layer, t in bank.items()}


def encode_states(rows, mm, tok, c, mc):
    histories = list(dict.fromkeys(tuple(e["text"] for e in row["events"]) for row in rows))
    index = {turns: i for i, turns in enumerate(histories)}
    bank = {}
    for start, batch in R.batches(histories, c["batch_size"]):
        for layer, state in S.streaming(mm, tok, batch, mc).items():
            if layer not in bank:
                bank[layer] = torch.empty((len(histories), *state.shape[1:]), dtype=torch.bfloat16)
            bank[layer][start:start + len(batch)].copy_(state.to(device="cpu", dtype=torch.bfloat16))
    return bank, [index[tuple(e["text"] for e in row["events"])] for row in rows]


def extract_set(rows, model, tok, mm, bank, pointers, c, *, feature_only=False):
    features, records = [], []
    for start, batch in R.batches(rows, c["batch_size"]):
        questions, notes = ([r[key] for r in batch] for key in ("question", "note"))
        if feature_only:
            with attach_read(model, mm, None):
                _, u, hidden = generate(model, tok, prompt_list(questions, notes), c | {"max_new_tokens": 1}, features=True)
            empty = torch.tensor([n == "无" for n in notes], dtype=torch.float32, device=tok.device)
            features.append(torch.cat((hidden, u, empty[:, None]), dim=-1))
            continue
        states = state_batch(bank, pointers[start:start + len(batch)], tok.device)
        x = extract(model, tok, mm, questions, notes, states, c)
        features.append(x["features"])
        for i, row in enumerate(batch):
            records.append(dict(yn=float(x["yn"][i]), h_note=float(x["features"][i, -4]), h_mem=float(x["h_mem"][i]),
                                label=row["label"], correct={k: S.normalize(v[i]["text"]) == row["gold"]
                                                            for k, v in x["tracks"].items()}))
    return torch.cat(features), records


def cpu_weights(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def threshold(values, judge, natural):
    unique = sorted(set(values))
    choices = [unique[0] - 1] + [a + (b - a) / 2 for a, b in zip(unique, unique[1:])] + [unique[-1] + 1, natural]
    return max(choices, key=lambda tau: (*judge(tau), -abs(tau - natural), -tau))


def entropy_cascade(h_note, threshold, read_mem_entropy):
    if h_note > threshold and read_mem_entropy() < h_note:
        return "memkv_only"
    return "note_only"


def route_values(f, h_mem, yn, p_hidden, p_hit, tau):
    return dict(zip(ROUTES, (
        TRACKS[0] if yn > tau["tau_zs"] else TRACKS[1],
        TRACKS[0] if yn > 0 else TRACKS[1],
        TRACKS[0] if f <= tau["tau_H"] else TRACKS[1],
        TRACKS[0] if f - h_mem <= tau["tau_ent_diff"] else TRACKS[1],
        # The benchmark already ran memkv for the standalone baseline. The cascade reads its
        # cached entropy only on high-entropy notes, as it would request memkv in isolation.
        entropy_cascade(f, tau["tau_H"], lambda: h_mem),
        TRACKS[0] if p_hidden >= tau["tau_hidden"] else TRACKS[1],
        TRACKS[0] if p_hit >= tau["tau_router"] else TRACKS[1],
        TRACKS[1] if p_hit < tau["tau_router"] else TRACKS[2] if f > tau["tau_hyb"] else TRACKS[0],
    ), strict=True))


def tune_route(rows, values, decision, natural, label_tiebreak=False):
    def metric(cut):
        picks = [decision(x, cut, row) for x, row in zip(values, rows, strict=True)]
        em = sum(row["correct"][k] for row, k in zip(rows, picks, strict=True))
        coverage = sum((k == TRACKS[0]) == row["label"] for row, k in zip(rows, picks, strict=True))
        return (em, coverage if label_tiebreak else 0)

    return threshold(values, metric, natural)


def fit_routers(heads, tx, dx, train, dev, c):
    labels = torch.tensor([r["label"] for r in train], dtype=torch.float32, device=tx.device)
    target = torch.tensor([r["label"] for r in dev], dtype=torch.float32, device=dx.device)
    curves, evidence = {}, {}
    for kind, train_x, dev_x in (("hidden", tx[:, :-4], dx[:, :-4]), ("router", tx, dx)):
        head = heads[kind]
        optim = torch.optim.AdamW(head.parameters(), lr=5e-4, weight_decay=0.05)
        best, trace, epoch_logits = None, [], []
        for epoch in range(1, c["router_epochs"] + 1):
            head.train()
            for ids in torch.randperm(len(tx), device=tx.device).split(64):
                optim.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(head(train_x[ids]).flatten(), labels[ids])
                loss.backward()
                optim.step()
            head.eval()
            with torch.no_grad():
                logits = head(dev_x).flatten()
                ce = F.binary_cross_entropy_with_logits(logits, target).item()
            require(math.isfinite(ce), f"Nonfinite development BCE for {kind} at epoch {epoch}")
            trace.append(dict(epoch=epoch, dev_bce=ce))
            epoch_logits.append(dict(epoch=epoch, logits=logits.tolist()))
            if best is None or ce < best[0]:
                best = (ce, cpu_weights(head), epoch)
        head.load_state_dict(best[1])
        curves[kind] = dict(selected_epoch=best[2], curve=trace)
        evidence[kind] = epoch_logits
    return curves, evidence


def fit_volume(head, model, tok, mm, train, dev, tx, dx, tb, db, ti, di, c):
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=0.05)
    best, history, evidence = None, [], []
    peak_gradients = {"hidden": [0.0, 0.0], "uncert": [0.0, 0.0]}
    for epoch in range(1, c["volume_epochs"] + 1):
        head.train()
        costs = []
        for ids in torch.randperm(len(train)).split(c["volume_batch"]):
            rows = [train[i] for i in ids.tolist()]
            prompt = prompt_list([r["question"] for r in rows], [r["note"] for r in rows])
            state = state_batch(tb, [ti[i] for i in ids.tolist()], tok.device)
            optimizer.zero_grad(set_to_none=True)
            with attach_read(model, mm, state, volume(head, tx[ids.to(tok.device)])):
                loss = S.teacher_loss(model, tok, prompt, [r["gold"] for r in rows], c).mean()
                loss.backward()
            for branch in peak_gradients:
                peak = getattr(head, branch)[-1].bias.grad.reshape(-1, 2).abs().amax(dim=0).tolist()
                peak_gradients[branch] = [max(a, b) for a, b in zip(peak_gradients[branch], peak, strict=True)]
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            costs.append(loss.item())
        head.eval()
        evaluated = []
        with torch.no_grad():
            for start, rows in R.batches(dev, c["batch_size"]):
                end = start + len(rows)
                states = state_batch(db, di[start:end], tok.device)
                prompts = prompt_list([r["question"] for r in rows], [r["note"] for r in rows])
                with attach_read(model, mm, states, volume(head, dx[start:end])):
                    ce = S.teacher_loss(model, tok, prompts, [r["gold"] for r in rows], c).tolist()
                    out, _, _ = generate(model, tok, prompts, c)
                evaluated.extend(dict(qid=r["qid"], ce=cost, text=o["text"])
                                 for r, cost, o in zip(rows, ce, out, strict=True))
        hits = sum(S.normalize(a["text"]) == r["gold"] for a, r in zip(evaluated, dev, strict=True))
        dev_ce = math.fsum(a["ce"] for a in evaluated) / len(dev)
        require(math.isfinite(dev_ce), f"Nonfinite development CE for volume at epoch {epoch}")
        history.append(dict(epoch=epoch, mean_train_ce=math.fsum(costs) / len(costs),
                            dev_accuracy=hits / len(dev), dev_ce=dev_ce))
        evidence.append(dict(epoch=epoch, cases=evaluated))
        quality = (hits, -dev_ce)
        if best is None or quality > best[0]:
            best = (quality, cpu_weights(head), epoch)
    require(all(x > 0 and math.isfinite(x) for peak in peak_gradients.values() for x in peak),
            "Answer CE did not reach both scale and bias controls in each branch")
    head.load_state_dict(best[1])
    maxima = [max(values) for values in zip(*peak_gradients.values(), strict=True)]
    return dict(selected_epoch=best[2], curve=history, peak_abs_output_bias_gradient=maxima,
                peak_abs_output_bias_gradient_by_branch=peak_gradients), evidence


@torch.no_grad()
def lru_recovery(model, tok, mm, rows, bank, pointers, c):
    """Distinguish belief that the write contains a fact from actual memkv retrieval."""
    cases = []
    indices = [i for i, row in enumerate(rows) if row["bucket"] == "lru_miss"]
    for _, ids in R.batches(indices, c["batch_size"]):
        prompts = [rows[i]["question"] for i in ids]
        states = state_batch(bank, [pointers[i] for i in ids], tok.device)
        generated = decode_extra(model, tok, mm, prompts, c, states)
        cases.extend(dict(qid=rows[i]["qid"], ids=r["ids"], text=r["text"])
                     for i, r in zip(ids, generated, strict=True))
    return cases


def tune(dev, p_hidden, p_hit):
    tau = {}
    for key, feature, sign in (("tau_zs", "yn", ">"), ("tau_H", "h_note", "<="), ("tau_ent_diff", None, "<=")):
        field = [r[feature] if feature else r["h_note"] - r["h_mem"] for r in dev]
        tau[key] = tune_route(dev, field, lambda f, t, _: TRACKS[int(not (f > t if sign == ">" else f <= t))], 0.0, True)
    for key, probs in (("tau_hidden", p_hidden), ("tau_router", p_hit)):
        tau[key] = tune_route(dev, probs, lambda p, t, _: TRACKS[int(p < t)], .5, True)
    rows = [r | {"ph": x} for r, x in zip(dev, p_hit, strict=True)]
    tau["tau_hyb"] = tune_route(rows, [r["h_note"] for r in rows],
                               lambda h, t, r: TRACKS[1] if r["ph"] < tau["tau_router"] else
                               TRACKS[2] if h > t else TRACKS[0], 0.0)
    return tau


def locked_hashes(root, p, kind):
    src = path_for(root, p, kind)
    states = path_for(root, p, "primary")
    paths = [*(states / name for name in PUBLIC), adapter_path(root, p), root / "cold_input/probe_plan.json",
             *(note_path(root, p, kind, bank) for bank in BANKS), *(B.state_file(states, bank) for bank in BANKS)]
    maps = p["sources"] if not p["config"]["tiny"] else {}
    prepared = R.read(root / "inputs.json")
    pins = {}
    for item in paths:
        path = item.resolve()
        require(path == item, "Cold artifact path crosses a link")
        if path.is_relative_to(root):
            expected = prepared[path.relative_to(root).as_posix()]
        else:
            owner = next(label for label in maps if path.is_relative_to(source_paths(label)))
            expected = maps[owner][path.relative_to(source_paths(owner)).as_posix()]
        pins[path] = expected
    return pins


def guard(root, p, readable, output):
    def normalized(path):
        return os.path.normcase(os.path.abspath(path))

    read = {normalized(x) for x in readable}
    read.update(normalized(Path(p["model_dir"]) / name) for name in p["model_files"])
    write = normalized(output)
    prefixes = tuple(normalized(path) + os.sep for path in (root, R.ROOT / "runs"))

    def hook(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            name = normalized(os.fsdecode(args[0]))
            writing = bool(args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            parts = Path(name).parts
            if "private" in parts or (name.startswith(prefixes) and (name != write if writing else name not in read)):
                raise PermissionError(f"Blind reader denied {name}")

    sys.addaudithook(hook)
    probes = [root / "private/train_gate.json", root / "private/dev_gate.json", root / "hot_ref.json"]
    probes += [source_paths(label) / "private/truth.json" for label in SOURCE_PINS]
    for path in probes:
        try:
            with path.open("rb"):
                pass
        except PermissionError:
            continue
        raise RuntimeError(f"Reader guard failed to reject {path}")
    return [str(path) for path in probes]


def decode_extra(model, tok, mm, prompts, c, states=None, controls=None):
    with attach_read(model, mm, states, controls):
        return generate(model, tok, prompts, c)[0]


@torch.no_grad()
def evaluate_batch(model, tok, mm, heads, qs, notes, donors, states, c, tau, extras):
    x = extract(model, tok, mm, qs, notes, states, c)
    features = x["features"]
    ph = heads["hidden"](features[:, :-4]).flatten().sigmoid().tolist()
    pr = heads["router"](features).flatten().sigmoid().tolist()
    controls = volume(heads["volume"], features)
    preds = x["tracks"] | {"gate_continuous_scale": decode_extra(model, tok, mm, x["prompts"], c, states, controls)}
    if extras:
        preds |= {"donor_note": decode_extra(model, tok, mm, prompt_list(qs, donors), c),
                  "memory_zero": decode_extra(model, tok, mm, prompt_list(qs), c)}
    rows = []
    for i, (h, mem, yn) in enumerate(zip(features[:, -4].tolist(), x["h_mem"].tolist(), x["yn"].tolist(), strict=True)):
        routes = route_values(h, mem, yn, ph[i], pr[i], tau)
        rows.append(dict(h_note=h, h_mem=mem, yn=yn, p_hidden=ph[i], p_hit=pr[i], controls=controls[i].tolist(),
                         routes=routes, preds={k: v[i] for k, v in preds.items()}))
    return rows


def evaluate_bank(root, p, kind, bank, queries, models, heads, tau, limit=None):
    model, tok, mm = models
    c = p["config"]
    states_root = path_for(root, p, "primary")
    notes = R.read(note_path(root, p, kind, bank))
    out = []
    with R.safe_open(B.state_file(states_root, bank), framework="pt") as handle:
        for _, batch in R.batches(queries[:limit], c["batch_size"]):
            if limit is None and bank == B.A and batch[0]["qid"] < 64 < batch[-1]["qid"] + 1:
                chunks = ([q for q in batch if q["qid"] < 64], [q for q in batch if q["qid"] >= 64])
            else:
                chunks = (batch,)
            for part in chunks:
                fields = [q["row"] for q in part]
                states = S.read_state(handle, mm, fields, tok.device)
                records = evaluate_batch(model, tok, mm, heads, [q["question"] for q in part], [notes[i] for i in fields],
                                         [notes[i ^ 1] for i in fields], states, c, tau, extras=True)
                out.extend({"qid": q["qid"], "row": q["row"]} | row for q, row in zip(part, records, strict=True))
    return out


@torch.no_grad()
def neutral_probe(model, tok, mm, heads, row, feature, state, c):
    prompt = prompt_list([row["question"]], [row["note"]])
    ids, mask, pos = prompt_tokens(tok, prompt, c)
    outputs = []
    for controls in (None, volume(heads["volume"].eval(), feature)):
        with attach_read(model, mm, state, controls):
            outputs.append(model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False,
                                 logits_to_keep=1).logits.float())
    return (outputs[0] - outputs[1]).abs().max().item()


def train(root, p):
    c = p["config"]
    torch.manual_seed(c["seed"])
    models = load_models(root, p)
    model, tok, mm = models
    base = R.frozen_digest(model)
    require(c["tiny"] or base == FROZEN_OFFICIAL, "Unexpected official frozen reader")
    mem = R.frozen_digest(mm.adapters)
    heads = make_gates(model, mm)
    sizes = gate_sizes(heads)
    sets = {k: R.read(root / f"private/{k}_gate.json") for k in ("train", "dev")}
    report = dict(pid=os.getpid(), base_before=base, memkv_before=mem, parameters=sizes, calibration_split="dev",
                  calibration_sha256=R.digest(root / "private/dev_gate.json"), runtime={})
    extract_run = {}
    with R.timing(tok.device, extract_run):
        banks, pointers, x, records = {}, {}, {}, {}
        for k, rows in sets.items():
            banks[k], pointers[k] = encode_states(rows, mm, tok, c, p["memkv"]["config"])
            x[k], records[k] = extract_set(rows, model, tok, mm, banks[k], pointers[k], c, feature_only=k == "train")
        recovery = {k: lru_recovery(model, tok, mm, rows, banks[k], pointers[k], c) for k, rows in sets.items()}
    report["runtime"]["extract"] = extract_run
    diff = neutral_probe(model, tok, mm, heads, sets["dev"][0], x["dev"][:1],
                         state_batch(banks["dev"], pointers["dev"][:1], tok.device), c)
    require(diff == p["gates"]["neutral_logits_max_abs"], f"Neutral gate shifted stock attention: {diff}")
    router_run = {}
    with R.timing(tok.device, router_run):
        del records["train"]
        curves, router_evidence = fit_routers(heads, x["train"], x["dev"], sets["train"], records["dev"], c)
        with torch.no_grad():
            ph = heads["hidden"](x["dev"][:, :-4]).sigmoid().flatten().tolist()
            pr = heads["router"](x["dev"]).sigmoid().flatten().tolist()
        tau = tune(records["dev"], ph, pr)
        for name in ("hidden", "router"):
            curves[name]["threshold"] = tau["tau_hidden" if name == "hidden" else "tau_router"]
    report["runtime"]["router"] = router_run
    volume_run = {}
    with R.timing(tok.device, volume_run):
        fit, volume_evidence = fit_volume(heads["volume"], model, tok, mm, sets["train"], sets["dev"], x["train"], x["dev"],
                                          banks["train"], banks["dev"], pointers["train"], pointers["dev"], c)
    report["runtime"]["volume"] = volume_run
    report |= dict(base_after=R.frozen_digest(model), memkv_after=R.frozen_digest(mm.adapters),
                   neutral_logits_max_abs=diff, router=curves, volume=fit, thresholds=tau,
                   state_dtype="bfloat16", unique_histories={k: next(iter(v.values())).shape[0] for k, v in banks.items()},
                   dev_track_accuracy={m: sum(r["correct"][m] for r in records["dev"]) / len(records["dev"]) for m in TRACKS})
    require(report["base_after"] == base and report["memkv_after"] == mem, "Frozen parameters changed")
    checkpoint = root / "cold_input/gates.safetensors"
    R.save_file(cpu_weights(heads), checkpoint)
    calibration = root / "cold_input/thresholds.json"
    report["cold_inputs"] = {"cold_input/gates.safetensors": R.digest(checkpoint),
                             "cold_input/thresholds.json": R.emit(calibration, tau)}
    dev_scores = [row | {"p_hidden": a, "p_hit": b} for row, a, b in zip(records["dev"], ph, pr, strict=True)]
    report["dev_scores_sha256"] = R.emit(root / "private/dev_scores.json", dev_scores)
    report["epoch_evidence_sha256"] = R.emit(root / "private/gate_epoch_evidence.json",
                                              {"router": router_evidence, "volume": volume_evidence})
    report["lru_recovery_sha256"] = R.emit(root / "private/lru_memkv_recovery.json", recovery)
    report["lru_recovery"] = {k: dict(n=len(cases),
                                     exact=sum(S.normalize(r["text"]) == sets[k][r["qid"]]["gold"] for r in cases))
                              for k, cases in recovery.items()}
    heads.eval()
    queries = public_data(path_for(root, p, "primary"))
    hot = evaluate_bank(root, p, "primary", B.A, queries[B.A], models, heads, tau, limit=64)
    report["hot_sha256"] = R.emit(root / "hot_ref.json", hot)
    R.emit(root / "train_summary.json", report)
    print(f"TRAIN_OK: {sizes}; frozen neutral max_abs={diff}; thresholds selected on dev_gate", flush=True)


@torch.no_grad()
def probe_bank(root, p, bank, queries, main, models, heads, plans):
    model, tok, mm = models
    c = p["config"]
    records = {}
    with R.safe_open(B.state_file(path_for(root, p, "primary"), bank), framework="pt") as handle:
        for variant in ABSTAIN_VARIANTS:
            if variant == "open_retained_state" and bank not in OPEN_BANKS:
                continue
            if variant == "paired_available":
                records[variant] = [{key: main[plan["qid"]][key] for key in
                                     ("qid", "h_note", "h_mem", "p_hit")} | {"mem_prediction": None} for plan in plans]
                continue
            records[variant] = []
            for _, batch in R.batches(plans, c["batch_size"]):
                qs = [queries[q["qid"]]["question"] for q in batch]
                rows = [queries[q["qid"]]["row"] for q in batch]
                notes = ["无" if variant == "both_erased" else plan["distractor"] for plan in batch]
                states = S.read_state(handle, mm, rows, tok.device)
                if variant == "both_erased":
                    states = {layer: torch.zeros_like(state) for layer, state in states.items()}
                with attach_read(model, mm, None):
                    _, note_u, hidden = generate(model, tok, prompt_list(qs, notes), c | {"max_new_tokens": 1}, features=True)
                with attach_read(model, mm, states):
                    mem_pred, mem_u, _ = generate(model, tok, prompt_list(qs), c)
                empty = torch.tensor([note == "无" for note in notes], device=tok.device, dtype=torch.float32)
                x = torch.cat((hidden, note_u, empty[:, None]), dim=-1)
                hit = heads["router"](x).sigmoid().flatten().tolist()
                records[variant].extend(dict(qid=q["qid"], h_note=h, h_mem=m, p_hit=ph, mem_prediction=pred)
                                        for q, h, m, ph, pred in zip(batch, note_u[:, 0].tolist(), mem_u[:, 0].tolist(),
                                                                     hit, mem_pred, strict=True))
    return records


def cold_read(root, p, kind):
    c = p["config"]
    pins = locked_hashes(root, p, kind)
    report = R.read(root / "train_summary.json")
    checkpoint = root / "cold_input/gates.safetensors"
    calibration = root / "cold_input/thresholds.json"
    pins |= {root / key: value for key, value in report["cold_inputs"].items()}
    require(set(report["cold_inputs"]) == {"cold_input/gates.safetensors", "cold_input/thresholds.json"},
            "Unexpected gate artifact declaration")
    output = root / OUTPUTS[kind]
    probes = guard(root, p, pins, output)
    for path, digest in pins.items():
        require(R.digest(path) == digest, f"Blind input changed: {path}")
    queries = public_data(path_for(root, p, "primary"))
    models = load_models(root, p)
    model, tok, mm = models
    heads = make_gates(model, mm)
    heads.load_state_dict(R.load_file(checkpoint))
    heads.eval().requires_grad_(False)
    tau = R.read(calibration)
    require(set(tau) == set(TAU) and all(math.isfinite(v) for v in tau.values()), "Invalid calibrated thresholds")
    plans = R.read(root / "cold_input/probe_plan.json")
    result = dict(pid=os.getpid(), writer=kind, private_open_blocked=True, guard_selftest=probes,
                  base_sha256=R.frozen_digest(model), memkv_sha256=R.frozen_digest(mm.adapters),
                  thresholds=tau, checkpoint_sha256=pins[checkpoint], calibration_sha256=pins[calibration],
                  inputs={str(path): value for path, value in pins.items()}, banks={}, abstain_probe={}, runtime={})
    for bank, q in queries.items():
        runtime = {}
        with R.timing(tok.device, runtime):
            rows = evaluate_bank(root, p, kind, bank, q, models, heads, tau)
            if kind == "primary":
                result["abstain_probe"][bank] = probe_bank(root, p, bank, q, rows, models, heads, plans[bank])
        result["banks"][bank] = rows
        result["runtime"][bank] = runtime
        print(f"{kind}: {bank}, {len(rows)} queries", flush=True)
    require(R.frozen_digest(model) == result["base_sha256"] and R.frozen_digest(mm.adapters) == result["memkv_sha256"],
            "Frozen reader or memory changed")
    R.emit(output, result)
    print(f"COLD_OK: {kind}; private-open blocked", flush=True)


def prediction(row, method):
    return row["preds"][row["routes"].get(method, method)]


def annotated(meta, blind, refs):
    cases = []
    for ref, gold, row in zip(refs, meta, blind, strict=True):
        require(gold["qid"] == row["qid"] and gold["row"] == row["row"], "Prediction order mismatch")
        out = {m: S.normalize(prediction(row, m)["text"]) for m in METHODS
               if m not in ("oracle_union", "base_in_context")}
        out["base_in_context"] = S.normalize(ref["text"])
        exact = {m: t == gold["gold"] for m, t in out.items()}
        exact["oracle_union"] = exact["note_only"] or exact["memkv_only"]
        cases.append(gold | dict(answers=out, exact=exact, routes=row["routes"],
                                 donor_adoption=out["donor_note"] == gold["donor_gold"]))
    return cases


def strata(bank, row):
    return (row["task"], row["split"], row["parent_shape"]) if bank == B.A else (row["shape"],)


def grouped_stats(cases):
    """Bootstrap mirrored trajectory clusters together, with distinct subgroups used as strata."""
    all_groups = defaultdict(list)
    for bank, rows in cases.items():
        for row in rows:
            for group in set(B.group_keys(bank, row)):
                all_groups[f"{bank}/{group}"].append((bank, row))
            all_groups["all/all"].append((bank, row))
    result = {}
    for group, all_rows in sorted(all_groups.items()):
        partitions = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for bank, row in all_rows:
            partitions[(bank, *strata(bank, row))][row["row"] // 2][row["role"]].append(row)
        draws = np.random.default_rng(BOOTSTRAP["seed"])
        columns = METHODS + ("donor_adoption",)
        drawn = np.zeros((BOOTSTRAP["draws"], len(columns), 2), dtype=np.int32)
        totals = np.zeros((len(columns), 2), dtype=np.int32)
        for _, clusters in sorted(partitions.items()):
            vectors = []
            for _, roles in sorted(clusters.items()):
                vector = np.zeros((len(columns), 2), dtype=np.int32)
                for pair in roles.values():
                    require(len(pair) == 2 and pair[0]["row"] ^ 1 == pair[1]["row"], f"Unpaired role in {group}")
                    vals = [[r["donor_adoption"] if m == "donor_adoption" else r["exact"][m] for r in pair]
                            for m in columns]
                    vector += np.array([(a + b, a and b) for a, b in vals], dtype=np.int32)
                vectors.append(vector)
            block = np.asarray(vectors)
            totals += block.sum(axis=0)
            picks = draws.integers(len(block), size=(BOOTSTRAP["draws"], len(block)), dtype=np.int32)
            # Avoid a large [draw, cluster, condition, metric] transient.
            for i in range(len(block)):
                drawn += block[picks[:, i]]
        n = len(all_rows)
        den = np.array((n, n // 2))
        metrics = {m: dict(hits=int(v[0]), mirror_hits=int(v[1]), accuracy=float(v[0]/n), mirror_accuracy=float(v[1]/(n//2)))
                   for m, v in zip(columns, totals, strict=True)}
        contrasts = {}
        for a, b in CONTRASTS:
            i, j = columns.index(a), columns.index(b)
            ci = np.quantile((drawn[:, i] - drawn[:, j]) / den, (.025, .975), axis=0).T
            contrasts[f"{a}-{b}"] = dict(delta=((totals[i] - totals[j]) / den).tolist(), ci95=ci.tolist())
        routes = {m: dict(Counter(row["routes"][m] for _, row in all_rows)) for m in ROUTES}
        result[group] = dict(n=n, mirror_pairs=n//2, metrics=metrics, contrasts=contrasts, route_counts=routes)
    return result


def missing_metrics(y, values):
    positives, negatives = sum(y), len(y) - sum(y)
    if not positives or not negatives:
        return dict(n=len(y), positives=positives, negatives=negatives, auroc=None, fpr_at_95_tpr=None)
    groups = defaultdict(lambda: [0, 0])
    for label, value in zip(y, values, strict=True):
        require(math.isfinite(value), "Invalid missingness score")
        groups[value][label] += 1
    area = fp = tp = 0
    fpr95 = None
    for _, (dn, dp) in sorted(groups.items(), reverse=True):
        area += dn * (tp + dp / 2)
        fp, tp = fp + dn, tp + dp
        if fpr95 is None and tp / positives >= .95:
            fpr95 = fp / negatives
    return dict(n=len(y), positives=positives, negatives=negatives, auroc=area / (positives * negatives),
                fpr_at_95_tpr=fpr95)


def abstain_cases(probes, cases):
    out = []
    for bank, sets in probes.items():
        hard = sets.get("open_retained_state", [])
        hard_pairs = defaultdict(list)
        for row in hard:
            gold = cases[bank][row["qid"]]
            hard_pairs[gold["row"] // 2, gold["role"]].append(S.normalize(row["mem_prediction"]["text"]) == gold["gold"])
        for variant, rows in sets.items():
            for row in rows:
                gold = cases[bank][row["qid"]]
                h, m, hit = (row[key] for key in ("h_note", "h_mem", "p_hit"))
                pair = hard_pairs.get((gold["row"] // 2, gold["role"]), ())
                out.append(dict(bank=bank, qid=row["qid"], variant=variant, known_union=gold["exact"]["oracle_union"],
                                hard_mirror_both_wrong=len(pair) == 2 and not any(pair),
                                label=int(variant != "paired_available"),
                                scores=dict(min_entropy=min(h, m), missing_score=(1-hit)*m+hit*h, note_missing=1-hit)))
    return out


def abstain_stats(rows):
    metrics = {}
    for bank in ("all", *BANKS):
        data = [r for r in rows if bank == "all" or r["bank"] == bank]
        available = [r for r in data if not r["label"]]
        grounded = [r for r in available if r["known_union"]]
        erased = [r for r in data if r["variant"] == "both_erased"]
        hard = [r for r in data if r["variant"] == "open_retained_state"]
        masked = [r for r in hard if r["hard_mirror_both_wrong"]]
        hard_banks = {r["bank"] for r in hard}
        groups = {"pooled_intervention": available + erased + hard, "erasure": available + erased,
                  "erasure_grounded": grounded + erased,
                  "retained_open_proxy": [r for r in available if r["bank"] in hard_banks] + hard,
                  "retained_open_mirror_failure": [r for r in grounded if r["bank"] in hard_banks] + masked}
        metrics[bank] = {name: {m: missing_metrics([r["label"] for r in group], [r["scores"][m] for r in group])
                               for m in ("min_entropy", "missing_score", "note_missing")} for name, group in groups.items()}
    return metrics


def parity(hot, cold, tolerance):
    differences = []
    for a, b in zip(hot, cold[:len(hot)], strict=True):
        err = max(abs(a[k] - b[k]) for k in ("h_note", "h_mem", "yn", "p_hidden", "p_hit"))
        err = max(err, *(abs(x-y) for aa, bb in zip(a["controls"], b["controls"], strict=True)
                         for x, y in zip(aa, bb, strict=True)))
        tokens = all(v["ids"] == b["preds"][k]["ids"] for k, v in a["preds"].items())
        differences.append((a["qid"] == b["qid"] and a["row"] == b["row"] and a["routes"] == b["routes"] and
                            tokens and err <= tolerance, err))
    return dict(n=len(differences), matched=sum(ok for ok, _ in differences),
                max_abs_score_diff=max(v for _, v in differences))


def score(root, p):
    src = path_for(root, p, "primary")
    if p["config"]["tiny"]:
        R.verify(root, R.read(root / "inputs.json"))
    else:
        names = list(PRIVATE_EVAL) + [B.output_file(src, B.TEXT, bank).relative_to(src).as_posix() for bank in BANKS]
        R.verify(src, {name: p["sources"]["primary"][name] for name in names})
    meta = B.case_metadata(src)
    refs = {bank: R.read(B.output_file(src, B.TEXT, bank)) for bank in BANKS}
    blind = {kind: R.read(root / name) for kind, name in OUTPUTS.items()}
    cases = {kind: {bank: annotated(meta[bank], data["banks"][bank], refs[bank]) for bank in BANKS}
             for kind, data in blind.items()}
    hot = parity(R.read(root / "hot_ref.json"), blind["primary"]["banks"][B.A], p["gates"]["score_tol"])
    require(hot["n"] == hot["matched"] == p["gates"]["hot_cases"], f"Hot/cold mismatch: {hot}")
    probes = abstain_cases(blind["primary"]["abstain_probe"], cases["primary"])
    payload = dict(cases=cases, abstain=probes)
    results = {kind: grouped_stats(rows) for kind, rows in cases.items()}
    result = dict(benchmark=results, hot_cold=hot, abstain_probe=abstain_stats(probes), bootstrap=p["bootstrap"],
                  transfer_delta={group: {m: results["transfer"][group]["metrics"][m]["accuracy"] - metric["accuracy"]
                                          for m, metric in d["metrics"].items()}
                                  for group, d in results["primary"].items()},
                  sha256=R.hashes(root, [root / name for name in OUTPUTS.values()] + [root / "hot_ref.json"]))
    result["sha256"]["case_scores.json"] = R.emit(root / "case_scores.json", payload)
    R.emit(root / "result.json", result)
    print(f"SCORE_OK: {hot['matched']}/{hot['n']} hot/cold, max score error {hot['max_abs_score_diff']}; "
          f"{p['bootstrap']['draws']:,} draws for both writers", flush=True)


def main():
    R.libraries()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "train", "cold-read", "transfer-03b", "score"))
    parser.add_argument("--run-dir", required=True, type=Path)
    for name, value in DEFAULTS.items():
        parser.add_argument("--" + name.replace("_", "-"), dest=name, default=value,
                            **({"action": "store_true"} if isinstance(value, bool) else {"type": type(value)}))
    args = parser.parse_args()
    root = args.run_dir.resolve()
    require(root.is_relative_to(R.ROOT) and not root.is_relative_to(R.ROOT / "model") and
            not root.is_relative_to(R.ROOT / "tools") and not root.is_relative_to(R.ROOT / "experiments") and
            not root.is_relative_to(ARCHIVED_RUN) and all(not root.is_relative_to(source_paths(k)) for k in SOURCE_PINS),
            "Use a new run directory in Qwen3-1.7B")
    if args.phase == "prepare":
        if args.tiny:
            torch.set_num_threads(1)
        prepare(root, args)
        return
    prepared = R.read(root / "inputs.json")
    R.verify(root, {"protocol.json": prepared["protocol.json"]})
    p = R.read(root / "protocol.json")
    require(p["experiment"] == EXPERIMENT and p["scripts"] == script_hashes(), "Protocol or tool source changed")
    if p["config"]["tiny"]:
        torch.set_num_threads(1)
    if args.phase == "train":
        R.verify(root, prepared)
        for item, expected in locked_hashes(root, p, "primary").items():
            require(R.digest(item) == expected, f"Hot input changed: {item}")
        train(root, p)
    elif args.phase == "score":
        score(root, p)
    else:
        cold_read(root, p, "primary" if args.phase == "cold-read" else "transfer")


if __name__ == "__main__":
    main()
