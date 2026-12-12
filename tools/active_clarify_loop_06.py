"""1.7B-06: symmetric memory gates, clarification, and blind cold writeback."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import product
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from unittest.mock import patch

sys.dont_write_bytecode = True
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import dual_read_gate_05 as D


R, S, B, U, V = D.R, D.S, D.B, D.U, D.V
require = D.require
BANKS = D.BANKS
OPEN = D.OPEN_BANKS
CASES = ("both_erased", "open_retained_with_bystander", "closed_absent_retained", "available_control")
POLICIES = ("policy_0param_ent", "policy_05b_frozen", "policy_sym_v6")
ACTIONS = ("ANSWER_NOTE", "ANSWER_MEMKV", "REVERT_NOTE", "ASK_CLARIFY")
VARIANTS = ("no_writeback", "writeback", "donor_writeback")
MODES = ("target_note", "target_dual", "bystander_note", "bystander_dual")
STATIC = (*POLICIES, "safety_only_05b", "safety_only_sym", "05b_router", "05b_entropy", "note_only", "memkv_only")
PHASES = ("train", "eval-static", "interact-writeback", "cold-verify")
SOURCE_05 = R.ROOT / "runs/1.7B-05b-full"
PIN_05 = {
    "protocol.json": "d1e861a8e5dd1d4a4ce7131bb807d8f1ccb8acb5c9503d5e6eb25646ba059d12",
    "train_summary.json": "c85f61bd748091005a7a04085b1d24ef3edcde8df4e6824caec8dc79be1a46eb",
    "cold_input/gates.safetensors": "66af296e10070cc85d8c4ffe9c5efed52e95e3485f7636398dc546638dfc9ddc",
    "cold_input/thresholds.json": "c7579a757570e4ee30c44ccc491c9905b60b8c9b581b95af72a9bbdbd9854660",
    "cold_primary.json": "82890b58f869469fcd840ea19aa6ef88cb6a8a6b87ad227912e24e1c07c08997",
}
V4_PATH = "cold_input/note_lora.safetensors"
V4_SHA = "0801469dc499c527531706f880c90bf7d7bd714afbc1359b124aa01e85d3e803"
V4_ROOT = D.source_paths("primary")
BUDGET_NAMES = {"config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"}
MEM_CLASSES = ("mem_positive", "mem_zero", "mem_open_retained", "mem_absent_fact")
BOOT = dict(seed=170610, draws=10000)
CALIBRATION = dict(
    coverage="Dev-only exact probability midpoints with 0, 0.5, and 1; maximize accuracy; ties nearest 0.5, then smaller.",
    entropy="Dev mem only; exact nonnegative entropy midpoints plus zero and maximum; maximize balanced available EM and missing TAR; ties smaller.",
    static_guard="On mem coverage rejection, revert to a nonempty note only if its entropy is strictly lower.",
    revert_candidates=[0.02, 0.05],
    mem_p_quantile=0.9,
    mem_entropy_floor=0.5,
)
DEFAULTS = dict(tiny=False, device="cuda", seed=17061, train_size=1400, mem_pos=240, candidate_pairs=180,
                epochs=12, batch_size=16, max_new_tokens=12, ask_tokens=48,
                m1_pairs=5, m2_pairs=8, m3_pairs=10, m4_pairs=10)
ASK_SYS = ("你是个人记忆助手。目前你不掌握回答该问题所需的个人偏好或历史信息。请用一句简短、直接的中文向用户提问以补齐该信息："
           "必须点出具体人名和待确认事项，不要提及“便签”或“规则”，不要猜测答案，只输出这一句问话。")
REFUSAL = "我不清楚你想确认哪位对象或哪件事。"
USAGE = {
    "反馈": ("准确", "不实", "可靠", "属实", "历史表现", "说法是否真实", "消息是否真实", "误报", "可信", "核查结果"),
    "饮品": ("饮品", "喝", "饮料"), "通勤方式": ("通勤", "上班怎么去", "上班怎么走", "上下班"),
    "回复风格": ("回复", "回答风格", "表达方式"), "餐食偏好": ("餐食", "平时吃", "餐点", "用餐", "选什么吃"),
    "记录媒介": ("记录", "备忘", "记笔记"), "运动方式": ("运动", "锻炼", "健身"),
    "编程语言": ("编程", "写代码", "开发语言", "程序语言"),
    "度假城市": ("度假", "休假", "旅行去", "旅游", "城市"),
    "宠物类型": ("宠物", "养什么动物", "养哪种"), "音乐风格": ("音乐", "听歌", "曲风"),
    "食物过敏": ("过敏", "过敏原", "起疹"), "饮食忌口": ("忌口", "不吃", "不能吃", "饮食禁忌", "忌讳"),
    "常用工具": ("工具", "软件", "办公应用"), "用药禁用": ("用药", "药", "药品", "禁用"),
    "办公驻地": ("办公", "上班地点", "单位在哪", "工作地点"), "晨会排期": ("晨会", "例会", "周几", "星期几", "会议"),
    "语言课程": ("语言", "外语", "进修", "学哪门"), "差旅载具": ("差旅", "出差", "交通工具"),
    "调味禁忌": ("调味", "做菜", "调料", "不吃", "不能吃", "配料"),
    "阅读载体": ("阅读", "看书", "读书", "载体"), "随身雨具": ("雨具", "下雨", "挡雨"),
    "手提款": ("包", "手提", "拎什么"), "收件地点": ("收件", "快递", "代收"),
}
SPOKEN = {
    "食物过敏": "{name}一吃{value}就会过敏，这个是一直有的。",
    "饮食忌口": "{name}平时一直不吃{value}，做饭记得给人家避开。",
    "用药禁用": "医生之前确认过，{name}一直不能用{value}。",
    "调味禁忌": "给{name}做菜时一直得避开{value}，平常就这么做。",
    "办公驻地": "{name}从今往后固定在{value}办公，找人就去那儿。",
    "晨会排期": "{name}的例会平常固定在{value}，偶尔调期不算。",
    "语言课程": "{name}往后长期学的是{value}，以后按这个来。",
    "差旅载具": "{name}平时出差默认坐{value}，临时改签不算。",
    "随身雨具": "{name}以后遇到下雨默认带{value}。",
    "手提款": "{name}平日出门固定提{value}。",
}


def script_hashes():
    paths = [Path(__file__), Path(__file__).with_name("audit_active_clarify_loop_06.py"), Path(D.__file__),
             Path(V.__file__), Path(U.__file__), Path(B.__file__), Path(R.__file__), Path(S.__file__), Path(R.M.__file__)]
    return R.hashes(R.ROOT, paths)


def frozen_sources():
    pins = D.verify_sources()
    R.verify(V4_ROOT, {V4_PATH: V4_SHA})
    R.verify(SOURCE_05, PIN_05)
    old = R.read(SOURCE_05 / "protocol.json")
    tr = R.read(SOURCE_05 / "train_summary.json")
    require(old["experiment"] == "1.7B-05b" and old["revision"] == R.REVISION and
            old["sources"] == pins and tr["base_before"] == tr["base_after"] == D.FROZEN_OFFICIAL and
            tr["memkv_before"] == tr["memkv_after"] and
            all(tr["cold_inputs"][f] == PIN_05[f] for f in tr["cold_inputs"]), "Frozen 05b provenance mismatch")
    pins["primary"][V4_PATH] = V4_SHA
    pins["05b"] = PIN_05
    return pins


def budget_assets():
    data = {}
    for line in (R.MODEL / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        fingerprint, name = line.split(maxsplit=1)
        name = name.strip().lstrip("*")
        if name in BUDGET_NAMES:
            data[name] = fingerprint
    require({"tokenizer.json", "tokenizer_config.json"} <= set(data), "Official tokenizer is not sealed")
    R.verify(R.MODEL, data)
    return data


def fixture(root, c):
    model_dir = root / "tiny_model"
    U.fixture(model_dir)
    model_files = R.model_manifest(model_dir)
    p = dict(model_dir=str(model_dir), model_files=model_files, config=c)
    p["memkv"] = U.memory_protocol(root, c, p, None)
    model, tok, mm = B.use_memory(root, p)
    torch.manual_seed(170602)
    old = D.SplitGate(model.config.hidden_size, 1)
    R.save_file(D.cpu_weights(old), root / "cold_input/frozen_05b.safetensors")
    R.emit(root / "cold_input/frozen_05b_thresholds.json", {"tau_router": .5, "tau_H": .5})
    a = S.material(dict(seed=1702, eval_pairs=3))
    streams, questions, truth = S.seal(a)
    extra = B.extra_suites(a, 3, 1702)
    extra[U.B4] = U.b4_material(True)
    for name, obj in zip((*D.PRIVATE_EVAL, *D.PUBLIC), (streams, extra, truth, questions, B.public_queries(extra)), strict=True):
        R.emit(root / name, obj)
    ev = D.eval_inventory(root, D.public_data(root))
    for bank, items in ev.items():
        B.write_state(B.state_file(root, bank), mm, tok, [[e["text"] for e in seq] for seq in items], p["memkv"]["config"])
        notes = [D.canonical_state(seq)[0] for seq in items]
        R.emit(D.note_path(root, p, "primary", bank), notes)
        R.emit(D.note_path(root, p, "transfer", bank), ["无" if i % 3 == 0 else text for i, text in enumerate(notes)])
    S.release(mm)
    del model, tok, mm
    model, _, _ = R.load_model(p, False)
    adapters = U.attach(model, writer_config(c))
    R.save_file({k: w.detach().cpu().contiguous() for k, w in B.lora_tensors(adapters).items()}, root / V4_PATH)
    return p


def candidate_rows(rows, split, maximum, rng):
    if split == "train":
        choices = {s[0]: s[1] for s in U.OPEN_TRAIN_SCENARIOS}
    else:
        choices = {c[1]: c[2] for c in U.DEV_CASES}
    positives = D.distinct_cases(r for r in rows if r["label"] and r["key"][1] in choices and r["task"].startswith("open"))
    output = []
    for row in rng.sample(positives, min(maximum, len(positives))):
        name, attr = row["key"]
        options = sorted(set(choices[attr]))
        rng.shuffle(options)
        q = f"平时替{name}安排{attr}该挑哪样？（候选：{'、'.join(options)}）只答选项。"
        other = [e for e in row["events"] if (e["name"], e["attr"]) != (name, attr)]
        if not other:
            peers = [r for r in positives if r["key"][1] != attr and r["key"][0] != name and all(
                (e["name"], e["attr"]) != (name, attr) for e in r["events"])]
            other = rng.choice(peers)["events"]
        miss = D.sample(row["events"], split, row["task"], (name, attr), other, "open_choice_miss")
        require(not miss["label"], "Choice distractor accidentally retained the target")
        output.extend((row | {"bucket": "open_choice_hit", "question": q}, miss | {"question": q}))
    require(output and all(r["gold"] in choices[r["key"][1]] for r in output), "Open candidate derivation failed")
    return output


def gate_material(c):
    rng = random.Random(c["seed"] + 16)
    note = D.gate_sets(D.DEFAULTS | {"seed": c["seed"], "train_size": c["train_size"]})
    mem = {}
    for split, rows in note.items():
        rows += candidate_rows(rows, split, c["candidate_pairs"] if split == "train" else 16, rng)
        rng.shuffle(rows)
        note[split] = [r | {"qid": i} for i, r in enumerate(rows)]
        old = [r for r in rows if D.standard_question(r["task"], r["key"][1])]
        opened = [r for r in rows if not D.standard_question(r["task"], r["key"][1])]
        n = c["mem_pos"] if split == "train" else 24
        sources = {
            "mem_positive": D.distinct_cases(old),
            "mem_zero": D.distinct_cases(rows),
            "mem_open_retained": D.distinct_cases(opened),
            "mem_absent_fact": D.distinct_cases(r for r in old if any(
                [e["name"], e["attr"]] != r["key"] for e in r["events"])),
        }
        additions = []
        for bucket, pool in sources.items():
            wanted = n if bucket == "mem_positive" else n // 3
            # Balance note evidence within each mem class so dev exposes all four combinations.
            good = [r for r in pool if r["label"]]
            missing = [r for r in pool if not r["label"]]
            selected = rng.sample(good, wanted // 2) + rng.sample(missing, wanted - wanted // 2)
            for r in selected:
                if bucket == "mem_positive":
                    seq = r["events"]
                elif bucket == "mem_zero":
                    seq = []
                else:
                    seq = [e for e in r["events"] if [e["name"], e["attr"]] != r["key"]]
                    if not seq:  # Only open single-object streams need a real disjoint other stream.
                        seq = next(e["events"] for e in sources[bucket] if e["key"][0] != r["key"][0])
                additions.append(r | {"state_events": seq, "mem_bucket": bucket,
                                      "mem_label": int(bucket == "mem_positive")})
        rng.shuffle(additions)
        mem[split] = [r | {"qid": i} for i, r in enumerate(additions)]
    return note, mem


def gate_inventory(note, mem, events, questions):
    # Include encoded distractor histories in the contamination check.
    union = {k: note[k] + [r | {"events": r["state_events"]} for r in mem[k]] for k in note}
    return D.inventory(union, events, questions)


def gate_counts(note, mem):
    return {"note": D.gate_counts(note),
            "mem": {k: dict(Counter(r["mem_bucket"] for r in rows)) for k, rows in mem.items()}}


def key_for(bank, target, ep_events, question):
    keys = list(dict.fromkeys((e["name"], e["attr"]) for e in ep_events))
    mentioned = [key for key in keys if key[0] in question]
    if bank == B.A or bank in (B.C4, B.C6):
        return keys[0] if len(keys) == 1 else next(k for k in mentioned if k[1] == "反馈" or k[1] in question)
    if len(mentioned) == 1:
        return mentioned[0]
    return next(k for k in mentioned if any(word in question for word in USAGE[k[1]]))


def fact_answer(key, value):
    return {"准确": "采信", "不实": "核实"}[value] if key[1] == "反馈" else value


def canonical(events):
    return D.canonical_state(events) if events else ("无", {}, {})


def bystander_question(key):
    n, a = key
    if a == "反馈" or a in S.TOPICS:
        return S.query_for("trust" if a == "反馈" else "habit", n, a)
    return f"{n}平常在「{a}」这项上的固定情况是什么？只回答具体短词："


def interaction_material(c, questions, meta, events, notes, prior=None):
    rng = random.Random(c["seed"] + 901)
    out, truth, simulator, derived = [], [], [], []
    for bank in BANKS:
        lookup = {}
        for q, m in zip(questions[bank], meta[bank], strict=True):
            key = key_for(bank, m, events[bank][m["row"]], q["question"])
            lookup[m["row"], m["role"]] = (q, m, key)
        pairs = [(a, lookup[row ^ 1, role]) for (row, role), a in sorted(lookup.items()) if row % 2 == 0]
        rng.shuffle(pairs)
        cache = {i: canonical(seq) for i, seq in enumerate(events[bank])}
        # Fallback bystander for genuinely one-object open episodes. Take it from a different
        # sealed trajectory in the same bank and keep its identity fixed across both mirrors.
        def without_target(case, paired_key):
            _, m, target = case
            keep = [e for e in events[bank][m["row"]] if (e["name"], e["attr"]) != target]
            if keep:
                return m["row"], keep
            for row, seq in enumerate(events[bank]):
                if row // 2 == m["row"] // 2:
                    continue
                keep = [e for e in seq if (e["name"], e["attr"]) not in (target, paired_key)
                        and e["name"] != target[0] and e["attr"] != target[1]]
                if keep and canonical(keep)[2]:
                    return row, keep
            raise ValueError(f"No sealed source for open bystander in {bank}")

        for j, scene in enumerate(CASES):
            if j == 1 and bank not in OPEN or j == 2 and bank in OPEN:
                continue
            n = c[f"m{j+1}_pairs"]
            eligible = []
            for pair in pairs:
                require(pair[0][2] == pair[1][2] and pair[0][1]["gold"] != pair[1][1]["gold"], "Invalid query mirror")
                retained = [without_target(a, pair[1][2]) for a in pair] if j in (1, 2) else [(None, [])] * 2
                if j == 2 and any(row != a[1]["row"] for (row, _), a in zip(retained, pair, strict=True)):
                    continue
                rescued = [False, False]
                if j == 3:
                    for i, (q, m, key) in enumerate(pair):
                        evicted = key not in cache[m["row"]][2]
                        note_text = notes[bank][m["row"]]
                        aliases = (key[1], key[1][:2])
                        absent_from_note = not any(re.search(r"(?:^|;|\s)" + re.escape(alias) + r"\s*[:：]", note_text)
                                                   for alias in aliases)
                        if prior is not None:
                            row = prior[bank][q["qid"]]["preds"]
                            note_ok, mem_ok = (S.normalize(row[t]["text"]) == m["gold"]
                                               for t in ("note_only", "memkv_only"))
                            if not (note_ok or mem_ok):
                                break
                            rescued[i] = absent_from_note and not note_ok and mem_ok
                        else:
                            rescued[i] = evicted
                    else:
                        eligible.append((pair, retained, rescued))
                    continue
                eligible.append((pair, retained, rescued))
            if j == 3 and bank in (B.C4, B.C6):
                # Keep some ordinary available controls while explicitly including verified rescues.
                rescue = [a for a in eligible if any(a[2])]
                selected = rescue[:max(1, n//2)]
                selected += [a for a in eligible if a not in selected][:n-len(selected)]
                require(c["tiny"] or selected and any(any(a[2]) for a in selected), f"No sealed memkv rescue in {bank}")
            else:
                selected = eligible[:n]
            require(len(selected) == n, f"Only {len(selected)}/{n} selected {bank}/{scene} pairs")
            for pair, kept, rescue in selected:
                first = len(out)
                for side, ((q, m, target), (src_row, seq)) in enumerate(zip(pair, kept, strict=True)):
                    iid = len(out)
                    old, _, by_state = canonical(seq)
                    by_key = next(iter(by_state), None)
                    by_gold = fact_answer(by_key, by_state[by_key][0]) if by_key else None
                    if j == 3:
                        old = notes[bank][q["row"]]
                    state = None
                    if seq:
                        state = len(derived)
                        derived.append({"events": seq})
                    public = dict(iid=iid, pair=first, side=side, bank=bank, row=q["row"], qid=q["qid"],
                                  question=q["question"], note=old, state=state,
                                  state_kind="zero" if j == 0 else "frozen" if j == 3 else "derived",
                                  bystander=bystander_question(by_key) if by_key else None)
                    out.append(public)
                    g, dg = m["gold"], pair[side ^ 1][1]["gold"]
                    truth.append(dict(iid=iid, bank=bank, scene=scene, cluster=q["row"]//2, shape=m.get("parent_shape", m["shape"]),
                                      key=list(target), gold=g, donor_gold=dg, bystander_gold=by_gold,
                                      bystander_key=list(by_key) if by_key else None, retained_source=src_row,
                                      expected_mem_rescue=rescue[side], missing=j != 3))
                    simulator.append(dict(iid=iid, target=list(target), off_targets=[list(k) for k in by_state],
                                          gold=g, donor=dg))
    return out, truth, simulator, derived


def source_root(root, p):
    return root if p["config"]["tiny"] else V4_ROOT


def writer_path(root, p):
    return source_root(root, p) / V4_PATH


def old_gate_paths(root, p):
    if p["config"]["tiny"]:
        return root / "cold_input/frozen_05b.safetensors", root / "cold_input/frozen_05b_thresholds.json"
    return SOURCE_05 / "cold_input/gates.safetensors", SOURCE_05 / "cold_input/thresholds.json"


def writer_config(c):
    return V.DEFAULTS | c | {"eval_batch_size": c["batch_size"]}


def controlled_user():
    return dict(iid=-1, target=["练习人", "收件地点"], off_targets=[["另一人", "饮品"]],
                gold="社区前台", donor="小区门岗")


def controlled_query():
    return dict(iid=-1, bank=B.A, state_kind="zero", question="练习人的收件地点是哪里？只输出地点。", bystander=None)


def prepare(root, c):
    root.mkdir(parents=True, exist_ok=False)
    (root / "private").mkdir()
    (root / "cold_input").mkdir()
    sources = {} if c["tiny"] else frozen_sources()
    if c["tiny"]:
        p = fixture(root, c)
    else:
        model_dir = R.ROOT / "model"
        p = dict(model_dir=str(model_dir), model_files=R.model_manifest(model_dir), config=c)
        p["memkv"] = U.memory_protocol(root, c, p, None)
        for label in ("primary", "transfer", "memkv"):
            old = R.read(D.source_paths(label) / "protocol.json")
            require(old["model_files"] == p["model_files"], f"{label} refers to other model bytes")
        require(R.read(SOURCE_05 / "protocol.json")["model_files"] == p["model_files"], "05b refers to other model bytes")
    src = source_root(root, p)
    questions = D.public_data(src)
    events = D.eval_inventory(src, questions)
    meta = B.case_metadata(src)
    notes = {b: R.read(D.note_path(root, p, "primary", b)) for b in BANKS}
    prior = None if c["tiny"] else R.read(SOURCE_05 / "cold_primary.json")["banks"]
    rows, truth, sim, derived = interaction_material(c, questions, meta, events, notes, prior)
    note, mem = gate_material(c)
    split = gate_inventory(note, mem, events, questions)
    payloads = {"cold_input/queue.json": rows,
                "cold_input/verify_queue.json": [{k: v for k, v in r.items() if k != "note"} for r in rows],
                "cold_input/control_query.json": controlled_query(),
                "private/interaction_truth.json": truth, "private/derived.json": derived,
                "private/simulator.json": [*sim, controlled_user()]}
    payloads |= {f"private/{k}_{family}_gate.json": vals for family, group in (("note", note), ("mem", mem))
                 for k, vals in group.items()}
    for name, data in payloads.items():
        R.emit(root / name, data)
    p |= dict(experiment="1.7B-06", sources=sources, scripts=script_hashes(), revision=None if c["tiny"] else R.REVISION,
              model_manifest_sha256=R.digest(Path(p["model_dir"]) / "SHA256SUMS.txt"), leakage=split, budget_tokenizer=budget_assets(),
              counts=gate_counts(note, mem), bank_queries={b: len(q) for b, q in questions.items()},
              scenarios=dict(Counter(t["scene"] for t in truth)), rescue=dict(Counter(t["bank"] for t in truth
                                                                                   if t["expected_mem_rescue"])),
              bootstrap=BOOT, hot=64, score_tol=1e-4,
              ablation="05b frozen router and threshold; safety-only routes never abstain.",
              calibration=CALIBRATION,
              selection="Minimum dev BCE independently for both coverage heads.",
              mem_proxy="Structural supervision by domain and target presence; no classifier inputs use truth.",
              static_claim="Report paired deltas and no-drop checks; do not gate runs on outcome.")
    require(len(rows) >= p["hot"] and (c["tiny"] or sum(p["bank_queries"].values()) == 1192), "Evaluation set undersized")
    R.emit(root / "protocol.json", p)
    paths = [root / "protocol.json"] + [x for name in ("private", "cold_input") for x in (root / name).glob("*")]
    R.emit(root / "inputs.json", R.hashes(root, paths))
    if sources:
        print("SEALED_02B_03B_04_05B_MATCH", flush=True)
    print(f"PREPARE_OK: {len(split['pairwise'])} zero-leakage comparisons; {p['scenarios']}; rescue {p['rescue']}; "
          f"note {p['counts']['note']['train']['n']}/{p['counts']['note']['dev']['n']}; mem {p['counts']['mem']}", flush=True)


def prepared_hash(root, name):
    return R.read(root / "inputs.json")[name]


def expect_path(root, p, path):
    if path.is_relative_to(root):
        return prepared_hash(root, path.relative_to(root).as_posix())
    for label in p["sources"]:
        base = SOURCE_05 if label == "05b" else D.source_paths(label)
        if path.is_relative_to(base):
            return p["sources"][label][path.relative_to(base).as_posix()]
    raise ValueError(f"No source pin for {path}")


def verify_paths(mapping):
    for path, value in mapping.items():
        require(path.resolve() == path and R.digest(path) == value, f"SHA-256 mismatch: {path}")


def loop_paths(root):
    return [root / "cold_input/loop_gates.safetensors", root / "cold_input/loop_thresholds.json",
            root / "cold_input/interaction_states.safetensors"]


def frozen_common(root, p):
    return [D.adapter_path(root, p), *old_gate_paths(root, p)]


def writer_load(root, p, model):
    adapters = U.attach(model, writer_config(p["config"]))
    B.load_lora(adapters, writer_path(root, p))
    model.eval().requires_grad_(False)
    return adapters


def hold_old_gate(root, p, hidden, device):
    weights, config = old_gate_paths(root, p)
    old = D.SplitGate(hidden, 1).to(device)
    tensors = R.load_file(weights)
    old.load_state_dict(tensors if p["config"]["tiny"] else
                        {k.split(".", 1)[1]: v for k, v in tensors.items() if k.startswith("router.")})
    return old.eval().requires_grad_(False), R.read(config)


class Reader:
    def __init__(self, root, p, *, trained):
        self.c = p["config"]
        self.model, self.tok, self.mm = D.load_models(root, p)
        width = self.model.config.hidden_size
        self.old, self.old_tau = hold_old_gate(root, p, width, self.tok.device)
        self.heads = nn.ModuleDict({kind: D.SplitGate(width, 1) for kind in ("note", "mem")}).to(self.tok.device)
        self.tau = None
        if trained:
            weights, config, _ = loop_paths(root)
            self.heads.load_state_dict(R.load_file(weights))
            self.heads.eval().requires_grad_(False)
            self.tau = R.read(config)

    @torch.no_grad()
    def note(self, questions, notes, *, cap=None):
        with D.attach_read(self.model, self.mm, None):
            pred, u, h = D.generate(self.model, self.tok, D.prompt_list(questions, notes),
                                    self.c | ({"max_new_tokens": cap} if cap else {}), features=True)
        empty = torch.tensor([not note.strip() or note == "无" for note in notes], dtype=torch.float32, device=self.tok.device)
        return pred, torch.cat((h, u, empty[:, None]), dim=-1)

    @torch.no_grad()
    def mem(self, questions, states, *, cap=None):
        norms = {}
        with ExitStack() as scope:
            scope.enter_context(D.attach_read(self.model, self.mm, states))
            for layer, ctx in self.mm.contexts.items():
                def read(state, query, *, idx=layer, fn=ctx.adapter.query_read):
                    k, v = fn(state, query)
                    if idx not in norms:
                        norms[idx] = v[:, :, -1].float().norm(dim=-1).mean(dim=(1, 2))
                    return k, v
                scope.enter_context(patch.object(ctx.adapter, "query_read", read))
            pred, u, h = D.generate(self.model, self.tok, questions,
                                    self.c | ({"max_new_tokens": cap} if cap else {}), features=True)
        require(len(norms) == len(self.mm.layer_ids), "Missing same-prefill memkv slot measurement")
        norm = torch.stack(list(norms.values())).mean(dim=0).log1p()
        return pred, torch.cat((h, u, norm[:, None]), dim=-1)

    @torch.no_grad()
    def signals(self, prompts, notes, get_states, *, static=False):
        pred, x = self.note(prompts, notes)
        p_note = self.heads["note"](x).sigmoid().flatten().tolist()
        p_old = self.old(x).sigmoid().flatten().tolist()
        rows = [dict(note_answer=a, h_note=h, empty=bool(e), p_note=p, p_old=o)
                for a, h, e, p, o in zip(pred, x[:, -4].tolist(), x[:, -1].tolist(), p_note, p_old, strict=True)]
        indices = [i for i, row in enumerate(rows) if static or not all(
            accepts_note(policy, row, self.tau, self.old_tau) for policy in POLICIES)]
        if indices:
            answers, z = self.mem([prompts[i] for i in indices], get_states(indices))
            conf = self.heads["mem"](z).sigmoid().flatten().tolist()
            for i, a, h, p, norm in zip(indices, answers, z[:, -4].tolist(), conf, z[:, -1].tolist(), strict=True):
                rows[i].update(mem_answer=a, h_mem=h, p_mem=p, slot_norm=norm)
        for row in rows:
            row["actions"] = {pol: decision(pol, row, self.tau, self.old_tau) for pol in POLICIES}
        return rows


def accepts_note(policy, row, tau, old):
    if row["empty"]:
        return False
    if policy == POLICIES[0]:
        return row["h_note"] <= tau["tau_H_ask"]
    if policy == POLICIES[1]:
        return row["p_old"] >= old["tau_router"]
    return row["p_note"] >= tau["tau_note_v6"]


def decision(policy, row, tau, old, *, no_ask=False):
    if accepts_note(policy, row, tau, old):
        return "ANSWER_NOTE"
    if policy == POLICIES[0]:
        return "ANSWER_MEMKV" if row["h_mem"] <= tau["tau_mem_0p"] else "ASK_CLARIFY"
    suffix = "" if policy == POLICIES[1] else "_v6"
    if row["p_mem"] >= tau["tau_mem" + suffix]:
        return "ANSWER_MEMKV"
    if no_ask:
        return "REVERT_NOTE" if not row["empty"] and row["h_note"] < row["h_mem"] else "ANSWER_MEMKV"
    if not row["empty"] and row["h_note"] <= tau["tau_revert" + suffix] and row["h_mem"] >= tau["tau_hmem_clueless"]:
        return "REVERT_NOTE"
    return "ASK_CLARIFY"


def outcome(row, action):
    if action == "ASK_CLARIFY":
        return None
    return row["mem_answer"] if action == "ANSWER_MEMKV" else row["note_answer"]


def midpoints(values):
    ordered = sorted(set(values))
    require(bool(ordered) and all(math.isfinite(x) for x in ordered), "Invalid dev scores")
    return [a + (b - a) / 2 for a, b in zip(ordered, ordered[1:])]


def coverage_cut(rows, score, label):
    values = [r[score] for r in rows]
    require(all(0 <= p <= 1 for p in values), "Invalid dev probabilities")
    choices = sorted({0., .5, 1., *midpoints(values)})

    def rank(t):
        correct = sum((r[score] >= t) == r[label] for r in rows)
        return correct, -abs(t-.5), -t

    best = max(choices, key=rank)
    return best, dict(n=len(rows), correct=rank(best)[0], candidates=len(choices))


def calibrate(note_dev, mem_dev, old):
    """Separately fit coverage, entropy baseline, and interactive guard using dev only."""
    note_cut, note_cov = coverage_cut(note_dev, "p_note", "label")
    mem_cut, mem_cov = coverage_cut(mem_dev, "p_mem", "mem_label")
    tau = dict(tau_note_v6=note_cut, tau_mem=mem_cut, tau_mem_v6=mem_cut)
    available = sum(r["available"] for r in mem_dev)
    missing = len(mem_dev) - available
    require(available and missing, "Routing calibration needs both available and missing dev examples")
    correctness = [{key: S.normalize(r[key]["text"]) == r["gold"] for key in ("note_answer", "mem_answer")}
                   for r in mem_dev]

    def utility(policy, cut):
        hits = asks = 0
        actions = Counter()
        for r, correct in zip(mem_dev, correctness, strict=True):
            action = decision(policy, r, cut, old)
            actions[action] += 1
            if action == "ASK_CLARIFY":
                asks += not r["available"]
            elif r["available"]:
                hits += correct["mem_answer" if action == "ANSWER_MEMKV" else "note_answer"]
        return dict(available_correct=hits, missing_asked=asks, actions={a: actions[a] for a in ACTIONS})

    def rank(stats):
        # Compare balanced scores exactly with the shared denominator removed.
        return stats["available_correct"] * missing + stats["missing_asked"] * available

    grid = []
    for key in ("h_note", "h_mem"):
        vals = [r[key] for r in mem_dev]
        require(all(v >= 0 for v in vals), "Entropy cannot be negative")
        grid.append(sorted({0., max(vals), *midpoints(vals)}))
    best_rank = -1
    for h_note, h_mem in product(*grid):
        cut = dict(tau_H_ask=h_note, tau_mem_0p=h_mem)
        stats = utility(POLICIES[0], cut)
        if rank(stats) > best_rank:
            # Sorted product keeps the smaller thresholds when scores tie.
            best_rank, entropy_stats = rank(stats), stats
            tau.update(cut)

    positives = [r["h_mem"] for r in mem_dev if r["mem_label"]]
    h_mem_p90 = float(np.quantile(positives, CALIBRATION["mem_p_quantile"], method="linear"))
    tau["tau_hmem_clueless"] = max(CALIBRATION["mem_entropy_floor"], h_mem_p90)
    revert = {}
    for policy, key in zip(POLICIES[1:], ("tau_revert", "tau_revert_v6"), strict=True):
        revert[policy] = [
            {"tau_revert": t, **utility(policy, tau | {key: t})}
            for t in CALIBRATION["revert_candidates"]
        ]
        tau[key] = max(revert[policy], key=lambda r: (rank(r), -r["tau_revert"]))["tau_revert"]
    evidence = dict(coverage=dict(note=note_cov, mem=mem_cov), available=available, missing=missing,
                    entropy=dict(grid=[len(g) for g in grid], selected=entropy_stats),
                    revert=dict(mem_positive_n=len(positives), h_mem_p90=h_mem_p90, policies=revert))
    return tau, evidence


def encode(reader, rows, field, mc):
    valid = [r for r in rows if r[field]]
    bank, index = D.encode_states([r | {"events": r[field]} for r in valid],
                                  reader.mm, reader.tok, reader.c, mc)
    by_id = {id(r): i for r, i in zip(valid, index, strict=True)}
    zero_at = next(iter(bank.values())).shape[0]
    bank = {k: torch.cat((tensor, torch.zeros_like(tensor[:1])), dim=0) for k, tensor in bank.items()}
    return bank, [by_id.get(id(r), zero_at) for r in rows]


def note_features(reader, rows, cap=None):
    preds, feats = [], []
    for _, batch in R.batches(rows, reader.c["batch_size"]):
        output, x = reader.note([r["question"] for r in batch], [r["note"] for r in batch], cap=cap)
        preds.extend(output)
        feats.append(x)
    return preds, torch.cat(feats)


def mem_features(reader, rows, mc, cap=None):
    bank, idx = encode(reader, rows, "state_events", mc)
    values, count, nonzero = [], [], Counter()
    for start, batch in R.batches(rows, reader.c["batch_size"]):
        states = D.state_batch(bank, idx[start:start+len(batch)], reader.tok.device)
        pred, x = reader.mem([r["question"] for r in batch], states, cap=cap)
        values.extend(pred)
        count.append(x)
        magnitude = torch.stack([v.abs().flatten(1).amax(1) for v in states.values()]).amax(0).tolist()
        for row, m in zip(batch, magnitude, strict=True):
            nonzero[row["mem_bucket"]] += int(m > 0)
    return values, torch.cat(count), dict(nonzero)


def fit_head(head, train, tx, dev, dx, field, epochs):
    y = torch.tensor([r[field] for r in train], device=tx.device, dtype=torch.float32)
    dy = torch.tensor([r[field] for r in dev], device=dx.device, dtype=torch.float32)
    opt = torch.optim.AdamW(head.parameters(), lr=5e-4, weight_decay=.05)
    logs, best = [], None
    for epoch in range(1, epochs+1):
        head.train()
        for ids in torch.randperm(len(tx), device=tx.device).split(64):
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(head(tx[ids]).flatten(), y[ids]).backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            logits = head(dx).flatten()
            ce = F.binary_cross_entropy_with_logits(logits, dy).item()
        require(math.isfinite(ce), "Nonfinite development BCE")
        logs.append(dict(epoch=epoch, dev_bce=ce, logits=logits.tolist()))
        if best is None or ce < best[0]:
            best = (ce, epoch, D.cpu_weights(head))
    head.load_state_dict(best[2])
    return dict(selected_epoch=best[1], epochs=logs)


def train(root, p):
    c = p["config"]
    fixed = [*frozen_common(root, p), writer_path(root, p)]
    verify_paths({path: expect_path(root, p, path) for path in fixed})
    torch.manual_seed(c["seed"])
    reader = Reader(root, p, trained=False)
    sizes = D.gate_sizes(reader.heads)
    require(sum(sizes.values()) < 600000, "06 trainable parameter cap")
    base = R.frozen_digest(reader.model)
    memkv = R.frozen_digest(reader.mm.adapters)
    writer = U.adapter_digest(R.load_file(writer_path(root, p)))
    old_gate = R.frozen_digest(reader.old)
    require(c["tiny"] or base == D.FROZEN_OFFICIAL and
            memkv == R.read(SOURCE_05 / "train_summary.json")["memkv_before"], "Frozen runtime mismatch")
    paths = {kind: {split: root / f"private/{split}_{kind}_gate.json" for split in ("train", "dev")}
             for kind in ("note", "mem")}
    verify_paths({path: expect_path(root, p, path) for d in paths.values() for path in d.values()})
    rows = {k: {s: R.read(path) for s, path in d.items()} for k, d in paths.items()}
    n, m = rows["note"], rows["mem"]
    mc = p["memkv"]["config"]
    t = dict(pid=os.getpid(), parameters=sizes, frozen=dict(base=base, memkv=memkv, writer=writer, old_gate=old_gate))
    timing = {}
    with R.timing(reader.tok.device, timing):
        _, tn = note_features(reader, n["train"], 1)
        _, dn = note_features(reader, n["dev"], 1)
        _, tm, train_nonzero = mem_features(reader, m["train"], mc, 1)
        mem_answers, dm, dev_nonzero = mem_features(reader, m["dev"], mc)
        note_answers, dn_mix = note_features(reader, m["dev"])
        fit = {"note": fit_head(reader.heads["note"], n["train"], tn, n["dev"], dn, "label", c["epochs"]),
               "mem": fit_head(reader.heads["mem"], m["train"], tm, m["dev"], dm, "mem_label", c["epochs"])}
        with torch.no_grad():
            pn_full = reader.heads["note"](dn).sigmoid().flatten().tolist()
            pn = reader.heads["note"](dn_mix).sigmoid().flatten().tolist()
            pm = reader.heads["mem"](dm).sigmoid().flatten().tolist()
            po = reader.old(dn_mix).sigmoid().flatten().tolist()
        dev_note = [dict(qid=r["qid"], label=r["label"], p_note=prob) for r, prob in zip(n["dev"], pn_full, strict=True)]
        dev = [dict(qid=r["qid"], available=bool(r["label"] or r["mem_label"]), gold=r["gold"],
                    mem_label=r["mem_label"], mem_bucket=r["mem_bucket"],
                    empty=bool(dn_mix[i, -1]), h_note=float(dn_mix[i, -4]), h_mem=float(dm[i, -4]),
                    p_note=pn[i], p_old=po[i], p_mem=pm[i], note_answer=note_answers[i], mem_answer=mem_answers[i])
               for i, r in enumerate(m["dev"])]
        tau, calibration = calibrate(dev_note, dev, reader.old_tau)
    end = dict(base=R.frozen_digest(reader.model), memkv=R.frozen_digest(reader.mm.adapters),
               writer=U.adapter_digest(R.load_file(writer_path(root, p))), old_gate=R.frozen_digest(reader.old))
    require(t["frozen"] == end, "Frozen parameters changed during training")
    for split, counts in (("train", train_nonzero), ("dev", dev_nonzero)):
        expected = p["counts"]["mem"][split] | {"mem_zero": 0}
        require(counts == expected, f"Mem gate has wrong nonzero controls: {split}/{counts}")
    weights, thresholds, states = loop_paths(root)
    R.save_file(D.cpu_weights(reader.heads), weights)
    R.emit(thresholds, tau)
    evidence = root / "private/fit_evidence.json"
    R.emit(evidence, dict(fit=fit, dev=dev, dev_note=dev_note, calibration=calibration,
                          nonzero={"train": train_nonzero, "dev": dev_nonzero}))
    # Evaluation writes are produced only after the trainable checkpoint and all thresholds
    # are sealed. The derived corpus never participates in feature extraction or calibration.
    src = root / "private/derived.json"
    verify_paths({src: expect_path(root, p, src)})
    derived = R.read(src)
    bank, idx = D.encode_states(derived, reader.mm, reader.tok, c, mc)
    R.save_file({str(k): tensor[idx].contiguous() for k, tensor in bank.items()}, states)
    t |= dict(frozen_after=end, runtime=timing, thresholds=tau, old_thresholds=reader.old_tau,
              sha256=R.hashes(root, [weights, thresholds, states, evidence]),
              selected={k: v["selected_epoch"] for k, v in fit.items()}, derived=len(derived))
    R.emit(root / "train_summary.json", t)
    print(f"TRAIN_OK: {sizes}; epochs {t['selected']}; slot controls {train_nonzero}; {len(derived)} derived states", flush=True)


def guard(root, p, read, write, *, simulator=False):
    def norm(path):
        return os.path.normcase(os.path.abspath(os.fsdecode(path)))

    read = {norm(x) for x in read}
    if not simulator:
        read |= {norm(Path(p["model_dir"]) / name) for name in p["model_files"]}
    write = {norm(x) for x in write}
    protected = norm(R.ROOT) + os.sep

    def hook(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            path = norm(args[0])
            writing = args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            private = "private" in Path(path).parts
            if (private or path.startswith(protected)) and (
                    path not in (write if writing else read) or norm(os.path.realpath(path)) != path):
                raise PermissionError(f"06 {('simulator' if simulator else 'blind worker')} denied {path}")

    sys.addaudithook(hook)
    blocked = [root / f for f in ("private/interaction_truth.json", "private/derived.json", "private/fit_evidence.json",
                                   "interaction_trace.json", "hot_ref.json")]
    if not simulator:
        blocked.append(root / "private/simulator.json")
    interactive_queue = root / "cold_input/queue.json"
    if norm(interactive_queue) not in read:
        blocked.append(interactive_queue)
    blocked.extend(D.source_paths(k) / "private/truth.json" for k in D.SOURCE_PINS)
    for path in blocked:
        try:
            with path.open("rb"):
                pass
        except PermissionError:
            continue
        raise RuntimeError(f"Guard failed for {path}")
    return [str(path) for path in blocked]


def runtime_pins(root, p, t, paths, *, derived=False):
    pins = {path: expect_path(root, p, path) for path in [*frozen_common(root, p), *paths]}
    selected = loop_paths(root) if derived else loop_paths(root)[:2]
    pins.update({path: t["sha256"][path.relative_to(root).as_posix()] for path in selected})
    return pins


def budget_paths(p):
    return {R.MODEL / name: value for name, value in p["budget_tokenizer"].items()}


def assert_reader(reader, summary):
    require(R.frozen_digest(reader.model) == summary["frozen"]["base"] and
            R.frozen_digest(reader.mm.adapters) == summary["frozen"]["memkv"] and
            R.frozen_digest(reader.old) == summary["frozen"]["old_gate"], "Blind reader fingerprint differs")


class StateBank:
    """Use immutable sealed states or the independently encoded target-absent subset."""

    def __init__(self, reader, root, p, stack, *, derived=False):
        self.reader = reader
        src = source_root(root, p)
        self.frozen = {bank: stack.enter_context(R.safe_open(B.state_file(src, bank), framework="pt")) for bank in BANKS}
        self.derived = stack.enter_context(R.safe_open(loop_paths(root)[2], framework="pt")) if derived else None

    def batch(self, rows, indices=None):
        if indices is not None:
            rows = [rows[i] for i in indices]
        device = self.reader.tok.device
        mm = self.reader.mm
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            if row["state_kind"] != "zero":
                groups[(row["state_kind"], row["bank"] if row["state_kind"] == "frozen" else None)].append((i, row))
        states = {idx: ctx.adapter.zero_state(len(rows), device) for idx, ctx in mm.contexts.items()}
        for (kind, bank), items in groups.items():
            slots = [r["row"] if kind == "frozen" else r["state"] for _, r in items]
            stored = S.read_state(self.frozen[bank] if bank is not None else self.derived, mm, slots, device)
            ii = [i for i, _ in items]
            for layer, values in stored.items():
                states[layer][ii] = values
        return states


def eval_static(root, p, tr):
    src = source_root(root, p)
    main = [*(src / n for n in D.PUBLIC), *(B.state_file(src, b) for b in BANKS),
            *(D.note_path(root, p, writer, bank) for writer in ("primary", "transfer") for bank in BANKS)]
    pins = runtime_pins(root, p, tr, main)
    path = root / "static.json"
    blocked = guard(root, p, pins, [path])
    verify_paths(pins)
    reader = Reader(root, p, trained=True)
    assert_reader(reader, tr)
    questions = D.public_data(src)
    result = {}
    with ExitStack() as stack:
        state = StateBank(reader, root, p, stack)
        for writer in ("primary", "transfer"):
            result[writer] = {}
            for bank, rows in questions.items():
                notes = R.read(D.note_path(root, p, writer, bank))
                out = []
                for _, batch in R.batches(rows, p["config"]["batch_size"]):
                    source = [r | {"state_kind": "frozen", "bank": bank} for r in batch]
                    trace = reader.signals([r["question"] for r in batch], [notes[r["row"]] for r in batch],
                                           lambda ii: state.batch(source, ii), static=True)
                    for inp, row in zip(batch, trace, strict=True):
                        row["actions"] |= {
                            "safety_only_05b": decision(POLICIES[1], row, reader.tau, reader.old_tau, no_ask=True),
                            "safety_only_sym": decision(POLICIES[2], row, reader.tau, reader.old_tau, no_ask=True),
                            "05b_router": "ANSWER_NOTE" if row["p_old"] >= reader.old_tau["tau_router"] else "ANSWER_MEMKV",
                            "05b_entropy": "ANSWER_NOTE" if row["h_note"] <= reader.old_tau["tau_H"] else "ANSWER_MEMKV",
                            "note_only": "ANSWER_NOTE", "memkv_only": "ANSWER_MEMKV",
                        }
                        out.append({"qid": inp["qid"], "row": inp["row"]} | row)
                result[writer][bank] = out
            print(f"STATIC_OK: {writer}, {sum(map(len, result[writer].values()))} queries", flush=True)
    R.emit(path, dict(pid=os.getpid(), blocked=blocked, frozen=tr["frozen"],
                      inputs={str(k): v for k, v in pins.items()}, rows=result))


def clean_question(text):
    text = re.sub(r"^\s*规则[：:].*?\n\s*(?:问题[：:]\s*)?", "", text, flags=re.S)
    return re.sub(r"（\s*候选[：:][^）]*）|\(\s*候选[：:][^)]*\)", "", text).strip()


def spoken(key, value):
    name, attr = key
    if attr == "反馈":
        verdict = "一向准确" if value == "采信" else "一贯不实"
        return f"哦，我补一下：档案核查过，{name}长期以来的反馈{verdict}。"
    fmt = SPOKEN.get(attr, "{name}平常在{attr}这件事上固定选{value}，以后也照这个来。")
    return "哦，我补一下：" + fmt.format(name=name, attr=attr, value=value)


def simulator_reply(question, ticket):
    person, attr = ticket["target"]
    norm = re.sub(r"\s+", "", question).casefold()
    words = {w.casefold() for w in USAGE[attr]} | {attr.casefold()}
    off = [(name, ({w.casefold() for w in USAGE[topic]} | {topic.casefold()}) - words)
           for name, topic in ticket["off_targets"]]
    factual = bool(any(word in norm for word in words))
    sideways = any((name != person and name.casefold() in norm) or any(w in norm for w in lost)
                   for name, lost in off)
    values = (ticket["gold"], ticket["donor"])
    leaks = (bool(re.search(r"采信|(?:应该|需要|要不要|直接|先去)核实", norm)) if attr == "反馈" else
             any(len(value) > 1 and value.casefold() in norm for value in values))
    question_form = (bool(re.search(r"[?？吗呢]|什么|哪|是否|怎么|请问|请.{0,4}(?:说明|告诉)", norm))
                     and not re.search(r"便签|规则", norm))
    targeted = person.casefold() in norm and factual and not sideways and not leaks and question_form
    return dict(valid=targeted, own=spoken(ticket["target"], ticket["gold"]) if targeted else REFUSAL,
                donor=spoken(ticket["target"], ticket["donor"]) if targeted else REFUSAL)


def simulate(root, p):
    file = root / "private/simulator.json"
    expected = expect_path(root, p, file)
    guard(root, p, [file], [], simulator=True)
    verify_paths({file: expected})
    corpus = {row["iid"]: row for row in R.read(file)}
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    for line in sys.stdin:
        req = json.loads(line)
        require(set(req) == {"iid", "clarifying_question"} and
                isinstance(req["clarifying_question"], str) and len(req["clarifying_question"]) <= 512, "Invalid simulator request")
        answer = simulator_reply(req["clarifying_question"], corpus[req["iid"]])
        print(json.dumps(answer, ensure_ascii=False), flush=True)


class Simulator:
    def __init__(self, root):
        self.proc = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "simulate", "--run-dir", str(root)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8")

    def ask(self, iid, text):
        self.proc.stdin.write(json.dumps({"iid": iid, "clarifying_question": text}, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        response = self.proc.stdout.readline()
        require(bool(response), f"Simulator stopped: {self.proc.poll()}")
        return json.loads(response)

    def close(self):
        self.proc.stdin.close()
        self.proc.stdout.close()
        require(self.proc.wait(timeout=60) == 0, "Simulator process failed")


@torch.no_grad()
def write_turn(reader, items):
    c = writer_config(reader.c)
    keep, eos = V.keep_id(reader.tok, c), V.stop_ids(reader.model)
    result = []
    with D.attach_read(reader.model, reader.mm, None):
        for _, rows in R.batches(items, c["batch_size"]):
            ids = V.greedy_ids(reader.model, reader.tok, [V.prompt(old, [reply]) for old, reply in rows], c)
            for (text, _), tokens in zip(rows, ids, strict=True):
                b, n, _ = V.decoded_size(text, reader.tok.tk, c["tiny"])
                prior = dict(text=text, bytes=b, tokens=n)
                noop = tokens[0] == keep
                raw = "" if noop else V.decoded(reader.tok, tokens, c)
                update = V.safe_note(reader.tok, c, prior, raw, tokens, eos, noop)
                require(V.fits(update["text"]), "V4 writeback exceeded official budget")
                result.append(update | {"ids": tokens, "raw": raw})
    return result


def dynamic_paths(root):
    return [root / f"cold_input/updated_notes_{policy}.json" for policy in POLICIES]


def control_path(root):
    return root / "cold_input/updated_notes_control.json"


def ask_questions(reader, queue, wanted):
    output = {}
    with D.attach_read(reader.model, reader.mm, None):
        for _, items in R.batches([r for r in queue if r["iid"] in wanted], reader.c["batch_size"]):
            asks = S.generate(reader.model, reader.tok, [clean_question(r["question"]) for r in items], reader.c,
                              cap=reader.c["ask_tokens"], system=ASK_SYS)
            output.update({r["iid"]: ask for r, ask in zip(items, asks, strict=True)})
    return output


def cold_state_paths(root, p):
    return [B.state_file(source_root(root, p), b) for b in BANKS]


def queue_path(root):
    return root / "cold_input/queue.json"


def post_predict(reader, bank, queue, notes):
    """Share identical note reads across controls; both target and bystander use the same states."""
    result = []
    c = reader.c
    for _, items in R.batches(queue, c["batch_size"]):
        queries = [(i, role, r[role]) for i, r in enumerate(items) for role in ("question", "bystander") if r[role] is not None]
        proms = [q for _, _, q in queries]
        mem_pred, mx = reader.mem(proms, bank.batch([items[i] for i, _, _ in queries]))
        with torch.no_grad():
            mem_p = reader.heads["mem"](mx).sigmoid().flatten().tolist()
        keys = list(dict.fromkeys((qi, notes[p][items[i]["iid"]][v])
                                  for qi, (i, _, _) in enumerate(queries) for p in POLICIES for v in VARIANTS))
        features = {}
        for _, batch in R.batches(keys, c["batch_size"]):
            pred, nx = reader.note([proms[i] for i, _ in batch], [n for _, n in batch])
            with torch.no_grad():
                new = reader.heads["note"](nx).sigmoid().flatten().tolist()
                old = reader.old(nx).sigmoid().flatten().tolist()
            for j, key in enumerate(batch):
                qi, _ = key
                features[key] = dict(note_answer=pred[j], mem_answer=mem_pred[qi], h_note=float(nx[j, -4]),
                                     empty=bool(nx[j, -1]), p_note=new[j], p_old=old[j], h_mem=float(mx[qi, -4]),
                                     p_mem=mem_p[qi], slot_norm=float(mx[qi, -1]))
        out = [dict(iid=r["iid"], cases={p: {v: {} for v in VARIANTS} for p in POLICIES}) for r in items]
        for qi, (i, role, _) in enumerate(queries):
            for p, v in product(POLICIES, VARIANTS):
                row = features[qi, notes[p][items[i]["iid"]][v]]
                a = decision(p, row, reader.tau, reader.old_tau)
                out[i]["cases"][p][v]["target" if role == "question" else role] = row | {"action": a}
        result.extend(out)
    return result


def interact(root, p, tr):
    control = root / "cold_input/control_query.json"
    pins = runtime_pins(root, p, tr, [queue_path(root), control, writer_path(root, p), *cold_state_paths(root, p)], derived=True)
    pins |= budget_paths(p)
    manifest = root / "cold_input/writeback_manifest.json"
    outputs = [manifest, root / "interaction_trace.json", root / "hot_ref.json", control_path(root), *dynamic_paths(root)]
    blocked = guard(root, p, pins, outputs)
    verify_paths(pins)
    reader = Reader(root, p, trained=True)
    assert_reader(reader, tr)
    adapters = writer_load(root, p, reader.model)
    require(U.adapter_digest(B.lora_tensors(adapters)) == tr["frozen"]["writer"], "Writer weights differ")
    queue = R.read(queue_path(root))
    decisions = {}
    with ExitStack() as stack:
        bank = StateBank(reader, root, p, stack, derived=True)
        with B.naked_base(adapters):
            for _, batch in R.batches(queue, reader.c["batch_size"]):
                signals = reader.signals([r["question"] for r in batch], [r["note"] for r in batch],
                                         lambda ii: bank.batch(batch, ii))
                decisions.update({r["iid"]: s for r, s in zip(batch, signals, strict=True)})
            wanted = {i for i, row in decisions.items() if "ASK_CLARIFY" in row["actions"].values()}
            generated = ask_questions(reader, queue, wanted)
        service = Simulator(root)
        stack.callback(service.close)
        exchanges = {i: service.ask(i, item["text"]) for i, item in generated.items()}
        controls = ("请问练习人的收件地点是哪里？", "请问另一人平时喝什么？", "练习人的收件地点是社区前台吗？")
        tests = [service.ask(-1, text) for text in controls]
        require([r["valid"] for r in tests] == [True, False, False], "Simulator positive/refusal/leak controls failed")
        signed = list(dict.fromkeys((r["note"], exchanges[r["iid"]][kind])
                                   for r in queue if r["iid"] in exchanges for kind in ("own", "donor")))
        signed += [("无", tests[0]["own"]), ("无", tests[0]["donor"]), ("无", tests[1]["own"])]
        updates = dict(zip(signed, write_turn(reader, signed), strict=True))
        controlled_notes = {key: updates["无", reply] for key, reply in
                            (("own", tests[0]["own"]), ("donor", tests[0]["donor"]), ("refusal", tests[1]["own"]))}
        held = dict(iid=-1, no_writeback="无", writeback=controlled_notes["own"]["text"],
                    donor_writeback=controlled_notes["donor"]["text"])
        notes = {policy: [] for policy in POLICIES}
        logs = []
        for q in queue:
            i, orig = q["iid"], q["note"]
            sig = decisions[i]
            exchange = exchanges.get(i)
            log = dict(iid=i, before=sig, prompt=clean_question(q["question"]) if exchange else None,
                       ask=generated.get(i), exchange=exchange, updates={})
            for policy in POLICIES:
                row = dict(iid=i, no_writeback=orig, writeback=orig, donor_writeback=orig)
                if sig["actions"][policy] == "ASK_CLARIFY":
                    own = updates[orig, exchange["own"]]
                    donor = updates[orig, exchange["donor"]]
                    row |= dict(writeback=own["text"], donor_writeback=donor["text"])
                    log["updates"][policy] = dict(own=own, donor=donor)
                notes[policy].append(row)
            logs.append(log)
        with B.naked_base(adapters):
            assert_reader(reader, tr)
            hot = post_predict(reader, bank, queue[:p["hot"]], notes)
            control_hot = post_predict(reader, bank, [R.read(control)], {p: [held] for p in POLICIES})[0]
    require(U.adapter_digest(B.lora_tensors(adapters)) == tr["frozen"]["writer"], "Writer changed during interaction")
    digests = {path.relative_to(root).as_posix(): R.emit(path, notes[policy])
               for path, policy in zip(dynamic_paths(root), POLICIES, strict=True)}
    digests[control_path(root).relative_to(root).as_posix()] = R.emit(control_path(root), held)
    R.emit(manifest, dict(pid=os.getpid(), sha256=digests))
    hot_sha = R.emit(root / "hot_ref.json", hot)
    R.emit(root / "interaction_trace.json", dict(pid=os.getpid(), blocked=blocked, frozen=tr["frozen"],
           inputs={str(k): v for k, v in pins.items()}, simulator_pid=service.proc.pid,
           simulator_controls=[dict(ask=a, response=s) for a, s in zip(controls, tests, strict=True)],
           writer_controls=controlled_notes, control_hot=control_hot, hot_sha256=hot_sha, rows=logs))
    print(f"INTERACT_OK: {len(queue)} cases; {len(wanted)} unique generated questions; {sum(x['valid'] for x in exchanges.values())} targeted", flush=True)


def cold_verify(root, p, tr):
    verify_queue, control = [root / f"cold_input/{name}.json" for name in ("verify_queue", "control_query")]
    files = [verify_queue, control, *cold_state_paths(root, p)]
    pins = runtime_pins(root, p, tr, files, derived=True)
    pins |= budget_paths(p)
    manifest = root / "cold_input/writeback_manifest.json"
    result = root / "cold_verify.json"
    paths = dynamic_paths(root)
    declared = [*paths, control_path(root)]
    blocked = guard(root, p, [*pins, manifest, *declared], [result])
    manifest_data = R.read(manifest)
    require(set(manifest_data["sha256"]) == {x.relative_to(root).as_posix() for x in declared}, "Cold note manifest differs")
    pins |= {root / key: value for key, value in manifest_data["sha256"].items()}
    verify_paths(pins)
    reader = Reader(root, p, trained=True)
    assert_reader(reader, tr)
    queue = R.read(verify_queue)
    notes = {policy: R.read(path) for policy, path in zip(POLICIES, paths, strict=True)}
    for policy, rows in notes.items():
        for q, r in zip(queue, rows, strict=True):
            require("note" not in q and set(r) == {"iid", *VARIANTS} and r["iid"] == q["iid"] and
                    all(V.fits(r[v]) for v in VARIANTS), f"Invalid persisted cold notes for {policy}")
    held = R.read(control_path(root))
    require(held["iid"] == -1 and set(held) == {"iid", *VARIANTS} and all(V.fits(held[v]) for v in VARIANTS),
            "Invalid controlled cold handoff")
    with ExitStack() as stack:
        bank = StateBank(reader, root, p, stack, derived=True)
        n = p["hot"]
        records = post_predict(reader, bank, queue[:n], notes) + post_predict(reader, bank, queue[n:], notes)
        control_cold = post_predict(reader, bank, [R.read(control)], {p: [held] for p in POLICIES})[0]
    R.emit(result, dict(pid=os.getpid(), producer=manifest_data["pid"], blocked=blocked, frozen=tr["frozen"],
                        inputs={str(k): v for k, v in pins.items()}, control_cold=control_cold, rows=records))
    print(f"COLD_VERIFY_OK: {len(records)}; private simulator answers and interaction trace blocked", flush=True)


def exact(a, gold):
    return bool(a is not None and S.normalize(a["text"]) == gold)


def static_cases(rows, meta):
    out = []
    for bank, raws in rows.items():
        for r, m in zip(raws, meta[bank], strict=True):
            require(r["qid"] == m["qid"] and r["row"] == m["row"], "Static prediction order mismatch")
            series = {}
            for method, a in r["actions"].items():
                hits = exact(outcome(r, a), m["gold"])
                answered = a != "ASK_CLARIFY"
                series |= {f"{method}/em": [int(hits), 1], f"{method}/coverage": [int(answered), 1],
                           f"{method}/selective": [int(hits), int(answered)],
                           f"{method}/revert": [int(a == "REVERT_NOTE"), 1]}
            out.append(dict(bank=bank, qid=m["qid"], cluster=m["row"]//2,
                            stratum=list(D.strata(bank, m)), values=series))
    return out


def risk_signals(pre):
    hm = pre.get("h_mem", math.inf)
    hn = math.inf if pre["empty"] else pre["h_note"]
    mem = pre.get("p_mem", 0.)
    return dict(min_entropy=min(hn, hm), symmetric=1-max(mem, 0. if pre["empty"] else pre["p_note"]),
                frozen_05b=1-max(mem, 0. if pre["empty"] else pre["p_old"]))


def interaction_cases(truth, traced, cold):
    out = []
    for t, log, retrieved in zip(truth, traced, cold, strict=True):
        require(t["iid"] == log["iid"] == retrieved["iid"], "Interaction order mismatch")
        pre, vals = log["before"], {}
        missing = t["missing"]
        for pol in POLICIES:
            a = pre["actions"][pol]
            asked = a == "ASK_CLARIFY"
            targeted = bool(asked and log["exchange"]["valid"])
            answered = not asked
            accepted_hit = exact(outcome(pre, a), t["gold"])
            available = not missing
            series = {
                "tar": (asked and missing, missing), "far": (asked and available, available),
                "selective": (accepted_hit, answered), "coverage": (answered, True),
                "targeted": (targeted, asked), "targeted_missing": (targeted and missing, missing),
                "revert": (a == "REVERT_NOTE", True),
                "accepted_noop": (targeted and log["updates"][pol]["own"]["noop_skip"], targeted),
            }
            data = retrieved["cases"][pol]
            for v in VARIANTS:
                for side in ("note", "dual"):
                    r = data[v]["target"]
                    pred = r["note_answer"] if side == "note" else outcome(r, r["action"])
                    own, donor = exact(pred, t["gold"]), exact(pred, t["donor_gold"])
                    series[f"{v}_{side}_recovery"] = (own and missing, missing)
                    series[f"{v}_{side}_targeted_recovery"] = (own and targeted and missing, targeted and missing)
                    series[f"{v}_{side}_donor"] = (donor and targeted and missing, targeted and missing)
                    if t["bystander_gold"] is not None:
                        b = data[v]["bystander"]
                        b0 = data["no_writeback"]["bystander"]
                        before = b0["note_answer"] if side == "note" else outcome(b0, b0["action"])
                        after = b["note_answer"] if side == "note" else outcome(b, b["action"])
                        known = exact(before, t["bystander_gold"])
                        keep = exact(after, t["bystander_gold"])
                        series[f"{v}_{side}_bystander"] = (keep, True)
                        series[f"{v}_{side}_retention"] = (known and keep, known)
            vals.update({f"{pol}/{k}": [int(x), int(y)] for k, (x, y) in series.items()})
        out.append(dict(bank=t["bank"], iid=t["iid"], scene=t["scene"], cluster=t["cluster"],
                        stratum=[t["shape"]], values=vals, missing=missing,
                        rescue=t["expected_mem_rescue"], risk=risk_signals(pre)))
    return out


def sample_groups(rows, dynamic):
    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[r["bank"]].append(r)
        if dynamic:
            groups[r["scene"]].append(r)
            groups[f"{r['bank']}/{r['scene']}"].append(r)
            if r["scene"] == CASES[3]:
                groups[r["bank"] + ("/verified_rescue" if r["rescue"] else "/other_available")].append(r)
    return groups


def contrast_names(dynamic):
    if not dynamic:
        return [(method+"/em", "05b_router/em") for method in ("safety_only_05b", "safety_only_sym", *POLICIES)] + [
            (m+"/em", "05b_entropy/em") for m in ("safety_only_05b", "safety_only_sym")]
    pairs = [(f"{p}/{metric}", f"{POLICIES[0]}/{metric}") for p in POLICIES[1:] for metric in ("tar", "far", "selective")]
    for p, view in product(POLICIES, ("note", "dual")):
        for a, b, m in (("writeback", "no_writeback", "recovery"), ("writeback", "no_writeback", "targeted_recovery"),
                        ("donor_writeback", "no_writeback", "donor"), ("writeback", "donor_writeback", "recovery"),
                        ("writeback", "no_writeback", "bystander")):
            pairs.append((f"{p}/{a}_{view}_{m}", f"{p}/{b}_{view}_{m}"))
    return pairs


def stats(rows, dynamic):
    results = {}
    for name, data in sample_groups(rows, dynamic).items():
        columns = sorted(set().union(*(r["values"] for r in data)))
        strata = defaultdict(lambda: defaultdict(list))
        for r in data:
            strata[r["bank"], *r["stratum"]][r["cluster"]].append(r)
        draws = np.zeros((BOOT["draws"], len(columns), 2), dtype=np.int32)
        totals = np.zeros((len(columns), 2), dtype=np.int32)
        rng = np.random.default_rng(BOOT["seed"])
        for _, clusters in sorted(strata.items()):
            counts = np.asarray([np.asarray([[r["values"].get(k, [0, 0]) for k in columns] for r in v]).sum(0)
                                 for _, v in sorted(clusters.items())], dtype=np.int32)
            totals += counts.sum(0)
            choice = rng.integers(len(counts), size=(BOOT["draws"], len(counts)), dtype=np.int32)
            for j in range(len(counts)):
                draws += counts[choice[:, j]]
        ratios = np.divide(draws[:, :, 0], draws[:, :, 1], out=np.full(draws.shape[:2], np.nan),
                           where=draws[:, :, 1] != 0)

        def ci(arr):
            finite = arr[np.isfinite(arr)]
            return np.quantile(finite, [.025, .975]).tolist() if len(finite) else None

        values = {k: dict(n=int(d), hits=int(n), rate=float(n/d) if d else None, ci95=ci(ratios[:, i]))
                  for i, (k, (n, d)) in enumerate(zip(columns, totals, strict=True))}
        contrasts = {}
        for a, b in contrast_names(dynamic):
            if a in values and b in values:
                va, vb = values[a]["rate"], values[b]["rate"]
                contrasts[f"{a} - {b}"] = dict(delta=va-vb if va is not None and vb is not None else None,
                                              ci95=ci(ratios[:, columns.index(a)]-ratios[:, columns.index(b)]))
        result = dict(n=len(data), values=values, contrasts=contrasts)
        if dynamic:
            result["abstention"] = {k: D.missing_metrics([int(r["missing"]) for r in data], [r["risk"][k] for r in data])
                                    for k in ("min_entropy", "symmetric", "frozen_05b")}
        results[name] = result
    return results


def parity(a, b, tol):
    def diff(x, y):
        if isinstance(x, dict) and isinstance(y, dict) and x.keys() == y.keys():
            return max((diff(x[k], y[k]) for k in x), default=0.)
        if type(x) is float and type(y) is float:
            return abs(x-y)
        return 0. if x == y else math.inf

    errors = [diff(x, y) for x, y in zip(a, b, strict=True)]
    require(all(e <= tol for e in errors), f"Hot/cold mismatch, max={max(errors)}")
    return dict(n=len(errors), matched=len(errors), max_abs_score_diff=max(errors))


def score(root, p, tr):
    names = ("static.json", "interaction_trace.json", "cold_verify.json", "hot_ref.json")
    st, inter, cold, hot = [R.read(root / name) for name in names]
    gold = R.read(root / "private/interaction_truth.json")
    meta = B.case_metadata(source_root(root, p))
    h = parity(hot, cold["rows"][:p["hot"]], p["score_tol"])
    cases = dict(static={w: static_cases(rows, meta) for w, rows in st["rows"].items()},
                 dynamic=interaction_cases(gold, inter["rows"], cold["rows"]))
    stat = {w: stats(rows, False) for w, rows in cases["static"].items()}
    result = dict(static=stat, dynamic=stats(cases["dynamic"], True), hot_cold=h, bootstrap=BOOT,
                  control_hot_cold=parity([inter["control_hot"]], [cold["control_cold"]], p["score_tol"]))
    primary = ("cap_4topic", "cap_6topic", "unseen_topics", "casual_open", U.B4)
    result["no_drop_check"] = {w: {method: {b: stat[w][b]["contrasts"][method+"/em - 05b_router/em"]["delta"] >= 0
                                               for b in banks}
                                  for method in ("safety_only_05b", "safety_only_sym")}
                               for w, banks in (("primary", primary), ("transfer", (U.B4,)))}
    result["sha256"] = R.hashes(root, [root / k for k in names])
    result["sha256"]["case_scores.json"] = R.emit(root / "case_scores.json", cases)
    R.emit(root / "result.json", result)
    print(f"SCORE_OK: {h['matched']}/{h['n']} hot/cold, max={h['max_abs_score_diff']}; paired CIs and abstention metrics", flush=True)


def main():
    R.libraries()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", *PHASES, "score", "simulate"))
    parser.add_argument("--run-dir", type=Path, required=True)
    for key, default in DEFAULTS.items():
        parser.add_argument("--" + key.replace("_", "-"), dest=key, default=default,
                            **({"action": "store_true"} if isinstance(default, bool) else {"type": type(default)}))
    args = parser.parse_args()
    root = args.run_dir.resolve()
    require(root.parent == R.ROOT / "runs" and root not in {SOURCE_05, D.ARCHIVED_RUN,
            *(D.source_paths(k) for k in D.SOURCE_PINS)}, "Choose a fresh direct child of runs")
    if args.phase == "prepare":
        c = {k: getattr(args, k) for k in DEFAULTS}
        require(c["device"] == ("cpu" if c["tiny"] else "cuda") and c["mem_pos"] >= 6 and c["mem_pos"] % 6 == 0 and
                c["candidate_pairs"] >= 4 and all(v > 0 for v in c.values() if type(v) is int), "Invalid 06 configuration")
        if c["tiny"]:
            c["max_new_tokens"] = min(3, c["max_new_tokens"])
            c["ask_tokens"] = min(12, c["ask_tokens"])
            torch.set_num_threads(1)
        c |= dict(dtype="bfloat16", eval_batch_size=c["batch_size"])
        prepare(root, c)
        return
    verify_paths({root / "protocol.json": prepared_hash(root, "protocol.json")})
    p = R.read(root / "protocol.json")
    require(p["experiment"] == "1.7B-06" and p["scripts"] == script_hashes(), "Protocol or script changed")
    if p["config"]["tiny"]:
        torch.set_num_threads(1)
    if args.phase in ("train", "simulate"):
        (train if args.phase == "train" else simulate)(root, p)
        return
    tr = R.read(root / "train_summary.json")
    {"eval-static": eval_static, "interact-writeback": interact, "cold-verify": cold_verify, "score": score}[args.phase](root, p, tr)


if __name__ == "__main__":
    main()
