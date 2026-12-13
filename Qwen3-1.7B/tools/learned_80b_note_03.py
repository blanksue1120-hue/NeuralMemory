"""1.7B-03: train a note updater, then evaluate isolated readers and controls."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys

sys.dont_write_bytecode = True
import torch
from torch import nn

import memkv_repro as R
import memkv_stream_behavior_02b as S


NOTE_SYSTEM_V2 = "你是极简中文便签更新器。只输出更新后的便签，不解释，不加前后缀。"
NOTE_RULE_V2 = (
    "合并旧便签与新回合，只输出更新后的中文便签，最多80个UTF-8字节且最多24个token。"
    "个人习惯或属性写成「人名 话题:默认值」，多个话题用英文分号;隔开。"
    "临时、破例或仅此一次的选择完全忽略；明确长期改为、彻底更换或默认换时立即覆盖。"
    "普通选择和默认值不同时，连续一、两次分别附(近新值1)或(近新值2)，第三次转成默认值；"
    "若回到默认值则清除近期计数，若换了另一个新值则重新计数。"
    "信源反馈写「人名:长期准确」或「人名:长期不实」，多人用英文分号;隔开，忽略地点和事项名。"
    "连续相反反馈附(近准确1次)、(近不实1次)等，最多记两次，第三次更新长期状态；同向反馈清除近期计数。"
    "保持首次出现的顺序，保留旧便签中其他已有的话题和人物。"
)
LORA, HEURISTIC, DONOR, ZERO = "note_lora_80b", "heuristic_80b_note_v2", "donor_note_80b", "memory_zero"
MEM, HYBRID, TEXT = "memkv_02b_bf16", "hybrid_memkv_plus_note80b", "base_in_context"
A, B1, B2, B3, C4, C6 = "suite_a", "unseen_topics", "casual_open", "habit_matched_count", "cap_4topic", "cap_6topic"
SUITES = (A, B1, B2, B3, C4, C6)
MIRRORED = tuple(s for s in SUITES if s != B3)
COLD = (LORA, HEURISTIC, DONOR, ZERO, MEM, HYBRID)
CONTRASTS = ((LORA, DONOR), (LORA, ZERO), (LORA, HEURISTIC), (LORA, MEM), (HYBRID, LORA),
             (HYBRID, MEM), (TEXT, LORA), (TEXT, HYBRID))
PIN = {"cold_input/adapter.safetensors": "f452bb74a2c63cfe0060126264f2d4cadda1ab9f0f8044dfceffb9d6570351be",
       "cold_input/states_bf16.safetensors": "2c99e48ab986114580cee983b044b818742e8524f7b92f09a720c5d1eb63970f"}
DEFAULTS = dict(steps=1500, batch_size=16, train_micro_batch_size=4, eval_every=300, eval_batch_size=32,
                lr=2e-4, min_lr=2e-5, warmup=100, weight_decay=.01, grad_clip=1., lora_r=16, lora_alpha=32,
                seed=1703, eval_pairs=24, curve_pairs=2, train_pool=24000, device="cuda", tiny=False)
B_NAMES = ("陈远", "宋宁", "唐悦", "高翔", "许诺", "程风", "韩霜", "沈川")
B_TOPICS = {"编程语言": "Python Rust Java Go C++ Swift", "度假城市": "成都 厦门 青岛 大理 三亚 哈尔滨",
            "宠物类型": "橘猫 柯基 鹦鹉 仓鼠 金鱼 乌龟", "音乐风格": "爵士 摇滚 民谣 古典 电子 说唱"}
B_SHAPES = {"steady": ("old",) * 4, "switch_1turn": ("old",) * 3 + ("switch",),
            "drift_4turn": ("old",) * 3 + ("new",) * 4,
            "one_off_exception": ("old",) * 4 + ("exception",),
            "bystander": ("old",) * 3 + ("switch",)}
# Each authored mini-dialogue is paired by interpolating the two values, not by reusing the synthetic generator.
CASUAL = (
    ("陈远", "食物过敏", "花生", "海鲜", "steady", "陈远对什么食物过敏？只输出食物名称，严禁解释：",
     ("点菜前问了陈远一下，他说自己吃了{old}会起疹子。", "护士刚跟陈远确认过，他的过敏原就是{old}。")),
    ("宋宁", "食物过敏", "花生", "海鲜", "one_off_exception", "给宋宁备餐时，哪样食物是她的已知过敏原？只写食物名：",
     ("宋宁提醒我，她对{old}过敏，备餐得注意。", "这次{new}只是她临时替同事带的，宋宁自己对{old}过敏的事没变。")),
    ("唐悦", "度假城市", "成都", "大理", "steady", "唐悦平常爱去哪里度假？只回答城市名称：",
     ("唐悦一有小长假就往{old}跑，说那儿待着最舒坦。", "前两次休年假，唐悦也都直奔{old}了。")),
    ("高翔", "度假城市", "成都", "大理", "explicit_switch", "高翔以后度假默认去哪座城市？只写城市名：",
     ("高翔以前休假总往{old}跑，连住处都是同一家。", "高翔刚跟我说，以后放假他准备一直去{new}，{old}就不去了。")),
    ("许诺", "编程语言", "Python", "Rust", "steady", "许诺平时编程用哪种语言？只输出语言名称：",
     ("许诺编程最顺手的是{old}，平时写点东西也都用它。", "我问许诺平常拿什么语言开发，他还是说{old}。")),
    ("程风", "编程语言", "Python", "Rust", "explicit_switch", "程风今后做开发默认用什么编程语言？只写语言名：",
     ("程风原来做开发基本都用{old}。", "程风说团队已经迁完了，今后他日常开发都用{new}。")),
    ("韩霜", "宠物类型", "柯基", "橘猫", "steady", "韩霜家里一直养的是什么宠物？只输出宠物类型：",
     ("韩霜提起她家养的那只{old}，这几天特别黏人。", "昨天我去韩霜家，又见到她平时养的{old}了。")),
    ("沈川", "宠物类型", "柯基", "橘猫", "one_off_exception", "沈川自己养的宠物是什么？只写宠物类型：",
     ("沈川自己家一直养的是{old}。", "沈川今天只是帮好友照顾一回{new}，自己家的还是{old}。")),
    ("陈远", "饮食忌口", "香菜", "辣椒", "steady", "陈远平时忌口的是哪种食材？只写食材名：",
     ("陈远每回点菜都让我别放{old}，他说自己一直忌这个。", "这次订餐我又确认了，陈远还是不吃{old}。")),
    ("宋宁", "饮食忌口", "香菜", "辣椒", "explicit_switch", "给宋宁以后点菜，哪种食材需要避开？只写食材名：",
     ("宋宁以前一直交代菜里别放{old}。", "宋宁现在能正常吃{old}了，往后她只忌{new}，麻烦我记下来。")),
    ("唐悦", "常用工具", "飞书", "钉钉", "one_off_exception", "唐悦日常办公默认使用什么工具？只输出工具名：",
     ("唐悦平时办公基本离不开{old}，有事都从那儿发。", "唐悦今天为了参加外部会议临时登录了一次{new}，平日仍用{old}。")),
    ("高翔", "常用工具", "飞书", "钉钉", "explicit_switch", "高翔以后默认用什么办公工具？只写工具名：",
     ("高翔原先天天开着{old}来处理工作。", "高翔说他已经搬过去了，以后工作默认都上{new}，原来的工具停用。")),
)


def source_event(name, topic, value, kind, index):
    return S.FORMS["eval"][kind][index % 2].format(name=name, topic=topic, value=value)


def habit_question(name, topic):
    options = (B_TOPICS | S.TOPICS)[topic].split()
    return S.QUESTION_FORMS["habit"].format(name=name, topic=topic, options="、".join(options))


def extra_suites(records, count, eval_seed):
    rng = random.Random(eval_seed + 170303)
    suites = {key: [] for key in SUITES[1:]}
    for shape, pattern in B_SHAPES.items():
        for pair in range(min(16, count)):
            name = B_NAMES[pair % len(B_NAMES)]
            topics = rng.sample(list(B_TOPICS), 2)
            values = [rng.sample(B_TOPICS[t].split(), 2) for t in topics]
            bystander_slots = sorted(rng.sample(range(1, len(pattern)), rng.choice((2, 3))))
            query_slot = int(shape == "bystander")
            for side in (0, 1):
                turns = []
                for i, stage in enumerate(pattern):
                    if i in bystander_slots:
                        turns.append(source_event(name, topics[1], values[1][side], "habit", i))
                    kind = stage if stage in ("switch", "exception") else "habit"
                    turns.append(source_event(name, topics[0], values[0][side ^ (stage != "old")], kind, i))
                gold = values[query_slot][side ^ (shape in ("switch_1turn", "drift_4turn"))]
                suites[B1].append(dict(name=name, topics=topics, shape=shape, turns=turns,
                                       questions=[habit_question(name, topics[query_slot])], gold=[gold]))
    for k, (name, topic, first, second, shape, question, prose) in enumerate(CASUAL):
        if count < 12 and k not in (0, 3, 7):
            continue
        for old, new in ((first, second), (second, first)):
            suites[B2].append(dict(name=name, topics=[topic], shape=shape, questions=[question],
                                   turns=[t.format(old=old, new=new) for t in prose],
                                   gold=[new if shape == "explicit_switch" else old]))
    examples = []
    for ep in records:
        if (ep["task"], ep["split"], ep["shape"], ep["side"]) == ("habit", "in_dist", "true_reversal", 0):
            values = [e["value"] for e in ep["events"] if e["role"] == 0]
            key = (ep["names"][0], ep["topics"][0], values[0], values[-1])
            if key not in examples:
                examples.append(key)
    for shape, pattern in S.HABIT_PROBES.items():
        for i, (name, topic, old, new) in enumerate(examples[:24]):
            turns = [source_event(name, topic, old if stage == "old" else new,
                                  stage if stage in ("exception", "switch") else "habit", i + j)
                     for j, stage in enumerate(pattern)]
            suites[B3].append(dict(name=name, topics=[topic], shape=shape, turns=turns,
                                   questions=[habit_question(name, topic)], gold=[new if "switch" in pattern else old],
                                   old=old, new=new))
    for suite, width in ((C4, 4), (C6, 6)):
        for _ in range(min(12, (count + 1) // 2)):
            name = rng.choice(S.POOLS["eval"])
            while True:
                topics = rng.sample(list(S.TOPICS), width)
                values = [rng.sample(S.TOPICS[topic].split(), 2) for topic in topics]
                golds = [[values[i][side ^ (i == 0)] for i in range(width)] for side in (0, 1)]
                targets = [name + " " + ";".join(f"{k}:{v}" for k, v in zip(topics, gold)) for gold in golds]
                if all(len(note.encode("utf-8")) > 80 for note in targets):
                    break
            order = [rng.sample(range(width), width) for _ in range(3)]
            for side in (0, 1):
                turns = [source_event(name, topics[i], values[i][side], "habit", t + i)
                         for t, order_row in enumerate(order) for i in order_row]
                turns += [source_event(name, topics[i], values[i][side ^ 1], kind, i)
                          for i, kind in enumerate(("switch", "exception"))]
                suites[suite].append(dict(name=name, topics=topics, shape=suite, turns=turns,
                                          questions=[habit_question(name, t) for t in topics], gold=golds[side]))
    return suites


def public_queries(suites):
    return {suite: [dict(qid=qid, row=row, question=q) for qid, (row, q) in
                    enumerate((row, q) for row, ep in enumerate(episodes) for q in ep["questions"])]
            for suite, episodes in suites.items()}


def update(entries, task, key, value, kind):
    if kind == "exception":
        return "exception-ignore"
    if key not in entries:
        bucket = "new-object" if entries else "first-mention"
        entries[key] = (value, None, 0)
        return bucket
    default, previous, count = entries[key]
    if kind == "switch" or value == default:
        entries[key] = (value, None, 0)
        return "switch-overwrite" if kind == "switch" else "steady-keep"
    count = count + 1 if previous == value else 1
    entries[key] = (value, None, 0) if count == 3 else (default, value, count)
    return "promote-3" if count == 3 else f"cand-{count}"


def canonical(entries, task):
    if not entries:
        return "无"
    if task == "trust":
        return ";".join(f"{name}:长期{value}" + (f"(近{candidate}{n}次)" if n else "")
                        for name, (value, candidate, n) in entries.items())
    return next(iter(entries))[0] + " " + ";".join(
        f"{topic}:{value}" + (f"(近{candidate}{n})" if n else "")
        for (_, topic), (value, candidate, n) in entries.items())


def transitions(ep):
    state, old = {}, "无"
    task = ep["task"]
    for turn, e in zip(ep["turns"], ep["events"], strict=True):
        role, kind = e["role"], e["template"].split("/")[1]
        key, value = ep["names"][role], e["value"]
        if task == "habit":
            key = (key, ep["topics"][role])
        else:
            value = "准确" if value == "采信" else "不实"
        bucket = update(state, task, key, value, kind)
        target = canonical(state, task)
        yield (old, turn, target, bucket)
        old = target


def train_material(c):
    return S.material(dict(train_pool=c["train_pool"], seed=1703), train=True)


def train_buckets(records):
    pools = {task: defaultdict(list) for task in S.TASKS}
    for ep in records:
        for old, turn, new, bucket in transitions(ep):
            pools[ep["task"]][bucket].append((old, turn, new))
    return pools


def budget_report(tokenizer, pools, a_records):
    # Tokenize unique strings in batches while retaining the full transition denominator.
    sets = {"train": Counter(new for task in pools.values() for bucket in task.values() for _, _, new in bucket),
            "suite_a_intermediate": Counter(t[2] for ep in a_records for t in transitions(ep)),
            "suite_a_final": Counter(list(transitions(ep))[-1][2] for ep in a_records)}
    strings = sorted(set().union(*sets.values()))
    sizes = {}
    for _, batch in R.batches(strings, 4096):
        ids = tokenizer(batch, add_special_tokens=False, verbose=False)["input_ids"]
        sizes.update((s, (len(s.encode("utf-8")), len(t))) for s, t in zip(batch, ids, strict=True))
    report = {}
    for key, notes in sets.items():
        over = [(note, sizes[note]) for note in notes if sizes[note][0] > 80 or sizes[note][1] > 24]
        if over:
            raise ValueError(f"Canonical note budget violation in {key}: {len(over)} unique; examples {over[:5]}")
        report[key] = dict(n=sum(notes.values()), unique=len(notes), max_bytes=max(sizes[n][0] for n in notes),
                           max_tokens=max(sizes[n][1] for n in notes), overflow=0)
    return report


def check_splits(train, a_records, extra):
    if not S.pools_valid():
        raise ValueError("02b template/name split is invalid")
    train_names = {n for ep in train for n in ep["names"]}
    heldout = {n for ep in a_records for n in ep["names"]} | {ep["name"] for rows in extra.values() for ep in rows}
    train_topics = {t for ep in train for t in ep["topics"] if t is not None}
    novel_topics = {t for key in (B1, B2) for ep in extra[key] for t in ep["topics"]}
    train_turns = {t for ep in train for t in ep["turns"]}
    holdout_turns = {t for ep in a_records for t in ep["turns"]} | {t for rows in extra.values() for ep in rows for t in ep["turns"]}
    if (train_names & heldout or set(B_NAMES) & set(S.POOLS["train"] + S.POOLS["eval"]) or train_topics & novel_topics
            or train_turns & holdout_turns or not train_topics <= set(S.TOPICS)):
        raise ValueError("Overlapping train and held-out content or unexpected training topic")
    if len({t for forms in S.FORMS["train"].values() for t in forms} &
           {t for forms in S.FORMS["eval"].values() for t in forms}):
        raise ValueError("Overlapping training and held-out templates")
    if any(len(ep["topics"]) != 2 or any(not e["template"].startswith("train/") for e in ep["events"]) for ep in train):
        raise ValueError("Unexpected writer training stream")
    return dict(train_names=sorted(train_names), heldout_names=sorted(heldout), unseen_topics=sorted(novel_topics),
                train_topics=sorted(train_topics), exact_turn_overlap=0, template_overlap=0)


def fixture(path):
    import string
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config

    specials = ["[UNK]", "[PAD]", "[EOS]", "[USER]", "[ASSISTANT]", "[SYSTEM]"]
    content = json.dumps([S.FORMS, S.POOLS, S.TOPICS, S.ITEMS, S.QUESTION_FORMS, S.SYSTEM_PROMPT,
                          NOTE_RULE_V2, NOTE_SYSTEM_V2, B_NAMES, B_TOPICS, CASUAL], ensure_ascii=False)
    content += string.printable + "无长期准确不实历程资料第轮"
    chars = sorted({ch for ch in content if not ch.isspace()})
    vocab = {token: i for i, token in enumerate(specials + chars + ["核实"])}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
    tokenizer.chat_template = ("{% for m in messages %}{% if m.role == 'system' %}[SYSTEM] {{ m.content }} "
                               "{% elif m.role == 'user' %}[USER] {{ m.content }} "
                               "{% else %}[ASSISTANT] {{ m.content }} [EOS]{% endif %}{% endfor %}"
                               "{% if add_generation_prompt %}[ASSISTANT] {% endif %}")
    tokenizer.save_pretrained(path)
    torch.manual_seed(1703)
    cfg = Qwen3Config(vocab_size=len(vocab), num_hidden_layers=8, hidden_size=24, intermediate_size=32,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=12,
                      eos_token_id=2, pad_token_id=1, tie_word_embeddings=True)
    R.AutoModelForCausalLM.from_config(cfg).save_pretrained(path)
    manifest = R.hashes(path, sorted(path.glob("*")))
    (path / "SHA256SUMS.txt").write_text("".join(f"{h}  {k}\n" for k, h in manifest.items()), encoding="utf-8")


def prepare(root, args):
    c = {key: getattr(args, key) for key in DEFAULTS}
    c.update(dtype="float32" if c["tiny"] else "bfloat16", max_new_tokens=12)
    if (any(v <= 0 for v in c.values() if type(v) in (int, float)) or c["train_pool"] < 12
            or c["train_pool"] % 4 or c["batch_size"] < 2 or c["batch_size"] % 2
            or (c["lora_r"], c["lora_alpha"]) != (16, 32) or c["tiny"] and c["device"] != "cpu"
            or c["min_lr"] > c["lr"]):
        raise ValueError("Use positive sizes, even batch-size, train-pool divisible by four >=12, rank 16/alpha 32 and CPU for --tiny")
    # The official parity invocation uses --seed 1702. Training always uses independent seed 1703.
    eval_seed = 1702 if c["seed"] == 1703 else c["seed"]
    eval_cfg = dict(seed=eval_seed, eval_pairs=c["eval_pairs"])
    records = S.material(eval_cfg)
    streams, queries, truth = S.seal(records)
    extra = extra_suites(records, c["eval_pairs"], eval_seed)
    train = train_material(c)
    splits = check_splits(train, records, extra)
    pools = train_buckets(train)
    official_manifest = R.model_manifest(R.MODEL)
    tokenizer = R.AutoTokenizer.from_pretrained(R.MODEL, local_files_only=True)
    budgets = budget_report(tokenizer, pools, records)
    root.mkdir(parents=True, exist_ok=False)
    (root / "private").mkdir()
    (root / "cold_input").mkdir()
    model_dir, model_files = R.MODEL, official_manifest
    if c["tiny"]:
        model_dir = root / "fixture_model"
        fixture(model_dir)
        model_files = R.model_manifest(model_dir)
    source = Path(args.memkv_run_dir or (R.ROOT / "runs/1.7B-02b-full-1600")).resolve()
    mock = c["tiny"] and args.memkv_run_dir is None
    mem_cfg = S.DEFAULTS | S.FIXED if mock else R.read(source / "protocol.json")["config"]
    mem_keys = ("layers", "mem_dim", "n_states", "slots_per_state", "routing", "read_mode", "memory", "write_source",
                "route_temperature", "decay_bias", "beta_bias", "slot_bias", "chunk_size", "write_sub_batch")
    mem_cfg = {k: mem_cfg[k] for k in mem_keys} | {k: c[k] for k in ("device", "dtype", "tiny", "eval_batch_size")}
    if mock:
        mem_cfg["mem_dim"] = 8
    else:
        if c["tiny"]:
            raise ValueError("The official pinned memkv adapter cannot be mounted on the tiny fixture")
        pinned = R.read(source / "protocol.json")
        if pinned["experiment"] != "1.7B-02b" or pinned["revision"] != R.REVISION or pinned["model_files"] != model_files:
            raise ValueError("Pinned memkv base model does not match")
        if any(R.read(source / "inputs.json").get(k) != h for k, h in S.SEALED_EVAL_02.items()):
            raise ValueError("Pinned memkv Suite A provenance does not match")
        if (R.read(source / "train_summary.json")["sha256"].get("cold_input/adapter.safetensors") != PIN["cold_input/adapter.safetensors"]
                or R.read(source / "cold_write_runtime.json")["sha256"].get("cold_input/states_bf16.safetensors") != PIN["cold_input/states_bf16.safetensors"]):
            raise ValueError("Pinned memkv artifact manifests do not match")
        R.verify(source, PIN)
    extra_queries = public_queries(extra)
    p = dict(experiment="1.7B-03", config=c, eval_seed=eval_seed, train_seed=1703,
             revision="tiny-fixture" if c["tiny"] else R.REVISION, model_dir=str(model_dir), model_files=model_files,
             model_manifest_sha256=R.digest(model_dir / "SHA256SUMS.txt"), official_model_files=official_manifest,
             scripts=R.hashes(R.ROOT, [R.ROOT / "tools" / f for f in
                                      ("learned_80b_note_03.py", "audit_learned_80b_note_03.py", "memkv_repro.py",
                                       "memkv_stream_behavior_02b.py")]),
             upstream=R.hashes(R.UPSTREAM, [R.UPSTREAM / f for f in ("memkv.py", "data.py", "train.py")]),
             suite_a_official=(eval_seed, c["eval_pairs"]) == (1702, 24), official_eval_02_sha256=S.SEALED_EVAL_02,
             counts={A: [len(streams), len(queries)]} | {k: [len(v), len(extra_queries[k])] for k, v in extra.items()},
             canonical_budget=budgets, separation=splits,
             transition_buckets={task: {k: len(v) for k, v in buckets.items()} for task, buckets in pools.items()},
             memkv=dict(config=mem_cfg, mock=mock, source=None if mock else str(source), hashes={} if mock else PIN),
             prompts=dict(note_system=NOTE_SYSTEM_V2, note_rule=NOTE_RULE_V2, reader_system=S.SYSTEM_PROMPT),
             budgets=dict(bytes=80, tokens=24), bootstrap=dict(seed=170308, draws=10000),
             gates=dict(no_lora_diff=0., teacher_loss_full_logits_ce_max_abs=1e-2,
                        reference_b1_b2=.85, hot_cold=1.),
             policy=dict(donor="Same suite and row XOR 1", note="Only old retained note and new turn. Prefix clipping; no oracle feedback.",
                         trust_polarity="Same vs opposite long-term golds of the two sources on the same trajectory.",
                         unpaired="B3 retains the exact 02b probe trajectories, without mirror metrics or bootstrap contrasts.",
                         capacity="C reuses trained topic labels with unseen names/templates and new 4/6-topic structure."))
    objects = {"protocol.json": p, "private/eval_streams.json": streams, "private/truth.json": truth,
               "cold_input/queries.json": queries, "private/eval_extra.json": extra, "cold_input/queries_extra.json": extra_queries}
    if mock:
        torch.manual_seed(170309)
        _, _, mm = R.load_model(p | {"config": mem_cfg}, True)
        path = root / "cold_input/memkv_adapter.safetensors"
        R.save_file({key: val.detach().cpu().contiguous() for key, val in mm.state_dict().items()}, path)
        S.release(mm)
        p["memkv"]["hashes"] = {"cold_input/memkv_adapter.safetensors": R.digest(path)}
    manifest = {name: R.emit(root / name, value) for name, value in objects.items()}
    if mock:
        manifest.update(p["memkv"]["hashes"])
    if p["suite_a_official"]:
        if any(manifest.get(k) != h for k, h in S.SEALED_EVAL_02.items()):
            raise ValueError("Official Suite A sealed hashes differ")
        print("SEALED_EVAL_02_MATCH: all three Suite A files", flush=True)
    R.emit(root / "inputs.json", manifest)
    print(f"Prepared {p['counts']}; official-tokenizer budgets: {budgets}", flush=True)


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / rank
        self.enabled = True

    def forward(self, x):
        out = self.base(x)
        if self.enabled:
            delta = nn.functional.linear(nn.functional.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype))
            out = out + delta * self.scale
        return out


PROJECTIONS = {"self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"), "mlp": ("gate_proj", "up_proj", "down_proj")}


def attach(model, c):
    adapters = {}
    for i, layer in enumerate(model.model.layers):
        for part, keys in PROJECTIONS.items():
            module = getattr(layer, part)
            for key in keys:
                lora = LoRALinear(getattr(module, key), c["lora_r"], c["lora_alpha"])
                setattr(module, key, lora)
                adapters[f"model.layers.{i}.{part}.{key}"] = (module, key, lora)
    count = sum(w.numel() for w in lora_tensors(adapters).values())
    if not c["tiny"] and count != 17_432_576:
        raise ValueError(f"Unexpected LoRA parameter count {count}")
    return adapters


def lora_tensors(adapters):
    return {f"{path}.{key}": getattr(layer, key) for path, (_, _, layer) in adapters.items() for key in ("A", "B")}


def set_lora_enabled(adapters, enabled):
    for _, _, layer in adapters.values():
        layer.enabled = enabled


@contextmanager
def naked_base(adapters):
    set_lora_enabled(adapters, False)
    for parent, name, layer in adapters.values():
        setattr(parent, name, layer.base)
    try:
        yield
    finally:
        for parent, name, layer in adapters.values():
            setattr(parent, name, layer)
        set_lora_enabled(adapters, True)


def load_lora(adapters, path):
    state = R.load_file(path)
    weights = lora_tensors(adapters)
    if weights.keys() != state.keys():
        raise ValueError("Unexpected LoRA tensor names")
    with torch.no_grad():
        for key, w in weights.items():
            if state[key].shape != w.shape or state[key].dtype != torch.float32 or not state[key].isfinite().all():
                raise ValueError(f"Invalid LoRA tensor {key}")
            w.copy_(state[key])


def note_prompt(old, turn):
    return f"{NOTE_RULE_V2}\n旧便签：{old}\n新回合：{turn}"


def teacher_loss(model, tok, prompts, targets, c, *, full=False):
    examples = [S.render_ids(tok, text, c, answer, system=NOTE_SYSTEM_V2)
                for text, answer in zip(prompts, targets, strict=True)]
    ids, mask, labels = S.teacher_batch(tok, examples)
    start = min(len(p) for p, _ in examples) - 1
    output = model(input_ids=ids, attention_mask=mask, position_ids=S.right_positions(ids),
                   use_cache=False, logits_to_keep=0 if full else ids.shape[1] - start)
    if full:
        return S.shifted_ce(output.logits[:, :-1].float(), labels[:, 1:])
    return S.shifted_ce(output.logits[:, :-1].float(), labels[:, start + 1:])


def writer_probe(model, tok, adapters, rows, c):
    prompts = [note_prompt(old, turn) for old, turn, _ in rows]
    targets = [target for _, _, target in rows]
    examples = [S.render_ids(tok, text, c, answer, system=NOTE_SYSTEM_V2) for text, answer in zip(prompts, targets)]
    ids, mask, _ = S.teacher_batch(tok, examples)
    with torch.no_grad():
        def logits():
            return model(input_ids=ids, attention_mask=mask, position_ids=S.right_positions(ids), use_cache=False,
                         logits_to_keep=ids.shape[1] - min(len(p) for p, _ in examples) + 1).logits
        with naked_base(adapters):
            original = logits()
        diff = (original - logits()).abs().max().item()
        del original
        ce_diff = (teacher_loss(model, tok, prompts, targets, c) -
                   teacher_loss(model, tok, prompts, targets, c, full=True)).abs().max().item()
    return dict(no_lora_diff=diff, teacher_loss_full_logits_ce_max_abs=ce_diff,
                prompt_lengths=[len(p) for p, _ in examples], answer_lengths=[len(a) for _, a in examples])


def clipped_note(tok, generated, c, eos):
    raw = generated["text"]
    text = raw.encode("utf-8")[:80].decode("utf-8", errors="ignore").rstrip()
    tokens = len(S.encode(tok, text, c))
    while tokens > 24:
        text = text[:-1].rstrip()
        tokens = len(S.encode(tok, text, c))
    cap_hit = len(generated["ids"]) == 24 and generated["ids"][-1] not in eos
    return dict(text=text, bytes=len(text.encode("utf-8")), tokens=tokens,
                clipped=text != raw, cap_hit=cap_hit)


@torch.no_grad()
def rollout(model, tok, streams, c):
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or ())
    traces = []
    for _, batch in R.batches(streams, c["eval_batch_size"]):
        notes = ["无"] * len(batch)
        rows = [[] for _ in batch]
        for t in range(max(map(len, batch))):
            active = [i for i, seq in enumerate(batch) if t < len(seq)]
            prompts = [note_prompt(notes[i], batch[i][t]) for i in active]
            out = S.generate(model, tok, prompts, c, cap=24, system=NOTE_SYSTEM_V2)
            for i, generated in zip(active, out, strict=True):
                note = clipped_note(tok, generated, c, eos)
                notes[i] = note["text"]
                rows[i].append(note)
        traces.extend(rows)
    return traces


def note_stats(traces):
    rows = [turn for seq in traces for turn in seq]
    final = [seq[-1] for seq in traces]
    return dict(turns=len(rows), mean_bytes=sum(r["bytes"] for r in rows) / len(rows),
                max_bytes=max(r["bytes"] for r in rows), mean_tokens=sum(r["tokens"] for r in rows) / len(rows),
                max_tokens=max(r["tokens"] for r in rows), final_mean_bytes=sum(r["bytes"] for r in final) / len(final),
                truncation_rate=sum(r["clipped"] or r["cap_hit"] for r in rows) / len(rows),
                byte_or_reencode_clip_rate=sum(r["clipped"] for r in rows) / len(rows),
                generation_cap_hit_rate=sum(r["cap_hit"] for r in rows) / len(rows))


@torch.no_grad()
def answers(model, tok, queries, c, *, evidence=None, rows=None, mm=None, handle=None):
    out = []
    for start, batch in R.batches(queries, c["eval_batch_size"]):
        selected = [q["row"] for q in batch] if rows is None else rows[start:start + len(batch)]
        if mm is not None:
            mm.set_slots(S.read_state(handle, mm, selected, tok.device))
        prompts = [S.evidence_prompt(q["question"], None if evidence is None else evidence[row])
                   for q, row in zip(batch, selected, strict=True)]
        pred = S.generate(model, tok, prompts, c)
        out.extend(dict(qid=q["qid"], evidence_row=row if evidence is not None or handle is not None else None,
                        **answer) for q, row, answer in zip(batch, selected, pred, strict=True))
    if mm is not None:
        S.release(mm)
    return out


def curve_subset(records, count):
    # 2 tasks × 3 shapes × 2 mirrors × curve_pairs, drawn from the in-distribution split.
    return [ep for ep in records if ep["split"] == "in_dist" and ep["pair"] < count]


def curve(model, tok, adapters, records, c):
    streams, queries, truth = S.seal(records)
    traces = rollout(model, tok, streams, c)
    notes = [seq[-1]["text"] for seq in traces]
    gold_notes = [list(transitions(ep))[-1][2] for ep in records]
    with naked_base(adapters):
        pred = answers(model, tok, queries, c, evidence=notes)
    return dict(trajectories=len(records), queries=len(queries),
                note_exact_match=sum(a == b for a, b in zip(notes, gold_notes, strict=True)) / len(notes),
                mean_bytes=sum(len(t.encode("utf-8")) for t in notes) / len(notes),
                frozen_reader_accuracy=sum(S.normalize(r["text"]) == t["gold"]
                                           for r, t in zip(pred, truth["queries"], strict=True)) / len(pred))


def hot_ref(model, tok, adapters, root, c):
    width = c["eval_batch_size"]
    queries = R.read(root / "cold_input/queries.json")
    n = min(64, len(queries))
    queries = queries[:math.ceil(n / width) * width]
    streams = R.read(root / "private/eval_streams.json")
    limit = math.ceil((max(q["row"] for q in queries) + 1) / width) * width
    notes = [seq[-1]["text"] for seq in rollout(model, tok, streams[:limit], c)]
    with naked_base(adapters):
        pred = answers(model, tok, queries, c, evidence=notes)
    return [dict(**answer, note=notes[answer["evidence_row"]]) for answer in pred[:n]]


def learning_rate(step, c):
    if step <= c["warmup"]:
        return c["lr"] * step / c["warmup"]
    progress = (step - c["warmup"]) / (c["steps"] - c["warmup"])
    return c["min_lr"] + (c["lr"] - c["min_lr"]) * (1 + math.cos(math.pi * progress)) / 2


def train(root, p):
    c = p["config"]
    if (root / "train_summary.json").exists():
        raise FileExistsError("Training artifacts already exist")
    torch.manual_seed(p["train_seed"])
    rng = random.Random(p["train_seed"])
    model, tok, _ = R.load_model(p, False)
    before = R.frozen_digest(model)
    adapters = attach(model, c)
    tensors = lora_tensors(adapters)
    if {id(param) for param in model.parameters() if param.requires_grad} != {id(w) for w in tensors.values()}:
        raise ValueError("Only LoRA tensors may be trainable")
    opt = torch.optim.AdamW(list(tensors.values()), lr=c["lr"], weight_decay=c["weight_decay"])
    pools = train_buckets(train_material(c))
    rows = [pools["habit"]["first-mention"][0], max(pools["trust"]["cand-1"], key=lambda r: len(r[1]))]
    probe = writer_probe(model, tok, adapters, rows, c)
    if any(not math.isfinite(probe[k]) or probe[k] > p["gates"][k] for k in
           ("no_lora_diff", "teacher_loss_full_logits_ce_max_abs")):
        raise ValueError(f"Failed writer-only equivalence check: {probe}")
    if c["device"] == "cuda":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    buckets = {task: sorted(values) for task, values in pools.items()}
    sample_counts = {task: Counter() for task in pools}
    sample_indices = Counter()
    curves = curve_subset(S.material(dict(seed=p["eval_seed"], eval_pairs=c["eval_pairs"])), c["curve_pairs"])
    log = root / "train_log.jsonl"
    with log.open("x", encoding="utf-8") as handle:
        for step in range(1, c["steps"] + 1):
            batch = []
            for task, keys in buckets.items():
                for _ in range(c["batch_size"] // 2):
                    key = keys[sample_indices[task] % len(keys)]
                    sample_indices[task] += 1
                    sample_counts[task][key] += 1
                    batch.append(rng.choice(pools[task][key]))
            rng.shuffle(batch)
            opt.zero_grad(set_to_none=True)
            lr = learning_rate(step, c)
            for group in opt.param_groups:
                group["lr"] = lr
            with R.timing(tok.device, runtime := {}):
                loss = 0.
                for _, mini in R.batches(batch, c["train_micro_batch_size"]):
                    losses = teacher_loss(model, tok, [note_prompt(a, b) for a, b, _ in mini],
                                          [target for _, _, target in mini], c)
                    total = losses.sum() / len(batch)
                    if not torch.isfinite(total):
                        raise FloatingPointError("Nonfinite writer loss")
                    total.backward()
                    loss += total.item()
                grad = torch.nn.utils.clip_grad_norm_(list(tensors.values()), c["grad_clip"], error_if_nonfinite=True)
                opt.step()
            entry = dict(step=step, loss=loss, lr=lr, grad_norm=grad.item(), runtime=runtime)
            if step == 1 or step % 50 == 0 or step == c["steps"]:
                print(f"Step {step}/{c['steps']}: loss={loss:.4f} grad={grad.item():.3f} s={runtime['seconds']:.2f}", flush=True)
            if step % c["eval_every"] == 0 or step == c["steps"]:
                if c["device"] == "cuda":
                    model.gradient_checkpointing_disable()
                entry["autonomous_curve"] = curve(model, tok, adapters, curves, c)
                if c["device"] == "cuda":
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                print(f"Step {step}: {entry['autonomous_curve']}", flush=True)
            handle.write(json.dumps(entry, allow_nan=False) + "\n")
            if step == 1 or step % 10 == 0 or "autonomous_curve" in entry:
                handle.flush()
    if c["device"] == "cuda":
        model.gradient_checkpointing_disable()
    with naked_base(adapters):
        after = R.frozen_digest(model)
    if before != after:
        raise ValueError("Writer training changed the frozen base")
    path = root / "cold_input/note_lora.safetensors"
    if path.exists():
        raise FileExistsError(path)
    R.save_file({key: w.detach().cpu().contiguous() for key, w in tensors.items()}, path)
    hot = hot_ref(model, tok, adapters, root, c)
    R.emit(root / "hot_ref.json", hot)
    R.emit(root / "train_summary.json", dict(pid=os.getpid(), base_before=before, base_after=after, **probe,
                                            trainable_parameters=sum(w.numel() for w in tensors.values()),
                                            samples=sample_counts, hot_queries=len(hot),
                                            sha256=R.hashes(root, (path, log, root / "hot_ref.json"))))
    print(f"Writer trained; no-LoRA diff={probe['no_lora_diff']}; CE diff={probe['teacher_loss_full_logits_ce_max_abs']}", flush=True)


def read_streams(root):
    extra = R.read(root / "private/eval_extra.json")
    return {A: R.read(root / "private/eval_streams.json")} | {key: [e["turns"] for e in rows] for key, rows in extra.items()}


def read_queries(root, p):
    queries = {A: R.read(root / "cold_input/queries.json")} | R.read(root / "cold_input/queries_extra.json")
    if set(queries) != set(SUITES):
        raise ValueError("Wrong suites in public queries")
    for key, rows in queries.items():
        if len(rows) != p["counts"][key][1] or any(set(q) != {"qid", "row", "question"} or q["qid"] != i
                or not 0 <= q["row"] < p["counts"][key][0] or not isinstance(q["question"], str)
                for i, q in enumerate(rows)):
            raise ValueError(f"Bad public question schema in {key}")
    return queries


def mem_adapter(root):
    return root / "cold_input/memkv_adapter.safetensors"


def state_file(root, suite):
    return root / "cold_input" / f"memkv_bf16_{suite}.safetensors"


def note_file(root, method, suite):
    return root / "cold_input" / f"{method}_{suite}.json"


def trace_file(root, method, suite):
    return root / "note_traces" / f"{method}_{suite}.json"


def output_file(root, method, suite):
    return root / ("reference_outputs" if method == TEXT else "cold_outputs") / f"{method}_{suite}.json"


def use_memory(root, p):
    model, tok, mm = R.load_model(p | {"config": p["memkv"]["config"]}, True)
    path = mem_adapter(root)
    if path.resolve() != path:
        raise ValueError("Memory adapter path must be local")
    mm.load_state_dict(R.load_file(path))
    for adapter in mm.adapters.values():
        adapter.requires_grad_(False).eval()
    return model, tok, mm


def copy_new(src, dst, expected):
    with src.open("rb") as inp, dst.open("xb") as out:
        shutil.copyfileobj(inp, out, length=8 * 1024 * 1024)
    if R.digest(dst) != expected:
        raise ValueError(f"Copied memory artifact does not match the pinned hash: {dst}")


def write_state(path, mm, tok, rows, c):
    banks = {}
    for start, batch in R.batches(rows, c["eval_batch_size"]):
        for layer, state in S.streaming(mm, tok, batch, c).items():
            if layer not in banks:
                banks[layer] = torch.empty((len(rows), *state.shape[1:]), dtype=torch.bfloat16)
            banks[layer][start:start + len(batch)].copy_(state.to(device="cpu", dtype=torch.bfloat16))
    if path.exists():
        raise FileExistsError(path)
    R.save_file({str(key): values for key, values in banks.items()}, path)


def cold_write(root, p):
    c = p["config"]
    info = dict(pid=os.getpid(), methods={}, states={}, sha256={})
    info["inputs"] = R.hashes(root, (root / "cold_input/note_lora.safetensors", root / "private/eval_streams.json",
                                     root / "private/eval_extra.json"))
    streams = read_streams(root)
    model, tok, _ = R.load_model(p, False)
    adapters = attach(model, c)
    load_lora(adapters, root / "cold_input/note_lora.safetensors")
    (root / "note_traces").mkdir(exist_ok=False)
    for method, suite_keys in ((LORA, SUITES), (HEURISTIC, MIRRORED)):
        info["methods"][method] = {}
        for suite in suite_keys:
            with R.timing(tok.device, runtime := {}):
                if method == HEURISTIC:
                    with naked_base(adapters):
                        traces = rollout(model, tok, streams[suite], c)
                else:
                    traces = rollout(model, tok, streams[suite], c)
            path, trace = note_file(root, method, suite), trace_file(root, method, suite)
            info["sha256"][path.relative_to(root).as_posix()] = R.emit(path, [seq[-1]["text"] for seq in traces])
            info["sha256"][trace.relative_to(root).as_posix()] = R.emit(trace, traces)
            info["methods"][method][suite] = note_stats(traces) | dict(runtime=runtime)
        print(f"Cold wrote {method}: {', '.join(suite_keys)}", flush=True)
    del adapters, model, tok
    if c["device"] == "cuda":
        torch.cuda.empty_cache()
    spec = p["memkv"]
    source = None if spec["mock"] else Path(spec["source"])
    if source is not None:
        copy_new(source / "cold_input/adapter.safetensors", mem_adapter(root), PIN["cold_input/adapter.safetensors"])
    info["sha256"].update(R.hashes(root, [mem_adapter(root)]))
    model, tok, mm = use_memory(root, p)
    for suite in MIRRORED:
        path = state_file(root, suite)
        reuse = source is not None and suite == A and p["suite_a_official"]
        with R.timing(tok.device, timing := {}):
            if reuse:
                copy_new(source / "cold_input/states_bf16.safetensors", path, PIN["cold_input/states_bf16.safetensors"])
            else:
                write_state(path, mm, tok, streams[suite], spec["config"])
        info["sha256"].update(R.hashes(root, [path]))
        info["states"][suite] = dict(file_bytes=path.stat().st_size, reused_02b=reuse, runtime=timing)
    R.emit(root / "cold_write_runtime.json", info)


def cold_guard(root, p, inputs):
    reads = {root / name for name in inputs} | {root / "protocol.json"}
    model_dir = Path(p["model_dir"])
    reads |= {model_dir / name for name in p["model_files"]}
    writes = {output_file(root, method, suite) for method in COLD
              for suite in (SUITES if method == LORA else MIRRORED)} | {root / "cold_read_runtime.json"}

    def norm(path):
        return os.path.normcase(os.path.abspath(path))

    prefix = norm(root) + os.sep
    readable, writable = ({norm(path) for path in paths} for paths in (reads, writes))
    for path in reads | writes:
        if path.resolve() != path:
            raise ValueError(f"Cold reader path crosses a link: {path}")

    def guard(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            target = norm(os.fsdecode(args[0]))
            if target.startswith(prefix):
                mode = args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
                if target not in (writable if mode else readable) or norm(os.path.realpath(target)) != target:
                    raise PermissionError(f"Forbidden cold reader path: {target}")

    sys.addaudithook(guard)
    for name in ("private/truth.json", "private/eval_streams.json", "private/eval_extra.json", "hot_ref.json",
                 trace_file(root, LORA, A).relative_to(root).as_posix()):
        try:
            R.read(root / name)
        except PermissionError:
            continue
        raise RuntimeError(f"Cold guard did not block {name}")


def cold_read(root, p):
    c = p["config"]
    files = [note_file(root, method, suite) for method in (LORA, HEURISTIC)
             for suite in (SUITES if method == LORA else MIRRORED)]
    files += [state_file(root, suite) for suite in MIRRORED]
    files += [mem_adapter(root), root / "cold_input/queries.json", root / "cold_input/queries_extra.json"]
    relative = [path.relative_to(root).as_posix() for path in files]
    cold_guard(root, p, relative)
    info = dict(pid=os.getpid(), private_open_blocked=True, inputs=R.hashes(root, files), sha256={}, conditions={})
    queries = read_queries(root, p)
    notes = {}
    for method in (LORA, HEURISTIC):
        for suite in (SUITES if method == LORA else MIRRORED):
            final = R.read(note_file(root, method, suite))
            if len(final) != p["counts"][suite][0] or any(not isinstance(t, str) for t in final):
                raise ValueError(f"Unexpected note count: {method}/{suite}")
            notes[method, suite] = final
    (root / "cold_outputs").mkdir(exist_ok=False)
    model, tok, _ = R.load_model(p, False)
    info["unmodified_reader_sha256"] = R.frozen_digest(model)
    for method in (LORA, DONOR, HEURISTIC, ZERO):
        info["conditions"][method] = {}
        for suite in (SUITES if method == LORA else MIRRORED):
            evidence = None if method == ZERO else notes[HEURISTIC if method == HEURISTIC else LORA, suite]
            rows = [q["row"] ^ 1 for q in queries[suite]] if method == DONOR else None
            with R.timing(tok.device, runtime := {}):
                pred = answers(model, tok, queries[suite], c, evidence=evidence, rows=rows)
            path = output_file(root, method, suite)
            info["sha256"][path.relative_to(root).as_posix()] = R.emit(path, pred)
            info["conditions"][method][suite] = runtime
    del model, tok
    if c["device"] == "cuda":
        torch.cuda.empty_cache()
    model, tok, mm = use_memory(root, p)
    info["memkv_reader_base_sha256"] = R.frozen_digest(model)
    for method in (MEM, HYBRID):
        info["conditions"][method] = {}
        for suite in MIRRORED:
            evidence = notes[LORA, suite] if method == HYBRID else None
            with R.timing(tok.device, runtime := {}), R.safe_open(state_file(root, suite), framework="pt") as handle:
                pred = answers(model, tok, queries[suite], c, evidence=evidence, mm=mm, handle=handle)
            path = output_file(root, method, suite)
            info["sha256"][path.relative_to(root).as_posix()] = R.emit(path, pred)
            info["conditions"][method][suite] = runtime
    R.emit(root / "cold_read_runtime.json", info)
    print(f"Cold read complete: {len(info['sha256'])} output banks, private open blocked", flush=True)


def reference(root, p):
    c = p["config"]
    model, tok, _ = R.load_model(p, False)
    streams, queries = read_streams(root), read_queries(root, p)
    extra = R.read(root / "private/eval_extra.json")
    (root / "reference_outputs").mkdir(exist_ok=False)
    info = dict(pid=os.getpid(), unmodified_reader_sha256=R.frozen_digest(model),
                runtime={}, sha256={}, open_domain_sanity={})
    for suite in MIRRORED:
        evidence = ["\n".join(f"第{i + 1}轮：{turn}" for i, turn in enumerate(sequence)) for sequence in streams[suite]]
        with R.timing(tok.device, runtime := {}):
            pred = answers(model, tok, queries[suite], c, evidence=evidence)
        path = output_file(root, TEXT, suite)
        info["sha256"][path.relative_to(root).as_posix()] = R.emit(path, pred)
        info["runtime"][suite] = runtime
        if suite in (B1, B2):
            gold = [v for ep in extra[suite] for v in ep["gold"]]
            n = len(gold)
            hits = sum(S.normalize(out["text"]) == label for out, label in zip(pred, gold, strict=True))
            info["open_domain_sanity"][suite] = dict(hits=hits, n=n, accuracy=hits / n, passed=hits / n >= .85)
    R.emit(root / "reference_runtime.json", info)
    print(f"Frozen full-text sanity at 0.85: {info['open_domain_sanity']}", flush=True)
    if not c["tiny"] and not all(x["passed"] for x in info["open_domain_sanity"].values()):
        raise ValueError("Frozen full-text B1/B2 sanity fell below 0.85; see reference_runtime.json")


def case_metadata(root):
    truth = R.read(root / "private/truth.json")
    a_rows = []
    for q in truth["queries"]:
        row = dict(q)
        if q["task"] == "trust":
            ep = truth["trajectories"][q["row"]]
            # The bystander remains steady, even on trajectories where it is not queried.
            bystander = next(e["value"] for e in ep["events"] if e["role"] == 1)
            target = next(e["value"] for e in (reversed(ep["events"]) if ep["shape"] == "true_reversal"
                                              else iter(ep["events"])) if e["role"] == 0)
            row["polarity"] = "same_pol" if target == bystander else "opp_pol"
        a_rows.append(row)
    metadata = {A: a_rows}
    for key, episodes in R.read(root / "private/eval_extra.json").items():
        rows = []
        for row, ep in enumerate(episodes):
            for role, answer in enumerate(ep["gold"]):
                rows.append(dict(qid=len(rows), row=row, role=role, shape=ep["shape"], gold=answer,
                                 donor_gold=None if key == B3 else episodes[row ^ 1]["gold"][role],
                                 **({k: ep[k] for k in ("old", "new")} if key == B3 else {})))
        metadata[key] = rows
    return metadata


def score_cases(root):
    cases = case_metadata(root)
    for suite, rows in cases.items():
        conditions = (LORA,) if suite == B3 else (*COLD, TEXT)
        output = {method: R.read(output_file(root, method, suite)) for method in conditions}
        if any(len(v) != len(rows) for v in output.values()):
            raise ValueError(f"Output lengths do not match gold in {suite}")
        for i, row in enumerate(rows):
            row["conditions"] = {}
            for method, preds in output.items():
                pred = preds[i]
                if pred["qid"] != i or row["qid"] != i:
                    raise ValueError(f"Output order differs in {suite}/{method}")
                answer = S.normalize(pred["text"])
                row["conditions"][method] = dict(answer=answer, exact=answer == row["gold"],
                                                  donor_exact=answer == row["donor_gold"])
    return cases


def group_keys(suite, row):
    if suite == A:
        task, split, shape = (row[k] for k in ("task", "split", "shape"))
        keys = ["all", task, f"{task}/{shape}", f"{task}/{split}", f"{task}/{split}/{shape}"]
        if task == "trust":
            keys.extend((f"trust/{row['polarity']}", f"trust/{split}/{row['polarity']}"))
        return keys
    if suite in (C4, C6):
        return ["all", f"topic_slot_{row['role']}"]
    return ["all", row["shape"]]


def statistics(cases, p):
    np = R.np
    result = {}
    for suite, rows in cases.items():
        grouped = defaultdict(list)
        for row in rows:
            for key in group_keys(suite, row):
                grouped[key].append(row)
        result[suite] = {}
        for group, samples in grouped.items():
            if suite == B3:
                preds = [row["conditions"][LORA]["answer"] for row in samples]
                hits = sum(p == r["gold"] for p, r in zip(preds, samples))
                old, new = (sum(p == r[k] for p, r in zip(preds, samples)) for k in ("old", "new"))
                n = len(samples)
                result[suite][group] = dict(n=n, hits=hits, accuracy=hits / n, pred_old=old, pred_new=new,
                                             pred_old_rate=old / n, pred_new_rate=new / n)
                continue
            blocks = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
            for r in samples:
                stratum = (r["task"], r["split"], r["parent_shape"]) if suite == A else (r["shape"],)
                blocks[stratum][r["row"] // 2][r["role"]].append(r)
            rng = np.random.default_rng(p["bootstrap"]["seed"])
            draws = []
            series = defaultdict(list)
            for stratum in sorted(blocks):
                cluster = blocks[stratum]
                n = len(cluster)
                draws.append(rng.integers(n, size=(p["bootstrap"]["draws"], n), dtype=np.int32))
                pair_roles = [list(cluster[key].values()) for key in sorted(cluster)]
                if any(len(pair) != 2 or pair[0]["row"] ^ 1 != pair[1]["row"]
                       for roles in pair_roles for pair in roles):
                    raise ValueError(f"Broken mirror pair in {suite}/{group}")
                for label in (*COLD, TEXT, "donor_adoption"):
                    method, field = (DONOR, "donor_exact") if label == "donor_adoption" else (label, "exact")
                    vectors = []
                    for roles in pair_roles:
                        paired = [[row["conditions"][method][field] for row in pair] for pair in roles]
                        vectors.append((sum(sum(x) for x in paired), sum(all(x) for x in paired)))
                    series[label].append(np.array(vectors, dtype=np.int32))
            den = np.array([len(samples), len(samples) // 2])
            outcomes = {}
            for method, arrays in series.items():
                x, y = map(int, sum(array.sum(axis=0) for array in arrays))
                outcomes[method] = dict(hits=x, n=int(den[0]), mirror_both=y, mirror_n=int(den[1]),
                                        accuracy=x / int(den[0]), mirror_accuracy=y / int(den[1]))
            contrasts = {}
            for left, right in CONTRASTS:
                diffs = [a - b for a, b in zip(series[left], series[right], strict=True)]
                intervals = np.sort(sum(d[picks].sum(axis=1) for d, picks in zip(diffs, draws, strict=True)) / den, axis=0)
                i, j = (int((len(intervals) - 1) * q) for q in (.025, .975))
                delta = sum(d.sum(axis=0) for d in diffs) / den
                contrasts[f"{left}_vs_{right}"] = {label: dict(delta=float(delta[k]), ci=intervals[[i, j], k].tolist())
                                                    for k, label in enumerate(("accuracy", "mirror_accuracy"))}
            result[suite][group] = dict(metrics=outcomes, comparisons=contrasts,
                                        mirror_clusters=sum(len(clusters) for clusters in blocks.values()))
    return result


def capacity(root, p):
    tokenizer = R.AutoTokenizer.from_pretrained(R.MODEL, local_files_only=True)
    extra = R.read(root / "private/eval_extra.json")
    result = {}
    for suite in (C4, C6):
        oracle = [ep["name"] + " " + ";".join(f"{k}:{v}" for k, v in zip(ep["topics"], ep["gold"], strict=True))
                  for ep in extra[suite]]
        size = [len(t.encode("utf-8")) for t in oracle]
        n_tokens = [len(t) for t in tokenizer(oracle, add_special_tokens=False)["input_ids"]]
        result[suite] = dict(n=len(oracle), min_bytes=min(size), max_bytes=max(size), over_80_bytes=sum(b > 80 for b in size),
                             max_tokens=max(n_tokens), over_24_tokens=sum(n > 24 for n in n_tokens),
                             over_either=sum(b > 80 or n > 24 for b, n in zip(size, n_tokens, strict=True)))
    return result


def score(root, p):
    cases = score_cases(root)
    hot = R.read(root / "hot_ref.json")
    cold = R.read(output_file(root, LORA, A))
    final = R.read(note_file(root, LORA, A))
    ids = sum(h["ids"] == cold[h["qid"]]["ids"] for h in hot)
    notes = sum(h["note"] == final[cold[h["qid"]]["evidence_row"]] for h in hot)
    if len(hot) != min(64, len(cold)) or ids != len(hot) or notes != len(hot):
        raise ValueError(f"Hot/cold mismatch: {ids}/{len(hot)} token matches, {notes} note matches")
    phases = {name: R.digest(root / f"{name}.json") for name in
              ("train_summary", "cold_write_runtime", "cold_read_runtime", "reference_runtime")}
    case_hash = R.emit(root / "case_scores.json", cases)
    result = dict(experiment=p["experiment"], hot_cold=dict(queries=len(hot), exact_ids=ids, exact_notes=notes),
                  open_domain_sanity=R.read(root / "reference_runtime.json")["open_domain_sanity"],
                  groups=statistics(cases, p), oracle_capacity=capacity(root, p), case_scores_sha256=case_hash, phases=phases)
    R.emit(root / "result.json", result)
    print(f"Score complete: hot/cold {ids}/{len(hot)} exact tokens and notes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    phases = {"train": train, "cold-write": cold_write, "cold-read": cold_read, "reference": reference, "score": score}
    for phase in ("prepare", *phases):
        cmd = sub.add_parser(phase)
        cmd.add_argument("--run-dir", type=Path, required=True)
        if phase == "prepare":
            for key, value in DEFAULTS.items():
                flag = "--" + key.replace("_", "-")
                kwargs = {"action": "store_true"} if isinstance(value, bool) else {"type": type(value)}
                cmd.add_argument(flag, default=value, **kwargs)
            cmd.add_argument("--memkv-run-dir", type=Path)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    R.libraries()
    if args.phase == "prepare":
        prepare(root, args)
    else:
        p = R.read(root / "protocol.json")
        if p["experiment"] != "1.7B-03":
            raise ValueError("Wrong experiment protocol")
        R.verify(R.ROOT, p["scripts"])
        R.verify(R.UPSTREAM, p["upstream"])
        if args.phase != "cold-read":
            R.verify(root, R.read(root / "inputs.json"))
        phases[args.phase](root, p)


if __name__ == "__main__":
    main()
