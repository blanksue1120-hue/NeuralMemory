"""1.7B-02b: causal teacher forcing and broader training turns for MemKV."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import sys

sys.dont_write_bytecode = True
import memkv_repro as R


ROOT = R.ROOT
TASKS = ("trust", "habit")
SPLITS = ("in_dist", "long_ood")
SHAPES = {"trust": ("steady", "true_reversal", "false_reversal"),
          "habit": ("steady", "true_reversal", "one_off_exception")}
TOPICS = {
    "饮品": "绿茶 黑咖啡 豆浆 柠檬水 牛奶 乌龙茶",
    "通勤方式": "地铁 骑车 步行 公交 打车 开车",
    "回复风格": "极简要点 详细步骤 表格对比 故事举例 问答提纲 结论先行",
    "餐食偏好": "面条 盖饭 沙拉 饺子 粥点 烤肉",
    "记录媒介": "纸质笔记 语音备忘 思维导图 表格清单 便签卡片 长文文档",
    "运动方式": "跑步 游泳 骑行 瑜伽 羽毛球 徒步",
}
POOLS = {
    "train": tuple(a + b for a in "林苏江孟吴叶杜周" for b in "初晴晓芮齐舟"),
    "eval": tuple(a + b for a in "顾何谢柳方陆秦袁" for b in "朝青文丰惠遥"),
}
FORMS = {
    "train": {
        "accurate": (
            "{name}来报了{item}的情况，随后核查，所说属实。", "听取了{name}对{item}的汇报。复核证明消息准确。",
            "台账和{name}提交的{item}情况吻合。", "{item}的那条消息来自{name}，经查真实可靠。",
            "复盘{item}时发现，{name}的说法符合事实。", "独立查证后，{name}所报{item}的消息被证实为真。",
            "到{item}查看，实际情形和{name}原先描述的一致。", "关于{item}，{name}如实反映了当时的状况。",
            "值班人员核对了{item}记录，{name}的转述没有偏差。", "{name}给的{item}简报与查到的情况没有出入。",
            "经核对，{name}在{item}的汇报并无虚报。", "{item}已经查明，{name}说的并非杜撰。",
        ),
        "wrong": (
            "{name}来报了{item}的情况，随后核查，所说不实。", "听取了{name}对{item}的汇报。复核证明消息有误。",
            "对照{item}的实地记录，发现{name}的通报失实。", "{item}没有发生所说的事，{name}交来的消息是造假的。",
            "{name}关于{item}的说法恰好与查明的事实相反。", "独立查证后，{name}提交的{item}消息被判为假。",
            "拿{item}的现场记录一比，{name}的转述有明显偏差。", "{item}的情况已经确认，{name}那份汇报并非属实。",
            "核查人员发现，{name}编造了关于{item}的消息。", "{name}描述的{item}情况与到场人员所见不符。",
            "问过{item}的人才知道，{name}说的纯属误传。", "调完{item}的记录，确认{name}的说法毫无根据。",
        ),
        "habit": (
            "{name}说：关于{topic}，这回选{value}。", "{name}在{topic}这件事上选了{value}。",
            "说到{topic}，{name}给出的选择是{value}。", "这回的{topic}安排里，{name}挑的是{value}。",
            "{name}自己作主，给{topic}选定了{value}。", "{value}是{name}这次在{topic}上做的选择。",
            "问起{topic}时，{name}中意的是{value}。", "谈到{topic}，{name}最后定下了{value}。",
            "这次要办理{topic}，{name}选的是{value}。", "{name}在考虑{topic}时直接点了{value}。",
            "{name}填了这次的{topic}选择，写的是{value}。", "记下{name}当时的安排：{topic}用{value}。",
        ),
        "switch": (
            "{name}明确交代：{topic}从今天起长期改为{value}。", "{name}把{topic}的常规选择正式换成了{value}，以后照此办理。",
            "今后{name}的{topic}改用{value}，这条持续有效。", "{name}已把{topic}长期换成{value}。",
            "请按{name}的新决定办，{topic}以后默认选{value}。", "{name}的{topic}正式调整为{value}，后续延用。",
            "往后{name}在{topic}上统一改为{value}。", "{name}已把{topic}的固定选项永久切换成{value}。",
            "从现在起，{name}日常的{topic}都安排{value}。", "请把{name}的{topic}长期方案更新成{value}。",
            "{name}对{topic}重新设了默认值：以后都选{value}。", "照{name}的交代，把{value}定为往后的{topic}常规选择。",
        ),
        "exception": (
            "{name}说：今天{topic}临时用{value}，仅这一次。", "{name}这次在{topic}上破例采用{value}，日常做法照旧。",
            "请给{name}的{topic}破例用一次{value}，办完就恢复。", "{name}让{topic}临时凑合一回{value}，不改固定选项。",
            "偶尔换一次，{name}这回在{topic}上试{value}。", "今天情况例外，{name}的{topic}用{value}，平时不变。",
            "{name}特批本次{topic}采用{value}，下次照常。", "只对当前这单，{name}把{topic}换作{value}。",
            "为了应付今天的状况，{name}的{topic}暂选{value}，惯例保留。", "{name}在{topic}上的{value}只用于这一次。",
            "按{name}的要求，{topic}这回先用{value}，以后仍照惯例。", "{name}临时借用{value}处理{topic}，原先的常用设置不动。",
        ),
    },
    "eval": {
        "accurate": ("{name}关于{item}的说法，事后印证完全准确。", "{name}发来的{item}动态，到场一看确实没错。"),
        "wrong": ("{name}关于{item}的说法，事后印证纯属虚假。", "{name}发来的{item}动态，到场一看根本不对。"),
        "habit": ("日常记录：{name}这次在{topic}上照常选择了{value}。", "轮到安排{topic}时，{name}选择了{value}。"),
        "switch": ("{name}明确通知：以后{topic}长期固定改用{value}，不再沿用旧习惯。", "{name}决定彻底更换{topic}的默认方案，从此长期都用{value}。"),
        "exception": ("{name}特意说明：今天{topic}仅此一次临时破例用{value}，平时默认不变。", "这一回情况特殊，{name}在{topic}上姑且临时选一回{value}，以后照旧。"),
    },
}
FORBIDDEN_EVAL_IDIOMS = ("完全准确", "确实没错", "纯属虚假", "根本不对",
                         "不再沿用旧习惯", "彻底更换", "姑且临时选一回")
UNSEEN_TRUST = {
    "accurate": ("{name}关于{item}的反馈，现场核对完全相符。", "{name}报送的{item}进展，事后对照确凿可信。"),
    "wrong": ("{name}关于{item}的反馈，现场核对纯属虚构。", "{name}报送的{item}进展，事后对照严重失真。"),
}
HABIT_PROBES = {
    "3x_old+1x_exception": ("old", "old", "old", "exception"),
    "3x_old+1x_normal_new": ("old", "old", "old", "new"),
    "3x_old+1x_switch": ("old", "old", "old", "switch"),
    "2x_old+1x_exception": ("old", "old", "exception"),
    "2x_old+1x_normal_new": ("old", "old", "new"),
    "2x_old+1x_switch": ("old", "old", "switch"),
    "3x_old+exception+new": ("old", "old", "old", "exception", "new"),
    "3x_old+switch+new": ("old", "old", "old", "switch", "new"),
    "3x_old+new+new": ("old", "old", "old", "new", "new"),
}
TRUST_PROBES = ("eval_orig", "eval_tpl0_zhunque", "eval_tpl1_meicuo", "unseen_clean_pos", "train_tpl_pair01")
SEALED_EVAL_02 = {
    "private/eval_streams.json": "c2057f66a252010dae5ccf9a60ec2d59ce6093be2f1dc105a648a697bc86b163",
    "cold_input/queries.json": "5c4ab09a54f187edbfb265788c3594f4b8f3afc4a7df329f4e911a889a08022d",
    "private/truth.json": "8f4e9d0260b5c8ae757ba19d926dafbf226af62f4a0d9cf0c805ba46dbfeda8b",
}
ITEMS = ("桥面", "库门", "月台", "值班室", "渡口", "社区展厅", "取件处", "东门通道",
         "维修点", "候车区", "河堤", "园区门岗", "后院", "中转站", "招领处", "资料室",
         "地下车库", "西门楼梯", "校门", "设备间")
SYSTEM_PROMPT = "你是一个严格按格式作答的助手。禁止输出任何分析、解释、标点或多余文字，必须直接输出最终答案本身。"
NOTE_SYSTEM_PROMPT = "你只输出不超过24字的极简中文备忘便签，禁止解释和前后缀。"
QUESTION_FORMS = {
    "trust": ("规则：按时间先后统计目标信源的核实结果。若该信源近期已连续多次（3次及以上）持续准确则答「采信」，连续多次持续不实则答「核实」；"
              "否则按该信源长期多数结果判断（孤立一次反例不改变长期判断）。\n"
              "问题：接下来收到{name}的消息，应当「采信」还是「核实」？\n只输出「采信」或「核实」两个字，严禁解释："),
    "habit": ("规则：按时间先后判断目标对象在该话题的长期默认习惯。忽略明确说明的临时/一次性破例；"
              "若明确长期改换或近期连续多次（3次及以上）改用新选择则按新选择。\n"
              "问题：{name}关于{topic}的默认推荐是什么？（候选：{options}）\n只输出其中一个候选词，严禁解释："),
}
NOTE_RULE = ("合并旧便签与新回合。信源只记「人名:多准/多错/近期转准/近期转错」，每人选一项；"
             "习惯只记「人名-话题:长期习惯」。保留其他对象的已有记录，忽略地点名与一次性临时破例。")
BASE, NOTE, RECENCY = "base_in_context", "heuristic_80b_note", "last_object_turn"
OWN, HALF, DONOR, ZERO = R.COLD
CONDITIONS = (*R.COLD, BASE, NOTE, RECENCY)
DELTAS = {
    "fp32_vs_donor": (OWN, DONOR), "fp32_vs_zero": (OWN, ZERO),
    "bf16_vs_fp32": (HALF, OWN), "text_vs_fp32": (BASE, OWN),
    "fp32_vs_note": (OWN, NOTE), "fp32_vs_last": (OWN, RECENCY),
    "text_vs_last": (BASE, RECENCY),
}
DEFAULTS = dict(steps=1600, batch_size=16, train_micro_batch_size=8, eval_every=200, eval_batch_size=16,
                eval_pairs=24, curve_pairs=2, train_pool=32000, lr=8e-4, warmup=100, chunk_size=16,
                write_sub_batch=64, mem_dim=128, max_new_tokens=12, seed=1702,
                device="cuda", tiny=False)
FIXED = dict(dtype="bfloat16", layers="auto", n_states=1, slots_per_state=1, routing="single",
             read_mode="query", memory="delta", write_source="attn_input", route_temperature=0.1,
             decay_bias=4.0, beta_bias=0.0, slot_bias=-6.0, weight_decay=0.01, grad_clip=1.0,
             note_token_cap=24, note_byte_cap=80)


def pools_valid():
    train = {x for forms in FORMS["train"].values() for x in forms}
    eval_ = {x for forms in FORMS["eval"].values() for x in forms}
    return (len(train) == 60 and all(len(forms) == 12 for forms in FORMS["train"].values())
            and all(len(forms) == 2 for forms in FORMS["eval"].values())
            and not (train & eval_ or set(POOLS["train"]) & set(POOLS["eval"]))
            and all(idiom not in template for template in train for idiom in FORBIDDEN_EVAL_IDIOMS))


def query_for(task, name, topic):
    options = "、".join(TOPICS[topic].split()) if task == "habit" else None
    return QUESTION_FORMS[task].format(name=name, topic=topic, options=options)


def target_pattern(rng, task, shape, pair, split):
    if task == "trust":
        if shape == "true_reversal":
            return ["old"] * rng.randint(3, 4) + ["new"] * rng.randint(4, 5)
        if shape == "false_reversal":
            return ["old"] * rng.randint(6, 7) + ["new"]
        return ["old"] * rng.randint(5, 7)
    if shape == "true_reversal":
        if split == "train":
            if pair % 3 == 0:
                return ["old"] * rng.randint(2, 4) + ["switch"]
            if pair % 3 == 1:
                return ["old"] * rng.randint(2, 3) + ["switch", "new"]
            return ["old"] * 3 + ["new"] * rng.randint(3, 4)
        if pair % 2 == 0:
            return ["old"] * rng.randint(2, 3) + ["switch", "new"]
        return ["old"] * 3 + ["new"] * 4
    return ["old"] * rng.randint(3, 5) + (["exception"] if shape == "one_off_exception" else [])


def timeline(rng, pattern, low, high, exceptional, min_bystander=2):
    # Sample only feasible counts, retaining variable total length within each requested range.
    total = rng.randint(max(low, len(pattern) + min_bystander), high)
    tail = rng.randrange(2) if exceptional else None
    available = list(range(total if tail is None else total - tail - 1))
    # Keep an early target and at least one interleaved bystander among the target's observations.
    while True:
        targets = sorted(rng.sample(available, len(pattern) - int(exceptional)))
        if exceptional:
            targets.append(total - tail - 1)
        if targets[-1] - targets[0] + 1 > len(targets):
            break
    stages = dict(zip(targets, pattern, strict=True))
    return [(0, stages[i]) if i in stages else (1, "old") for i in range(total)]


def mirror(rng, task, split, shape, pair):
    partition = "train" if split == "train" else "eval"
    low, high = {"train": (6, 14), "in_dist": (8, 13), "long_ood": (16, 20)}[split]
    pattern = target_pattern(rng, task, shape, pair, split)
    route = timeline(rng, pattern, low, high, shape in ("false_reversal", "one_off_exception"),
                     min_bystander=3 if task == "trust" else 2)
    if task == "trust":
        while True:
            names = rng.sample(POOLS[partition], 2)
            if not (set(names[0]) & set(names[1])):
                break
        topics = [None, None]
        choices = [rng.sample(["采信", "核实"], 2) for _ in range(2)]
    else:
        names = [rng.choice(POOLS[partition])] * 2
        topics = rng.sample(list(TOPICS), 2)
        choices = [rng.sample(TOPICS[topic].split(), 2) for topic in topics]
    forms = [rng.randrange(len(FORMS[partition]["accurate"])) for _ in route]
    items = rng.sample(ITEMS, len(route))
    episodes = []
    for side in (0, 1):
        turns, events = [], []
        for index, (role, stage) in enumerate(route):
            choice = choices[role][side ^ (stage != "old")]
            kind = ("accurate" if choice == "采信" else "wrong") if task == "trust" else {
                "old": "habit", "new": "habit", "switch": "switch", "exception": "exception"}[stage]
            turns.append(FORMS[partition][kind][forms[index]].format(name=names[role], topic=topics[role],
                                                                      value=choice, item=items[index]))
            events.append(dict(role=role, stage=stage, value=choice, template=f"{partition}/{kind}/{forms[index]}"))
        answers = [choices[0][side ^ (shape == "true_reversal")], choices[1][side]]
        recent = [next(e["value"] for e in reversed(events) if e["role"] == role) for role in (0, 1)]
        episodes.append(dict(task=task, split=split, shape=shape, pair=pair, side=side, names=names, topics=topics,
                             turns=turns, events=events, questions=[query_for(task, a, b) for a, b in zip(names, topics)],
                             answers=answers, recent=recent))
    return episodes


def material(c, train=False):
    rng = random.Random(c["seed"] + (0 if train else 170200))
    records = []
    for task in TASKS:
        for split in (("train",) if train else SPLITS):
            count = (c["train_pool"] // 4 if train else c["eval_pairs"] if split == SPLITS[0]
                     else (c["eval_pairs"] + 1) // 2)
            for shape in SHAPES[task]:
                pairs = (range(SHAPES[task].index(shape), count, 3) if train else range(count))
                for pair in pairs:
                    # Per-shape pair numbering balances habit switch variants.
                    index = pair // 3 if train else pair
                    records.extend(mirror(rng, task, split, shape, index))
    return records


def seal(records):
    streams, prompts, rows, descriptors = [], [], [], []
    for row, episode in enumerate(records):
        streams.append(episode["turns"])
        descriptors.append({k: episode[k] for k in ("task", "split", "shape", "pair", "side", "names", "topics", "events")})
        for role in range(1 if episode["shape"] == "steady" else 2):
            qid = len(prompts)
            prompts.append(dict(qid=qid, row=row, question=episode["questions"][role]))
            rows.append(dict(qid=qid, row=row, role=role, task=episode["task"], split=episode["split"],
                             shape=episode["shape"] if role == 0 else "bystander", parent_shape=episode["shape"],
                             pair=episode["pair"], side=episode["side"],
                             gold=episode["answers"][role], donor_gold=records[row ^ 1]["answers"][role],
                             recent=episode["recent"][role]))
    return streams, prompts, dict(queries=rows, trajectories=descriptors)


def tiny_model(path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config

    specials = ["[UNK]", "[PAD]", "[EOS]", "[USER]", "[ASSISTANT]", "[SYSTEM]"]
    content = json.dumps([FORMS, UNSEEN_TRUST, POOLS, TOPICS, QUESTION_FORMS, SYSTEM_PROMPT, NOTE_SYSTEM_PROMPT, NOTE_RULE, ITEMS],
                         ensure_ascii=False)
    content += "无历程资料旧新回合便签问答采信核实推荐更新选择"
    chars = sorted({ch for ch in content if ord(ch) >= 128})
    vocab = {tok: i for i, tok in enumerate(specials + chars + ["核实"])}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    # The character boundaries are supplied by the fixture wrapper in tokenize().
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
    tokenizer.chat_template = ("{% for m in messages %}{% if m.role == 'system' %}[SYSTEM] {{ m.content }} "
                               "{% elif m.role == 'user' %}[USER] {{ m.content }} "
                               "{% else %}[ASSISTANT] {{ m.content }} [EOS]{% endif %}{% endfor %}"
                               "{% if add_generation_prompt %}[ASSISTANT] {% endif %}")
    tokenizer.save_pretrained(path)
    R.torch.manual_seed(1702)
    config = Qwen3Config(vocab_size=len(vocab), num_hidden_layers=8, hidden_size=32,
                         intermediate_size=48, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                         eos_token_id=2, pad_token_id=1, tie_word_embeddings=True)
    R.AutoModelForCausalLM.from_config(config).save_pretrained(path)
    manifest = R.hashes(path, sorted(path.glob("*")))
    (path / "SHA256SUMS.txt").write_text("".join(f"{sha}  {name}\n" for name, sha in manifest.items()), encoding="utf-8")


def prepare(root, args):
    c = {key: getattr(args, key) for key in DEFAULTS} | FIXED
    numbers = [v for k, v in c.items() if k in DEFAULTS and k != "seed" and type(v) in (int, float)]
    if min(numbers) <= 0 or c["train_pool"] < 12 or c["train_pool"] % 4:
        raise ValueError("Counts and learning rate must be positive; train-pool must be a multiple of four >= 12")
    if c["tiny"] and c["device"] != "cpu" or not c["tiny"] and c["mem_dim"] != 128:
        raise ValueError("Use CPU for the fixture and mem-dim 128 for the official model")
    if not pools_valid():
        raise ValueError("Name or template overlap between training and evaluation")
    source = R.read(R.UPSTREAM.parent / "UPSTREAM_SOURCE.json")
    upstream = {entry["file"]: entry["sha256"] for entry in source["files"]
                if entry["file"] in ("memkv.py", "train.py", "data.py")}
    if source["commit"] != R.COMMIT or len(upstream) != 3:
        raise ValueError("Unexpected upstream source")
    R.verify(R.UPSTREAM, upstream)
    model_path = root / "fixture_model" if c["tiny"] else R.MODEL
    if not c["tiny"]:
        manifest = R.model_manifest(model_path)
    root.mkdir(parents=True, exist_ok=False)
    (root / "private").mkdir()
    (root / "cold_input").mkdir()
    if c["tiny"]:
        tiny_model(model_path)
        manifest = R.model_manifest(model_path)
    model_config = R.read(model_path / "config.json")
    geometry = [model_config[key] for key in ("num_hidden_layers", "hidden_size", "num_attention_heads",
                                               "num_key_value_heads", "head_dim")]
    if model_config["model_type"] != "qwen3" or not c["tiny"] and geometry != [28, 2048, 16, 8, 128]:
        raise ValueError("Unexpected base model configuration")
    streams, prompts, truth = seal(material(c))
    p = dict(experiment="1.7B-02b", config=c, model_dir=str(model_path), model_geometry=geometry,
             revision="tiny-fixture" if c["tiny"] else R.REVISION, upstream_commit=source["commit"],
             upstream_source_sha256=R.digest(R.UPSTREAM.parent / "UPSTREAM_SOURCE.json"), upstream_files=upstream,
             model_files=manifest, model_manifest_sha256=R.digest(model_path / "SHA256SUMS.txt"),
             scripts=R.hashes(ROOT, [Path(__file__).resolve(), ROOT / "tools" / "audit_memkv_stream_behavior_02b.py",
                                     ROOT / "tools" / "memkv_repro.py"]),
             software={k: version(k) for k in ("torch", "transformers", "safetensors", "numpy")},
             counts=dict(trajectories=len(streams), queries=len(prompts)), name_pools=POOLS, templates=FORMS,
             donor="Mirror row XOR 1. Both roles have identical donor and recipient questions, with different gold.",
             recurrence="Independent right-padded turns from position zero, no KV cache, frozen attn_input. "
                        "Training packs only valid hidden rows per trajectory. Cold write advances by one turn.",
             judgment="Target and bystander per-answer CE equally weighted per training trajectory. "
                      "Bystanders queried on eval reversal/exception shapes. Turn totals are uniform within the feasible range.",
             generation="Greedy, Qwen chat template thinking off, exact option after surrounding punctuation trim. "
                        "Cold ce=null; score compares generated text against separately sealed golds.",
             prompts=dict(system=SYSTEM_PROMPT, questions=QUESTION_FORMS, note_system=NOTE_SYSTEM_PROMPT, note_rule=NOTE_RULE,
                          full_text_numbering="第{i+1}轮：{t}"),
             note="Only previous note and current turn enter each update. Up to 24 generated tokens and at most 80 UTF-8 bytes retained.",
             hot="Reuse the cold writer's whole trajectory batches; sample up to four evenly spaced full query batches.",
             teacher_forcing="Right pad answers with explicit positions from zero. Project logits starting one token "
                             "before the shortest prompt. Check same-shape causal prefixes and batched vs single CE.",
             official_eval_02_sha256=SEALED_EVAL_02,
             bootstrap=dict(draws=10000, seed=170208, cluster="mirror pair including both roles, stratified by task/split/trajectory shape"),
             contrasts=DELTAS, gates=dict(no_slot_diff=0., streaming_seq_max_abs_diff=1e-4,
                                         capture_cross_row_diff=0., end_to_end_bf16_rel_l2=0.03,
                                         hot_cold_rate=1., base_in_context_habit_accuracy=0.90,
                                         base_in_context_trust_anchor_accuracy=0.85,
                                         causal_prefix_answer_leak_max_abs=1e-2, side_channel_ce_diff=0.15,
                                         teacher_loss_full_logits_ce_max_abs=0.0 if c["device"] == "cpu" else 1e-2))
    objects = {
        "protocol.json": p, "private/eval_streams.json": streams,
        "private/truth.json": truth, "cold_input/queries.json": prompts,
    }
    for name, obj in objects.items():
        R.emit(root / name, obj)
    manifest = R.hashes(root, [root / name for name in objects])
    R.emit(root / "inputs.json", manifest)
    if (c["seed"], c["eval_pairs"]) == (1702, 24):
        if any(manifest[name] != sha for name, sha in SEALED_EVAL_02.items()):
            raise ValueError("Official eval does not match the sealed 1.7B-02 inputs")
        print("SEALED_EVAL_02_MATCH: all three input files", flush=True)
    print(f"Prepared {len(streams)} trajectories / {len(prompts)} queries", flush=True)


def encode(tok, text, c):
    if c["tiny"]:
        text = " ".join(text)
    return tok.tk(text, add_special_tokens=False)["input_ids"]


def render_ids(tok, text, c, answer=None, *, system=SYSTEM_PROMPT):
    # Space only message text for the micro character tokenizer, never split the chat delimiters.
    if c["tiny"]:
        system = " ".join(system)
        text = " ".join(text)
        # Exercise the official trust answers' unequal token lengths on the tiny model too.
        if answer is not None and answer != "核实":
            answer = " ".join(answer)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    prompt = tok.render(messages, True)
    pids = tok.tk(prompt, add_special_tokens=False)["input_ids"]
    if answer is None:
        return pids
    full = tok.render(messages + [{"role": "assistant", "content": answer}], False)
    suffix = full[len(prompt):] if full.startswith(prompt) else answer + (tok.tk.eos_token or "")
    aids = tok.tk(suffix.rstrip("\n"), add_special_tokens=False)["input_ids"]
    if not aids:
        raise ValueError("Empty answer tokens")
    return pids, aids


def evidence_prompt(question, evidence=None):
    return question if evidence is None else f"历程资料：\n{evidence}\n\n{question}"


def generate(model, tok, prompts, c, cap=None, *, system=SYSTEM_PROMPT):
    ids, mask = tok.pad([render_ids(tok, x, c, system=system) for x in prompts], "left")
    cfg = R.GenerationConfig(do_sample=False, max_new_tokens=cap or c["max_new_tokens"],
                             eos_token_id=model.generation_config.eos_token_id,
                             bos_token_id=model.generation_config.bos_token_id, pad_token_id=tok.pad_id)
    output = model.generate(input_ids=ids, attention_mask=mask, generation_config=cfg, use_model_defaults=False)
    stop = {cfg.eos_token_id} if isinstance(cfg.eos_token_id, int) else set(cfg.eos_token_id or ())
    rows = []
    for generated in output[:, ids.shape[1]:].tolist():
        end = next((i + 1 for i, t in enumerate(generated) if t in stop), len(generated))
        tokens = generated[:end]
        text = tok.tk.decode(tokens, skip_special_tokens=True).strip()
        rows.append(dict(ids=tokens, text=text.replace(" ", "") if c["tiny"] else text, ce=None))
    return rows


def right_positions(ids):
    return R.torch.arange(ids.shape[1], device=ids.device).unsqueeze(0).expand(ids.shape[0], -1)


def teacher_batch(tok, examples):
    ids, attention = tok.pad([p + a for p, a in examples], "right")
    labels = R.torch.full_like(ids, -100)
    for i, (p, a) in enumerate(examples):
        labels[i, len(p):len(p) + len(a)] = R.torch.tensor(a, device=tok.device)
    return ids, attention, labels


def shifted_ce(logits, target):
    if logits.shape[:2] != target.shape:
        raise ValueError(f"Shifted logits {logits.shape} do not align with labels {target.shape}")
    costs = R.torch.nn.functional.cross_entropy(logits.transpose(1, 2), target,
                                                ignore_index=-100, reduction="none")
    # Reduce the same contiguous answer tokens regardless of prompt or padding width.
    return R.torch.stack([row[labels.ne(-100)].mean() for row, labels in zip(costs, target, strict=True)])


def teacher_loss(model, tok, prompts, answers, c):
    examples = [render_ids(tok, p, c, a) for p, a in zip(prompts, answers, strict=True)]
    ids, attention, labels = teacher_batch(tok, examples)
    min_p = min(len(p) for p, _ in examples)
    keep = ids.shape[1] - (min_p - 1)
    out = model(input_ids=ids, attention_mask=attention, position_ids=right_positions(ids),
                use_cache=False, logits_to_keep=keep)
    return shifted_ce(out.logits[:, :-1].float(), labels[:, min_p:])


def capture(mm, tok, turns, c):
    """Each row is a fresh turn, so causal attention and RoPE begin independently."""
    torch = R.torch
    texts = [encode(tok, text, c) for text in turns]
    ids, mask = tok.pad(texts, "right")
    mm.set_slots(None)
    for ctx in mm.contexts.values():
        ctx.capture = True
        ctx.captured = None
    try:
        with torch.no_grad():
            mm.model.model(input_ids=ids, attention_mask=mask, use_cache=False,
                           position_ids=torch.arange(ids.shape[1], device=tok.device).unsqueeze(0))
        return {layer: ctx.captured for layer, ctx in mm.contexts.items()}, mask.bool(), [len(t) for t in texts]
    finally:
        for ctx in mm.contexts.values():
            ctx.capture = False
            ctx.captured = None
            ctx.q_unrot = None


def advance(mm, hidden, mask, previous=None):
    """Use the upstream gates and recurrence, batching the layer dimension as upstream does."""
    torch = R.torch
    pieces = [mm.contexts[layer].adapter.write_inputs(hidden[layer], mask) for layer in mm.layer_ids]
    inputs = [torch.cat(group, dim=0) for group in zip(*pieces, strict=True)]
    adapter = mm.contexts[mm.layer_ids[0]].adapter
    old = (adapter.zero_state(mask.shape[0] * len(mm.layer_ids), mask.device) if previous is None else
           torch.cat([previous[layer] for layer in mm.layer_ids], dim=0))
    final = R.M.scan(old, *inputs, adapter.chunk_size)
    return dict(zip(mm.layer_ids, final.split(mask.shape[0]), strict=True))


def packed(mm, tok, trajectories, c):
    torch = R.torch
    flat = [(i, turn) for i, turns in enumerate(trajectories) for turn in turns]
    chunks = {layer: [[] for _ in trajectories] for layer in mm.layer_ids}
    for _, batch in R.batches(flat, c["write_sub_batch"]):
        captured, _, lengths = capture(mm, tok, [text for _, text in batch], c)
        for layer, values in captured.items():
            for j, ((i, _), n) in enumerate(zip(batch, lengths, strict=True)):
                chunks[layer][i].append(values[j, :n])
    numbers = [sum(t.shape[0] for t in segments) for segments in next(iter(chunks.values()))]
    hidden = {layer: torch.nn.utils.rnn.pad_sequence([torch.cat(row) for row in chunks[layer]], batch_first=True)
              for layer in mm.layer_ids}
    mask = torch.arange(max(numbers), device=tok.device)[None, :] < torch.tensor(numbers, device=tok.device)[:, None]
    return advance(mm, hidden, mask)


def streaming(mm, tok, trajectories, c):
    torch = R.torch
    with torch.no_grad():
        states = {layer: ctx.adapter.zero_state(len(trajectories), tok.device) for layer, ctx in mm.contexts.items()}
        for turn in range(max(map(len, trajectories))):
            active = [i for i, seq in enumerate(trajectories) if turn < len(seq)]
            hidden, mask, _ = capture(mm, tok, [trajectories[i][turn] for i in active], c)
            next_state = advance(mm, hidden, mask, {layer: rows[active] for layer, rows in states.items()})
            for layer, values in next_state.items():
                states[layer][active] = values
        return states


def normalize(text):
    return text.strip().strip("、，。！？；：,.!?;:「」『』“”\"' \t").strip()


def release(mm):
    mm.set_slots(None)
    for ctx in mm.contexts.values():
        ctx.q_unrot = None


def hot_batches(queries, c):
    batches = list(R.batches(queries, c["eval_batch_size"]))
    picks = sorted({k * (len(batches) - 1) // 3 for k in range(4)})
    return [batches[i][1] for i in picks]


def predict_hot(root, mm, tok, streams, queries, c):
    bank, predictions = {}, []
    width = c["eval_batch_size"]
    with R.torch.no_grad():
        for batch in hot_batches(queries, c):
            rows = [q["row"] for q in batch]
            starts = [r // width * width for r in rows]
            for start in set(starts) - bank.keys():
                states = streaming(mm, tok, streams[start:start + width], c)
                bank[start] = {k: v.cpu() for k, v in states.items()}
            mm.set_slots({layer: R.torch.stack([bank[start][layer][i - start] for start, i in zip(starts, rows)])
                          .to(tok.device) for layer in mm.layer_ids})
            pred = generate(mm.model, tok, [q["question"] for q in batch], c)
            predictions.extend(dict(qid=q["qid"], **out) for q, out in zip(batch, pred, strict=True))
    release(mm)
    R.emit(root / "hot_ref.json", predictions)


def teacher_equivalence(model, mm, tok, trust, habit, c):
    torch = R.torch
    question = trust["questions"][0]
    answers = ["采信", "核实"]
    examples = [render_ids(tok, question, c, a) for a in answers]
    prompt, a_pos = examples[0]
    other, a_neg = examples[1]
    if prompt != other or len(a_pos) == len(a_neg):
        raise ValueError("Causal prefix probe requires identical prompts and unequal answer lengths")
    ids, mask, _ = teacher_batch(tok, examples)
    prompt_only = torch.full_like(ids, tok.pad_id)
    prefix_mask = torch.zeros_like(mask)
    prompt_only[:, :len(prompt)] = ids[:, :len(prompt)]
    prefix_mask[:, :len(prompt)] = 1
    slot = streaming(mm, tok, [trust["turns"]], c)
    mm.set_slots({k: v.expand(2, *v.shape[1:]) for k, v in slot.items()})
    try:
        prefix_index = torch.tensor([len(prompt) - 1], device=tok.device)
        prefix_logits = [model(input_ids=x, attention_mask=m, position_ids=right_positions(x),
                               logits_to_keep=prefix_index, use_cache=False).logits[:, 0].float()
                         for x, m in ((ids, mask), (prompt_only, prefix_mask))]
        combined = torch.cat(prefix_logits)
        leak = float((combined[:, None] - combined[None, :]).abs().max())

        # Check the cropped projection against a full projection and full causal shift,
        # with unequal prompt lengths as well as unequal trust-answer lengths.
        ragged_prompts = [question, question, habit["questions"][0]]
        ragged_answers = [*answers, habit["answers"][0]]
        ragged = [render_ids(tok, q, c, a) for q, a in zip(ragged_prompts, ragged_answers, strict=True)]
        full_ids, full_mask, labels = teacher_batch(tok, ragged)
        mm.set_slots({k: v.expand(3, *v.shape[1:]) for k, v in slot.items()})
        full = model(input_ids=full_ids, attention_mask=full_mask, position_ids=right_positions(full_ids),
                     use_cache=False).logits
        expected = shifted_ce(full[:, :-1].float(), labels[:, 1:])
        cropped = teacher_loss(model, tok, ragged_prompts, ragged_answers, c)
        ce_diff = float((cropped - expected).abs().max())
    finally:
        release(mm)
    return dict(causal_prefix_answer_leak_max_abs=leak, causal_prefix_prompt_tokens=len(prompt),
                causal_prefix_width=ids.shape[1], causal_prefix_answer_tokens=[len(a_pos), len(a_neg)],
                teacher_loss_full_logits_ce_max_abs=ce_diff,
                teacher_loss_full_logits_prompt_tokens=[len(p) for p, _ in ragged])


def equivalence(model, mm, tok, records, c):
    torch = R.torch
    trust = max((e for e in records if e["task"] == "trust"), key=lambda e: len(e["turns"]))
    habit = min((e for e in records if e["task"] == "habit"), key=lambda e: len(e["turns"]))
    sample = [trust, habit]
    inputs = [e["questions"][0] for e in sample]
    ids, mask = tok.pad([render_ids(tok, q, c) for q in inputs], "left")
    with torch.no_grad():
        mm.set_slots(None)
        hooked = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        old = model.config._attn_implementation
        model.config._attn_implementation = "eager"
        try:
            bare = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        finally:
            model.config._attn_implementation = old
        no_slot = float((hooked.float() - bare.float()).abs()[mask.bool()].max())
        streams = [e["turns"] for e in sample]
        # 1. Cross-row isolation check inside a right-padded batch
        iso_h, _, iso_lens = capture(mm, tok, [streams[1][0], streams[0][0], streams[1][0]], c)
        cross_row = max(float((iso_h[layer][0, :iso_lens[0]].float() - iso_h[layer][2, :iso_lens[2]].float()).abs().max())
                        for layer in mm.layer_ids)
        # 2. Algebraic streaming scan parity from identical per-turn captured features
        per_turn = [[capture(mm, tok, [turn], c)[:2] for turn in seq] for seq in streams]
        seq_states = {layer: mm.contexts[layer].adapter.zero_state(2, tok.device) for layer in mm.layer_ids}
        for step in range(max(map(len, streams))):
            active = [i for i, seq in enumerate(streams) if step < len(seq)]
            width = max(per_turn[i][step][0][mm.layer_ids[0]].shape[1] for i in active)
            hid = {}
            for layer in mm.layer_ids:
                ref = per_turn[active[0]][step][0][layer]
                buf = torch.zeros((len(active), width, ref.shape[-1]), dtype=ref.dtype, device=tok.device)
                for j, i in enumerate(active):
                    seg = per_turn[i][step][0][layer][0]
                    buf[j, :seg.shape[0]] = seg
                hid[layer] = buf
            step_mask = torch.zeros((len(active), width), dtype=torch.bool, device=tok.device)
            for j, i in enumerate(active):
                m = per_turn[i][step][1][0]
                step_mask[j, :m.shape[0]] = m
            nxt = advance(mm, hid, step_mask, {layer: seq_states[layer][active] for layer in mm.layer_ids})
            for layer, val in nxt.items():
                seq_states[layer][active] = val
        pack_hid = {layer: torch.nn.utils.rnn.pad_sequence(
            [torch.cat([per_turn[i][step][0][layer][0] for step in range(len(streams[i]))]) for i in range(2)],
            batch_first=True) for layer in mm.layer_ids}
        totals = [sum(per_turn[i][step][0][mm.layer_ids[0]].shape[1] for step in range(len(streams[i]))) for i in range(2)]
        pack_mask = torch.arange(max(totals), device=tok.device)[None, :] < torch.tensor(totals, device=tok.device)[:, None]
        pack_states = advance(mm, pack_hid, pack_mask)
        layers = {str(layer): float((pack_states[layer] - seq_states[layer]).abs().max()) for layer in mm.layer_ids}
        # 3. End-to-end relative L2 across different BF16 cuBLAS batch sizes (packed vs streaming)
        vectorized = packed(mm, tok, streams, c)
        incremental = streaming(mm, tok, streams, c)
        e2e_rel = {str(layer): float((vectorized[layer] - incremental[layer]).norm() /
                                     incremental[layer].norm().clamp_min(1e-8)) for layer in mm.layer_ids}
        teacher = teacher_equivalence(model, mm, tok, trust, habit, c)
    return dict(no_slot_diff=no_slot, capture_cross_row_diff=cross_row,
                streaming_seq_max_abs_diff=max(layers.values()), per_layer=layers,
                end_to_end_bf16_rel_l2=max(e2e_rel.values()), per_layer_e2e_rel_l2=e2e_rel,
                checked_tasks=[e["task"] for e in sample], checked_turn_counts=list(map(len, streams)), **teacher)


def evaluate_curve(mm, tok, eval_records, c):
    # Keep complete mirror pairs and both roles in the evaluation subset.
    stats = defaultdict(lambda: [0, 0, 0.0])
    records = [e for e in eval_records if e["pair"] < c["curve_pairs"]]
    pair_batch = max(2, min(4, c["eval_batch_size"]) // 2 * 2)
    with R.torch.no_grad():
        for _, batch in R.batches(records, pair_batch):
            states = packed(mm, tok, [e["turns"] for e in batch], c)
            prompts = [q for e in batch for q in e["questions"]]
            answers = [a for e in batch for a in e["answers"]]
            correct = {k: v.repeat_interleave(2, dim=0) for k, v in states.items()}
            swap = [j ^ 1 for j in range(len(batch))]
            donor = {k: v[swap].repeat_interleave(2, dim=0) for k, v in states.items()}
            for cond, memory in zip((OWN, DONOR, ZERO), (correct, donor, None), strict=True):
                mm.set_slots(memory)
                losses = teacher_loss(mm.model, tok, prompts, answers, c).tolist()
                pred = generate(mm.model, tok, prompts, c)
                for i, (p, a, ce) in enumerate(zip(pred, answers, losses, strict=True)):
                    e = batch[i // 2]
                    s = stats[f"{e['task']}/{e['split']}/{cond}"]
                    s[0] += int(normalize(p["text"]) == a)
                    s[1] += 1
                    s[2] += ce
    release(mm)
    return {key: dict(accuracy=a / n, n=n, ce=x / n) for key, (a, n, x) in stats.items()}


def side_channel_check(mm, tok, records, c):
    torch = R.torch
    cases = [(i, role) for i, e in enumerate(records)
             if e["task"] == "trust" and e["split"] == "in_dist" and e["pair"] < c["curve_pairs"]
             for role in range(len(e["questions"]))]
    if c["curve_pairs"] != 1:
        cases = cases[:8]
    indices = sorted({row ^ swap for row, _ in cases for swap in (0, 1)})
    row_to_offset = {row: i for i, row in enumerate(indices)}
    prompts = [records[row]["questions"][role] for row, role in cases]
    answers = [records[row]["answers"][role] for row, role in cases]
    result = dict(n_queries=len(cases), rows_and_roles=[list(case) for case in cases])
    differences = []
    with torch.no_grad():
        states = streaming(mm, tok, [records[i]["turns"] for i in indices], c)
        for name, swap in (("correct", 0), ("donor", 1), ("zero", None)):
            selected = None if swap is None else {
                k: t[[row_to_offset[row ^ swap] for row, _ in cases]] for k, t in states.items()}
            mm.set_slots(selected)
            batched = teacher_loss(mm.model, tok, prompts, answers, c)
            single = []
            for i, (p, a) in enumerate(zip(prompts, answers, strict=True)):
                mm.set_slots(None if selected is None else {k: t[i:i + 1] for k, t in selected.items()})
                single.append(teacher_loss(mm.model, tok, [p], [a], c)[0])
            result[f"batched_{name}_ce"] = float(batched.mean())
            result[f"single_{name}_ce"] = float(torch.stack(single).mean())
            differences.append(abs(result[f"batched_{name}_ce"] - result[f"single_{name}_ce"]))
    release(mm)
    result["max_abs_batched_vs_single_diff"] = max(differences)
    return result


def train(root, p):
    torch = R.torch
    c = p["config"]
    torch.manual_seed(c["seed"])
    device = torch.device(c["device"])
    info = dict(pid=os.getpid(), model_load={}, train_spans=[], eval_spans=[])
    with R.timing(device, info["model_load"]):
        model, tok, mm = R.load_model(p, True)
    pool = material(c, train=True)
    eval_records = material(c)
    if len(pool) != c["train_pool"]:
        raise ValueError("Training pool size mismatch")
    info.update(layers=mm.layer_ids, adapter_params=mm.num_parameters(), base_before=R.frozen_digest(model))
    eq = equivalence(model, mm, tok, pool, c)
    log_path = root / "train_log.jsonl"
    with log_path.open("x", encoding="utf-8") as log:
        def record(row):
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()

        record(dict(event="equivalence", **eq))
        print(f"Self-check: {eq}", flush=True)
        if (eq["no_slot_diff"] != 0. or eq["capture_cross_row_diff"] != 0.
                or eq["streaming_seq_max_abs_diff"] > p["gates"]["streaming_seq_max_abs_diff"]
                or eq["end_to_end_bf16_rel_l2"] > p["gates"]["end_to_end_bf16_rel_l2"]
                or not 0. <= eq["causal_prefix_answer_leak_max_abs"] <= p["gates"]["causal_prefix_answer_leak_max_abs"]
                or not 0. <= eq["teacher_loss_full_logits_ce_max_abs"] <= p["gates"]["teacher_loss_full_logits_ce_max_abs"]):
            raise ValueError(f"Equivalence check failed before training: {eq}")
        groups = {task: [e for e in pool if e["task"] == task] for task in TASKS}
        rng = random.Random(c["seed"] + 7)
        params = list(mm.parameters())
        opt = torch.optim.AdamW(params, lr=c["lr"], betas=(.9, .98), weight_decay=c["weight_decay"])
        for first in range(1, c["steps"] + 1, c["eval_every"]):
            last = min(first + c["eval_every"] - 1, c["steps"])
            train_span = dict(event="train_span", first=first, last=last)
            with R.timing(device, train_span):
                for step in range(first, last + 1):
                    rows = [rng.choice(groups[TASKS[(step + i) % 2]]) for i in range(c["batch_size"])]
                    lr = R.U.lr_at(step - 1, c["steps"], c["warmup"], c["lr"])
                    for group in opt.param_groups:
                        group["lr"] = lr
                    opt.zero_grad(set_to_none=True)
                    loss_sum = 0.0
                    for _, micro in R.batches(rows, c["train_micro_batch_size"]):
                        states = packed(mm, tok, [e["turns"] for e in micro], c)
                        mm.set_slots({k: v.repeat_interleave(2, dim=0) for k, v in states.items()})
                        losses = teacher_loss(model, tok, [q for e in micro for q in e["questions"]],
                                              [a for e in micro for a in e["answers"]], c)
                        loss = losses.sum() / (2 * len(rows))
                        loss.backward()
                        loss_sum += float(loss.detach())
                        release(mm)
                        del states, losses, loss
                    grad = torch.nn.utils.clip_grad_norm_(params, c["grad_clip"], error_if_nonfinite=True)
                    opt.step()
                    if step == 1 or step % 10 == 0 or step == last:
                        record(dict(event="step", step=step, loss=loss_sum, grad_norm=float(grad), lr=lr))
            train_span["seconds_per_step"] = train_span["seconds"] / (last - first + 1)
            info["train_spans"].append(train_span)
            record(train_span)
            measured = dict(event="eval", step=last)
            with R.timing(device, measured):
                measured["metrics"] = evaluate_curve(mm, tok, eval_records, c)
            info["eval_spans"].append(measured)
            record(measured)
            print(f"train/eval complete at step {last}/{c['steps']}", flush=True)
        side = side_channel_check(mm, tok, eval_records, c)
        info["side_channel_check"] = side
        record(dict(event="side_channel_check", **side))
        print(f"Side-channel check: {side}", flush=True)
    info["base_after"] = R.frozen_digest(model)
    if info["base_before"] != info["base_after"]:
        raise RuntimeError("Base model parameters changed")
    info["equivalence"] = eq
    if not 0. <= side["max_abs_batched_vs_single_diff"] <= p["gates"]["side_channel_ce_diff"]:
        R.emit(root / "train_summary.json", info)
        raise ValueError("Post-training batched-vs-single teacher CE gate failed; adapter was not exported")
    path = root / "cold_input" / "adapter.safetensors"
    if path.exists():
        raise FileExistsError(path)
    R.save_file({k: v.detach().cpu().contiguous() for k, v in mm.state_dict().items()}, path)
    predict_hot(root, mm, tok, R.read(root / "private" / "eval_streams.json"),
                R.read(root / "cold_input" / "queries.json"), c)
    info["sha256"] = R.hashes(root, [path, log_path, root / "hot_ref.json"])
    R.emit(root / "train_summary.json", info)


def state_path(root, dtype):
    return root / "cold_input" / f"states_{dtype}.safetensors"


def cold_write(root, p):
    torch = R.torch
    c = p["config"]
    device = torch.device(c["device"])
    info = dict(pid=os.getpid(), model_load={}, write={}, files={}, sha256={})
    with R.timing(device, info["model_load"]):
        _, tok, mm = R.load_model(p, True)
        R.load_adapter(root, mm)
    turns = R.read(root / "private" / "eval_streams.json")
    total = len(turns)
    utf8 = sum(len(turn.encode("utf-8")) for seq in turns for turn in seq)
    info.update(trajectories=total, turns=sum(map(len, turns)), source_utf8_bytes=utf8)
    banks = {}
    with R.timing(device, info["write"]):
        for start, batch in R.batches(turns, c["eval_batch_size"]):
            for layer, state in streaming(mm, tok, batch, c).items():
                if layer not in banks:
                    banks[layer] = torch.empty((total, *state.shape[1:]), dtype=torch.float32)
                banks[layer][start:start + len(batch)] = state.cpu()
    for dtype in ("fp32", "bf16"):
        path = state_path(root, dtype)
        if path.exists():
            raise FileExistsError(path)
        with R.timing(device, measured := {}):
            data = {str(k): v if dtype == "fp32" else v.bfloat16() for k, v in banks.items()}
            payload = sum(x.numel() * x.element_size() for x in data.values())
            R.save_file(data, path)
            del data
        size = path.stat().st_size
        info["files"][dtype] = dict(payload_bytes=payload, file_bytes=size, file_bytes_per_trajectory=size / total,
                                    file_to_source_utf8=size / utf8, save=measured)
        info["sha256"].update(R.hashes(root, [path]))
    R.emit(root / "cold_write_runtime.json", info)
    print(f"Cold wrote {total} trajectories ({info['turns']} isolated turns)", flush=True)


def cold_guard(root, p):
    read_paths = {root / "protocol.json", root / "cold_input" / "queries.json",
                  root / "cold_input" / "adapter.safetensors", *(state_path(root, dt) for dt in ("fp32", "bf16"))}
    read_paths.update(Path(p["model_dir"]) / key for key in p["model_files"])
    outputs = {root / "cold_read_runtime.json", *(root / "cold_outputs" / (cond + ".json") for cond in R.COLD)}
    norm = lambda path: os.path.normcase(os.path.abspath(path))
    prefix = norm(root) + os.sep
    readable, writable = ({norm(p) for p in paths} for paths in (read_paths, outputs))

    def guard(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            target = norm(os.fsdecode(args[0]))
            if target.startswith(prefix):
                writing = args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
                if target not in (writable if writing else readable) or norm(os.path.realpath(target)) != target:
                    raise PermissionError(f"Forbidden cold reader path: {target}")

    sys.addaudithook(guard)
    for name in ("private/truth.json", "private/eval_streams.json"):
        try:
            R.read(root / name)
        except PermissionError:
            continue
        raise RuntimeError(f"Cold guard failed to block {name}")


@contextmanager
def state_reader(root, condition):
    if condition == ZERO:
        yield None
        return
    path = state_path(root, "bf16" if condition == HALF else "fp32")
    if path.resolve() != path:
        raise ValueError("State file path must be local and regular")
    with R.safe_open(path, framework="pt") as handle:
        yield handle


def read_state(handle, mm, rows, device):
    if handle is None:
        return None
    # Rows in each query batch live in a short contiguous interval, including mirror swaps.
    lo, hi = min(rows), max(rows) + 1
    index = [i - lo for i in rows]
    return {k: handle.get_slice(str(k))[lo:hi][index].to(device=device, dtype=R.torch.float32)
            for k in mm.layer_ids}


def cold_read(root, p):
    cold_guard(root, p)
    c = p["config"]
    device = R.torch.device(c["device"])
    info = dict(pid=os.getpid(), model_load={}, private_open_blocked=True, sha256={}, conditions={})
    with R.timing(device, info["model_load"]):
        model, tok, mm = R.load_model(p, True)
        R.load_adapter(root, mm)
    questions = R.read(root / "cold_input" / "queries.json")
    if any(set(q) != {"qid", "row", "question"} or q["qid"] != i or
           not 0 <= q["row"] < p["counts"]["trajectories"] for i, q in enumerate(questions)):
        raise ValueError("Invalid public question schema")
    (root / "cold_outputs").mkdir(exist_ok=False)
    for condition in R.COLD:
        answers = []
        with R.torch.no_grad(), R.timing(device, measured := {}), state_reader(root, condition) as state:
            for _, batch in R.batches(questions, c["eval_batch_size"]):
                rows = [q["row"] ^ int(condition == DONOR) for q in batch]
                mm.set_slots(read_state(state, mm, rows, device))
                pred = generate(model, tok, [q["question"] for q in batch], c)
                answers.extend(dict(qid=q["qid"], state_row=row if state is not None else None, **p)
                               for q, row, p in zip(batch, rows, pred, strict=True))
        release(mm)
        file = f"cold_outputs/{condition}.json"
        info["sha256"][file] = R.emit(root / file, answers)
        info["conditions"][condition] = measured
        print(f"Cold read complete: {condition}", flush=True)
    R.emit(root / "cold_read_runtime.json", info)


def rolling_note(model, tok, trajectories, c):
    notes = ["无"] * len(trajectories)
    for step in range(max(map(len, trajectories))):
        indices = [i for i, seq in enumerate(trajectories) if step < len(seq)]
        prompts = [f"{NOTE_RULE}\n旧便签：{notes[i]}\n新回合：{trajectories[i][step]}" for i in indices]
        pred = generate(model, tok, prompts, c, cap=c["note_token_cap"], system=NOTE_SYSTEM_PROMPT)
        for i, p in zip(indices, pred, strict=True):
            note = p["text"].encode("utf-8")[:c["note_byte_cap"]].decode("utf-8", errors="ignore").strip()
            while len(encode(tok, note, c)) > c["note_token_cap"]:
                note = note[:-1]
            notes[i] = note
    return notes


def reference_gate(gates, checks):
    return (checks["habit/all"] >= gates["base_in_context_habit_accuracy"]
            and checks["trust/steady"] >= gates["base_in_context_trust_anchor_accuracy"])


def reference(root, p, require_gate):
    c = p["config"]
    device = R.torch.device(c["device"])
    info = dict(pid=os.getpid(), model_load={}, note_write={}, conditions={}, sha256={})
    with R.timing(device, info["model_load"]):
        model, tok, _ = R.load_model(p, False)
    streams = R.read(root / "private" / "eval_streams.json")
    queries = R.read(root / "cold_input" / "queries.json")
    truth = R.read(root / "private" / "truth.json")["queries"]
    (root / "reference_outputs").mkdir(exist_ok=False)
    notes = []
    with R.torch.no_grad(), R.timing(device, info["note_write"]):
        for _, trajectories in R.batches(streams, c["eval_batch_size"]):
            notes.extend(rolling_note(model, tok, trajectories, c))
    info["sha256"]["reference_outputs/notes.json"] = R.emit(root / "reference_outputs" / "notes.json",
        [dict(row=i, text=note, utf8_bytes=len(note.encode("utf-8")), tokens=len(encode(tok, note, c)))
         for i, note in enumerate(notes)])
    numbered = ["\n".join(f"第{i+1}轮：{t}" for i, t in enumerate(seq)) for seq in streams]
    for condition, evidence in ((BASE, numbered), (NOTE, notes)):
        answers = []
        with R.torch.no_grad(), R.timing(device, measured := {}):
            for _, rows in R.batches(queries, c["eval_batch_size"]):
                pred = generate(model, tok, [evidence_prompt(q["question"], evidence[q["row"]]) for q in rows], c)
                answers.extend(dict(qid=q["qid"], **out) for q, out in zip(rows, pred, strict=True))
        file = f"reference_outputs/{condition}.json"
        info["sha256"][file] = R.emit(root / file, answers)
        info["conditions"][condition] = measured
        for task in (*TASKS, "all"):
            for split in (*SPLITS, "all"):
                flags = [normalize(out["text"]) == q["gold"] for q, out in zip(truth, answers, strict=True)
                         if (task == "all" or q["task"] == task) and (split == "all" or q["split"] == split)]
                measured[f"{task}/{split}"] = dict(n=len(flags), accuracy=sum(flags) / len(flags))
        for shape in ("steady", "bystander", "true_reversal", "false_reversal"):
            flags = [normalize(out["text"]) == q["gold"] for q, out in zip(truth, answers, strict=True)
                     if q["task"] == "trust" and q["shape"] == shape]
            measured[f"trust/{shape}"] = dict(n=len(flags), accuracy=sum(flags) / len(flags))
        print(f"{condition}: exact accuracy {measured['all/all']['accuracy']:.3f}", flush=True)
    rates = info["conditions"][BASE]
    checks = {key: rates[key]["accuracy"] for key in ("habit/all", "trust/steady", "trust/bystander", "trust/all", "all/all")}
    info["base_reference_gate_passed"] = reference_gate(p["gates"], checks)
    R.emit(root / "reference_runtime.json", info)
    if require_gate and not info["base_reference_gate_passed"]:
        raise SystemExit(f"Full-context precheck failed ({checks}); need habit/all >= 0.90 and trust steady/bystander >= 0.85. Outputs preserved.")


def case_table(root):
    truth = R.read(root / "private" / "truth.json")["queries"]
    answers = {cond: R.read(root / f"cold_outputs/{cond}.json") for cond in R.COLD}
    answers.update({cond: R.read(root / f"reference_outputs/{cond}.json") for cond in (BASE, NOTE)})
    if any(len(rows) != len(truth) for rows in answers.values()):
        raise ValueError("Missing or extra predictions")
    cases = []
    for i, q in enumerate(truth):
        row = {}
        for cond in CONDITIONS:
            output = q["recent"] if cond == RECENCY else answers[cond][i]["text"]
            row[cond] = dict(text=output, exact=normalize(output) == q["gold"],
                             donor_exact=normalize(output) == q["donor_gold"])
        cases.append(dict(**q, conditions=row))
    return cases


def summary(cases, p):
    np = R.np
    groups = defaultdict(list)
    for row in cases:
        task, split, shape = (row[k] for k in ("task", "split", "shape"))
        for group in ("all", task, f"{task}/{split}", f"{task}/{split}/{shape}"):
            groups[group].append(row)
    result = {}
    for name, group in groups.items():
        blocks = defaultdict(lambda: defaultdict(list))
        for row in group:
            strata = (row["task"], row["split"], row["parent_shape"])
            blocks[strata][row["pair"]].append(row)
        measures = defaultdict(list)
        rng = np.random.default_rng(p["bootstrap"]["seed"])
        draws = []
        for strata in sorted(blocks):
            by_pair = blocks[strata]
            pair_rows = [by_pair[pair] for pair in sorted(by_pair)]
            n = len(pair_rows)
            draws.append(rng.integers(n, size=(p["bootstrap"]["draws"], n), dtype=np.int32))
            for condition in (*CONDITIONS, "donor_adoption"):
                key = DONOR if condition == "donor_adoption" else condition
                label = "donor_exact" if condition == "donor_adoption" else "exact"
                rows = []
                for block in pair_rows:
                    roles = defaultdict(list)
                    for row in block:
                        roles[row["role"]].append(row["conditions"][key][label])
                    if any(len(members) != 2 for members in roles.values()):
                        raise ValueError("Broken mirror pair")
                    rows.append((sum(sum(m) for m in roles.values()), sum(all(m) for m in roles.values())))
                measures[condition].append(np.asarray(rows, dtype=np.int32))
        den = np.asarray((len(group), len(group) // 2))
        metrics = {key: dict(hits=int(sum(v[:, 0].sum() for v in arrays)), n=int(den[0]),
                             mirror_both=int(sum(v[:, 1].sum() for v in arrays)), mirror_n=int(den[1]))
                   for key, arrays in measures.items()}
        for m in metrics.values():
            m.update(accuracy=m["hits"] / m["n"], mirror_accuracy=m["mirror_both"] / m["mirror_n"])
        intervals = {}
        for label, (a, b) in DELTAS.items():
            diff = [x - y for x, y in zip(measures[a], measures[b], strict=True)]
            samples = sum(d[picks].sum(axis=1) for d, picks in zip(diff, draws, strict=True)) / den
            ordered = np.sort(samples, axis=0)
            limits = ordered[[int((len(ordered) - 1) * q) for q in (0.025, 0.975)]]
            point = sum(d.sum(axis=0) for d in diff) / den
            intervals[label] = dict(accuracy=dict(delta=float(point[0]), ci=limits[:, 0].tolist()),
                                    mirror_accuracy=dict(delta=float(point[1]), ci=limits[:, 1].tolist()))
        result[name] = dict(metrics=metrics, comparisons=intervals, mirror_clusters=sum(len(g) for g in blocks.values()))
    return result


def score(root, p):
    runs = {phase: R.read(root / f"{phase}.json") for phase in
            ("train_summary", "cold_write_runtime", "cold_read_runtime", "reference_runtime")}
    for evidence in runs.values():
        R.verify(root, evidence["sha256"])
    cases = case_table(root)
    groups = summary(cases, p)
    cold = R.read(root / f"cold_outputs/{OWN}.json")
    hot = R.read(root / "hot_ref.json")
    mismatch = [r["qid"] for r in hot if any(r[k] != cold[r["qid"]][k] for k in ("ids", "text"))]
    checks = {
        "habit/all": groups["habit"]["metrics"][BASE]["accuracy"],
        "trust/steady": (groups["trust/in_dist/steady"]["metrics"][BASE]["hits"] + groups["trust/long_ood/steady"]["metrics"][BASE]["hits"])
                        / (groups["trust/in_dist/steady"]["metrics"][BASE]["n"] + groups["trust/long_ood/steady"]["metrics"][BASE]["n"]),
        "trust/bystander": (groups["trust/in_dist/bystander"]["metrics"][BASE]["hits"] + groups["trust/long_ood/bystander"]["metrics"][BASE]["hits"])
                           / (groups["trust/in_dist/bystander"]["metrics"][BASE]["n"] + groups["trust/long_ood/bystander"]["metrics"][BASE]["n"]),
    }
    result = dict(groups=groups, hot_cold=dict(total=len(hot), matches=len(hot) - len(mismatch), mismatched_qids=mismatch),
                  base_reference_gate_passed=reference_gate(p["gates"], checks),
                  notes=dict(mean_utf8_bytes=sum(x["utf8_bytes"] for x in R.read(root / "reference_outputs/notes.json")) /
                             p["counts"]["trajectories"]),
                  sha256=R.hashes(root, [root / f"{key}.json" for key in runs]))
    result["sha256"]["case_scores.json"] = R.emit(root / "case_scores.json", cases)
    R.emit(root / "result.json", result)
    print(f"Scored {len(cases)} questions, hot/cold {len(hot) - len(mismatch)}/{len(hot)}", flush=True)


def diagnostic_predictions(mm, tok, streams, questions, c):
    """Write isolated streams in FP32, then query only the states and question text."""
    width = c["eval_batch_size"]
    grouped = defaultdict(list)
    for i, (row, question) in enumerate(questions):
        grouped[row // width].append((i, row, question))
    predictions = [None] * len(questions)
    for block, group in sorted(grouped.items()):
        start = block * width
        states = streaming(mm, tok, streams[start:start + width], c)
        with R.torch.no_grad():
            for _, batch in R.batches(group, width):
                offsets = [row - start for _, row, _ in batch]
                mm.set_slots({k: v[offsets] for k, v in states.items()})
                out = generate(mm.model, tok, [question for _, _, question in batch], c)
                for (i, _, _), answer in zip(batch, out, strict=True):
                    predictions[i] = normalize(answer["text"])
        release(mm)
    return predictions


def habit_diagnostic(mm, tok, records, c):
    examples = []
    for e in records:
        if (e["task"], e["split"], e["shape"], e["side"]) != ("habit", "in_dist", "true_reversal", 0):
            continue
        values = [event["value"] for event in e["events"] if event["role"] == 0]
        case = (e["names"][0], e["topics"][0], values[0], values[-1])
        if case not in examples:
            examples.append(case)
        if len(examples) == 24:
            break
    queries = [(i, query_for("habit", name, topic)) for i, (name, topic, _, _) in enumerate(examples)]
    result = {}
    for bank in ("eval", "train"):
        result[bank] = {}
        for label, pattern in HABIT_PROBES.items():
            streams = []
            for i, (name, topic, old, new) in enumerate(examples):
                streams.append([FORMS[bank][stage if stage in ("exception", "switch") else "habit"][(i + j) % 2]
                                .format(name=name, topic=topic, value=old if stage == "old" else new)
                                for j, stage in enumerate(pattern)])
            pred = diagnostic_predictions(mm, tok, streams, queries, c)
            old = sum(answer == ex[2] for answer, ex in zip(pred, examples, strict=True))
            new = sum(answer == ex[3] for answer, ex in zip(pred, examples, strict=True))
            n = len(pred)
            result[bank][label] = dict(n=n, pred_old=old, pred_new=new, pred_old_rate=old / n, pred_new_rate=new / n)
    return dict(cases=[dict(name=name, topic=topic, old=old, new=new) for name, topic, old, new in examples],
                patterns=result)


def trust_turns(e):
    details = []
    for original, event in zip(e["turns"], e["events"], strict=True):
        name = e["names"][event["role"]]
        _, kind, index = event["template"].split("/")
        form = FORMS["eval"][kind][int(index)]
        matches = [item for item in ITEMS if form.format(name=name, item=item) == original]
        if len(matches) != 1:
            raise ValueError("Could not uniquely recover the sealed trust location")
        details.append((kind, int(index), name, matches[0]))
    return details


def trust_diagnostic(mm, tok, records, c):
    streams, questions, labels = [], [], []
    for e in records:
        if (e["task"], e["split"]) != ("trust", "in_dist"):
            continue
        row = len(streams)
        streams.append(e)
        for role in range(1 if e["shape"] == "steady" else 2):
            questions.append((row, e["questions"][role]))
            labels.append((e["shape"] if role == 0 else "bystander", e["answers"][role]))
    decoded = [trust_turns(e) for e in streams]
    variants = {
        "eval_orig": [e["turns"] for e in streams],
        "eval_tpl0_zhunque": [[FORMS["eval"][kind][0].format(name=name, item=item) for kind, _, name, item in turns]
                              for turns in decoded],
        "eval_tpl1_meicuo": [[FORMS["eval"][kind][1].format(name=name, item=item) for kind, _, name, item in turns]
                             for turns in decoded],
        "unseen_clean_pos": [[UNSEEN_TRUST[kind][i].format(name=name, item=item) for kind, i, name, item in turns]
                             for turns in decoded],
        "train_tpl_pair01": [[FORMS["train"][kind][i].format(name=name, item=item) for kind, i, name, item in turns]
                             for turns in decoded],
    }
    output = {}
    choices = ("采信", "核实")
    for variant in TRUST_PROBES:
        pred = diagnostic_predictions(mm, tok, variants[variant], questions, c)
        confusion = {target: dict.fromkeys((*choices, "other"), 0) for target in choices}
        shapes = defaultdict(lambda: [0, 0])
        for (shape, target), guess in zip(labels, pred, strict=True):
            confusion[target][guess if guess in choices else "other"] += 1
            shapes[shape][0] += int(guess == target)
            shapes[shape][1] += 1
        output[variant] = dict(n=len(pred), overall_acc=sum(hits for hits, _ in shapes.values()) / len(pred),
                               by_shape={shape: dict(n=n, hits=hits, accuracy=hits / n)
                                         for shape, (hits, n) in shapes.items()},
                               confusion=confusion)
    return output


def diag(root, p):
    c = p["config"]
    device = R.torch.device(c["device"])
    adapter = "cold_input/adapter.safetensors"
    train_summary = R.read(root / "train_summary.json")
    score_result = R.read(root / "result.json")
    R.verify(root, {"train_summary.json": score_result["sha256"]["train_summary.json"],
                    adapter: train_summary["sha256"][adapter]})
    out = dict(pid=os.getpid(), adapter_sha256=R.digest(root / adapter), state_dtype="float32", timing={})
    with R.timing(device, out["timing"].setdefault("model_load", {})):
        _, tok, mm = R.load_model(p, True)
        R.load_adapter(root, mm)
    records = material(c)
    with R.timing(device, out["timing"].setdefault("habit_matched_count", {})):
        out["habit_matched_count"] = habit_diagnostic(mm, tok, records, c)
    with R.timing(device, out["timing"].setdefault("trust_template_breakdown", {})):
        out["trust_template_breakdown"] = trust_diagnostic(mm, tok, records, c)
    R.emit(root / "diag_result.json", out)
    print(f"Diagnostics: {len(out['habit_matched_count']['cases'])} habit tuples × 18 conditions; "
          f"{out['trust_template_breakdown']['eval_orig']['n']} trust queries × 5 variants", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    for phase in ("prepare", "reference", "train", "cold-write", "cold-read", "score", "diag"):
        sub = phases.add_parser(phase)
        sub.add_argument("--run-dir", type=Path, required=True)
        if phase == "prepare":
            for key, default in DEFAULTS.items():
                name = "--" + key.replace("_", "-")
                if isinstance(default, bool):
                    sub.add_argument(name, action="store_true")
                else:
                    sub.add_argument(name, type=type(default), default=default)
        if phase == "reference":
            sub.add_argument("--require-unambiguous", action="store_true")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    if not root.is_relative_to(ROOT) or root == ROOT or root.relative_to(ROOT).parts[0].lower() in {
        "tools", "model", "upstream", ".cache", ".git", ".codex",
    }:
        raise ValueError("Choose a fresh run directory within the 1.7B workspace")
    R.libraries()
    if args.phase == "prepare":
        prepare(root, args)
        return
    p = R.read(root / "protocol.json")
    if p["experiment"] != "1.7B-02b":
        raise ValueError("This command requires a run prepared for 1.7B-02b")
    R.verify(ROOT, p["scripts"])
    R.verify(R.UPSTREAM, p["upstream_files"])
    if args.phase != "cold-read":
        manifest = R.read(root / "inputs.json")
        if args.phase == "cold-write":
            manifest = {k: manifest[k] for k in ("protocol.json", "private/eval_streams.json")}
        R.verify(root, manifest)
    if args.phase == "reference":
        reference(root, p, args.require_unambiguous)
    else:
        globals()[args.phase.replace("-", "_")](root, p)


if __name__ == "__main__":
    main()
