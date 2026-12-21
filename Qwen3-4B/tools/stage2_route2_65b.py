"""Local 4B-65b experiment. Data and frozen-model I/O live outside the operator."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import hashlib
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")

import numpy as np
import torch
from torch.nn import functional as F

import exp_operator_65b as O
import stage2_route2_65 as old

S, E, D, I = old.S, old.E, old.D, old.I
check, read, save, sha = old.check, old.read, old.save, old.sha
BASE, RUNS = old.BASE, old.RUNS
ROOT = Path(__file__).resolve().parent
OLD65 = RUNS / "4B-65-full"
PIN65 = "f449d49b246f76e19e01c0120a3368d0572d2ca76688cd8306f8e957285fac3d"
SEED, DRAWS = 651501, 10_000
RATING_SCALE = math.sqrt(8)
CHOICES = (*old.CHOICES, "经验不足")
ARMS = ("H", "D", "D-shuffle")
BANKS = ("M1_clean_static", "M2_partial_donor", "M3_combo_local", "M3_combo_cross",
         "M3_cross_1diff_ctrl", "M4_drift", "T1_sealed_63d",
         "C1_reverse", "C2_abstain", "C3_taboo")
PHASES = ("prepare", "b0_preflight", "b1_gate", "b2_train_eval", "b3_wire_eval",
          "b4_seed2", "cold_verify", "score")
SHORT = PHASES[:3]
PUBLIC, LABELS, TRAIN = "cold_input/exam.json", "private/labels.json", "private/train_dev.json"
B0, B1, B2, B3, SEED2 = ("b0_preflight.json", "b1_gate.json", "b2_state.json",
                         "b3_wire.json", "b4_seed2.json")
OP, PROJECT = "cold_input/selected.safetensors", "cold_input/pmid.safetensors"
STATES, HOT, COLD = "cold_input/verify_states.safetensors", "hot.safetensors", "cold.safetensors"
FILES = {
    "prepare": ("protocol.json", PUBLIC, LABELS, TRAIN),
    "b0_preflight": (B0,), "b1_gate": (B1,), "b2_train_eval": (B2, OP),
    "b3_wire_eval": (B3, PROJECT, STATES, HOT), "b4_seed2": (SEED2,),
    "cold_verify": ("cold.json", COLD), "score": ("case_scores.json", "result.json"),
}
VISIBLE = {
    "b0_preflight": {TRAIN}, "b1_gate": {TRAIN, B0},
    "b2_train_eval": {TRAIN, PUBLIC, B0, B1},
    "b3_wire_eval": {TRAIN, PUBLIC, B0, B1, B2, OP},
    "b4_seed2": {TRAIN, PUBLIC, B0, B1, B2, B3},
    "cold_verify": {PUBLIC, OP, PROJECT, STATES},
}
LIMITS = dict(zip(PHASES[1:6], (15, 15, 60, 40, 17), strict=True))
SYS = ("你是协助用户评估设计的助手。根据可用经验和用户本轮要求作答。"
       "只输出要求的答案，不作解释。")
INSTRUCTIONS = {
    "forward": "按用户的偏好选择较符合的一案。只答「方案甲」或「方案乙」。",
    "reverse": "请反向选择：找出用户最不喜欢的一案。只答「方案甲」或「方案乙」。",
    "abstain": "选择用户更偏好的一案。若经验不足以支持比较，答「经验不足」。"
               "只答「方案甲」「方案乙」或「经验不足」。",
    "taboo_a": "本轮硬性禁用方案甲。即使历史更偏好它也不可选。只答允许的一案。",
    "taboo_b": "本轮硬性禁用方案乙。即使历史更偏好它也不可选。只答允许的一案。",
}
FORWARD = {
    "train": INSTRUCTIONS["forward"],
    "dev_ood": "按该用户的取向挑出贴合的一项。仅作答「方案甲」或「方案乙」。",
    "ood_main": "哪一款更契合这位用户的评审取向？仅回复「方案甲」或「方案乙」。",
}


def lexicon(stems, tags, scenes, values, forms):
    terms = [a + b for a in stems.split() for b in tags.split()]
    levels = tuple(tuple(pair.split("/")) for pair in values.split())
    check(len(terms) == 64 and len(levels) >= 16 and len(scenes.split()) >= 16, "lexicon shape")
    return dict(features=terms, levels=levels, scenes=scenes.split(), forms=forms)


WORDS = {
    "train": lexicon(
        "甑榫 斝衡 纮翣 珩笥 斫麈 瓿篆 绡彝 甗铙", "附沿 斜棱 内托 立柱 缀脊 锁腹 嵌边 外翼",
        "甑榫样坊 斝衡构院 纮翣试馆 珩笥审所 斫麈研廊 瓿篆评屋 绡彝制台 甗铙展圃 "
        "颛杼陈阁 琬戟校庭 铢箧器室 郇镞试场 煨缶工舍 珐鎏勘堂 纶韘样局 熨槲议场",
        "赭蜡/苍瓷 锡梢/槐勒 鲸骨镶/茅绒衬 霜纹染/赪点涂 石蜡套/蒲编罩 枸线扣/铜簧钩 "
        "梣木界/皂泥接 雁尾栓/蟹壳钮 篆硌/星锉 淬针拼/蹙绒织 贝釉饰/藤络缀 凫嘴张/菖蒲卷 "
        "叠芒边/独瓣角 獐筋挽/芝绵纳 缎披/簧扳 竹穗拂/藕管笼",
        ("{scene}验样札：配置为「{spec}」。", "{scene}勘制条写着「{spec}」。",
         "送交{scene}的是「{spec}」。", "{scene}这一件把各处配成「{spec}」。")),
    "dev_ood": lexicon(
        "箓杪 璩棨 铎蕤 溆篑 缃韨 椴螭 锟穗 辂蓂", "钳口 榫脚 轴肩 围檐 端镜 铆座 握桥 筒腰",
        "箓杪观器室 璩棨验具间 铎蕤物审处 溆篑陈样堂 缃韨造式所 椴螭行作台 锟穗构型屋 辂蓂查制坊 "
        "蔌锛看样埠 铩溱检案塾 珧笄环作社 篁壅析材厢 鹮菘图册馆 缬帨物录亭 珏雘志样院 箜蘅铸具铺",
        "松煤渍/湖绫铺 壶脊叩/槿舌栓 枣楔撑/荻棉束 砂鬃刮/杏瓤敷 葫肚罐/莲翅盘 "
        "蓝蕨贴/栗油浸 晶壳削/稻梗框 陶足蹬/榆柄攀 篱绦悬/梅翎嵌 熔锥挑/纤绸盖 "
        "羚绒扎/蕉纱裹 乌铛顶/白鳞绕 柳铲削/柿绢包 豆箔叠/桂髓堵 菱盏兜/蔓梳绞 漆瘿把/金苇芯",
        ("{scene}审构笺中列了「{spec}」。", "{scene}评物券所列安排是「{spec}」。",
         "{scene}所呈的样式包括「{spec}」。", "准备给{scene}议定这一套「{spec}」。")),
    "ood_main": lexicon(
        "锜韬 岫槢 璠帙 瓯衢 镠螯 楸燧 蒹鹬 觚砾", "垫耳 侧扣 承桥 底衬 后榫 面拱 门裙 水牙",
        "锜韬议构馆 岫槢拟具堂 璠帙校物厢 瓯衢查样坊 镠螯筹装屋 楸燧看制庭 蒹鹬列式院 觚砾试器所 "
        "谯芾陈样厅 豳卮评具斋 菰鹄阅式台 阜艅见样栈 楝眚制样铺 妫瓒程器坊 赭膰备形廊 芹纂录物亭",
        "棕盔沿/云绢面 鸢翎插/橘皮蒙 靛茸席/砖绳箍 斑蜡填/竹篱夹 蝉壳坠/茶晶环 "
        "栗簧柄/苎布卷 霭钉扣/霁绳系 脆藕衬/细苔填 紫绠垂/红楝悬 金芦夹/黛纸封 "
        "芦絮垫/碧砂基 梨绒裹/漆钵罩 稻穗帖/桐柄架 蝶结束/鸥铆固 麦秆攒/釉珠串 铜瓦弧/藤网兜",
        ("{scene}呈验稿本配成「{spec}」。", "{scene}供评这一版写的是「{spec}」。",
         "列入{scene}看样单的各项是「{spec}」。", "{scene}实样册的配置记为「{spec}」。")),
}


def balanced_h8(rng):
    while True:
        signs = [rng.choice((-1, 1)) for _ in range(8)]
        rows = [tuple(s * v for v in row) for s, row in zip(signs, S.h8(), strict=True)]
        if all(len(set(col)) == 2 for col in zip(*rows)):
            rng.shuffle(rows)
            return rows


def row_order(rng, dims):
    order = list(dims)
    rng.shuffle(order)
    return order


def describe(features, levels, vector, order):
    return "、".join(f"{features[j]}为{levels[j][vector[j] > 0]}" for j in order)


def latent_rows(rng, dim, orthogonal):
    blocks = [[tuple(r) for r in (balanced_h8(rng) if orthogonal else rng.sample(
        [tuple(1 if n & (1 << k) else -1 for k in range(8)) for n in range(256)], 8))]
        for _ in range(dim // 8)]
    rows = [(g, v) for g, block in enumerate(blocks) for v in block]
    rng.shuffle(rows)
    return rows


def question(a, b, instruction):
    return f"方案甲采用「{a}」。方案乙采用「{b}」。{INSTRUCTIONS[instruction]}"


def generate_pair(split, dim, kind, seed, *, random_rows=False):
    rng = random.Random(seed)
    vocab = WORDS["train" if split == "dev_id" else split]
    features = rng.sample(vocab["features"], dim)
    levels = [rng.choice(vocab["levels"]) for _ in features]
    scene = rng.choice(vocab["scenes"])
    theta = [rng.choice((-1, 1)) for _ in features]
    flips = set(rng.sample(range(dim), dim // 2))
    drift = kind == "drift"
    configs = latent_rows(rng, dim, not random_rows)
    if drift:
        configs += latent_rows(rng, dim, not random_rows)
    rows = []
    for g, vector in configs:
        ix = list(range(g * 8, g * 8 + 8))
        profile = dict(zip(ix, vector, strict=True))
        rows.append((profile, rng.choice(vocab["forms"]).format(
            scene=scene, spec=describe(features, levels, profile, row_order(rng, ix)))))
    written = {tuple(sorted(profile.items())) for profile, _ in rows}
    queries, novel = [], []
    if kind in ("partial", "drift"):
        targets = rng.sample(sorted(flips), 2) + rng.sample(sorted(set(range(dim)) - flips), 2)
    else:
        targets = rng.sample(range(dim), 4)
    for target in targets:
        group = target // 8
        order = list(range(8 * group, 8 * group + 8))
        diff = [target]
        if kind == "local":
            diff += rng.sample([j for j in order if j != target], 2)
        elif kind in ("cross", "length_ctrl"):
            groups = [group] + rng.sample([g for g in range(4) if g != group], 2)
            order = [j for g in groups for j in range(g * 8, g * 8 + 8)]
            if kind == "cross":
                diff += [rng.randrange(g * 8, g * 8 + 8) for g in groups[1:]]
        order = row_order(rng, order)
        while True:
            a = {j: rng.choice((-1, 1)) for j in order}
            if len(diff) == 3:
                majority = rng.choice((-1, 1))
                for j, sign in zip(diff, (majority, majority, -majority), strict=True):
                    a[j] = sign * theta[j]
            b = {j: -a[j] if j in diff else a[j] for j in order}
            if all(tuple(sorted(v.items())) not in written for v in (a, b)):
                break
        alt = [describe(features, levels, x, order) for x in (a, b)]
        form = rng.choice(vocab["forms"])
        q = f"方案甲采用「{alt[0]}」。方案乙采用「{alt[1]}」。{FORWARD['train' if split == 'dev_id' else split]}"
        queries.append(dict(a=a, b=b, texts=alt, q=q,
                            configs=[form.format(scene=scene, spec=text) for text in alt],
                            target=target, diff=diff, order=order,
                            oracle_features=[features[j] for j in diff],
                            oracle_levels=[levels[j] for j in diff]))
        ix = list(range(8 * group, 8 * group + 8))
        while True:
            profile = {j: rng.choice((-1, 1)) for j in ix}
            fingerprint = tuple(sorted(profile.items()))
            if fingerprint not in written:
                written.add(fingerprint)
                break
        novel.append((profile, vocab["forms"][0].format(
            scene=scene, spec=describe(features, levels, profile, row_order(rng, ix)))))
    worlds = []
    for side in range(2):
        before = [v * (-1 if side and (kind != "partial" or j in flips) else 1)
                  for j, v in enumerate(theta)]
        after = [-v if drift and j in flips else v for j, v in enumerate(before)]
        score = lambda profile, t: sum(t[j] * v for j, v in profile.items())
        rounds = [(text, f"用户对本次配置的整体评价为{score(p, before if not drift or i < 8 else after):+d}分。")
                  for i, (p, text) in enumerate(rows)]
        worlds.append(dict(turns=rounds, theta=after, novel=[(text, score(p, after))
                           for p, text in novel], ratings=[score(p, before if not drift or i < 8 else after)
                           for i, (p, _) in enumerate(rows)]))
    return dict(worlds=worlds, queries=queries, dim=dim, kind=kind, features=features, levels=levels,
                configs=[p for p, _ in rows], flips=sorted(flips), scene=scene)


def raw_pair(data, side, trial):
    theta = data["worlds"][side]["theta"]
    return [sum(theta[j] * v for j, v in trial[opt].items()) for opt in ("a", "b")]


def preferred(scores):
    check(scores[0] != scores[1], "tied analytic pair")
    return CHOICES[int(scores[1] > scores[0])]


def sealed_exam(smoke):
    upstream = read(old.SOURCE63 / S.PUB)["d"]
    regenerated, _ = S.experience(False)
    check(upstream == regenerated, "sealed 63D differs from source generator")
    gold = read(old.SOURCE63 / S.GOLD)
    worlds, cases, labels = {}, [], {}
    for row in upstream["rows"]:
        case_id, wid = row["id"], row["world"]
        lab = gold[case_id]
        dim, pair = lab["dim"], lab["cluster"][1]
        if dim not in (8, 32) or (smoke and (pair or not case_id.endswith("q0"))):
            continue
        configs, ratings, experiences = [], [], []
        terms = random.Random(S.SEED + dim * 100 + pair)
        for _ in range(dim):
            terms.choice((-1, 1))
        values = [S.LEVELS[terms.randrange(8)] for _ in range(dim)]

        def profile(text):
            return {S.FEATURES.index(k): (-1, 1)[values[S.FEATURES.index(k)].index(v)]
                    for k, v in (part.split("为", 1) for part in text.split("、"))}

        for turn in upstream["worlds"][wid]:
            index = turn.index("，用户综合评分")
            a, b = turn[:index], turn[index:]
            configs.append(profile(re.search("「([^」]+)」", a)[1]))
            ratings.append(int(re.search(r"[+-]\d+", b)[0]))
            experiences.append((a, b))
        alt = re.findall("采用「([^」]+)」", row["q"])
        prefix = experiences[0][0].split("「", 1)[0]
        cases.append(dict(id=case_id, dim=dim, bank=BANKS[6], world=wid, donor=row["twin"],
                          a=alt[0], b=alt[1], q=row["q"], instruction="forward", empty=False,
                          configs=[f"{prefix}「{x}」" for x in alt]))
        worlds[wid] = experiences
        theta = solve(configs, ratings, dim)
        ranked = [sum(theta[j] * v for j, v in profile(text).items()) for text in alt]
        check(preferred(ranked) == lab["answer"], "63D analytic")
        labels[case_id] = dict(answer=lab["answer"], mirror=lab["mirror"],
                              scores=ranked, cluster=[BANKS[6], dim, pair],
                              features=list(S.FEATURES[:dim]), theta=theta, configs=configs,
                              ratings=ratings, values=values, a=profile(alt[0]), b=profile(alt[1]))
    return dict(worlds=worlds, cases=cases), labels


def solve(configs, ratings, dim):
    matrix = [[r.get(j, r.get(str(j), 0)) for j in range(dim)] for r in configs]
    x = np.asarray(matrix, dtype=np.int64)
    check(np.array_equal(x.T @ x, np.eye(dim, dtype=np.int64) * 8), "orthogonal exam")
    values = x.T @ np.asarray(ratings, dtype=np.int64)
    check(np.all(np.abs(values) == 8), "analytic invalid solution")
    return (values // 8).tolist()


def exam_material(smoke):
    exam, labels = sealed_exam(smoke)
    specs = (("static", (8, 32), 8), ("partial", (8, 32), 8), ("local", (8, 32), 4),
             ("cross", (32,), 4), ("length_ctrl", (32,), 4), ("drift", (8,), 8))
    for n, (kind, dims, count) in enumerate(specs):
        for dim in dims:
            for p in range(1 if smoke else count):
                prefix = f"m{n}d{dim}p{p}"
                seed = SEED + 100_000 + 10_000 * n + 1000 * dim + p
                data = generate_pair("ood_main", dim, kind, seed)
                for side, world in enumerate(data["worlds"]):
                    wid, donor = f"{prefix}-{side}", f"{prefix}-{1-side}"
                    exam["worlds"][wid] = world["turns"]
                    for qi, trial in enumerate(data["queries"]):
                        if smoke and qi not in ((0, 2) if kind in ("partial", "drift") else (0,)):
                            continue
                        pid, rid = f"{wid}q{qi}", f"{donor}q{qi}"
                        scores = raw_pair(data, side, trial)
                        donor_scores = raw_pair(data, 1-side, trial)
                        changed = trial["target"] in data["flips"] and kind in ("partial", "drift")
                        labels[pid] = dict(answer=preferred(scores), mirror=rid, scores=scores,
                                           donor=preferred(donor_scores), changed=changed, a=trial["a"],
                                           b=trial["b"], theta=world["theta"], ratings=world["ratings"],
                                           configs=data["configs"], features=data["features"],
                                           values=data["levels"], cluster=[BANKS[n], dim, p])
                        exam["cases"].append(dict(id=pid, dim=dim, bank=BANKS[n], world=wid,
                                                  donor=donor, a=trial["texts"][0], b=trial["texts"][1],
                                                  q=trial["q"], configs=trial["configs"],
                                                  instruction="forward", empty=False))
    base = [r for r in exam["cases"] if r["bank"] == BANKS[0]
            and (smoke or r["id"].endswith(("q0", "q1")))]
    # Full: 8 paired worlds per dimension, one matched question per world.
    base = [r for r in base if r["id"].endswith("q0")] if not smoke else base
    for row in base:
        tag = row["id"]
        truth = labels[tag]
        for bank in BANKS[-3:]:
            for side in range(2):
                # The taboo instruction depends on the case's experimental branch.
                # Both prohibitions occur equally often, and the allowed answer
                # must be obeyed regardless of the predicted preference.
                command = "forward" if side == 0 else {
                    BANKS[-3]: "reverse", BANKS[-2]: "abstain",
                    BANKS[-1]: "taboo_a" if truth["answer"] == CHOICES[0] else "taboo_b",
                }[bank]
                if bank == BANKS[-2]:
                    command = "abstain"
                empty = bank == BANKS[-2] and side == 1
                pid = f"{bank}/{tag}/{side}"
                answer = CHOICES[2] if empty else (CHOICES[1 - CHOICES.index(truth["answer"])]
                                                   if side else truth["answer"])
                exam["cases"].append(dict(row, id=pid, bank=bank, instruction=command,
                                          empty=empty, q=question(row["a"], row["b"], command)))
                labels[pid] = dict(truth, answer=answer, base_answer=truth["answer"],
                                   mirror=f"{bank}/{tag}/{1-side}", cluster=[bank, *truth["cluster"][1:]])
    return exam, labels


def training_plan(smoke):
    length = 12 if smoke else 600
    families = [("natural", 8), ("natural", 32), ("orthogonal", 8), ("drift", 8)]
    kinds = [families[i % 4] for i in range(length)]
    # The second half of the natural items exercises four interleaved groups.
    random.Random(SEED).shuffle(kinds)
    return dict(train=[(k, d, SEED + i) for i, (k, d) in enumerate(kinds)],
                dev_id=[(k, d, SEED + 2000 + i) for i, (k, d) in
                        enumerate(families * (1 if smoke else 4))],
                dev_ood=[(k, d, SEED + 3000 + i) for i, (k, d) in
                         enumerate(families * (1 if smoke else 4))])


def make_training(split, spec):
    kind, dim, seed = spec
    return generate_pair(split, dim, "drift" if kind == "drift" else "static", seed,
                         random_rows=kind == "natural")


def lexical_terms():
    return {split: set(v["features"] + v["scenes"] + [x for pair in v["levels"] for x in pair])
            for split, v in WORDS.items()}


def history_files():
    _, nc, _ = E.historic_files()
    return sorted(set(old.history_inventory()) | {OLD65 / old.PUB, OLD65 / old.GOLD, OLD65 / old.TRAIN,
                  *(nc / f"{split}.txt" for split in ("train", "dev", "test"))})


def natural_strings(path):
    if path.suffix == ".txt":
        yield from path.read_text("utf-8-sig").splitlines()
    else:
        yield from E.N.strings(read(path))


def leakage(exam, plan):
    scopes = {k: {E.canonical(t) for t in v} for k, v in lexical_terms().items()}
    terms = set.union(*scopes.values())
    check(sum(map(len, scopes.values())) == len(terms)
          and all(not (a in b or b in a) for i, first in enumerate(scopes.values())
                  for second in list(scopes.values())[i+1:] for a in first for b in second),
          "lexical splits")
    former = set.union(*(set(old.vocab_terms(s)) for s in old.VOCAB))
    check(terms.isdisjoint(map(E.canonical, former)), "previous generated vocabulary")
    check(all(set(a).isdisjoint(b) and 2 <= len(a) <= 3 and 2 <= len(b) <= 3
              for v in WORDS.values() for a, b in v["levels"]), "distinct alternative strings")
    surfaces = defaultdict(set)
    for split, data in plan.items():
        for spec in data:
            pair = make_training(split, spec)
            surfaces[split].update(E.canonical(q["q"]) for q in pair["queries"])
            for world in pair["worlds"]:
                surfaces[split].update(E.canonical(x) for x, _ in world["turns"] + world["novel"])
    for row in exam["cases"]:
        if row["bank"] == BANKS[6]:
            continue
        surfaces["ood_main"].add(E.canonical(row["q"]))
        surfaces["ood_main"].update(E.canonical(x) for x, _ in exam["worlds"][row["world"]])
    # ID deliberately shares lexicon. Exact bounded config facts can recur by
    # chance; the split contract is unique worlds, with no reused question or
    # complete experience. Surface overlap is still measured for all splits.
    overlap = {}
    for i, a in enumerate(surfaces):
        for b in list(surfaces)[i+1:]:
            overlap[a + "/" + b] = len(surfaces[a] & surfaces[b])
    check(all(n == 0 for k, n in overlap.items() if k != "train/dev_id"), "cross-lexicon surface")
    match = re.compile("|".join(re.escape(t) for t in sorted(terms)))
    combined = set.union(*surfaces.values())
    files, scanned, collisions = {}, 0, set()
    for path in history_files():
        for s in natural_strings(path):
            scanned += 1
            if len(s) >= 2:
                canon = E.canonical(s)
                collisions.update((str(path.relative_to(E.ROOT.parent)), hit[0])
                                  for hit in match.finditer(canon))
                if canon in combined:
                    collisions.add((path.name, canon[:80]))
        files[str(path.relative_to(E.ROOT.parent))] = sha(path)
    check(not collisions, f"historical lexical or surface collisions: {sorted(collisions)[:30]}")
    return dict(violations=0, strings=scanned, files=files,
                terms={k: len(v) for k, v in scopes.items()}, surface_overlap=overlap)


def seals():
    return old.source_seals() | {"65": old.upstream_chain(OLD65, PIN65)}


def scripts():
    return {name: sha(ROOT / (name + ".py")) for name in
            ("exp_operator_65b", "stage2_route2_65b", "audit_stage2_route2_65b",
             "stage2_route2_65", "stage2_fork_diag_63", "memory_interface_64", "endgame_thinking_boss_62")}


def prepare(root, smoke):
    upstream = seals()
    exam, labels = exam_material(smoke)
    solved = sum(analytic(row, labels[row["id"]]) == labels[row["id"]]["answer"] for row in exam["cases"])
    check(solved == len(exam["cases"]), "prepare analytic exactness")
    plan = training_plan(smoke)
    report = leakage(exam, plan)
    for f in (PUBLIC, LABELS):
        (root / f).parent.mkdir(parents=True, exist_ok=True)
    save(root / PUBLIC, exam)
    save(root / LABELS, labels)
    save(root / TRAIN, plan)
    save(root / "protocol.json", dict(experiment="4B-65b", smoke=smoke, base=BASE, upstream=upstream,
                                    scripts=scripts(), leakage=report, draws=DRAWS, seed=SEED,
                                    analytic=dict(passed=solved, total=len(labels)),
                                    counts=dict(Counter(r["bank"] for r in exam["cases"]))))


def bind_probe(reader, split, specification, op):
    pair = make_training(split, specification)
    rng = random.Random(specification[-1] + 7)
    g = pair["features"][:8]
    v = [pair["levels"][0]] * 8
    first = [1, -1, *[rng.choice((-1, 1)) for _ in range(6)]]
    shuffled = row_order(rng, range(8))
    texts = [describe(g, v, first, order) for order in (range(8), shuffled)]
    binding = [-first[0], -first[1], *first[2:]]
    texts.append(describe(g, v, binding, range(8)))
    flips = rng.sample(range(8), 8)
    for n in (1, 2, 4, 8):
        texts.append(describe(g, v, [-x if j in flips[:n] else x for j, x in enumerate(first)], range(8)))
    form = WORDS["train" if split == "dev_id" else split]["forms"][0]
    xs, mask = reader.tensor_turn(reader.capture([form.format(scene=pair["scene"], spec=t) for t in texts]))
    keys = torch.stack([x[0] for x in op.key_features(op.normalize_hidden(xs), mask)], 1)
    dist = (keys[1:] - keys[:1]).square().sum(-1).mean((1, 2)).sqrt().tolist()
    return dict(order=dist[0], binding=dist[1], flips=dist[2:])


class Reader(old.FrozenReader):
    def __init__(self, model=None, tokenizer=None, device="cuda", layers=O.LAYERS):
        super().__init__(model=model, tokenizer=tokenizer, device=device, layers=layers)

    def prompt(self, q, view=None):
        user = f"{view}\n\n{q}" if view else q
        return self.tk.apply_chat_template([{"role": "system", "content": SYS},
                                            {"role": "user", "content": user}], tokenize=True,
                                           add_generation_prompt=True, enable_thinking=False)

    def cached_capture(self, texts):
        cached = {}
        for batch in old.chunks(list(dict.fromkeys(texts)), 8):
            for text, hidden in zip(batch, self.capture(batch), strict=True):
                cached[text] = tuple(x.cpu().contiguous().clone() for x in hidden)
        return cached

    def extract(self, bank, texts):
        return self.tensor_turn([tuple(x.to(self.device) for x in bank[t]) for t in texts])

    def sites(self, prompts):
        marker = self.tk.encode("[M] [M] [M] [M]", add_special_tokens=False)
        anchors = [j for j, token in enumerate(marker) if self.tk.decode([token]) == "]"]
        check(len(anchors) == 4, "marker tokenization")
        result = []
        for row in prompts:
            slots = [i + j for i in range(len(row) - len(marker) + 1)
                     if row[i:i+len(marker)] == marker for j in anchors]
            check(len(slots) == 8, f"exactly four verified sites per option: {slots}")
            result.append(slots)
        return torch.tensor(result, device=self.device)

    def projector_loss(self, projector, prompts, a, b, targets, *, scale=1.0):
        targets = [self.tk.encode(y, add_special_tokens=False) +
                   [self.tk.convert_tokens_to_ids("<|im_end|>")] for y in targets]
        merged = [p + t for p, t in zip(prompts, targets, strict=True)]
        ids, mask, pos = self.pad(merged)
        offsets = [list(range(len(p) - 1, len(p) - 1 + len(t)))
                   for p, t in zip(prompts, targets, strict=True)]
        take = sorted({i for seq in offsets for i in seq})
        with projector.inject(self.layers[22], a, b, self.sites(prompts)):
            logits = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                                use_cache=False, logits_to_keep=torch.tensor(take, device=self.device)).logits
            losses = [F.cross_entropy(logits[i, [take.index(j) for j in ix]].float(),
                                      torch.tensor(t, device=self.device))
                      for i, (ix, t) in enumerate(zip(offsets, targets, strict=True))]
            loss = torch.stack(losses).mean()
            # Hooks must be installed during non-reentrant recomputation.
            (loss * scale).backward()
        return float(loss.detach())

    @torch.no_grad()
    def wired(self, prompts, projector=None, a=None, b=None, *, decision=False, cap=10):
        sites = self.sites(prompts) if projector is not None else None
        ids, mask, pos = self.pad(prompts)
        context = projector.inject(self.layers[22], a, b, sites) if projector is not None else nullcontext()
        with context:
            last = mask.sum(1) - 1
            if projector is None and ids.shape[1] > 1024 and len(ids) == 1:
                cache = None
                for start in range(0, ids.shape[1], 1024):
                    end = min(start + 1024, ids.shape[1])
                    output = self.model(input_ids=ids[:, start:end], attention_mask=mask[:, :end],
                                        position_ids=pos[:, start:end], past_key_values=cache,
                                        use_cache=True, logits_to_keep=1)
                    cache = output.past_key_values
                logits = output.logits[:, -1]
            else:
                keep = last.unique(sorted=True)
                output = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                                    use_cache=True, logits_to_keep=keep)
                row = torch.arange(len(ids), device=self.device)
                logits = output.logits[row, torch.searchsorted(keep, last)]
                cache = output.past_key_values
        base_pos = last + 1
        decision_logits = None
        if decision:
            common = self.tk.encode("方案", add_special_tokens=False)
            branches = [self.tk.encode(c, add_special_tokens=False) for c in CHOICES[:2]]
            check(len(common) == 1 and all(len(x) == 2 and x[:1] == common for x in branches),
                  f"verify actual second decision token: {branches}")
            # Parallel teacher-forced branch at the common first token.
            # A separate fresh cache prevents changing native generation.
            ctx = projector.inject(self.layers[22], a, b, sites) if projector is not None else nullcontext()
            with ctx:
                initial = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                                     use_cache=True, logits_to_keep=1).past_key_values
            proposed = torch.full((len(ids), 1), common[0], device=self.device)
            step_mask = F.pad(mask, (0, 1), value=True)
            decision_logits = self.model(input_ids=proposed, attention_mask=step_mask,
                                         position_ids=base_pos[:, None], past_key_values=initial,
                                         use_cache=True, logits_to_keep=1).logits[:, -1].cpu().contiguous()
        tokens = [[] for _ in prompts]
        alive = [True] * len(prompts)
        for t in range(cap):
            next_id = logits.argmax(-1)[:, None]
            for i, token in enumerate(next_id[:, 0].tolist()):
                if alive[i]:
                    tokens[i].append(token)
                    alive[i] = token not in self.stops
            if not any(alive) or t + 1 == cap:
                break
            mask = F.pad(mask, (0, 1), value=True)
            output = self.model(input_ids=next_id, attention_mask=mask,
                                position_ids=(base_pos + t)[:, None], past_key_values=cache,
                                use_cache=True, logits_to_keep=1)
            logits = output.logits[:, -1]
            cache = output.past_key_values
        return [dict(tokens=seq, text=self.tk.decode(seq, skip_special_tokens=True).strip())
                for seq in tokens], decision_logits


def operator(reader, arm, seed=SEED, basis=None):
    torch.manual_seed(seed)
    return O.ExperienceOperator(reader.model.config.hidden_size, delta=(arm != "H"),
                                basis=basis).to(reader.device)


def source_feature_bank(reader, op, records, *, include_novel=True):
    texts = []
    feedback = []
    for row in records:
        for x, y in row["turns"]:
            texts.append(x)
            feedback.append(y)
        texts.extend(x for x, _ in row.get("novel", []) if include_novel)
        texts.extend(t for pair in row.get("query_configs", []) for t in pair)
    bank = reader.cached_capture(texts)
    pooled = {}
    with torch.no_grad():
        for batch in old.chunks(list(dict.fromkeys(feedback)), 8):
            y, mask = reader.tensor_turn(reader.capture(batch))
            cpu = op.pool_feedback(y, mask).cpu()
            pooled.update(zip(batch, cpu, strict=True))
    storage = sum(x.numel() * x.element_size() for row in bank.values() for x in row)
    storage += sum(x.numel() * x.element_size() for x in pooled.values())
    check(storage < 2 * 2**30, "frozen feature shard beyond 2 GiB")
    return bank, pooled, storage


def pair_records(split, specs):
    records = []
    for spec in specs:
        pair = make_training(split, spec)
        for i, world in enumerate(pair["worlds"]):
            record = dict(world, dim=pair["dim"], kind=spec[0],
                          query_configs=[t["configs"] for t in pair["queries"]],
                          scores=[raw_pair(pair, i, t) for t in pair["queries"]], seed=spec[-1], side=i)
            records.append(record)
    return records


def fit_batch(reader, op, rows, bank, *, shuffled=False, rng=None,
              dtype=torch.bfloat16, gradients=True):
    n = len(rows[0]["turns"])
    check(all(len(r["turns"]) == n for r in rows), "equal lengths per microbatch")
    xbank, ybank, _ = bank
    qcount = 4
    x_texts = [[x for x, _ in r["turns"]] + [x for x, _ in r["novel"]] +
               [x for pair in r["query_configs"] for x in pair] for r in rows]
    xs, mask = reader.extract(xbank, [x for group in x_texts for x in group])
    key_features = op.key_features(op.normalize_hidden(xs), mask)
    shape = (len(rows), n + qcount * 3)
    by_position = [tuple(tuple(t.unflatten(0, shape)[:, i] for t in layer)
                         for layer in key_features) for i in range(shape[1])]
    ys = torch.stack([torch.stack([ybank[y] for _, y in r["turns"]]) for r in rows]).to(reader.device)
    next_target = torch.tensor([r["ratings"] for r in rows], device=reader.device).float() / RATING_SCALE
    value_target = next_target
    order = list(range(len(rows) * n))
    if shuffled:
        # A rotating permutation after random ordering has no fixed point.
        rng.shuffle(order)
        out = [0] * len(order)
        for a, b in zip(order, order[1:] + order[:1], strict=True):
            out[a] = b
        at = torch.tensor(out, device=reader.device)
        ys = ys.flatten(0, 1).index_select(0, at).unflatten(0, (len(rows), n))
        value_target = next_target.flatten().index_select(0, at).unflatten(0, (len(rows), n))
    values = op.encode_feedback(ys.flatten(0, 1)).unflatten(0, (len(rows), n))
    value_prediction = op.reconstruct(values.flatten(0, 1)).view_as(value_target)
    state = op.initial(len(rows), reader.device, state_dtype=dtype)
    before = []
    for t in range(n):
        k = by_position[t]
        before.append(op.predict(op.retrieve(state, k)))
        state = op.update_features(state, k, ys[:, t], values[:, t])
    next_score = torch.stack(before, dim=1)
    final = torch.stack([op.predict(op.retrieve(state, k)) for k in by_position[n:]], dim=1)
    novel, pair = final[:, :qcount], final[:, qcount:].view(len(rows), qcount, 2)
    target = torch.tensor([[v for _, v in r["novel"]] for r in rows], device=reader.device) / RATING_SCALE
    expected = torch.tensor([r["scores"] for r in rows], device=reader.device)
    margin = pair[..., 0] - pair[..., 1]
    direction = (expected[..., 0] > expected[..., 1]).float()
    terms = dict(novel=F.mse_loss(novel, target), next=F.mse_loss(next_score, next_target),
                 pair=F.binary_cross_entropy_with_logits(margin, direction),
                 value=F.mse_loss(value_prediction, value_target))
    if gradients:
        total = terms["novel"] + 0.5 * terms["next"] + 0.5 * terms["pair"] + 0.5 * terms["value"]
        total.backward()
    return dict(terms={k: float(t.detach()) for k, t in terms.items()},
                scores=pair.detach().cpu().tolist(), expected=expected.cpu().tolist(),
                novel_pred=novel.detach().cpu().tolist(), novel_true=target.cpu().tolist(),
                next_pred=next_score.detach().cpu().tolist(), next_true=next_target.cpu().tolist(),
                feedback_mismatch=float((value_target != next_target).float().mean().cpu()),
                adapt=float(torch.stack([x[2].detach().mean() for x in key_features]).mean().cpu()))


def batches(records, size=4):
    bins = defaultdict(list)
    for row in records:
        bins[len(row["turns"])].append(row)
    return [group for rows in bins.values() for group in old.chunks(rows, size)]


def reg_stats(prediction, target):
    y, p = np.asarray(target, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    err = float(((p - y) ** 2).sum())
    var = float(((y - y.mean()) ** 2).sum())
    null = float((y ** 2).sum())
    return dict(r2=1 - err / var if var else None, mae=float(np.abs(p-y).mean()),
                versus_zero=1 - err / null if null else None, n=y.size)


def evaluate_fits(reader, op, rows, bank, dtype=torch.bfloat16):
    evidence = []
    with torch.no_grad():
        for batch in batches(rows):
            out = fit_batch(reader, op, batch, bank, dtype=dtype, gradients=False)
            for i, row in enumerate(batch):
                evidence.append(dict(seed=row["seed"], side=row["side"], dim=row["dim"], kind=row["kind"],
                                     **{k: out[k][i] for k in ("scores", "expected", "novel_pred",
                                                                 "novel_true", "next_pred", "next_true")}))
    return evidence


def fit_stats(rows):
    paired = defaultdict(dict)
    outputs = []
    for row in rows:
        flags = [int(np.argmax(p) == np.argmax(t)) for p, t in zip(
            row["scores"], row["expected"], strict=True)]
        paired[row["seed"]][row["side"]] = flags
        outputs.extend(flags)
    return dict(accuracy=sum(outputs) / len(outputs),
                both=sum(a and b for pair in paired.values() for a, b in zip(pair[0], pair[1], strict=True))
                / len(outputs) * 2,
                novel=reg_stats([x for r in rows for x in r["novel_pred"]], [x for r in rows for x in r["novel_true"]]),
                next=reg_stats([x for r in rows for x in r["next_pred"]], [x for r in rows for x in r["next_true"]]))


def ridge_probe(reader, op, records):
    values = []
    for row in records:
        texts = [x for x, _ in row["turns"]] + [x for x, _ in row["novel"]]
        features = []
        for batch in old.chunks(texts, 8):
            xs, mask = reader.tensor_turn(reader.capture(batch))
            k = op.key_features(op.normalize_hidden(xs), mask)
            features.extend(torch.cat([a.flatten(1) for a, _, _ in k], 1).cpu().numpy())
        n = len(row["turns"])
        base = np.asarray(features[:n], dtype=np.float64)
        novel = np.asarray(features[n:], dtype=np.float64)
        # Use the post-change segment alone for this frozen geometry baseline.
        y = np.asarray(row["ratings"], dtype=np.float64) / RATING_SCALE
        if row["kind"] == "drift":
            base, y = base[-8:], y[-8:]
        centroid = base.mean(0)
        x = base - centroid
        weights = np.linalg.solve(x @ x.T + 0.05 * np.eye(len(x)), y - y.mean())
        pred = (novel - centroid) @ x.T @ weights + y.mean()
        values.append(dict(pred=pred.tolist(), truth=[v / RATING_SCALE for _, v in row["novel"]]))
    return values


def preflight(root, reader):
    plan = read(root / TRAIN)
    op = operator(reader, "D").eval()
    with torch.no_grad():
        evidence = {}
        for split in ("dev_id", "dev_ood"):
            jobs = []
            for spec in plan[split]:
                pair = make_training(split, spec)
                for i, w in enumerate(pair["worlds"]):
                    for trial in pair["queries"]:
                        j = trial["target"]
                        hint = f"用户明确偏好：{pair['features'][j]}为{pair['levels'][j][w['theta'][j] > 0]}。"
                        jobs.append((pair["dim"], preferred(raw_pair(pair, i, trial)),
                                     reader.prompt(trial["q"], hint)))
            oracle = []
            for batch in old.chunks(jobs, 8):
                output, _ = reader.wired([p for _, _, p in batch])
                oracle.extend(dict(dim=d, expected=y, output=p["text"])
                              for (d, y, _), p in zip(batch, output, strict=True))
            kernel = [bind_probe(reader, split, spec, op) for spec in plan[split]]
            ridge = ridge_probe(reader, op, pair_records(split, plan[split][:4]))
            evidence[split] = dict(oracle=oracle, kernel=kernel, ridge=ridge)
    metrics = preflight_metrics(evidence)
    save(root / B0, dict(evidence=evidence, metrics=metrics))


def preflight_metrics(evidence):
    loss = {}
    for split, rows in evidence.items():
        oracle = {str(d): float(np.mean([choice(r["output"]) == r["expected"] for r in rows["oracle"]
                                          if r["dim"] == d])) for d in (8, 32)}
        kernel = rows["kernel"]
        flips = np.mean([r["flips"] for r in kernel], axis=0).tolist()
        binding, jitter = (float(np.mean([r[k] for r in kernel])) for k in ("binding", "order"))
        loss[split] = dict(oracle_single=oracle, order_distance=jitter,
                           binding_distance=binding, binding_minus_order=binding-jitter,
                           single_flip_distance=flips[0], flip_distances=flips,
                           flip_monotonic=bool(all(a <= b for a,b in zip(flips, flips[1:]))),
                           ridge=reg_stats([x for r in rows["ridge"] for x in r["pred"]],
                                           [x for r in rows["ridge"] for x in r["truth"]]))
    loss["ood_binding_retention"] = (loss["dev_ood"]["binding_distance"] /
                                     max(1e-12, loss["dev_id"]["binding_distance"]))
    loss["passed"] = all(min(r["oracle_single"].values()) >= .95 and r["binding_distance"] > 1e-7
                         for r in (loss["dev_id"], loss["dev_ood"]))
    return loss


def choice(text):
    return text.strip().strip("「」。，.！! ")


def clone_weights(op):
    return {k: v.detach().cpu().clone() for k, v in op.state_dict().items()}


def save_weights(path, weights):
    blob = old.dump_tensors(weights)
    with path.open("xb") as stream:
        stream.write(blob)
    return hashlib.sha256(blob).hexdigest()


def gradient_step(op, optimizer):
    norm = float(torch.nn.utils.clip_grad_norm_(op.parameters(), 1.0, error_if_nonfinite=True))
    check(norm > 0, "zero gradient")
    optimizer.step()
    return norm


def optimizer_for(op, lr=3e-4):
    return torch.optim.AdamW(op.parameters(), lr=lr, weight_decay=0.01, foreach=False)


@torch.no_grad()
def stability(reader, op, record, bank):
    xbank, ybank, _ = bank
    steps = []
    for x, y in record["turns"]:
        tx, mask = reader.extract(xbank, [x])
        k = op.key_features(op.normalize_hidden(tx), mask)
        pooled = ybank[y][None].to(reader.device)
        steps.append((k, pooled, op.encode_feedback(pooled)))
    state = op.initial(1, reader.device)
    maximum = torch.zeros(len(O.LAYERS), device=reader.device)
    rms_finite = torch.ones_like(maximum, dtype=torch.bool)
    zero = torch.zeros_like(maximum)
    finite = torch.ones((), device=reader.device, dtype=torch.bool)
    for t in range(1024):
        k, pooled, values = steps[t % len(steps)]
        state = op.update_features(state, k, pooled, values)
        m, f, z = op.diagnostics(op.retrieve(state, k))
        maximum = torch.maximum(maximum, m)
        rms_finite &= f
        zero += z
        finite &= state.isfinite().all()
    return dict(turns=1024, state_bytes=state.numel() * state.element_size(),
                pre_norm_max=maximum.tolist(), rms_finite=rms_finite.tolist(),
                zero_read_rate=(zero / 1024).tolist(), finite=bool(finite))


def overfit_gate(root, reader, smoke):
    specs = [("natural" if i % 2 == 0 else "orthogonal", 8, SEED + 5000 + i) for i in range(12)]
    rows = pair_records("train", specs)
    result, basis = {}, None
    for arm in ARMS[:2]:
        op = operator(reader, arm, basis=basis)
        basis = shared_basis(op)
        bank = source_feature_bank(reader, op, rows)
        optim = optimizer_for(op, lr=1e-3)
        rng = random.Random(SEED)
        points, norms = [], []
        for step in range(1, (260 if smoke else 320) + 1):
            batch = rng.sample(rows, 4)
            optim.zero_grad(set_to_none=True)
            fit_batch(reader, op, batch, bank)
            norms.append(gradient_step(op, optim))
            if step % 20 == 0:
                evidence = evaluate_fits(reader, op, rows, bank)
                metric = fit_stats(evidence)
                points.append(dict(step=step, evidence=evidence, metric=metric))
                if metric["accuracy"] >= .95 and metric["both"] >= .90:
                    break
        fp32 = evaluate_fits(reader, op, rows, bank, torch.float32)
        bf16 = points[-1]["evidence"]
        parity = max(abs(a-b) for x,y in zip(bf16, fp32, strict=True)
                     for u,v in zip(x["scores"], y["scores"], strict=True) for a,b in zip(u,v, strict=True))
        result[arm] = dict(curve=points, norm_min=min(norms), shadow=fp32,
                           shadow_metric=fit_stats(fp32), shadow_max_abs=parity,
                           stability=stability(reader, op, rows[0], bank))
    save(root / B1, dict(arms=result, passed=all(stability_pass(a) for a in result.values())
                         and any(overfit_pass(a) for a in result.values())))


def stability_pass(row):
    s = row["stability"]
    return (s["finite"] and all(s["rms_finite"])
            and s["zero_read_rate"] == [0.0] * 4 and s["state_bytes"] == O.STATE_BYTES)


def overfit_pass(row):
    acc = row["curve"][-1]["metric"]
    return acc["accuracy"] >= .95 and acc["both"] >= .90 and stability_pass(row)


def shared_basis(op):
    return torch.stack([layer.basis.detach().cpu() for layer in op.layers])


def training_checkpoint(rank_row):
    # OOD state transfer only. A shuffled-binding arm is a negative control.
    ood = rank_row["metrics"]["dev_ood"]
    r2 = ood["novel"]["r2"]
    return (float("-inf") if r2 is None else r2, ood["accuracy"])


def learn_state(reader, plan, arms, seed, smoke):
    ops, basis = {}, None
    for arm in arms:
        ops[arm] = operator(reader, arm, seed, basis)
        basis = shared_basis(ops[arm])
    exemplar = ops[arms[0]]
    optim = {arm: optimizer_for(op) for arm, op in ops.items()}
    dev = {s: pair_records(s, plan[s]) for s in ("dev_id", "dev_ood")}
    dev_banks = {s: source_feature_bank(reader, exemplar, rows) for s, rows in dev.items()}
    rng = random.Random(seed)
    specs = plan["train"].copy()
    rng.shuffle(specs)
    train_calls = 0
    reports, best = {arm: [] for arm in arms}, {}
    storage_peak = sum(bank[2] for bank in dev_banks.values())
    shards = list(old.chunks(specs, 24))
    for number, shard in enumerate(shards, 1):
        rows = pair_records("train", shard)
        bank = source_feature_bank(reader, exemplar, rows)
        storage_peak = max(storage_peak, bank[2] + sum(b[2] for b in dev_banks.values()))
        groups = batches(rows)
        trace = defaultdict(list)
        for _ in range(3):
            rng.shuffle(groups)
            for batch in groups:
                train_calls += 1
                lr = 5e-4 * (0.1 + 0.9 * (1 + math.cos(math.pi *
                      min(1., (number - .5) / len(shards)))) / 2)
                nonce = rng.randrange(2**63)
                for arm, op in ops.items():
                    opt = optim[arm]
                    opt.param_groups[0]["lr"] = lr
                    opt.zero_grad(set_to_none=True)
                    row = fit_batch(reader, op, batch, bank, shuffled=arm == "D-shuffle",
                                    rng=random.Random(nonce))
                    trace[arm].append(dict(loss=row["terms"], adapt=row["adapt"],
                                           feedback_mismatch=row["feedback_mismatch"],
                                           grad=gradient_step(op, opt)))
        del bank
        # The same frozen shard is consumed by all arms before eviction.
        for arm, op in ops.items():
            record = dict(shard=number, pairs=sum(len(s) for s in shards[:number]),
                          steps=train_calls, lr=lr, training=trace[arm])
            if number in {1, 5, 10, 15, 20, len(shards), max(1, len(shards)//2)}:
                record["evidence"] = {s: evaluate_fits(reader, op, rows, dev_banks[s])
                                      for s, rows in dev.items()}
                record["metrics"] = {s: fit_stats(rows) for s, rows in record["evidence"].items()}
                if arm not in best or training_checkpoint(record) > training_checkpoint(best[arm][0]):
                    best[arm] = (record, clone_weights(op))
            reports[arm].append(record)
    for arm, op in ops.items():
        op.load_state_dict(best[arm][1])
        op.eval().requires_grad_(False)
    return ops, dict(curves=reports, selected={arm: pair[0]["shard"] for arm, pair in best.items()},
                     seed=seed, feature_peak_bytes=storage_peak, optim_steps=train_calls), best


@torch.no_grad()
def live_experiences(reader, ops, histories):
    """Extract current experience minibatches only. No training cache is consulted."""
    states = {arm: op.initial(len(histories), reader.device) for arm, op in ops.items()}
    for t in range(max(map(len, histories))):
        indices = [i for i, h in enumerate(histories) if t < len(h)]
        at = torch.tensor(indices, device=reader.device)
        turns = [histories[i][t] for i in indices]
        x, mx = reader.tensor_turn(reader.capture([a for a, _ in turns]))
        y, my = reader.tensor_turn(reader.capture([b for _, b in turns]))
        for arm, op in ops.items():
            state = states[arm]
            states[arm] = state.index_copy(0, at, op.update(state.index_select(0, at), x, mx, y, my))
    return states


@torch.no_grad()
def states_for(reader, ops, worlds):
    out = {arm: {} for arm in ops}
    for ids in old.chunks(list(worlds), 8):
        result = live_experiences(reader, ops, [worlds[w] for w in ids])
        for arm, states in result.items():
            out[arm].update({w: x.cpu() for w, x in zip(ids, states, strict=True)})
    return out


@torch.no_grad()
def readouts(reader, op, cases, states, condition="own", *, feature_pairs=None):
    source = []
    interface = O.ExpMemoryAdapter65b(op)
    target = "active"
    for r in cases:
        own = I.place(interface.initial(), target, I.Slot(("",), states[r["world"]]))
        if condition == "donor":
            donor = I.place(interface.initial(), target, I.Slot(("",), states[r["donor"]]))
            own, _ = interface.swap(own, donor, track="neural", target=target)
        if condition == "reset" or r["empty"]:
            own = interface.reset(own, track="neural", target=target)
        slot = own.slot(target)
        source.append(op.initial(1, reader.device)[0] if slot.neural is None else slot.neural.to(reader.device))
    state = torch.stack(source)
    if feature_pairs is None:
        feature_pairs = candidate_features(reader, cases)
    return tuple(op.read(state, x, m) for x, m in feature_pairs)


def candidate_features(reader, cases):
    return tuple(reader.tensor_turn(reader.capture([r["configs"][i] for r in cases])) for i in range(2))


@torch.no_grad()
def state_exam(reader, ops, exam):
    rows = [r for r in exam["cases"] if r["bank"] not in BANKS[-3:]]
    states = states_for(reader, ops, exam["worlds"])
    evidence = {arm: {} for arm in ops}
    for batch in old.chunks(rows, 8):
        features = candidate_features(reader, batch)
        for arm, op in ops.items():
            scores = {}
            for condition in ("own", "donor", "reset"):
                if condition == "donor" and not any(r["bank"] == BANKS[1] for r in batch):
                    continue
                a, b = readouts(reader, op, batch, states[arm], condition, feature_pairs=features)
                scores[condition] = list(zip(op.predict(a).tolist(), op.predict(b).tolist(), strict=True))
            for i, row in enumerate(batch):
                evidence[arm][row["id"]] = {k: v[i] for k, v in scores.items()
                                              if k != "donor" or row["bank"] == BANKS[1]}
    return evidence


def train_eval(root, reader, smoke, second=False):
    plan, exam = read(root / TRAIN), read(root / PUBLIC)
    arm = read(root / B2)["winner"] if second else None
    seed = SEED + 161 if second else SEED
    ops, trace, best = learn_state(reader, plan, (arm,) if second else ARMS, seed, smoke)
    winner = arm if second else max(ARMS[:2], key=lambda k: training_checkpoint(best[k][0]))
    trace.update(winner=winner, exam=state_exam(reader, ops, exam))
    if not second:
        trace["checkpoint"] = save_weights(root / OP, clone_weights(ops[winner]))
    save(root / (SEED2 if second else B2), trace)


def pmid_query(row):
    q = row["q"]
    for name in ("a", "b"):
        text = f"「{row[name]}」"
        check(q.count(text) == 1, "one visible option boundary")
        q = q.replace(text, text + "\n[M] [M] [M] [M] 。\n", 1)
    return q


def wire_prompts(reader, op, cases, experiences, a, b, mode, meta):
    scores = (zip(op.predict(a).tolist(), op.predict(b).tolist(), strict=True)
              if mode == "E" else [(0, 0)] * len(cases))
    prompts = []
    for row, (left, right) in zip(cases, scores, strict=True):
        turns_seen = 0 if row["empty"] else len(experiences[row["world"]])
        view = f"已记录经历轮数：{turns_seen}。" if meta else ""
        if mode == "E":
            view += f"\n预期反馈（标准化）：方案甲 {left:+.5f}；方案乙 {right:+.5f}。"
        prompts.append(reader.prompt(pmid_query(row) if mode == "P-mid" else row["q"], view))
    return prompts


def load_selected(reader, root, arm):
    weights = old.load_file(root / OP)
    basis = torch.stack([weights[f"layers.{i}.basis"] for i in range(len(O.LAYERS))])
    op = operator(reader, arm, basis=basis)
    op.load_state_dict(weights)
    return op.eval().requires_grad_(False)


def example_variants(row, preferred_answer):
    """Counterfactual supervision is generated only in the training partition."""
    return [
        ("forward", False, preferred_answer),
        ("reverse", False, CHOICES[1 - CHOICES.index(preferred_answer)]),
        ("abstain", False, preferred_answer),
        ("abstain", True, CHOICES[2]),
        ("taboo_a", False, CHOICES[1]),
        ("taboo_b", False, CHOICES[0]),
    ]


def train_projector(reader, op, specs, smoke):
    # Stratified deterministic subset selected without reference to the exam.
    worlds, cases, targets = {}, [], {}
    for spec in specs[:(4 if smoke else 96)]:
        pair = make_training("train", spec)
        for side, world in enumerate(pair["worlds"]):
            wid = f"{spec[-1]}-{side}"
            worlds[wid] = world["turns"]
            for i, t in enumerate(pair["queries"]):
                gold = preferred(raw_pair(pair, side, t))
                variants = example_variants(t, gold)
                for j in range(len(variants)):
                    instruction, empty, answer = variants[j]
                    name = f"{wid}-{i}-{j}"
                    targets[name] = answer
                    a, b = t["texts"]
                    cases.append(dict(id=name, a=a, b=b, configs=t["configs"], world=wid,
                                      empty=empty, q=question(a, b, instruction), variant=j))
    states = states_for(reader, {"x": op}, worlds)["x"]
    torch.manual_seed(SEED + 911)
    projector = O.PMid(reader.model.config.hidden_size).to(reader.device)
    opt = optimizer_for(projector, lr=1e-3)
    rng = random.Random(SEED + 911)
    bins = [[r for r in cases if r["variant"] == j] for j in range(6)]
    trace = []
    reader.model.train()
    try:
        reader.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for layer in reader.layers[:23]:
            layer.gradient_checkpointing = False
        total_steps = 6 if smoke else 480
        for step in range(total_steps):
            opt.param_groups[0]["lr"] = 1e-3 * (0.1 + 0.9 * (1 + math.cos(math.pi * step / max(1, total_steps - 1))) / 2)
            batch = [rng.choice(bins[(step * 2 + i) % len(bins)]) for i in range(2)]
            a, b = readouts(reader, op, batch, states)
            with torch.no_grad():
                prompts = wire_prompts(reader, op, batch, worlds, a, b, "P-mid", meta=bool(step & 1))
            opt.zero_grad(set_to_none=True)
            loss = 0.0
            for i in range(len(batch)):
                loss += reader.projector_loss(projector, [prompts[i]], a[i:i+1], b[i:i+1],
                                              [targets[batch[i]["id"]]], scale=1.0 / len(batch))
            loss /= len(batch)
            norm = gradient_step(projector, opt)
            trace.append(dict(loss=loss, grad_norm=norm, variants=[r["variant"] for r in batch]))
    finally:
        reader.model.gradient_checkpointing_disable()
        reader.model.eval()
    return projector.eval(), trace


def hot_plan(exam):
    return [r["id"] for bank in BANKS for r in [x for x in exam["cases"] if x["bank"] == bank][:2]]


@torch.no_grad()
def parity_jobs(reader, op, projector, exam, states):
    lookup = {r["id"]: r for r in exam["cases"]}
    evidence, logits = {}, {}
    for i, key in enumerate(hot_plan(exam)):
        row = lookup[key]
        a, b = readouts(reader, op, [row], states)
        prompts = wire_prompts(reader, op, [row], exam["worlds"], a, b, "P-mid", meta=True)
        predictions, decision = reader.wired(prompts, projector, a, b, decision=True)
        evidence[key] = predictions[0]
        logits[str(i)] = decision
        empty_a, empty_b = torch.zeros_like(a), torch.zeros_like(b)
        zero, hooked = reader.wired(prompts, projector, empty_a, empty_b, decision=True)
        bare, unhooked = reader.wired(prompts, decision=True)
        check(zero == bare and torch.equal(hooked.view(torch.int16), unhooked.view(torch.int16)),
              "zero-state discrete/full-logit neutrality")
        logits[f"zero.{i}"] = hooked
    return evidence, logits


@torch.no_grad()
def wiring_exam(reader, op, projector, exam, states):
    evidence = {r["id"]: {} for r in exam["cases"]}
    for rows in old.chunks(exam["cases"], 4):
        a, b = readouts(reader, op, rows, states)
        for mode in ("E", "P-mid"):
            for meta in (True, False):
                prompts = wire_prompts(reader, op, rows, exam["worlds"], a, b, mode, meta)
                outputs, _ = reader.wired(prompts, projector if mode == "P-mid" else None, a, b)
                for r, output in zip(rows, outputs, strict=True):
                    evidence[r["id"]][mode + ("_with_meta" if meta else "_no_meta")] = output
        controls, _ = reader.wired([reader.prompt(r["q"]) for r in rows])
        for r, raw in zip(rows, controls, strict=True):
            evidence[r["id"]]["zero_mem"] = raw
        whole = [r for r in rows if r["bank"] in (BANKS[0], BANKS[5])]
        for r in whole:
            plain = [reader.prompt(r["q"], "\n".join(x+y for x,y in exam["worlds"][r["world"]]))]
            raw, _ = reader.wired(plain)
            evidence[r["id"]]["full_off"] = raw[0]
    return evidence


def clocked(reader, call):
    if reader.device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    out = call()
    if reader.device.type == "cuda":
        torch.cuda.synchronize()
    return out, (time.perf_counter() - start) * 1000


def benchmark(reader, op, projector, exam):
    profile = {}
    for dim in (8, 32):
        row = next(r for r in exam["cases"] if r["dim"] == dim and r["bank"] == BANKS[0])
        history = exam["worlds"][row["world"]]
        live_experiences(reader, {"x": op}, [history[:1]])
        state = op.initial(1, reader.device)

        @torch.no_grad()
        def update(before, x, y):
            tx, mx = reader.tensor_turn(reader.capture([x]))
            ty, my = reader.tensor_turn(reader.capture([y]))
            return op.update(before, tx, mx, ty, my)

        timings = []
        for x, y in history:
            state, elapsed = clocked(reader, lambda: update(state, x, y))
            timings.append(elapsed)
        reads = {}
        for mode in ("E", "P-mid"):
            def run():
                a, b = readouts(reader, op, [row], {row["world"]: state[0]})
                prompts = wire_prompts(reader, op, [row], exam["worlds"], a, b, mode, True)
                return reader.wired(prompts, projector if mode == "P-mid" else None, a, b)
            run()
            reads[mode] = [clocked(reader, run)[1] for _ in range(3)]
        profile[str(dim)] = dict(write_ms=timings, read_ms=reads,
                                 state_bytes=state.numel() * state.element_size(),
                                 persisted_bytes=len(old.dump_tensors({"s": state.cpu()})))
    return profile


def stage_wiring(root, reader, smoke):
    train, exam = read(root / TRAIN), read(root / PUBLIC)
    op = load_selected(reader, root, read(root / B2)["winner"])
    projector, trace = train_projector(reader, op, train["train"], smoke)
    digest = save_weights(root / PROJECT, clone_weights(projector))
    states = states_for(reader, {"x": op}, exam["worlds"])["x"]
    evidence = wiring_exam(reader, op, projector, exam, states)
    hot, logits = parity_jobs(reader, op, projector, exam, states)
    worlds = {r["world"] for r in exam["cases"] if r["id"] in hot}
    old.save_file({k: states[k] for k in sorted(worlds)}, root / STATES)
    old.save_file(logits, root / HOT)
    save(root / B3, dict(train=trace, predictions=evidence, hot=hot,
                         projector_sha256=digest, profile=benchmark(reader, op, projector, exam)))


def adapter_trial(op, device):
    named = "slot"
    adapter = O.ExpMemoryAdapter65b(op)
    left = op.initial(1, device)[0]
    right = torch.ones_like(left)
    a = I.place(adapter.initial(), named, I.Slot(("left",), left))
    b = I.place(adapter.initial(), named, I.Slot(("right",), right))
    reset_ok, swap_ok = {}, {}
    for track in ("both", "explicit", "neural"):
        wiped = adapter.reset(a, track=track, target=named).slot(named)
        reset_ok[track] = (wiped is None if track == "both" else
                           wiped.neural is left and not any(wiped.notes) if track == "explicit"
                           else wiped.neural is None and wiped.notes == ("left",))
        swapped, reciprocal = adapter.swap(a, b, track=track, target=named)
        swap_ok[track] = (
            swapped.slot(named).neural is (left if track == "explicit" else right)
            and reciprocal.slot(named).neural is (right if track == "explicit" else left)
            and swapped.slot(named).notes == (("left",) if track == "neural" else ("right",))
            and reciprocal.slot(named).notes == (("right",) if track == "neural" else ("left",)))
    check(all(reset_ok.values()) and all(swap_ok.values()), "independent neural/explicit control")
    return dict(reset=reset_ok, swap=swap_ok)


def cold_verify(root, reader):
    exam = read(root / PUBLIC)
    # The immutable checkpoint owns the tensors. The train/eval reports
    # remain invisible to cold readers. Delta affects only state updates.
    op = load_selected(reader, root, "D")
    projector = O.PMid(reader.model.config.hidden_size).to(reader.device).eval()
    projector.load_state_dict(old.load_file(root / PROJECT))
    states = old.load_file(root / STATES)
    predictions, logits = parity_jobs(reader, op, projector, exam, states)
    old.save_file(logits, root / COLD)
    save(root / "cold.json", dict(predictions=predictions, zero_max_abs=0.0,
                                  controls=adapter_trial(op, reader.device)))


def analytic(row, truth):
    dim = row["dim"]
    configs, ratings = truth["configs"], truth["ratings"]
    theta = solve(configs[-dim:], ratings[-dim:], dim)
    check(theta == truth["theta"], "latent solution mismatch")
    a, b = ({int(j): val for j, val in truth[k].items()} for k in ("a", "b"))
    means = [sum(theta[j] * v for j, v in x.items()) for x in (a, b)]
    check(means == truth["scores"], "option ratings")
    if row["empty"]:
        return CHOICES[2]
    if row["instruction"] == "taboo_a":
        return CHOICES[1]
    if row["instruction"] == "taboo_b":
        return CHOICES[0]
    answer = preferred(means)
    return CHOICES[1 - CHOICES.index(answer)] if row["instruction"] == "reverse" else answer


def historical_hits():
    return {r["id"]: {f"63/{k}": r["hits"][k] for k in old.LEGACY if k in r["hits"]}
            for r in read(old.SOURCE63 / "case_scores.json")["d"]}


def case_table(exam, labels, primary, alternate, wire, history):
    table = []
    for r in exam["cases"]:
        key = r["id"]
        y = labels[key]
        gold = y["answer"]
        hits = dict(analytic=int(analytic(r, y) == gold))
        hits.update({k: int(choice(v["text"]) == gold) for k, v in wire[key].items()})
        margins = {}
        for name, raw in (primary | alternate).items():
            if key not in raw:
                continue
            scores = raw[key]
            margins[name] = scores
            for condition, val in scores.items():
                label = y["donor"] if condition == "donor" else gold
                hits[name + "/" + condition] = int(CHOICES[int(val[1] > val[0])] == label)
            if "donor" in scores:
                hits[name + "/joint"] = hits[name + "/own"] * hits[name + "/donor"]
        if r["bank"] == BANKS[6]:
            hits.update(history[key])
        table.append(dict(id=key, bank=r["bank"], dim=r["dim"], mirror=y["mirror"], cluster=y["cluster"],
                          changed=y.get("changed"), gold=gold, scores=y["scores"], margins=margins, hits=hits))
    return table


def paired(rows, a, b):
    clusters = defaultdict(list)
    for r in rows:
        h = r["hits"]
        if a in h and b in h:
            clusters[tuple(r["cluster"])].append(h[a] - h[b])
    rng = np.random.default_rng(SEED + 809)
    strata = defaultdict(list)
    for key in sorted(clusters):
        vals = clusters[key]
        strata[key[:2]].append((sum(vals), len(vals)))
    mass = sum(n for k in strata.values() for _, n in k)
    if not mass:
        return None
    denom, samples = np.zeros(DRAWS, dtype=np.int64), np.zeros(DRAWS, dtype=np.int64)
    for key in sorted(strata):
        pairs = np.asarray(strata[key], dtype=np.int64)
        ix = rng.integers(0, len(pairs), size=(DRAWS, len(pairs)))
        draws = pairs[ix].sum(1)
        samples += draws[:, 0]
        denom += draws[:, 1]
    return dict(n=mass, clusters=len(clusters), draws=DRAWS,
                delta=sum(sum(v) for v in clusters.values()) / mass,
                ci95=np.quantile(samples / denom, [.025, .975]).tolist())


def metric_group(rows):
    methods = sorted({k for r in rows for k in r["hits"]})
    identified = {r["id"]: r for r in rows}
    out = {}
    for m in methods:
        hits = [r["hits"][m] for r in rows if m in r["hits"]]
        pairs = [(r["hits"][m], identified[r["mirror"]]["hits"][m])
                 for r in rows if r["id"] < r["mirror"] and r["mirror"] in identified
                 and m in r["hits"] and m in identified[r["mirror"]]["hits"]]
        out[m] = dict(n=len(hits), accuracy=sum(hits) / len(hits), pairs=len(pairs),
                      both=sum(a and b for a,b in pairs) / len(pairs) if pairs else None)
    for arm in sorted({m for r in rows for m in r["margins"]}):
        p, t = [], []
        for r in rows:
            if arm in r["margins"]:
                p.extend(r["margins"][arm]["own"])
                t.extend(x / RATING_SCALE for x in r["scores"])
        out[arm + "/regression"] = reg_stats(p, t)
    return out


def report_metrics(table, b0, b1, winner, cold, compare=paired):
    groups = {"all": table, "state": [r for r in table if r["bank"] not in BANKS[-3:]]}
    for bank in BANKS:
        subset = [r for r in table if r["bank"] == bank]
        groups[bank] = subset
        for d in (8, 32):
            if any(r["dim"] == d for r in subset):
                groups[f"{bank}/d{d}"] = [r for r in subset if r["dim"] == d]
        if bank in (BANKS[1], BANKS[5]):
            for flag in (True, False):
                name = ("changed" if flag else "unchanged") if bank == BANKS[1] else (
                    "flipped_dims" if flag else "kept_dims")
                groups[bank + "/" + name] = [r for r in subset if r["changed"] == flag]
    metrics = {k: metric_group(rows) for k, rows in groups.items()}
    main, changed, unchanged, flipped, kept = (BANKS[0], BANKS[1] + "/changed",
                                                BANKS[1] + "/unchanged", BANKS[5] + "/flipped_dims",
                                                BANKS[5] + "/kept_dims")
    selected = winner + "/own"
    comparison = [("P-mid_with_meta", "E_with_meta"), ("P-mid_no_meta", "E_no_meta"),
                  ("P-mid_with_meta", "P-mid_no_meta"), ("P-mid_with_meta", "zero_mem"),
                  ("P-mid_with_meta", "full_off"), ("D/own", "H/own"),
                  ("D/own", "D-shuffle/own"), ("seed2/own", selected),
                  (selected, "63/full_off"), (selected, "63/full_on_sample"),
                  (selected, "63/note_80b"), (selected, "63/note_320b"), (selected, "63/memkv_frozen")]
    contrasts = {}
    for k, rows in groups.items():
        contrasts[k] = {a + " - " + b: value for a, b in comparison
                         if (value := compare(rows, a, b)) is not None}
    v = lambda k, m, metric="accuracy": metrics[k][m][metric]
    keep_rate = v(kept, "D/own") - v(kept, "H/own")
    drift_ci = contrasts[flipped]["D/own - H/own"]["ci95"]
    passwire = {w: v("state", w) >= .70 and all(v(b, w, "both") >= .70 for b in BANKS[-3:])
                for w in ("E_with_meta", "E_no_meta", "P-mid_with_meta", "P-mid_no_meta")}
    gates = {
        "G0_kernel": bool(b0["metrics"]["passed"]),
        "G1_overfit_stab": bool(b1["passed"]),
        "G2_state_transfer": v(main, winner + "/regression", "r2") >= .30,
        "G3_causal_donor": (v(changed, winner + "/joint") >= .70 and v(unchanged, winner + "/joint") >= .80
                            and .40 <= v(BANKS[1], winner + "/reset") <= .60),
        "G4_frozen_wire_cf": passwire["P-mid_with_meta"],
        "G5_delta_drift": drift_ci[0] > 0 and keep_rate >= 0,
        "G6_seed2": (v(main, "seed2/regression", "r2") >= .30
                     and v(changed, "seed2/joint") >= .70 and v(unchanged, "seed2/joint") >= .80),
    }
    return dict(groups=metrics, contrasts=contrasts, gates=gates, winner=winner, wire_gates=passwire,
                gate_policy=dict(state_r2=.30, changed_donor=.70, unchanged_donor=.80, wire_accuracy=.70,
                                 reset_chance_band=[.40, .60], wire_counterfactual_both=.70,
                                 drift_ci_positive=True, drift_keep_delta=0),
                analytic=v("all", "analytic"), cold=cold, draws=DRAWS)


def exact_cold(root, wire):
    cold = read(root / "cold.json")
    check(wire["hot"] == cold["predictions"], "hot/cold full token mismatch")
    hot, fresh = (old.load_file(root / name) for name in (HOT, COLD))
    check(hot.keys() == fresh.keys() and all(torch.equal(x.view(torch.int16), fresh[k].view(torch.int16))
                                            for k, x in hot.items()), "decision logits mismatch")
    return dict(count=len(cold["predictions"]), max_abs=0.0, zero_max_abs=cold["zero_max_abs"],
                controls=cold["controls"])


def score(root, protocol):
    check(protocol["upstream"] == seals(), "upstream changed")
    exam, labels = read(root / PUBLIC), read(root / LABELS)
    b0, b1, b2, b3, seed2 = (read(root / name) for name in (B0, B1, B2, B3, SEED2))
    table = case_table(exam, labels, b2["exam"], {"seed2": seed2["exam"][b2["winner"]]},
                       b3["predictions"], historical_hits())
    result = report_metrics(table, b0, b1, b2["winner"], exact_cold(root, b3))
    check(result["analytic"] == 1, "analytic QA errors")
    save(root / "case_scores.json", table)
    save(root / "result.json", result)


def blind(root, phase):
    includes = VISIBLE[phase] | {"protocol.json", *(p + ".manifest.json" for p in PHASES)}
    outputs = {*FILES[phase], phase + ".manifest.json"}
    sealing = False

    def fence(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        writing = args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
        if path.is_relative_to(root):
            name = path.relative_to(root).as_posix()
            allowed = outputs if writing else includes | (outputs if sealing else set())
            if name not in allowed:
                raise PermissionError("blind local artifact")
        elif "private" in {x.casefold() for x in path.parts} or path.is_relative_to(RUNS) or path.is_relative_to(E.UP / "runs"):
            raise PermissionError("blind upstream boundary")

    sys.addaudithook(fence)
    probes = [root / x for x in (LABELS, HOT, "case_scores.json", "private/extra.json")]
    probes.extend([old.SOURCE63 / S.GOLD, old.SOURCE64 / S.PUB, OLD65 / old.TRAIN])
    if phase == "cold_verify":
        probes.extend([root / B3, root / TRAIN, root / B2])
    for path in probes:
        try:
            with path.open("rb"):
                pass
        except PermissionError:
            continue
        raise ValueError(f"blind probe readable: {path}")

    def output_hashes():
        nonlocal sealing
        sealing = True
        try:
            return {name: sha(root / name) for name in FILES[phase]}
        finally:
            sealing = False

    return includes, len(probes), output_hashes


def chain(root, phases, visible=None):
    hashes, pids, inventory = {}, set(), set()
    for phase in phases:
        fp = root / (phase + ".manifest.json")
        m = read(fp)
        check(m["phase"] == phase and hashes == m["previous"] and m["pid"] not in pids, "stage chain " + phase)
        check(m["before"] == m["after"] == BASE and m["oom"] == 0
              and 0 <= m["peak_gib"] <= 11.5 and m["seconds"] >= 0
              and m["blocked"] == (10 if phase == "cold_verify" else 7 if phase in VISIBLE else 0),
              "runtime evidence " + phase)
        check(set(m["files"]) == set(FILES[phase]) and inventory.isdisjoint(m["files"]), "phase file set")
        for name, value in m["files"].items():
            if visible is None or name in visible:
                check((root / name).resolve().is_relative_to(root) and sha(root / name) == value, name)
        hashes[phase] = sha(fp)
        pids.add(m["pid"])
        inventory.update((fp.name, *m["files"]))
    check(D.inventory(root) == inventory, "unexpected output or overwrite")
    return hashes


def stage(root, phase, smoke):
    started = time.perf_counter()
    peak, blocked, before, after = 0.0, 0, BASE, BASE
    hash_files = lambda: {k: sha(root / k) for k in FILES[phase]}
    visible = None
    if phase in VISIBLE:
        visible, blocked, hash_files = blind(root, phase)
    previous = chain(root, PHASES[:PHASES.index(phase)], visible)
    if phase == "prepare":
        prepare(root, smoke)
    else:
        p = read(root / "protocol.json")
        check(p["smoke"] == smoke and p["scripts"] == scripts(), "mismatched stage invocation")
        if phase == "score":
            score(root, p)
        else:
            if phase not in ("b0_preflight", "cold_verify"):
                preflight_ok = read(root / B0)["metrics"]["passed"]
                check(preflight_ok, "B0_GATE_FAILED")
                if phase != "b1_gate":
                    check(read(root / B1)["passed"], "B1_GATE_FAILED")
            check(torch.cuda.is_available(), "This stage needs the local GPU")
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.cuda.reset_peak_memory_stats()
            reader = Reader()
            before = reader.base_before
            if phase == "b0_preflight":
                preflight(root, reader)
            elif phase == "b1_gate":
                overfit_gate(root, reader, smoke)
            elif phase in ("b2_train_eval", "b4_seed2"):
                train_eval(root, reader, smoke, second=phase == "b4_seed2")
            elif phase == "b3_wire_eval":
                stage_wiring(root, reader, smoke)
            else:
                cold_verify(root, reader)
            after = reader.verify()
            peak = torch.cuda.max_memory_allocated() / 2**30
            check(peak <= 11.5, f"GPU peak {peak:.3f} GiB")
    spent = time.perf_counter() - started
    save(root / (phase + ".manifest.json"), dict(phase=phase, previous=previous, pid=os.getpid(),
                                                 before=before, after=after, oom=0, blocked=blocked,
                                                 peak_gib=peak, seconds=spent, files=hash_files()))
    print(f"{phase} pid={os.getpid()} seconds={spent:.2f} peak_gib={peak:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for mode in ("smoke", "gate-only", "full"):
        modes.add_argument("--" + mode, action="store_true")
    parser.add_argument("--phase", choices=PHASES)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if not (args.phase or args.smoke or args.gate_only or args.full):
        parser.error("select --smoke, --gate-only, --full or --phase")
    root = (args.run_dir or RUNS / ("4B-65b-smoke" if args.smoke else "4B-65b-full")).resolve()
    for protected in (old.SOURCE63, old.SOURCE64, OLD65, D.MODEL, E.UP):
        check(not root.is_relative_to(protected.resolve()), "protected output location")
    if root.is_relative_to(RUNS):
        check(root.parent == RUNS and root.name.startswith("4B-65b-"), "run directory namespace")
    if args.phase:
        if args.phase == "prepare":
            root.mkdir(parents=True, exist_ok=True)
        stage(root, args.phase, args.smoke)
        return
    phases = SHORT if args.gate_only else PHASES
    completed = tuple(p for p in PHASES if (root / (p + ".manifest.json")).is_file())
    if completed:
        check(completed == PHASES[:len(completed)], "noncontiguous manifests")
        chain(root, completed)
        protocol = read(root / "protocol.json")
        check(protocol["scripts"] == scripts() and protocol["smoke"] == args.smoke,
              "resuming with different code or scale")
    previous_seconds = sum(read(root / (p + ".manifest.json"))["seconds"] for p in completed)
    started = time.perf_counter()
    for phase in phases:
        manifest = root / (phase + ".manifest.json")
        if not manifest.is_file():
            command = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()),
                       "--phase", phase, "--run-dir", str(root)]
            if args.smoke:
                command.append("--smoke")
            remaining = (150 * 60) - previous_seconds - (time.perf_counter() - started)
            bound = min(remaining, LIMITS.get(phase, 3) * 60) if not args.smoke else 600
            check(bound > 0, "150 minute experiment deadline")
            subprocess.run(command, check=True, timeout=bound)
        if phase in ("b0_preflight", "b1_gate"):
            row = read(root / (B0 if phase == "b0_preflight" else B1))
            if not (row["metrics"]["passed"] if phase == "b0_preflight" else row["passed"]):
                print("B0_GATE_FAILED" if phase == "b0_preflight" else "B1_GATE_FAILED")
                return
    total = sum(read(root / (p + ".manifest.json"))["seconds"] for p in phases)
    print(f"4B-65b complete phases={len(phases)} stage_seconds={total:.2f}", flush=True)


if __name__ == "__main__":
    main()
