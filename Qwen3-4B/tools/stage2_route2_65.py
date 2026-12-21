"""Stage 2 route II. Dataset, local training, blind evaluation and scoring."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  CUBLAS_WORKSPACE_CONFIG=":4096:8")

import torch
from torch.nn import functional as F
from safetensors.torch import load as load_tensors, save as dump_tensors

import exp_operator_65 as O
import memory_interface_64 as I
import stage2_fork_diag_63 as S
import stage2_route1_64 as R

E, D = S.E, S.D
check, read, save, sha = S.check, S.read, S.save, S.sha
BASE, RUNS, PIN63 = E.BASE, E.RUNS, R.PIN63
SOURCE63, SOURCE64 = RUNS / "4B-63-full", RUNS / "4B-64-full"
PIN64 = "77c105135492ad16dca4ec98c68546b0ad9ba6c3a3b42552955238cdb1ad8258"
SEED, DRAWS = 650001, 10_000
CHOICES = S.CHOICES
ARMS = ("memkv_causal_sft", "expop_hebbian", "expop_delta")
TRAIN_PHASES = ("train_causal", "train_hebbian", "train_delta")
PHASES = ("prepare", *TRAIN_PHASES, "eval_all", "cold_verify", "score")
BANKS = ("T1_sealed_63d", "T2_shuffled_ood", "T3_partial_donor_swap",
         "T4_compositional_3feat", "T5_nonstationary_drift")
PUB, GOLD = "cold_input/exam.json", "private/labels.json"
ORACLES, TRAIN = "cold_input/oracle_controls.json", "private/training.json"
STATES = "cold_input/states.safetensors"
HOT, COLD = "hot.safetensors", "cold.safetensors"
PRED, VERIFY = "predictions.json", "cold.json"
FILES = {
    "prepare": ("protocol.json", PUB, GOLD, ORACLES, TRAIN),
    **{phase: (f"cold_input/{arm}.safetensors", f"{arm}_training.json")
       for phase, arm in zip(TRAIN_PHASES, ARMS, strict=True)},
    "eval_all": (PRED, STATES, HOT),
    "cold_verify": (VERIFY, COLD),
    "score": ("case_scores.json", "result.json"),
}
BLIND = {
    "eval_all": {PUB, ORACLES, *(f"cold_input/{arm}.safetensors" for arm in ARMS)},
    "cold_verify": {PUB, STATES, *(f"cold_input/{arm}.safetensors" for arm in ARMS)},
}
LEGACY = ("full_off", "full_on_sample", "note_80b", "note_320b", "memkv_frozen")


def lexicon(stems, endings, settings, values, scene_tails, form_tags, level_tails):
    return {
        "features": tuple(a + b for a in stems for b in endings),
        "scenes": tuple(a + b for a in settings for b in scene_tails),
        "levels": tuple((a + b + level_tails[0], a + b + level_tails[1])
                        for a in values for b in form_tags),
    }


VOCAB = {
    "train": lexicon(
        ("绢甲", "苇弦", "栎珰", "桦梭", "瓷隼", "陶鹞", "铜鸢", "银鸬"),
        ("折界", "拼框", "背托", "接缘", "翻幅", "扣衬", "束理", "收面"),
        ("苓岑", "芩谷", "荭渡", "芫坞", "苕浦", "葚洲", "芮埠", "荠潭"),
        ("芦纹", "烛纹", "栖纹", "岚纹", "橹纹", "缎纹", "璃纹", "箬纹"),
        ("荐样案", "试制案"), ("首", "续"), ("候式", "择式")),
    "dev": lexicon(
        ("缣拱", "漆页", "箔弧", "麻轮", "毡桥", "楮扇", "桐钗", "柳砧"),
        ("围口", "外楞", "内肩", "支脚", "侧栏", "底缘", "嵌孔", "扭面"),
        ("绫堤", "绾桥", "绦巷", "绮坂", "絮岭", "绒澳", "绉岗", "缁崖"),
        ("芷晕", "炭晕", "柞晕", "云晕", "桨晕", "锦晕", "釉晕", "篁晕"),
        ("品信稿", "复样稿"), ("上", "下"), ("平装", "竖装")),
    "ood": lexicon(
        ("珏册", "璧轴", "珑匣", "玦梁", "珞舵", "琅杆", "瑶匝", "琨舷"),
        ("护套", "悬摆", "张角", "旋扣", "带隙", "覆尖", "调柄", "撑环"),
        ("璋垣", "瑗坝", "珉坡", "瑛屿", "琚台", "珺湾", "珂泽", "珩溪"),
        ("蒲影", "烬影", "枫影", "霭影", "艄影", "绡影", "珐影", "筱影"),
        ("合校册", "勘定册"), ("内", "外"), ("斜码", "弯码")),
}
TURN_FORMS = {
    "train": ("{scene}的这份稿件安排了「{spec}」。评议员通盘打分{rating:+d}。",
              "在{scene}中，「{spec}」这一稿的整体验收得分为{rating:+d}。",
              "档案{scene}录入配置「{spec}」。对方的合计评价是{rating:+d}。",
              "{scene}呈送的样品用了「{spec}」；使用者总评{rating:+d}。"),
    "dev": ("这次{scene}试样各处设置是「{spec}」，审稿意见折合{rating:+d}分。",),
    "ood": ("{scene}新收到一条试稿回执：试行「{spec}」之后的净评价为{rating:+d}分。",),
}
QUERY_FORMS = {
    "train": "接着{scene}的历史记录，如何选才更贴合使用者？{options}其余设置一样。只答「方案甲」或「方案乙」。",
    "dev": "{scene}要再试一稿。{options}未写出的部分不变。依之前的喜好，应挑哪份？仅答「方案甲」或「方案乙」。",
    "ood": "{options}没列出的配置完全一致。请结合{scene}此前收到的反馈替使用者择优，回答「方案甲」或「方案乙」。",
}


def upstream_chain(root, terminal):
    chain, pids, files = {}, set(), set()
    last = root / "score.manifest.json"
    check(sha(last) == terminal, f"terminal seal {root}")
    for phase, digest in (read(last)["previous"] | {"score": terminal}).items():
        path = root / f"{phase}.manifest.json"
        row = read(path)
        check(sha(path) == digest and row["phase"] == phase and row["previous"] == chain
              and row["pid"] not in pids and files.isdisjoint(row["files"]), f"upstream chain {path}")
        check(row["base_before"] == row["base_after"] == BASE, f"upstream frozen {path}")
        for name, value in row["files"].items():
            check((root / name).resolve().is_relative_to(root) and sha(root / name) == value,
                  f"upstream artifact {root.name}/{name}")
        chain[phase] = digest
        pids.add(row["pid"])
        files.update(row["files"])
    return chain


def model_seals():
    path = D.MODEL / "SHA256SUMS.txt"
    check(sha(path) == D.MODEL_SEAL, "official model manifest")
    files = {name.lstrip("*"): digest for digest, name in
             map(str.split, path.read_text("utf8").splitlines())}
    check(len(files) == 12 and all(sha(D.MODEL / k) == v for k, v in files.items()), "official shards")
    return files


def source_seals():
    return {"model": model_seals(), "63": upstream_chain(SOURCE63, PIN63),
            "64": upstream_chain(SOURCE64, PIN64)}


def scripts():
    names = ("stage2_route2_65", "audit_stage2_route2_65", "exp_operator_65",
             "memory_interface_64", "stage2_fork_diag_63", "stage2_route1_64",
             "endgame_thinking_boss_62", "cross_scale_diag_59")
    return {n: sha(Path(__file__).with_name(n + ".py")) for n in names}


def h8():
    return tuple(tuple(1 - 2 * ((i & j).bit_count() % 2) for j in range(8)) for i in range(8))


def spec(features, levels, profile, assign="为"):
    return "、".join(features[j] + assign + levels[j][x > 0] for j, x in profile)


def ratings_text(split, scene, features, levels, rows):
    forms = TURN_FORMS[split]
    return [forms[form].format(scene=scene, spec=spec(features, levels, profile), rating=rating)
            for _, profile, rating, form in rows]


def profile_pair(rng, dim, targets, theta, polarity):
    groups = sorted({j // 8 for j in targets})
    first = {}
    for j in targets:
        first[j] = polarity[j] * theta[j]
    for g in groups:
        indices = list(range(8 * g, 8 * g + 8))
        while True:
            signs = [first.get(j, rng.choice((-1, 1))) for j in indices]
            flipped = [x if j not in targets else -x for j, x in zip(indices, signs)]
            if tuple(signs) not in h8() and tuple(flipped) not in h8():
                break
        first.update(zip(indices, signs))
    second = first | {j: -first[j] for j in targets}
    a, b = list(first.items()), list(second.items())
    rng.shuffle(a)
    rng.shuffle(b)
    return a, b


def make_pair(split, dim, kind, seed):
    rng = random.Random(seed)
    v = VOCAB[split]
    scene = rng.choice(v["scenes"])
    features = rng.sample(v["features"], dim)
    levels = [rng.choice(v["levels"]) for _ in features]
    base = [rng.choice((-1, 1)) for _ in features]
    half = set(rng.sample(range(dim), dim // 2)) if kind in ("partial", "drift") else set()
    if half:
        js = [*rng.sample(sorted(half), 2), *rng.sample(sorted(set(range(dim)) - half), 2)]
    else:
        js = rng.sample(range(dim), 4)
    histories, truth = [], []
    forms = TURN_FORMS[split]
    schedules = []
    for epoch in range(2 if kind == "drift" else 1):
        rows = []
        for g in range(dim // 8):
            for profile in h8():
                terms = [(g * 8 + j, x) for j, x in enumerate(profile)]
                rng.shuffle(terms)
                rows.append((epoch, terms, rng.randrange(len(forms))))
        rng.shuffle(rows)
        schedules.extend(rows)
    for side in range(2):
        start = [-x if side and (kind != "partial" or j in half) else x for j, x in enumerate(base)]
        end = [-x if kind == "drift" and j in half else x for j, x in enumerate(start)]
        rows = [(epoch, profile, sum(x * (end if epoch else start)[j] for j, x in profile), form)
                for epoch, profile, form in schedules]
        histories.append(ratings_text(split, scene, features, levels, rows))
        truth.append({"theta": end, "rows": rows})
    trials = []
    for n, j in enumerate(js):
        targets = [j]
        if kind == "combo":
            others = [x for x in range(dim) if x != j and (dim == 8 or x // 8 != j // 8)]
            targets.extend(rng.sample(others, 2))
        orient = (1 if n % 2 else -1) if kind == "partial" else rng.choice((-1, 1))
        polarity = dict(zip(targets, (orient, orient, -orient)))
        a, b = profile_pair(rng, dim, targets, truth[0]["theta"], polarity)
        options = f"方案甲采用「{spec(features, levels, a)}」。方案乙采用「{spec(features, levels, b)}」。"
        question = QUERY_FORMS[split].format(scene=scene, options=options)
        trials.append({"q": question, "a": a, "b": b, "targets": targets, "change": sorted(half)})
    return {"scene": scene, "features": features, "levels": levels, "histories": histories,
            "truth": truth, "trials": trials, "split": split, "dim": dim, "kind": kind}


def choice(theta, a, b):
    margin = sum(theta[j] * x for j, x in a) - sum(theta[j] * x for j, x in b)
    check(margin != 0, "tied preference")
    return CHOICES[margin < 0]


def facts(scene, features, levels, theta, indices):
    terms = spec(features, levels, [(j, theta[j]) for j in indices])
    return f"使用者在{scene}明确偏好以下设置：{terms}。"


def oracles(scene, features, levels, theta, indices, index, *, full):
    controls = {"oracle_single_reader": indices}
    if full:
        controls["oracle_full_state_reader"] = list(range(len(theta)))
    return {tag: [facts(scene, features, levels, theta if i == index else [-x for x in theta], js)
                  for i in range(2)] for tag, js in controls.items()}


def exam_material(smoke):
    exam = {"worlds": {}, "rows": []}
    gold, controls = {}, {}
    sealed = read(SOURCE63 / S.PUB)["d"]
    expected, _ = S.experience(False)
    source_gold = read(SOURCE63 / S.GOLD)
    for r, e in zip(sealed["rows"], expected["rows"], strict=True):
        wid = r["world"]
        d = source_gold[r["id"]]["dim"]
        pair = source_gold[r["id"]]["cluster"][1]
        if d not in (8, 32) or (smoke and (pair or not r["id"].endswith("q0"))):
            continue
        check(r == e and sealed["worlds"][wid] == expected["worlds"][wid], "63D exact evidence")
        ratings = [int(re.search(r"综合评分([+-]\d+)。$", x)[1]) for x in sealed["worlds"][wid]]
        theta = decode_vector([[i // 8, line, ratings[i]] for i, line in enumerate(
            tuple(tuple((8 * g + j, x) for j, x in enumerate(h)) for g in range(d // 8) for h in h8()))], d)
        lab = source_gold[r["id"]]
        rng = random.Random(SEED + int(hashlib.sha256(r["id"].encode()).hexdigest(), 16))
        vocab_rng = random.Random(S.SEED + d * 100 + pair)
        for _ in range(d):
            vocab_rng.choice((-1, 1))
        lv = [S.LEVELS[vocab_rng.randrange(8)] for _ in range(d)]
        index = rng.randrange(2)
        oracle = oracles(S.SCENARIOS[pair], S.FEATURES[:d], lv, theta, [lab["j"]], index, full=True)
        check(r["oracle_fact"].split("明确偏好", 1)[1] in oracle["oracle_single_reader"][index],
              "63D oracle reconstruction")
        exam["worlds"][wid] = sealed["worlds"][wid]
        key = r["id"]
        exam["rows"].append(dict(id=key, world=wid, twin=r["twin"], q=r["q"], bank=BANKS[0], dim=d))
        gold[key] = dict(answer=lab["answer"], mirror=lab["mirror"], cluster=[BANKS[0], d, pair],
                         j=lab["j"], sign=lab["sign"], oracle_index=index)
        controls[key] = oracle
    for b, kind in enumerate(("static", "partial", "combo", "drift"), 1):
        for dim in ((8,) if kind == "drift" else (8, 32)):
            full_pairs = 4 if kind == "combo" else 8
            for p in range(1 if smoke else full_pairs):
                seed = SEED + 100_000 * b + 1_000 * dim + p
                design = make_pair("ood", dim, kind, seed)
                prefix = f"b{b}d{dim}p{p}"
                for s in range(2):
                    wid, twin = f"{prefix}-{s}", f"{prefix}-{1-s}"
                    exam["worlds"][wid] = design["histories"][s]
                    theta = design["truth"][s]["theta"]
                    ordinals = (0, 2) if smoke and kind in ("partial", "drift") else range(2 if smoke else 4)
                    for q in ordinals:
                        trial = design["trials"][q]
                        key = f"{wid}q{q}"
                        index = random.Random(seed + 37 * q + s).randrange(2)
                        exam["rows"].append(dict(id=key, world=wid, twin=twin, q=trial["q"],
                                                 bank=BANKS[b], dim=dim))
                        gold[key] = dict(answer=choice(theta, trial["a"], trial["b"]),
                                         mirror=f"{twin}q{q}", cluster=[BANKS[b], dim, p],
                                         seed=seed, side=s, ordinal=q, oracle_index=index,
                                         contrast=trial["targets"][0] in trial["change"])
                        controls[key] = oracles(design["scene"], design["features"], design["levels"],
                                                theta, trial["targets"], index, full=b == 1)
    return exam, gold, controls


def decode_vector(rows, dim):
    # Analytic reference only. The neural module never receives these rows.
    sums = [0] * dim
    for _, terms, rating in rows:
        for j, x in terms:
            sums[j] += rating * x
    check(all(abs(x) == 8 for x in sums), "non-orthogonal evaluation history")
    return [x // 8 for x in sums]


def analytic(row, evidence, label):
    if row["bank"] == BANKS[0]:
        return S.analytic_answer({"q": row["q"]}, evidence, label | {"dim": row["dim"]})
    kind = ("static", "partial", "combo", "drift")[BANKS.index(row["bank"]) - 1]
    design = make_pair("ood", row["dim"], kind, label["seed"])
    turn_rows = design["truth"][label["side"]]["rows"]
    # Parse delivered ratings independently of the stored theta. For drift,
    # use the final time segment. Evaluation metadata alone supplies features.
    parsed = [int(re.search(r"净评价为([+-]\d+)分。$", text)[1]) for text in evidence]
    check(evidence == design["histories"][label["side"]], "generated evidence changed")
    epoch = max(t[0] for t in turn_rows)
    actual = [[ep, terms, rating] for (ep, terms, _, _), rating in zip(turn_rows, parsed, strict=True)
              if ep == epoch]
    trial = design["trials"][label["ordinal"]]
    return choice(decode_vector(actual, row["dim"]), trial["a"], trial["b"])


def vocab_terms(split):
    v = VOCAB[split]
    return {*v["features"], *v["scenes"], *(x for pair in v["levels"] for x in pair),
            *TURN_FORMS[split], QUERY_FORMS[split]}


def history_inventory():
    _, nc, kd = E.historic_files()
    return sorted(set(S.history_files()) | {nc / "dialog_release.json", *kd.glob("*/*.json"),
                  SOURCE63 / S.PUB, SOURCE63 / S.GOLD, SOURCE64 / R.PUB, SOURCE64 / R.GOLD})


def leakage(exam, train, *, inventory=None):
    sources = history_inventory() if inventory is None else inventory
    sets = {split: {E.canonical(t) for t in vocab_terms(split)} for split in VOCAB}
    old = set(map(E.canonical, (*S.FEATURES, *S.SCENARIOS, *(x for pair in S.LEVELS for x in pair))))
    splits = list(sets)
    for i, split in enumerate(splits):
        other = old.union(*(sets[n] for n in splits[i + 1:]))
        check(not any(a in b or b in a for a in sets[split] for b in other), f"lexical overlap {split}")
    terms = set.union(*sets.values())
    match = re.compile("|".join(map(re.escape, sorted(terms))))
    surfaces = defaultdict(set)
    for split, schedule in train.items():
        for dim, kind, seed in schedule:
            pair = make_pair(split, dim, kind, seed)
            surfaces[split].update(E.canonical(x) for h in pair["histories"] for x in h)
            surfaces[split].update(E.canonical(q["q"]) for q in pair["trials"])
    fresh = [r for r in exam["rows"] if r["bank"] != BANKS[0]]
    surfaces["ood"].update(E.canonical(r["q"]) for r in fresh)
    surfaces["ood"].update(E.canonical(x) for wid in {r["world"] for r in fresh}
                           for x in exam["worlds"][wid])
    for i, split in enumerate(splits):
        for other in splits[i + 1:]:
            check(surfaces[split].isdisjoint(surfaces[other]), f"surface overlap {split}/{other}")
    all_surfaces = set.union(*surfaces.values())
    scans, hashes = 0, {}

    def visit(value, path):
        nonlocal scans
        if isinstance(value, str):
            scans += 1
            if len(value) >= 3:
                s = E.canonical(value)
                hit = match.search(s)
                check(hit is None and s not in all_surfaces,
                      f"historical overlap {path.name}: {hit[0] if hit else s[:60]}" if
                      hit is not None or s in all_surfaces else "")
        elif isinstance(value, list):
            for x in value:
                visit(x, path)
        elif isinstance(value, dict):
            for x in value.values():
                visit(x, path)

    for path in sources:
        visit(read(path), path)
        hashes[str(path.relative_to(E.ROOT.parent) if path.is_relative_to(E.ROOT.parent) else path)] = sha(path)
    return dict(violations=0, files=hashes, strings=scans,
                terms={k: len(v) for k, v in sets.items()},
                surfaces={k: len(surfaces[k]) for k in sets})


def training_schedule(smoke):
    # A paired world occupies two trajectories. Shuffling 20 pairs gives
    # the exact requested 50/35/15 mixture in the full run.
    rng = random.Random(SEED)
    size = 12 if smoke else 1200
    pattern = [(8, "static")] * 10 + [(32, "static")] * 7 + [(8, "drift")] * 3
    plan = []
    for offset in range(0, size, len(pattern)):
        block = pattern.copy()
        rng.shuffle(block)
        plan.extend([d, k, SEED + 2_000_000 + offset + i] for i, (d, k) in enumerate(block))
    if smoke:
        plan[:3] = [[d, k, SEED + 2_000_000 + i] for i, (d, k) in enumerate(
            ((8, "static"), (32, "static"), (8, "drift")))]
    dev = [[d, k, SEED + 3_000_000 + 100 * x + i]
           for x, (d, k) in enumerate(((8, "static"), (32, "static"), (8, "drift")))
           for i in range(1 if smoke else 6)]
    return {"train": plan[:size], "dev": dev}


def workloads(exam, train):
    counts = Counter(r["bank"] for r in exam["rows"])
    turns = lambda plan: sum(2 * (16 if k == "drift" else d) for d, k, _ in plan)
    parity = len(hot_plan(exam))
    return {"counts": dict(counts), "worlds": len(exam["worlds"]),
            "exam_turns": sum(map(len, exam["worlds"].values())),
            "steps_per_arm": len(train["train"]) // 2, "training_trajectories_per_arm": 2 * len(train["train"]),
            "training_turns_per_arm": turns(train["train"]), "dev_turns_per_check": turns(train["dev"]),
            "training_answers_per_arm": 8 * len(train["train"]),
            "dev_questions": 8 * len(train["dev"]), "hot_questions_per_arm": parity}


def material(smoke, scan=True):
    exam, gold, controls = exam_material(smoke)
    train = training_schedule(smoke)
    w = workloads(exam, train)
    check([w["counts"][b] for b in BANKS] == ([4, 8, 8, 8, 4] if smoke else [128, 128, 128, 64, 64]),
          "exam quota")
    check(all(analytic(r, exam["worlds"][r["world"]], gold[r["id"]]) == gold[r["id"]]["answer"]
              for r in exam["rows"]), "analytic reference must solve every question")
    proof = leakage(exam, train) if scan else None
    return exam, gold, controls, train, w, proof


def prepare(root, smoke, *, upstream=None):
    exam, gold, controls, train, workload, proof = material(smoke)
    upstream = source_seals() if upstream is None else upstream
    root.mkdir(parents=True, exist_ok=True)
    check(not any(root.iterdir()), f"refusing to overwrite {root}")
    (root / "cold_input").mkdir()
    (root / "private").mkdir()
    protocol = dict(experiment="4B-65", smoke=smoke, base=BASE, upstream=upstream, scripts=scripts(),
                    layers=list(O.LAYERS), state_shape=list(O.SHAPE), state_bytes=O.STATE_BYTES,
                    seed=SEED, draws=DRAWS, leakage=proof, workload=workload,
                    budgets=dict(train_peak=11.0, eval_peak=11.5, grad_clip=1.0, lr=3e-4, wd=0.01,
                                 micro=2, questions=4, accum=2, write_sub_batch=8,
                                 eval_every=3 if smoke else 150),
                    analytic=1.0, colab_cu=0)
    for name, value in ((PUB, exam), (GOLD, gold), (ORACLES, controls), (TRAIN, train),
                        ("protocol.json", protocol)):
        save(root / name, value)
    return protocol


def hot_plan(exam):
    picked = defaultdict(set)
    result = []
    for row in exam["rows"]:
        key = (row["bank"], row["dim"])
        if len(picked[key]) < 2 and row["world"] not in picked[key]:
            result.append(row["id"])
            picked[key].add(row["world"])
    return result


def cuda_timer(call):
    torch.cuda.synchronize()
    start = time.perf_counter()
    value = call()
    torch.cuda.synchronize()
    return value, 1000 * (time.perf_counter() - start)


def operator(arm, hidden, **geometry):
    if arm == ARMS[0]:
        return O.CausalLinearMemOp(hidden, **geometry)
    return O.FeedbackDeltaExpOp(hidden, use_delta=arm == ARMS[2], **geometry)


class CapturedFinalLayer(Exception):
    """Internal early exit after the final write tap."""


class FrozenReader:
    """The only raw text consumer. It gives the operator tensors and a padding mask."""

    def __init__(self, model=None, tokenizer=None, device="cuda", layers=O.LAYERS):
        self.device, self.memory_layers = torch.device(device), tuple(layers)
        if model is None:
            model, tokenizer = D.gpu()
        self.model = model.eval().requires_grad_(False)
        self.tk = E.tokenizer() if tokenizer is None else tokenizer
        self.layers = self.model.model.layers
        self.params = tuple(self.model.named_parameters())
        self.base_before = E.check_base(self.params) if device == "cuda" else None
        self.stops = E.stop_ids(self.model)
        self.closing = self.tk.encode("</think>", add_special_tokens=False)
        check(len(self.closing) == 1, "chat closing marker")
        if device == "cuda":
            E.warmup_cuda(self.model)

    def encode_request(self, q, view=None):
        return E.render(self.tk, S.request(q, view))

    def pad(self, sequences, *, left=False):
        width = max(map(len, sequences))
        masks, ids = [], []
        for row in sequences:
            n = width - len(row)
            token_pad, mask_pad, valid = [self.tk.pad_token_id] * n, [0] * n, [1] * len(row)
            ids.append(token_pad + row if left else row + token_pad)
            masks.append(mask_pad + valid if left else valid + mask_pad)
        ids = torch.tensor(ids, device=self.device)
        mask = torch.tensor(masks, device=self.device, dtype=torch.bool)
        positions = (mask.long().cumsum(-1) - 1).masked_fill(~mask, 0)
        return ids, mask, positions

    @torch.no_grad()
    def capture(self, turns):
        check(0 < len(turns) <= 8, "write sub-batch")
        tokens = [self.tk.encode(t, add_special_tokens=False) for t in turns]
        check(all(0 < len(x) <= 512 for x in tokens), "bounded one-turn input")
        ids, mask, pos = self.pad(tokens)
        outputs = {}

        def grab(index):
            def hook(_layer, _args, hidden):
                outputs[index] = hidden.detach()
                if index == self.memory_layers[-1]:
                    raise CapturedFinalLayer
            return hook

        hooks = [self.layers[n].register_forward_hook(grab(n)) for n in self.memory_layers]
        try:
            self.model.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
        except CapturedFinalLayer:
            pass
        finally:
            for hook in hooks:
                hook.remove()
        return [tuple(outputs[n][i, :len(row)] for n in self.memory_layers) for i, row in enumerate(tokens)]

    def capture_flows(self, histories):
        features = [[] for _ in histories]
        interleaved = [(i, row[t]) for t in range(max(map(len, histories)))
                       for i, row in enumerate(histories) if t < len(row)]
        for offset in range(0, len(interleaved), 8):
            group = interleaved[offset:offset + 8]
            for (i, _), hidden in zip(group, self.capture([text for _, text in group]), strict=True):
                features[i].append(hidden)
        return features

    def tensor_turn(self, features):
        lengths = [x[0].shape[0] for x in features]
        # Torch right-padding is never a write. Its positions are masked at
        # both pooling and recurrence.
        hidden = [torch.nn.utils.rnn.pad_sequence(layer, batch_first=True)
                  for layer in zip(*features, strict=True)]
        mask = torch.arange(max(lengths), device=self.device)[None] < torch.tensor(
            lengths, device=self.device)[:, None]
        return hidden, mask

    def fold(self, op, features):
        state = op.initial(len(features), self.device)
        for t in range(max(map(len, features))):
            valid = [i for i, row in enumerate(features) if t < len(row)]
            at = torch.tensor(valid, device=self.device)
            hidden, mask = self.tensor_turn([features[i][t] for i in valid])
            updated = op.advance(state.index_select(0, at), hidden, mask)
            state = state.index_copy(0, at, updated)
        return state

    def set_checkpointing(self, active):
        if active:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            for layer in self.layers[:self.memory_layers[0] + 1]:
                layer.gradient_checkpointing = False
        else:
            self.model.gradient_checkpointing_disable()

    def loss(self, questions):
        prompts, targets = [], []
        eos = self.tk.convert_tokens_to_ids("<|im_end|>")
        check(eos in self.stops, "training end token")
        for q, answer in questions:
            prompts.append(self.encode_request(q))
            targets.append(self.tk.encode(answer, add_special_tokens=False) + [eos])
        # Align the prompt boundary, and only project the few positions on
        # which next-token cross entropy is defined.
        width, count = max(map(len, prompts)), max(map(len, targets))
        ids, mask, labels = [], [], []
        for prompt, target in zip(prompts, targets, strict=True):
            front, tail = width - len(prompt), count - len(target)
            ids.append([self.tk.pad_token_id] * front + prompt + target + [self.tk.pad_token_id] * tail)
            mask.append([0] * front + [1] * (len(prompt) + len(target)) + [0] * tail)
            labels.append(target + [-100] * tail)
        ids, mask, labels = (torch.tensor(x, device=self.device) for x in (ids, mask, labels))
        pos = (mask.cumsum(1) - 1).masked_fill(mask == 0, 0)
        take = torch.arange(width - 1, width - 1 + count, device=self.device)
        # Caller retains the hooks through backward, including checkpoint
        # recomputation. No prompt targets or auxiliary supervision.
        logits = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                            use_cache=False, logits_to_keep=take).logits
        loss = F.cross_entropy(logits.float().transpose(1, 2), labels, reduction="none")
        return (loss.sum(1) / labels.ne(-100).sum(1)).mean()

    @torch.no_grad()
    def decode(self, prompts, *, op=None, state=None, cap=12, logits=False):
        ids, mask, pos = self.pad(prompts, left=True)
        cache, first = None, None
        results = [[] for _ in prompts]
        alive = [True] * len(prompts)
        hooked = op.inject(self.layers, state) if op is not None else nullcontext()
        chunk = max(128, min(1024, 2048 // len(prompts)))
        with hooked:
            for i in range(0, ids.shape[1], chunk):
                end = min(i+chunk, ids.shape[1])
                output = self.model(input_ids=ids[:, i:end], attention_mask=mask[:, :end],
                                    position_ids=pos[:, i:end], past_key_values=cache, use_cache=True,
                                    logits_to_keep=1)
                cache = output.past_key_values
            if logits:
                first = output.logits[:, -1].cpu().contiguous()
            for j in range(cap):
                ids = output.logits[:, -1].argmax(-1, keepdim=True)
                for i, token in enumerate(ids[:, 0].tolist()):
                    if alive[i]:
                        results[i].append(token)
                        alive[i] = token not in self.stops
                if not any(alive) or j + 1 == cap:
                    break
                position = mask.sum(1, keepdim=True)
                mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=1)
                output = self.model(input_ids=ids, attention_mask=mask, position_ids=position,
                                    past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = output.past_key_values
        return [E.parsed(self.tk, ids, len(prompt), False, self.closing[0], self.stops)
                for ids, prompt in zip(results, prompts, strict=True)], first

    def verify(self):
        return E.check_base(self.params)


def chunks(rows, size):
    for i in range(0, len(rows), size):
        yield rows[i:i+size]


def load_file(path):
    # Use audited Python file I/O for the Rust serialization library.
    return load_tensors(Path(path).read_bytes())


def save_file(tensors, path):
    with Path(path).open("xb") as stream:
        stream.write(dump_tensors(tensors))


def checkpoint_weights(op):
    return {k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            for k, v in op.state_dict().items()}


def training_questions(pair, index):
    theta = pair["truth"][index]["theta"]
    return [(q["q"], choice(theta, q["a"], q["b"])) for q in pair["trials"]]


def bucket(dim, kind):
    return "drift" if kind == "drift" else f"d{dim}"


def is_correct(prediction, gold):
    return int(D.norm(prediction["text"]) == D.norm(gold))


@torch.no_grad()
def validation(reader, op, episodes):
    hits = defaultdict(list)
    for tag, features, questions in episodes:
        state = reader.fold(op, features).repeat_interleave(4, dim=0)
        out, _ = reader.decode([reader.encode_request(q) for q, _ in questions], op=op, state=state)
        hits[tag].extend(is_correct(y, answer) for y, (_, answer) in zip(out, questions, strict=True))
    return {tag: dict(correct=sum(v), n=len(v), acc=sum(v) / len(v)) for tag, v in hits.items()}


def verify_gradient(op):
    gradients = {}
    for name, p in op.named_parameters():
        check(p.grad is not None and torch.isfinite(p.grad).all().item(), "disconnected gradient " + name)
        gradients[name] = p.grad.detach().float().norm().item()
    check(all(x > 0 for x in gradients.values()), "dead operator parameter")
    return gradients


def fit(root, protocol, phase):
    arm = ARMS[TRAIN_PHASES.index(phase)]
    reader = FrozenReader()
    torch.manual_seed(SEED)
    reader.set_checkpointing(True)
    hidden = reader.model.config.hidden_size
    op = operator(arm, hidden).to(reader.device)
    # Selection runs exactly the BF16 weights that will be sealed for inference.
    deployed = operator(arm, hidden).to(device=reader.device, dtype=torch.bfloat16).eval().requires_grad_(False)
    optim = torch.optim.AdamW(op.parameters(), lr=3e-4, weight_decay=0.01, foreach=False)
    plan = read(root / TRAIN)
    episodes = []
    for dim, kind, seed in plan["dev"]:
        pair = make_pair("dev", dim, kind, seed)
        features = reader.capture_flows(pair["histories"])
        questions = training_questions(pair, 0) + training_questions(pair, 1)
        # Fixed reusable diagnostics are kept on the host.
        episodes.append((bucket(dim, kind), [[tuple(t.cpu() for t in group) for group in row]
                                             for row in features], questions))
    store = []

    def selection(step):
        weights = checkpoint_weights(op)
        deployed.load_state_dict(weights, strict=True)
        reader.model.eval()
        start = time.perf_counter()
        hits = defaultdict(list)
        for tag, cpu_features, questions in episodes:
            features = [[tuple(t.to(reader.device) for t in group) for group in row] for row in cpu_features]
            result = validation(reader, deployed, [(tag, features, questions)])[tag]
            hits[tag].append(result)
        groups = {tag: {"correct": sum(r["correct"] for r in v), "n": sum(r["n"] for r in v)}
                  for tag, v in hits.items()}
        for v in groups.values():
            v["acc"] = v["correct"] / v["n"]
        macro = sum(x["acc"] for x in groups.values()) / len(groups)
        store.append(dict(step=step, groups=groups, macro=macro, seconds=time.perf_counter() - start))
        return macro, weights

    best, selected = -1.0, None
    train_trace, gradients = [], None
    steps = len(plan["train"]) // 2
    for step, descriptors in enumerate(chunks(plan["train"], 2), 1):
        lr = 3e-4 * (0.1 + 0.9 * (1 + math.cos(math.pi * (step - 1) / max(1, steps - 1))) / 2)
        optim.param_groups[0]["lr"] = lr
        optim.zero_grad(set_to_none=True)
        losses, captures, backwards = [], [], []
        started = time.perf_counter()
        for dim, kind, seed in descriptors:
            pair = make_pair("train", dim, kind, seed)
            reader.model.eval()
            features, capture_ms = cuda_timer(lambda: reader.capture_flows(pair["histories"]))
            reader.model.train()
            side_qs = (training_questions(pair, 0), training_questions(pair, 1))

            def backward():
                total = 0.0
                for side in (0, 1):
                    state = reader.fold(op, [features[side]]).repeat_interleave(4, dim=0)
                    with op.inject(reader.layers, state):
                        loss = reader.loss(side_qs[side])
                        check(torch.isfinite(loss).item(), "non-finite training CE")
                        (loss / 4).backward()
                    total += loss.detach().item()
                return total / 2

            loss, backward_ms = cuda_timer(backward)
            del features
            losses.append(loss)
            captures.append(capture_ms)
            backwards.append(backward_ms)
        if gradients is None:
            gradients = verify_gradient(op)
        torch.nn.utils.clip_grad_norm_(op.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        torch.cuda.synchronize()
        train_trace.append(dict(step=step, lr=lr, loss=sum(losses) / 2, descriptors=descriptors,
                                capture_ms=captures, backward_ms=backwards, seconds=time.perf_counter()-started))
        if step % protocol["budgets"]["eval_every"] == 0 or step == steps:
            macro, weights = selection(step)
            if macro > best:
                best, chosen, selected = macro, step, weights
    reader.set_checkpointing(False)
    file, log = FILES[phase]
    save_file(selected, str(root / file))
    save(root / log, dict(arm=arm, trace=train_trace, dev=store, selected_step=chosen,
                         weight_sha=sha(root / file), params=sum(p.numel() for p in op.parameters()),
                         first_gradient_norms=gradients, base_before=reader.base_before,
                         base_after=reader.verify(),
                         seconds_per_step=sum(x["seconds"] for x in train_trace) / steps))
    return reader.base_before


def load_operator(reader, root, arm):
    op = operator(arm, reader.model.config.hidden_size).to(device=reader.device, dtype=torch.bfloat16)
    op.load_state_dict(load_file(str(root / f"cold_input/{arm}.safetensors")), strict=True)
    return op.eval().requires_grad_(False)


def query_batches(rows, reader, op=None, states=None, context=None, *, batch=8):
    prompts = {r["id"]: reader.encode_request(r["q"], context(r) if context else None)
               for r in rows}
    ordered = sorted(rows, key=lambda r: (len(prompts[r["id"]]), r["id"]))
    result = {}
    for group in chunks(ordered, batch):
        parts = [group]
        if len(prompts[group[-1]["id"]]) > 2200:
            parts = list(chunks(group, 2))
        for part in parts:
            memory = None if states is None else torch.stack([states(r) for r in part]).to(reader.device)
            out, _ = reader.decode([prompts[r["id"]] for r in part], op=op, state=memory)
            result.update((r["id"], pred) for r, pred in zip(part, out, strict=True))
    return result


def parity_inference(reader, op, row, state):
    prompt = reader.encode_request(row["q"])
    output, first = reader.decode([prompt], op=op, state=state[None].to(reader.device), logits=True)
    return output[0], first[0]


def interventions(adapter, own, donor):
    swapped, returned = adapter.swap(own, donor, track="neural", target=I.STABLE)
    cleared = adapter.reset(own, track="neural", target=I.STABLE)
    check(swapped.stable.notes == own.stable.notes and returned.stable.notes == donor.stable.notes
          and cleared.stable.notes == own.stable.notes, "explicit track changed by neural intervention")
    check(torch.equal(swapped.stable.neural, donor.stable.neural)
          and torch.equal(returned.stable.neural, own.stable.neural) and cleared.stable.neural is None,
          "neural track intervention failed")
    return swapped, cleared


@torch.no_grad()
def benchmark(reader, op, exam):
    adapter = O.ExpMemoryAdapter(op)
    reports = {}
    for dim in (8, 32):
        chosen = []
        for row in exam["rows"]:
            if row["bank"] == BANKS[1] and row["dim"] == dim and row["world"] not in [r["world"] for r in chosen]:
                chosen.append(row)
            if len(chosen) == 3:
                break
        write_ms, read_ms, bytes_list = [], [], []
        for index, row in enumerate(chosen):
            state = I.State()
            for turn in exam["worlds"][row["world"]]:
                def step():
                    features = reader.capture([turn])
                    return adapter.update(state, reader.tensor_turn(features), enable_explicit=False)
                state, elapsed = cuda_timer(step)
                if index:
                    write_ms.append(elapsed)
            bytes_list.append(I.persistent_bytes(state))
            for question in (r["q"] for r in exam["rows"] if r["world"] == row["world"]):
                def read_once():
                    prompt = reader.encode_request(question)
                    return reader.decode([prompt], op=op, state=state.stable.neural[None])
                _, elapsed = cuda_timer(read_once)
                if index:
                    read_ms.append(elapsed)
        reports[str(dim)] = dict(write_ms=write_ms, read_ms=read_ms, bytes=bytes_list,
                                 tensor_bytes=O.STATE_BYTES, batch=1)
    return reports


@torch.no_grad()
def evaluate(root, protocol):
    exam = read(root / PUB)
    reader = FrozenReader()
    rows = exam["rows"]
    byid = {r["id"]: r for r in rows}
    special = [byid[k] for k in hot_plan(exam)]
    swapped_rows = [r for r in rows if r["bank"] == BANKS[2]]
    full_rows = [r for r in rows if r["bank"] in (BANKS[1], BANKS[4])]
    started = time.perf_counter()
    result = {k: {} for k in byid}
    states, first, hot, times = {}, {}, {}, {}
    zero = query_batches(rows, reader)
    full = query_batches(full_rows, reader, context=lambda r: E.numbered(exam["worlds"][r["world"]]))
    for row in rows:
        k = row["id"]
        result[k]["zero_mem"] = zero[k]
        if k in full:
            result[k]["full_off"] = full[k]
    times["blind_references"] = time.perf_counter() - started
    tests = None
    for arm in ARMS:
        start = time.perf_counter()
        op = load_operator(reader, root, arm)
        adapter = O.ExpMemoryAdapter(op)
        memory = {}
        worlds = list(exam["worlds"])
        for group in chunks(worlds, 4):
            feats = reader.capture_flows([exam["worlds"][wid] for wid in group])
            encoded = reader.fold(op, feats).cpu().contiguous()
            check(torch.isfinite(encoded).all().item(), "non-finite persisted memory")
            for wid, tensor in zip(group, encoded, strict=True):
                states[f"{arm}/{wid}"] = tensor.clone().contiguous()
                memory[wid] = adapter.update_state(I.State(), neural=tensor)
        for k, pred in query_batches(rows, reader, op, lambda r: memory[r["world"]].stable.neural).items():
            result[k][arm] = {"own": pred}
        swapped, cleared = {}, {}
        for r in swapped_rows:
            swapped[r["world"]], cleared[r["world"]] = interventions(
                adapter, memory[r["world"]], memory[r["twin"]])
        for route, states_ in (("donor", swapped), ("reset", cleared)):
            def fetch(row):
                value, _ = adapter.read(states_[row["world"]], enable_explicit=False)
                return op.initial(1, "cpu")[0] if value is None else value
            for k, pred in query_batches(swapped_rows, reader, op, fetch).items():
                result[k][arm][route] = pred
        for r in special:
            k = f"{arm}/{r['id']}"
            hot[k], first[k] = parity_inference(reader, op, r, memory[r["world"]].stable.neural)
            result[r["id"]][arm]["own"] = hot[k]
        times[arm] = time.perf_counter()-start
        if arm == ARMS[-1]:
            tests = benchmark(reader, op, exam)
    start = time.perf_counter()
    controls = read(root / ORACLES)
    for method in ("oracle_single_reader", "oracle_full_state_reader"):
        eligible = [r for r in rows if method in controls[r["id"]]]
        for i in (0, 1):
            preds = query_batches(eligible, reader, context=lambda r: controls[r["id"]][method][i])
            for k, pred in preds.items():
                result[k].setdefault(method, []).append(pred)
    times["oracle_references"] = time.perf_counter() - start
    save_file(states, str(root / STATES))
    save_file(first, str(root / HOT))
    save(root / PRED, dict(rows=result, hot=hot, times=times, benchmark=tests,
                           base_before=reader.base_before, base_after=reader.verify()))
    return reader.base_before


@torch.no_grad()
def cold_verify(root, protocol):
    reader = FrozenReader()
    exam = read(root / PUB)
    states = load_file(str(root / STATES))
    byid = {r["id"]: r for r in exam["rows"]}
    preds, tensors, causal = {}, {}, {}
    for arm in ARMS:
        op = load_operator(reader, root, arm)
        adapter = O.ExpMemoryAdapter(op)
        for key in hot_plan(exam):
            row = byid[key]
            state = states[f"{arm}/{row['world']}"]
            preds[f"{arm}/{key}"], tensors[f"{arm}/{key}"] = parity_inference(reader, op, row, state)
        # Exercise both interfaces on actual restored BF16 state. Store
        # hashes and separate full-vocabulary logits for independent audit.
        r = next(x for x in exam["rows"] if x["bank"] == BANKS[2])
        first, second = [states[f"{arm}/{r[k]}"] for k in ("world", "twin")]
        a, b = (adapter.update_state(I.State(), neural=value, explicit=tag)
                for value, tag in ((first, "left"), (second, "right")))
        donor, cleared = interventions(adapter, a, b)
        prompt = reader.encode_request(r["q"])
        route_outputs = {}
        for route, candidate in (("own", a), ("donor", donor), ("reset", cleared)):
            selected, _ = adapter.read(candidate, enable_explicit=False)
            buf = op.initial(1, reader.device)[0] if selected is None else selected
            route_outputs[route], tensors[f"{arm}/{route}"] = parity_inference(reader, op, r, buf)
        unhooked, raw = reader.decode([prompt], logits=True)
        check(route_outputs["reset"]["ids"] == unhooked[0]["ids"]
              and torch.equal(tensors[f"{arm}/reset"].view(torch.int16), raw[0].view(torch.int16)),
              "zero state must preserve frozen reader bit for bit")
        tensors[f"{arm}/unhooked"] = raw[0]
        causal[arm] = dict(case=r["id"], outputs=route_outputs, unhooked=unhooked[0],
                           own_bytes=I.persistent_bytes(a), donor_bytes=I.persistent_bytes(donor),
                           reset_bytes=I.persistent_bytes(cleared))
    save_file(tensors, str(root / COLD))
    save(root / VERIFY, dict(rows=preds, interventions=causal,
                             base_before=reader.base_before, base_after=reader.verify()))
    return reader.base_before


def parity(root, predictions, exam):
    cold = read(root / VERIFY)
    hot_rows = predictions["hot"]
    hot, other = (load_file(str(root / name)) for name in (HOT, COLD))
    expected = {f"{arm}/{key}" for arm in ARMS for key in hot_plan(exam)}
    extensions = {f"{arm}/{tag}" for arm in ARMS for tag in ("own", "donor", "reset", "unhooked")}
    check(set(hot_rows) == set(cold["rows"]) == set(hot) == expected
          and set(other) == expected | extensions, "cold parity inventory")
    for k in expected:
        check(hot_rows[k]["ids"] == cold["rows"][k]["ids"] and
              torch.equal(hot[k].view(torch.int16), other[k].view(torch.int16)),
              f"token/logit parity {k}")
    for arm in ARMS:
        z = cold["interventions"][arm]
        check(z["outputs"]["reset"]["ids"] == z["unhooked"]["ids"] and
              torch.equal(other[f"{arm}/reset"].view(torch.int16), other[f"{arm}/unhooked"].view(torch.int16)) and
              z["own_bytes"] == z["donor_bytes"] == z["reset_bytes"] + O.STATE_BYTES, "zero control")
    return dict(exact=len(expected), tokens=sum(len(x["ids"]) for x in hot_rows.values()),
                max_abs=0.0, zero_max_abs=0.0)


def case_table(exam, gold, raw, historical):
    out = []
    cases = {r["id"]: r for r in exam["rows"]}
    check(set(raw) == set(cases) == set(gold), "case coverage")
    for key, row in cases.items():
        label, entries = gold[key], raw[key]
        other = gold[label["mirror"]]["answer"]
        computed = analytic(row, exam["worlds"][row["world"]], label)
        hits = {"analytic_hadamard": int(computed == label["answer"])}
        for arm in ARMS:
            hits[arm] = is_correct(entries[arm]["own"], label["answer"])
            if row["bank"] == BANKS[2]:
                hits[f"{arm}/donor"] = is_correct(entries[arm]["donor"], other)
                hits[f"{arm}/reset"] = is_correct(entries[arm]["reset"], label["answer"])
                hits[f"{arm}/flip"] = int(D.norm(entries[arm]["own"]["text"]) in CHOICES and
                                          D.norm(entries[arm]["donor"]["text"]) in CHOICES and
                                          D.norm(entries[arm]["own"]["text"]) != D.norm(entries[arm]["donor"]["text"]))
                hits[f"{arm}/joint"] = hits[arm] * hits[f"{arm}/donor"]
        for mode in ("oracle_single_reader", "oracle_full_state_reader", "zero_mem", "full_off"):
            if mode in entries:
                pred = entries[mode][label["oracle_index"]] if mode.startswith("oracle_") else entries[mode]
                hits[mode] = is_correct(pred, label["answer"])
        if row["bank"] == BANKS[0]:
            hits.update({f"63/{k}": historical[key]["hits"][k]
                         for k in LEGACY if k in historical[key]["hits"]})
        out.append(dict(id=key, bank=row["bank"], dim=row["dim"], mirror=label["mirror"],
                        cluster=label["cluster"], contrast=label.get("contrast", False),
                        gold=label["answer"], hits=hits))
    return out


def paired(rows, a, b):
    strata = defaultdict(lambda: defaultdict(list))
    for r in rows:
        h = r["hits"]
        if a in h and b in h:
            bank, dim, group = r["cluster"]
            strata[bank, dim][group].append(h[a] - h[b])
    samples = [[(sum(seq), len(seq)) for _, seq in sorted(v.items())]
               for _, v in sorted(strata.items())]
    if not samples:
        return None
    n = sum(t[1] for group in samples for t in group)
    observed = sum(t[0] for group in samples for t in group) / n
    rng = random.Random(SEED)
    generated = []
    for _ in range(DRAWS):
        drawn = [rng.choice(group) for group in samples for _ in group]
        generated.append(sum(x[0] for x in drawn) / sum(x[1] for x in drawn))
    generated.sort()
    return dict(n=n, clusters=sum(map(len, samples)), delta=observed,
                ci95=[generated[249], generated[9749]])


def quantiles(values):
    v = sorted(values)
    return dict(n=len(v), mean=sum(v)/len(v), p50=v[(len(v)-1)//2], p95=v[math.ceil(len(v)*.95)-1])


def summary(cases, predictions, hotcold, estimate, compare=paired):
    groups = {"ALL": cases, "T1+T2": [r for r in cases if r["bank"] in BANKS[:2]]}
    for bank in BANKS:
        subset = [r for r in cases if r["bank"] == bank]
        groups[bank] = subset
        for dim in sorted({r["dim"] for r in subset}):
            groups[f"{bank}/d{dim}"] = [r for r in subset if r["dim"] == dim]
        if bank in (BANKS[2], BANKS[4]):
            labels = ("changed", "unchanged") if bank == BANKS[2] else ("flipped_dims", "kept_dims")
            for label, bit in zip(labels, (True, False), strict=True):
                groups[f"{bank}/{label}"] = [r for r in subset if r["contrast"] == bit]
    report = {}
    byid = {r["id"]: r for r in cases}
    contrasts = [(ARMS[2], arm) for arm in ARMS[:2]]
    contrasts += [(arm, ref) for arm in ARMS for ref in
                  ("zero_mem", "full_off", *(f"63/{k}" for k in LEGACY))]
    contrasts += [(f"{ARMS[2]}/{tag}", f"{ref}/{tag}")
                  for tag in ("donor", "reset", "flip", "joint") for ref in ARMS[:2]]
    for group, rows in groups.items():
        names = set().union(*(r["hits"] for r in rows))
        numbers = {}
        for name in sorted(names):
            observed = [r["hits"][name] for r in rows if name in r["hits"]]
            mirrors = [r["hits"][name] * byid[r["mirror"]]["hits"][name] for r in rows
                       if r["id"] < r["mirror"] and name in r["hits"] and name in byid[r["mirror"]]["hits"]]
            numbers[name] = dict(n=len(observed), correct=sum(observed), acc=sum(observed)/len(observed),
                                 mirror_n=len(mirrors), mirror_correct=sum(mirrors))
        intervals = {}
        for left, right in contrasts:
            if left in names and right in names:
                ci = compare(rows, left, right)
                if ci:
                    intervals[f"{left} - {right}"] = ci
        report[group] = dict(n=len(rows), methods=numbers, paired=intervals)
    delta = ARMS[-1]

    def acc(group, method=delta):
        return report[group]["methods"][method]["acc"]

    def t12(bank):
        return dict(d8=acc(bank+"/d8"), d32=acc(bank+"/d32"))

    t1, t2 = map(t12, BANKS[:2])
    t3 = dict(changed_donor_follow=acc(BANKS[2]+"/changed", delta+"/donor"),
              unchanged_preserve=acc(BANKS[2]+"/unchanged", delta+"/joint"),
              changed_joint_follow=acc(BANKS[2]+"/changed", delta+"/joint"),
              reset_acc=acc(BANKS[2], delta+"/reset"), own_acc=acc(BANKS[2]))
    diff = report["T1+T2"]["paired"][f"{delta} - {ARMS[0]}"]
    drift = {group: report[group]["paired"][f"{delta} - {ARMS[1]}"] for group in
             (BANKS[4], BANKS[4]+"/flipped_dims", BANKS[4]+"/kept_dims")}
    feasibility = dict(
        G1=dict(passed=t1["d8"] >= .85 and t1["d32"] >= .75, **t1),
        G2=dict(passed=t2["d8"] >= .85 and t2["d32"] >= .75, **t2),
        G3=dict(passed=t3["changed_donor_follow"] >= .8 and t3["unchanged_preserve"] >= .8
                and .4 <= t3["reset_acc"] <= .6, **t3),
        G4=dict(passed=diff["ci95"][0] > 0, **diff),
        G5=dict(passed=acc(BANKS[3]) >= .70, composition=acc(BANKS[3]), drift=drift),
    )
    check(report["ALL"]["methods"]["analytic_hadamard"]["acc"] == 1.0, "analytic 100%")
    return dict(groups=report, feasibility=feasibility, hot_cold=hotcold, projected_seconds=estimate,
                batch1={dim: {"write_ms": quantiles(v["write_ms"]), "read_ms": quantiles(v["read_ms"]),
                              "tensor_bytes": v["tensor_bytes"], "persistent_bytes": max(v["bytes"])}
                        for dim, v in predictions["benchmark"].items()})


def estimate_runtime(root):
    eval_seconds = read(root / "eval_all.manifest.json")["seconds"]
    target = 600
    scale_train = 0.0
    for arm in ARMS:
        log = read(root / f"{arm}_training.json")
        scale_train += target * log["seconds_per_step"] + 4 * 6 * sum(
            row["seconds"] for row in log["dev"]) / len(log["dev"])
    fixed = read(root / "prepare.manifest.json")["seconds"] + read(root / "cold_verify.manifest.json")["seconds"]
    return dict(train=scale_train, evaluation=eval_seconds * 16, fixed=fixed,
                full_total=scale_train + eval_seconds * 16 + fixed,
                method="smoke mean step × 600 per arm; dev size × 6; conservative eval × 16")


def score(root, protocol):
    exam, gold, preds = (read(root / file) for file in (PUB, GOLD, PRED))
    historical = {r["id"]: r for r in read(SOURCE63 / "case_scores.json")["d"]}
    cases = case_table(exam, gold, preds["rows"], historical)
    report = summary(cases, preds, parity(root, preds, exam),
                     estimate_runtime(root) if protocol["smoke"] else None)
    report["smoke"] = protocol["smoke"]
    save(root / "case_scores.json", cases)
    save(root / "result.json", report)
    print("4B-65 gates", {key: v["passed"] for key, v in report["feasibility"].items()}, flush=True)
    if protocol["smoke"]:
        print("Estimated --full minutes", round(report["projected_seconds"]["full_total"] / 60, 2), flush=True)


def blind(root, phase):
    allowed = BLIND[phase] | {"protocol.json", *(f"{p}.manifest.json" for p in PHASES)}
    outputs = {*FILES[phase], phase + ".manifest.json"}

    sealing = False

    def hook(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        writing = args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
        if "private" in (p.casefold() for p in path.parts):
            raise PermissionError("blind private boundary")
        if path.is_relative_to(root):
            writable = outputs if writing else allowed | (outputs if sealing else set())
            if path.relative_to(root).as_posix() not in writable:
                raise PermissionError("blind phase allowlist")
        elif path.is_relative_to(RUNS) or path.is_relative_to(E.UP / "runs"):
            raise PermissionError("blind upstream boundary")

    sys.addaudithook(hook)
    probes = (root / GOLD, root / TRAIN, root / PRED, root / HOT,
              SOURCE63 / S.PUB, SOURCE63 / S.GOLD, SOURCE64 / "result.json")
    for path in probes:
        try:
            with path.open("rb"):
                pass
        except PermissionError:
            continue
        raise ValueError(f"blind guard failed {path}")
    def artifact_hashes():
        nonlocal sealing
        sealing = True
        try:
            return {name: sha(root / name) for name in FILES[phase]}
        finally:
            sealing = False

    return allowed, len(probes), artifact_hashes


def chain(root, phases, visible=None):
    inventory, pids, ancestry = set(), set(), {}
    for phase in phases:
        file = phase + ".manifest.json"
        row = read(root / file)
        check(row["phase"] == phase and row["previous"] == ancestry and row["pid"] not in pids,
              "phase ancestry " + phase)
        check(row["base_before"] == row["base_after"] == BASE and row["oom"] == 0
              and row["blocked"] == (7 if phase in BLIND else 0), "runtime checks " + phase)
        limit = 11.0 if phase in TRAIN_PHASES else 11.5
        check(0 <= row["peak_alloc_gib"] <= limit and row["seconds"] >= 0, "resource limit " + phase)
        check(set(row["files"]) == set(FILES[phase]) and inventory.isdisjoint(row["files"]),
              "payload " + phase)
        for k, v in row["files"].items():
            if visible is None or k in visible:
                check(sha(root / k) == v, "artifact changed " + k)
        ancestry[phase] = sha(root / file)
        pids.add(row["pid"])
        inventory.update((file, *row["files"]))
    check(D.inventory(root) == inventory, "unmanifested file or attempted re-run")
    return ancestry


def stage(root, phase, smoke):
    start = time.perf_counter()
    blocked, peak, before = 0, 0.0, BASE
    manifest_files = lambda: {name: sha(root / name) for name in FILES[phase]}
    if phase == "prepare":
        previous = {}
        prepare(root, smoke)
    else:
        visible = None
        if phase in BLIND:
            visible, blocked, manifest_files = blind(root, phase)
        previous = chain(root, PHASES[:PHASES.index(phase)], visible)
        protocol = read(root / "protocol.json")
        check(protocol["smoke"] == smoke and protocol["scripts"] == scripts(), "protocol mode/sources")
        if phase == "score":
            check(protocol["upstream"] == source_seals(), "upstream changed")
            score(root, protocol)
        else:
            check(torch.cuda.is_available(), "GPU phase requires local CUDA")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.cuda.reset_peak_memory_stats()
            if phase in TRAIN_PHASES:
                before = fit(root, protocol, phase)
            elif phase == "eval_all":
                before = evaluate(root, protocol)
            else:
                before = cold_verify(root, protocol)
            peak = torch.cuda.max_memory_allocated() / 2**30
            check(peak <= (11.0 if phase in TRAIN_PHASES else 11.5), f"{phase} peak allocated {peak:.3f} GiB")
    seconds = time.perf_counter() - start
    save(root / f"{phase}.manifest.json",
         dict(phase=phase, pid=os.getpid(), previous=previous, blocked=blocked,
              base_before=before, base_after=BASE, peak_alloc_gib=peak, oom=0, seconds=seconds,
              files=manifest_files()))
    print(f"{phase} pid={os.getpid()} seconds={seconds:.2f} peak_alloc_gib={peak:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--phase", choices=("all", *PHASES), default="all")
    args = parser.parse_args()
    default = RUNS / ("4B-65-smoke" if args.smoke else "4B-65-full")
    root = (args.run_dir or default).resolve()
    check(root.name.startswith("4B-65-"), "new route II run directory required")
    if args.phase == "all":
        for phase in PHASES:
            subprocess.run([sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()),
                            "--smoke" if args.smoke else "--full", "--phase", phase,
                            "--run-dir", str(root)], check=True, cwd=E.ROOT)
    else:
        stage(root, args.phase, args.smoke)


if __name__ == "__main__":
    main()
