"""Round 60. Offline training and cold evaluation of two native Qwen3-4B LoRAs."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from contextlib import contextmanager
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
import unicodedata

sys.dont_write_bytecode = True
import cross_scale_diag_59 as D
import judge_parity_59b as J

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
UP, CN, EN, MODEL, RUNS = D.UP, D.CN, D.EN, D.MODEL, D.RUNS
ROUND59 = RUNS / "4B-59-full"
PARITY = RUNS / "4B-59b-judge-parity-v2"
PINS = D.PINS | {
    ROUND59: "84c12d66f7b8eb9624a76eac911f0aef2a4a4bfe28ba65ae651eb30304d06f09",
    PARITY: "741fa42115bda2fb5a24ee89045402c3efcee0052eded52911682d4891846ed8",
}
check, read, save, sha = D.check, D.read, D.save, D.sha
PHASES = ("prepare", "train_router", "train_writer", "write", "eval_cn", "eval_en",
          "judge_en", "cold_verify", "score")
BLIND = {"write", "eval_cn", "eval_en", "cold_verify"}
PUB, ORACLE = "cold_input/manifest.json", "cold_input/oracle_plan.json"
NOTES, ROUTES = "cold_input/notes_4b.json", "cold_input/routes_4b.json"
ADAPTER = {k: f"cold_input/{k}_4b.safetensors" for k in ("router", "writer")}
FILES = {
    "prepare": ("protocol.json", PUB, ORACLE, "private/labels.json", "private/train_dev.json"),
    "train_router": (ADAPTER["router"], "router_summary.json", "router_dev.json"),
    "train_writer": (ADAPTER["writer"], "writer_summary.json", "writer_dev.json"),
    "write": (NOTES, ROUTES, "write_summary.json"),
    "eval_cn": ("cn.json", "hot_cn.json"),
    "eval_en": ("en.json", "hot_ref.json"),
    "judge_en": ("judgments.json",),
    "cold_verify": ("cold.json",),
    "score": ("case_scores.json", "result.json"),
}
READ_FILES = {
    "write": {PUB, ORACLE, *ADAPTER.values()},
    "eval_cn": {NOTES},
    "eval_en": {NOTES, "hot_cn.json"},
    "cold_verify": {NOTES},
}
RANKS = {"router": (8, 16_515_072), "writer": (16, 33_030_144)}
CN_ALLOC = {
    "habit": 1, "trust": 1, "open_compact": 1, "open_single": 1, "open_multi": 1,
    "open_robust": 1, "patch_ban": 1, "ban_alt_4b": 1, "kdconv_roll": 2,
    "overflow_latest_fix": 1, "real_chatter_keep": 1,
}
BIYONG_KEYS = ("避用:", "避用：")
MAIN = ("4B_native_routed", "4B_native_oracle")
OPEN = "4B_native_80b"
PRE, PROBE, POST = "4B_native_pre", "4B_native_probe", "4B_native_post"
EN_NATIVE = ("4B_native_en240b_s14", "4B_native_en240b_v2")
DEFAULT, MISS, AMB = "默认", "MISSING", "AMBIGUOUS"
NONE = "无"
SEED = 600001
BAN_VOCAB = {
    "train": (("阙苒", "缑蔚", "宓晞", "仉旻", "冉钧", "戎媞", "钭洛", "禚蔓"),
              ("皂荚革", "藺芯纸", "漆砂箔", "锦蕉纱", "树脂毡条", "蓖麻蜡片",
               "楮皮衬", "菠萝叶丝", "羊栖菜胶", "蚕豆蜡膜", "石蕊粗毡", "茭白叶片")),
    "dev": (("褚澍", "郜澄", "隗旸", "冀颂"),
            ("水葫芦纤维", "紫苏茎片", "艾叶棉纸", "木鳖子膜",
             "莲梗丝垫", "薄荷藤片", "雾蓝粉蜡", "紫荆芯绳")),
}
BAN_TEXT = (
    "{name}一碰{bad}就难受，换成{good}一直用得好好的。",
    "别给{name}用{bad}，会起疹子。平常用{good}一点问题没有。",
    "{name}碰不得{bad}，日常改用{good}才合适。",
    "{name}自己说对{bad}过敏，后来一直用{good}，从没出过状况。",
    "这类东西{name}忌用{bad}，换{good}就行，{good}是常用的。",
    "{name}前几次用{bad}发痒，现在只碰{good}，已经试过没事。",
    "听{name}说，{bad}实在不能碰。确认过了，{good}可以照常用。",
    "{name}用了{bad}不舒服，之后改成{good}，一直正常。",
)
BAN_DEV_TEXT = (
    "给{name}记清楚，接触{bad}会不适，实际试过{good}可以放心继续用。",
    "替{name}留一条备忘：{bad}已经确认不耐受，代替它用{good}是安全的。",
)
Q_LABEL = r"(?:问题|提问|请判断|问话)\s*[：:]\s*"
BLOCK = re.compile(r"(?ms)(?:^|(?<=[。！？]))[ \t]*(?:规则|说明|须知|指引)\s*[：:].*?" + Q_LABEL)
OPTIONS = re.compile(r"[（(]\s*候选\s*[：:][^）)\n]*[）)]")
TAIL = re.compile(r"(?s)(?:只(?:输出|写|答|报|回复)|仅(?:答|输出|写|回复)|严禁解释).*$")


def canonical(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings(item)


def scripts():
    files = [Path(__file__), Path(__file__).with_name("audit_native_explicit_60.py"),
             Path(D.__file__), Path(J.__file__)]
    return {p.name: sha(p) for p in files}


def assets():
    """Require every declared upstream payload to match a pinned final manifest."""
    manifest = MODEL / "SHA256SUMS.txt"
    check(sha(manifest) == D.MODEL_SEAL, "MODEL_SEAL")
    model = {name.lstrip("*"): sig for sig, name in
             (line.split() for line in manifest.read_text("utf8").splitlines())}
    check(len(model) == 12 and all(sha(MODEL / name) == sig for name, sig in model.items()),
          "Qwen3-4B checkpoint")
    upstream = {}
    for directory, pin in PINS.items():
        final = directory / "score.manifest.json"
        check(sha(final) == pin, directory.name)
        phases = read(final)["previous"] | {"score": pin}
        prior, files = {}, {}
        pids = set()
        for phase, sig in phases.items():
            path = directory / (phase + ".manifest.json")
            check(sha(path) == sig, str(path))
            entry = read(path)
            check(entry["phase"] == phase and entry["previous"] == prior
                  and files.keys().isdisjoint(entry["files"]) and entry["pid"] not in pids,
                  f"{directory.name}/{phase}: invalid chain")
            pids.add(entry["pid"])
            prior[phase] = sig
            files.update(entry["files"])
        for name, sig in files.items():
            path = (directory / name).resolve()
            check(path.is_relative_to(directory) and sha(path) == sig, str(path))
        sealed = {item.relative_to(directory).as_posix() for sub in ("cold_input", "private")
                  for item in (directory / sub).rglob("*") if item.is_file()}
        check(sealed <= files.keys(), f"{directory.name}: unsealed inputs")
        upstream[directory.name] = {"chain": phases, "files": files}
    return {"model_seal": D.MODEL_SEAL, "model": model, "upstream": upstream}


def configuration():
    cn = read(CN / "protocol.json")
    en = read(EN / "protocol.json")
    verdict = en["prompts"][4]
    check(verdict == J.JUDGE_SYS_V2, "59b v2 judge")
    return {
        "router_system": cn["router_system"], "cn_system": cn["system"],
        "en_system": en["prompts"][0], "s14": en["prompts"][3], "v2": en["prompts"][2],
        "judge_v2": verdict, "cn_alloc": CN_ALLOC, "en_weights": en["allocation"],
        "closed_thinking": True, "seed": SEED, "draws": 10000, "dtype": "bfloat16",
        "hyperparameters": {
            "router": {"rank": 8, "steps": 800, "micro": 2, "effective": 8,
                       "warmup": 80, "eval_every": 200},
            "writer": {"rank": 16, "steps": 600, "micro": 2, "effective": 16,
                       "warmup": 60, "eval_every": 200},
            "lr": 1e-4, "min_lr": 1e-5, "wd": 0.05, "clip": 1.0, "dropout": 0.05,
        },
    }


def episode_plan(episode):
    prefix = episode.get("prefix", [])
    turns = prefix + episode["turns"]
    tagged = [DEFAULT] * len(prefix) + episode["writes"]
    groups = {}
    for i, slot in enumerate(tagged):
        if slot != "=":
            groups.setdefault(slot, []).append(i)
    slots = list(groups)
    return turns, groups, slots


def materials(smoke):
    original, labels = D.materials(smoke)
    legacy_ids = {x["id"] for x in original["legacy"]}
    episodes = read(CN / "private/episodes.json")
    public = {"legacy": [], "episodes": [], "cn": [], "loop": [], "en": [], "router": []}
    oracle = {}
    histories = {}
    offset = 0
    for ep in episodes:
        turns, groups, slots = episode_plan(ep)
        code = f"s{len(public['episodes'])}"
        active = []
        for q in ep["questions"]:
            key = f"l{offset}"
            offset += 1
            histories[ep["bank"], ep["pair"], ep["side"], q["question"]] = turns
            if key not in legacy_ids:
                continue
            public["legacy"].append({"id": key, "bank": ep["bank"], "stream": code, "q": q["question"]})
            active.append((key, slots.index(q["key"]) if q["key"] in slots else None))
        if active:
            public["episodes"].append({"id": code, "bank": ep["bank"], "turns": turns})
            oracle[code] = {"streams": list(groups.values()), "queries": dict(active)}
            for key, _ in active:
                labels[key]["stream"] = code
                labels[key]["writes"] = [DEFAULT] * len(ep.get("prefix", [])) + ep["writes"]
                labels[key]["prefix_count"] = len(ep.get("prefix", []))
    public["cn"] = [{k: x[k] for k in ("id", "bank", "q", "turns")} for x in original["cn"]]
    source_loop = read(CN / "cold_input/public_cases.json")
    for x in original["loop"]:
        key = x["id"]
        src = source_loop[labels[key]["i"]]
        turns = x["turns"]
        restored = src["control"] and not turns and src.get("seed_note") not in (None, NONE)
        if restored:
            bank = src["bank"].removeprefix("M4_").removesuffix("_ctrl")
            origin = (bank, src["pair"], src["side"], x["q"])
            check(origin in histories, f"missing original control history: {key}")
            turns = histories[origin]
        public["loop"].append({
            "id": key, "bank": x["bank"], "q": x["q"], "turns": turns,
            "path": src["path"],
            "reply_turns": None if x["post_turns"] is None else x["post_turns"][len(x["turns"]):],
        })
        labels[key]["restored_source_history"] = bool(restored)
        labels[key]["writes"] = [DEFAULT] * len(turns) if restored else src["oracle_writes"]
    for row in original["en"]:
        public["en"].append({k: v for k, v in row.items() if k != "sessions"} | {
            "sessions": [{k: v for k, v in s.items() if k != "note"} for s in row["sessions"]]
        })
    ox = read(CN / "cold_input/open_stress.json")
    og = read(CN / "private/open_stress_gold.json")
    old = read(CN / "case_scores.json")["router"]
    check(len(ox) == len(og) == len(old) == 500, "open routing counts")
    counts = Counter()
    for i, (x, g, baseline) in enumerate(zip(ox, og, old, strict=True)):
        check(x["case_id"] == g["case_id"] == baseline["pair"] and x["bank"] == baseline["bank"],
              "open routing alignment")
        if smoke and counts[x["bank"]] >= 2:
            continue
        counts[x["bank"]] += 1
        public["router"].append(x)
        labels[x["case_id"]] = {"answer": g["gold"], "i": i}
    return public, labels, oracle


def ban_rows(dev):
    names, items = BAN_VOCAB["dev" if dev else "train"]
    rng = random.Random(SEED + int(dev))
    templates = BAN_DEV_TEXT if dev else BAN_TEXT
    rows = []
    combos = [(n, a, b, t) for n in names for a in items for b in items if a != b for t in templates]
    rng.shuffle(combos)
    for i, (name, bad, good, form) in enumerate(combos[:24 if dev else 600]):
        turn = form.format(name=name, bad=bad, good=good)
        ban_pair = f"禁用:{bad};可用:{good}"
        question = f"给{name}备{bad}还是{good}？只答可用材料的名称。"
        if not dev and i % 6 == 0:
            old, target = NONE, f"{name} {ban_pair}"
        elif not dev and i % 6 == 1:
            value = next(v for v in items if v not in (bad, good))
            turn = f"另外也记一下，{name}的衬夹以后都用{value}。"
            old = f"{name} {ban_pair}"
            target = f"{old};衬夹:{value}"
        else:
            other = names[(names.index(name) + 1) % len(names)]
            same = i % 3 != 0
            owner = name if same else other
            old = owner + (" 纺锤:胶木轴;绷框:柳木条;细针:油蜡套" if i % 4 == 0
                           else " 背衬:雾色薄板" if dev else " 衬夹:茜染纸舌")
            suffix = ("" if same else name + " ") + ban_pair
            preserved = old.split(";")
            while len(";".join([*preserved, suffix]).encode()) > 80:
                preserved.pop(0)
                if preserved:
                    preserved[0] = owner + " " + preserved[0]
                else:
                    suffix = f"{name} {ban_pair}"
            target = ";".join([*preserved, suffix])
        rows.append(dict(old=old, turns=[turn], target=target, question=question, gold=good, banned=bad))
    return rows


@contextmanager
def upstream_imports():
    """Historical dataset builders resolve their cache paths at import time."""
    cwd, old_path = Path.cwd(), sys.path[:]
    os.chdir(UP)
    sys.path.insert(0, str(UP / "tools"))
    try:
        yield
    finally:
        os.chdir(cwd)
        sys.path[:] = old_path


def chinese_base():
    # This is the exact classic data constructor called by 1.7B-15.training_data.
    with upstream_imports():
        import memkv_repro as R
        from multislot_route_a1_09 import writer_pool
        R.libraries()
        config = read(CN / "protocol.json")["config"]
        _, base = writer_pool(config, keep=True)
    return {k: dict(bins) for k, bins in base.items()}


def training_material():
    def ban_text(text):
        return text.replace("避用:", "禁用:").replace("避用：", "禁用:")

    rt, rd = read(CN / "private/train_dev.json")
    extra = read(CN / "private/additions.json")
    cn = chinese_base()
    cn["patch_ban"] = cn.pop("patch") | {"ban_avoid_v61": extra.pop("ban_avoid_v61")}
    extra["ban_alt_4b"] = [(x["old"], x["turns"], x["target"]) for x in ban_rows(False)]
    cn.update({k: {"all": rows} for k, rows in extra.items()})
    cn = {
        k: {sub: [[ban_text(old), list(turns), ban_text(target)] for old, turns, target in rows]
            for sub, rows in bins.items()}
        for k, bins in cn.items()
    }
    dev = read(CN / "private/dev.json")
    dev["d1_ban_dev"] = dev.pop("d1_avoid_dev")
    dev["ban_alt_dev"] = ban_rows(True)
    for items in dev.values():
        for x in items:
            for key in ("old", "target"):
                if key in x:
                    x[key] = ban_text(x[key])
    return dict(router_train=rt, router_dev=rd, cn=cn, dev_cn=dev,
                en=read(EN / "private/train_pool.json"), dev_en=read(EN / "private/dev_en.json"))


def english_signature(lines):
    exact, grams = set(), set()
    for line in lines:
        tokens = D.words(line)
        if tokens:
            exact.add(" ".join(tokens))
        grams.update(zip(*(tokens[i:] for i in range(8))))
    return exact, grams


def preparation_report(pool):
    """Material checks run against the complete sealed exam, including during smoke."""
    episodes = read(CN / "private/episodes.json")
    exams = {
        "legacy": episodes,
        "router": read(CN / "cold_input/open_stress.json"),
        "cn": [read(CN / "cold_input/c_open.json"), read(CN / "private/c_open_gold.json")],
        "loop": [read(CN / "private/cases.json"), [r.get("sim", {}).get("clarify", {}).get("own", [])
                                                  for r in read(CN / "interact_trace.json")["rows"]]],
    }
    vio = {}
    # Compare both the fresh lexicon as substrings and specific turns/questions as exact surfaces.
    for which, rows in (("train", ban_rows(False)), ("dev", pool["dev_cn"]["ban_alt_dev"])):
        vocab = BAN_VOCAB[which]
        lex = set(map(canonical, (*vocab[0], *vocab[1])))
        forms = {canonical(s) for row in rows for s in (*row["turns"], row["question"])}
        for zone, exam in exams.items():
            values = set(map(canonical, strings(exam)))
            vio[f"ban_{which}/{zone}"] = [len(forms & values), sum(any(v in s for s in values) for v in lex)]
    a, b = BAN_VOCAB.values()
    train_alt, dev_alt = ban_rows(False), pool["dev_cn"]["ban_alt_dev"]
    vio["ban_train/dev"] = [len(set(a[0] + a[1]) & set(b[0] + b[1])),
                             len(set(strings(train_alt)) & set(strings(dev_alt)) -
                                 {r["banned"] for r in train_alt})]
    # Include actual distilled targets. Standalone dev answers such as "Friday" and
    # "12" are common labels, so use the sealed 14b split rule for dev inputs.
    en_exam = read(EN / "cold_input/longmemeval.json")
    en_gold = read(EN / "private/longmemeval_gold.json")
    block = english_signature([x["question"] for x in en_exam] + [x["answer"] for x in en_gold]
                              + [t for x in en_exam for s in x["sessions_user"] for t in s["turns"]])
    signatures = {}
    for flag in ("en", "dev_en"):
        signatures[flag] = english_signature(
            s for x in pool[flag]
            for s in (*x["turns"], *(x[k] for k in ("question", "target") if k in x))
        )
        vio[f"{flag}/LME"] = [len(a & b) for a, b in zip(signatures[flag], block, strict=True)]
    # Previously audited split definitions are anchored by the 15 and 14b manifests.
    check(not any(sum(v) for v in vio.values()), f"split leakage {vio}")
    cn_sub_counts = {k: {sub: len(rows) for sub, rows in bins.items()}
                     for k, bins in pool["cn"].items()}
    counts = {k: sum(bins.values()) for k, bins in cn_sub_counts.items()}
    check(counts.keys() == CN_ALLOC.keys() and all(bins and all(bins.values()) for bins in cn_sub_counts.values()),
          "CN allocation")
    check(cn_sub_counts["patch_ban"].keys() == {"replace", "temporary", "avoid", "scoped", "merge",
                                               "ban_avoid_v61"}, "patch/ban strata")
    check(len(pool["router_train"]) == 15850 and len(pool["router_dev"]) == 504, "router size")
    check(len(pool["en"]) == 4050 and len(pool["dev_en"]) == 120, "EN size")
    check(counts["ban_alt_4b"] == 600 and len(dev_alt) == 24, "ban/alt size")
    cn_rows = [row for bins in pool["cn"].values() for rows in bins.values() for row in rows]
    notes = [s for old, _, target in cn_rows for s in (old, target)]
    check(all(len(turns) == 1 for _, turns, _ in cn_rows), "non-streaming example")
    notes += [x[k] for rows in pool["dev_cn"].values() for x in rows for k in ("old", "target") if k in x]
    en_notes = [x["target"] for x in pool["en"]]
    max_cn = max(len(s.encode()) for s in notes)
    max_en = max(len(s.encode()) + 13 for s in en_notes)
    check(max_cn <= 80 and max_en <= 240 and not any(key in s for s in notes for key in BIYONG_KEYS),
          "gold note budget and polarity")
    return dict(checks=vio, violations=0, overflow=0, cn_max_bytes=max_cn, en_max_bytes=max_en,
                cn_counts=counts, cn_sub_counts=cn_sub_counts,
                cn_dev={k: len(v) for k, v in pool["dev_cn"].items()},
                router=[len(pool["router_train"]), len(pool["router_dev"])],
                en=[len(pool["en"]), len(pool["dev_en"])])


def prepare(root, smoke):
    locks = assets()
    public, labels, oracle = materials(smoke)
    pool = training_material()
    report = preparation_report(pool)
    p = configuration() | {
        "experiment": "4B-60", "scripts": scripts(), "assets": locks, "smoke": smoke,
        "split": report, "counts": {k: len(v) for k, v in public.items()},
        "hot": [6, 3, 3, 4] if smoke else [24, 12, 12, 16],
        "control_history_recovered": sum(x.get("restored_source_history", False) for x in labels.values()),
    }
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir()
    (root / "cold_input").mkdir()
    (root / "private").mkdir()
    for file, data in (("protocol.json", p), (PUB, public), (ORACLE, oracle),
                       ("private/labels.json", labels), ("private/train_dev.json", pool)):
        save(root / file, data)
    print("PREPARED", p["counts"], "split", report, flush=True)



def router_core(q):
    text = BLOCK.sub("", q.strip())
    text = OPTIONS.sub("", re.sub(r"(?m)^[ \t]*" + Q_LABEL, "", text))
    end = max(text.rfind("？"), text.rfind("?")) + 1
    return (text[:end] + TAIL.sub("", text[end:])).strip() or q.strip()


def router_input(x, challenge=False):
    text = router_core(x["text"]) if x["read"] and not challenge else x["text"]
    label = "\n查询：" if x["read"] else "\n写入："
    return "已有槽位：" + json.dumps(x["keys"], ensure_ascii=False, separators=(",", ":")) + label + text


def normalized(text, keys, reading):
    text = text.strip()
    if (text[:1], text[-1:]) in (("【", "】"), ("[", "]")):
        text = text[1:-1].strip()
    if reading:
        return text if text == AMB or text in keys else MISS
    return "=" if text in ("", MISS, AMB, "=") else text


def cn_input(old, turn):
    return f"旧：{old}\n新：{turn}"


def en_input(tk, turns):
    return D.limit(tk, "\n".join(f"Turn {i + 1}: {t}" for i, t in enumerate(turns)), 2048)


def en_read(q, date, history):
    return f"History:\n{history}\nQuestion date: {date}\nQuestion: {q}"


def ready():
    model, tok = D.gpu()
    stops = model.generation_config.eos_token_id
    check(tok.encode("=", add_special_tokens=False) == [28], "incorrect '=' token")
    return model, tok, {stops} if isinstance(stops, int) else set(stops)


def generate(model, tok, requests, batch=32, keep=False, shrink=True, force_keep=None):
    """Greedy cached decoding with exact left-pad positions and per-row early exit."""
    torch = D.torch
    unique = list(dict.fromkeys(requests))
    tokens = {key: D.render(tok, *key[:2]) for key in unique}
    unique.sort(key=lambda k: (k[2], -len(tokens[k])))
    out = {}
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    todo = 0
    with torch.inference_mode():
        while todo < len(unique):
            first = unique[todo]
            n, cap = len(tokens[first]), first[2]
            width = min(batch, max(1, 10000 // n))
            keys = [k for k in unique[todo:todo + width] if k[2] == cap]
            todo += len(keys)
            lengths = [len(tokens[k]) for k in keys]
            mask = torch.tensor([[0] * (n-a) + [1]*a for a in lengths], device="cuda")
            ids = torch.tensor([[tok.pad_token_id]*(n-a) + tokens[k] for k, a in zip(keys, lengths)],
                               device="cuda")
            pos = (mask.cumsum(-1)-1).masked_fill(mask == 0, 1)
            cache, active = None, list(range(len(keys)))
            seqs, finished = [[] for _ in keys], set()
            for step in range(cap):
                result = model(input_ids=ids, attention_mask=mask, position_ids=pos,
                               past_key_values=cache, use_cache=True, logits_to_keep=1)
                next_ids = result.logits[:, -1].argmax(-1)
                ids_list = next_ids.tolist()
                alive = []
                for j, (index, token) in enumerate(zip(active, ids_list, strict=True)):
                    if index not in finished:
                        if not step and force_keep is not None and keys[index] == force_keep:
                            token = 28
                        seqs[index].append(token)
                        if token in stops or (keep and not step and token == 28):
                            finished.add(index)
                        else:
                            alive.append(j)
                if len(finished) == len(keys) or step + 1 == cap:
                    break
                cache = result.past_key_values
                if shrink and len(alive) < len(active):
                    select = torch.tensor(alive, device="cuda")
                    cache.batch_select_indices(select)
                    mask = mask.index_select(0, select)
                    next_ids = next_ids.index_select(0, select)
                    active = [active[j] for j in alive]
                pos = mask.sum(-1, keepdim=True)
                ids = next_ids[:, None]
                mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=1)
            for key, seq in zip(keys, seqs, strict=True):
                out[key] = {"text": tok.decode(seq, skip_special_tokens=True).strip(), "ids": seq}
    return [out[key] for key in requests]


def trim_cn(old, y, stops):
    ids, raw = y["ids"], y["text"]
    noop = ids[:1] == [28]
    hit = len(ids) == 48 and ids[-1] not in stops
    clean = D.one_line(raw)
    parts = clean.split(";")
    if hit:
        parts.pop()
    while parts:
        tail = parts[-1].strip()
        if tail and not tail.endswith((":", "：", "�")) and all(
            tail.count(a) == tail.count(b) for a, b in ("()", "[]")
        ):
            break
        parts.pop()
    while parts and len(";".join(parts).strip().encode()) > 80:
        parts.pop()
    # A monolithic over-budget note cannot lose its trailing field by clause.
    # Keep the existing slot rather than persisting an incomplete field.
    text = old if noop else ";".join(parts).strip() or old
    return text, bool(not noop and text != clean), noop, hit


def rollout(model, tok, stops, p, streams, initials=None, batch=40):
    notes = list(initials) if initials is not None else [NONE] * len(streams)
    trace = []
    for step in range(max(map(len, streams), default=0)):
        active = [i for i, s in enumerate(streams) if step < len(s)]
        requests = [(p["cn_system"], cn_input(notes[i], streams[i][step]), 48) for i in active]
        result = generate(model, tok, requests, batch, keep=True)
        for idx, y in zip(active, result, strict=True):
            notes[idx], clipped, noop, cap_hit = trim_cn(notes[idx], y, stops)
            trace.append(dict(unit=idx, step=step, text=notes[idx], raw=y["text"],
                              ids=y["ids"], clipped=clipped, noop=noop, cap_hit=cap_hit))
    return notes, trace


def decode_probe(model, tok, p, samples, stops):
    requests = [(p["cn_system"], cn_input(x[0], x[1][0]), 48) for x in samples]
    fast = generate(model, tok, requests, keep=True)
    slow = generate(model, tok, requests, keep=True, shrink=False)
    # Also exercise cache-row removal when a newly initialized writer predicts no noops.
    forced = requests[0]
    a = generate(model, tok, requests, keep=True, force_keep=forced)
    b = generate(model, tok, requests, keep=True, shrink=False, force_keep=forced)
    check(a[0]["ids"] == [28] and trim_cn(samples[0][0], a[0], stops)[0] == samples[0][0],
          "one-token keep")
    check(fast == slow and a == b, "greedy shrinking changes outputs")
    return 1.0


def adapter_tensors(model):
    return {k: v for k, v in model.named_parameters() if k.endswith((".A", ".B"))}


def snapshot(params):
    return {k: v.detach().to("cpu", copy=True).contiguous() for k, v in params.items()}


def tensor_digest(tensors):
    digest = hashlib.sha256()
    for key, tensor in sorted(tensors.items()):
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def frozen(params):
    """Retain exact version counters and fixed weight samples for each original tensor."""
    torch = D.torch
    digest = hashlib.sha256()
    picks = []
    for name, param in params:
        check(not param.requires_grad and param.grad is None, name + " unfrozen")
        flat = param.detach().view(-1)
        n = min(64, flat.numel())
        # Integer arithmetic keeps the last sample in range for embedding tensors.
        indices = torch.arange(n, device=flat.device) * (flat.numel()-1) // max(1, n-1)
        picks.append(flat.index_select(0, indices).view(torch.int16))
        digest.update(f"{name}|{tuple(param.shape)}|{param.dtype}|{param._version}\n".encode())
    digest.update(torch.cat(picks).cpu().numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def mounted(model, root, role):
    from safetensors.torch import load_file
    torch = D.torch
    handles = D.attach(model, RANKS[role][0])
    owned = adapter_tensors(model)
    weights = load_file(str(root / ADAPTER[role]))
    check(owned.keys() == weights.keys(), "adapter keys")
    with torch.no_grad():
        for k, param in owned.items():
            check(param.shape == weights[k].shape and weights[k].dtype == torch.float32, k)
            param.copy_(weights[k])
    model.eval()
    try:
        yield
    finally:
        for parent, name, original in handles:
            setattr(parent, name, original)


@contextmanager
def unmounted(handles):
    saved = [(parent, name, getattr(parent, name)) for parent, name, _ in handles]
    for parent, name, base in handles:
        setattr(parent, name, base)
    try:
        yield
    finally:
        for parent, name, adapter in saved:
            setattr(parent, name, adapter)


def model_targets(tok, request, target):
    prefix = D.render(tok, *request[:2])
    # Supervise the assistant turn terminator, matching the 1.7B right-padded SFT.
    return prefix, tok.encode(target, add_special_tokens=False) + [tok.convert_tokens_to_ids("<|im_end|>")]


def teacher(model, tok, examples, full=False):
    torch = D.torch
    width = max(len(p) + len(a) for p, a in examples)
    start = min(len(p) for p, _ in examples) - 1
    ids, attention, labels = [], [], []
    for p, a in examples:
        padding = width - len(p) - len(a)
        ids.append(p + a + [tok.pad_token_id] * padding)
        attention.append([1] * (len(p)+len(a)) + [0] * padding)
        labels.append([-100]*len(p) + a + [-100]*padding)
    device = "cuda"
    ids = torch.tensor(ids, device=device)
    mask = torch.tensor(attention, device=device)
    target = torch.tensor(labels, device=device)[:, start+1:]
    pos = torch.arange(width, device=device)[None, :].expand(len(ids), -1)
    y = model(input_ids=ids, attention_mask=mask, position_ids=pos,
              use_cache=False, logits_to_keep=0 if full else width-start)
    logits = y.logits[:, start:-1] if full else y.logits[:, :-1]
    check(logits.shape[:2] == target.shape, "right-pad target alignment")
    loss = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), target, reduction="none")
    return loss.sum(-1) / (target != -100).sum(-1)


def grouped(rows, key):
    bins = defaultdict(list)
    for row in rows:
        bins[key(row)].append(row)
    return bins


def kind_router(x):
    return "intro" if x["kind"] in ("intro_meta_dev", "intro_meta_skip") else "base"


def validation_data(pool, role, smoke):
    if role == "router":
        dev = pool["router_dev"]
        if smoke:
            by_kind = grouped(dev, lambda x: x["kind"])
            dev = [r for v in by_kind.values() for r in v[:1]]
        return dev
    cn, en = pool["dev_cn"], pool["dev_en"]
    if smoke:
        cn = {k: v[:2] for k, v in cn.items()}
        en = [r for v in grouped(en, lambda x: x["kind"]).values() for r in v[:1]]
    return {"cn": cn, "en": en}


def validated_loss(rows):
    return sum(rows) / len(rows)


def validate_router(records, outputs):
    hits = [int(x["gold"] == y["text"]) for x, y in zip(records, outputs, strict=True)]
    scores = {k: validated_loss(v) for k, v in grouped_by_hits(records, hits, kind_router).items()}
    check(scores.keys() == {"intro", "base"}, "router dev buckets")
    return {"macro": validated_loss(list(scores.values())), "total": validated_loss(hits), "breakdown": scores}


def grouped_by_hits(records, hits, key):
    out = defaultdict(list)
    for row, value in zip(records, hits, strict=True):
        out[key(row)].append(value)
    return out


def en_lexical(text, answer):
    a, b = D.words(text), D.words(answer)
    return dict(contain=int(bool(b) and " " + " ".join(b) + " " in " " + " ".join(a) + " "),
                token_f1=D.f1(a, b))


def validate_writer(dev, evidence):
    scores = {}
    for kind, xs in dev["cn"].items():
        hits = []
        for x, y in zip(xs, evidence["cn"][kind], strict=True):
            note, pred = y["note"], y["response"]
            if kind == "chatter_keep":
                hit = int(y["noop"] and note == x["old"])
            elif kind == "kdconv_dev":
                a = D.norm(x["gold"])
                hit = int(bool(a) and a in D.norm(pred))
            else:
                em = D.em(pred, x["gold"])
                if kind == "d1_ban_dev":
                    hit = em * int("禁用:" + x["target"].split("禁用:")[-1] in note)
                elif kind == "ban_alt_dev":
                    hit = em * int("禁用:" + x["banned"] in note and "可用:" + x["gold"] in note)
                elif kind == "overflow_latest":
                    hit = em * int(x["gold"] in note and len(note.split(";")) >= min(len(x["target"].split(";")), 4))
                else:
                    hit = (int(note == x["target"]) + em) / 2
            hits.append(hit)
        scores[kind] = validated_loss(hits)
    # Exact grouping and refusal scoring from the sealed 14b dev_score.
    groups = defaultdict(list)
    refuse = D.refuse_pattern()
    for x, y in zip(dev["en"], evidence["en"], strict=True):
        pred = y["response"]
        if x["kind"] == "chatter_generic":
            groups["generic_refusal_acc"].append(int(bool(refuse.search(pred))))
        else:
            grp = "msc_f1" if x["kind"] == "msc_dev" else "synth_factual_f1"
            groups[grp].append(validated_loss(list(en_lexical(pred, x["answer"]).values())))
    check(len(groups) == 3, "English dev coverage")
    en = {k: validated_loss(v) for k, v in groups.items()}
    cn_macro = validated_loss(list(scores.values()))
    en_dev = validated_loss(list(en.values()))
    return dict(cn=scores, en=en, cn_macro=cn_macro, en_dev=en_dev, select=(cn_macro+en_dev)/2)


def dev_predictions(model, tok, stops, p, role, dev, handles):
    if role == "router":
        return generate(model, tok, [(p["router_system"], router_input(x, challenge=True), 6) for x in dev])
    evidence, en = {}, dev["en"]
    for kind, rows in dev["cn"].items():
        notes, trace = rollout(model, tok, stops, p, [x["turns"] for x in rows], [x["old"] for x in rows])
        final = {x["unit"]: x for x in trace}
        evidence[kind] = [dict(note=n, noop=final[i]["noop"]) for i, n in enumerate(notes)]
    written = generate(model, tok, [(p["en_system"], en_input(tok, x["turns"]), 72) for x in en], 16)
    en_notes = ["[2024/01/01] " + D.teleclip(y["text"]) for y in written]
    with unmounted(handles):
        for kind, rows in dev["cn"].items():
            if kind == "chatter_keep":
                for y in evidence[kind]:
                    y["response"] = None
                continue
            req = [(D.SYS, D.evidence(x["question"], evidence[kind][i]["note"]), 12)
                   for i, x in enumerate(rows)]
            for y, result in zip(evidence[kind], generate(model, tok, req), strict=True):
                y["response"] = result["text"]
        req = [(p["v2"], en_read(x["question"], "2024/01/01", note), 64)
               for x, note in zip(en, en_notes, strict=True)]
        answers = generate(model, tok, req, 16)
    return {"cn": evidence,
            "en": [dict(note=n, response=y["text"]) for n, y in zip(en_notes, answers, strict=True)]}


def learning_rate(step, steps, warmup):
    if step <= warmup:
        return 1e-4 * step / warmup
    phase = (step-warmup) / (steps-warmup)
    return 1e-5 + 0.5 * (1e-4-1e-5) * (1+math.cos(math.pi*phase))


def chunked(xs, size):
    for offset in range(0, len(xs), size):
        yield xs[offset:offset+size]


def shuffled_epochs(n, rng):
    while True:
        order = list(range(n))
        rng.shuffle(order)
        yield from order


def train(root, p, role):
    from safetensors.torch import save_file
    pool = read(root / "private/train_dev.json")
    dev = validation_data(pool, role, p["smoke"])
    cfg = p["hyperparameters"][role]
    steps = 4 if p["smoke"] else cfg["steps"]
    warmup = min(cfg["warmup"], steps//2)
    eval_every = steps if p["smoke"] else cfg["eval_every"]
    rng = random.Random(SEED + (1 if role == "router" else 2))
    model, tok, stops = ready()
    torch = D.torch
    torch.manual_seed(SEED + (1 if role == "router" else 2))
    base = list(model.named_parameters())
    before = frozen(base)
    if role == "router":
        router_rows = pool["router_train"]
        router_stream = shuffled_epochs(len(router_rows), rng)
        def router_example(x):
            return model_targets(tok, (p["router_system"], router_input(x, challenge=True)), x["gold"])
        probes = [router_example(x) for x in router_rows[:2]]
    else:
        cn_bins, en_bins = pool["cn"], grouped(pool["en"], lambda x: x["kind"])
        cn_counts = Counter()
        cn_sub_counts = {k: Counter({sub: 0 for sub in bins}) for k, bins in cn_bins.items()}
        cn_keys = {k: sorted(bins) for k, bins in cn_bins.items()}
        order = [k for k, n in p["en_weights"].items() for _ in range(n)]
        rng.shuffle(order)
        def cn_example(x):
            return model_targets(tok, (p["cn_system"], cn_input(x[0], x[1][0])), x[2])
        def en_example(x):
            return model_targets(tok, (p["en_system"], en_input(tok, x["turns"])), x["target"])
        probes = [cn_example(x) for x in cn_bins["ban_alt_4b"]["all"][:2]]
    sample = torch.tensor([probes[0][0]], device="cuda")
    with torch.no_grad():
        raw = model(sample, use_cache=False, logits_to_keep=1).logits
    handles = D.attach(model, cfg["rank"])
    params = adapter_tensors(model)
    owned = list(params.values())
    check(len(handles) == 252 and sum(v.numel() for v in owned) == RANKS[role][1]
          and {id(v) for v in owned} == {id(v) for v in model.parameters() if v.requires_grad},
          "LoRA topology / trainable mask")
    model.eval()
    with torch.no_grad():
        zero_diff = (raw - model(sample, use_cache=False, logits_to_keep=1).logits).abs().max().item()
        ce = (teacher(model, tok, probes) - teacher(model, tok, probes, full=True)).abs().max().item()
    check(zero_diff == 0 and ce <= 0.01, f"training invariants {zero_diff=} {ce=}")
    optimizer = torch.optim.AdamW(owned, lr=1e-4, weight_decay=0.05, foreach=False)
    trace, curve, dev_rows = [], [], []
    selected = best = None
    probe_rows = None
    if role == "writer":
        probe_rows = [next(row for row in cn_bins["real_chatter_keep"]["all"] if row[-1] == "="),
                      cn_bins["ban_alt_4b"]["all"][0]]
    for step in range(1, steps+1):
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        rate = learning_rate(step, steps, warmup)
        optimizer.param_groups[0]["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        if role == "router":
            indices = [next(router_stream) for _ in range(cfg["effective"])]
            example_batches = [("router", [router_example(router_rows[i]) for i in indices])]
            sampling = dict(router_indices=indices)
        else:
            a, chosen = [], {}
            for bucket, count in p["cn_alloc"].items():
                keys = cn_keys[bucket]
                chosen[bucket] = []
                for _ in range(count):
                    sub = keys[cn_counts[bucket] % len(keys)]
                    cn_counts[bucket] += 1
                    cn_sub_counts[bucket][sub] += 1
                    chosen[bucket].append(sub)
                    a.append(cn_example(rng.choice(cn_bins[bucket][sub])))
            rng.shuffle(a)
            choices = [order[((step-1)*4+i) % len(order)] for i in range(4)]
            b = [en_example(rng.choice(en_bins[k])) for k in choices]
            example_batches = [("cn", a), ("en", b)]
            sampling = dict(cn_sub_bins=chosen, en_buckets=choices)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        lengths, loss = defaultdict(list), 0.0
        for language, examples in example_batches:
            for micro in chunked(examples, cfg["micro"]):
                lengths[language].append(max(len(q)+len(a) for q, a in micro))
                part = teacher(model, tok, micro).sum()/cfg["effective"]
                part.backward()
                loss += part.detach().item()
        torch.nn.utils.clip_grad_norm_(owned, 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        trace.append(dict(step=step, lr=rate, loss=loss, seconds=time.perf_counter()-started,
                          **sampling,
                          peak_alloc_gib=torch.cuda.max_memory_allocated()/2**30,
                          peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30, lengths=dict(lengths)))
        model.gradient_checkpointing_disable()
        model.disable_input_require_grads()
        if step % eval_every != 0 and step != steps:
            continue
        model.eval()
        with torch.no_grad():
            evidence = dev_predictions(model, tok, stops, p, role, dev, handles)
        stats = validate_router(dev, evidence) if role == "router" else validate_writer(dev, evidence)
        value = (stats["macro"], stats["total"]) if role == "router" else (stats["select"],)
        weights = snapshot(params)
        curve.append(dict(step=step, **stats, weight_digest=tensor_digest(weights)))
        dev_rows.append(evidence)
        if best is None or value > best:
            selected, best, best_step = weights, value, step
        print(role, step, "loss", round(loss, 5), "dev", value, "best", best_step, flush=True)
    check(before == frozen(base), "base parameter drift")
    save_file(selected, str(root / ADAPTER[role]))
    fast = None
    if role == "writer":
        with torch.no_grad():
            for name, param in params.items():
                param.copy_(selected[name])
        fast = decode_probe(model.eval(), tok, p, probe_rows, stops)
    check(before == frozen(base), "base changed while saving")
    if role == "router":
        sample_counts = dict(router_counts=Counter(router_rows[i]["kind"]
                             for row in trace for i in row["router_indices"]))
    else:
        sample_counts = dict(cn_counts=cn_counts, cn_sub_counts=cn_sub_counts)
    save(root / (role + "_dev.json"), dev_rows)
    save(root / (role + "_summary.json"), dict(
        trace=trace, curve=curve, best_step=best_step, adapter_sha=sha(root/ADAPTER[role]),
        base_before=before, base_after=frozen(base), rank=cfg["rank"], params=RANKS[role][1],
        no_lora_diff=zero_diff, teacher_loss_diff=ce, fast_decode=fast, **sample_counts,
    ))

def ask_routes(model, tok, p, records):
    inputs = [router_input(x) for x in records]
    req = [(p["router_system"], x, 6) for x in inputs]
    return [
        dict(y, key=normalized(y["text"], x["keys"], x["read"]), routing_input=prompt)
        for x, y, prompt in zip(records, generate(model, tok, req, 48), inputs, strict=True)
    ]


def route_streams(model, tok, p, streams):
    directories = {x["id"]: {} for x in streams}
    history = {x["id"]: [] for x in streams}
    for step in range(max(len(x["turns"]) for x in streams)):
        active = [x for x in streams if step < len(x["turns"])]
        rows = [dict(text=x["turns"][step], keys=list(directories[x["id"]]), read=False) for x in active]
        for x, y in zip(active, ask_routes(model, tok, p, rows), strict=True):
            key = y["key"]
            if key != "=":
                directories[x["id"]].setdefault(key, []).append(step)
            history[x["id"]].append(y)
    return directories, history


def chronological_routes(model, tok, p, data):
    streams = data["episodes"] + data["loop"]
    dirs, turns = route_streams(model, tok, p, streams)
    open_routes = ask_routes(model, tok, p, data["router"])
    keys = [*data["legacy"], *data["loop"]]
    requests = [dict(keys=list(dirs[x.get("stream", x["id"])]), text=x["q"], read=True) for x in keys]
    reads = {x["id"]: y for x, y in zip(keys, ask_routes(model, tok, p, requests), strict=True)}
    return dirs, turns, reads, {x["case_id"]: y for x, y in zip(data["router"], open_routes, strict=True)}


def resolve_writeback(model, tok, p, loops, dirs, reads):
    """Replay sealed own replies through the three 15 paths. No 1.7B note seed is used."""
    plans = {}
    for x in loops:
        source = {k: list(v) for k, v in dirs[x["id"]].items()}
        plans[x["id"]] = {"initial_key": reads[x["id"]]["key"], "post_keys": source,
                          "post_route": [], "followup": None}
    for i in range(max((len(x["reply_turns"] or []) for x in loops), default=0)):
        active, req = [], []
        for x in loops:
            if i >= len(x["reply_turns"] or []) or x["path"] == "P3_in_slot":
                continue
            plan = plans[x["id"]]
            active.append(x)
            req.append(dict(keys=list(plan["post_keys"]), text=x["reply_turns"][i],
                            read=x["path"] == "P1_ambiguity"))
        for x, result in zip(active, ask_routes(model, tok, p, req), strict=True):
            plan = plans[x["id"]]
            plan["post_route"].append(result)
            if x["path"] == "P2_absent_slot" and result["key"] != "=":
                plan["post_keys"].setdefault(result["key"], [])
    reread = [x for x in loops if x["path"] == "P2_absent_slot"]
    req = [dict(keys=list(plans[x["id"]]["post_keys"]), text=x["q"], read=True) for x in reread]
    for x, result in zip(reread, ask_routes(model, tok, p, req), strict=True):
        plans[x["id"]]["followup"] = result
    for x in loops:
        plan = plans[x["id"]]
        if x["path"] == "P3_in_slot" and x["reply_turns"] is not None:
            slots = plan["post_keys"]
            initial = plan["initial_key"]
            target = initial if initial in slots else DEFAULT if DEFAULT in slots or not slots else next(iter(slots))
            slots.setdefault(target, [])
            plan["write_key"] = target
    return plans


def unit_plan(data, oracle, routes):
    """Resolve answer slots to immutable canonical streams plus sequential reply suffixes."""
    units, dedup = [], {}
    initial_refs = {"legacy": {}, "cn": {}, "loop": {}}
    stages = {}
    def register(turns):
        signature = tuple(turns)
        if not signature:
            return None
        if signature not in dedup:
            dedup[signature] = len(units)
            units.append(list(signature))
        return dedup[signature]
    for ep in data["episodes"]:
        code, turns = ep["id"], ep["turns"]
        ld = {k: register([turns[i] for i in positions]) for k, positions in routes["dirs"][code].items()}
        od = [register([turns[i] for i in positions]) for positions in oracle[code]["streams"]]
        for key, index in oracle[code]["queries"].items():
            learned = routes["reads"][key]["key"]
            initial_refs["legacy"][key] = {"routed": ld.get(learned), "oracle": None if index is None else od[index]}
    for x in data["cn"]:
        initial_refs["cn"][x["id"]] = register(x["turns"])
    for x in data["loop"]:
        key = x["id"]
        dirs = {k: register([x["turns"][i] for i in pos])
                for k, pos in routes["dirs"][key].items()}
        plan = routes["post"][key]
        initial_refs["loop"][key] = {"pre": dirs.get(plan["initial_key"])}
        if x["reply_turns"] is None:
            continue
        tails = defaultdict(list)
        if x["path"] == "P1_ambiguity":
            # Asking which existing identity was meant resolves a pointer without writing a preference.
            target = plan["post_route"][-1]["key"] if plan["post_route"] else MISS
        elif x["path"] == "P2_absent_slot":
            target = plan["followup"]["key"]
            for reply, r in zip(x["reply_turns"], plan["post_route"], strict=True):
                if r["key"] != "=":
                    tails[r["key"]].append(reply)
        else:
            target = plan["write_key"]
            tails[target].extend(x["reply_turns"])
        initial_refs["loop"][key]["post"] = dirs.get(target)
        stages[key] = {"target": target, "pending": []}
        # Materialize all written slots, including a wrong newly created slot.
        for slot, turns in tails.items():
            stages[key]["pending"].append(dict(slot=slot, base=dirs.get(slot), turns=turns))
    return units, initial_refs, stages


def notes_payload(data, refs, plan, initial, updates, english):
    def note(index):
        if index is None:
            return None
        value = initial[index]
        return value if value not in ("", NONE) else None
    out = {"legacy": [], "cn": [], "loop": [], "en": []}
    for x in data["legacy"]:
        key = x["id"]
        out["legacy"].append({k: x[k] for k in ("id", "bank", "q")} |
                             {k: note(v) for k, v in refs["legacy"][key].items()})
    for x in data["cn"]:
        out["cn"].append({k: x[k] for k in ("id", "bank", "q")} |
                         {"note": note(refs["cn"][x["id"]])})
    for x in data["loop"]:
        key = x["id"]
        r = refs["loop"][key]
        row = {k: x[k] for k in ("id", "bank", "q")} | {"pre": note(r["pre"])}
        if "post" in r:
            row["post"] = note(r["post"])
            final = updates.get((key, plan[key]["target"]))
            if final is not None:
                row["post"] = final if final != NONE else None
        out["loop"].append(row)
    for x in data["en"]:
        out["en"].append({k: x[k] for k in ("id", "q", "date")} | {"notes": english[x["id"]]})
    return out


def update_plan(plan):
    refs, units = {}, []
    seen = {}
    for key, stage in plan.items():
        for r in stage["pending"]:
            sig = r["base"], tuple(r["turns"])
            if sig not in seen:
                seen[sig] = len(units)
                units.append(r)
            refs[key, r["slot"]] = seen[sig]
    return refs, units


def note_stats(rows, *, english=False, elapsed):
    sizes = [len(x["text"].encode()) for x in rows]
    n = len(rows)
    return dict(
        n=n, seconds=elapsed, skip_rate=sum(x.get("noop", False) for x in rows)/n if n else 0,
        ms_per_turn=elapsed*1000/n if n else 0, clip_rate=sum(x["clipped"] for x in rows)/n if n else 0,
        avg_bytes=sum(sizes)/n if n else 0, max_bytes=max(sizes, default=0),
        overflow_count=sum(s > (240 if english else 80) for s in sizes),
        general_qa_rate=sum("general q&a" in x["text"].lower() for x in rows)/n if n else 0,
        forbidden_biyong_count=sum(any(key in x["text"] for key in BIYONG_KEYS) for x in rows),
        raw_biyong_count=sum(any(key in x["raw"] for key in BIYONG_KEYS) for x in rows),
    )


def write(root, p):
    data, oracle = read(root/PUB), read(root/ORACLE)
    model, tok, stops = ready()
    started = time.perf_counter()
    with mounted(model, root, "router"):
        dirs, turns, reads, open_rows = chronological_routes(model, tok, p, data)
        post = resolve_writeback(model, tok, p, data["loop"], dirs, reads)
    routes = dict(dirs=dirs, turns=turns, reads=reads, router=open_rows, post=post)
    route_seconds = time.perf_counter()-started
    units, refs, plan = unit_plan(data, oracle, routes)
    wb_refs, wb_units = update_plan(plan)
    with mounted(model, root, "writer"):
        started = time.perf_counter()
        initial, raw_cn = rollout(model, tok, stops, p, units)
        cn_stats = note_stats(raw_cn, elapsed=time.perf_counter()-started)
        started = time.perf_counter()
        wb, wb_trace = rollout(model, tok, stops, p, [r["turns"] for r in wb_units],
                               [initial[r["base"]] if r["base"] is not None else NONE for r in wb_units])
        post_stats = note_stats(wb_trace, elapsed=time.perf_counter()-started)
        updates = {key: wb[index] for key, index in wb_refs.items()}
        started = time.perf_counter()
        sessions = [s for x in data["en"] for s in x["sessions"]]
        req = [(p["en_system"], en_input(tok, s["turns"]), 72) for s in sessions]
        raw_en = generate(model, tok, req, 16)
        en_trace = [
            dict(text=f"[{s['date']}] " + D.teleclip(y["text"]), raw=y["text"],
                 clipped=len(D.one_line(y["text"]).encode()) > 227, ids=y["ids"])
            for s, y in zip(sessions, raw_en, strict=True)
        ]
        en_stats = note_stats(en_trace, english=True, elapsed=time.perf_counter()-started)
    cursor, english = 0, {}
    for x in data["en"]:
        n = len(x["sessions"])
        english[x["id"]] = [row["text"] for row in en_trace[cursor:cursor+n]]
        cursor += n
    stats = {"cn": cn_stats, "post": post_stats, "en": en_stats}
    check(all(x["overflow_count"] == 0 for x in stats.values()), "writer budget")
    save(root / ROUTES, routes)
    save(root / NOTES, notes_payload(data, refs, plan, initial, updates, english))
    save(root / "write_summary.json", dict(
        stats=stats, route_seconds=route_seconds, unique_streams=len(units), unique_updates=len(wb_units),
        cn_trace=raw_cn, post_trace=wb_trace, en_trace=en_trace,
    ))
    print("WRITE", {k: x["n"] for k, x in stats.items()}, "routes", len(reads), "overflow 0",
          "biyong (stored/raw)",
          {k: (x["forbidden_biyong_count"], x["raw_biyong_count"]) for k, x in stats.items()}, flush=True)


def cn_jobs(notes):
    jobs = {}
    for zone in ("legacy", "cn", "loop"):
        for x in notes[zone]:
            key, q = x["id"], x["q"]
            cap = 32 if zone == "cn" else 12
            if zone == "legacy":
                views = dict(zip(MAIN, (x["routed"], x["oracle"]), strict=True))
            elif zone == "cn":
                views = {OPEN: x["note"]}
            else:
                views = {PRE: x["pre"], PROBE: x["pre"]}
                if "post" in x:
                    views[POST] = x["post"]
            for method, note in views.items():
                jobs[key, method] = (D.SYS + (D.ABSTAIN if method == PROBE else ""), D.evidence(q, note), cap)
    return jobs


def en_jobs(notes, p):
    jobs = {}
    for x in notes["en"]:
        content = en_read(x["q"], x["date"], "\n".join(x["notes"]))
        for name, syskey, cap in zip(EN_NATIVE, ("s14", "v2"), (48, 80), strict=True):
            jobs[x["id"], name] = (p[syskey], content, cap)
    return jobs


def hot_keys(notes, p):
    keys = []
    for (zone, tag), n in zip((("legacy", MAIN[0]), ("cn", OPEN), ("loop", POST), ("en", EN_NATIVE[0])),
                              p["hot"], strict=True):
        rows = [x for x in notes[zone] if zone != "loop" or "post" in x]
        bins = defaultdict(list)
        for i, row in enumerate(rows):
            k = row["bank"] if zone != "en" else i*n//len(rows)
            bins[k].append(row["id"])
        order = [v[i] for i in range(max(map(len, bins.values()))) for v in bins.values() if i < len(v)]
        keys.extend((k, tag) for k in order[:n])
    check(len(keys) == sum(p["hot"]), "hot reference coverage")
    return keys


def infer(root, p, lang):
    notes = read(root / NOTES)
    jobs = {}
    if lang != "en":
        jobs.update(cn_jobs(notes))
    if lang != "cn":
        jobs.update(en_jobs(notes, p))
    keys = [k for k in hot_keys(notes, p) if k in jobs]
    model, tok, _ = ready()
    one = list(dict.fromkeys(jobs[k] for k in keys))
    cache = dict(zip(one, D.generate(model, tok, one, 1), strict=True))
    hot = [dict(id=k, method=t, **cache[jobs[k,t]]) for k, t in keys]
    if lang == "cold":
        save(root / "cold.json", hot)
        return
    todo = list(dict.fromkeys(j for j in jobs.values() if j not in cache))
    cache.update(zip(todo, D.generate(model, tok, todo, 24), strict=True))
    out = defaultdict(dict)
    for (k, t), req in jobs.items():
        out[k][t] = cache[req]
    save(root / (lang + ".json"), out)
    save(root / ("hot_cn.json" if lang == "cn" else "hot_ref.json"),
         hot if lang == "cn" else read(root / "hot_cn.json") + hot)
    print(lang, "jobs", len(jobs), "distinct", len(cache), "bs1", len(hot), flush=True)


def judge_requests(notes, labels, pred, p):
    jobs = {k: {} for k in ("v2_parity", "factual_parity", "abs_clean")}
    for x in notes["en"]:
        key = x["id"]
        g = labels[key]
        for name in EN_NATIVE:
            s = pred[key][name]["text"]
            if g["ab"]:
                user = f"Question: {x['q']}\nProposed response: {s}\nDoes the proposed response abstain without guessing?\nVerdict:"
                jobs["abs_clean"][key, name] = (J.JUDGE_SYS_ABS_CLEAN, user, 6)
            else:
                fields = f"\nQuestion: {x['q']}\nQuestion date: {x['date']}\nReference: {g['answer']}\nProposed response: {s}\nVerdict:"
                if g["kind"] == "single-session-preference":
                    v = "Non-abstention: require helpful personalized advice meeting the reference preference. Generic suggestions alone fail."
                    f = "Does the response offer relevant, personalized advice consistent with the reference preferences? Generic advice alone fails."
                else:
                    v = "Non-abstention: require all essential reference facts, no contradiction. Accept equivalent quantities, dates and paraphrases."
                    f = "Does it include all essential reference facts without contradiction? Allow paraphrases, equivalent dates and quantities."
                jobs["v2_parity"][key, name] = (p["judge_v2"], v + fields, 6)
                jobs["factual_parity"][key, name] = (D.JUDGE_SYS_FACTUAL, f + fields, 8)
    return jobs


def prompt_digest(req):
    return hashlib.sha256((req[0] + "\n" + req[1]).encode()).hexdigest()


def judge(root, p):
    model, tok, _ = ready()
    jobs = judge_requests(read(root/NOTES), read(root/"private/labels.json"), read(root/"en.json"), p)
    result, invalid = {}, []
    for bucket, items in jobs.items():
        by_id = defaultdict(dict)
        predictions = D.generate(model, tok, list(items.values()), 32)
        for ((key, method), req), y in zip(items.items(), predictions, strict=True):
            verdict = J.parse_verdict(y["text"])
            if verdict is None:
                invalid.append([bucket, key, method, y["text"]])
            by_id[key][method] = dict(text=y["text"], ids=y["ids"], verdict=verdict, prompt_sha=prompt_digest(req))
        result[bucket] = dict(by_id)
    count = sum(map(len, jobs.values()))
    check(count == (42 if p["smoke"] else 1940), "judge coverage")
    save(root/"judgments.json", dict(tracks=result, invalid=len(invalid), bad_samples=invalid[:10], total=count))
    print("JUDGE", count, "invalid", len(invalid), flush=True)

def cases(root):
    data = read(root/PUB)
    labels = read(root/"private/labels.json")
    pred = read(root/"cn.json") | read(root/"en.json")
    route = read(root/ROUTES)
    grades = read(root/"judgments.json")["tracks"]
    base59 = {r["id"]: r for r in read(ROUND59/"case_scores.json")}
    parity = {r["id"]: r for r in read(PARITY/"case_scores.json")}
    old = read(CN/"case_scores.json")
    reject = D.refuse_pattern()
    result = []
    for zone in ("legacy", "router", "cn", "loop", "en"):
        for x in data[zone]:
            key = x["case_id"] if zone == "router" else x["id"]
            g = labels[key]
            ans = g["answer"]
            vs, entropy = {}, {}
            groups = ["ALL", x["bank"]] if zone != "en" else parity[key]["groups"]
            cluster = [x.get("bank", "en"), g.get("pair", key)]
            if zone == "router":
                y = route["router"][key]
                vs = {
                    "4B_native_router": dict(raw=int(y["text"] == ans), normalized=int(y["key"] == ans)),
                    "17_router_v31": dict(raw=old["router"][g["i"]]["metrics"]["v31_raw"],
                                          normalized=old["router"][g["i"]]["metrics"]["v31_norm"]),
                }
            elif zone == "en":
                ref = parity[key]
                check(ref["qid"] == g["qid"] and ref["ab"] == g["ab"], "English qid mismatch")
                tracks = {}
                for track_name, reference in ref["tracks"].items():
                    native_grade = grades[track_name].get(key)
                    if native_grade is None:
                        check(not reference, "English track mismatch")
                        continue
                    values = dict(reference)
                    for t, y in pred[key].items():
                        refused = int(bool(reject.search(y["text"])))
                        raw = int(native_grade[t]["verdict"] == "YES")
                        values[t] = dict(raw_judge=raw, clean_judge=raw if g["ab"] or not refused else 0,
                                         refusal_rate=refused, **en_lexical(y["text"], ans))
                    tracks[track_name] = values
                entropy = {t: y["h_note"] for t, y in pred[key].items()}
                result.append(dict(zone=zone, id=key, groups=groups, cluster=cluster, values=tracks,
                                   entropy=entropy, kind=g["kind"]))
                continue
            else:
                reference = base59[key]
                check(reference["zone"] == zone and reference["cluster"] == cluster, "59 row alignment")
                vs.update(reference["values"])
                entropy.update(reference["entropy"])
                entropy.update({t: y["h_note"] for t, y in pred[key].items()})
                if zone == "legacy":
                    routed = route["reads"][key]["key"]
                    targets = {tag: routed if tag == MAIN[0] else g["target"] for tag in MAIN}
                    if ans is not None:
                        groups.append("answerable")
                    else:
                        groups.append("routing_only")
                    for tag, y in pred[key].items():
                        vs[tag] = dict(em=D.em(y["text"], ans) if ans is not None
                                       else int(targets[tag] == g["target"]))
                    prior = old["legacy"][g["i"]]
                    vs["4B_native_router"] = dict(raw=int(route["reads"][key]["text"] == g["target"]),
                                                 normalized=int(routed == g["target"]))
                    vs["17_router_v31"] = dict(raw=prior["metrics"]["raw_exact"],
                                               normalized=prior["metrics"]["router_exact"])
                    if g["target"] in (MISS, AMB):
                        groups.append(g["target"])
                    else:
                        groups.append("target_slot")
                elif zone == "cn":
                    actual = D.norm(ans)
                    for tag, y in pred[key].items():
                        s = D.norm(y["text"])
                        vs[tag] = dict(em=int(s == actual), contain=int(bool(actual) and actual in s),
                                       token_f1=D.f1(s, actual))
                else:
                    groups.append("control" if g["control"] else "missing")
                    for tag, y in pred[key].items():
                        vs[tag] = dict(em=D.em(y["text"], ans), abstain=D.em(y["text"], "信息不足"))
                    vs["17_sym"] = dict(em=old["interaction"][g["i"]]["no_wb_sym"])
                    if g["restored_source_history"]:
                        groups.append("M4_replayed_source")
            result.append(dict(zone=zone, id=key, groups=groups, cluster=cluster, values=vs, entropy=entropy))
    return result


def independent_pairs():
    return {
        "legacy": [
            *[(a, b) for a in MAIN for b in (D.X, D.ORACLE, D.FULL, "17_note", "17_sym")],
            (MAIN[0], MAIN[1]), ("4B_native_router", "17_router_v31"),
        ],
        "router": [("4B_native_router", "17_router_v31")],
        "cn": [(OPEN, b) for b in (D.OPEN, D.ZERO_CN, D.INSTRUCT, "4B_full", "17_note")],
        "loop": [
            *[(PRE, b) for b in (D.OPEN, D.FULL, "17_note", "17_sym")],
            (PROBE, D.PROBE), (PROBE, PRE), (POST, PRE),
            *[(POST, b) for b in (D.POST, D.POST_FULL, "17_post_note", "17_post_sym")],
        ],
        "en": [
            *[(EN_NATIVE[0], b) for b in (
                "4B_x_17b_en240b_s14", "4B_zs_en240b_s14", "4B_full_user_s14",
                "4B_zero_s14", "lme_en_lora_240b_s14", "lme_full_user_s14")],
            *[(EN_NATIVE[1], b) for b in (
                "4B_x_17b_en240b_v2", "4B_zs_en240b_v2", "4B_full_user_v2",
                "4B_zero_v2", "lme_en_lora_240b", "lme_full_user", "lme_zero")],
        ],
    }


def paired(rows, a, b, field):
    np = D.np
    buckets = defaultdict(list)
    for r in rows:
        va, vb = r["values"].get(a, {}), r["values"].get(b, {})
        if field in va and field in vb:
            buckets[tuple(r["cluster"])].append(va[field]-vb[field])
    if not buckets:
        return None
    sums = np.array([sum(x) for x in buckets.values()], dtype=float)
    counts = np.array([len(x) for x in buckets.values()])
    n = len(sums)
    delta = float(sums.sum()/counts.sum())
    if np.all(sums/counts == sums[0]/counts[0]):
        ci = [delta, delta]
    else:
        rng = np.random.default_rng(SEED)
        parts = []
        for _ in range(40):
            idx = rng.integers(n, size=(250, n))
            parts.append(sums[idx].sum(axis=1)/counts[idx].sum(axis=1))
        ci = np.quantile(np.concatenate(parts), [.025,.975]).tolist()
    return dict(delta=delta, ci95=ci, n=int(counts.sum()), clusters=n)


def groups_summary(rows, pairs):
    by_group = defaultdict(list)
    for r in rows:
        for g in r["groups"]:
            by_group[g].append(r)
    result = {}
    for key, group in by_group.items():
        all_vals, h = defaultdict(lambda: defaultdict(list)), defaultdict(list)
        for row in group:
            for name, stats in row["values"].items():
                for metric, value in stats.items():
                    all_vals[name][metric].append(value)
            for name, value in row["entropy"].items():
                h[name].append(value)
        means = {k: dict(n=len(next(iter(vals.values()))),
                         **{m: validated_loss(a) for m, a in vals.items()}) for k, vals in all_vals.items()}
        ci = {}
        for a, b in pairs:
            for m in all_vals.get(a, {}).keys() & all_vals.get(b, {}).keys():
                comp = paired(group, a, b, m)
                if comp is not None:
                    ci[f"{a} - {b}/{m}"] = comp
        result[key] = dict(n=len(group), methods=means, paired=ci,
                           h_q10_median_q90={k: D.np.quantile(v,[.1,.5,.9]).tolist() for k,v in h.items()})
    return result


def route_metrics(root):
    data, routes = read(root/PUB), read(root/ROUTES)
    gold = read(root/"private/labels.json")
    banks = defaultdict(dict)
    label_by_stream = {x["stream"]: gold[x["id"]] for x in data["legacy"]}
    for zone in ("episodes", "loop"):
        for x in data[zone]:
            bank = x["bank"]
            k = x["id"]
            g = label_by_stream[k] if zone == "episodes" else gold[k]
            observed = routes["turns"][k]
            target = g["writes"]
            hits = [int(y["key"] == t) for y, t in zip(observed, target, strict=True)]
            d = banks[bank].setdefault(zone, {"correct": 0, "n": 0, "slots": 0, "streams": 0})
            d["correct"] += sum(hits)
            d["n"] += len(hits)
            d["slots"] += len(routes["dirs"][k])
            d["streams"] += 1
    for bank in banks.values():
        for d in bank.values():
            d["accuracy"] = d["correct"]/d["n"] if d["n"] else None
    ambiguity = [routes["reads"][x["id"]] for x in data["loop"] if x["path"] == "P1_ambiguity"]
    return dict(banks=dict(banks), s2b_raw={k: v for k, v in Counter(r["text"] for r in ambiguity).items()})


def summary(root, rows):
    pairs = independent_pairs()
    out = {z: groups_summary([x for x in rows if x["zone"] == z], v)
           for z, v in pairs.items() if z != "en"}
    english = [x for x in rows if x["zone"] == "en"]
    out["en"] = {
        track: groups_summary([r | {"values": r["values"][track]} for r in english if track in r["values"]], pairs["en"])
        for track in ("v2_parity", "factual_parity", "abs_clean")
    }
    loop = [r for r in rows if r["zone"] == "loop"]
    out["loop"]["entropy_auc"] = {
        f"{pos} vs {neg}/{tag}": D.auc(*[[r["entropy"][tag] for r in loop if g in r["groups"]] for g in (pos, neg)])
        for pos, neg in ((D.D1, D.D2), (D.D1, "control"), ("missing", "control"))
        for tag in (PRE, PROBE, D.PROBE)
    }
    out["loop"]["probe_detection"] = {
        t: dict(TAR=out["loop"]["missing"]["methods"][t]["abstain"],
                FAR=out["loop"]["control"]["methods"][t]["abstain"],
                control_accuracy=out["loop"]["control"]["methods"][t]["em"])
        for t in (PROBE, D.PROBE)
    }
    legacy = [r for r in rows if r["zone"] == "legacy"]
    route = read(root/ROUTES)
    label = read(root/"private/labels.json")
    out["routing"] = route_metrics(root)
    out["routing"]["detection"] = {
        target: {
            "positive_n": sum(label[r["id"]]["target"] == target for r in legacy),
            "other_n": sum(label[r["id"]]["target"] != target for r in legacy),
            "TP": sum(label[r["id"]]["target"] == target and route["reads"][r["id"]]["text"] == target for r in legacy),
            "FP": sum(label[r["id"]]["target"] != target and route["reads"][r["id"]]["text"] == target for r in legacy),
        } for target in (MISS, AMB)
    }
    for r in out["routing"]["detection"].values():
        r["TAR"] = r["TP"]/r["positive_n"] if r["positive_n"] else None
        r["FAR"] = r["FP"]/r["other_n"] if r["other_n"] else None
    return out


def score(root, p):
    hot, cold = read(root/"hot_ref.json"), read(root/"cold.json")
    check(hot == cold and len(hot) == sum(p["hot"]), "hot/cold disagreement")
    judges = read(root/"judgments.json")
    check(judges["invalid"] == 0, "invalid English verdicts")
    rows = cases(root)
    result = summary(root, rows)
    save(root/"case_scores.json", rows)
    save(root/"result.json", dict(results=result, hot_cold=len(hot), max_abs_h_note_diff=0.0,
                                 judge_count=judges["total"], invalid=0, draws=p["draws"]))
    print("SCORE", len(rows), "hot/cold", len(hot), "invalid 0", flush=True)


def guard(root, phase):
    """Reuse the 59 audit-hook boundary, extended to all pinned upstream runs."""
    allowed = set(READ_FILES[phase]) | {"protocol.json"}
    phase_files = {f"{x}.manifest.json" for x in PHASES}
    forbidden_roots = (UP/"runs", *PINS.keys())
    def hook(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if "private" in (p.casefold() for p in path.parts) or any(path.is_relative_to(d) for d in forbidden_roots):
            raise PermissionError("blocked private or sealed upstream path")
        if path.is_relative_to(root):
            f = path.relative_to(root).as_posix()
            writing = args[2] & (os.O_RDWR | os.O_WRONLY)
            if (writing and f not in {*FILES[phase], f"{phase}.manifest.json"}) or (
                not writing and f not in allowed | phase_files
            ):
                raise PermissionError("blocked unlisted path")
    sys.addaudithook(hook)
    tested = [root/"private/labels.json", root/"hot_ref.json", CN/"case_scores.json",
              EN/"cold_input/longmemeval.json", ROUND59/"case_scores.json", PARITY/"case_scores.json"]
    for path in tested:
        try:
            path.open("rb").close()
        except PermissionError:
            continue
        raise ValueError(f"blind boundary did not block {path}")
    return allowed, len(tested)


def chain(root, phases, allowed=None):
    previous, known, pids = {}, set(), []
    for phase in phases:
        name = f"{phase}.manifest.json"
        record = read(root/name)
        check(record["phase"] == phase and record["previous"] == previous and record["pid"] not in pids
              and set(record["files"]) == set(FILES[phase]), f"{phase} manifest")
        check(record["blind_checks"] == (6 if phase in BLIND else 0), "boundary evidence")
        for f, digest in record["files"].items():
            if allowed is None or f in allowed:
                check(sha(root/f) == digest, f)
        previous[phase] = sha(root/name)
        known.update([name, *record["files"]])
        pids.append(record["pid"])
    check(D.inventory(root) == known, "unsealed files: " + str(D.inventory(root)^known))
    return previous, pids


def stage(root, smoke, phase):
    start = time.perf_counter()
    if phase == "prepare":
        check(not root.exists(), "run directory already exists")
        prepare(root, smoke)
        previous, probes = {}, 0
    else:
        allowed, probes = guard(root, phase) if phase in BLIND else (None, 0)
        previous, pids = chain(root, PHASES[:PHASES.index(phase)], allowed)
        check(os.getpid() not in pids, "duplicate PID")
        p = read(root/"protocol.json")
        check(p["smoke"] == smoke and p["scripts"] == scripts() and sha(MODEL/"SHA256SUMS.txt") == D.MODEL_SEAL,
              "runtime seal mismatch")
        if phase.startswith("train_"):
            train(root, p, phase.removeprefix("train_"))
        elif phase in ("eval_cn", "eval_en", "cold_verify"):
            infer(root, p, {"eval_cn": "cn", "eval_en": "en", "cold_verify": "cold"}[phase])
        else:
            {"write": write, "judge_en": judge, "score": score}[phase](root, p)
        if allowed is not None:
            allowed.update(FILES[phase])
    seconds = time.perf_counter()-start
    save(root/f"{phase}.manifest.json", dict(phase=phase, previous=previous, pid=os.getpid(),
         blind_checks=probes, seconds=seconds, files={f: sha(root/f) for f in FILES[phase]}))
    print(phase, "PID", os.getpid(), round(seconds, 2), "s", flush=True)


def arguments(parser):
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--stage-smoke", action="store_true")
    parser.add_argument("--run-name")


def run_root(a):
    check(not a.stage_smoke or a.smoke, "staging is smoke only")
    base = ROOT/".cache/experiments/runs" if a.stage_smoke else RUNS
    name = a.run_name or ("4B-60-smoke" if a.smoke else "4B-60-full")
    root = (base / name).resolve()
    check(root.parent == base and root.name == name and name.startswith("4B-60-"), "invalid run name")
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--phase", choices=(*PHASES, "all"), default="all")
    a = parser.parse_args()
    root = run_root(a)
    if a.phase != "all":
        stage(root, a.smoke, a.phase)
        return
    start = time.perf_counter()
    for phase in PHASES:
        packet = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()),
                  "--phase", phase, "--run-name", root.name, "--smoke" if a.smoke else "--full"]
        if a.stage_smoke:
            packet.append("--stage-smoke")
        subprocess.run(packet, check=True)
    print("TOTAL", time.perf_counter()-start, flush=True)


if __name__ == "__main__":
    main()
