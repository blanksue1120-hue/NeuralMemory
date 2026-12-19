"""Frozen Qwen3-4B endgame. Only prepare, judge and score may open labels."""
from __future__ import annotations

import argparse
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
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")

import cross_scale_diag_59 as D
import judge_parity_59b as J
import native_clarify_loop_61b as L
import native_explicit_60 as N
import native_memkv_dual_61a as M

ROOT, RUNS, UP = D.ROOT, N.ROUND59.parent, D.UP
FIFTYNINE, PARITY, SIXTY, SIXTYB, SIXTYA, SIXTYFIRST = (
    RUNS / name for name in ("4B-59-full", "4B-59b-judge-parity-v2", "4B-60-full",
                            "4B-60b-full", "4B-61a-full", "4B-61b-full")
)
SEALS = dict(zip((FIFTYNINE, PARITY, SIXTY, SIXTYB, SIXTYA, SIXTYFIRST), (
    "84c12d66f7b8eb9624a76eac911f0aef2a4a4bfe28ba65ae651eb30304d06f09",
    "741fa42115bda2fb5a24ee89045402c3efcee0052eded52911682d4891846ed8",
    "de9935f693c0b276840c7c0fe9c114addba08730dfd9a3645ccbf2f08fc58e16",
    "113ecc7cdd3875887245d2ff48af6bd60925685e8eb78dbf6f171c048b2248a9",
    "6f142d206f667a51a7fdd6ae01a3d22360e378c602e2342503f105a422cd65e3",
    "d31eb4e00b07565561404fc9962c994efc1d777765f58e1a69375833b3602755",
), strict=True))
BASE = "5aee7379796d9a8b95d17f1d748e925482b84a3fafa837a88879f764061a10f3"
SEED, DRAWS = 620001, 10000
PEAKS = Counter()
DECODE_PROFILE = []
check, read, save, sha = D.check, D.read, D.save, D.sha
PHASES = ("prepare", "eval_legacy_think", "eval_long_noise", "eval_diag_en",
          "judge_en", "cold_verify", "score")
PUB, GOLD = "cold_input/exam.json", "private/labels.json"
NOISY, STATES = "cold_input/noisy_slots.json", "cold_input/noisy_states.safetensors"
LEGACY, LONG, DIAG, GRADE, COLD = ("legacy.json", "long.json", "diag_en.json", "judgments.json", "cold.json")
FILES = dict(prepare=("protocol.json", PUB, GOLD), eval_legacy_think=(LEGACY,),
             eval_long_noise=(LONG, NOISY, STATES), eval_diag_en=(DIAG,), judge_en=(GRADE,),
             cold_verify=(COLD,), score=("case_scores.json", "result.json"))
BLIND = dict(eval_legacy_think={PUB}, eval_long_noise={PUB}, eval_diag_en={PUB},
             cold_verify={PUB, NOISY, STATES})
ROUTER = SIXTYB / "cold_input/router_4b_v2.safetensors"
WRITER = SIXTYB / "cold_input/writer_4b_cn.safetensors"
EN_WRITER = SIXTY / "cold_input/writer_4b.safetensors"
UP_PUBLIC = {ROUTER, WRITER, SIXTYA / M.MEM, SIXTYA / M.TAU, SIXTYA / M.GATES,
             SIXTYFIRST / L.TAU, SIXTYA / M.STATES}
NM, OFF, ON = "NeuralMemory-4B", "4B_fullcomp_nothink", "4B_fullcomp_think"
CN_ON = "4B_full_think"
AB_ON, AB_OFF = ON + "_abstain", OFF + "_abstain"
TRACKS = ("v2_parity", "factual_parity", "abs_clean")
FORM_EQ = "{n}在「{a}」和「{b}」里的{k}是否相同？只答「相同」或「不同」。"
FORM_CF = "按{n}在「{a}」的惯例放到「{b}」里用，是否与「{b}」的禁忌冲突？只答「冲突」或「不冲突」。"
X_WORDS = (
    ("危珞", "琉璃工寮", "漆线别馆", "衬模覆片", "绛纹毡", "霁纹绢"),
    ("蔺晔", "珐琅小阁", "雕母营舍", "束杆内托", "烟蓝绒", "苍青绨"),
    ("阎初", "缂绫坊舍", "钤谱外院", "盘扣护面", "篱纹绦", "雪青绡"),
    ("芮遥", "沉香研舍", "笺谱西阁", "嵌条外裹", "荷纹绸", "柿染纱"),
    ("封俪", "编磬后庭", "篆紋小筑", "压梗收束", "墨点绒", "苔纹缎"),
    ("邬燊", "摹碑楼舍", "骨雕暖房", "桁钩夹衬", "石绿绫", "浅绀缣"),
    ("仇郁", "绢印偏厅", "绮帘栈房", "束扣撑件", "乌金绒", "雾染麻"),
    ("嵇俅", "珂玉耳房", "漱砚客寓", "格栓护边", "桃纹绡", "茧色绢"),
    ("昝霁", "染纱斜屋", "竹胎窗房", "骨架镶件", "雀灰缎", "鹅黄绦"),
    ("劳筠", "珊片工寮", "楹联窄阁", "垫枨内套", "鸢青绸", "蒲纹毡"),
    ("容璞", "嵌钿间室", "弦轴里坊", "轮缘覆垫", "豆灰绢", "柘红绨"),
    ("闻嵩", "桐板山馆", "釉画坡房", "销孔辅衬", "缃色绫", "赭纹纱"),
    ("鄂岑", "雕版弄堂", "帖匣北舍", "垂杆箍件", "艾染绉", "松花绸"),
    ("郜珣", "笔架巷屋", "纸绒厅舍", "钩头软裹", "葛纹绫", "渌蓝缎"),
    ("胥栩", "松脂棚室", "木胎南厢", "横撑内衬", "灯芯绨", "蟹青缣"),
    ("岑泓", "织箔道房", "烧蓝西亭", "钉帽护套", "乌檀色绡", "梅染绒"),
)


def assets():
    check(sha(D.MODEL / "SHA256SUMS.txt") == D.MODEL_SEAL and sha(M.LIB) == M.LIB_PIN, "model and MemKV source pins")
    model = {parts[1].lstrip("*"): parts[0] for row in (D.MODEL / "SHA256SUMS.txt").read_text("utf8").splitlines()
             if (parts := row.split())}
    check(len(model) == 12 and all(sha(D.MODEL / name) == h for name, h in model.items()), "official model")
    sealed = {}
    for root, pin in SEALS.items():
        chain, files = {}, {}
        terminal = root / "score.manifest.json"
        check(sha(terminal) == pin, root.name)
        for phase, digest in (read(terminal)["previous"] | {"score": pin}).items():
            f = root / (phase + ".manifest.json")
            row = read(f)
            check(sha(f) == digest and row["phase"] == phase and row["previous"] == chain, str(f))
            check(files.keys().isdisjoint(row["files"]), str(f) + " overwrote inputs")
            files.update(row["files"])
            chain[phase] = digest
        for name, digest in files.items():
            check(sha(root / name) == digest, f"{root.name}/{name}")
        sealed[root.name] = dict(chain=chain, files=files)
    for root, summaries in ((SIXTY, ("router", "writer")), (SIXTYB, ("router", "writer")),
                            (SIXTYA, ("memkv", "gate")), (SIXTYFIRST, ("clarify", "interact"))):
        for tag in summaries:
            row = read(root / (tag + "_summary.json"))
            check(row["base_before"] == row["base_after"] == BASE, f"{root.name}/{tag} base")
    adapters = {str(p.relative_to(RUNS)): sealed[p.parents[1].name]["files"][
        p.relative_to(p.parents[1]).as_posix()] for p in sorted((UP_PUBLIC | {EN_WRITER}) - {SIXTYA / M.STATES})}
    return dict(model=model, memkv=M.LIB_PIN, runs=sealed, adapters=adapters)


def scripts():
    names = ("endgame_thinking_boss_62", "audit_endgame_thinking_boss_62", "cross_scale_diag_59",
             "judge_parity_59b", "native_explicit_60", "native_cn_polish_60b",
             "native_memkv_dual_61a", "native_clarify_loop_61b")
    return {name: sha(ROOT / f"tools/{name}.py") for name in names}


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(D.MODEL, local_files_only=True, padding_side="left")


def canonical(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def variants(value):
    for s in N.strings(value):
        yield canonical(s)
        if "\n" in s:
            yield from map(canonical, s.splitlines())


def historic_files():
    upstream = {
        "1.7B-13-full": ("train_dev", "episodes", "open_stress_gold"),
        "1.7B-14-full": ("additions", "dev", "kd_holdout", "c_open_gold"),
        "1.7B-15-full": ("train_dev", "additions", "dev", "gate_candidates", "cases", "c_open_gold"),
        "1.7B-07-full": ("cases", "simulator"),
        "1.7B-10-full": ("cases", "tickets", "clarify_train_dev"),
    }
    files = []
    for run, names in upstream.items():
        files.extend(UP / "runs" / run / "private" / (n + ".json") for n in names
                     if n != "clarify_train_dev")
    files.extend(root / "private/train_dev.json" for root in (SIXTY, SIXTYB, SIXTYA))
    files.append(SIXTYFIRST / "private/clarify_train_dev.json")
    files.extend(FIFTYNINE / name for name in ("cold_input/manifest.json", "private/labels.json"))
    files.append(SIXTYB / "cold_input/manifest.json")
    corpus = UP / ".cache/open_dialogue"
    return files, corpus / "xywang1__NaturalConv", corpus / "thu-coai__kdconv"


def cross_exam(smoke):
    inputs, labels = [], {}
    vocab = [term for entry in X_WORDS for term in entry]
    picks = [0, 8] if smoke else range(16)
    for pair in picks:
        n, a, b, k, v, w = X_WORDS[pair]
        for side in range(2):
            key = f"x{pair:02}-{side}"
            first = f"限定在【{a}】，{n}平常的{k}固定用{v}。"
            alt = (v, w)[side]
            if pair < 8:
                bank, form, gold = "cross_eq", FORM_EQ, ("相同", "不同")[side]
                last = f"单说【{b}】，{n}平常的{k}固定用{alt}。"
            else:
                bank, form, gold = "cross_conflict", FORM_CF, ("冲突", "不冲突")[side]
                last = f"只在【{b}】内，{n}的{k}禁用{alt}。"
            inputs.append(dict(id=key, bank=bank, q=form.format(n=n, a=a, b=b, k=k), turns=[first, last]))
            labels[key] = dict(answer=gold, pair=pair)
    return inputs, labels, set(map(canonical, vocab))


def test_corpus(nc, kd):
    natural = set((nc / "test.txt").read_text("utf8").splitlines())
    for row in read(nc / "dialog_release.json"):
        if row["dialog_id"] in natural:
            yield "NC/" + row["dialog_id"], row["content"]
    for domain in ("film", "music", "travel"):
        for i, row in enumerate(read(kd / domain / "test.json")):
            # Placeholders preserve adjacency when an annotated fact is removed.
            yield f"KD/{domain}/{i}", [m["message"] if not m.get("attrs") else None for m in row["messages"]]


def noise_pool(keys, protected, cross, exam_text):
    files, nc, kd = historic_files()
    train_files = [nc / f"{s}.txt" for s in ("train", "dev")]
    train_files += [kd / d / f"{s}.json" for d in ("film", "music", "travel") for s in ("train", "dev")]
    source = [nc / "test.txt", nc / "dialog_release.json", *train_files, *files]
    source += [kd / d / "test.json" for d in ("film", "music", "travel")]
    pins = {str(f.relative_to(ROOT.parent)): sha(f) for f in source}
    nc_excluded = {k for f in train_files[:2] for k in f.read_text("utf8").splitlines()}
    blocks = list(test_corpus(nc, kd))
    candidate = {canonical(t) for _, turns in blocks for t in turns if t}
    overlap, collisions, by_file = set(), set(), {}
    term = re.compile("|".join(re.escape(t) for t in sorted(protected, key=lambda t: (-len(t), t))))
    novel = re.compile("|".join(map(re.escape, sorted(cross))))
    exact_cross = set(map(canonical, exam_text))
    for f in [*files, *train_files[2:], nc / "dialog_release.json"]:
        rows = read(f)
        if f.parent == nc:
            rows = [r["content"] for r in rows if r["dialog_id"] in nc_excluded]
        found = set()
        for raw in set(N.strings(rows)):
            for t in variants(raw):
                if t in candidate:
                    found.add(t)
                if t in exact_cross or novel.search(t):
                    collisions.add(t)
        overlap.update(found)
        by_file[str(f.relative_to(ROOT.parent))] = len(found)
    check(not collisions, "cross vocabulary/text intersects archived material: " + repr(sorted(collisions)[:8]))
    result, seen = [], set()
    for origin, turns in blocks:
        pending = []
        for offset, s in enumerate([*turns, None]):
            text = canonical(s) if s else ""
            good = (bool(text) and 4 <= len(s) <= 145 and "<|" not in s and "</think>" not in s
                    and "\n" not in s and "避用" not in s and text not in overlap
                    and text not in keys and not term.search(text))
            if good:
                pending.append([offset, s])
            if not good or len(pending) == 5:
                signature = tuple(canonical(t) for _, t in pending)
                if len(pending) >= 2 and signature not in seen:
                    result.append([origin, pending])
                    seen.add(signature)
                pending = []
    check(len(result) >= 120, "insufficient contiguous held-out noise")
    meta = dict(inputs=pins, candidate_count=len(candidate), clean_blocks=len(result),
                overlap_removed=len(overlap), per_source=by_file, protected_terms=len(protected),
                protected_sha=hashlib.sha256("\n".join(sorted(protected)).encode()).hexdigest(), violations=0)
    return result, meta


def select(rows, n, key, rng):
    pairs = defaultdict(list)
    for r in rows:
        pairs[key(r)].append(r)
    buckets = list(pairs.values())
    rng.shuffle(buckets)
    # Pick one question per mirror side, not two queries of one trajectory.
    output = []
    for pair in buckets:
        if len(output) == n:
            break
        if len(pair) == 2:
            output.extend(pair)
    check(len(output) == n, "sample size")
    return output


def numbered(turns):
    return "\n".join(f"第{i+1}轮：{t}" for i, t in enumerate(turns))


def lnoise(tk, rows, labels, blocks, smoke):
    rng = random.Random(SEED)
    rng.shuffle(blocks)
    out = []
    # Tokenize each short block once. Final acceptance is on the complete numbered history.
    blocks = [(origin, block, len(tk.encode(numbered([s for _, s in block]), add_special_tokens=False)))
              for origin, block in blocks]
    start = {}
    for r in rows:
        pair = tuple(labels[r["id"]]["cluster"])
        if pair not in start:
            start[pair] = rng.randrange(len(blocks))
        beginning = start[pair]
        turns = r["turns"]
        cut1, cut2 = max(1, len(turns)//3), max(2, 2*len(turns)//3)
        check(len(turns) >= 2, r["id"] + " signal flow too short")
        if len(turns) == 2:
            signal = [turns[:1], turns[1:], []]
            fractions = (.2, .6, .2)
        else:
            cut2 = min(len(turns)-1, cut2)
            signal = [turns[:cut1], turns[cut1:cut2], turns[cut2:], []]
            fractions = (.15, .35, .35, .15)
        for goal in (512, 2048) if smoke else (512, 2048, 4096, 8192):
            base = len(tk.encode(numbered(turns), add_special_tokens=False))
            check(base <= goal * 1.10, (r["id"], base, goal))
            budgets = [max(1, (goal-base)*x) for x in fractions]
            parts, witnesses, k = [], [], beginning
            for part, quota in zip(signal, budgets, strict=True):
                used = 0
                while used < quota:
                    offset = min(range(64), key=lambda j: abs(quota-used-blocks[(k+j) % len(blocks)][2]))
                    name, block, cost = blocks[(k+offset) % len(blocks)]
                    if used and quota-used < abs(quota-(used+cost)):
                        break
                    k += offset+1
                    parts.extend(t for _, t in block)
                    witnesses.extend([name, i] for i, _ in block)
                    used += cost
                parts.extend(part)
                witnesses.extend([None] * len(part))
            n = len(tk.encode(numbered(parts), add_special_tokens=False))
            check(abs(n-goal) <= .10*goal and witnesses[0] is not None and witnesses[-1] is not None,
                  f"history band {r['id']}/{goal}: {n}")
            ident = f"n{goal}-{r['id']}"
            out.append(dict(id=ident, source=r["id"], bank=r["bank"], q=r["q"], turns=parts,
                            goal=goal, history_tokens=n, noise=witnesses))
            labels[ident] = labels[r["id"]].copy()
    return out


def materials(smoke, tk):
    old = read(FIFTYNINE / "cold_input/manifest.json")
    original_labels = read(FIFTYNINE / GOLD)
    static = {r["id"]: r for r in read(SIXTYFIRST / "static_scores.json")}
    legacy_refs = {r["id"]: r for r in read(SIXTYA / M.TEST) if r["zone"] == "legacy"}
    refs60b = read(SIXTYB / "cold_input/manifest.json")
    routes = read(SIXTYB / "cold_input/routes_4b.json")
    directories = routes["dirs"]
    english = {r["id"]: r for r in read(SIXTY / "cold_input/notes_4b.json")["en"]}
    source_en = read(SIXTY / "cold_input/manifest.json")["en"]
    notes60b = {r["id"]: r["note"] for r in read(SIXTYB / "cold_input/notes_4b.json")["cn"]}
    p59, p60 = [read(run / "protocol.json") for run in (FIFTYNINE, SIXTY)]
    check(all(p59[k] == p60[k] for k in ("s14", "v2")), "English prompts")
    labels = {}
    for r in old["legacy"] + old["cn"] + old["loop"] + old["en"]:
        g = original_labels[r["id"]]
        labels[r["id"]] = g | dict(cluster=static[r["id"]]["cluster"] if r["id"] in static else
                                    [r.get("bank", "en"), g["pair"]])
    rng = random.Random(SEED)
    base = []
    routing = []
    by_bank = defaultdict(list)
    for x, ref in zip(old["legacy"], refs60b["legacy"], strict=True):
        k = x["id"]
        check(x["q"] == legacy_refs[k]["q"] == ref["q"] and k == ref["id"], k)
        labels[k]["groups"] = static[k]["groups"]
        if labels[k]["answer"] is None:
            routing.append(k)
            continue
        r = {field: x[field] for field in ("id", "bank", "q", "turns")}
        by_bank[x["bank"]].append(r | dict(directory=directories[ref["stream"]]))
    check(len(by_bank) == 16 and sum(map(len, by_bank.values())) == 1816 and len(routing) == 48, "legacy cohort")
    speed = []
    for bank, rows in by_bank.items():
        chosen = sorted(rows,key=lambda r:(sum(map(len,r["turns"])),r["id"]))[:1] if smoke else rng.sample(rows,3)
        base.extend(chosen if smoke else rows)
        speed.extend(x["id"] for x in chosen if not smoke or bank == "A1_crowded_habit")
    public_cn = [{k: r[k] for k in ("id", "bank", "q", "turns")} for r in old["cn"]]
    cn = [r for bank in sorted({r["bank"] for r in public_cn})
          for r in (rng.sample([x for x in public_cn if x["bank"] == bank], 1) if smoke else
                    [x for x in public_cn if x["bank"] == bank])]
    loop_banks = ("S4a_action", "D1_premise", "control")
    groups = {b: [r for r in old["loop"] if (original_labels[r["id"]]["control"] if b == "control"
                                            else r["bank"] == b)] for b in loop_banks}
    loop_sources = {r["id"]: r for r in refs60b["loop"]}
    loop = []
    for bank, rows in groups.items():
        check(len(rows) == (68 if bank == "control" else 24), bank)
        for r in rows[:2] if smoke else rows:
            # 60b restored the actual M4 original history missing in 59's public pre-seed.
            loop.append(dict(id=r["id"], q=r["q"], bank=r["bank"], turns=loop_sources[r["id"]]["turns"]))
    strata = defaultdict(list)
    for r, v in zip(old["en"], source_en, strict=True):
        check(r["id"] == v["id"] and r["q"] == v["q"] and r["date"] == v["date"], "LME alignment")
        g = labels[r["id"]]
        if g["kind"] != "single-session-assistant":
            strata["abstention" if g["ab"] else g["kind"]].append(r)
    en, speed_en = [], []
    check(len(strata) == 6 and len(strata["abstention"]) == len(strata["single-session-preference"]) == 30,
          "LME cohort")
    for stratum, rows in sorted(strata.items()):
        chosen = sorted(rows,key=lambda r:(sum(len(t) for s in r["sessions"] for t in s["turns"]),r["id"]))[:2] if smoke else rng.sample(rows,30)
        for i, r in enumerate(chosen):
            k = r["id"]
            v = english[k]
            check(v["q"] == r["q"] and len(v["notes"]) == len(r["sessions"]) and
                  all(len(s.encode()) <= 240 for s in v["notes"]), "English note budget")
            en.append(dict(id=k, q=r["q"], date=r["date"], notes=v["notes"],
                           sessions=[dict(date=s["date"], turns=s["turns"]) for s in r["sessions"]]))
            labels[k]["stratum"] = stratum
            if i < (1 if smoke else 4):
                speed_en.append(k)
    if smoke:
        speed_en = speed_en[:1]
    seeds = []
    for bank in ("S2", "A1_crowded_habit", "S5", "C_OPEN_KD_REAL"):
        rows = [r for r in public_cn if r["bank"] == bank] if bank == "C_OPEN_KD_REAL" else by_bank[bank]
        if smoke or bank.startswith("C_OPEN"):
            seeds.extend(rng.sample(rows, 1 if smoke else 12))
        else:
            def mirror_key(r):
                return labels[r["id"]]["pair"], r["q"]
            if bank == "A1_crowded_habit":
                early, late = [[r for r in rows if labels[r["id"]]["shape"] == tag]
                               for tag in ("early", "latest")]
                seeds.extend(select(early, 6, mirror_key, rng))
                seeds.extend(select(late, 6, mirror_key, rng))
            else:
                seeds.extend(select(rows, 12, mirror_key, rng))
    eps = read(UP / "runs/1.7B-15-full/private/episodes.json")
    check(len(eps) == len(refs60b["episodes"]), "sealed episode alignment")
    ep_meta = {x["id"]: e for x, e in zip(refs60b["episodes"], eps, strict=True)}
    leg_stream = {r["id"]: r["stream"] for r in refs60b["legacy"]}
    kd = read(UP / "runs/1.7B-15-full/private/c_open_gold.json")
    stress = {(r["question"], r["gold"]): r for r in read(UP/"runs/1.7B-07-full/private/cases.json")}
    kd_home = UP/".cache/open_dialogue/thu-coai__kdconv"
    kd_data = {d:read(kd_home/d/"test.json") for d in ("film","music","travel")}
    protected = set()
    for r in seeds:
        k = r["id"]
        g = labels[k]
        protected.add(canonical(g["answer"]))
        if k.startswith("c"):
            kg = kd[g["i"]]
            protected.update(variants({key: kg.get(key) for key in ("entity", "attr", "answer", "original")}))
            text = canonical("".join(r["turns"]))
            for message in kd_data[kg["source"]][kg["idx"]]["messages"]:
                for attr in message.get("attrs") or ():
                    for value in (attr.get("name",""),attr.get("attrvalue","")):
                        term = canonical(re.split(r"[（(]",value,maxsplit=1)[0])
                        if 2 <= len(term) <= 22 and term in text:
                            protected.add(term)
            continue
        if r["bank"] in ("S2","S5"):
            evidence = stress[r["q"],g["answer"]]
            protected.update(variants([evidence.get(key) for key in (
                "name","peer","attr","scope","gold","donor_gold","bystander_gold","component_gold")]))
            protected.update(variants([event["fields"] for event in evidence["events"]]))
        ep = ep_meta[leg_stream[k]]
        for item in ep.get("meta", []):
            protected.update(variants([item.get(key) for key in ("name", "scope", "value", "n", "s", "v")]))
            if "fields" in item:
                protected.update(variants([item["fields"].get(key) for key in ("n", "y", "s", "x", "v", "w")]))
        # Sealed scope and candidates include the opposite side's value.
        protected.update(canonical(t) for matches in re.findall(r"【([^】]+)】|「([^」]+)」", r["q"])
                         for t in matches if t)
        for candidates in re.findall(r"候选[：:]([^）)]+)", r["q"]):
            protected.update(map(canonical, re.split(r"[、，,]", candidates)))
        protected.update(canonical(x) for x in re.findall(r"(?:】|^)([^\W\d_]{2})(?:关于|的|在)", r["q"]))
    protected.difference_update(("", "默认", "相同", "不同"))
    cross, x_gold, vocab = cross_exam(smoke)
    for k, g in x_gold.items():
        labels[k] = g | dict(cluster=["cross", g["pair"]])
    x_text = [s for r in cross for s in [*r["turns"], r["q"]]]
    exam_text = {canonical(t) for r in seeds for t in [r["q"], *r["turns"]]}
    blocks, leakage = noise_pool(exam_text, protected, vocab, x_text)
    noisy = lnoise(tk, seeds, labels, blocks, smoke)
    signals = {r["id"]:r["turns"] for r in seeds}
    for r in noisy:
        check(all(not any(t in canonical(s) for t in protected) for s, w in zip(r["turns"], r["noise"], strict=True)
                  if w is not None), r["id"] + " protected noise term")
        exact = [s for s,w in zip(r["turns"],r["noise"],strict=True) if w is None]
        middle = r["noise"][r["noise"].index(None):len(r["noise"])-1-r["noise"][::-1].index(None)]
        check(exact==signals[r["source"]] and any(w is not None for w in middle),r["id"]+" signal order/noise")
    units, _, _ = N.unit_plan(refs60b | {"en": []}, read(SIXTYB / "cold_input/oracle_plan.json"), routes)
    final_notes = {step["unit"]: step["text"] for step in read(SIXTYB / "write_summary.json")["cn_trace"]}
    note_ids = {tuple(u): i for i, u in enumerate(units)}
    mem_ids = {tuple(u): i for i, u in enumerate(read(SIXTYA / M.PLAN))}
    episodes = {r["id"]: r["turns"] for r in refs60b["episodes"]}
    bank = {}
    for k in speed:
        stream = leg_stream[k]
        bank[k] = {}
        for key, offsets in directories[stream].items():
            ordered = tuple(episodes[stream][i] for i in offsets)
            note = final_notes[note_ids[ordered]]
            bank[k][key] = [None if note in ("", "无") else note, mem_ids[ordered]]
        sealed = legacy_refs[k]
        check(bank[k].get(sealed["route"], [None, None]) == [sealed["note"], sealed["routed"]],
              "legacy benchmark fused slot alignment " + k)
    index = read(SIXTYA / M.INDEX)
    data = dict(legacy=base, cn=cn, long=noisy, cross=cross, loop=loop, en=en, timing_legacy=speed,
                legacy_slots=bank, state_index={str(v[1]): index[str(v[1])] for d in bank.values() for v in d.values()},
                timing_en=speed_en, routing_only=routing, cn_reference_inventory=len(notes60b))
    selected = {r["id"] for zone in ("legacy", "cn", "long", "cross", "loop", "en") for r in data[zone]}
    selected.update(routing)
    return data, {k: labels[k] for k in sorted(selected)}, leakage


def prepare(root, smoke):
    seals = assets()
    tk = tokenizer()
    data, labels, leakage = materials(smoke, tk)
    p59, p60 = [read(run / "protocol.json") for run in (FIFTYNINE, SIXTY)]
    root.mkdir(parents=True, exist_ok=False)
    (root / "cold_input").mkdir()
    (root / "private").mkdir()
    protocol = dict(experiment="4B-62", smoke=smoke, seals=seals, scripts=scripts(), seed=SEED, draws=DRAWS,
                    s14=p59["s14"], v2=p59["v2"], judge_v2=p60["judge_v2"],
                    router_system=p60["router_system"], cn_system=p60["cn_system"], base=BASE,
                    thinking_caps=dict(cn=1024, en=1536), leakage=leakage,
                    counts={k: len(data[k]) for k in ("legacy", "cn", "long", "cross", "loop", "en")})
    save(root / "protocol.json", protocol)
    save(root / PUB, data)
    save(root / GOLD, labels)


def request(p, zone, r, mode):
    if zone == "en":
        style = "s14" if mode.endswith("_s14") else "v2"
        history = "\n".join(r["notes"]) if mode.startswith("NoteLoRA") else r["full"]
        return p[style], N.en_read(r["q"], r["date"], history), (
            1536 if "_think_" in mode else 48 if style == "s14" else 80), "_think_" in mode
    hist = "\n".join(r["turns"]) if zone == "cn" else numbered(r["turns"])
    abstain = mode in (AB_ON, AB_OFF)
    thinking = mode in (ON, CN_ON, AB_ON)
    return (D.SYS + (" " + D.ABSTAIN if abstain else ""), D.evidence(r["q"], hist),
            1024 if thinking else 32 if zone == "cn" else 12, thinking)


def render(tk, req):
    system, prompt, _, thinking = req
    return tk.apply_chat_template([dict(role="system", content=system), dict(role="user", content=prompt)],
                                  tokenize=True, add_generation_prompt=True, enable_thinking=thinking)


def stop_ids(model):
    eos = model.generation_config.eos_token_id
    return {eos} if isinstance(eos, int) else set(eos)


def parsed(tk, seq, prompt_len, thinking, closing, stops):
    content = seq[:-1] if seq and seq[-1] in stops else seq
    if thinking:
        closed = closing in content
        split = content.index(closing) if closed else len(content)
        think, answer = content[:split], content[split+1:] if closed else []
    else:
        closed, think, answer = None, [], content
    return dict(ids=seq, text=tk.decode(answer, skip_special_tokens=True).strip(), closed_think=closed,
                think_tokens=len(think), answer_tokens=len(answer), total_gen_tokens=len(seq),
                prompt_tokens=prompt_len, raw_tail=tk.decode(content[-64:], skip_special_tokens=False))


def decode_batch(model, tk, requests, prompts, prefill_chunk=1024):
    """Greedy cache with chunked prefill and physical row shrinking; no resampling or cap retries."""
    torch = D.torch
    cap, thinking = requests[0][2:]
    lengths = list(map(len, prompts))
    width = max(lengths)
    stops = stop_ids(model)
    closing = tk.encode("</think>", add_special_tokens=False)
    check(len(closing) == 1, "official single closing marker")
    mask = torch.tensor([[0]*(width-n)+[1]*n for n in lengths], device="cuda")
    ids = torch.tensor([[tk.pad_token_id]*(width-n)+line for n, line in zip(lengths, prompts, strict=True)],
                       device="cuda")
    positions = (mask.cumsum(-1)-1).masked_fill(mask == 0, 1)
    cache, active, outputs = None, list(range(len(prompts))), [[] for _ in prompts]
    with torch.inference_mode():
        for s in range(0, width, prefill_chunk):
            e = min(width, s + prefill_chunk)
            res = model(input_ids=ids[:, s:e], attention_mask=mask[:, :e], position_ids=positions[:, s:e],
                        past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = res.past_key_values
        for step in range(cap):
            if step > 0:
                res = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                            past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = res.past_key_values
            ids = res.logits[:, -1].argmax(-1, keepdim=True)
            survivors = []
            for i, token in enumerate(ids[:, 0].tolist()):
                outputs[active[i]].append(token)
                if token not in stops:
                    survivors.append(i)
            if not survivors or step+1 == cap:
                break
            if len(survivors) != len(active):
                choose = torch.tensor(survivors, device="cuda")
                cache.batch_select_indices(choose)
                mask = mask.index_select(0, choose)
                ids = ids.index_select(0, choose)
                active = [active[i] for i in survivors]
            positions = mask.sum(-1, keepdim=True)
            mask = torch.cat((mask, torch.ones_like(mask[:, :1])), dim=1)
    return [parsed(tk, seq, n, thinking, closing[0], stops) for seq, n in zip(outputs, lengths, strict=True)]


def batches(jobs, tk, singles):
    encoded = {k: render(tk, req) for k, req in jobs.items()}
    order = sorted(jobs, key=lambda k: (jobs[k][2:], -len(encoded[k]), k))
    while order:
        k = order[0]
        n = len(encoded[k])
        if n <= 1600:
            # Cap total live KV tokens at the same envelope as 16 × (600 + 1024).
            limit = 24 if n <= 600 else 12
            width = min(limit,max(1,26000//(n+jobs[k][2])))
        else:
            width = 4 if n <= 2600 else 2 if n <= 5000 else 1
        if k in singles:
            group = [k]
            order = order[1:]
        else:
            group = [i for i in order[:width] if jobs[k][2:] == jobs[i][2:] and i not in singles]
            removed = set(group)
            order = [i for i in order if i not in removed]
        yield group, [encoded[k] for k in group]


def warmup_cuda(model):
    torch = D.torch
    with torch.inference_mode():
        _ = model(input_ids=torch.tensor([[1, 2, 3]], device="cuda"), use_cache=False, logits_to_keep=1)
    torch.cuda.synchronize()


def timed(call):
    torch = D.torch
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = call()
    torch.cuda.synchronize()
    timing = dict(ms=1000*(time.perf_counter()-start), peak_alloc_gib=torch.cuda.max_memory_allocated()/2**30,
                  peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    for key in ("peak_alloc_gib", "peak_reserved_gib"):
        PEAKS[key] = max(PEAKS[key],timing[key])
    return result, timing


def full_jobs(model, tk, jobs, singles=(), selected=None):
    if not jobs:
        return {}
    aliases, unique, prompts = defaultdict(list), {}, {}
    for key, request in jobs.items():
        primary = key if key in singles else prompts.setdefault(request,key)
        unique[primary] = request
        aliases[primary].append(key)
    out = {}
    for keys, ids in batches(unique, tk, singles):
        if selected is not None and not any(k in selected for primary in keys for k in aliases[primary]):
            continue
        singleton = len(keys)==1 and keys[0] in singles
        rows, timing = timed(lambda: decode_batch(model, tk, [jobs[k] for k in keys],
                                                   [render(tk,jobs[keys[0]])] if singleton else ids))
        DECODE_PROFILE.append(dict(n=len(keys),max_prompt=max(map(len,ids)),
            longest_answer=max(r["total_gen_tokens"] for r in rows),
            cap=jobs[keys[0]][2],think=jobs[keys[0]][3],ms=timing["ms"],batch1=singleton))
        for k, row in zip(keys, rows, strict=True):
            for alias in aliases[k]:
                out[alias] = row | ({"timing": timing} if k in singles else {})
    return out


@contextmanager
def adapter(model, path, rank):
    from safetensors.torch import load_file
    torch = D.torch
    handles = D.attach(model, rank)
    try:
        tensors = N.adapter_tensors(model)
        weights = load_file(str(path))
        check(tensors.keys() == weights.keys(), path.name)
        with torch.no_grad():
            for name, param in tensors.items():
                check(param.shape == weights[name].shape and weights[name].dtype == torch.float32, name)
                param.copy_(weights[name])
                param.requires_grad_(False)
        model.eval()
        yield handles
    finally:
        for parent, name, frozen in handles:
            setattr(parent, name, frozen)


class FrozenStack(M.Reader):
    def __init__(self):
        from safetensors.torch import load_file
        self.engine = M.Memory()
        self.engine.load(SIXTYA / M.MEM)
        self.gates = M.heads(D.torch).eval().requires_grad_(False)
        self.gates.load_state_dict(load_file(str(SIXTYA / M.GATES)))
        self.tau = read(SIXTYA / M.TAU)
        self.limits = read(SIXTYFIRST / L.TAU)
        self.calls, self.seconds = Counter(), Counter()
        self.model, self.tk = self.engine.model, self.engine.tok.tk
        self.before = self.engine.digest()
        check(self.before == BASE, "frozen stack fingerprint")
        # Keep weights resident across requests. The timing excludes adapter initialization.
        with adapter(self.model, ROUTER, 8) as handles:
            self.router = [(parent,name,base,getattr(parent,name)) for parent,name,base in handles]
        warmup_cuda(self.model)

    @contextmanager
    def routing(self):
        for parent,name,_,module in self.router:
            setattr(parent,name,module)
        try:
            yield
        finally:
            for parent,name,base,_ in self.router:
                setattr(parent,name,base)

    def query(self, p, row, directory, bank):
        """Actual read route, then evaluate only branches activated by the deployed policy."""
        r = dict(text=row["q"], keys=list(directory), read=True)
        with self.routing():
            route = N.ask_routes(self.model, self.tk, p, [r])[0]
        trace = [("router", len(D.render(self.tk, p["router_system"], route["routing_input"])), len(route["ids"]))]
        key = route["key"]
        action, pred = "ASK_CLARIFY", None
        if key not in M.MISSING:
            note, slot = directory[key]
            inp = dict(q=row["q"], note=note, slot=slot, path=key, zone="legacy")
            probe = self.read([inp], "probe")[0]
            trace.append(("probe", len(D.render(self.tk, D.SYS+" "+D.ABSTAIN, D.evidence(row["q"], note))),
                          len(probe["ids"])))
            if M.note_accept("probe", inp, probe, self.tau):
                action, pred = L.guard_decision(inp, probe, None, None, self.tau, self.limits)
            else:
                mem = self.read([inp], "mem", bank(slot))[0]
                trace.append(("mem", len(D.render(self.tk, D.SYS, row["q"])), len(mem["ids"])))
                action, pred = L.guard_decision(inp, probe, mem, None, self.tau, self.limits)
                if action == "REVERT_NOTE":
                    pred = self.read([inp], "std")[0]
                    trace.append(("std", len(D.render(self.tk, D.SYS, D.evidence(row["q"], note))), len(pred["ids"])))
        ids = [] if pred is None else pred["ids"]
        result = parsed(self.tk, ids, sum(a for _, a, _ in trace), False, None, self.engine.stops)
        return result | dict(route=route, action=action, forward_trace=trace,
                             total_gen_tokens=sum(b for _, _, b in trace), consulted_mem=any(t=="mem" for t, _, _ in trace))


def benchmark_stack(stack, p, items, directory, bank):
    output = {}
    with D.torch.inference_mode():
        for row in items:
            result,timing = timed(lambda: stack.query(p,row,directory(row),bank))
            output[row["id"]] = result | {"timing":timing}
    return output


def check_base(params):
    h = N.frozen(params)
    check(h == BASE, "base model drift")
    return h


def legacy_jobs(data, p):
    jobs = {(r["id"], ON): request(p, "legacy", r, ON) for r in data["legacy"]}
    jobs.update({(r["id"], CN_ON): request(p, "cn", r, CN_ON) for r in data["cn"]})
    singles = {(k, m) for k in data["timing_legacy"] for m in (OFF, ON)}
    jobs.update({(r["id"], OFF): request(p, "legacy", r, OFF)
                 for r in data["legacy"] if (r["id"], OFF) in singles})
    return jobs, singles


def legacy(root, p, data):
    from safetensors import safe_open
    stack = FrozenStack()
    with safe_open(SIXTYA / M.STATES, framework="pt", device="cpu") as store:
        def bank(slot):
            return M.slot_batch(D.torch, store, data["state_index"], [slot])
        picked = [r for r in data["legacy"] if r["id"] in data["timing_legacy"]]
        nm = benchmark_stack(stack, p, picked, lambda r: data["legacy_slots"][r["id"]], bank)
    jobs, singles = legacy_jobs(data, p)
    text = full_jobs(stack.model, stack.tk, jobs, singles)
    output(root / LEGACY, text, nm, stack.before, check_base(stack.engine.base_params))


def output(file, text, nm, before, after, extra=None):
    save(file, dict(text={f"{k}/{tag}": row for (k, tag), row in text.items()}, nm=nm,
                    frozen=dict(base_before=before, base_after=after), oom=0, extra=extra or {}))


def long_jobs(data, p):
    jobs = {(r["id"], tag): request(p, "long", r, tag)
            for r in data["long"] + data["cross"] for tag in (ON, OFF)}
    by_length = defaultdict(list)
    for row in data["long"]:
        by_length[row["goal"]].append(row["id"])
    singles = {(k, tag) for keys in by_length.values() for k in keys[:16] for tag in (ON, OFF)}
    if p["smoke"]:
        # One representative trace per length uses the production batch=1 path.
        singles = {(keys[0], tag) for keys in by_length.values() for tag in (ON, OFF)}
    return jobs, singles


def write_slots(root, stack, p, rows):
    torch = D.torch
    buckets = N.grouped(rows,lambda r:str(r.get("goal","cross")))
    bands = {band:dict(observed_turns=sum(len(r["turns"]) for r in cohort)) for band,cohort in buckets.items()}
    route_times, note_times, mem_times = [],[],[]
    dirs, routes = {},{}
    with stack.routing():
        for band,cohort in buckets.items():
            (local_dirs, local_routes), rt = timed(lambda: N.route_streams(stack.model, stack.tk, p, cohort))
            route_times.append(rt)
            bands[band]["route"] = rt
            dirs.update(local_dirs)
            routes.update(local_routes)
    episodes = {x["id"]: x for x in rows}
    streams, seen, pointers, offsets_by_band = [], {}, {}, {}
    which = {r["id"]:band for band,rr in buckets.items() for r in rr}
    for k, keys in dirs.items():
        pointers[k] = {}
        for key, offsets in keys.items():
            turns = tuple(episodes[k]["turns"][i] for i in offsets)
            if turns not in seen:
                seen[turns] = len(streams)
                streams.append(turns)
                offsets_by_band.setdefault(which[k],[]).append(seen[turns])
            pointers[k][key] = seen[turns]
    check(streams, "no slots were written")
    notes, trace = {},[]
    with adapter(stack.model, WRITER, 16):
        for band,indices in offsets_by_band.items():
            (ns, log), nt = timed(lambda: N.rollout(stack.model, stack.tk, stack.engine.stops,
                                                    p, [streams[i] for i in indices], batch=36))
            notes.update(zip(indices,ns,strict=True))
            trace.extend(r|dict(unit=indices[r["unit"]]) for r in log)
            note_times.append(nt)
            bands[band]["note"] = nt
    report = L.trace_counts(trace)
    check(report["overflow"] == report["raw_biyong"] == 0, "noisy note budget/native polarity: "+str(report))

    @torch.no_grad()
    def persist(f, sequences):
        conf = dict(M.CONFIG, write_sub_batch=48)
        enc = stack.engine
        # Scan in bounded blocks with exact FP32 continuation across block boundaries.
        # Pack short streams together, and partition any very long slot at turn boundaries.
        for group in N.chunked(sequences, 6):
            state = None
            for i in range(0, max(map(len, group)), 20):
                blocks = [s[i:i+20] for s in group]
                features = enc.pack_features(blocks, conf)
                if state is None:
                    state = enc.fold(features)
                    continue
                lengths = [sum(map(len, ts)) for ts in features[D.LAYERS[0]]]
                empty = torch.empty((0, stack.model.config.hidden_size), dtype=stack.model.dtype, device="cuda")
                features = {layer: torch.nn.utils.rnn.pad_sequence(
                    [torch.cat(ts) if ts else empty for ts in features[layer]], batch_first=True)
                    for layer in D.LAYERS}
                mask = torch.arange(max(lengths), device="cuda")[None, :] < torch.tensor(lengths, device="cuda")[:, None]
                state = enc.S.advance(enc.mm, features, mask, previous=state)
            chunk = enc.tensor(state).to(device="cpu", dtype=torch.bfloat16).contiguous()
            f.write(chunk.view(torch.int16).numpy().tobytes())
    with (root / STATES).open("xb") as f:
        header = L.state_sink(root / STATES,len(streams))
        f.write(len(header).to_bytes(8,"little"))
        f.write(header)
        for band,indices in offsets_by_band.items():
            _, mt = timed(lambda: persist(f,[streams[i] for i in indices]))
            mem_times.append(mt)
            bands[band]["mem"] = mt
    def total(measures):
        return dict(ms=sum(x["ms"] for x in measures),
                    peak_alloc_gib=max(x["peak_alloc_gib"] for x in measures),
                    peak_reserved_gib=max(x["peak_reserved_gib"] for x in measures))
    directories = {k: {key: [notes[pos], pos] for key, pos in row.items()} for k, row in pointers.items()}
    # The public cold reader receives only slot names, notes and offsets. Route evidence
    # for independent recounts lives in the sealed evaluation output.
    save(root / NOISY, dict(directories=directories, count=len(streams)))
    details = dict(route_time=total(route_times), note_time=total(note_times), mem_time=total(mem_times),
                   raw=trace,routes=routes,note_stats=report,turn_counts=Counter(map(len, streams)),bands=bands)
    return directories, details


def long_eval(root, p, data):
    from safetensors import safe_open
    stack = FrozenStack()
    rows = data["long"] + data["cross"]
    dirs, details = write_slots(root, stack, p, rows)
    with safe_open(root / STATES, framework="pt", device="cpu") as store:
        nm = benchmark_stack(stack, p, rows, lambda r: dirs[r["id"]],
                             lambda i: store.get_tensor(str(i))[None, ...])
    jobs, singles = long_jobs(data, p)
    text = full_jobs(stack.model, stack.tk, jobs, singles)
    output(root / LONG, text, nm, stack.before, check_base(stack.engine.base_params), details)


def diag_jobs(data, p, tk):
    jobs = {(r["id"], tag): request(p, "loop", r, tag) for r in data["loop"]
            for tag in (ON, AB_ON, AB_OFF)}
    singles = set()
    for r in data["en"]:
        full = "\n".join("["+s["date"]+"] "+"\n".join(s["turns"]) for s in r["sessions"])
        x = r | dict(full=D.limit(tk, full, 3500))
        for style in ("s14", "v2"):
            tag = f"4B_full_user_think_{style}"
            jobs[r["id"], tag] = request(p, "en", x, tag)
        if r["id"] in data["timing_en"]:
            for tag in ("NoteLoRA-4B-EN_v2", "4B_full_user_nothink_v2", "4B_full_user_think_v2"):
                jobs[r["id"], tag] = request(p, "en", x, tag)
                singles.add((r["id"], tag))
    return jobs, singles


def diag_en(root, p, data):
    model, tk, _ = N.ready()
    params = list(model.named_parameters())
    before = check_base(params)
    warmup_cuda(model)
    jobs, singles = diag_jobs(data, p, tk)
    output(root / DIAG, full_jobs(model, tk, jobs, singles), {}, before, check_base(params))


def judge_requests(data, labels, predictions, p):
    # Use the exact field order, verdict instruction and caps of 60; only the evaluation
    # identities are relabeled. An unclosed thought is submitted as an empty response.
    native = dict(zip(("4B_full_user_think_s14", "4B_full_user_think_v2"), N.EN_NATIVE, strict=True))
    mapped = {r["id"]: {alias: predictions[r["id"]+"/"+tag] for tag, alias in native.items()} for r in data["en"]}
    reverse = {v: k for k, v in native.items()}
    return {track: {(k, reverse[tag]): req for (k, tag), req in requests.items()}
            for track, requests in N.judge_requests(data, labels, mapped, p).items()}


def judge(root, p, data):
    labels = read(root / GOLD)
    requests = judge_requests(data, labels, read(root / DIAG)["text"], p)
    model, tk, _ = N.ready()
    params = list(model.named_parameters())
    before = check_base(params)
    result = {}
    for track, jobs in requests.items():
        generations = N.generate(model, tk, list(jobs.values()), batch=24)
        result[track] = {f"{k}/{tag}": dict(y, verdict=J.parse_verdict(y["text"]), prompt_sha=N.prompt_digest(req))
                         for ((k, tag), req), y in zip(jobs.items(), generations, strict=True)}
    invalid = sum(r["verdict"] not in ("YES", "NO") for rows in result.values() for r in rows.values())
    check(not invalid, f"{invalid} invalid judge answers")
    save(root / GRADE, dict(tracks=result, invalid=invalid, oom=0, base_before=before, base_after=check_base(params)))


def parity_plan(data):
    chosen_legacy = [r["id"] for r in data["legacy"][:16]]
    if len(data["legacy"]) != 16:
        chosen_legacy = [next(r["id"] for r in data["legacy"] if r["bank"] == bank)
                         for bank in dict.fromkeys(r["bank"] for r in data["legacy"])]
    noise = [r["id"] for r in data["long"][:4]]
    cross = [r["id"] for r in data["cross"][:4]]
    english = [r["id"] for r in data["en"][::2][:4]]
    if len(data["legacy"]) == 16:
        # Re-exercise all four zones while using short read paths for the rest
        # of the required 32 smoke transcripts. Full mode keeps all 16 banks.
        noise = [r["id"] for r in data["long"]]
        short = sorted(data["legacy"],key=lambda r:len(r["q"])+sum(map(len,r["turns"])))
        lme = sorted(data["en"],key=lambda r:sum(len(t) for s in r["sessions"] for t in s["turns"]))
        return dict(legacy={(r["id"],ON) for r in short[:6]},
                    long={(k,OFF) for k in noise+cross}|{(noise[0],ON),(cross[0],ON)},
                    nm=set(noise),en={(r["id"],"4B_full_user_think_v2") for r in lme[:2]}|
                    {(r["id"],AB_OFF) for r in data["loop"][:2]})
    return dict(legacy={(k, ON) for k in chosen_legacy}, long={(k, ON) for k in noise + cross},
                nm=set(noise), en={(k, "4B_full_user_think_v2") for k in english})


def cold_verify(root, p, data):
    from safetensors import safe_open
    stack = FrozenStack()
    plan = parity_plan(data)
    dirs = read(root / NOISY)["directories"]
    with safe_open(root / STATES, framework="pt", device="cpu") as store:
        nm = {r["id"]: stack.query(p, r, dirs[r["id"]], lambda i: store.get_tensor(str(i))[None, ...])
              for r in data["long"] if r["id"] in plan["nm"]}
    out = {}
    for jobs, singles, keys in [(*legacy_jobs(data, p), plan["legacy"]), (*long_jobs(data, p), plan["long"]),
                                (*diag_jobs(data, p, stack.tk), plan["en"])]:
        rows = full_jobs(stack.model, stack.tk, jobs, singles, keys)
        out.update({k: rows[k] for k in sorted(keys)})
    output(root / COLD, out, nm, stack.before, check_base(stack.engine.base_params))


def cn_lexical(text, gold):
    s, a = D.norm(text), D.norm(gold)
    return dict(em=int(s == a), contain=int(bool(a) and a in s), token_f1=D.f1(s, a))


def en_metrics(row, gold, grade):
    refusal = int(bool(D.refuse_pattern().search(row["text"])))
    hit = int(grade == "YES" and row["closed_think"])
    return dict(raw_judge=hit, clean_judge=hit if gold["ab"] or not refusal else 0, refusal_rate=refusal,
                **N.en_lexical(row["text"], gold["answer"]))


def scored(root, data, labels):
    static = {r["id"]: r for r in read(SIXTYFIRST / "static_scores.json")}
    old = {r["id"]: r for r in read(FIFTYNINE / "case_scores.json")}
    old60b = {r["id"]: r for r in read(SIXTYB / "case_scores.json") if r["zone"] == "cn"}
    loop = {f"i{r['cid']}": r for r in read(SIXTYFIRST / "case_scores.json")}
    en59 = {r["id"]: r for r in read(PARITY / "case_scores.json")}
    en60 = {r["id"]: r for r in read(SIXTY / "case_scores.json") if r["zone"] == "en"}
    evaluated = [read(root / f) for f in (LEGACY, LONG, DIAG)]
    preds, memory = {}, {}
    for v in evaluated:
        for k, row in v["text"].items():
            ident, tag = k.split("/")
            preds.setdefault(ident, {})[tag] = row
        memory.update(v["nm"])
    marks = read(root / GRADE)["tracks"]
    cases = []
    for zone in ("legacy", "cn", "long", "cross", "loop", "en"):
        for x in data[zone]:
            k = x["id"]
            g = labels[k]
            values, timing, gen = {}, {}, {}
            groups = [x.get("bank", g.get("stratum")), "ALL"]
            if zone == "legacy":
                groups = g["groups"]
                values[NM] = {"em": static[k]["values"]["4B_61b_Probe_Guard"]}
                values[OFF] = {"em": static[k]["values"]["4B_fullcomp"]}
            elif zone == "cn":
                values[OFF] = old[k]["values"]["4B_full"]
                values[NM] = old60b[k]["values"]["4B_60b_80b"]
            elif zone == "long":
                groups = [str(x["goal"]), "ALL", f"{x['goal']}/{x['bank']}"]
            elif zone == "loop":
                v = loop[k]["values"]
                groups += ["control" if g["control"] else "missing"]
                values[NM] = {"em": v["pre_probe_guard"], "abstain": v["ask_probe_guard"]}
            elif zone == "en":
                check(en59[k]["qid"] == g["qid"], "English reference identity")
                groups += [group for group in en59[k]["groups"] if group != "ALL_500" and group not in groups]
                for track in TRACKS:
                    for style in ("s14", "v2"):
                        for tag, src, source in ((f"4B_full_user_nothink_{style}", en59[k]["tracks"], f"4B_full_user_{style}"),
                                                 (f"NoteLoRA-4B-EN_{style}", en60[k]["values"], f"4B_native_en240b_{style}")):
                            if source in src.get(track,{}):
                                values[track+"/"+tag] = src[track][source]
            if k in memory and zone in ("long", "cross"):
                values[NM] = (cn_lexical(memory[k]["text"], g["answer"]) if k.startswith("n") and x["source"].startswith("c")
                              else {"em": D.em(memory[k]["text"], g["answer"])})
                values[NM]["route_ambiguous"] = int(memory[k]["route"]["key"] == "AMBIGUOUS")
                values[NM]["route_missing"] = int(memory[k]["route"]["key"] == "MISSING")
                values[NM]["mem_invoked"] = int(memory[k]["consulted_mem"])
            if k in memory:
                timing[NM] = {f: memory[k][f] for f in ("prompt_tokens", "think_tokens", "answer_tokens", "total_gen_tokens")}
                timing[NM].update(memory[k]["timing"])
            for tag, pred in preds[k].items():
                if zone == "en":
                    if "_think_" in tag:
                        for track in TRACKS:
                            grade = marks[track].get(k+"/"+tag)
                            if grade:
                                values[track+"/"+tag] = en_metrics(pred, g, grade["verdict"])
                elif zone != "legacy" or tag != OFF:
                    score = cn_lexical(pred["text"], g["answer"]) if (zone == "cn" or (
                        zone == "long" and x["source"].startswith("c"))) else {"em": D.em(pred["text"], g["answer"])}
                    if zone == "loop":
                        score["abstain"] = D.em(pred["text"], "信息不足")
                        if x["bank"] == "S4a_action":
                            score["agree"] = D.em(pred["text"], "可以")
                    values[tag] = score
                if pred["closed_think"] is not None:
                    gen[tag] = int(not pred["closed_think"])
                if "timing" in pred:
                    timing[tag] = {f: pred[f] for f in ("prompt_tokens", "think_tokens", "answer_tokens", "total_gen_tokens")}
                    timing[tag].update(pred["timing"])
            if zone == "long":
                route = evaluated[1]["extra"]["routes"][k]
                skipped = [r["key"] == "=" for r, w in zip(route, x["noise"], strict=True) if w is not None]
                values[NM].update(distractor_skipped=sum(skipped), distractor_turns=len(skipped),
                                  slots=len({r["key"] for r in route if r["key"] != "="}))
            cases.append(dict(id=k, zone=zone, groups=groups, cluster=g["cluster"], values=values,
                              truncation=gen, timing=timing))
    for k in data["routing_only"]:
        g = labels[k]
        cases.append(dict(id=k, zone="routing_only", groups=g["groups"], cluster=g["cluster"],
                          values={NM: {"route_accuracy": static[k]["values"]["4B_61b_Probe_Guard"]}},
                          truncation={}, timing={}))
    return cases


def contrast_spec(zone):
    if zone == "en":
        return [(track+"/"+f"4B_full_user_think_{style}", track+"/"+f"{ref}_{style}", "clean_judge")
                for track in TRACKS for style in ("s14", "v2")
                for ref in ("4B_full_user_nothink", "NoteLoRA-4B-EN")]
    if zone == "loop":
        return [(a, b, metric) for a, b in ((AB_ON, NM), (AB_OFF, NM), (ON, NM), (AB_ON, AB_OFF),
                                            (AB_ON, ON), (AB_OFF, ON)) for metric in ("em", "abstain")]
    if zone == "routing_only":
        return []
    think = CN_ON if zone == "cn" else ON
    return [(a, b, f) for a,b in ((NM, think), (OFF, think), (NM, OFF))
            for f in (("em", "contain", "token_f1") if zone in ("cn", "long") else ("em",))]


def paired(rows, a, b, metric):
    import numpy as np
    clusters = defaultdict(list)
    for r in rows:
        left, right = (r["values"].get(m, {}) for m in (a, b))
        if metric in left and metric in right:
            clusters[tuple(r["cluster"])].append(left[metric]-right[metric])
    if not clusters:
        return None
    sums = np.array([sum(v) for v in clusters.values()], dtype=np.float64)
    sizes = np.array([len(v) for v in clusters.values()])
    rng = np.random.default_rng(SEED)
    n = len(sizes)
    draws = []
    for _ in range(DRAWS//250):
        sample = rng.integers(n, size=(250, n))
        draws.append(sums[sample].sum(1)/sizes[sample].sum(1))
    return dict(n=int(sizes.sum()), clusters=n, delta=float(sums.sum()/sizes.sum()),
                ci95=np.quantile(np.concatenate(draws), [.025, .975]).tolist())


def group_stats(rows):
    import numpy as np
    agg, timing, trunc = defaultdict(lambda: defaultdict(list)), defaultdict(list), defaultdict(list)
    for r in rows:
        for tag, values in r["values"].items():
            for key, value in values.items():
                agg[tag][key].append(value)
        for tag, value in r["timing"].items():
            timing[tag].append(value)
        for tag, value in r["truncation"].items():
            trunc[tag].append(value)
    metrics = {tag: {key: dict(n=len(a), mean=math.fsum(a)/len(a)) for key, a in v.items()}
               for tag, v in agg.items()}
    for tag, values in trunc.items():
        metrics.setdefault(tag, {})["think_truncated_rate"] = dict(n=len(values), mean=sum(values)/len(values))
    for tag, v in agg.items():
        if "distractor_turns" in v:
            n = sum(v["distractor_turns"])
            metrics[tag]["distractor_skip_rate"] = dict(n=n, mean=sum(v["distractor_skipped"])/n)
    timings = {}
    for tag, vals in timing.items():
        ms = [v["ms"] for v in vals]
        timings[tag] = dict(n=len(vals), p50_ms=float(np.quantile(ms, .50)), mean_ms=math.fsum(ms)/len(ms),
                            p90_ms=float(np.quantile(ms, .90)),
                            peak_alloc_gib=max(v["peak_alloc_gib"] for v in vals),
                            peak_reserved_gib=max(v["peak_reserved_gib"] for v in vals))
        for key in ("prompt_tokens", "think_tokens", "answer_tokens", "total_gen_tokens"):
            timings[tag][key] = math.fsum(x[key] for x in vals)/len(vals)
    return metrics, timings


def parity(root):
    hot_text, hot_nm = {}, {}
    for file in (LEGACY, LONG, DIAG):
        r = read(root / file)
        hot_text.update(r["text"])
        hot_nm.update(r["nm"])
    cold = read(root / COLD)
    count = len(cold["text"])+len(cold["nm"])
    check(count >= 32, "cold minimum")
    for hot, kind in ((hot_text, "text"), (hot_nm, "nm")):
        for key, row in cold[kind].items():
            old = hot[key]
            fields = ("text", "ids", "prompt_tokens", "closed_think", "answer_tokens", "think_tokens")
            if kind == "nm":
                fields += ("route", "action", "consulted_mem", "forward_trace", "total_gen_tokens")
            check(all(old[k] == row[k] for k in fields), "hot/cold difference "+key)
    return dict(n=count, token_exact=count, max_abs=0.0)


def summary(root, cases):
    groups = defaultdict(list)
    for r in cases:
        for k in r["groups"]:
            groups[r["zone"], k].append(r)
    out = {}
    for (zone, key), rows in groups.items():
        metrics, timing = group_stats(rows)
        ci = {f"{a} - {b}/{m}": interval for a,b,m in contrast_spec(zone)
              if (interval := paired(rows,a,b,m)) is not None}
        out.setdefault(zone,{})[key] = dict(n=len(rows), metrics=metrics, batch1=timing, paired=ci)
    trace = read(root / LONG)["extra"]
    length_stats = {}
    data = read(root / PUB)
    for name, keys in N.grouped(data["long"], lambda r: r["goal"]).items():
        band = trace["bands"][str(name)]
        length_stats[str(name)] = dict(mean_history_tokens=math.fsum(r["history_tokens"] for r in keys)/len(keys),
                                       min_history_tokens=min(r["history_tokens"] for r in keys),
                                       max_history_tokens=max(r["history_tokens"] for r in keys),
                                       write_ms_per_observed_turn=sum(band[k]["ms"] for k in ("route","note","mem") if k in band)
                                       /band["observed_turns"])
    write_ms = sum(trace[k+"_time"]["ms"] for k in ("route", "note", "mem"))
    turns = sum(len(r["turns"]) for z in ("long", "cross") for r in data[z])
    # Total throughput amortizes all three writing stages over every observed turn.
    return dict(zones=out, lengths=length_stats, hot_cold=parity(root), draws=DRAWS, oom=0,
                writes=dict(amortized_ms_per_turn=write_ms/turns, observed_turns=turns,
                            route=trace["route_time"], cn_writer=trace["note_time"], memkv=trace["mem_time"],
                            **trace["note_stats"]))


def score(root, data):
    cases = scored(root, data, read(root / GOLD))
    result = summary(root, cases)
    save(root / "case_scores.json", cases)
    save(root / "result.json", result)
    print("PARITY", result["hot_cold"], "WRITE", result["writes"], flush=True)


def guard(root, phase):
    visible = BLIND[phase] | {"protocol.json"}
    manifests = {f"{s}.manifest.json" for s in PHASES}
    writes = set(FILES[phase]) | {phase+".manifest.json"}
    def hook(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        modifying = args[2] & (os.O_WRONLY | os.O_RDWR)
        if path.is_relative_to(root):
            k = path.relative_to(root).as_posix()
            if k not in (writes if modifying else visible | manifests):
                raise PermissionError("blind phase local allowlist")
        elif path.is_relative_to(RUNS) or path.is_relative_to(UP/"runs") or any(
                segment.casefold() == "private" for segment in path.parts):
            if modifying or path not in UP_PUBLIC:
                raise PermissionError("blind phase upstream allowlist")
    sys.addaudithook(hook)
    tests = (root / GOLD, root / LEGACY, root / LONG, root / DIAG, root / GRADE,
             FIFTYNINE / GOLD, SIXTYFIRST / "private/cases.json", SIXTYFIRST / "static_scores.json")
    for path in tests:
        try:
            with path.open("rb"):
                pass
        except PermissionError:
            continue
        raise ValueError("blind guard opened "+str(path))
    return visible, len(tests)


def chain(root, phases, visible=None):
    entries, pids, files = {}, set(), set()
    for phase in phases:
        name = phase+".manifest.json"
        m = read(root/name)
        check(m["phase"] == phase and m["previous"] == entries and m["pid"] not in pids, name)
        check(m["blocked"] == (8 if phase in BLIND else 0) and m["oom"] == 0, name+" boundary")
        check(set(m["files"]) == set(FILES[phase]) and files.isdisjoint(m["files"]), name+" files")
        for f,h in m["files"].items():
            if visible is None or f in visible:
                check(sha(root/f) == h, f)
        files.update((name,*m["files"]))
        entries[phase] = sha(root/name)
        pids.add(m["pid"])
    check(D.inventory(root)==files, "unexpected run inventory")
    return entries,pids


def execute(root, phase, smoke):
    start = time.perf_counter()
    if phase == "prepare":
        check(not root.exists(), "run directory exists")
        prepare(root, smoke)
        previous, blocked = {}, 0
    else:
        visible, blocked = guard(root, phase) if phase in BLIND else (None, 0)
        previous, pids = chain(root, PHASES[:PHASES.index(phase)], visible)
        p = read(root/"protocol.json")
        check(p["experiment"]=="4B-62" and p["smoke"]==smoke and p["scripts"]==scripts() and
              os.getpid() not in pids and sha(D.MODEL/"SHA256SUMS.txt") == D.MODEL_SEAL and
              sha(M.LIB) == M.LIB_PIN, "phase identity")
        data = read(root/PUB)
        if phase == "score":
            score(root, data)
        else:
            {"eval_legacy_think":legacy, "eval_long_noise":long_eval, "eval_diag_en":diag_en,
             "judge_en":judge, "cold_verify":cold_verify}[phase](root, p, data)
        if visible is not None:
            visible.update(FILES[phase])
    runtime = {}
    if getattr(D, "torch", None) is not None and D.torch.cuda.is_initialized():
        info = D.torch.cuda.memory_stats()
        runtime = dict(peak_alloc_gib=max(PEAKS["peak_alloc_gib"],info["allocated_bytes.all.peak"]/2**30),
                       peak_reserved_gib=max(PEAKS["peak_reserved_gib"],info["reserved_bytes.all.peak"]/2**30))
        if DECODE_PROFILE:
            runtime["decode"] = DECODE_PROFILE
    seconds = time.perf_counter()-start
    save(root/(phase+".manifest.json"),dict(phase=phase,pid=os.getpid(),previous=previous,
         blocked=blocked,oom=0,seconds=seconds,runtime=runtime,files={f:sha(root/f) for f in FILES[phase]}))
    print(phase, f"PID={os.getpid()} seconds={seconds:.2f}",
          {k:v for k,v in runtime.items() if k!="decode"}, flush=True)


def arguments(parser):
    size = parser.add_mutually_exclusive_group(required=True)
    size.add_argument("--smoke", action="store_true")
    size.add_argument("--full", action="store_true")
    parser.add_argument("--run-dir", type=Path)


def run_path(args):
    folder = ROOT/".cache/experiments/runs" if args.smoke else RUNS
    path = (args.run_dir or folder/("4B-62-smoke" if args.smoke else "4B-62-full"))
    path = ((ROOT/path) if not path.is_absolute() else path).resolve()
    check(path.parent == folder.resolve() and path.name.startswith("4B-62-"), "4B-62 output namespace")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--phase", default="all", choices=("all", *PHASES))
    args = parser.parse_args()
    root = run_path(args)
    if args.phase != "all":
        execute(root, args.phase, args.smoke)
        return
    for phase in PHASES:
        subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),
                        "--smoke" if args.smoke else "--full","--run-dir",str(root),"--phase",phase],
                       cwd=ROOT,check=True)


if __name__ == "__main__":
    main()
