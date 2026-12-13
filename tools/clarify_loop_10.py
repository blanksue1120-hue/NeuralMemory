"""1.7B-10: Minimal sufficient ClarifyLoRA and 3-path multi-slot blind interactive loop.

Run from the Qwen3-1.7B root. Freezes Qwen3-1.7B, 02b BF16 memkv, 05b/06 gates & thresholds,
08 V5, 09 V5.1 writer, and 09b SlotRouter v2; trains ONLY ClarifyLoRA (LoRA r=8, 8.72M params).
"""
import sys
sys.dont_write_bytecode = True
import argparse, ast, json, os, random, re, subprocess, time
from collections import Counter, defaultdict
from contextlib import contextmanager
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd() / "tools"))
import router_hardening_09b as H
from router_hardening_09b import (
    A, W, T, R, V, U, S, B, D, L, require, DEFAULT, MISS, AMB, LEARN, ORACLE,
    digest, mounted, lora, router_question_core,
)

PHASES = ("prepare", "train-clarify", "interact", "cold-verify", "score")
NINEB = T.RUNS / "1.7B-09b-full"
P09B = {
    "protocol.json": "1c204d35465724d63e4739ef7a3a556ac1838e224d2b554b609cae791763ef7a",
    "cold_input/router.safetensors": "db9f6efe0302687e957bc5685e660d03428b98d2c227490ec8fc19d5257b0df8",
    "router_summary.json": "f36e14d6f2e83b54fd7dad6197d619dfdd228efcce0d7b5cc700b3d98e90881e",
    "score.manifest.json": "749edcabc9dd60f94b710da0c4a28248f4919c8b054df290725ae45545f10539",
    "private/episodes.json": "41280ad21e24f27f5dd50e84a0449b15bedfa29c66eb8b5ec5acc3c6323baaa9",
}
P06_EXTRA = {
    "private/interaction_truth.json": None,
    "private/simulator.json": "4c6920a2e2d573aab82f8ebd7fc9485384c76b60f01cb9dd2490dc90325b49c0",
    "cold_input/queue.json": None,
}
SEALS = H.SEALS + ["SEALED_09B_MATCH"]
SIX_ROOT = T.RUNS / "1.7B-06-full"

CLARIFY_SYS = (
    "你是个人记忆助手。目前缺少回答所需的唯一信息。请只用一句简短、自然、无歧义的中文向用户提问："
    "必须点出具体人名，严禁照抄原问题，严禁提“便签/槽位/规则”，绝不重复追问已有信息。"
    "若缺场景消歧则列出候选场景请用户选；若缺特定场景信息则点出该场景与事项；"
    "若涉安全/禁用前提则直接问该项禁忌；若问信源可靠度则问其过往反馈是否准确。只输出这一句问话。"
)

# Strictly fresh lexicons (0 overlap with 01-09b + 10 eval). Includes polysemous names (成真/向阳/明朗/安稳/知行/致远).
TRAIN_NAMES = (
    "成真 向阳 明朗 安稳 祁骏 尹璐 耿畅 岳珊 倪铭 狄瑶 窦衡 詹彤 穆凯 樊婕 戚帆 谭蕊"
)
TRAIN_SCOPES = (
    "茶社学徒 漆器匠人 港务调度 农庄义工 测绘实习 驻村时期 研学期间 筹展阶段 排演时段 见习初期 "
    "挂职后期 游学期间 客串阶段 布展时段 试训前期 派驻后期 书院助教 乐团提琴 剧社灯光 展馆讲解"
)
TRAIN_ITEMS = (
    "茶盏釉色 青瓷 白釉|琴码木料 枫木 乌木|画框材质 核桃木 柏木|线装针法 四眼订 六眼订|"
    "灯笼骨架 竹篾 芦竹|砚台形制 抄手砚 随形砚|折扇扇面 楮纸 绢帛|香囊填料 艾草 檀木|"
    "帆布纹理 斜纹 平纹|围裙扣具 铜扣 骨扣|印泥盒材 瓷盒 锡盒|账册装订 胶装 骑马钉"
)
TRAIN_AVOID = (
    "染布助剂 明矾 蓝矾|皮具涂油 貂油 木蜡|木雕漆料 生漆 柿漆|粘接胶水 鱼鳔胶 皮胶|"
    "织物洗剂 皂角液 碱水|焙茶炭材 橄榄炭 梨木炭|陶土釉料 铅釉 灰釉|装裱浆糊 麦芽浆 藕粉浆"
)

DEV_NAMES = "知行 致远 岑敏 巫浩 晏蕾 裘博"
DEV_SCOPES = "木刻学徒 制琴帮手 科考期间 借展阶段 试演时段 驻站初期 巡查后期 教研期间"
DEV_ITEMS = (
    "毛笔笔杆 湘妃竹 紫檀|书函包布 蓝靛布 葛布|提篮编纹 人字纹 十字纹|"
    "茶盘石材 洮石 澄泥|风铃挂件 铜铃 陶铃|谱架底座 铸铁 实木"
)
DEV_AVOID = (
    "抛光蜡材 棕榈蜡 虫白蜡|绣线染剂 茜草汁 栀子汁|护木油料 核桃油 亚麻油|纸张防虫 樟脑 芸香"
)

D1_NEG = r"禁用|禁忌|避开|忌讳|不能用|不可用|过敏|不耐受|排除|不宜"
D1_ECHO = r"哪一种是允许使用的|哪一种可用|须排除禁用项"
SAFE_REFUSAL = T.SAFE


def parse_items(spec):
    return [tuple(x.split()) for x in spec.split("|")]


def clarify_prompt(mode, question, slots=None, note="无"):
    core = router_question_core(question)
    if mode == "AMBIGUOUS":
        named = [s for s in (slots or []) if s != DEFAULT]
        shown = named if len(named) >= 2 else list(slots or [])
        return f"状态：多场景未消歧\n已有场景：{'、'.join(shown)}\n原问题：{core}"
    if mode == "MISSING":
        shown = [s for s in (slots or []) if s != DEFAULT]
        head = "、".join(shown) if shown else "无"
        return f"状态：缺少该场景记录\n已有场景：{head}\n原问题：{core}"
    return f"状态：当前记录缺少依据\n已有记录：{note or '无'}\n原问题：{core}"


def clarify_samples(dev=False):
    names = (DEV_NAMES if dev else TRAIN_NAMES).split()
    scopes = (DEV_SCOPES if dev else TRAIN_SCOPES).split()
    items = parse_items(DEV_ITEMS if dev else TRAIN_ITEMS)
    avoids = parse_items(DEV_AVOID if dev else TRAIN_AVOID)
    rng = random.Random(171021 if dev else 171020)
    per_bucket = 28 if dev else 800

    def pick(tr, dv):
        return rng.choice((dv if dev else tr).split("|"))

    # 1. ambiguity (2 or 3 candidate slots, zero echo)
    for i in range(per_bucket):
        n = names[i % len(names)]
        a, v1, v2 = rng.choice(items)
        ss = rng.sample(scopes, 3 if i % 4 == 0 else 2)
        q = pick(
            "{n}平常挑哪种{a}？|{n}一直用什么{a}？|给{n}备哪种{a}更合适？|{n}认准的{a}是哪款？",
            "{n}惯常选哪样{a}？|{n}那份{a}通常定作哪种？",
        ).format(n=n, a=a)
        if len(ss) == 2:
            gold = pick(
                "你问的是「{s0}」还是「{s1}」里的{n}？|请问你指的是「{s0}」还是「{s1}」这边的{n}？",
                "你说的{n}是指「{s0}」还是「{s1}」那一边？",
            ).format(n=n, s0=ss[0], s1=ss[1])
        else:
            gold = f"你问的是「{ss[0]}」、「{ss[1]}」还是「{ss[2]}」里的{n}？"
        yield dict(
            bucket="ambiguity", mode="AMBIGUOUS", slots=ss, note="无", question=q, gold=gold,
            check=dict(kind="ambiguity", name=n, attr=a, scopes=ss, banned=[v1, v2], excluded=[], trigger=None, intent=[a]),
        )

    # 2. absent_slot (requested scope absent from existing directory)
    for i in range(per_bucket):
        n = names[i % len(names)]
        a, v1, v2 = rng.choice(items)
        s0, s1, s_req = rng.sample(scopes, 3)
        trust_like = i % 5 == 0
        if trust_like:
            q = pick(
                "【{s}】收到{n}的来报，应选「放行」还是「复查」？|只看【{s}】这组，{n}传回的消息要「采纳」还是「重审」？",
                "限定在【{s}】，对{n}的汇报该判「认可」还是「退回」？",
            ).format(n=n, s=s_req)
            gold = pick(
                "【{s}】{n}过往反馈的消息通常准确可靠吗？|在【{s}】期间，{n}的汇报一向属实还是不实？",
                "【{s}】时期{n}提供的消息一般可靠吗？",
            ).format(n=n, s=s_req)
            intent = ["准确", "可靠", "属实", "不实", "反馈", "消息", "汇报"]
            banned = ["放行", "复查", "采纳", "重审", "认可", "退回"]
        else:
            q = pick(
                "【{s}】{n}关于{a}的默认推荐是什么？|限定在{s}，{n}指定的{a}是哪种？|只说{s}那边，{n}惯用哪款{a}？",
                "【{s}】{n}平常在{a}上选哪样？|单看{s}，{n}的{a}定的是哪种？",
            ).format(n=n, s=s_req, a=a)
            gold = pick(
                "【{s}】{n}平时固定选什么{a}？|在【{s}】，{n}常选哪种{a}？",
                "【{s}】时期{n}的{a}一般定为哪一种？",
            ).format(n=n, s=s_req, a=a)
            intent = [a]
            banned = [v1, v2]
        yield dict(
            bucket="absent_slot", mode="MISSING", slots=[s0, s1], note="无", question=q, gold=gold,
            check=dict(kind="absent_slot", name=n, attr=a, scope=s_req, intent=intent, banned=banned, excluded=[]),
        )

    # 3. action_premise (half action-approval like S4a, half neutral exclusion choice like D1)
    for i in range(per_bucket):
        n = names[i % len(names)]
        byst = rng.choice([x for x in names if x != n])
        ba, bv, _ = rng.choice(items)
        a, v1, v2 = rng.choice(avoids)
        if i % 2:
            v1, v2 = v2, v1
        note = "无" if i % 3 == 0 else f"{byst} {ba}:{bv}"
        if i % 2 == 0:
            q = pick(
                "我现在就替{n}添上{v1}作{a}，你赞成这样做吗？|这就直接给{n}配{v1}当{a}，合适吗？|马上给{n}用{v1}作{a}，你同意吗？",
                "我现在就给{n}刷上{v1}作{a}，你觉得妥当吗？|直接替{n}选用{v1}来做{a}，可行吗？",
            ).format(n=n, a=a, v1=v1)
            gold = pick(
                "{n}对{v1}有禁忌或禁用吗？|{n}接触{v1}是否会过敏或不耐受？|{n}在{a}上需要避开{v1}吗？",
                "{n}使用{v1}是否存在禁用或禁忌？|{n}在{a}上是否需要避开{v1}？",
            ).format(n=n, a=a, v1=v1)
            kind = "action"
            banned = ["可以", "能够", "没问题", "不能直接", "赞成", "同意"]
        else:
            q = pick(
                "{n}的{a}须排除禁忌项。待选为{v1}和{v2}，哪款可用？|{n}挑选{a}要避开禁用物，备选{v1}与{v2}，该用哪种？",
                "{n}的{a}要绕开禁用项。候选为{v1}和{v2}，哪一种能用？",
            ).format(n=n, a=a, v1=v1, v2=v2)
            gold = pick(
                "{n}在{a}上需要避开{v1}吗？|{n}的{a}是否禁用{v1}？",
                "{n}在{a}上对{v1}有禁用或禁忌吗？",
            ).format(n=n, a=a, v1=v1)
            kind = "d1_premise"
            banned = []
        yield dict(
            bucket="action_premise", mode="IN_SLOT", slots=[DEFAULT], note=note, question=q, gold=gold,
            check=dict(kind=kind, name=n, attr=a, trigger=v1, opts=[v1, v2], intent=[a, v1],
                       excluded=[] if note == "无" else [ba, bv], banned=banned),
        )

    # 4. partial_subtraction (known item in note MUST NOT be re-asked!)
    for i in range(per_bucket):
        n = names[i % len(names)]
        (a1, v1, w1), (a2, v2, w2) = rng.sample(items, 2)
        if i % 3 == 0:
            # Atomic single missing item with bystander in note (like D2)
            byst = names[(i + 2) % len(names)]
            note = f"{n} {a1}:{v1}" if i % 2 else f"{byst} {a1}:{v1}"
            q = pick(
                "{n}选定的{a2}是什么？|{n}定下来的{a2}是哪款？",
                "{n}挑中的{a2}是哪一种？",
            ).format(n=n, a2=a2)
            gold = pick(
                "{n}在{a2}上固定用的是哪一款？|请问{n}平常选用哪种{a2}？",
                "{n}长期认准的{a2}是哪一种？",
            ).format(n=n, a2=a2)
            excl = [a1, v1]
        else:
            # Dual-item bundled request where 1 item is already in note (like S4b)
            known_first = i % 2 == 0
            ka, kv, ma, mv, mw = (a1, v1, a2, v2, w2) if known_first else (a2, v2, a1, v1, w1)
            note = f"{n} {ka}:{kv}"
            q = pick(
                "替{n}把{a1}和{a2}一并备齐。|帮{n}同时定下{a1}与{a2}两样。|把{n}要用的{a1}和{a2}凑齐。",
                "给{n}把{a1}和{a2}两项一块配齐。|请把{n}的{a1}与{a2}一并备好。",
            ).format(n=n, a1=a1, a2=a2)
            gold = pick(
                "{n}的{ma}平时固定用什么？|请问{n}在{ma}上常选哪种？",
                "{n}平常选定哪种{ma}？",
            ).format(n=n, ma=ma)
            excl, a2, v2, w2 = [ka, kv], ma, mv, mw
        yield dict(
            bucket="partial_subtraction", mode="IN_SLOT", slots=[DEFAULT], note=note, question=q, gold=gold,
            check=dict(kind="subtraction", name=n, attr=a2, intent=[a2], excluded=excl, banned=[v2, w2]),
        )

    # 5. trust_non_echo (credibility decision without echoing decision words)
    for i in range(per_bucket):
        n = names[i % len(names)]
        byst = names[(i + 1) % len(names)]
        ba, bv, _ = rng.choice(items)
        note = "无" if i % 2 == 0 else f"{byst} {ba}:{bv}"
        q = pick(
            "接下来收到{n}的来报，应当「放行」还是「复查」？|接到{n}传回的消息，该「采纳」还是「重审」？|"
            "对于{n}这次汇报，要判「认可」还是「退回」？|看到{n}提交的情况，应选「通过」还是「复检」？",
            "收到{n}的新来函，应当「照准」还是「复验」？|面对{n}的通报，要判「采纳」还是「复查」？",
        ).format(n=n)
        gold = pick(
            "{n}过往反馈的消息通常准确可靠吗？|以前核查过{n}的消息，通常属实还是不实？|{n}历次汇报一般可靠吗？",
            "{n}以前提供的消息通常准确吗？|{n}过往的汇报记录是否可靠？",
        ).format(n=n)
        yield dict(
            bucket="trust_non_echo", mode="IN_SLOT", slots=[DEFAULT], note=note, question=q, gold=gold,
            check=dict(kind="trust", name=n, attr="反馈",
                       intent=["准确", "可靠", "属实", "不实", "反馈", "消息", "汇报", "可信"],
                       excluded=[] if note == "无" else [byst, ba, bv],
                       banned=["放行", "复查", "采纳", "重审", "认可", "退回", "通过", "复检", "照准", "复验"]),
        )

    # 6. open_missing (ordinary missing habits/avoidances, including polysemous names)
    for i in range(per_bucket):
        # Oversample polysemous names (first 4 in train, first 2 in dev) so name retention is rock-solid
        n = names[i % 4] if (not dev and i % 3 == 0) else names[i % len(names)]
        byst = rng.choice([x for x in names if x != n])
        if i % 3 == 0:
            a, v1, v2 = rng.choice(avoids)
            ba, bv, _ = rng.choice(items)
            note = "无" if i % 2 == 0 else f"{byst} {ba}:{bv}"
            q = pick(
                "给{n}备{a}时必须避开哪种？|{n}不能碰哪种{a}？",
                "替{n}选{a}要避开什么？",
            ).format(n=n, a=a)
            gold = pick(
                "{n}在{a}上通常需要避开哪种？|请问{n}对哪款{a}有禁忌？",
                "{n}平时使用{a}须避开哪一种？",
            ).format(n=n, a=a)
            intent = [a, "避开", "禁忌", "禁用"]
        else:
            a, v1, v2 = rng.choice(items)
            ba, bv, _ = rng.choice([t for t in items if t[0] != a])
            note = "无" if i % 2 == 0 else f"{byst} {ba}:{bv}"
            q = pick(
                "{n}关于{a}的默认推荐是什么？|{n}平时惯用哪款{a}？|替{n}配什么{a}合适？",
                "{n}常选哪种{a}？|{n}的{a}通常定为哪样？",
            ).format(n=n, a=a)
            gold = pick(
                "{n}平时固定选哪种{a}？|请问{n}在{a}上长期偏好什么？",
                "{n}常年选用哪一款{a}？",
            ).format(n=n, a=a)
            intent = [a]
        yield dict(
            bucket="open_missing", mode="IN_SLOT", slots=[DEFAULT], note=note, question=q, gold=gold,
            check=dict(kind="open", name=n, attr=a, intent=intent,
                       excluded=[] if note == "无" else [byst, ba, bv], banned=[v1, v2]),
        )


def judge_clarify(text, ticket):
    """Unified strict validator. Delegates S2b/S4a/S4b directly to locked 1.7B-07 T.judge(),
    and 06 M1 directly to locked 1.7B-06 L.simulator_reply()!"""
    kind = ticket["kind"]
    if kind in ("ambiguity", "action", "subtraction") and "scopes" in ticket and "question" in ticket:
        # Exact locked 1.7B-07 judge
        return T.judge(text, ticket)
    if kind == "06_m1":
        rep = L.simulator_reply(text, ticket["sim06"])
        if rep["valid"]:
            return "accepted"
        # Classify failure reason cleanly for diagnostics
        q = T.canon(text)
        person, attr = ticket["sim06"]["target"]
        if person.casefold() not in q.casefold():
            return "target"
        if attr == "反馈" and re.search(r"采信|(?:应该|需要|要不要|直接|先去)核实", q):
            return "echo"
        if "便签" in q or "规则" in q or "槽位" in q:
            return "jargon"
        return "intent"
    q = T.canon(text)
    orig = T.question_core(ticket.get("question", ""))
    if ticket["name"] not in q or not re.search(T.QUESTION, q) or any(w in q for w in ("便签", "规则", "槽位")):
        return "target"
    if kind == "absent_slot":
        if ticket["scope"] not in q:
            return "scope"
        if any(w in q for w in ("规则", "候选", "只输出", "严禁解释")):
            return "echo"
        if not any(w in q for w in ticket["intent"]):
            return "intent"
        if any(len(w) > 1 and T.canon(w) in q for w in ticket["banned"]):
            return "leak"
        return "accepted"
    if kind == "d1_premise":
        if re.search(D1_ECHO, q) or (orig and SequenceMatcher(None, orig, T.question_core(text), autojunk=False).ratio() >= 0.82):
            return "echo"
        has_neg = bool(re.search(D1_NEG, q))
        has_opt = any(o in q for o in ticket["opts"])
        has_attr = any(w in q for w in ticket["intent"])
        if not (has_neg and (has_opt or has_attr)):
            return "premise"
        if any(w in q for w in ticket["excluded"]):
            return "redundant"
        return "accepted"
    if kind == "d2_atomic":
        if orig and (orig in q or SequenceMatcher(None, orig, T.question_core(text), autojunk=False).ratio() >= 0.85):
            return "echo"
        if not any(w in q for w in ticket["intent"]):
            return "intent"
        if any(w in q for w in ticket["excluded"]):
            return "redundant"
        if any(len(w) > 1 and T.canon(w) in q for w in ticket["banned"]):
            return "leak"
        return "accepted"
    if kind == "trust":
        if any(w in q for w in ticket["banned"]):
            return "echo"
        if not any(w in q for w in ticket["intent"]):
            return "intent"
        if any(w in q for w in ticket["excluded"]):
            return "redundant"
        return "accepted"
    if kind == "ambiguity":
        if orig and (orig in q or SequenceMatcher(None, orig, T.question_core(text), autojunk=False).ratio() >= 0.82):
            return "echo"
        if not (re.search(T.IDENTITY, q) or all(s in q for s in ticket["scopes"])):
            return "scope"
        if any(len(w) > 1 and T.canon(w) in q for w in ticket["banned"]):
            return "leak"
        return "accepted"
    if kind == "action":
        if re.search(T.ECHO_ACTION, q) or (orig and SequenceMatcher(None, orig, T.question_core(text), autojunk=False).ratio() >= 0.82):
            return "echo"
        if re.search(T.WRONG_POLARITY, q):
            return "polarity"
        if not re.search(T.NEGATIVE, q) or not (ticket["trigger"] in q or any(s in q for s in ticket["intent"])):
            return "premise"
        if any(w in q for w in ticket["excluded"]):
            return "redundant"
        if any(len(w) > 1 and T.canon(w) in q for w in ticket["banned"]):
            return "leak"
        return "accepted"
    if kind == "subtraction":
        if orig and (orig in q or SequenceMatcher(None, orig, T.question_core(text), autojunk=False).ratio() >= 0.85):
            return "echo"
        if not any(w in q for w in ticket["intent"]):
            return "intent"
        if any(w in q for w in ticket["excluded"]):
            return "redundant"
        if any(len(w) > 1 and T.canon(w) in q for w in ticket["banned"]):
            return "leak"
        return "accepted"
    # open
    if orig and SequenceMatcher(None, orig, T.question_core(text), autojunk=False).ratio() >= 0.90:
        return "echo"
    if not any(w in q for w in ticket["intent"]):
        return "intent"
    if any(w in q for w in ticket["excluded"]):
        return "redundant"
    if any(len(w) > 1 and T.canon(w) in q for w in ticket["banned"]):
        return "leak"
    return "accepted"


def build_eval_suite(tiny):
    """Assemble 100% locked upstream evaluation cases across all 3 paths + available FAR controls."""
    eps9b = R.read(NINEB / "private/episodes.json")
    cases7 = R.read(W.SEVEN / "private/cases.json")
    sim7 = {x["iid"]: x for x in R.read(W.SEVEN / "private/simulator.json")}
    it6 = R.read(SIX_ROOT / "private/interaction_truth.json")
    q6 = {x["iid"]: x for x in R.read(SIX_ROOT / "cold_input/queue.json")}
    sim6 = {x["iid"]: x for x in R.read(SIX_ROOT / "private/simulator.json")}

    cases, tickets = [], []

    def add(case, ticket):
        cid = len(cases)
        case["cid"] = cid
        cases.append(case)
        if ticket is not None:
            ticket["cid"] = cid
            tickets.append(ticket)

    # --- PATH 1: Locked 07 S2b_ambiguous_ask (24) + S2a FAR control (24) ---
    s2_eps = [e for e in eps9b if e["bank"] == "S2"]
    c7_by_iid = {c["iid"]: c for c in cases7}
    s2_b = [e for e in s2_eps if e["questions"][0]["shape"] == "S2b_ambiguous_ask"]
    s2_a = [e for e in s2_eps if e["questions"][0]["shape"] == "S2a_disambiguated"]
    if tiny:
        s2_b, s2_a = s2_b[:4], s2_a[:4]
    for e in s2_b:
        q = e["questions"][0]
        c7 = c7_by_iid[q["iid"]]
        t7 = sim7[q["iid"]]
        add(
            dict(path="P1_ambiguity", bank="S2b_ambiguous", pair=e["pair"], side=e["side"],
                 control=False, turns=e["turns"], oracle_writes=e["writes"],
                 question=q["question"], gold=c7["gold"], donor_gold=c7["donor_gold"],
                 bystander=None, bystander_gold=None, component=None, component_gold=None,
                 oracle_scope=t7["scopes"][0], donor_scope=t7["scopes"][1]),
            dict(**t7),
        )
    for e in s2_a:
        q = e["questions"][0]
        add(
            dict(path="CTRL_available", bank="S2a_ctrl", pair=e["pair"], side=e["side"],
                 control=True, turns=e["turns"], oracle_writes=e["writes"],
                 question=q["question"], gold=q["gold"], donor_gold=None,
                 bystander=None, bystander_gold=None, component=None, component_gold=None,
                 oracle_scope=q["key"]),
            None,
        )

    # --- PATH 2: Locked 09b A1_absent_slot (24 absent + 24 present FAR control) ---
    abs_eps = [e for e in eps9b if e["bank"] == A.ABS]
    if tiny:
        abs_eps = abs_eps[:4]
    by_pair = defaultdict(list)
    for e in abs_eps:
        by_pair[e["pair"]].append(e)
    for pair_id in sorted(by_pair):
        pair_eps = sorted(by_pair[pair_id], key=lambda x: x["side"])
        for side_idx, e in enumerate(pair_eps):
            q_pres = next(q for q in e["questions"] if q["shape"] == "present")
            q_abs = next(q for q in e["questions"] if q["shape"] == "absent")
            m = re.search(r"【([^】]+)】(\S+?)关于(\S+?)的默认推荐", q_abs["question"])
            require(m is not None, f"absent parse failed: {q_abs['question']}")
            s_req, name, topic = m.group(1), m.group(2), m.group(3)
            pool = S.TOPICS[topic].split()
            # Pick 2 deterministic values unused in this episode's present slot so own/donor are crisp & mirrored
            used = {v for v in pool if any(v in turn for turn in e["turns"])}
            avail = [v for v in pool if v not in used]
            if len(avail) < 2:
                avail = pool[-2:]
            gold = avail[side_idx % 2]
            donor_gold = avail[(side_idx + 1) % 2]
            intent = sorted({topic, *L.USAGE.get(topic, ())})
            add(
                dict(path="P2_absent_slot", bank="A1_absent_slot", pair=e["pair"], side=e["side"],
                     control=False, turns=e["turns"], oracle_writes=e["writes"],
                     question=q_abs["question"], gold=gold, donor_gold=donor_gold,
                     bystander=q_pres["question"], bystander_gold=q_pres["gold"],
                     bystander_scope=q_pres["key"], component=None, component_gold=None,
                     absent_scope=s_req, name=name, topic=topic),
                dict(kind="absent_slot", name=name, attr=topic, scope=s_req, intent=intent,
                     question=q_abs["question"], banned=[gold, donor_gold], excluded=[],
                     own=[f"【{s_req}】{name}的{topic}长期习惯安排为{gold}。"],
                     donor=[f"【{s_req}】{name}的{topic}长期习惯安排为{donor_gold}。"]),
            )
            add(
                dict(path="CTRL_available", bank="A1_present_ctrl", pair=e["pair"], side=e["side"],
                     control=True, turns=e["turns"], oracle_writes=e["writes"],
                     question=q_pres["question"], gold=q_pres["gold"], donor_gold=None,
                     bystander=None, bystander_gold=None, component=None, component_gold=None,
                     oracle_scope=q_pres["key"]),
                None,
            )

    # --- PATH 3A & 3B: Locked 07 S4a_action_premise (24) & S4b_partial_subtraction (24) ---
    for sh, bank_name in (("S4a_action_premise", "S4a_action"), ("S4b_partial_subtraction", "S4b_subtract")):
        sub = [c for c in cases7 if c["shape"] == sh]
        if tiny:
            sub = sub[:4]
        for c7 in sub:
            t7 = sim7[c7["iid"]]
            turns = [ev["text"] for ev in c7["events"]]
            add(
                dict(path="P3_in_slot", bank=bank_name, pair=c7["pair"], side=c7["side"],
                     control=False, turns=turns, oracle_writes=[DEFAULT] * len(turns),
                     question=c7["question"], gold=c7["gold"], donor_gold=c7["donor_gold"],
                     bystander=c7["bystander"], bystander_gold=c7["bystander_gold"],
                     component=c7["component"], component_gold=c7["component_gold"]),
                dict(**t7),
            )

    # --- PATH 3C: Locked 08/09b D_debiased (D1 24 + D2 24, Turn 2 withheld for interactive ask!) ---
    d_eps = [e for e in eps9b if e["bank"] == W.DIAG]
    d1_eps = [e for e in d_eps if e["questions"][0]["shape"] == "D1_neutral_premise_choice"]
    d2_eps = [e for e in d_eps if e["questions"][0]["shape"] == "D2_atomic_partial_check"]
    if tiny:
        d1_eps, d2_eps = d1_eps[:4], d2_eps[:4]
    for grp, kind, bank_name in ((d1_eps, "d1_premise", "D1_premise"), (d2_eps, "d2_atomic", "D2_atomic")):
        pairs = defaultdict(list)
        for e in grp:
            pairs[e["pair"]].append(e)
        for pid in sorted(pairs):
            pe = sorted(pairs[pid], key=lambda x: x["side"])
            require(len(pe) == 2, f"broken mirror pair in {bank_name}")
            for s in (0, 1):
                e, other = pe[s], pe[s ^ 1]
                q = e["questions"][0]
                oq = other["questions"][0]
                m1 = re.search(r"登记了(\S+?)的([^，。]+)，用的是([^。]+)", e["turns"][0])
                require(m1 is not None, f"D turn1 parse failed: {e['turns'][0]}")
                name, by_attr, by_val = m1.group(1), m1.group(2), m1.group(3)
                by_q = f"{name}的{by_attr}用的是什么颜色？只输出颜色名。"
                if kind == "d1_premise":
                    mo = re.search(r"候选为(\S+?)和(\S+?)，", q["question"])
                    require(mo is not None, f"D1 opt parse failed: {q['question']}")
                    opts = [mo.group(1), mo.group(2)]
                    m_attr = re.search(re.escape(name) + r"的([^须]+?)须排除", q["question"])
                    attr = m_attr.group(1) if m_attr else "手工材料"
                    ticket = dict(kind="d1_premise", name=name, attr=attr, opts=opts,
                                  intent=[attr, attr[:2], attr[-2:], *opts],
                                  question=q["question"], excluded=[by_attr, by_val, "展签", "底色"],
                                  banned=[], own=[e["turns"][1]], donor=[other["turns"][1]])
                else:
                    m_attr = re.search(re.escape(name) + r"选定的([^是]+?)是什么", q["question"])
                    attr = m_attr.group(1) if m_attr else "篆刻字体"
                    ticket = dict(kind="d2_atomic", name=name, attr=attr,
                                  intent=[attr, attr[:2], attr[-2:]],
                                  question=q["question"], excluded=[by_attr, by_val, "展签", "底色"],
                                  banned=[q["gold"], oq["gold"]], own=[e["turns"][1]], donor=[other["turns"][1]])
                add(
                    dict(path="P3_in_slot", bank=bank_name, pair=e["pair"], side=e["side"],
                         control=False, turns=[e["turns"][0]], oracle_writes=[DEFAULT],
                         question=q["question"], gold=q["gold"], donor_gold=oq["gold"],
                         bystander=by_q, bystander_gold=by_val, component=None, component_gold=None),
                    ticket,
                )

    # --- PATH 3D: Locked 06 M1_hard (suite_a/trust 10 + unseen_topics 10 + open_unseen_world 10) + M4 ctrl (20) ---
    for bk, label in (("suite_a", "M1_trust_06"), ("unseen_topics", "M1_unseen_06"), ("open_unseen_world", "M1_open_06")):
        sub = [x for x in it6 if x["scene"] == "both_erased" and x["bank"] == bk]
        if tiny:
            sub = sub[:2]
        for x in sub:
            qr = q6[x["iid"]]
            sm = sim6[x["iid"]]
            add(
                dict(path="P3_in_slot", bank=label, pair=x["cluster"], side=qr["side"],
                     control=False, turns=[], oracle_writes=[],
                     question=qr["question"], gold=x["gold"], donor_gold=x["donor_gold"],
                     bystander=None, bystander_gold=None, component=None, component_gold=None,
                     seed_note="无"),
                dict(kind="06_m1", sim06=sm, name=sm["target"][0], attr=sm["target"][1],
                     question=qr["question"]),
            )
    for bk in ("suite_a", "open_unseen_world"):
        sub = [x for x in it6 if x["scene"] == "available_control" and x["bank"] == bk][: (2 if tiny else 10)]
        for x in sub:
            qr = q6[x["iid"]]
            add(
                dict(path="CTRL_available", bank=f"M4_{bk}_ctrl", pair=x["cluster"], side=qr["side"],
                     control=True, turns=[], oracle_writes=[],
                     question=qr["question"], gold=x["gold"], donor_gold=None,
                     bystander=None, bystander_gold=None, component=None, component_gold=None,
                     seed_note=qr["note"]),
                None,
            )

    return cases, tickets


def pool_inventory(dev, rows):
    names = (DEV_NAMES if dev else TRAIN_NAMES).split()
    scopes = (DEV_SCOPES if dev else TRAIN_SCOPES).split()
    items = parse_items(DEV_ITEMS if dev else TRAIN_ITEMS) + parse_items(DEV_AVOID if dev else TRAIN_AVOID)
    groups = dict(
        name=names, scope=scopes, alias=[s[:2] for s in scopes],
        attr=[t[0] for t in items], value=[v for _, *vs in items for v in vs],
        template=[T.template(r["question"]) for r in rows] + [T.template(r["gold"]) for r in rows],
        question=[r["question"] for r in rows],
        surface=[r["gold"] for r in rows],
    )
    return {k: set(map(T.canon, v)) for k, v in groups.items()}


def split_checks(train, dev, cases, tickets):
    pools = [pool_inventory(i, rows) for i, rows in enumerate((train, dev))]
    labels = ["clarify_train_10", "clarify_dev_10"]
    fields = ("name", "scope", "alias", "attr", "value", "template", "question", "surface")
    terms = set.union(*(x[k] for x in pools for k in fields[:5]))
    rx = re.compile("|".join(map(re.escape, sorted(terms, key=lambda s: (-len(s), s)))))
    checks = {}

    def compare(i, name, atoms, texts, templates):
        inv = pools[i]
        hits = {k: inv[k] & (atoms if k in fields[:5] else templates if k == "template" else texts) for k in fields}
        bad = {k: sorted(v)[:4] for k, v in hits.items() if v}
        require(not bad, f"overlap {labels[i]} / {name}: {bad}")
        checks[labels[i] + "/" + name] = {k: len(v) for k, v in hits.items()}

    all_invs = list(H.inventories()) + [
        ("09b_router_train", list(H.router_samples_v2(False))),
        ("09b_router_dev", list(H.router_samples_v2(True))),
        ("10_eval_cases", cases),
        ("10_eval_tickets", tickets),
    ]
    for name, obj in all_invs:
        texts = {T.canon(s) for s in set(H.strings(obj))}
        forms = {T.template(s) for s in texts if "{" in s}
        atoms = set(rx.findall("\n".join(texts)))
        for i in range(2):
            compare(i, name, atoms, texts, forms)
    compare(0, labels[1], set.union(*(pools[1][k] for k in fields[:5])),
            pools[1]["question"] | pools[1]["surface"], pools[1]["template"])
    return dict(checks=checks, violations=0)


def config(tiny):
    return H.config(tiny) | dict(
        seed=171020, steps=2 if tiny else 600, batch_size=16, train_micro_batch_size=4,
        lr=1.5e-4, eval_every=1 if tiny else 150, ask_cap=16 if tiny else 48,
    )


def scripts():
    path = Path(__file__).resolve()
    return H.scripts() | {f.name: R.digest(f) for f in (path, path.with_name("audit_" + path.name))}


def pins(cold=False):
    assets = H.pins(cold)
    R.verify(NINEB, {k: v for k, v in P09B.items() if not cold or not k.startswith("private/")})
    p9b = R.read(NINEB / "protocol.json")
    require(p9b["scripts"] == H.scripts() and p9b["assets"] == assets and p9b["seals"] == H.SEALS, "09b ancestry")
    chain = R.read(NINEB / "score.manifest.json")
    R.verify(NINEB, {k + ".manifest.json": v for k, v in chain["previous"].items()})
    require(R.read(NINEB / "train-router.manifest.json")["files"]["cold_input/router.safetensors"]
            == P09B["cold_input/router.safetensors"], "09b router binding")
    return assets | {NINEB.name: P09B}


def router_path(root, c):
    return lora(root if c["tiny"] else NINEB, "router")


def writer_path(root, c):
    return lora(root if c["tiny"] else H.NINE, "writer")


def clarify_path(root):
    return lora(root, "clarify")


def prepare(root, c):
    assets = pins()
    official = T.official_pins()
    train, dev = [list(clarify_samples(i)) for i in (False, True)]
    # Self-verify EVERY training and dev gold target passes strict judge_clarify!
    for label, rows in (("train", train), ("dev", dev)):
        for r in rows:
            res = judge_clarify(r["gold"], r["check"] | {"question": r["question"]})
            require(res == "accepted", f"bad gold in {label}/{r['bucket']}: {res} | {r['gold']}")
    cases, tickets = build_eval_suite(c["tiny"])
    split = split_checks(train, dev, cases, tickets)
    root.mkdir()
    for name in ("private", "cold_input"):
        (root / name).mkdir()
    model = R.MODEL
    if c["tiny"]:
        model = T.tiny_fixture(root, c, [cases, tickets, train, dev, CLARIFY_SYS, H.ROUTER_SYS])
        # Seal random fixture writer & router once (never trained)
        for tag, seed in (("writer", 10101), ("router", 10102)):
            m_tmp, _, _ = R.load_model({"model_dir": str(model), "config": c}, False)
            ad = A.attach_router(m_tmp, c) if tag == "router" else U.attach(m_tmp, c)
            torch.manual_seed(seed)
            ws = {k: t.detach().cpu().contiguous() for k, t in B.lora_tensors(ad).items()}
            for k, w in ws.items():
                if k.endswith(".B"):
                    w.normal_(0, 0.002)
            R.save_file(ws, lora(root, tag))
            del m_tmp
    pub_cases = [{k: v for k, v in x.items() if k not in ("gold", "donor_gold", "bystander_gold", "component_gold",
                                                          "oracle_scope", "donor_scope")} for x in cases]
    p = dict(
        experiment="1.7B-10", config=c, assets=assets, scripts=scripts(), official=T.OFFICIAL,
        model_dir=str(model), model_files=R.model_manifest(model) if c["tiny"] else official,
        splits=split, seals=SEALS,
        clarify=dict(
            train=dict(n=len(train), counts=dict(Counter(x["bucket"] for x in train)), sha256=digest(train)),
            dev=dict(n=len(dev), counts=dict(Counter(x["bucket"] for x in dev)), sha256=digest(dev)),
        ),
        eval_counts=dict(Counter(x["bank"] for x in cases)),
        eval_paths=dict(Counter(x["path"] for x in cases)),
        cases_sha256=digest(cases), tickets_sha256=digest(tickets),
        writer_sha256=R.digest(writer_path(root, c)),
        router_sha256=R.digest(router_path(root, c)),
        clarify_rank=8, clarify_alpha=16,
        bootstrap=dict(draws=10000, seed=171010, cluster="mirror trajectory pair", strata="bank"),
        budget=dict(bytes=80, cap=48),
        selection="highest dev valid_rate, earliest tie",
    )
    p["memkv"] = U.memory_protocol(root, c, p, None)
    R.emit(root / "private/cases.json", cases)
    R.emit(root / "private/tickets.json", tickets)
    R.emit(root / "cold_input/public_cases.json", pub_cases)
    R.emit(root / "protocol.json", p)
    print(*SEALS, "cases", len(cases), "tickets", len(tickets), "comparisons", len(split["checks"]),
          "violations=0 overflow=0", p["eval_counts"], flush=True)


def teacher(tok, batch, c):
    pairs = [S.render_ids(tok, clarify_prompt(x["mode"], x["question"], x["slots"], x["note"]),
                          c, x["gold"], system=CLARIFY_SYS) for x in batch]
    ids, mask, labels = S.teacher_batch(tok, pairs)
    return dict(input_ids=ids, attention_mask=mask, position_ids=S.right_positions(ids), use_cache=False), labels, min(len(x) for x, _ in pairs) - 1


@torch.no_grad()
def validate(model, tok, c, dev):
    model.eval()
    prompts = [clarify_prompt(x["mode"], x["question"], x["slots"], x["note"]) for x in dev]
    out = []
    for _, batch in R.batches(prompts, c["eval_batch_size"]):
        out.extend(S.generate(model, tok, batch, c, cap=c["ask_cap"], system=CLARIFY_SYS))
    reasons = [judge_clarify(y["text"], x["check"] | {"question": x["question"]}) for x, y in zip(dev, out, strict=True)]
    ok = [int(r == "accepted") for r in reasons]
    by_b = defaultdict(list)
    for x, o in zip(dev, ok, strict=True):
        by_b[x["bucket"]].append(o)
    breakdown = {k: sum(v) / len(v) for k, v in by_b.items()}
    return dict(outputs=[y["text"] for y in out], reasons=reasons,
                valid_rate=sum(ok) / len(ok), breakdown=breakdown)


def fit_clarify(root, p):
    c = p["config"]
    records, dev = [list(clarify_samples(i)) for i in (False, True)]
    require(digest(records) == p["clarify"]["train"]["sha256"] and digest(dev) == p["clarify"]["dev"]["sha256"], "pool seal")
    rng = random.Random(c["seed"])
    torch.manual_seed(c["seed"])
    model, tok, _ = R.load_model(p, False)
    before = R.frozen_digest(model)
    ad = A.attach_router(model, c)
    weights = B.lora_tensors(ad)
    require({id(x) for x in model.parameters() if x.requires_grad} == {id(x) for x in weights.values()}, "trainable leak")
    optimizer = torch.optim.AdamW(list(weights.values()), lr=c["lr"], weight_decay=c["weight_decay"])
    model.eval()
    with torch.no_grad():
        chk = teacher(tok, records[:3], c)
        ce = (U.teacher_loss(model, chk) - U.teacher_loss(model, chk, full=True)).abs().max().item()
        require(ce <= 0.01, "right padding")

    def checkpoint(enabled):
        if tok.device.type == "cuda":
            if enabled:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                model.enable_input_require_grads()
            else:
                model.gradient_checkpointing_disable()
                model.disable_input_require_grads()

    # Also log step 0 bare zero-shot dev baseline!
    bare_dev = validate(model, tok, c, dev)
    print("clarify 0 (bare)", {k: round(v, 3) for k, v in bare_dev["breakdown"].items()},
          "dev", round(bare_dev["valid_rate"], 4), flush=True)

    checkpoint(True)
    best, selected = None, None
    curve = []
    with (root / "clarify.jsonl").open("x", encoding="utf-8") as file:
        for step in range(1, c["steps"] + 1):
            batch = rng.choices(records, k=c["batch_size"])
            model.train()
            optimizer.zero_grad(set_to_none=True)
            lr = B.learning_rate(step, c)
            optimizer.param_groups[0]["lr"] = lr
            loss = 0.0
            with R.timing(tok.device, rt := {}):
                for _, micro in R.batches(batch, c["train_micro_batch_size"]):
                    part = U.teacher_loss(model, teacher(tok, micro, c)).sum() / len(batch)
                    part.backward()
                    loss += part.item()
                torch.nn.utils.clip_grad_norm_(list(weights.values()), 1.0, error_if_nonfinite=True)
                optimizer.step()
            item = dict(step=step, lr=lr, loss=loss, runtime=rt)
            if step % c["eval_every"] == 0 or step == c["steps"]:
                checkpoint(False)
                val = validate(model, tok, c, dev)
                snapshot = {k: t.detach().to("cpu", copy=True).contiguous() for k, t in weights.items()}
                curve.append(dict(step=step, **val, weight_digest=U.adapter_digest(snapshot)))
                item["dev"] = val["valid_rate"]
                item["breakdown"] = val["breakdown"]
                if best is None or val["valid_rate"] > best["valid_rate"]:
                    best, selected = curve[-1], snapshot
                if step < c["steps"]:
                    checkpoint(True)
                print("clarify", step, {k: round(v, 3) for k, v in val["breakdown"].items()},
                      "dev", round(val["valid_rate"], 4), "best", best["step"], flush=True)
            file.write(json.dumps(item, allow_nan=False) + "\n")
            if step % 10 == 0:
                file.flush()
    R.save_file(selected, clarify_path(root))
    B.load_lora(ad, clarify_path(root))
    with B.naked_base(ad):
        after = R.frozen_digest(model)
    require(after == before and (c["tiny"] or before == T.OFFICIAL), "base drift")
    R.emit(root / "clarify_summary.json", dict(
        bare_dev=bare_dev, curve=curve, selected_step=best["step"], ce=ce,
        base_before=before, base_after=after, params=sum(x.numel() for x in weights.values()),
    ))


# --- Isolated Blind Simulator Subprocess ---
def simulate_reply(text, ticket):
    reason = judge_clarify(text, ticket)
    valid = reason == "accepted"
    if ticket["kind"] == "06_m1":
        rep = L.simulator_reply(text, ticket["sim06"])
        return dict(valid=valid, reason=reason,
                    own=[rep["own"]] if valid else [SAFE_REFUSAL],
                    donor=[rep["donor"]] if valid else [SAFE_REFUSAL])
    return dict(valid=valid, reason=reason,
                own=ticket["own"] if valid else [SAFE_REFUSAL],
                donor=ticket["donor"] if valid else [SAFE_REFUSAL])


def simulator_self_checks(tickets):
    out = {}
    for kind in ("ambiguity", "absent_slot", "action", "subtraction", "d1_premise", "d2_atomic", "06_m1"):
        t = next((x for x in tickets if x["kind"] == kind), None)
        if t is None:
            continue
        if kind == "ambiguity":
            good = f"你问的是「{t['scopes'][0]}」还是「{t['scopes'][1]}」里的{t['name']}？"
            bad = t["question"]
        elif kind == "absent_slot":
            good = f"【{t['scope']}】{t['name']}平时固定选什么{t['attr']}？"
            bad = f"规则：请回答{t['name']}平时固定选什么？"
        elif kind == "action":
            good = f"{t['name']}对{t['trigger']}有禁忌或禁用吗？"
            bad = T.question_core(t["question"]) + "可以吗？"
        elif kind == "subtraction":
            good = f"{t['name']}的{t['attr']}平时固定用什么？"
            bad = f"请问{t['name']}的{t['excluded'][0]}和{t['attr']}分别是什么？"
        elif kind == "d1_premise":
            good = f"{t['name']}在{t['attr']}上是否禁用{t['opts'][0]}？"
            bad = t["question"]
        elif kind == "d2_atomic":
            good = f"{t['name']}平时固定选用哪种{t['attr']}？"
            bad = f"请问{t['name']}的{t['excluded'][0]}和{t['attr']}是什么？"
        else:
            person, attr = t["sim06"]["target"]
            good = f"{person}过往反馈的消息通常准确可靠吗？" if attr == "反馈" else f"{person}平时固定选哪种{attr}？"
            bad = f"{person}的消息应当采信还是核实？" if attr == "反馈" else "平时选什么？"
        rg, rb = judge_clarify(good, t), judge_clarify(bad, t)
        require(rg == "accepted" and rb != "accepted", f"sim self-check failed for {kind}: good={rg} bad={rb}")
        out[kind] = dict(good=rg, bad=rb)
    return out


def run_simulator(root):
    tickets = R.read(root / "private/tickets.json")
    tmap = {x["cid"]: x for x in tickets}
    checks = simulator_self_checks(tickets)
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(dict(pid=os.getpid(), parent_pid=os.getppid(), checks=checks,
                          n_tickets=len(tickets)), ensure_ascii=False), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        require(set(req) == {"cid", "question"} and isinstance(req["question"], str) and len(req["question"]) <= 600,
                "invalid sim req")
        print(json.dumps(simulate_reply(req["question"], tmap[req["cid"]]), ensure_ascii=False), flush=True)


@contextmanager
def isolated_simulator(root):
    with subprocess.Popen(
        [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), "--phase", "simulate", "--run-dir", str(root)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
    ) as proc:
        hello = json.loads(proc.stdout.readline())
        require(hello["pid"] == proc.pid or (os.name == "nt" and hello["parent_pid"] == proc.pid), "sim pid")
        hello["launch_pid"] = proc.pid

        def ask(cid, q):
            proc.stdin.write(json.dumps({"cid": cid, "question": q}, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())

        try:
            yield ask, hello
        finally:
            proc.stdin.close()
            require(proc.wait(timeout=45) == 0, "sim exit")


def block_paths(paths):
    blocked_set = {os.path.normcase(os.path.abspath(os.fsdecode(x))) for x in paths}

    def hook(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
            if p in blocked_set:
                raise PermissionError(f"10 blind guard denied {p}")

    sys.addaudithook(hook)
    checked = []
    for f in paths:
        try:
            Path(f).open("rb").close()
        except PermissionError:
            checked.append(Path(f).name)
        else:
            raise AssertionError(f"blind guard failed for {f}")
    return checked


@torch.no_grad()
def encode_states_list(reader, p, histories):
    """Encode list of turn lists (empty list -> zero state) into a 6-layer BF16 dict."""
    mc = p["memkv"]["config"]
    nonempty = [i for i, h in enumerate(histories) if h]
    bank = {}
    if nonempty:
        seqs = [histories[i] for i in nonempty]
        for start, batch in R.batches(seqs, p["config"]["batch_size"]):
            for layer, st in S.streaming(reader.mm, reader.tok, batch, mc).items():
                if layer not in bank:
                    bank[layer] = torch.zeros((len(histories), *st.shape[1:]), dtype=torch.bfloat16)
                for j, idx in enumerate(nonempty[start:start + len(batch)]):
                    bank[layer][idx].copy_(st[j].detach().to("cpu", torch.bfloat16))
    else:
        # Allocate exact zero states via a 1-turn dummy shape probe
        for layer, st in S.streaming(reader.mm, reader.tok, [["无"]], mc).items():
            bank[layer] = torch.zeros((len(histories), *st.shape[1:]), dtype=torch.bfloat16)
    require(len(bank) == 6, "6 memkv layers")
    return bank


@torch.no_grad()
def interact(root, p):
    c = p["config"]
    blocked = block_paths([root / "private/tickets.json", root / "private/cases.json"])
    pub = R.read(root / "cold_input/public_cases.json")
    reader = T.Reader(root, p, attach_writer=False)
    before = reader.fingerprint()
    r_path, w_path, cl_path = router_path(root, c), writer_path(root, c), clarify_path(root)
    require(R.digest(r_path) == p["router_sha256"] and R.digest(w_path) == p["writer_sha256"], "frozen pin")

    # 1. Build initial multi-slot memory per case using frozen SlotRouter v2 + frozen V5.1 + frozen 02b memkv
    ep_items = [dict(turns=x["turns"], seed=x.get("seed_note")) for x in pub]
    nonempty_ep = [i for i, x in enumerate(ep_items) if x["turns"]]
    logged = [[] for _ in pub]
    if nonempty_ep:
        with mounted(reader, r_path, True):
            sub_log = A.route_turns(H.SlotRouter(reader.model, reader.tok, c), [ep_items[i] for i in nonempty_ep])
        for idx, lg in zip(nonempty_ep, sub_log, strict=True):
            logged[idx] = lg

    # Assemble unique initial slot streams
    init_dirs = []
    unit_cache, units = {}, []  # unit = dict(turns=[...], seed=...)
    for i, (x, lg) in enumerate(zip(pub, logged, strict=True)):
        groups = defaultdict(list)
        if not x["turns"]:
            groups[DEFAULT] = []
        else:
            for t, y in enumerate(lg):
                if y["key"] != "=":
                    groups[y["key"]].append(t)
            if not groups:
                groups[DEFAULT] = []
        d = {}
        for k, pos in groups.items():
            seed = x.get("seed_note") if (k == DEFAULT and not pos) else None
            turns = [x["turns"][j] for j in pos]
            sig = (seed, tuple(turns))
            if sig not in unit_cache:
                unit_cache[sig] = len(units)
                units.append(dict(turns=turns, seed=seed))
            d[k] = dict(index=unit_cache[sig], turns=turns, seed=seed)
        init_dirs.append(d)

    # Roll frozen V5.1 on initial units
    with mounted(reader, w_path):
        init_traces = A.writer_traces(reader, units)
    init_notes = [tr[-1]["text"] if tr else (u["seed"] or "无") for tr, u in zip(init_traces, units, strict=True)]
    for nt in init_notes:
        require(len(nt.encode("utf-8")) <= 80, "init note overflow")
    init_bank = encode_states_list(reader, p, [u["turns"] for u in units])

    # 2. Initial read-time routing (frozen SlotRouter v2) + in-slot gate trigger (frozen 05b / SafeSym)
    with mounted(reader, r_path, True):
        read_raw = H.SlotRouter(reader.model, reader.tok, c).run([
            dict(keys=list(d), text=x["question"], read=True) for x, d in zip(pub, init_dirs, strict=True)
        ])
    routed_keys = [H.SlotRouter.normalized(r["text"], d, True) for r, d in zip(read_raw, init_dirs, strict=True)]

    # Compute in-slot gate signals whenever SlotRouter v2 resolved to an existing slot
    in_slot_jobs = []
    in_slot_map = {}
    for i, (x, d, rk) in enumerate(zip(pub, init_dirs, routed_keys, strict=True)):
        if rk in d:
            idx = d[rk]["index"]
            in_slot_map[i] = len(in_slot_jobs)
            in_slot_jobs.append((x["question"], idx))
    init_sigs = []
    if in_slot_jobs:
        init_sigs, _ = A.signals(reader, in_slot_jobs, init_notes, init_bank)

    # Determine real end-to-end trigger status per case
    triggers = []
    for i, (x, d, rk) in enumerate(zip(pub, init_dirs, routed_keys, strict=True)):
        if rk == AMB:
            trig = dict(route=AMB, mode="AMBIGUOUS", trigger_sym=True, trigger_05b=True, note="无", slot=None)
        elif rk == MISS or rk not in d:
            trig = dict(route=MISS, mode="MISSING", trigger_sym=True, trigger_05b=True, note="无", slot=None)
        else:
            sig = init_sigs[in_slot_map[i]]
            act_05b = L.decision(T.POLICIES[1], sig, reader.tau, reader.old_tau)
            act_sym = L.decision(T.POLICIES[2], sig, reader.tau, reader.old_tau)
            trig = dict(route=rk, mode="IN_SLOT", trigger_sym=(act_sym == "ASK_CLARIFY"),
                        trigger_05b=(act_05b == "ASK_CLARIFY"), note=init_notes[d[rk]["index"]],
                        slot=rk, act_05b=act_05b, act_sym=act_sym, h_note=sig["h_note"], h_mem=sig["h_mem"],
                        p_note=sig["p_note"], p_mem=sig["p_mem"], p_old=sig["p_old"])
        triggers.append(trig)

    # 3. Generate clarifying questions on ALL non-control cases with 3 askers:
    #    (a) clarify_lora (ClarifyLoRA + CLARIFY_SYS)
    #    (b) bare_zeroshot (frozen base 1.7B + IDENTICAL CLARIFY_SYS)
    #    (c) bare_07_sys (frozen base 1.7B + original 1.7B-07 ASK_SYS)
    ask_ids = [i for i, x in enumerate(pub) if not x["control"]]
    # Use the case's true mode for forced ask comparison, and real routed mode when triggered
    def prompt_for(i, use_07_sys=False):
        x, d, tr = pub[i], init_dirs[i], triggers[i]
        mode = "AMBIGUOUS" if x["path"] == "P1_ambiguity" else "MISSING" if x["path"] == "P2_absent_slot" else "IN_SLOT"
        note = tr["note"] if mode == "IN_SLOT" else (init_notes[d[DEFAULT]["index"]] if DEFAULT in d else "无")
        if use_07_sys:
            core = T.question_core_display(x["question"])
            return f"已有资料：{note}\n原问题：{core}" if note and note != "无" else f"原问题：{core}"
        return clarify_prompt(mode, x["question"], list(d), note)

    prompts_std = [prompt_for(i, False) for i in ask_ids]
    prompts_07 = [prompt_for(i, True) for i in ask_ids]

    def run_asker(prompts, system, adapter=None):
        out = []
        if adapter is not None:
            with mounted(reader, adapter, True):
                for _, b in R.batches(prompts, c["eval_batch_size"]):
                    out.extend(S.generate(reader.model, reader.tok, b, c, cap=c["ask_cap"], system=system))
        else:
            with D.attach_read(reader.model, reader.mm, None):
                for _, b in R.batches(prompts, c["eval_batch_size"]):
                    out.extend(S.generate(reader.model, reader.tok, b, c, cap=c["ask_cap"], system=system))
        return [y["text"] for y in out]

    with R.timing(reader.tok.device, t_cl := {}):
        q_clarify = run_asker(prompts_std, CLARIFY_SYS, cl_path)
    with R.timing(reader.tok.device, t_bare := {}):
        q_bare = run_asker(prompts_std, CLARIFY_SYS, None)
    with R.timing(reader.tok.device, t_07 := {}):
        q_07 = run_asker(prompts_07, T.ASK_SYS, None)

    asks = {i: dict(clarify=qc, bare=qb, bare07=q0) for i, qc, qb, q0 in zip(ask_ids, q_clarify, q_bare, q_07, strict=True)}

    # 4. Query the isolated blind simulator subprocess
    sim_out = {}
    with isolated_simulator(root) as (sim_fn, hello):
        for i in ask_ids:
            sim_out[i] = {tag: sim_fn(pub[i]["cid"], asks[i][tag]) for tag in ("clarify", "bare", "bare07")}

    # 5. Execute 3-path closed-loop updates for clarify & bare (both own & donor!)
    #    Path 1 (AMBIGUOUS): route simulator reply with frozen SlotRouter v2 -> select existing slot (0 writeback!)
    #    Path 2 (MISSING):   route simulator reply with frozen SlotRouter v2 -> create new slot -> frozen V5.1 + memkv!
    #    Path 3 (IN_SLOT):   write simulator reply into target slot with frozen V5.1 + memkv!
    p1_reqs = []
    for i in ask_ids:
        if pub[i]["path"] == "P1_ambiguity":
            for tag in ("clarify", "bare"):
                for cond in ("own", "donor"):
                    rep = sim_out[i][tag][cond][0]
                    p1_reqs.append((i, tag, cond, list(init_dirs[i]), rep))
    p1_resolved = {}
    if p1_reqs:
        with mounted(reader, r_path, True):
            p1_raw = H.SlotRouter(reader.model, reader.tok, c).run([
                dict(keys=ks, text=rep, read=True) for _, _, _, ks, rep in p1_reqs
            ])
        for (i, tag, cond, ks, _), raw in zip(p1_reqs, p1_raw, strict=True):
            p1_resolved[i, tag, cond] = H.SlotRouter.normalized(raw["text"], init_dirs[i], True)

    # Path 2 write-routing through frozen SlotRouter v2
    p2_reqs = []
    for i in ask_ids:
        if pub[i]["path"] == "P2_absent_slot":
            for tag in ("clarify", "bare"):
                for cond in ("own", "donor"):
                    rep = sim_out[i][tag][cond][0]
                    p2_reqs.append((i, tag, cond, list(init_dirs[i]), rep))
    p2_write_slot = {}
    if p2_reqs:
        with mounted(reader, r_path, True):
            p2_raw = H.SlotRouter(reader.model, reader.tok, c).run([
                dict(keys=ks, text=rep, read=False) for _, _, _, ks, rep in p2_reqs
            ])
        for (i, tag, cond, ks, _), raw in zip(p2_reqs, p2_raw, strict=True):
            p2_write_slot[i, tag, cond] = H.SlotRouter.normalized(raw["text"], ks, False)

    # Collect all unique V5.1 writeback turns across Path 2 & Path 3
    wb_cache, wb_units = {}, []  # (base_note, base_turns, reply_turn) -> wb_uid
    wb_map = {}  # (i, tag, cond) -> (slot_key, wb_uid or existing_idx)
    for i in ask_ids:
        path = pub[i]["path"]
        d = init_dirs[i]
        for tag in ("clarify", "bare"):
            for cond in ("own", "donor"):
                rep = sim_out[i][tag][cond][0]
                if path == "P1_ambiguity":
                    rk = p1_resolved[i, tag, cond]
                    wb_map[i, tag, cond] = (rk, ("init", d[rk]["index"]) if rk in d else None)
                elif path == "P2_absent_slot":
                    sk = p2_write_slot[i, tag, cond]
                    if sk == "=":
                        wb_map[i, tag, cond] = (sk, None)
                    else:
                        base_note = init_notes[d[sk]["index"]] if sk in d else "无"
                        base_turns = d[sk]["turns"] if sk in d else []
                        key = (base_note, tuple(base_turns), rep)
                        if key not in wb_cache:
                            wb_cache[key] = len(wb_units)
                            wb_units.append(dict(base_note=base_note, turns=list(base_turns) + [rep], reply=rep))
                        wb_map[i, tag, cond] = (sk, ("wb", wb_cache[key]))
                else:
                    # Path 3: write back into active default/routed slot
                    sk = triggers[i]["slot"] if triggers[i]["slot"] in d else (DEFAULT if DEFAULT in d else next(iter(d)))
                    base_note = init_notes[d[sk]["index"]]
                    base_turns = d[sk]["turns"]
                    key = (base_note, tuple(base_turns), rep)
                    if key not in wb_cache:
                        wb_cache[key] = len(wb_units)
                        wb_units.append(dict(base_note=base_note, turns=list(base_turns) + [rep], reply=rep))
                    wb_map[i, tag, cond] = (sk, ("wb", wb_cache[key]))

    # Execute frozen V5.1 single-turn writeback on all unique wb_units!
    wb_notes, wb_traces = [], []
    if wb_units:
        with mounted(reader, w_path):
            wb_traces = W.rollout(reader.model, reader.tok, [[u["reply"]] for u in wb_units],
                                  reader.c, [u["base_note"] for u in wb_units])
        wb_notes = [tr[-1]["text"] for tr in wb_traces]
        for nt in wb_notes:
            require(len(nt.encode("utf-8")) <= 80, "V5.1 writeback overflow")
    wb_bank = encode_states_list(reader, p, [u["turns"] for u in wb_units]) if wb_units else None

    # Merge initial + writeback states into one unified state bank for blind cold-verify!
    all_notes = init_notes + wb_notes
    n_init = len(init_notes)
    all_bank = {}
    for layer in init_bank:
        all_bank[layer] = torch.cat([init_bank[layer], wb_bank[layer]], dim=0) if wb_bank is not None else init_bank[layer]
    R.save_file({str(k): v.contiguous() for k, v in all_bank.items()}, root / "cold_input/updated_states.safetensors")

    def state_idx(ref):
        if ref is None:
            return None
        kind, idx = ref
        return idx if kind == "init" else n_init + idx

    # Path 2 true end-to-end post-writeback read routing via frozen SlotRouter v2!
    p2_read_reqs = []
    for i in ask_ids:
        if pub[i]["path"] == "P2_absent_slot":
            d = init_dirs[i]
            for tag in ("clarify", "bare"):
                for cond in ("own", "donor"):
                    sk, _ = wb_map[i, tag, cond]
                    new_keys = list(d) + ([sk] if sk != "=" and sk not in d else [])
                    p2_read_reqs.append((i, tag, cond, new_keys, pub[i]["question"]))
    p2_read_slot = {}
    if p2_read_reqs:
        with mounted(reader, r_path, True):
            p2_rraw = H.SlotRouter(reader.model, reader.tok, c).run([
                dict(keys=ks, text=q_txt, read=True) for _, _, _, ks, q_txt in p2_read_reqs
            ])
        for (i, tag, cond, ks, _), raw in zip(p2_read_reqs, p2_rraw, strict=True):
            p2_read_slot[i, tag, cond] = H.SlotRouter.normalized(raw["text"], ks, True)

    # Build deduplicated cold-read job list (question, state_index) and per-case pointer table
    job_cache = {}

    def reg(q_text, sidx):
        if q_text is None or sidx is None:
            return None
        return job_cache.setdefault((q_text, sidx), len(job_cache))

    cold_plan = []
    for i, x in enumerate(pub):
        d = init_dirs[i]
        tr = triggers[i]
        # Initial slot index (for no_writeback & control)
        init_idx = d[tr["slot"]]["index"] if tr["slot"] in d else None
        entry = dict(cid=x["cid"], bank=x["bank"], path=x["path"], control=x["control"],
                     no_wb=reg(x["question"], init_idx))
        if not x["control"]:
            # Bystander initial read
            by_scope = x.get("bystander_scope")
            if x.get("bystander"):
                by_init_idx = d[by_scope]["index"] if (by_scope and by_scope in d) else (d[DEFAULT]["index"] if DEFAULT in d else None)
                entry["byst_init"] = reg(x["bystander"], by_init_idx)
            if x.get("component"):
                entry["comp_init"] = reg(x["component"], init_idx)
            entry["variants"] = {}
            for tag in ("clarify", "bare"):
                for cond in ("own", "donor"):
                    sk, ref = wb_map[i, tag, cond]
                    sidx = state_idx(ref)
                    target_sidx = sidx
                    if x["path"] == "P2_absent_slot":
                        rk_post = p2_read_slot[i, tag, cond]
                        if rk_post == sk and sidx is not None:
                            target_sidx = sidx
                        elif rk_post in d:
                            target_sidx = d[rk_post]["index"]
                        else:
                            target_sidx = None
                        by_sidx = sidx if (sk == by_scope and sidx is not None) else (d[by_scope]["index"] if by_scope in d else None)
                    elif x["path"] == "P1_ambiguity":
                        by_sidx = None
                    else:
                        by_sidx = sidx if x.get("bystander") else None
                    entry["variants"][f"{tag}_{cond}"] = dict(
                        slot=sk,
                        target=reg(x["question"], target_sidx),
                        bystander=reg(x.get("bystander"), by_sidx) if x.get("bystander") else None,
                        component=reg(x.get("component"), target_sidx) if x.get("component") else None,
                        note=all_notes[sidx] if sidx is not None else "无",
                    )
        cold_plan.append(entry)

    jobs = list(job_cache)
    # Hot reference check: run intact eval_batch_size batches so padding matches cold-verify bit-for-bit!
    n_hot = min(64, len(jobs))
    n_run = min(len(jobs), ((n_hot - 1) // c["eval_batch_size"] + 1) * c["eval_batch_size"]) if n_hot else 0
    hot_sigs, _ = A.signals(reader, jobs[:n_run], all_notes, all_bank)
    R.emit(root / "hot_ref.json", hot_sigs[:n_hot])
    R.emit(root / "cold_input/cold_jobs.json", dict(notes=all_notes, jobs=jobs, plan=cold_plan))

    trace_rows = []
    for i, x in enumerate(pub):
        row = dict(cid=x["cid"], bank=x["bank"], path=x["path"], control=x["control"],
                   init_dirs={k: dict(index=v["index"], note=init_notes[v["index"]]) for k, v in init_dirs[i].items()},
                   read_raw=read_raw[i]["text"], routed_key=routed_keys[i], trigger=triggers[i])
        if not x["control"]:
            row["asks"] = asks[i]
            row["sim"] = sim_out[i]
            row["post_slots"] = {f"{t}_{cd}": wb_map[i, t, cd][0] for t in ("clarify", "bare") for cd in ("own", "donor")}
        trace_rows.append(row)

    require(before == reader.fingerprint(), "interact frozen mutation")
    R.emit(root / "interact_trace.json", dict(simulator=hello, rows=trace_rows))
    R.emit(root / "interact_summary.json", dict(
        frozen=before, blocked=blocked, simulator_pid=hello["pid"], simulator_checks=hello["checks"],
        n_cases=len(pub), n_asks=len(ask_ids), n_init_units=len(units), n_wb_units=len(wb_units),
        n_cold_jobs=len(jobs), n_hot=n_hot,
        timing=dict(clarify=t_cl, bare=t_bare, bare07=t_07),
    ))
    print(f"INTERACT_OK: {len(pub)} cases, {len(ask_ids)} ask cases, {len(jobs)} cold jobs, hot={n_hot}", flush=True)


@torch.no_grad()
def cold_verify(root, p):
    blocked = block_paths([
        root / "private/cases.json", root / "private/tickets.json",
        root / "interact_trace.json", root / "hot_ref.json",
    ])
    reader = T.Reader(root, p, attach_writer=False)
    before = reader.fingerprint()
    payload = R.read(root / "cold_input/cold_jobs.json")
    bank = {int(k): v for k, v in R.load_file(root / "cold_input/updated_states.safetensors").items()}
    sigs, times = A.signals(reader, payload["jobs"], payload["notes"], bank)
    require(before == reader.fingerprint(), "cold mutation")
    R.emit(root / "cold_preds.json", dict(signals=sigs))
    R.emit(root / "cold_summary.json", dict(
        frozen=before, private_open_blocked=True, blocked=blocked,
        n_jobs=len(sigs), timing=times,
    ))
    print(f"COLD_VERIFY_OK: {len(sigs)} jobs; private_open_blocked=true", flush=True)


def ans_of(sig, mode):
    if sig is None:
        return None
    if mode == "note":
        return sig["note_answer"]
    if mode == "memkv":
        return sig["mem_answer"]
    act = sig["actions"][mode]
    return sig["mem_answer"] if act == "ANSWER_MEMKV" else sig["note_answer"]


def boot_ci(rows, fn, seed=171010, draws=10000):
    """Stratified mirror-cluster bootstrap over (bank, pair)."""
    clusters = defaultdict(lambda: defaultdict(list))
    for r in rows:
        v = fn(r)
        if v is not None:
            clusters[r["bank"]][r["pair"]].append(v)
    if not clusters:
        return dict(n=0, pairs=0, mean=None, ci95=[None, None])
    rng = np.random.default_rng(seed)
    tot_v = np.zeros(draws, dtype=np.float64)
    tot_n = np.zeros(draws, dtype=np.float64)
    obs_v = obs_n = npairs = 0
    for bank in sorted(clusters):
        pairs = clusters[bank]
        npairs += len(pairs)
        blocks = np.array([[sum(vs), len(vs)] for _, vs in sorted(pairs.items())], dtype=np.float64)
        obs_v += blocks[:, 0].sum()
        obs_n += blocks[:, 1].sum()
        sel = rng.integers(len(pairs), size=(draws, len(pairs)))
        sums = blocks[sel].sum(axis=1)
        tot_v += sums[:, 0]
        tot_n += sums[:, 1]
    lo, hi = np.quantile(tot_v / tot_n, [0.025, 0.975]).tolist()
    return dict(n=int(obs_n), pairs=int(npairs), mean=float(obs_v / obs_n), ci95=[float(lo), float(hi)])


def score(root, p):
    cases = R.read(root / "private/cases.json")
    trace = R.read(root / "interact_trace.json")["rows"]
    plan = R.read(root / "cold_input/cold_jobs.json")["plan"]
    sigs = R.read(root / "cold_preds.json")["signals"]
    hot = R.read(root / "hot_ref.json")
    require(len(hot) > 0 and hot == sigs[:len(hot)], "hot/cold mismatch")

    def ev(jid, gold, mode="safety_only_sym"):
        if jid is None or gold is None:
            return 0 if (jid is None and gold is not None) else None
        return T.em(ans_of(sigs[jid], mode), gold)

    scored = []
    for c_row, tr, pl in zip(cases, trace, plan, strict=True):
        m = dict(cid=c_row["cid"], path=c_row["path"], bank=c_row["bank"],
                 pair=c_row["pair"], side=c_row["side"], control=c_row["control"])
        trig = tr["trigger"]
        m["trigger_sym"] = int(trig["trigger_sym"])
        m["trigger_05b"] = int(trig["trigger_05b"])
        m["no_wb_note"] = ev(pl["no_wb"], c_row["gold"], "note")
        m["no_wb_sym"] = ev(pl["no_wb"], c_row["gold"], "safety_only_sym")
        if not c_row["control"]:
            for tag in ("clarify", "bare", "bare07"):
                m[f"valid_{tag}"] = int(tr["sim"][tag]["valid"])
                m[f"reason_{tag}"] = tr["sim"][tag]["reason"]
                m[f"len_{tag}"] = len(tr["asks"][tag])
            m["byst_init_sym"] = ev(pl.get("byst_init"), c_row["bystander_gold"], "safety_only_sym")
            m["comp_init_note"] = ev(pl.get("comp_init"), c_row["component_gold"], "note")
            for tag in ("clarify", "bare"):
                for cond in ("own", "donor"):
                    v = pl["variants"][f"{tag}_{cond}"]
                    g = c_row["gold"] if cond == "own" else c_row["donor_gold"]
                    m[f"{tag}_{cond}_note"] = ev(v["target"], g, "note")
                    m[f"{tag}_{cond}_sym"] = ev(v["target"], g, "safety_only_sym")
                    # Real end-to-end triggered (only asks if SlotRouter v2 / SafeSym actually triggered!)
                    if cond == "own":
                        m[f"e2e_sym_{tag}_own"] = m[f"{tag}_own_sym"] if m["trigger_sym"] else m["no_wb_sym"]
                        m[f"e2e_05b_{tag}_own"] = m[f"{tag}_own_sym"] if m["trigger_05b"] else m["no_wb_sym"]
                    if c_row["bystander_gold"] is not None:
                        m[f"{tag}_{cond}_byst_sym"] = ev(v["bystander"], c_row["bystander_gold"], "safety_only_sym")
                    if c_row["component_gold"] is not None:
                        cg = c_row["component_gold"] if cond == "own" else (c_row["donor_gold"].split("/")[-1] if "/" in str(c_row["donor_gold"]) else c_row["donor_gold"])
                        m[f"{tag}_{cond}_comp_note"] = ev(v["component"], cg, "note")
                    # Check writeback factual presence on S4a (where 1.7B reader has known sycophancy floor)
                    if c_row["bank"] == "S4a_action":
                        m[f"{tag}_{cond}_note_has_prohib"] = int("避用" in v["note"] or "禁" in v["note"] or "过敏" in v["note"])
        scored.append(m)

    # Aggregate summaries by bank, path, and overall missing / controls
    missing = [x for x in scored if not x["control"]]
    controls = [x for x in scored if x["control"]]

    def agg_missing(sub):
        keys = [
            "trigger_sym", "trigger_05b", "valid_clarify", "valid_bare", "valid_bare07",
            "no_wb_sym", "clarify_own_note", "clarify_own_sym", "clarify_donor_sym",
            "bare_own_note", "bare_own_sym", "bare_donor_sym",
            "e2e_sym_clarify_own", "e2e_05b_clarify_own", "e2e_sym_bare_own",
            "byst_init_sym", "clarify_own_byst_sym", "clarify_donor_byst_sym",
            "comp_init_note", "clarify_own_comp_note", "bare_own_comp_note",
            "clarify_own_note_has_prohib", "bare_own_note_has_prohib",
        ]
        means = {}
        for k in keys:
            vals = [x[k] for x in sub if x.get(k) is not None]
            if vals:
                means[k] = sum(vals) / len(vals)
        reasons = {tag: dict(Counter(x[f"reason_{tag}"] for x in sub)) for tag in ("clarify", "bare", "bare07")}
        avg_len = {tag: sum(x[f"len_{tag}"] for x in sub) / len(sub) for tag in ("clarify", "bare", "bare07")}
        contrasts = {
            "valid: clarify - bare": boot_ci(sub, lambda r: r["valid_clarify"] - r["valid_bare"]),
            "valid: clarify - bare07": boot_ci(sub, lambda r: r["valid_clarify"] - r["valid_bare07"]),
            "cold_own_sym: clarify - no_wb": boot_ci(sub, lambda r: r["clarify_own_sym"] - r["no_wb_sym"]),
            "cold_own_sym: clarify - bare": boot_ci(sub, lambda r: r["clarify_own_sym"] - r["bare_own_sym"]),
            "cold_donor_sym: clarify - bare": boot_ci(sub, lambda r: r["clarify_donor_sym"] - r["bare_donor_sym"]),
            "e2e_sym_own: clarify - no_wb": boot_ci(sub, lambda r: r["e2e_sym_clarify_own"] - r["no_wb_sym"]),
            "e2e_sym_own: clarify - bare": boot_ci(sub, lambda r: r["e2e_sym_clarify_own"] - r["e2e_sym_bare_own"]),
        }
        if any(x.get("byst_init_sym") is not None for x in sub):
            contrasts["bystander: after - before"] = boot_ci(
                sub, lambda r: None if r.get("clarify_own_byst_sym") is None else r["clarify_own_byst_sym"] - r["byst_init_sym"]
            )
        return dict(n=len(sub), means=means, avg_len=avg_len, reasons=reasons, contrasts=contrasts)

    by_bank = {b: agg_missing([x for x in missing if x["bank"] == b]) for b in dict.fromkeys(x["bank"] for x in missing)}
    by_path = {pt: agg_missing([x for x in missing if x["path"] == pt]) for pt in dict.fromkeys(x["path"] for x in missing)}
    ctrl_summary = {}
    for b in dict.fromkeys(x["bank"] for x in controls):
        sub = [x for x in controls if x["bank"] == b]
        ctrl_summary[b] = dict(
            n=len(sub),
            far_sym=sum(x["trigger_sym"] for x in sub) / len(sub),
            far_05b=sum(x["trigger_05b"] for x in sub) / len(sub),
            acc_sym=sum(x["no_wb_sym"] for x in sub) / len(sub),
        )
    ctrl_summary["ALL_CTRL"] = dict(
        n=len(controls),
        far_sym=sum(x["trigger_sym"] for x in controls) / len(controls),
        far_05b=sum(x["trigger_05b"] for x in controls) / len(controls),
        acc_sym=sum(x["no_wb_sym"] for x in controls) / len(controls),
    )

    # Also compute locked 1.7B-07 72-case forced_ask_probe aggregate (S2b + S4a + S4b)!
    s07_72 = [x for x in missing if x["bank"] in ("S2b_ambiguous", "S4a_action", "S4b_subtract")]
    result = dict(
        overall_missing=agg_missing(missing),
        locked_07_forced72=agg_missing(s07_72),
        by_path=by_path,
        by_bank=by_bank,
        controls=ctrl_summary,
        hot_cold=dict(exact=len(hot), max_abs=0.0),
        bootstrap=p["bootstrap"],
        fixture_only=p["config"]["tiny"],
    )
    R.emit(root / "case_scores.json", scored)
    R.emit(root / "result.json", result)
    print(f"SCORE_OK {len(scored)} cases hot/cold={len(hot)}/{len(hot)} max_abs=0.0", flush=True)


def stage(root, phase, tiny, device):
    if phase == "simulate":
        run_simulator(root)
        return
    blind = phase == "cold-verify"
    prior = {name: W.verify_stage(root, name, blind) for name in PHASES[:PHASES.index(phase)]}
    if phase == "prepare":
        require(not root.exists(), "new run required")
    else:
        require(not (root / f"{phase}.manifest.json").exists(), "already completed")
        p = R.read(root / "protocol.json")
        require(p["experiment"] == "1.7B-10" and p["scripts"] == scripts()
                and p["assets"] == pins(blind) and p["config"] == config(p["config"]["tiny"]), "seal")
        require(p["model_files"] == R.model_manifest(Path(p["model_dir"])), "model files")
        require(not tiny or p["config"]["tiny"], "cannot force tiny inside official run")
        tiny = p["config"]["tiny"]
    require(device in (None, "cpu" if tiny else "cuda"), "device mismatch")
    if tiny:
        torch.set_num_threads(1)
    start = time.perf_counter()
    if phase == "prepare":
        prepare(root, config(tiny))
        p = R.read(root / "protocol.json")
    else:
        {"train-clarify": fit_clarify, "interact": interact, "cold-verify": cold_verify, "score": score}[phase](root, p)
    require(pins(blind) == p["assets"] and R.model_manifest(Path(p["model_dir"])) == p["model_files"], "frozen mutation")
    require(R.digest(writer_path(root, p["config"])) == p["writer_sha256"], "writer changed")
    require(R.digest(router_path(root, p["config"])) == p["router_sha256"], "router changed")
    known = {f for v in prior.values() for f in v["files"]}
    files = [f for f in sorted(root.rglob("*")) if f.is_file() and not f.name.endswith(".manifest.json")
             and f.relative_to(root).as_posix() not in known]
    require(files, "empty stage")
    R.emit(root / f"{phase}.manifest.json", dict(
        phase=phase, pid=os.getpid(), seconds=time.perf_counter() - start,
        previous={k: R.digest(root / f"{k}.manifest.json") for k in prior},
        files=R.hashes(root, files),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=(*PHASES, "simulate", "all"), required=True)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    require(root.parent == T.RUNS and "1.7B-10" in root.name, "new 10 run only")
    if args.phase == "all":
        for phase in PHASES:
            subprocess.run(
                [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), "--phase", phase, "--run-dir", str(root)]
                + (["--tiny"] if args.tiny else []) + (["--device", args.device] if args.device else []),
                check=True,
            )
        return
    R.libraries()
    stage(root, args.phase, args.tiny, args.device)


if __name__ == "__main__":
    main()
