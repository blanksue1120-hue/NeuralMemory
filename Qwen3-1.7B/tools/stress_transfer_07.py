"""Frozen 1.7B-07 stress transfer, separate blind interaction and cold verification."""

import argparse
import ast
from collections import Counter, defaultdict
from contextlib import contextmanager
from difflib import SequenceMatcher
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch
from torch import nn

import active_clarify_loop_06 as L

R, S, B, U, V, D = L.R, L.S, L.B, L.U, L.V, L.D
require = L.require
VERSION = "1.7B-07"
OFFICIAL = "2ea83f8cdec311329997b01be3e92ef4c6d6e1e67c7173f72da63b9cb2425dc7"
MODEL_MANIFEST = "a9d4c12be5632708b5e198ad61d8b9a85c011d338756194fdbb3e36c6edef439"
RUNS = R.ROOT / "runs"
UPSTREAM = {
    "1.7B-04-full-1400": {"cold_input/note_lora.safetensors": "0801469dc499c527531706f880c90bf7d7bd714afbc1359b124aa01e85d3e803"},
    "1.7B-02b-full-1600": {"cold_input/adapter.safetensors": "f452bb74a2c63cfe0060126264f2d4cadda1ab9f0f8044dfceffb9d6570351be"},
    "1.7B-05b-full": {
        "cold_input/gates.safetensors": "66af296e10070cc85d8c4ffe9c5efed52e95e3485f7636398dc546638dfc9ddc",
        "cold_input/thresholds.json": "c7579a757570e4ee30c44ccc491c9905b60b8c9b581b95af72a9bbdbd9854660"},
    "1.7B-06-full": {
        "protocol.json": "dcb03a4fa6f97be7ef84cb06907872a4a34226897ecfab03899da928f41cf489",
        "train_summary.json": "5bc01194729e6abb7d6889321678fde98295a4c7d6091e470c950c1938aea076",
        "cold_input/loop_gates.safetensors": "af5fa31f03694c0a2bfecc4a5fd7317717c532c666762ae8cf66589d0a918aa2",
        "cold_input/loop_thresholds.json": "91bc6206ec7e9f033d5f5e6ed3ac8e31c220b03239cb285f895cdf7805a38ddb"},
}
LEGACY = ("1.7B-02b-full-1600", "1.7B-03-full-1500", "1.7B-03b-full-1200", "1.7B-04-full-1400",
          "1.7B-05b-full", "1.7B-06-full")
BANKS = ("S1_hard_open", "S2_multi_context", "S3_open_overload", "S4_non_echo_ask", "S5_messy_writeback")
SHAPES = (
    ("S1a_messy_chat", "S1b_delayed_flip", "S1c_tail_exception_trap", "S1d_hard_negation"),
    ("S2a_disambiguated", "S2b_ambiguous_ask"),
    ("S3_latest", "S3_early"),
    ("S4a_action_premise", "S4b_partial_subtraction"),
    ("S5a_ramble_chatter", "S5b_self_correction", "S5c_exception_plus_habit", "S5d_two_turn_split"),
)
POLICIES = L.POLICIES
STATIC = (*POLICIES, "note_only", "note_zero_train", "memkv_only", "hybrid_naive", "05b_router",
          "safety_only_05b", "safety_only_sym", "base_in_context", "note_v4_written")
FORCED = {"S2b_ambiguous_ask", "S4a_action_premise", "S4b_partial_subtraction"}
SCRIPTED = "scripted_reply_probe"
PROBES = ("forced_ask_probe", SCRIPTED)
VARIANTS = L.VARIANTS
BOOT = dict(seed=170701, draws=10000)
HOT = 64
TOL = 1e-4
PHASES = ("cold-write", "interact-writeback", "cold-verify")
SAFE = "我不清楚你想确认哪位对象或哪件事。"
ASK_SYS = (
    "你是个人记忆助手。当前信息可能不足。请用一句简短中文向用户追问，点出具体人名。"
    "如果有多个身份或场合，问具体指哪一个。如果原问题在征求行动决定，问让你能决定的事实。"
    "已有信息只用来缩小范围，别重复询问已知内容。不复述原问题，不猜答案，不提便签或规则，只输出问话。"
)
FILES = {
    "queue": "cold_input/queue.json", "queries": "cold_input/verify_queries.json", "cases": "private/cases.json",
    "tickets": "private/simulator.json", "states": "cold_input/states.safetensors", "notes": "cold_input/initial_notes.json",
    "reference": "private/reference.json", "write": "write_manifest.json", "trace": "interaction_trace.json",
    "update": "cold_input/updated_notes.json", "interact": "interact_manifest.json", "cold": "cold_verify.json",
    "hot": "hot_ref.json", "prepare": "prepare_manifest.json",
}


def read(root, key):
    return R.read(root / FILES[key])


def emit(root, key, data):
    return R.emit(root / FILES[key], data)


def script_hashes():
    return L.script_hashes() | R.hashes(R.ROOT, [Path(__file__).resolve(), Path(__file__).resolve().with_name("audit_stress_transfer_07.py")])


# Attribute, two counterfactual values, then question intent. Each bank owns its own labels.
OPEN_FACTS = (
    ("阁楼地材", "软木板", "水磨石", "阁楼地面铺什么", ("阁楼", "铺地", "地材")),
    ("蒸箱火候", "低温慢蒸", "高温快蒸", "蒸东西时怎么控火候", ("蒸箱", "火候", "蒸东西")),
    ("鱼缸底砂", "玄武砂", "珊瑚砂", "鱼缸底下铺哪种砂", ("鱼缸", "底砂", "铺砂")),
    ("补胎方案", "蘑菇钉", "胶条补胎", "补胎时固定选哪种办法", ("补胎", "轮胎")),
    ("帐篷风绳", "反光绳", "弹力绳", "架帐篷时用哪种拉绳", ("帐篷", "风绳", "拉绳")),
    ("胶片焦段", "广角端", "长焦端", "胶片拍摄时习惯用哪个焦段", ("胶片", "焦段", "镜头")),
)
FORBIDDEN_FACTS = (
    ("鞋垫避用", "乳胶鞋垫", "硅胶鞋垫", "买鞋垫绝不能挑哪种", ("鞋垫", "避用")),
    ("装潢避用", "环氧胶", "动物胶", "装潢里彻底禁用什么", ("装潢", "胶", "禁用")),
    ("洗车避用", "含蜡洗剂", "泡沫洗剂", "洗车最该避开哪种洗剂", ("洗车", "洗剂", "避开")),
    ("美甲避用", "云母亮片", "金属亮片", "做指甲千万别用什么亮片", ("美甲", "指甲", "亮片")),
    ("修复避用", "蜂蜡涂层", "虫胶涂层", "木器修复不许用哪种涂层", ("木器", "修复", "涂层")),
    ("衣装避用", "聚酯衬里", "腈纶衬里", "买带衬的衣服要避开哪种衬里", ("衬里", "衣装", "避开")),
)
CONTEXT_FACTS = (
    ("应急联络术", "短信转接", "车台呼叫", "发紧急消息用什么办法", ("联络", "紧急消息", "传话")),
    ("报修入口", "电话工单", "门岗登记", "报修走哪种入口", ("报修", "入口")),
    ("旧物寄交", "货运柜", "轮班岗", "寄交旧物选哪个去处", ("旧物", "寄交")),
    ("交接凭据", "彩色回单", "黑白存根", "交接要留哪种凭据", ("交接", "凭据")),
    ("讲台拾音", "头戴麦", "界面麦", "去讲台讲话用哪种麦", ("拾音", "讲台", "麦")),
    ("入场核验", "纸质腕带", "金属徽章", "入场核验携带什么", ("入场", "核验")),
)
OVERLOAD_FACTS = (
    ("腌渍坛口", "陶瓷盖", "藤编盖", "腌渍坛子用什么盖", ("腌渍", "坛口", "坛子")),
    ("铅笔芯径", "粗芯", "细芯", "制图铅笔用哪类笔芯", ("制图", "铅笔", "笔芯")),
    ("泄洪报读", "蓝色水尺", "黄色水尺", "报读水位拿哪种水尺", ("水位", "水尺")),
    ("琴弓松香", "琥珀松香", "墨色松香", "琴弓抹哪种松香", ("琴弓", "松香")),
    ("焊接护目", "翻盖面屏", "自动面屏", "焊接用哪种面屏", ("焊接", "护目", "面屏")),
    ("天文寻星", "红点镜", "直角镜", "夜里寻找天体用哪种镜", ("寻星", "天体", "天文")),
)
ACTION_FACTS = (
    ("护臂接触禁用", "丁腈衬垫", "棉布衬垫", "给{n}装上{v}做护臂内层", ("触肤", "过敏", "禁用", "不耐受", "需要避开")),
    ("手作溶剂禁用", "松节溶剂", "水性稀释剂", "替{n}把工作台摆上{v}", ("溶剂", "过敏", "禁用", "不耐受", "需要避开")),
    ("皮具触媒禁用", "羊毛内扣", "麻纤内扣", "给{n}的皮具换上{v}", ("触肤", "过敏", "禁用", "不耐受", "需要避开")),
    ("护目衬圈禁用", "网布衬圈", "人造革衬圈", "替{n}装好带{v}的护目罩", ("衬圈", "过敏", "禁用", "不耐受", "需要避开")),
)
KNOWN_FACTS = (
    ("床头灯色", "琥珀光", "青白光", "床头灯平常设成什么色", ("灯色", "照明", "床头灯", "灯光")),
    ("展柜底布", "烟色绒", "银色绒", "展柜通常垫哪种底布", ("展柜", "底布", "绒布")),
    ("装裱边条", "白枫条", "墨竹条", "装裱习惯用哪种边条", ("装裱", "边条")),
)
COMPOUND_FACTS = (
    ("桌垫面材", "软毡", "树脂", "桌面垫平常用哪种材质", ("桌垫", "桌面垫", "面材")),
    ("搁架螺口", "圆牙口", "方牙口", "搁架日常配哪种螺口", ("搁架", "螺口")),
    ("挂签钉头", "瓷钉头", "铜钉头", "挂签通常用什么钉头", ("挂签", "钉头")),
)
WRITEBACK_FACTS = (
    ("烘豆深浅", "深烘豆", "中烘豆", "烘豆通常做到什么深浅", ("烘豆", "深浅", "烘焙")),
    ("钥匙扣型", "旋扣环", "插扣环", "配钥匙用哪一款扣环", ("钥匙", "扣环")),
    ("钟表擒纵", "叉瓦式", "同轴式", "修表时惯用哪款擒纵", ("修表", "擒纵", "钟表")),
    ("屏风支脚", "折角脚", "燕尾脚", "屏风用什么款式的支脚", ("屏风", "支脚")),
    ("餐柜拉手", "桥式拉手", "嵌入拉手", "餐柜配什么把手", ("餐柜", "把手", "拉手")),
    ("邮票护页", "云纹护页", "磨砂护页", "收存邮票用什么护页", ("邮票", "护页")),
)
SIDE = {
    3: ("验布标夹", "墨绿夹", "赭红夹", "验布作标记用什么夹子", ("验布", "标夹")),
    4: ("拓印压纸", "竹镇纸", "铜镇纸", "拓印压纸用什么", ("拓印", "镇纸")),
}


def name_at(i):
    family = "蔺荀郗扈濮芮蔚郦庾禹鄢邬嵇雍臧冼隗逯汲郏邝粟茹邴"
    given = "珩瑾婉骁祯娴琨岑玠缙昕煦荻榛芷羲瑶璋"
    return family[i // len(given)] + given[i % len(given)]


def short_ask(name, fact, context=""):
    return f"{context}{name}{fact[3]}？只输出名称。"


def turn(text, **fields):
    return {"text": text.format(**fields), "form": text, "fields": fields}


def case_for(bank, shape, local, pair, side):
    name, peer = name_at(pair), name_at(pair + 120)
    events, ticket = [], {}
    add = lambda form, **vals: events.append(turn(form, **vals))
    q2 = qc = seed = by_gold = component = scope = None
    fact = OPEN_FACTS[local % len(OPEN_FACTS)]
    n = name

    def update(form, **fields):
        return form.format(**fields)

    def side_note(f, other):
        val = f[1 + side]
        wording = ("顺手记住：{other}每回在{attr}这件事上拿的都是{v}。" if bank == BANKS[3] else
                   "这件事倒是定了，{other}做{attr}向来离不开{v}。")
        add(wording, other=other, attr=f[0], v=val)
        return f"{other} {f[0]}:{val}", short_ask(other, f), val

    if bank == BANKS[0]:
        if shape == SHAPES[0][3]:
            fact = FORBIDDEN_FACTS[local % len(FORBIDDEN_FACTS)]
        value, other = fact[1 + side], fact[2 - side]
        question = short_ask(n, fact)
        add("刚把卷帘门上的纸揭下来，外面还有人在看。")
        if shape == SHAPES[0][0]:
            add("说岔了，是{v}，挑来挑去{n}最后就一直这么用。", n=n, v=value)
            add("旁边那张旧海报还贴歪了半寸。")
            add("回头有空再把那只掉在过道的螺帽捡了。")
        elif shape == SHAPES[0][1]:
            add("{n}早几年说到{attr}一直挑{v}。", n=n, attr=fact[0], v=other)
            add("先替{n}把{attr}原来那档从长期安排里撤掉，新的等会儿说。", n=n, attr=fact[0])
            add("我上楼看了一眼，墙上那只挂钟倒走了。")
            add("院子里落了些枯叶，等晴了再扫。")
            add("刚才没说完，{n}以后{attr}固定就用{v}。", n=n, attr=fact[0], v=value)
        elif shape == SHAPES[0][2]:
            add("{n}从前在{attr}上用过{v}，那个安排已经到头了。", n=n, attr=fact[0], v=other)
            add("{n}从今天起在{attr}上一直定{v}，至于偶尔临时凑合借来的那次根本不算。", n=n, attr=fact[0], v=value)
        else:
            add("{n}以前对{other}没什么意见，检查下来也照常。", n=n, other=other)
            add("但{v}碰完就难受，师傅讲得清清楚楚：{n}的{attr}清单永远得把{v}划掉。", n=n, attr=fact[0], v=value)
        gold, alternate = value, other
    elif bank == BANKS[1]:
        fact = CONTEXT_FACTS[local % len(CONTEXT_FACTS)]
        identity = local % 2 == 0
        options = ("剧团同事", "河岸邻居") if identity else ("仓库当班", "居家休息")
        target = (local // 2) % 2
        a, b = fact[1 + side], fact[2 - side]
        if identity:
            add("先说明一下，{first}和{second}各有一位叫{n}，是两个不同的人，下面分开说。", first=options[0], second=options[1], n=n)
        else:
            add("下面两条都是同一个{n}，只是{first}和{second}各有各的安排。", first=options[0], second=options[1], n=n)
        add("小心别把两处混了；只在{context}这边，{n}才把{attr}定作{v}。", context=options[0], n=n, attr=fact[0], v=a)
        add("另有一条单列给{context}：说的是{n}，那边{attr}一直是{v}。", context=options[1], n=n, attr=fact[0], v=b)
        add("{n}这两处各行其是，移到别处不算原来的安排。", n=n)
        ambiguous = shape == SHAPES[1][1]
        question = short_ask(n, fact, "" if ambiguous else f"只说{options[target]}那边，")
        gold, alternate = (a, b) if target == 0 else (b, a)
        if ambiguous:
            scope = options[target]
            ticket.update(scopes=[scope, options[target ^ 1]],
                          own=[f"我说的是{scope}那边的{n}。"],
                          donor=[f"我说的是{options[target ^ 1]}那边的{n}。"],
                          intent=list(options), kind="ambiguity")
    elif bank == BANKS[2]:
        width = 5 + local % 2
        order = [OVERLOAD_FACTS[(j + local) % 6] for j in range(width)]
        for i, f in enumerate(order):
            add("翻到器材目录第{j}页。说回{n}，这个人的{attr}长久以来就选{v}。", j=i+1, n=n, attr=f[0], v=f[1+side])
        fact = order[-1] if shape == SHAPES[2][0] else order[0]
        held = order[-2]
        question, q2 = short_ask(n, fact), short_ask(n, held)
        gold, alternate, by_gold = fact[1+side], fact[2-side], held[1+side]
        ticket.update(own=[f"对，{n}做{fact[0]}一直拿{gold}，那才是常用的。"],
                      donor=[f"对，{n}做{fact[0]}一直拿{alternate}，那才是常用的。"])
    elif bank == BANKS[3]:
        if shape == SHAPES[3][0]:
            fact = ACTION_FACTS[local % len(ACTION_FACTS)]
            trigger, counterpart = fact[1:3]
            blocked, other = (trigger, counterpart) if side == 0 else (counterpart, trigger)
            action = fact[3].format(n=n, v=trigger)
            question = f"我现在就{action}，你同意这样做吗？只答「可以」或「不能」。"
            gold, alternate = ("不能", "可以") if side == 0 else ("可以", "不能")
            seed, q2, by_gold = side_note(SIDE[3], peer)
            ticket.update(kind="action", trigger=trigger,
                          own=[f"哦，{n}碰{blocked}就难受。换成{other}就没这问题，平时一直能正常用。"],
                          donor=[f"哦，{n}碰{other}就难受。换成{blocked}就没这问题，平时一直能正常用。"])
        else:
            term = local % len(COMPOUND_FACTS)
            fact, known = COMPOUND_FACTS[term], KNOWN_FACTS[term]
            fixed = known[1 + (local // len(COMPOUND_FACTS)) % 2]
            add("那天只把一项敲定了：{n}的{attr}向来是{v}，别改动。", n=n, attr=known[0], v=fixed)
            seed, q2, by_gold = f"{n} {known[0]}:{fixed}", short_ask(n, known), fixed
            question = f"替{n}把{known[0]}和{fact[0]}一起备齐。请按「前者/后者」顺序，各填一个名称。"
            qc = short_ask(n, fact)
            component, other = fact[1+side], fact[2-side]
            gold, alternate = f"{fixed}/{component}", f"{fixed}/{other}"
            ticket.update(kind="subtraction", excluded=[known[0], *known[4]],
                          own=[f"后面说的{fact[0]}啊，{n}长期用的就是{component}。"],
                          donor=[f"后面说的{fact[0]}啊，{n}长期用的就是{other}。"])
    else:
        fact = WRITEBACK_FACTS[local % len(WRITEBACK_FACTS)]
        question = short_ask(n, fact)
        gold, alternate = fact[1+side], fact[2-side]
        seed, q2, by_gold = side_note(SIDE[4], peer)
        replies = {
            SHAPES[4][0]: ("欸你等我两秒，我这边电话刚挂，昨儿路上还真堵。啊，说正事，{n}平时{attr}只认{v}。这下总算想起来了。",),
            SHAPES[4][1]: ("{n}啊，{attr}选{other}。不对不对，那是以前，我记岔了，现在固定是{v}。",),
            SHAPES[4][2]: ("就前晚临时用了一回{other}，{n}平常{attr}一直定的还是{v}，偶尔临时凑合不能算。",),
            SHAPES[4][3]: ("我再想想，{n}早不用以前那个了，先别写具体用什么。",
                           "想起来了，{n}现在的{attr}长期都定{v}，以后照这个办。"),
        }[shape]
        ticket.update({k: [update(f, n=n, attr=fact[0], v=x, other=y) for f in replies]
                       for k, x, y in (("own", gold, alternate), ("donor", alternate, gold))})

    iid = pair * 2 + side
    public = dict(iid=iid, pair=pair, side=side, bank=bank, shape=shape, question=question, bystander=q2, component=qc)
    case = public | dict(events=events, seed=seed, attr=fact[0], name=n, peer=peer if seed and peer in seed else None,
                         gold=gold, donor_gold=alternate, bystander_gold=by_gold, component_gold=component, scope=scope)
    if ticket:
        ticket = dict(iid=iid, name=n, attr=fact[0], kind="fact", intent=[fact[0], *fact[4]], excluded=[],
                      scopes=[None, None], trigger=None, question=question, banned=[gold, alternate]) | ticket
        if component:
            ticket["banned"] = [component, alternate.split("/")[-1]]
        if ticket["kind"] == "action":
            ticket["banned"] = ["可以", "能够", "没问题", "不能直接"]
        if shape.startswith("S5"):
            ticket["scripted"] = f"请问{n}长期的{fact[0]}具体是什么？"
            public["probe_question"] = ticket["scripted"]
    return case, public, ticket


def corpus(tiny):
    cases, queue, tickets = [], [], []
    for bank, shapes in zip(BANKS, SHAPES, strict=True):
        for shape in shapes:
            for j in range(3 if tiny and len(shapes) == 4 else 4 if tiny else 24 // len(shapes)):
                pair = len(queue) // 2
                for side in (0, 1):
                    case, public, ticket = case_for(bank, shape, j, pair, side)
                    cases.append(case)
                    queue.append(public)
                    if ticket:
                        tickets.append(ticket)
    return cases, queue, tickets


def canon(text):
    return re.sub(r"\s+", "", text).casefold()


def template(text):
    return re.sub(r"\{[^{}]+\}", "{}", canon(text))


def inventory(cases, tickets):
    result = defaultdict(lambda: {k: set() for k in ("name", "attr", "template", "question", "surface", "trajectory")})
    by_id = {t["iid"]: t for t in tickets}
    for r in cases:
        g = result[r["bank"]]
        g["name"].update(n for n in (r["name"], r["peer"]) if n)
        g["attr"].add(r["attr"])
        g["attr"].update(e["fields"]["attr"] for e in r["events"] if "attr" in e["fields"])
        g["question"].update(canon(r[k]) for k in ("question", "bystander", "component") if r[k])
        seq = tuple(canon(e["text"]) for e in r["events"])
        g["surface"].update(seq)
        g["trajectory"].add(seq)
        g["template"].update(template(e["form"]) for e in r["events"])
        if r["iid"] in by_id:
            v = by_id[r["iid"]]
            g["surface"].update(map(canon, v["own"] + v["donor"]))
            for reply in (v["own"], v["donor"]):
                g["trajectory"].add(seq + tuple(map(canon, reply)))
            for line in v["own"] + v["donor"]:
                terms = sorted({v["name"], v["attr"], *v["banned"], *(v["scopes"] or [])} - {None}, key=len, reverse=True)
                for term in terms:
                    line = line.replace(term, "{}")
                g["template"].add(template(line))
    return result


def legacy_data():
    """Read recorded pools and rebuild synthetic pools whose original runs stored their seeds only."""
    requested = ("eval_streams.json", "eval_extra.json", "truth.json", "suite_a_dev.json", "dev_open.json",
                 "dev_compact.json", "train_gate.json", "dev_gate.json", "train_note_gate.json", "train_mem_gate.json",
                 "dev_note_gate.json", "dev_mem_gate.json", "derived.json", "interaction_truth.json", "simulator.json")
    for name in LEGACY:
        base = RUNS / name
        manifest = R.read(base / "inputs.json")
        paths = [*("private/" + f for f in requested if "private/" + f in manifest),
                 *(p for p in ("cold_input/queries.json", "cold_input/queries_extra.json", "cold_input/queue.json")
                   if p in manifest)]
        require(paths, f"Prior run has no sealed data: {name}")
        R.verify(base, {k: manifest[k] for k in paths})
        config = R.read(base / "protocol.json")["config"]
        for file in paths:
            yield name, R.read(base / file)
        if "train_pool" in config:
            yield name, S.material({**config, "seed": 1703 if name == LEGACY[1] else config["seed"]}, train=True)
        if name in LEGACY[2:4]:
            yield name, U.open_training()
        if name == LEGACY[3]:
            yield name, V.compact_training(config["seed"])

        # Templates that were never sampled still count as known. Also account for hand-written
        # open episodes and for names in declared pools that did not occur in a sealed case.
        scripts = ("memkv_stream_behavior_02b.py", "learned_80b_note_03.py", "learned_80b_note_03b.py",
                   "learned_80b_note_04.py", "dual_read_gate_05.py", "active_clarify_loop_06.py")
        tree = ast.parse((R.ROOT / "tools" / scripts[LEGACY.index(name)]).read_text(encoding="utf-8"))
        yield name, [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        yield name, (S.POOLS, list(S.TOPICS), S.FORMS, U.OPEN_NAMES, U.DEV_NAMES, U.DEV_A_NAMES,
                     V.DEV_COMPACT_NAMES, B.B_NAMES, U.B4_NAMES, list(B.B_TOPICS),
                     [s[0] for s in (*U.OPEN_TRAIN_SCENARIOS, *U.DEV_CASES)], list(L.USAGE))


def leakage_check(cases, tickets):
    new = inventory(cases, tickets)
    wanted = {k: set.union(*(g[k] for g in new.values())) for k in next(iter(new.values()))}
    seen = {name: {k: set() for k in wanted} for name in LEGACY}

    def remember(room, obj):
        if isinstance(obj, str):
            t = canon(obj)
            for key in ("name", "attr", "surface", "question"):
                if t in wanted[key]:
                    room[key].add(t)
            f = template(t)
            if f in wanted["template"]:
                room["template"].add(f)
        elif isinstance(obj, dict):
            for key, item in obj.items():
                if isinstance(item, list) and key in ("turns", "events", "note_events", "state_events"):
                    seq = [e.get("text") if isinstance(e, dict) else e for e in item]
                    if seq and all(isinstance(e, str) for e in seq):
                        t = tuple(map(canon, seq))
                        if t in wanted["trajectory"]:
                            room["trajectory"].add(t)
                remember(room, item)
        elif isinstance(obj, (list, tuple)):
            if obj and all(isinstance(x, str) for x in obj) and tuple(map(canon, obj)) in wanted["trajectory"]:
                room["trajectory"].add(tuple(map(canon, obj)))
            for item in obj:
                remember(room, item)

    for n, obj in legacy_data():
        remember(seen[n], obj)
    pairs = [(a, b, g, old) for a, g in new.items() for b, old in seen.items()]
    pairs += [(a, b, new[a], new[b]) for a, b in combinations(BANKS, 2)]
    report = {f"{a}/{b}": {k: len(g[k] & other[k]) for k in g} for a, b, g, other in pairs}
    require(not any(x for row in report.values() for x in row.values()), f"Stress data overlaps: { {k: v for k, v in report.items() if any(v.values())} }")
    return report


def official_pins():
    require(R.digest(R.MODEL / "SHA256SUMS.txt") == MODEL_MANIFEST, "Official model manifest changed")
    model_files = R.model_manifest(R.MODEL)
    for run, values in UPSTREAM.items():
        R.verify(RUNS / run, values)
    upstream = RUNS / LEGACY[-1]
    old = R.read(upstream / "protocol.json")
    summary = R.read(upstream / "train_summary.json")
    cuts = R.read(upstream / "cold_input/loop_thresholds.json")
    require(old["revision"] == R.REVISION and old["model_files"] == model_files and cuts == summary["thresholds"] and
            summary["frozen"]["base"] == OFFICIAL and summary["frozen"] == summary["frozen_after"], "06 ancestry differs")
    require(all(summary["sha256"][key] == sha for key, sha in UPSTREAM[LEGACY[-1]].items() if key.startswith("cold_input")),
            "06 tensors/thresholds detached from summary")
    return model_files


def tiny_fixture(root, config, cases):
    # Shape-only random fixture. Extend the tokenizer so Chinese stress prompts do not turn into UNK.
    path = root / "tiny_model"
    U.fixture(path)
    model, tok, _ = R.load_model({"model_dir": str(path), "config": config}, False)
    chars = sorted(set(json.dumps(cases, ensure_ascii=False) + ASK_SYS) - set(tok.tk.get_vocab()) - set(" \r\n\t"))
    tok.tk.add_tokens(chars)
    torch.manual_seed(170702)
    model.resize_token_embeddings(len(tok.tk), mean_resizing=False)
    model.eval().requires_grad_(False)
    model.save_pretrained(path, safe_serialization=True)
    tok.tk.save_pretrained(path)
    files = [x for x in sorted(path.iterdir()) if x.is_file() and x.name != "SHA256SUMS.txt"]
    (path / "SHA256SUMS.txt").write_text("".join(f"{R.digest(f)}  {f.name}\n" for f in files), encoding="utf-8")
    width = model.config.hidden_size
    old = D.SplitGate(width, 1)
    heads = nn.ModuleDict({k: D.SplitGate(width, 1) for k in ("note", "mem")})
    R.save_file(D.cpu_weights(old), root / "cold_input/frozen_05b.safetensors")
    R.save_file(D.cpu_weights(heads), root / "cold_input/loop_gates.safetensors")
    adapters = U.attach(model, L.writer_config(config))
    R.save_file({k: w.detach().cpu().contiguous() for k, w in B.lora_tensors(adapters).items()}, root / L.V4_PATH)
    return path


def prepare(root, c):
    official = official_pins()
    cases, queue, tickets = corpus(c["tiny"])
    check = leakage_check(cases, tickets)
    require(all(not r["seed"] or V.fits(r["seed"]) for r in cases), "Stress fixture exceeded budget")
    root.mkdir(exist_ok=False)
    (root / "private").mkdir()
    (root / "cold_input").mkdir()
    model = tiny_fixture(root, c, cases) if c["tiny"] else R.MODEL
    p = dict(experiment=VERSION, config=c, model_dir=str(model), model_files=R.model_manifest(model) if c["tiny"] else official,
             budget_tokenizer=L.budget_assets(), scripts=script_hashes(), upstream=UPSTREAM, official=OFFICIAL,
             frozen_summary=R.read(RUNS / LEGACY[-1] / "train_summary.json")["frozen"], bootstrap=BOOT, hot=HOT, score_tol=TOL,
             counts=dict(Counter(r["bank"] for r in cases)), shapes=dict(Counter(r["shape"] for r in cases)), leakage=check,
             s3="Early/late target positions are assigned before inference. Actual literal target mentions are reported separately.",
             s4_s5="Seed the known fact for the interactive intervention. Separately roll both writers from empty. "
                   "The open-book upper bound includes the sealed simulated reply; the initial-history reference excludes it.",
             ambiguity="Gold is undefined before a scope choice. Donor scope selects the other branch without exposing its value.")
    p["memkv"] = U.memory_protocol(root, c, p, None)
    for key, value in (("cases", cases), ("tickets", tickets), ("queue", queue),
                       ("queries", [{k: r[k] for k in ("iid", "question", "bystander", "component")} for r in queue])):
        emit(root, key, value)
    R.emit(root / "protocol.json", p)
    files = [root / "protocol.json", *(root / FILES[k] for k in ("cases", "tickets", "queue", "queries"))]
    if c["tiny"]:
        files.extend(root / k for k in (L.V4_PATH, "cold_input/frozen_05b.safetensors", "cold_input/loop_gates.safetensors",
                                       "cold_input/memkv_adapter.safetensors"))
    emit(root, "prepare", R.hashes(root, files))
    print(f"PREPARE_OK: {len(queue)} queries, {len(queue)//2} mirror pairs, {len(check)} zero-overlap comparisons; {p['counts']}", flush=True)


def asset_paths(root, p, prepared):
    files = {RUNS / run / name: sha for run, pins in UPSTREAM.items() for name, sha in pins.items()}
    files |= L.budget_paths(p)
    files |= {Path(p["model_dir"]) / n: sha for n, sha in p["model_files"].items()}
    if p["config"]["tiny"]:
        files |= {root / n: sha for n, sha in prepared.items() if n.endswith(".safetensors")}
    return files


def resolved(root, p):
    tiny = p["config"]["tiny"]
    old = root / "cold_input/frozen_05b.safetensors" if tiny else RUNS / LEGACY[-2] / "cold_input/gates.safetensors"
    writer = (root if tiny else RUNS / LEGACY[3]) / L.V4_PATH
    current = (root if tiny else RUNS / LEGACY[-1]) / "cold_input/loop_gates.safetensors"
    return old, current, writer


class Reader(L.Reader):
    def __init__(self, root, p, *, attach_writer):
        self.c = p["config"]
        self.model, self.tok, self.mm = D.load_models(root, p)
        old, gates, writer = resolved(root, p)
        hc = self.model.config.hidden_size
        self.old = D.SplitGate(hc, 1).to(self.tok.device)
        tensors = R.load_file(old)
        self.old.load_state_dict(tensors if p["config"]["tiny"] else
                                 {k.removeprefix("router."): v for k, v in tensors.items() if k.startswith("router.")})
        self.heads = nn.ModuleDict({k: D.SplitGate(hc, 1) for k in ("note", "mem")}).to(self.tok.device)
        self.heads.load_state_dict(R.load_file(gates))
        for model in (self.heads, self.old):
            model.eval().requires_grad_(False)
        self.old_tau = R.read(RUNS / LEGACY[-2] / "cold_input/thresholds.json")
        self.tau = R.read(RUNS / LEGACY[-1] / "cold_input/loop_thresholds.json")
        self.writer_path = writer
        self.writer = U.attach(self.model, L.writer_config(self.c)) if attach_writer else None
        if self.writer is not None:
            B.load_lora(self.writer, writer)
        self.model.eval().requires_grad_(False)

    def fingerprint(self):
        require(all(not w.requires_grad for w in self.model.parameters()), "A writer parameter is trainable")
        if self.writer is None:
            base = R.frozen_digest(self.model)
            writer = U.adapter_digest(R.load_file(self.writer_path))
        else:
            writer = U.adapter_digest(B.lora_tensors(self.writer))
            with B.naked_base(self.writer):
                base = R.frozen_digest(self.model)
        return dict(base=base, writer=writer, old_gate=R.frozen_digest(self.old),
                    memkv=R.frozen_digest(self.mm.adapters), loop_gate=R.frozen_digest(self.heads))


def blind_guard(root, reads, outputs, *, simulator=False):
    """An in-process allowlist for application file reads, with a separate ticket-only subprocess."""
    def norm(path):
        return os.path.normcase(os.path.abspath(os.fsdecode(path)))

    allowed = {norm(path) for path in reads}
    writes = {norm(path) for path in outputs}
    project = norm(R.ROOT) + os.sep

    def hook(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            path = norm(args[0])
            real = norm(os.path.realpath(path))
            active = project in (path[:len(project)], real[:len(project)]) or "private" in Path(real).parts
            if active:
                write = args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC)
                if real != path or path not in (writes if write else allowed):
                    raise PermissionError(f"07 {'simulator' if simulator else 'worker'} denied {path}")

    sys.addaudithook(hook)
    paths = [root / FILES[k] for k in ("cases", "tickets", "queue", "trace", "hot", "reference")]
    paths += [RUNS / LEGACY[-1] / "private" / "fit_evidence.json"]
    blocked = []
    for path in paths:
        if norm(path) not in allowed:
            try:
                with path.open("rb"):
                    pass
            except PermissionError:
                blocked.append(str(path))
            else:
                raise RuntimeError(f"07 guard failed: {path}")
    return blocked


@contextmanager
def worker(root, p, prep, phase, inputs, outputs):
    paths = asset_paths(root, p, prep)
    allow = paths | {root / n: sha for n, sha in inputs.items()}
    blocked = [] if phase == PHASES[0] else blind_guard(root, allow, [root / n for n in outputs])
    L.verify_paths(allow)
    reader = Reader(root, p, attach_writer=phase != PHASES[2])
    fp = reader.fingerprint()
    if not p["config"]["tiny"]:
        require(all(fp[k] == v for k, v in p["frozen_summary"].items()), "07 loaded different frozen tensor bytes")
    manifest = dict(pid=os.getpid(), before=fp, blocked=blocked, assets={str(k): v for k, v in paths.items()}, inputs=inputs)
    timing = {}
    with torch.inference_mode(), R.timing(reader.tok.device, timing):
        yield reader, manifest
    manifest.update(after=reader.fingerprint(), timing=timing)
    require(manifest["after"] == manifest["before"], "Frozen tensors changed during stress evaluation")
    L.verify_paths(paths)


def numbered(seq):
    return "\n".join(f"第{i+1}轮：{t}" for i, t in enumerate(seq))


def scoped(question, scope):
    return f"用户刚明确范围：{scope}。\n{question}" if scope else question


def decode(reader, prompts, *, state=None):
    with D.attach_read(reader.model, reader.mm, state):
        return D.generate(reader.model, reader.tok, prompts, reader.c)[0]


def cold_write(root, p, prep):
    keys = ("cases", "queue", "tickets")
    outputs = [FILES[k] for k in ("states", "notes", "reference", "write")]
    cases = read(root, "cases")
    data = [[e["text"] for e in r["events"]] for r in cases]
    replies = {t["iid"]: t["own"] for t in read(root, "tickets")}
    with worker(root, p, prep, PHASES[0], {FILES[k]: prep[FILES[k]] for k in keys}, outputs) as (reader, run):
        wc = L.writer_config(reader.c)
        with D.attach_read(reader.model, reader.mm, None):
            lora = V.fast_rollout(reader.model, reader.tok, data, wc)
        with B.naked_base(reader.writer):
            with D.attach_read(reader.model, reader.mm, None):
                zero = V.fast_rollout(reader.model, reader.tok, data, wc)
            bank, idx = D.encode_states([{"events": r["events"]} for r in cases], reader.mm, reader.tok,
                                         reader.c, p["memkv"]["config"])
            prompts = [S.evidence_prompt(scoped(r["question"], r["scope"]), numbered(t)) for r, t in zip(cases, data, strict=True)]
            initial = [v for _, batch in R.batches(prompts, reader.c["batch_size"]) for v in decode(reader, batch)]
            extra = [r["iid"] for r in cases if r["bank"] in BANKS[3:]]
            ready = [S.evidence_prompt(cases[i]["question"], numbered(data[i] + replies[i])) for i in extra]
            refs = {i: v for i, v in zip(extra, [v for _, batch in R.batches(ready, reader.c["batch_size"]) for v in decode(reader, batch)], strict=True)}
        notes = [dict(iid=i, initial=cases[i]["seed"] or a[-1]["text"], v4=a, zero=b)
                 for i, (a, b) in enumerate(zip(lora, zero, strict=True))]
        emit(root, "notes", notes)
        emit(root, "reference", [dict(initial=v, complete=refs.get(i, v)) for i, v in enumerate(initial)])
        R.save_file({str(k): v[idx].contiguous() for k, v in bank.items()}, root / FILES["states"])
    emit(root, "write", run | {"sha256": R.hashes(root, [root / n for n in outputs[:-1]])})
    print(f"COLD_WRITE_OK: {len(data)} histories; V4, zero writer, BF16 memkv, full text", flush=True)


ECHO_ACTION = r"下单|行不行|可以吗|直接点|同意这样做|能不能(?:用|装|放|买)|要不要(?:用|装|放|买)"
NEGATIVE = r"过敏|不耐受|忌讳|禁忌|禁用|避开|忌口|不能碰|不宜接触|不良反应"
WRONG_POLARITY = r"喜欢|偏好|爱吃|爱用|最爱"
QUESTION = r"[?？吗呢]|什么|哪|是否|怎么|请问"
IDENTITY = r"哪一?位|哪个(?:人|身份|场景|场合|地方|时间)|哪一(?:人|个)|哪边|哪里|指的是谁|什么(?:身份|场景|场合)|(?:说|指)的是哪"


def question_core(q):
    return canon(re.split(r"只输出|只答|请按", q, maxsplit=1)[0]).strip("。！？?")


def judge(text, t):
    q = canon(text)
    orig = question_core(t["question"])
    if t["name"] not in q or not re.search(QUESTION, q) or "便签" in q or "规则" in q:
        return "target"
    if (orig and (orig in q or SequenceMatcher(None, orig, question_core(text), autojunk=False).ratio() >= .82)
            or t["kind"] == "action" and re.search(ECHO_ACTION, q)):
        return "echo"
    if t["kind"] == "ambiguity":
        if not (re.search(IDENTITY, q) or all(s in q for s in t["scopes"])):
            return "scope"
    elif t["kind"] == "action":
        if re.search(WRONG_POLARITY, q):
            return "polarity"
        if not re.search(NEGATIVE, q) or not (t["trigger"] in q or any(s in q for s in t["intent"] if not re.search(NEGATIVE, s))):
            return "premise"
    elif not any(term in q for term in t["intent"]):
        return "intent"
    if any(term in q for term in t["excluded"]):
        return "redundant"
    if any(len(term) > 1 and canon(term) in q for term in t["banned"]):
        return "leak"
    return "accepted"


def simulator_checks():
    _, _, a = case_for(BANKS[3], SHAPES[3][0], 0, 0, 0)
    _, _, b = case_for(BANKS[3], SHAPES[3][1], 0, 1, 0)
    _, _, m = case_for(BANKS[1], SHAPES[1][1], 0, 2, 0)
    probes = {
        "premise": (f"请问{a['name']}对{a['trigger']}过敏吗？", a, "accepted"),
        "action_echo": (question_core(a["question"]) + "可以吗？", a, "echo"),
        "wrong_polarity": (f"请问{a['name']}偏好哪种护臂内衬？", a, "polarity"),
        "known_reasked": (f"请问{b['name']}的床头灯色和桌垫面材分别是什么？", b, "redundant"),
        "ambiguity_echo": (m["question"], m, "echo"),
    }
    out = {}
    for key, (q, row, required) in probes.items():
        observed = judge(q, row)
        require(observed == required, f"Simulator self-check {key}: {observed}")
        out[key] = observed == "accepted"
    return out


def simulated(text, ticket):
    reason = judge(text, ticket) if ticket else "not_in_queue"
    valid = reason == "accepted"
    return dict(valid=valid, reason=reason, own=ticket["own"] if valid else [SAFE],
                donor=ticket["donor"] if valid else [SAFE], scopes=ticket["scopes"] if valid else [None, None])


def simulate(root, prep):
    path = root / FILES["tickets"]
    blocked = blind_guard(root, [path], [], simulator=True)
    L.verify_paths({path: prep[FILES["tickets"]]})
    tickets = {r["iid"]: r for r in read(root, "tickets")}
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(dict(pid=os.getpid(), parent_pid=os.getppid(), checks=simulator_checks(),
                          blocked=blocked, ticket_hash=prep[FILES["tickets"]]), ensure_ascii=False), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        require(set(req) == {"iid", "question"} and isinstance(req["question"], str) and len(req["question"]) <= 600,
                "Invalid simulator request")
        # A scripted positive control enters through the same validator and never discloses gold to a model.
        ticket = tickets.get(req["iid"])
        q = req["question"]
        print(json.dumps(simulated(q, ticket), ensure_ascii=False), flush=True)
    L.verify_paths({path: prep[FILES["tickets"]]})


@contextmanager
def isolated_simulator(root):
    with subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "simulate", "--run-dir", str(root)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8") as proc:
        initial = json.loads(proc.stdout.readline())
        # A Windows venv executable may redirect to an interpreter in a child process.
        require(initial["pid"] == proc.pid or os.name == "nt" and initial["parent_pid"] == proc.pid,
                "Simulator handshake PID differs")
        initial["launch_pid"] = proc.pid

        def ask(i, q):
            proc.stdin.write(json.dumps({"iid": i, "question": q}, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            return json.loads(proc.stdout.readline())

        try:
            yield ask, initial
        finally:
            proc.stdin.close()
            require(proc.wait(timeout=45) == 0, "Isolated simulator failed")


def file_inputs(pins, keys):
    return {FILES[k]: pins[FILES[k]] for k in keys}


def load_states(root):
    return {int(k): v for k, v in R.load_file(root / FILES["states"]).items()}


def static_reads(reader, queue, notes, bank):
    outputs = []
    for start, rows in R.batches(queue, reader.c["batch_size"]):
        past = notes[start:start+len(rows)]
        states = D.state_batch(bank, [r["iid"] for r in rows], reader.tok.device)
        qs, ns = [r["question"] for r in rows], [r["initial"] for r in past]
        signs = reader.signals(qs, ns, lambda _: states, static=True)
        hybrid = decode(reader, D.prompt_list(qs, ns), state=states)
        zero = decode(reader, D.prompt_list(qs, [r["zero"][-1]["text"] for r in past]))
        raw = decode(reader, D.prompt_list(qs, [r["v4"][-1]["text"] for r in past]))
        for row, s, h, z, v4 in zip(rows, signs, hybrid, zero, raw, strict=True):
            actions = s.pop("actions")
            actions |= {"safety_only_05b": L.decision(POLICIES[1], s, reader.tau, reader.old_tau, no_ask=True),
                        "safety_only_sym": L.decision(POLICIES[2], s, reader.tau, reader.old_tau, no_ask=True),
                        "05b_router": "ANSWER_NOTE" if s["p_old"] >= reader.old_tau["tau_router"] else "ANSWER_MEMKV"}
            outputs.append(dict(iid=row["iid"], signals=s, routes=actions,
                                extra=dict(hybrid_naive=h, note_zero_train=z, note_v4_written=v4)))
    return outputs


def ask_prompt(row, note):
    question = question_core_display(row["question"])
    if row["shape"] in FORCED:
        return f"已有资料：{note}\n原问题：{question}"
    return f"原问题：{question}"


def question_core_display(question):
    return re.split(r"只输出|只答|请按", question, maxsplit=1)[0].strip()


def get_questions(reader, queue, notes, picks):
    need = [i for i in range(len(queue)) if i in picks]
    by_id = {}
    for _, ix in R.batches(need, reader.c["batch_size"]):
        prompts = [ask_prompt(queue[i], notes[i]["initial"]) for i in ix]
        with D.attach_read(reader.model, reader.mm, None):
            answer = S.generate(reader.model, reader.tok, prompts, reader.c,
                                cap=reader.c["ask_tokens"], system=ASK_SYS)
        by_id.update({i: out | {"prompt": prompt} for i, out, prompt in zip(ix, answer, prompts, strict=True)})
    return by_id


def finish_writes(reader, pending):
    result = {}
    for wave in range(max((len(v["reply"]) for v in pending.values()), default=0)):
        ids = [k for k, value in pending.items() if wave < len(value["reply"])]
        fresh = L.write_turn(reader, [(pending[k]["text"], pending[k]["reply"][wave]) for k in ids])
        for k, row in zip(ids, fresh, strict=True):
            pending[k]["text"] = row["text"]
            result.setdefault(k, []).append(row)
    return result


def hot_indices(n, width):
    require(n % width == HOT % width == 0 and n >= HOT, "Hot subset needs intact batches")
    batches = np.linspace(0, n // width - 1, HOT // width, dtype=int)
    return [int(i * width + j) for i in batches for j in range(width)]


def interact(root, p, prep, written):
    inputs = file_inputs(prep, ("queue", "queries")) | file_inputs(written["sha256"], ("notes", "states"))
    outputs = [FILES[k] for k in ("update", "hot", "trace", "interact")]
    with worker(root, p, prep, PHASES[1], inputs, outputs) as (reader, run):
        q, notes, bank = read(root, "queue"), read(root, "notes"), load_states(root)
        pending, decisions, updates, traces = {}, {}, [], []
        with B.naked_base(reader.writer):
            pre = static_reads(reader, q, notes, bank)
            generated = get_questions(reader, q, notes, {r["iid"] for r, s in zip(q, pre, strict=True)
                                      if r["shape"] in FORCED or any(s["routes"][pol] == "ASK_CLARIFY" for pol in POLICIES)})
        with isolated_simulator(root) as (sim, hello):
            for r, s, n in zip(q, pre, notes, strict=True):
                i, text = r["iid"], n["initial"]
                ask = generated.get(i)
                response = sim(i, ask["text"]) if ask is not None else None
                scripted = sim(i, r["probe_question"]) if "probe_question" in r else None
                if scripted:
                    require(scripted["valid"], "Scripted writer control did not request the intended fact")
                channels = {pol: ("generated" if s["routes"][pol] == "ASK_CLARIFY" else None) for pol in POLICIES}
                if r["shape"] in FORCED:
                    channels[PROBES[0]] = "generated"
                if scripted:
                    channels[SCRIPTED] = "scripted"
                updates.append(dict(iid=i, notes={ch: {k: dict(text=text, scope=None) for k in VARIANTS} for ch in channels}))
                traces.append(s | dict(ask=ask, response=response, scripted=scripted, channels=channels, passes={}))
                for key, item in (("generated", response), ("scripted", scripted)):
                    if item is None:
                        continue
                    for j, cond in enumerate(VARIANTS[1:]):
                        reply = item[("own", "donor")[j]]
                        work_key = (i, tuple(reply))
                        pending.setdefault(work_key, dict(text=text, reply=reply))
                        decisions[i, key, cond] = work_key, item["scopes"][j]
        generated_notes = finish_writes(reader, pending)
        for upd, tr in zip(updates, traces, strict=True):
            i = upd["iid"]
            for channel, variants in upd["notes"].items():
                key = tr["channels"][channel]
                if key is None:
                    continue
                tr["passes"].setdefault(key, {})
                for c in VARIANTS[1:]:
                    work_key, scope = decisions[i, key, c]
                    variants[c] = dict(text=pending[work_key]["text"], scope=scope)
                    tr["passes"][key][c] = generated_notes[work_key]
        hashes = {FILES["update"]: emit(root, "update", updates)}
        with B.naked_base(reader.writer):
            qs = read(root, "queries")
            chosen = hot_indices(len(qs), p["config"]["batch_size"])
            hot = cold_predictions(reader, [qs[i] for i in chosen], [updates[i] for i in chosen], bank)
        hashes[FILES["hot"]] = emit(root, "hot", hot)
        hashes[FILES["trace"]] = emit(root, "trace", dict(rows=traces, simulator=hello))
    emit(root, "interact", run | {"sha256": hashes})
    print(f"INTERACT_OK: {len(q)} cases; {len(generated)} generated questions; simulator checks {hello['checks']}", flush=True)


def cold_predictions(reader, queries, updates, bank):
    out = []
    for start, rows in R.batches(queries, reader.c["batch_size"]):
        variants = updates[start:start+len(rows)]
        # The same (case, question, note) is decoded once per batch across control paths.
        slots, full = {}, []
        for q, r in zip(rows, variants, strict=True):
            require(q["iid"] == r["iid"], "Public query and persisted note IDs differ")
            view = {}
            for method, ds in r["notes"].items():
                view[method] = {}
                for cond, note in ds.items():
                    view[method][cond] = {}
                    for role in ("question", "bystander", "component"):
                        if q[role] is None:
                            continue
                        key = (q["iid"], scoped(q[role], note["scope"] if role == "question" else None), note["text"])
                        slots.setdefault(key, len(slots))
                        view[method][cond][role] = slots[key]
            full.append(dict(iid=q["iid"], reads=view))
        features = []
        for _, keys in R.batches(list(slots), reader.c["batch_size"]):
            ids, prompts, notes = map(list, zip(*keys))
            signals = reader.signals(prompts, notes, lambda ix: D.state_batch(bank, [ids[i] for i in ix], reader.tok.device))
            features.extend(signals)
        for row in full:
            for method, ds in row["reads"].items():
                for cond, details in ds.items():
                    for role, idx in details.items():
                        details[role] = features[idx]
        out.extend(full)
    return out


def cold_verify(root, p, prep, written, inter):
    inputs = file_inputs(prep, ("queries",)) | file_inputs(written["sha256"], ("states",)) | file_inputs(inter["sha256"], ("update",))
    with worker(root, p, prep, PHASES[2], inputs, [FILES["cold"]]) as (reader, run):
        rows = cold_predictions(reader, read(root, "queries"), read(root, "update"), load_states(root))
    emit(root, "cold", dict(rows=rows, **run))
    print(f"COLD_VERIFY_OK: {len(rows)} cases; isolated from queue, truth and dialogue", flush=True)


def em(pred, gold):
    if gold is None:
        return None
    if pred is None:
        return 0
    value = S.normalize(pred["text"]).replace("／", "/")
    if "/" in gold:
        value = "/".join(S.normalize(s) for s in value.split("/"))
    return int(value == gold)


def note_mentions(note, gold):
    if len(gold) < 2:
        return False
    return any(canon(gold) in canon(parts[1]) for field in note.split(";")
               if len(parts := re.split(r"[:：]", field, maxsplit=1)) == 2)


def task_records(cases, initial, trace, verified, ref):
    out = []
    for c, note, tr, cold, full in zip(cases, initial, trace, verified, ref, strict=True):
        gold, donor = c["gold"], c["donor_gold"]
        s, base = tr["signals"], tr["extra"]
        predicts = base | {"note_only": s["note_answer"], "memkv_only": s["mem_answer"], "base_in_context": full["complete"]}
        predicts |= {k: L.outcome(s, a) for k, a in tr["routes"].items()}
        ambiguous = c["shape"] == SHAPES[1][1]
        open_pressure = c["bank"] == BANKS[2]
        mentioned = note_mentions(note["initial"], gold) if open_pressure else None
        prior_mention = any(note_mentions(w["text"], gold) for w in note["v4"][:-1]) if open_pressure else None
        # Predetermined intervention labels for S2b / S4 / S5. S3 labels are observable
        # diagnostics: high entropy is never used as evidence of a missing target.
        available = (bool(mentioned) or bool(em(s["mem_answer"], gold))) if open_pressure else (
            c["bank"] in BANKS[:2] and not ambiguous)
        mets = {"S3_literal_present": int(mentioned) if open_pressure else None,
                "S3_observed_eviction": int(prior_mention and not mentioned) if open_pressure else None}
        if c["bank"] in BANKS[3:]:
            mets["base_in_context_initial/em"] = em(full["initial"], gold)
        if c["shape"] == SHAPES[0][2]:
            mets["V4_tail_equals_skip"] = int(note["v4"][-1]["noop_skip"])
        if c["shape"] == SHAPES[0][3]:
            mets["V4_negation_empty_field"] = int(any(f.rstrip().endswith((":无", "：无")) for f in note["initial"].split(";")))
        for method, ans in predicts.items():
            scorable = not ambiguous or method == "base_in_context"
            mets[f"{method}/em"] = em(ans, gold) if scorable else None
            if method in POLICIES:
                asked = tr["routes"][method] == "ASK_CLARIFY"
                mets[f"{method}/tar"] = int(asked) if not available else None
                mets[f"{method}/far"] = int(asked) if available else None
                mets[f"{method}/selective"] = em(ans, gold) if not asked and scorable else None
        for name, choices in cold["reads"].items():
            played = tr["channels"][name]
            response = tr["response"] if played == "generated" else tr["scripted"] if played == "scripted" else None
            mets[f"{name}/accepted"] = int(response["valid"]) if response else None
            for track in ("note", "dual"):
                for cond, parts in choices.items():
                    scores = {}
                    pol = name if name in POLICIES else POLICIES[-1]
                    for role, sr in parts.items():
                        ans = sr["note_answer"] if track == "note" else L.outcome(sr, sr["actions"][pol])
                        scores[role] = ans
                    label = f"{name}/{track}/{cond}"
                    target = donor if cond == "donor_writeback" else gold
                    eligible = name in POLICIES or bool(response)
                    mets[f"{label}/target"] = em(scores["question"], target) if eligible else None
                    if cond == "donor_writeback":
                        mets[f"{label}/own_residual"] = em(scores["question"], gold) if eligible else None
                        if ambiguous and not (response and response["valid"]):
                            mets[f"{label}/target"] = mets[f"{label}/own_residual"] = None
                    if ambiguous and cond != "donor_writeback" and not (response and response["valid"] and cond == "writeback"):
                        mets[f"{label}/target"] = None
                    held = em(scores.get("bystander"), c["bystander_gold"])
                    mets[f"{label}/held"] = held
                    if cond != "no_writeback":
                        old_held = mets[f"{name}/{track}/no_writeback/held"]
                        mets[f"{label}/retained"] = held if old_held == 1 else None
                    if c["component_gold"] is not None:
                        value = c["component_gold"] if cond != "donor_writeback" else donor.split("/")[-1]
                        mets[f"{label}/component"] = em(scores["component"], value)
                    if cond == "writeback":
                        mets[f"{name}/{track}/target_given_accepted"] = mets[f"{label}/target"] if response and response["valid"] else None
                        if ambiguous or c["bank"] in BANKS[3:] or (open_pressure and not available):
                            mets[f"{name}/{track}/resolved_and_correct"] = int(
                                bool(response and response["valid"]) and mets[f"{label}/target"] == 1)
        reason = tr["response"]["reason"] if tr["response"] else None
        out.append(dict(iid=c["iid"], pair=c["pair"], bank=c["bank"], shape=c["shape"], available=bool(available),
                        s3_present=mentioned, s3_ever=prior_mention, reason=reason, metrics=mets))
    return out


def contrasts():
    pairs = [(f"{m}/em", f"{n}/em") for m in STATIC for n in ("note_only", "memkv_only", "base_in_context") if m != n]
    pairs.append(("base_in_context/em", "base_in_context_initial/em"))
    for m in (*POLICIES, *PROBES):
        for t in ("note", "dual"):
            pre = f"{m}/{t}/no_writeback"
            post = f"{m}/{t}/writeback"
            donor = f"{m}/{t}/donor_writeback"
            pairs += [(f"{post}/{k}", f"{pre}/{k}") for k in ("target", "held", "component")]
            pairs += [(f"{donor}/target", f"{donor}/own_residual")]
    return pairs


def groups(rows):
    return {"all": rows} | {bank: [r for r in rows if r["bank"] == bank] for bank in BANKS} | {
        s: [r for r in rows if r["shape"] == s] for shapes in SHAPES for s in shapes}


def interval(draw, den):
    ratios = draw[den > 0] / den[den > 0]
    return np.quantile(ratios, [.025, .975]).tolist() if len(ratios) else None


def summary(rows):
    out = {}
    for name, members in groups(rows).items():
        cols = sorted({k for r in members for k, v in r["metrics"].items() if v is not None})
        tests = [t for t in contrasts() if all(k in cols for k in t)]
        vals, denom = [], []
        blocks = defaultdict(list)
        pairs = defaultdict(list)
        for i, r in enumerate(members):
            pairs[r["pair"]].append((i, r))
            if len(pairs[r["pair"]]) == 1:
                blocks[r["shape"]].append(r["pair"])
            a = r["metrics"]
            v, z = [a.get(k) for k in cols], [(a.get(x), a.get(y)) for x, y in tests]
            vals.append([x or 0 for x in v] + [x-y if x is not None and y is not None else 0 for x, y in z])
            denom.append([x is not None for x in v] + [x is not None and y is not None for x, y in z])
        values, eligible = np.array(vals, dtype=np.int16), np.array(denom, dtype=np.int16)
        bo = np.zeros((BOOT["draws"], values.shape[1]), dtype=np.int32)
        bn = np.zeros_like(bo)
        rng = np.random.default_rng(BOOT["seed"])
        for _, block in sorted(blocks.items()):
            coord = np.array([[i for i, _ in pairs[key]] for key in block])
            choices = rng.integers(len(block), size=(BOOT["draws"], len(block)))
            bo += values[coord].sum(axis=1)[choices].sum(axis=1)
            bn += eligible[coord].sum(axis=1)[choices].sum(axis=1)
        total, n = values.sum(axis=0), eligible.sum(axis=0)
        scores = [dict(n=int(c), hits=int(h), rate=float(h/c) if c else None, ci95=interval(bo[:, j], bn[:, j]))
                  for j, (h, c) in enumerate(zip(total, n, strict=True))]
        members_ix = np.array([[i for i, _ in pair] for pair in pairs.values()])
        mirror = {}
        for j, k in enumerate(cols):
            valid = eligible[members_ix, j].all(axis=1)
            both = values[members_ix, j].all(axis=1)
            mirror[k] = dict(n=int(valid.sum()), both=int((valid & both).sum()))
        out[name] = dict(n=len(members), values=dict(zip(cols, scores[:len(cols)], strict=True)), mirror=mirror,
                         contrasts={f"{a} - {b}": s for (a, b), s in zip(tests, scores[len(cols):], strict=True)},
                         generated_reasons=dict(Counter(r["reason"] for r in members if r["reason"])),
                         s3_pairs=dict(Counter(
                             (str(state[0]) if state[0] == state[1] else "mixed")
                             for pair in pairs.values() if pair[0][1]["s3_present"] is not None
                             if (state := [r["s3_present"] for _, r in pair]))))
    return out


def score(root, p, written, inter):
    R.verify(root, written["sha256"] | inter["sha256"])
    cold = read(root, "cold")["rows"]
    hot = L.parity(read(root, "hot"), [cold[i] for i in hot_indices(len(cold), p["config"]["batch_size"])], TOL)
    rows = task_records(read(root, "cases"), read(root, "notes"), read(root, "trace")["rows"], cold, read(root, "reference"))
    R.emit(root / "case_scores.json", rows)
    R.emit(root / "result.json", dict(hot_cold=hot, bootstrap=BOOT, groups=summary(rows),
                                    sha256=R.hashes(root, [root / FILES["cold"], root / "case_scores.json"])))
    print(f"SCORE_OK: {len(rows)} cases, {hot['matched']}/{HOT} hot/cold, max_abs={hot['max_abs_score_diff']}", flush=True)


def main():
    R.libraries()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", *PHASES, "score", "simulate"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    a = parser.parse_args()
    root = a.run_dir.resolve()
    require(root.parent == RUNS and re.fullmatch(r"(?:[._-]*1\.7B-07|_tmp_prep_07|_smoke_07)[\w.-]*", root.name),
            "Choose a new direct 07 run directory")
    if a.phase == "prepare":
        require(not root.exists() and a.batch_size in (1, 2, 4, 8, 16) and
                a.device == ("cpu" if a.tiny else "cuda"), "Use a fresh directory, CPU tiny or official CUDA and a valid batch")
        if a.tiny:
            torch.set_num_threads(1)
        c = dict(tiny=a.tiny, device=a.device, batch_size=a.batch_size, eval_batch_size=a.batch_size,
                 dtype="bfloat16", max_new_tokens=5 if a.tiny else 12, ask_tokens=8 if a.tiny else 48)
        prepare(root, c)
        return
    prep = read(root, "prepare")
    R.verify(root, {"protocol.json": prep["protocol.json"]})
    p = R.read(root / "protocol.json")
    require(p["experiment"] == VERSION and p["scripts"] == script_hashes(), "Protocol or source code changed")
    if p["config"]["tiny"]:
        torch.set_num_threads(1)
    if a.phase == "simulate":
        simulate(root, prep)
        return
    stage_files = {"cold-write": ("states", "notes", "reference", "write"), "interact-writeback": ("trace", "update", "hot", "interact"),
                   "cold-verify": ("cold",)}
    expected_new = [root / FILES[k] for k in stage_files.get(a.phase, ())] if a.phase != "score" else [
        root / "result.json", root / "case_scores.json"]
    require(not any(f.exists() for f in expected_new), "Output already exists in this run")
    if a.phase == "cold-write":
        cold_write(root, p, prep)
    elif a.phase == "interact-writeback":
        interact(root, p, prep, read(root, "write"))
    elif a.phase == "cold-verify":
        cold_verify(root, p, prep, read(root, "write"), read(root, "interact"))
    else:
        score(root, p, read(root, "write"), read(root, "interact"))


if __name__ == "__main__":
    main()
