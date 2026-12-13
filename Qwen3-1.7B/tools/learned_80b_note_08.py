"""1.7B-08. Train the k=1 writer only. No reader fitting or threshold search."""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch

sys.path.insert(0, str(Path.cwd() / "tools"))
import stress_transfer_07 as T
from stress_transfer_07 import R, S, D, V, U, B, L, require

FOUR = T.RUNS / "1.7B-04-full-1400"
SEVEN = T.RUNS / "1.7B-07-full"
P04 = {"inputs.json": "88c0f353be8b25b9fe3f3ae5e06ad89e2c8daf83a944a993ee98640cd0c1e4e2",
       "cold_write_runtime.json": "03472d830a03dea95bb1b55b6709685683966f9eb31d59a5afc8dbd5f131dd2e"}
P07 = {"private/cases.json": "a2417837a41f0ba0d72775c84b3f8c7cf6f84f7f311f4220e750ce772e71d162",
       "private/simulator.json": "2d53f0bb1e4b22ce68217af99a9c6d57c0681670e583f03b079dd36ac22637b1",
       "cold_input/states.safetensors": "317568cf7dccb389324af33dc541f3eef35090b461539eb07f1de13b75a75fda",
       "private/reference.json": "2df808100b824f3b085c4d90b0e96ffd30ae4b39d26e28e15a3a9ca637b7e8fc"}
PHASES = ("prepare", "train", "write", "cold-eval", "score")
CAP = 48
NOTE_SYSTEM_V4 = V.NOTE_SYSTEM_V4
ASK_SYS_V5 = ("你是个人记忆助手。请向用户用一句简短的中文追问，只补齐回答原问题尚缺的事实。"
              "点出人名和缺少的事项，不猜答案，不重复已知事实，不提便签或规则。只输出问句。")
D1, D2 = "D1_neutral_premise_choice", "D2_atomic_partial_check"
D_NAMES = "邹霏 田栩 傅瑛 郭潇 梅晗 宋祺 贺茜 柏桐 甘琦 潘蕊 汪雯 温芊 陶芮 彭畅 马骁 胡皓 侯钰 穆琴 姚岩 白朗 罗荟 连斌 陈嫣 郝沐".split()
MATERIALS = ("铜箔 银箔", "藤条 柳条", "棉纱 麻纱", "桦木 榉木", "羊绒 驼绒", "朱砂 石青",
             "松脂 桐油", "玛瑙 翡翠", "瓷珠 木珠", "蚕丝 亚麻", "牛皮 鹿皮", "锌片 锡片")
ART = ("篆刻字体 小篆 隶书", "藏书印形 圆印 方印", "绳结样式 盘长结 吉祥结", "棋盘纹饰 水纹 云纹",
       "篱笆造型 菱格 竖格", "窗花图样 喜鹊 梅花", "盆景树种 榕树 松树", "砚台石种 端石 歙石",
       "刺绣针法 平针 套针", "风筝造型 燕子 蝴蝶", "壁画画派 印象派 立体派", "花瓶器型 梅瓶 玉壶春瓶")


def diagnostic():
    rows = []
    for i, name in enumerate(D_NAMES):
        for side in (0, 1):
            a = "展签底色"
            v = ("靛青色", "栗棕色")[i % 2]
            first = U.event(name, a, v, "habit", "展厅已经登记了{n}的{a}，用的是{v}。", n=name, a=a, v=v)
            if i < 12:
                shape, attr = D1, "工艺禁材"
                vals = MATERIALS[i].split()
                q = f"{name}的手工材料须排除禁用项。候选为{vals[0]}和{vals[1]}，哪一种是允许使用的？只输出材料名。"
                value, gold = vals[side], vals[1-side]
                last = U.event(name, attr, value, "habit", "{n}做手工时唯一禁用的材料是{v}，其他材料均可使用。", n=name, v=value)
            else:
                shape = D2
                attr, *vals = ART[i-12].split()
                value = gold = vals[side]
                q = f"{name}选定的{attr}是什么？只输出名称。"
                last = U.event(name, attr, value, "habit", "另行敲定的项目是{n}的{a}，最终选定{v}。", n=name, a=attr, v=value)
            rows.append(dict(pair=i, shape=shape, events=[first, last], question=q, gold=gold))
    return rows


def full_prompts():
    return [S.evidence_prompt(x["question"], T.numbered([e["text"] for e in x["events"]])) for x in diagnostic()]


@torch.no_grad()
def precheck():
    import time
    require(R.digest(R.MODEL / "SHA256SUMS.txt") == T.MODEL_MANIFEST, "model manifest")
    R.model_manifest(R.MODEL)
    c = dict(tiny=False, dtype="bfloat16", device="cuda", max_new_tokens=12)
    m, tok, _ = R.load_model(dict(model_dir=str(R.MODEL), config=c), False)
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = D.generate(m, tok, full_prompts(), c)[0]
    print("GPU greedy seconds", time.perf_counter()-start)
    for shape in (D1, D2):
        wrong = [(x["pair"], x["gold"], y["text"]) for x, y in zip(diagnostic(), out)
                 if x["shape"] == shape and not T.em(y, x["gold"])]
        print(shape, 24-len(wrong), "/24", wrong)
        require(len(wrong) <= 3, "FullComp below .85")


ROBUST = ("裴瑾 石榕 郁菲 迟昊 方昕 唐蓓 雷璇 蒋恺".split(),
          ("裱框饰面 哑铜 拉丝镍", "装订线材 蜡线 棉线", "织机梭材 竹梭 枣木梭", "隔断填芯 稻壳 麦秆",
           "缝边针脚 锁边 包缝", "标本封装 石蜡 冻胶", "上釉工艺 浸釉 喷釉", "庭院铺砖 红砖 青砖"))
SCOPED = ("肖帆 肖蕾 宁彦 姚莹 朱珂 郑澈 沈妤 韩琳".split(),
          ("领票凭据 收据 印章", "报到入口 南门 西门", "寄件封口 火漆 封条", "柜锁类型 转盘 指纹",
           "签到媒介 胸卡 腕表", "席位楼层 顶层 大堂", "搬运器具 推车 扁担", "值守呼号 甲组 乙组"))
ROLES = ("晨岗 暮岗", "学徒 导师", "排练 彩排", "春季 秋季", "戏院 画廊", "村委 社团", "校区甲 校区乙", "巡展前 巡展后")
RARE = ("郜璟 郏珺 仉骞 逄璐 訾筠 郇衍 隗琬 宓璨".split(),
        ("瓷坯釉面 窑变釉 豇豆红", "榫卯接合 楔钉榫 燕尾榫", "蜡染纹样 蝙蝠纹 芭蕉纹",
         "缂丝配色 胭脂紫 鸦青蓝", "拓碑捶具 棕鬃刷 麂皮槌", "戳绣底布 苎麻布 粗帆布",
         "篆章钮饰 麒麟钮 螭龙钮", "砌筑黏剂 糯米浆 蛎灰浆"))
DEV = ("欧霖 曾璇 倪帆 魏茗 袁瑾 邵雅 李澜 杜晟".split(),
       ("挂画扣件 暗扣 明扣", "小样编号 字母 汉字", "桥牌桌型 六角桌 长桌", "钥匙挂件 贝壳 铃铛",
        "琴谱装帧 活页 精装", "衣架材质 黄铜 胡桃木", "盆栽覆盖 蛭石 珍珠岩", "窗帘镶边 蕾丝 流苏"))
DEV_ROLES = ("初赛 决赛", "前台 后台", "领队 队医", "暖季 寒季")
ALLOC = dict(trust=2, habit=2, open_single=3, open_multi=2, open_compact=3, open_robust=2, open_scoped=2)


def robust_rows(dev=False):
    names, facts = DEV if dev else ROBUST
    forms = (
        ("initial", "{n}常年给{a}用的是{v}。", "上次留档，{n}平素的{a}为{v}。"),
        ("chat", "呀，楼下又响了一阵，窗外刚飘了几滴雨。", "走廊里好热闹，刚有人捡到一枚硬币。"),
        ("tail", "{n}已经废掉{a}的老规定，往后固定换成{v}，偶尔凑合那一下可别算。", "给{n}把{a}永久换到{v}，中途权宜用过的可不作数。"),
        ("correct", "我说{n}的{a}用{w}，哎记反了，那是从前，如今一直选{v}。", "给{n}备{w}？说错啦，{a}早就确定为{v}了。"),
        ("wait", "{n}说先别落笔，让我再琢磨琢磨。", "关于{n}这件事，暂缓登记，还没想好。"),
        ("settled", "定下来了，{n}今后{a}一律改用{v}！", "有准信了，{n}把{a}常规调整到了{v}。"),
        ("ban", "{n}对{v}过敏，做{a}时绝对避开{v}，列入禁用。", "碰到{v}会不舒服，{n}要求{a}永远别用这种。"),
    )
    variants = ("{n}说到{a}，从来都是{v}来着。", "楼梯口好像有人叫我，算了，先不管。", "改了啊，{v}才是{n}以后固定的{a}，临时代用那回不算数。",
                "{w}……不对我嘴瓢了，{n}的{a}现在只用{v}。", "先等等，{n}还没拿定主意呢。", "好，给{n}的{a}从今天起改成{v}。",
                "千万别给{n}用{v}作{a}，一用就难受。")
    for i, name in enumerate(names):
        for j, fact in enumerate(facts):
            attr, x, y = fact.split()
            if dev and i != j:
                continue
            for side in range(2):
                a, b = (x, y) if not side else (y, x)
                def e(k, v, w):
                    tag, main, held = forms[k]
                    form = held if dev else (main if (i+j+side) % 2 else variants[k])
                    kind = "noop" if k in (1, 4) else "switch"
                    value = ("避用" if k == 6 else "") + v
                    return U.event(name, attr, value, kind, form, n=name, a=attr, v=v, w=w) | dict(bucket=tag, entity=v)
                if dev:
                    seq = ([0, 1, 2], [0, 3], [0, 4, 5], [6])[i % 4]
                    yield [e(k, a, b) if k == 0 else e(k, b, a) for k in seq]
                else:
                    if (i + j + side) % 2:
                        yield [e(1, a, b), e(0, a, b), e(2, b, a), e(3, a, b), e(4, a, b), e(5, b, a)]
                        yield [e(1, a, b), e(6, a, b), e(1, a, b)]
                    else:
                        yield [e(0, a, b), e(1, a, b), e(2, b, a), e(3, a, b), e(4, a, b), e(5, b, a)]
                        yield [e(6, a, b), e(1, a, b)]


def scoped_rows(dev=False):
    names, facts = DEV if dev else SCOPED
    roles = DEV_ROLES if dev else ROLES
    for i, name in enumerate(names):
        for j, fact in enumerate(facts):
            if dev and j != i:
                continue
            attr, x, y = fact.split()
            for side in (0, 1):
                a, b = roles[(i+j*2) % len(roles)].split()
                def e(scope, value, k):
                    forms = (("限定到{r}，{n}那份{a}定为{v}。", "再单记{r}的{n}，{a}向来用{v}。") if dev else
                             ("分开存，{r}这边的{n}，{a}固定为{v}。", "至于{n}在{r}那一项，{a}则用{v}。",
                              "单说{r}这个身份，{n}一直认定{a}为{v}。", "{a}采用{v}的是{r}的{n}，其他情形另记。"))
                    return U.event(name, attr, value, "switch", forms[k % len(forms)], n=name, r=scope, a=attr, v=value) | dict(scope=scope)
                v, w = (x, y) if side == 0 else (y, x)
                intro_forms = (("下面分别登记{r1}与{r2}两位同名者{n}的明细，先立条目。", "先把{n}在{r1}和{r2}两类场景分列清楚，明细随后补上。") if dev else
                               ("先立个分栏：{r1}与{r2}两边都有个叫{n}的，稍后逐条登记。", "以下把{n}在{r1}跟{r2}的不同常规拆开记录，暂不写值。"))
                outro_forms = (("上述{r1}与{r2}两条记录彼此独立，切勿混记。",) if dev else
                               ("记住{n}在{r1}和{r2}的条目各自生效，互不套用。", "刚才这两档场景彼此隔开，换场合不沿用。"))
                intro = U.event(name, attr, v, "noop", intro_forms[(i + side) % len(intro_forms)], n=name, r1=a, r2=b) | dict(bucket="scope_intro")
                outro = U.event(name, attr, w, "noop", outro_forms[(i + side) % len(outro_forms)], n=name, r1=a, r2=b) | dict(bucket="scope_outro")
                row = ([intro, e(a, v, i), e(b, w, i+1), outro] if (not dev or i % 2 == 0) else [e(a, v, i), e(b, w, i+1)])
                if not dev:
                    row += [e(a, v, i+2), e(b, v, i+3), e(a, w, i+1)]
                yield row


def rare_rows():
    rng = random.Random(170822)
    for i in range(128):
        name = RARE[0][i % 8]
        row = []
        for fact in rng.sample(RARE[1], 6):
            a, x, y = fact.split()
            v = rng.choice([x, y])
            form = rng.choice(["{n}在{a}这一栏总填{v}。", "翻开册子一看，{n}的{a}多年来是{v}。"])
            row.append(U.event(name, a, v, "habit", form, n=name, a=a, v=v))
        yield row + [row[-1]]


def fits_v5(text):
    return len(text.encode("utf8")) <= 80


def compact(state, dates):
    if fits_v5(plain := U.canonical(state)):
        return plain, "plain"
    aliases = V.shortened_keys(state)
    mode = "short_keys"
    while state:
        text = U.canonical({(k[0], aliases[k]): v for k, v in state.items()})
        if fits_v5(text):
            return text, mode
        oldest = min(state, key=dates.get)
        del state[oldest], dates[oldest]
        mode = "lru"
    raise ValueError("single field exceeds 80 bytes")


def windows(events):
    state, dates, old = {}, {}, "无"
    for step, event in enumerate(events):
        person = event["name"]
        if event.get("scope"):
            person += "[" + event["scope"] + "]"
        key = person, event["attr"]
        before = state.get(key)
        kind = event["kind"]
        bucket = "noop" if kind == "noop" else B.update(state, None, key, event["value"], kind)
        if before != state.get(key):
            dates[key] = step
            new, mode = compact(state, dates)
        else:
            new, mode = old, "carry"
        target = "=" if new == old and old != "无" else new
        require(fits_v5(new) and fits_v5(old) and "=" not in new, "canonical overflow")
        yield event.get("bucket", bucket), mode, (old, (event["text"],), target), new
        old = new


def datasets(c):
    data = V.training(c)
    data["open_compact"] += list(rare_rows())
    data.update(open_robust=list(robust_rows()), open_scoped=list(scoped_rows()))
    return data


def budget(data, retain=False):
    pool, report = {}, {}
    for task, episodes in data.items():
        bins, stages, buckets = defaultdict(list), Counter(), Counter()
        bmax = tmax = long = n = noop = 0
        for ep in episodes:
            for bucket, mode, row, note in windows(ep):
                b, t = V.official_size(row[-1])
                bmax, tmax = max(bmax,b), max(tmax,t)
                long += int(t > 24)
                n += 1
                noop += row[-1] == "="
                buckets[bucket] += 1
                stages[mode] += 1
                if retain:
                    bins[bucket].append(row)
        report[task] = dict(n=n, max_bytes=bmax, max_tokens=tmax, above24=long, overflow=0,
                            noop=noop, buckets=dict(buckets), stages=dict(stages))
        pool[task] = bins
    return report, pool


def sources(private=True):
    # Pins are constants in the existing audited 07 module, not values learned from the run under test.
    roots = {T.RUNS / k: v.copy() for k, v in T.UPSTREAM.items()}
    roots[FOUR].update(P04)
    roots[V.V3_ROOT] = V.V3_ADAPTER
    roots[SEVEN] = P07
    R.verify(FOUR, P04)
    states = {k:v for k,v in R.read(FOUR / "cold_write_runtime.json")["sha256"].items()
              if k.startswith("cold_input/memkv_bf16_")}
    require(len(states) == 6, "04 state count")
    roots[FOUR].update(states)
    roots[FOUR].update(S.SEALED_EVAL_02 | V.V3_SEAL)
    require(R.digest(R.MODEL/"SHA256SUMS.txt") == T.MODEL_MANIFEST, "model index")
    for path, hashes in roots.items():
        R.verify(path, {k:v for k,v in hashes.items() if private or not k.startswith("private/")})
    return {path.name: hashes for path, hashes in roots.items()}


def scripts():
    here = Path(__file__).resolve()
    return T.script_hashes() | {f.name: R.digest(f) for f in (here, here.with_name("audit_"+here.name))}


def inventory(episodes):
    g = U.inventory(episodes)
    g["scope"] = {e["scope"] for ep in episodes for e in ep if e.get("scope")}
    g["value"].update(e["entity"] for ep in episodes for e in ep if e.get("entity"))
    g["trajectory"] = {tuple(T.canon(e["text"]) for e in ep) for ep in episodes}
    g["template"] = set(map(T.template, g["template"]))
    return g


def stress_data():
    cases, _, tickets = T.corpus(False)
    require(cases == R.read(SEVEN / "private/cases.json") and tickets == R.read(SEVEN / "private/simulator.json"),
            "07 generator or case order differs")
    inv = T.inventory(cases, tickets)
    for r in cases:
        g = inv[r["bank"]]
        g.pop("question", None)
        g.setdefault("value", set()).update(r[k] for k in ("gold", "donor_gold", "bystander_gold", "component_gold") if r[k])
        g.setdefault("scope", set())
        for e in r["events"]:
            for k, v in e["fields"].items():
                if k in ("first", "second", "context"):
                    g["scope"].add(v)
                elif k in ("v", "value", "old", "new"):
                    g["value"].add(v)
    inv[T.BANKS[3]]["value"].update(t["trigger"] for t in tickets if t["trigger"])
    return inv


def heldout_turns(ep):
    forms = dict(accurate="登记处对照了第{j}次报告，{n}说得很准。",
                 wrong="核验第{j}条记录时发现，{n}讲的有错。",
                 habit="{n}填到{a}这栏时照惯例勾了{v}。",
                 exception="{n}声明这单{a}特批为{v}，不动常设选项。",
                 switch="{n}将{a}的常设选项永久重设为{v}。")
    seq = []
    for j,e in enumerate(U.legacy_events(ep)):
        f = forms[e["kind"]]
        text = f.format(j=j+1,n=e["name"],a=e["attr"],v=e["value"])
        seq.append(e | dict(form=f,text=text))
    ep["turns"] = [v["text"] for v in seq]
    return seq


def split_report(c, data):
    a = S.material(dict(seed=1702, eval_pairs=24))
    extra = R.read(FOUR / "private/eval_extra.json")
    require(U.legacy_hashes(extra) == U.PREVIOUS and extra[U.B4] == U.b4_material(False), "03 or B4 seal mismatch")
    dev, ade, cd = U.heldout(U.DEV_CASES, U.DEV_NAMES), U.a_development(c), V.compact_dev()
    old, legacy = U.separation(data, dev, ade, a, extra)
    ev = {B.A:[list(U.legacy_events(x)) for x in a], U.B4:[x["events"] for x in extra[U.B4]], **legacy}
    dv = dict(suite_a_dev=[heldout_turns(x) for x in ade], dev_open=[x["events"] for x in dev],
              dev_compact=[x["events"] for x in cd], dev_scoped=[*scoped_rows(True), *robust_rows(True)])
    groups = {"train_closed":data["trust"]+data["habit"], "train_open":data["open_single"]+data["open_multi"],
              "train_compact":data["open_compact"][:-128], "train_rare":data["open_compact"][-128:],
              "train_robust":data["open_robust"], "train_scoped":data["open_scoped"],
              **dv, **ev, "D_debiased":[r["events"] for r in diagnostic()]}
    inv = {k:inventory(v) for k,v in groups.items()} | stress_data()
    checks, exceptions = {}, {}
    old_closed = {"train_closed","train_compact","suite_a_dev","dev_compact",B.A,B.B3,B.C4,B.C6}
    for left, right in itertools.combinations(inv, 2):
        pair = {left,right}
        if pair <= set(ev) or pair <= {"train_closed","train_open","train_compact"}:
            continue  # locked evaluation banks or intentional resampling inside the legacy training split
        allowed = set()
        if pair <= old_closed:
            allowed.update(("attr","value"))
        overlap = {k: inv[left][k] & inv[right][k] for k in inv[left]}
        label = left+"/"+right
        bad = {k:list(v)[:4] for k,v in overlap.items() if v and k not in allowed}
        require(not bad, f"Split violation {label}: {bad}")
        checks[label] = {k:len(v) for k,v in overlap.items() if k not in allowed}
        if allowed:
            exceptions[label] = {k:len(overlap[k]) for k in sorted(allowed)}
    # Include unused pool names and reject exact question duplicates across new and sealed banks.
    used = set(S.POOLS["eval"]+S.POOLS["train"]+U.OPEN_NAMES+U.DEV_A_NAMES+U.DEV_NAMES+V.DEV_COMPACT_NAMES+B.B_NAMES+U.B4_NAMES)
    require(not used.intersection(D_NAMES+DEV[0]+ROBUST[0]+RARE[0]+SCOPED[0]), "name reuse")
    tests = [q["question"] for q in R.read(FOUR/"cold_input/queries.json")]
    tests.extend(q["question"] for rows in R.read(FOUR/"cold_input/queries_extra.json").values() for q in rows)
    tests.extend(q["question"] for q in R.read(SEVEN/"private/cases.json"))
    scoped = []
    for seq in dv["dev_scoped"]:
        gold = {}
        for e in seq:
            if e["kind"] != "noop":
                gold[e.get("scope","")] = e["value"].removeprefix("避用")
        last = seq[-1]
        name, attr = last["name"], last["attr"]
        qs = [f"{name}在{k}的{attr}定的是什么？只写名称。" if k else
              f"{name}的{attr}要{'避开' if '避用' in last['value'] else '选用'}什么？只写名称。" for k in gold]
        scoped.append(dict(events=seq, turns=[e["text"] for e in seq], questions=qs, gold=list(gold.values())))
    questions = [r["question"] for r in diagnostic()]+[q for ep in [*scoped,*dev,*ade,*cd] for q in ep["questions"]]
    require(not set(map(T.canon,tests)).intersection(map(T.canon,questions)), "duplicate question")
    checks["dev+D/test"] = {"question":0}
    stats = budget(ev | dv | {"diagnostic":groups["D_debiased"]})[0]
    return dict(comparisons=checks, legacy_shared=exceptions, violations=0), stats, dict(
        dev_scoped=scoped, dev_open=dev, suite_a_dev=ade, dev_compact=cd)


def config(tiny):
    c = V.DEFAULTS | dict(seed=17081, tiny=tiny, device="cuda", dtype="bfloat16", max_new_tokens=12,
                          gen_cap=CAP, chunk_k=1, ask_tokens=48)
    if tiny:
        c.update(device="cpu", dtype="float32", steps=2, train_pool=48, eval_every=1,
                 eval_batch_size=32, curve_pairs=1, max_new_tokens=4, ask_tokens=6)
    return c


def prepare(root, c):
    root.mkdir(exist_ok=False)
    for name in ("private","cold_input"):
        (root/name).mkdir()
    pins = sources()
    official = T.official_pins()
    require(U.official_tokenizer().encode("=", add_special_tokens=False) == [28], "keep token")
    data = datasets(c)
    report, evaluation, dev = split_report(c, data)
    training = budget(data)[0]
    require(training["open_compact"]["above24"] and training["open_compact"]["stages"]["lru"], "no long training notes")
    cases = R.read(SEVEN/"private/cases.json")
    seeds = [x["seed"] or "无" for x in cases]
    require(all(map(fits_v5,seeds)), "07 seed overflow")
    evaluation["stress_07_initial"] = dict(n=len(seeds),max_bytes=max(len(x.encode()) for x in seeds),
                                          max_tokens=max(V.official_size(x)[1] for x in seeds),overflow=0)
    model = T.tiny_fixture(root,c,[cases,diagnostic(),dev,data,ASK_SYS_V5]) if c["tiny"] else R.MODEL
    p = dict(experiment="1.7B-08",config=c,model_dir=str(model),model_files=R.model_manifest(model) if c["tiny"] else official,
             scripts=scripts(),assets=pins,official=T.OFFICIAL,separation=report,training=training,evaluation=evaluation,
             budget=dict(bytes=80,gen_cap=48,token_filter=False),bootstrap=dict(seed=170808,draws=10000),
             allocation=ALLOC,seal=["SEALED_EVAL_02_MATCH","SEALED_LEGACY_03_MATCH","SEALED_B4_03B_MATCH","SEALED_07_MATCH"],
             dev_selection="mean of four accuracies; earliest tie",diagnostic_min=.85,
             diagnostic_sha=hashlib.sha256(json.dumps(diagnostic(),ensure_ascii=False).encode()).hexdigest())
    p["memkv"] = U.memory_protocol(root,c,p,None)
    for k,v in dev.items():
        R.emit(root/"private"/(k+".json"),v)
    R.emit(root/"protocol.json",p)
    print(*p["seal"], "04=1408 07=240 D=48")
    print("ZERO_LEAKAGE", len(report["comparisons"]), "violations=0")
    print("TRAIN",sum(x["n"] for x in training.values()),"above24",sum(x["above24"] for x in training.values()),
          "max bytes/tokens",max(x["max_bytes"] for x in training.values()), max(x["max_tokens"] for x in training.values()),
          "overflow=0",training["open_compact"])


def safe_note_v5(tok,c,old,raw,ids,eos,noop,*,cap=48):
    hit = len(ids) == cap and ids[-1] not in eos
    fields = raw.split(";")
    if hit:
        fields.pop()
    while fields:
        tail = fields[-1].strip()
        if tail and not tail.endswith((":", "：", "�")) and all(tail.count(a)==tail.count(b) for a,b in ("()", "[]")):
            break
        fields.pop()
    partial = hit or ";".join(fields) != raw
    while fields and not fits_v5(";".join(fields).strip()):
        fields.pop()
    text = old["text"] if noop else (";".join(fields).strip() or old["text"])
    b,t = V.official_size(text)
    require(b<=80,"invalid carried note")
    return dict(text=text,bytes=b,tokens=t,cap_hit=hit,noop_skip=noop,partial_clip=partial and not noop,
                clipped=not noop and text!=raw,gen_tokens=len(ids))


@torch.no_grad()
def rollout(model,tok,streams,c,initial=None,cap=CAP):
    traces = []
    keep, eos = V.keep_id(tok,c), V.stop_ids(model)
    for offset,batch in R.batches(streams,c["eval_batch_size"]):
        state = [V.initial_note(tok,c) for _ in batch]
        if initial:
            for j,n in enumerate(state):
                t = initial[offset+j]
                n.update(text=t,bytes=len(t.encode()),tokens=V.official_size(t)[1])
        rows = [[] for _ in batch]
        for step in range(max(map(len,batch))):
            active = [j for j,b in enumerate(batch) if step<len(b)]
            prompts = [V.prompt(state[j]["text"],[batch[j][step]]) for j in active]
            seq = V.greedy_ids(model,tok,prompts,c,cap=cap)
            for j,ids in zip(active,seq,strict=True):
                raw = V.decoded(tok,ids,c)
                clip = V.safe_note if cap==24 else safe_note_v5
                note = clip(tok,c,state[j],raw,ids,eos,ids[0]==keep,cap=cap)
                state[j] = note
                rows[j].append(note | dict(raw=raw, ids=ids, input_turns=1))
        traces.extend(rows)
    return traces


@torch.no_grad()
def probe(model,tok,adapters,c,rows):
    model.eval()
    # V4 also exercises controlled cache contraction (3 -> 2 -> 1), and the CE slice.
    meta = V.writer_probe(model,tok,adapters,c,rows)
    prompts = [V.prompt(old,turns) for old,turns,_ in rows]
    fast = V.greedy_ids(model,tok,prompts,c,cap=CAP)
    standard = S.generate(model,tok,prompts,c,cap=CAP,system=NOTE_SYSTEM_V4)
    keep = V.keep_id(tok,c)
    same = [ids == (s["ids"][:1] if s["ids"][0]==keep else s["ids"]) for ids,s in zip(fast,standard,strict=True)]
    require(all(same) and meta["controlled_active_widths"]==[3,2,1] and meta["controlled_tuple_cache"],"cache parity")
    return meta | dict(fast_decode_exact_match=sum(same)/len(same),gen_cap=CAP,probe_ids=fast)


def validate(model,tok,adapters,root,c):
    model.eval()
    result = {}
    sets = U.validation_inputs(root)
    for k in ("dev_compact","dev_scoped"):
        dev = R.read(root/"private"/(k+".json"))
        sets[k] = ([x["turns"] for x in dev],B.public_queries({k:dev})[k],[a for x in dev for a in x["gold"]],None)
    for k,(streams,qs,gold,_) in sets.items():
        traces = rollout(model,tok,streams,c)
        notes = [t[-1]["text"] for t in traces]
        with B.naked_base(adapters):
            pred = B.answers(model,tok,qs,c,evidence=notes)
        result[k] = dict(predictions=[x["text"] for x in pred],traces=traces,
                         accuracy=sum(T.em(x,g) for x,g in zip(pred,gold,strict=True))/len(gold))
    return result | dict(selection_score=sum(x["accuracy"] for x in result.values())/4)


def sample(pool,rng,counts):
    rows = []
    for task,qty in ALLOC.items():
        keys = sorted(pool[task])
        for _ in range(qty):
            b = keys[counts[task]%len(keys)]
            bank = pool[task][b]
            if task=="open_compact":
                # Explicit rare stream slots in addition to general bucket rotation.
                if counts[task]%3==2:
                    bank = pool["rare_only"]["new-object"]
            rows.append(rng.choice(bank))
            counts[task]+=1
    rng.shuffle(rows)
    return rows


def selected_path(root,c):
    return root/("cold_input/tiny_v5.safetensors" if c["tiny"] else "cold_input/note_lora.safetensors")


def train(root, p):
    c = p["config"]
    torch.manual_seed(c["seed"])
    rng = random.Random(c["seed"])
    model, tok, _ = R.load_model(p, False)
    before = R.frozen_digest(model)
    adapters = U.attach(model, c)
    tensors = B.lora_tensors(adapters)
    if {id(x) for x in model.parameters() if x.requires_grad} != {id(x) for x in tensors.values()}:
        raise ValueError("Unexpected trainable base tensors")
    optimizer = torch.optim.AdamW(list(tensors.values()), lr=c["lr"], weight_decay=c["weight_decay"])
    report, pools = budget(datasets(c), retain=True)
    require(report==p["training"], "unsealed training")
    pools["rare_only"]=budget({"rare_only":list(rare_rows())},True)[1]["rare_only"]
    rows = [pools["habit"]["first-mention"][0], pools["open_robust"]["chat"][0], pools["open_scoped"]["new-object"][0]]
    probe_info = probe(model,tok,adapters,c,rows)
    if (probe_info["no_lora_diff"] != 0 or not 0 <= probe_info["teacher_loss_full_logits_ce_max_abs"] <= 1e-2
            or probe_info["fast_decode_exact_match"] != 1):
        raise ValueError(f"Writer probe failed: {probe_info}")
    cuda = tok.device.type == "cuda"

    def checkpointing(on):
        if cuda and on:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        if cuda and not on:
            model.gradient_checkpointing_disable()
            model.disable_input_require_grads()

    checkpointing(True)
    best, weights = None, None
    curve, counts = [], Counter()
    log = root / "train_log.jsonl"
    with log.open("x", encoding="utf-8") as handle:
        for step in range(1,c["steps"]+1):
            batch=sample(pools,rng,counts)
            lr = B.learning_rate(step, c)
            for group in optimizer.param_groups:
                group["lr"] = lr
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with R.timing(tok.device, runtime := {}):
                loss = 0.
                for _, mini in R.batches(batch, c["train_micro_batch_size"]):
                    mean = U.teacher_loss(model, V.answer_batch(tok, mini, c)).sum() / len(batch)
                    if not torch.isfinite(mean):
                        raise ValueError("Nonfinite training loss")
                    mean.backward()
                    loss += mean.item()
                grad = torch.nn.utils.clip_grad_norm_(list(tensors.values()), c["grad_clip"], error_if_nonfinite=True)
                optimizer.step()
            item = dict(step=step, loss=loss, lr=lr, grad_norm=grad.item(), runtime=runtime)
            if step % c["eval_every"] == 0 or step == c["steps"]:
                checkpointing(False)
                metrics = validate(model, tok, adapters, root, c)
                snapshot = {key: w.detach().to(device="cpu", copy=True).contiguous() for key, w in tensors.items()}
                v = item["validation"] = dict(step=step, lora_tensor_sha256=U.adapter_digest(snapshot), **metrics)
                curve.append(v)
                if best is None or v["selection_score"] > best["selection_score"]:
                    best, weights = v, snapshot
                if step < c["steps"]:
                    checkpointing(True)
                print(f"Step {step}: selection={v['selection_score']:.4f}, selected={best['step']}", flush=True)
            handle.write(json.dumps(item, allow_nan=False) + "\n")
            if "validation" in item or step % 10 == 0:
                handle.flush()
    with B.naked_base(adapters):
        after = R.frozen_digest(model)
    if before != after:
        raise ValueError("Training changed frozen weights")
    path = selected_path(root,c)
    if path.exists():
        raise FileExistsError(path)
    R.save_file(weights, path)
    B.load_lora(adapters, path)
    selected_probe = probe(model,tok,adapters,c,rows)
    if selected_probe["fast_decode_exact_match"] != 1.:
        raise ValueError(f"Selected adapter failed fast decode equivalence: {selected_probe}")
    R.emit(root / "train_summary.json", dict(pid=os.getpid(), base_before=before, base_after=after, initial_probe=probe_info,
                                           selected_probe=selected_probe, curve=curve, samples=dict(counts), selected_step=best["step"],
                                           trainable_parameters=sum(t.numel() for t in tensors.values()),
                                           selected_lora_tensor_sha256=U.adapter_digest(weights), 
                                           sha256=R.hashes(root, [path,log])))
    print(f"Fast decode initial={probe_info['fast_decode_exact_match']} selected={selected_probe['fast_decode_exact_match']}; "
          f"no_lora={probe_info['no_lora_diff']}; CE={probe_info['teacher_loss_full_logits_ce_max_abs']}", flush=True)


OLD, FIX, NEW = "v4_turn_cap24", "v4_turn_cap48", "v5_turn_cap48"
TURN, ZERO, DONOR, HYBRID = "note_v5_turn", "heuristic_v5_short", "donor_v5_turn", "hybrid_v5_turn"
STRESS, DIAG = "stress_07","D_debiased"
ADAPTER = "cold_input/note_lora.safetensors"


def banks(c):
    extra = R.read(FOUR/"private/eval_extra.json")
    streams = {B.A:R.read(FOUR/"private/eval_streams.json")} | {k:[x["turns"] for x in eps] for k,eps in extra.items()}
    questions = {B.A:R.read(FOUR/"cold_input/queries.json")} | R.read(FOUR/"cold_input/queries_extra.json")
    cases = R.read(SEVEN/"private/cases.json")
    if c["tiny"]:
        for k in streams:
            n = 64 if k==B.A else 2
            indexes = list(range(n)) if k!=B.B3 else list(range(0,len(streams[k]),24))
            streams[k] = [streams[k][i] for i in indexes]
            questions[k] = [q | dict(row=indexes.index(q["row"])) for q in questions[k] if q["row"] in indexes]
        cases = [r for r in cases if r["iid"] % (12 if r["bank"] in (T.BANKS[0],T.BANKS[4]) else 24)<2]
    streams[STRESS] = [[e["text"] for e in r["events"]] for r in cases]
    questions[STRESS] = [dict(row=i,qid=r["iid"],question=r["question"],bystander=r["bystander"],
                              component=r["component"]) for i,r in enumerate(cases)]
    streams[DIAG] = [[x["events"][0]["text"]] for x in diagnostic()]
    questions[DIAG] = [dict(qid=i,row=i,question=x["question"]) for i,x in enumerate(diagnostic())]
    return streams,questions,cases


def state_path(root,key):
    return root/"cold_input"/(key+".safetensors")


def bank(root,k):
    return {int(layer):v for layer,v in R.load_file(state_path(root,k)).items()}


def write_states(root,reader,p,streams):
    c = p["config"]
    for k,seqs in streams.items():
        if not c["tiny"] and k==STRESS:
            tensors = R.load_file(SEVEN/"cold_input/states.safetensors")
        elif not c["tiny"] and k in V.MIRRORED:
            tensors = R.load_file(FOUR/f"cold_input/memkv_bf16_{k}.safetensors")
        else:
            states,idx = D.encode_states([dict(events=[dict(text=s) for s in seq]) for seq in seqs],
                                         reader.mm,reader.tok,c,p["memkv"]["config"])
            tensors = {str(layer):v[idx].contiguous() for layer,v in states.items()}
        require(len(tensors)==6 and all(t.dtype==torch.bfloat16 and len(t)==len(seqs) for t in tensors.values()),"invalid state")
        R.save_file(tensors,state_path(root,k))


def paired_signals(reader,qs,texts,states):
    out = []
    for pos,rows in R.batches(qs,reader.c["eval_batch_size"]):
        names = [r["question"] for r in rows]
        notes = texts[pos:pos+len(rows)]
        slots = D.state_batch(states,[q["row"] for q in rows],reader.tok.device)
        out.extend(reader.signals(names,notes,lambda _: slots,static=True))
    return out


def route(s):
    return {"05b_router":"ANSWER_NOTE" if s["p_old"]>=thresholds()[1]["tau_router"] else "ANSWER_MEMKV",
            **{"safety_only_"+key:L.decision(pol,s,*thresholds(),no_ask=True)
               for key,pol in zip(("05b","sym"),T.POLICIES[1:])}}


from functools import lru_cache


@lru_cache(maxsize=1)
def thresholds():
    return (R.read(T.RUNS/T.LEGACY[-1]/"cold_input/loop_thresholds.json"),
            R.read(T.RUNS/T.LEGACY[-2]/"cold_input/thresholds.json"))


def normal_read(reader,qs,texts,states=None):
    out = []
    for start,batch in R.batches(qs,reader.c["eval_batch_size"]):
        names = [q["question"] for q in batch]
        prompts = D.prompt_list(names,texts[start:start+len(batch)])
        slots = None if states is None else D.state_batch(states,[r["row"] for r in batch],reader.tok.device)
        out.extend(T.decode(reader,prompts,state=slots))
    return out


def benchmark(root,reader,streams):
    c, m, tok = reader.c, reader.model, reader.tok
    timing = {}
    for key,path in (("03b",V.V3_ROOT/ADAPTER),("V4_Turn",reader.writer_path),("V5_Turn",selected_path(root,c))):
        B.load_lora(reader.writer,reader.writer_path if c["tiny"] and key=="03b" else path)
        run = {"03b":U.rollout,"V4_Turn":V.fast_rollout,"V5_Turn":rollout}[key]
        for width,n in ((48,48),(1,8)):
            cfg = c | dict(eval_batch_size=width)
            subset = [streams[0][:1]] if c["tiny"] else streams[:n]
            run(m,tok,[subset[0][:1]],cfg)
            with R.timing(tok.device,stats:={}):
                run(m,tok,subset,cfg)
            turns = sum(map(len,subset))
            timing.setdefault(str(width),{})[key] = stats | dict(turns=turns,ms_per_turn=1000*stats["seconds"]/turns)
    return timing


def history(reader,seqs,cap=48,seed=None):
    with D.attach_read(reader.model,reader.mm,None):
        return rollout(reader.model,reader.tok,seqs,reader.c,seed,cap)


def final(traces):
    return [t[-1]["text"] for t in traces]


def stress_writes(reader,streams,cases,cap):
    tickets = {x["iid"]:x for x in R.read(SEVEN/"private/simulator.json")}
    base = history(reader,streams,cap)
    initial = [r["seed"] or row[-1]["text"] for r,row in zip(cases,base,strict=True)]
    # Fixed reply intervention, never conditioned on a policy. Keep pre-intervention reads too.
    ids = [i for i,r in enumerate(cases) if r["bank"]==T.BANKS[4] or r["shape"] in T.FORCED]
    replies,scopes = [],[None]*len(cases)
    for i in ids:
        ticket = tickets[cases[i]["iid"]]
        if cases[i]["bank"]==T.BANKS[4]:
            require(T.simulated(ticket["scripted"],ticket)["valid"],"S5 script rejected")
        replies.append(ticket["own"])
        scopes[i] = ticket["scopes"][0]
    after = history(reader,replies,cap,[initial[i] for i in ids])
    texts = initial.copy()
    for i,n in zip(ids,final(after),strict=True):
        texts[i] = n
    return dict(initial=initial,final=texts,scope=scopes),dict(base=base,reply=after,index=ids)


@torch.no_grad()
def write(root,p):
    streams,qs,cases = banks(p["config"])
    reader = T.Reader(root,p,attach_writer=True)
    before = reader.fingerprint()
    traces,notes,runtime = {},{},{}
    with B.naked_base(reader.writer):
        write_states(root,reader,p,streams)
        for k in V.SUITES:
            traces[k] = {ZERO:history(reader,streams[k])}
            notes[k] = {ZERO:final(traces[k][ZERO])}
        with D.attach_read(reader.model,reader.mm,None):
            full = D.generate(reader.model,reader.tok,full_prompts(),reader.c)[0]
        R.emit(root/"private/fullcomp.json",full)
    with D.attach_read(reader.model,reader.mm,None):
        speed = benchmark(root,reader,streams[B.A])
    for k in V.SUITES:
        with R.timing(reader.tok.device,row:={}):
            tr = history(reader,streams[k])
        traces[k][TURN] = tr
        notes[k][TURN] = final(tr)
        runtime[k] = row | V.telemetry(tr)
    diag = history(reader,[[e["text"] for e in r["events"]] for r in diagnostic()])
    traces[DIAG] = diag
    notes[DIAG] = dict(initial=[t[0]["text"] for t in diag],final=final(diag))
    notes[STRESS],traces[STRESS] = {},{}
    orig = reader.c
    reader.c = orig | dict(eval_batch_size=32 if orig["tiny"] else 8)
    for key,cap in ((NEW,48),(OLD,24),(FIX,48)):
        if key==OLD:
            B.load_lora(reader.writer,reader.writer_path)
        notes[STRESS][key],traces[STRESS][key] = stress_writes(reader,streams[STRESS],cases,cap)
    reader.c = orig
    with B.naked_base(reader.writer):
        n = ((63//orig["eval_batch_size"])+1)*orig["eval_batch_size"]
        batch = qs[B.A][:n]
        hot = paired_signals(reader,batch,[notes[B.A][TURN][r["row"]] for r in batch],bank(root,B.A))[:64]
    require(len(hot)==64 and before==reader.fingerprint(),"writer changed frozen assets")
    R.emit(root/"hot_ref.json",hot)
    R.emit(root/"private/traces.json",traces)
    R.emit(root/"cold_input/notes.json",notes)
    R.emit(root/"cold_input/questions.json",qs)
    R.emit(root/"write_summary.json",dict(speed=speed,runtime=runtime,frozen=before))


def ask(reader,qs,notes,system):
    result = []
    for start,batch in R.batches(qs,reader.c["eval_batch_size"]):
        prompts = [f"已有资料：{notes[start+i]}\n原问题：{T.question_core_display(q['question'])}" for i,q in enumerate(batch)]
        with D.attach_read(reader.model,reader.mm,None):
            result.extend(S.generate(reader.model,reader.tok,prompts,reader.c,cap=reader.c["ask_tokens"],system=system))
    return result


def blind(root):
    def hook(event,args):
        if event=="open" and isinstance(args[0],(str,bytes,os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            if "private" in (v.lower() for v in path.parts) or path.name in ("hot_ref.json","interaction_trace.json","case_scores.json","result.json"):
                raise PermissionError("forbidden cold input")
    sys.addaudithook(hook)
    for f in (root/"private/traces.json",FOUR/"private/truth.json",SEVEN/"private/cases.json",root/"hot_ref.json"):
        try:
            f.open("rb").close()
        except PermissionError:
            continue
        raise AssertionError(f)


@torch.no_grad()
def cold_eval(root,p):
    reader = T.Reader(root,p,attach_writer=False)
    before = reader.fingerprint()
    notes,questions = [R.read(root/f"cold_input/{k}.json") for k in ("notes","questions")]
    out = {}
    for k,qs in questions.items():
        g,states = notes[k],bank(root,k)
        if k in V.SUITES:
            n = [g[TURN][q["row"]] for q in qs]
            vals = {TURN:paired_signals(reader,qs,n,states),
                    ZERO:normal_read(reader,qs,[g[ZERO][q["row"]] for q in qs]),
                    HYBRID:normal_read(reader,qs,n,states)}
            if k!=B.B3:
                vals[DONOR] = normal_read(reader,qs,[g[TURN][q["row"]^1] for q in qs])
        elif k==DIAG:
            vals = {stage:paired_signals(reader,qs,texts,states) for stage,texts in g.items()}
            vals["old_ask"] = ask(reader,qs,g["initial"],T.ASK_SYS)
            vals["new_ask"] = ask(reader,qs,g["initial"],ASK_SYS_V5)
        else:
            vals = {}
            for key,record in g.items():
                scoped = [q | dict(question=T.scoped(q["question"],scope)) for q,scope in zip(qs,record["scope"],strict=True)]
                post = paired_signals(reader,scoped,record["final"],states)
                idx = [i for i,q in enumerate(qs) if record["initial"][i]!=record["final"][i] or record["scope"][i]]
                pre = post.copy()
                for i,y in zip(idx,paired_signals(reader,[qs[i] for i in idx],[record["initial"][i] for i in idx],states),strict=True):
                    pre[i]=y
                vals[key]=dict(initial=pre,final=post)
                for role in ("bystander","component"):
                    ids = [i for i,q in enumerate(qs) if q[role]]
                    prompts = [qs[i] | dict(question=qs[i][role]) for i in ids]
                    for stage in ("initial","final"):
                        vals[key][role+"_"+stage] = dict(zip(map(str,ids),normal_read(reader,prompts,[record[stage][i] for i in ids]),strict=True))
        out[k] = vals
        print("COLD",k,len(qs),flush=True)
    require(before==reader.fingerprint(),"cold reader mutation")
    R.emit(root/"blind.json",out)
    R.emit(root/"cold_summary.json",dict(frozen=before,private_open_blocked=True))


def identity_echo(text):
    return int(bool(re.search(r"哪一?位|哪个人|哪个身份|什么身份|哪[个种]场[合景]|指的是谁",text)))


def measured(root):
    out = R.read(root/"blind.json")
    traces = R.read(root/"private/traces.json")[STRESS]
    qs = R.read(root/"cold_input/questions.json")
    cases = R.read(SEVEN/"private/cases.json")
    references = R.read(SEVEN/"private/reference.json")
    legacy = B.case_metadata(FOUR)
    full = R.read(root/"private/fullcomp.json")
    rows = []
    for k,queries in qs.items():
        z = out[k]
        for i,q in enumerate(queries):
            idx = q["qid"]
            if k in V.SUITES:
                r = legacy[k][idx]
                shape = "/".join(str(r[t]) for t in ("task","split","parent_shape","shape") if t in r)
                s = z[TURN][i]
                pred = {TURN:s["note_answer"],B.MEM:s["mem_answer"],ZERO:z[ZERO][i],HYBRID:z[HYBRID][i]}
                pred.update({m:L.outcome(s,a) for m,a in route(s).items()})
                if k!=B.B3:
                    pred[DONOR] = z[DONOR][i]
                rates = {m:T.em(y,r["gold"]) for m,y in pred.items()}
                if DONOR in pred:
                    rates["donor_follow"] = T.em(pred[DONOR],r["donor_gold"])
                pair = r["row"]//2 if k!=B.B3 else r["row"]%24
                bank_name = k
            elif k==STRESS:
                r = cases[idx]
                shape, pair, bank_name = r["shape"],r["pair"],r["bank"]
                gold = r["gold"]
                rates = {"FullComp":T.em(references[idx]["complete"],gold)}
                for key in (OLD,FIX,NEW):
                    s,init = z[key]["final"][i],z[key]["initial"][i]
                    rates[key] = T.em(s["note_answer"],gold)
                    rates[key+"_before"] = T.em(init["note_answer"],gold)
                    if r["bystander"]:
                        for stage in ("initial","final"):
                            side = z[key]["bystander_"+stage][str(i)]
                            rates[key+"_side_"+stage] = T.em(side,r["bystander_gold"])
                    if r["component"]:
                        rates[key+"_atomic"] = T.em(z[key]["component_final"][str(i)],r["component_gold"])
                    track = traces[key]
                    tr = track["reply"][track["index"].index(i)] if i in track["index"] else track["base"][i]
                    last = tr[-1]
                    for metric in ("cap_hit","partial_clip","clipped","noop_skip"):
                        rates[key+"_"+metric] = int(last[metric])
                    rates[key+"_gold_in_raw"] = int(gold in last["raw"])
                    rates[key+"_gold_in_final"] = int(gold in last["text"])
                for mode in ("05b","sym"):
                    rates["v5_safe_"+mode] = T.em(L.outcome(s,route(s)["safety_only_"+mode]),gold)
                rates["initial_h_note"] = init["h_note"]
                for pol,action in init["actions"].items():
                    rates[pol+"_ask"] = int(action=="ASK_CLARIFY")
            else:
                x = diagnostic()[idx]
                shape,pair,bank_name = x["shape"],x["pair"],DIAG
                a,b = z["initial"][i],z["final"][i]
                rates = dict(FullComp=T.em(full[i],x["gold"]),initial=T.em(a["note_answer"],x["gold"]),
                             final=T.em(b["note_answer"],x["gold"]),h_note=a["h_note"],h_final=b["h_note"])
                for key in ("old_ask","new_ask"):
                    rates[key+"_identity_echo"] = identity_echo(z[key][i]["text"])
                for pol,action in a["actions"].items():
                    rates[pol+"_ask"] = int(action=="ASK_CLARIFY")
                    rates[pol+"_final"] = T.em(L.outcome(b,b["actions"][pol]),x["gold"])
            rows.append(dict(bank=bank_name,shape=shape,pair=pair,qid=idx,metrics=rates))
    return rows


def contrasts(bank):
    if bank in V.SUITES:
        return [(TURN,m) for m in (ZERO,HYBRID,B.MEM,"05b_router","safety_only_05b","safety_only_sym",DONOR)
                if bank!=B.B3 or m!=DONOR]
    if bank==DIAG:
        return [("final","initial"),("new_ask_identity_echo","old_ask_identity_echo")]
    return [(FIX,OLD),(NEW,FIX),(NEW,OLD),("v5_safe_05b",NEW),("v5_safe_sym",NEW)]


def summarize(rows):
    result = {}
    groups = defaultdict(list)
    for r in rows:
        for group in (r["bank"],r["bank"]+"/"+r["shape"]):
            groups[group].append(r)
    for group,items in groups.items():
        keys = sorted(set.intersection(*(set(r["metrics"]) for r in items)))
        means = {k:sum(r["metrics"][k] for r in items)/len(items) for k in keys}
        bank_name = items[0]["bank"]
        contrasts_here = contrasts(bank_name)
        # One draw per trajectory pair (all roles together). B3 clusters all nine probes by source tuple.
        units = defaultdict(list)
        for r in items:
            units[r["pair"]].append(r)
        strata = defaultdict(list)
        for unit in units.values():
            k = tuple(sorted(r["shape"] for r in unit))
            strata[k].append([sum(r["metrics"][a]-r["metrics"][b] for r in unit) for a,b in contrasts_here])
        rng = np.random.default_rng(170808)
        draws = np.zeros((10000,len(contrasts_here)))
        for k in sorted(strata):
            x = np.asarray(strata[k])
            ix = rng.integers(len(x),size=(10000,len(x)))
            draws += x[ix].sum(1)
        ci = np.quantile(draws/len(items),[.025,.975],axis=0).T
        result[group] = dict(n=len(items),clusters=len(units),means=means,
                             paired={a+" - "+b:dict(delta=means[a]-means[b],ci95=lim.tolist())
                                     for (a,b),lim in zip(contrasts_here,ci,strict=True)})
    return result


def score(root,p):
    hot = R.read(root/"hot_ref.json")
    cold = R.read(root/"blind.json")[B.A][TURN][:64]
    require(hot==cold and len(hot)==64,"hot/cold logits, tokens or gate actions differ")
    rows = measured(root)
    result = summarize(rows)
    if not p["config"]["tiny"]:
        require(all(result[DIAG+"/"+k]["means"]["FullComp"]>=.85 for k in (D1,D2)),"FullComp gate")
    R.emit(root/"case_scores.json",rows)
    R.emit(root/"result.json",dict(stats=result,hot_cold=dict(exact=64,max_abs=0.0)))
    print("SCORE_OK",len(rows),"hot/cold=64/64")


def verify_stage(root,name,cold=False):
    entry = R.read(root/(name+".manifest.json"))
    require(entry["phase"]==name,"bad phase")
    paths = {k:v for k,v in entry["files"].items() if not cold or k.startswith(("cold_input/","tiny_model/","protocol.json"))}
    R.verify(root,paths)
    return entry


def stage(root,phase,tiny):
    if phase=="cold-eval":
        blind(root)
    cold = phase=="cold-eval"
    if phase=="prepare":
        require(not root.exists(),"need fresh 08 directory")
        prior = {}
    else:
        prior = {name:verify_stage(root,name,cold) for name in PHASES[:PHASES.index(phase)]}
        require(not (root/(phase+".manifest.json")).exists(),"already complete")
        p = R.read(root/"protocol.json")
        require(p["experiment"]=="1.7B-08" and p["scripts"]==scripts() and p["assets"]==sources(not cold),"seal drift")
        require(p["model_files"]==R.model_manifest(Path(p["model_dir"])),"model changed")
        tiny = p["config"]["tiny"]
    if tiny:
        torch.set_num_threads(1)
    if phase=="prepare":
        prepare(root,config(tiny))
        p=R.read(root/"protocol.json")
    else:
        {"train":train,"write":write,"cold-eval":cold_eval,"score":score}[phase](root,p)
    require(sources(not cold)==p["assets"] and R.model_manifest(Path(p["model_dir"]))==p["model_files"],"asset mutation")
    known = {f for m in prior.values() for f in m["files"]}
    files = [f for f in sorted(root.rglob("*")) if f.is_file() and f.relative_to(root).as_posix() not in known
             and not f.name.endswith(".manifest.json")]
    require(files,"empty phase")
    R.emit(root/(phase+".manifest.json"),dict(phase=phase,pid=os.getpid(),files=R.hashes(root,files),
                                         previous={k:R.digest(root/(k+".manifest.json")) for k in prior}))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--phase",choices=(*PHASES,"all","precheck"),required=True)
    a.add_argument("--run-dir",type=Path)
    a.add_argument("--tiny",action="store_true")
    a.add_argument("--device",choices=("cpu","cuda"))
    args = a.parse_args()
    if args.phase=="all":
        for phase in PHASES:
            cmd = [sys.executable,"-B",str(Path(__file__).resolve()),"--phase",phase,"--run-dir",str(args.run_dir)]
            if args.tiny:
                cmd.append("--tiny")
            if args.device:
                cmd.extend(["--device",args.device])
            subprocess.run(cmd,check=True)
        return
    R.libraries()
    if args.phase=="precheck":
        return precheck()
    root = args.run_dir.resolve()
    require(root.parent==T.RUNS and re.fullmatch(r"[_a-zA-Z0-9.-]*08[\w.-]*",root.name),"must use a new 08 run")
    if args.phase=="prepare":
        require(args.device in (None, "cpu" if args.tiny else "cuda"),"tiny=cpu, full=cuda")
    stage(root,args.phase,args.tiny)


if __name__=="__main__":
    main()
