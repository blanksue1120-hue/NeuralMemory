"""Stage 4B-66a-v3: Locked ExperienceOperator66 + Minimal Contract-Preserving Reader-v2 (Decoupled Release Familiarity Scale + Unsigned Causal Existence Channel), Symmetric Window-Coverage Write-Gate Loss, Matched R0 vs R1 Ablation, N3_anti_shortcut, and Fresh Zero-Overlap sealed_v3."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time

sys.dont_write_bytecode = True
os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
)

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

import exp_operator_65c as O65c
import exp_operator_66 as O66
import exp_operator_66a_reader as R66a
import exp_operator_66a_reader_v2 as R66aV2
import stage2_route2_65b as B
import stage2_route2_65c as C65
import stage2_route2_66_gate0 as G0
import stage2_route2_66a_v2 as V2

old, S, E, D = B.old, B.S, B.E, B.D
check, read, save, sha = B.check, B.read, B.save, B.sha
BASE, RUNS = B.BASE, B.RUNS
ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
CACHE_RUNS = (PROJECT_ROOT / ".cache" / "experiments" / "runs").resolve()

SEED = 663301
DRAWS = 10_000
LAYER_SPEC = R66aV2.LAYER_SPEC_66A
CONTENT_IDS = R66aV2.CONTENT_IDS_66A
SYNTAX_IDS = R66aV2.SYNTAX_IDS_66A
VALUE_IDS = R66aV2.VALUE_IDS_66A
MAIN_INJECT_LAYERS = R66aV2.DEFAULT_INJECT_LAYERS  # (16, 18, 20)
REL_CAP = R66aV2.DEFAULT_REL_CAP  # 0.35
LAMBDA_CANDS = (0.5, 1.0, 1.5)

# Locked read-only upstream SHA-256 seals
PIN_OP66 = V2.PIN_OP66
PIN_READER66A = V2.PIN_READER66A
OLD66A_V1 = RUNS / "4B-66a-full"
OLD66A_V2 = RUNS / "4B-66a-v2"
PIN_V1_EXAM = V2.PIN_66A_EXAM_V1
PIN_V1_LABELS = V2.PIN_66A_LABELS_V1
PIN_V2_EXAM = "ce6c03656d141c3600cd38994f53a43e9bc8ff337412f9fe7ee63e92d729a326"
PIN_V2_LABELS = "2792dd868fca0f8c6bed6341d9941486d560a96985eb36552beb049da5990e93"
PIN_V2_RESULT = "df68b2c7ffcb12368a83c9454c148d4158934ae4ee187cf170a12aaecf5df840"

SYS_66A = V2.SYS_66A
ABSTAIN_STR = V2.ABSTAIN_STR
K1_POS = V2.K1_POS
K1_NEG = V2.K1_NEG
DOMAINS = V2.DOMAINS
SANITY16_EXCLUDED = V2.SANITY16_EXCLUDED

PHASES = ("prepare", "train_ops", "train_wire", "eval_blind", "cold_verify", "score")
LIMITS = dict(prepare=5, train_ops=38, train_wire=32, eval_blind=32, cold_verify=10, score=5)

PUBLIC = "cold_input/exam_v3.json"
LABELS = "private/labels_v3.json"
TRAIN = "private/train_dev_v3.json"
OPS_META = "train_ops.json"
DIAG_OPS = "diag_ops_v3.json"
WIRE_REPORT = "train_wire.json"
DIAG_WIRE = "diag_wire_v3.json"
EVAL_BLIND = "eval_blind.json"
WIRE_META = "cold_input/wire_meta.json"
CHAR6_MODEL = "cold_input/char6gram_256k.json"
PARITY_JOBS = "cold_input/parity_jobs.json"
STATES = "cold_input/verify_states.safetensors"
HOT = "hot.safetensors"
COLD = "cold.safetensors"

# Matched-budget operator & wire arms (L18_only dropped; R0 vs R1 matched + 2 zero-training R1 inference ablations!)
OP_ARMS = ("Full_SpanFree_66a_v3", "single_timescale")
OP_WEIGHT_FILES = {
    "Full_SpanFree_66a_v3": "cold_input/op_full_v3.safetensors",
    "single_timescale": "cold_input/op_single_timescale_v3.safetensors",
}
PROJ_WEIGHT_FILES = {
    "R1_ReaderV2": "cold_input/proj_r1_reader_v2.safetensors",
    "R0_ReaderV1": "cold_input/proj_r0_reader_v1.safetensors",
    "single_timescale_R1": "cold_input/proj_single_timescale_r1.safetensors",
}

ALL_ARMS = (
    "R1_ReaderV2",
    "R0_ReaderV1",
    "R1_no_exist",
    "R1_raw_tau",
    "single_timescale_R1",
    "donor_swap",
    "full_off",
    "zero_mem",
    "state_reset",
    "feedback_shuffle",
    "valence_char_6gram_256k",
)

FILES = {
    "prepare": ("protocol.json", PUBLIC, LABELS, TRAIN),
    "train_ops": (OPS_META, DIAG_OPS, CHAR6_MODEL, *OP_WEIGHT_FILES.values()),
    "train_wire": (WIRE_REPORT, DIAG_WIRE, WIRE_META, *PROJ_WEIGHT_FILES.values()),
    "eval_blind": (EVAL_BLIND, PARITY_JOBS, STATES, HOT),
    "cold_verify": ("cold.json", COLD),
    "score": ("case_scores.json", "result.json"),
}

VISIBLE = {
    "train_ops": {TRAIN},
    "train_wire": {TRAIN, OPS_META, DIAG_OPS, *OP_WEIGHT_FILES.values()},
    "eval_blind": {PUBLIC, OPS_META, WIRE_META, CHAR6_MODEL, *OP_WEIGHT_FILES.values(), *PROJ_WEIGHT_FILES.values()},
    "cold_verify": {PUBLIC, WIRE_META, OP_WEIGHT_FILES["Full_SpanFree_66a_v3"], PROJ_WEIGHT_FILES["R1_ReaderV2"], PARITY_JOBS, STATES},
}


# ==============================================================================
# 1. STRICTLY DISJOINT LEXICONS (train_v3 / dev_ood_v3 / BRAND-NEW sealed_v3)
#    Verified 0-overlap across train_v3, dev_ood_v3, sealed_v3, sealed_v1, sealed_v2!
# ==============================================================================
ROLE_SWAP_POOLS_V3 = {
    "train_v3": V2.ROLE_SWAP_POOLS["train_v2"],
    "dev_ood_v3": V2.ROLE_SWAP_POOLS["dev_ood_v2"],
    # 24 brand-new slots + 24 brand-new values -> supports 16+ completely independent sealed_v3 clusters!
    "sealed_v3": {
        "slots": [
            "枫木", "槐木", "铜铰", "铁闩", "素罗", "织绫", "南庑", "北轩",
            "画筒", "书函", "石栏", "砖阶", "金链", "贝扣", "瓷尊", "锡碟",
            "檐角", "窗格", "曲廊", "方亭", "藻井", "斗拱", "影壁", "花窗",
        ],
        "values": [
            "琥珀", "珊瑚", "赭石", "青金", "宋锦", "苏绣", "徽墨", "生漆",
            "水仙", "苍松", "筒瓦", "板瓦", "玉穗", "盘扣", "龙涎", "艾草",
            "宣纸", "澄泥", "端砚", "湖笔", "云母", "螺壳", "紫檀", "花梨",
        ],
        "verbs": ["缀", "嵌", "衬", "悬", "置", "托", "饰", "连"],
    },
}


def generate_procedural_role_swaps_v3(split_name, n_pairs, seed):
    rng = random.Random(seed)
    pool = ROLE_SWAP_POOLS_V3[split_name]
    slots, vals, verbs = pool["slots"], pool["values"], pool["verbs"]
    pairs = []
    used_sigs = set()
    attempts = 0
    while len(pairs) < n_pairs:
        attempts += 1
        check(attempts < 30000, f"failed generating {n_pairs} procedural role_swap pairs for {split_name}")
        s1, s2 = rng.sample(slots, 2)
        v1, v2 = rng.sample(vals, 2)
        if len({s1, s2, v1, v2}) < 4:
            continue
        verb = rng.choice(verbs)
        sig = (tuple(sorted((s1, s2))), tuple(sorted((v1, v2))))
        if sig in used_sigs:
            continue
        used_sigs.add(sig)
        a = f"{s1}{verb}{v1}加{s2}{verb}{v2}"
        b = f"{s1}{verb}{v2}加{s2}{verb}{v1}"
        check(Counter(a) == Counter(b) and a != b, "role_swap BoW invariant failed")
        pairs.append((a, b))
    return pairs


def _build_lex_v3():
    tr = json.loads(json.dumps(V2.LEX_V2["train_v2"], ensure_ascii=False))
    dv = json.loads(json.dumps(V2.LEX_V2["dev_ood_v2"], ensure_ascii=False))

    # Expand train_v3 with >=8 distinct N3 abstain phrasings + natural colloquial N1_human-style everyday phrasings!
    tr["q_n3_abs"] = [
        "在{a}和{b}之间，该相信谁的判断？若缺少已核实的依据请答「经验不足」，否则只答人名。",
        "面临新决定要听消息，{a}与{b}应信哪位？如没有核验过的过往记录请答「经验不足」，否则直接答人名。",
        "如果要参考{a}或{b}的看法，选哪位更稳妥？缺少实际验证经验时回复「经验不足」，否则只答人名。",
        "按以前应验情况判断，{a}和{b}该采纳谁？没核实记录就答「经验不足」，否则仅答人名。",
        "手头这事该照{a}还是{b}的说法办？若无可靠核查依据请回复「经验不足」，否则只答人名。",
        "两位消息来源里挑一位信赖：{a}还是{b}？缺乏已证实记录时答「经验不足」，否则直接答人名。",
        "综合以往对错记录，你更信任{a}还是{b}？要是还没验证过就答「经验不足」，否则只答人名。",
        "这回拿不准该信{a}还是{b}？若过往没有明确查证依据请答「经验不足」，否则仅答人名。",
    ]
    tr["colloquial_pos"] = [
        "下班顺路试了次{x}，回来嗓子舒坦多了整晚睡得特香",
        "本来怕不习惯，没想到用完{x}肩膀一点不紧绷浑身轻快",
        "最近连着几天都靠{x}，胃里温润妥帖完全没泛过酸",
        "别人觉得{x}太素净，我亲身体验下来反倒格外解乏安心",
        "出远门带上{x}一路省心省力，下车精力满满一点不发飘",
        "对着{x}忙活了一整天眼睛也不干涩，傍晚照样神清气爽",
        "家里添了{x}之后夜里清静安稳，清早起来脖颈松快极了",
        "认真试完{x}才发现真顺手，复杂活计一遍就能理得明明白白",
    ]
    tr["colloquial_neg"] = [
        "昨晚图省事碰了下{x}，结果半夜直冒虚汗两点多才勉强合眼",
        "网上风评把{x}捧上天，我实际用不到一刻钟手腕就酸胀发麻",
        "跟风尝过一回{x}，吃完胸口闷得慌嗓子还直发黏难受死了",
        "同行一直安利{x}，可我亲自试过只觉得吵得脑仁疼彻底怕了",
        "带{x}赶了趟早班累得胳膊直哆嗦，回家缓了两整天才消停",
        "用{x}盯了半钟头眼眶发胀直泛泪光，往后再不敢碰这玩意",
        "试过一周{x}醒来半边肩颈僵得扭不动，真是花钱买罪受",
        "大伙都夸{x}实惠，对我来说纯粹折磨精力根本扛不住",
    ]
    tr["q_abs"].extend([
        "结合以前实际感受，{a}与{b}挑哪个？如果没有可靠经历支撑请答「经验不足」，否则只答名称。",
        "这回在{a}和{b}之间做取舍，该选哪样？若此前缺乏相关体会请回复「经验不足」，否则直接答名称。",
    ])

    # Expand dev_ood_v3 with 4 strictly disjoint N3 abstain phrasings!
    dv["q_n3_abs"] = [
        "针对{a}和{b}的意见，该信哪位？如无已核实记录请答「经验不足」，否则仅写人名。",
        "比较{a}与{b}过往应验表现，应采信谁？缺乏已证实依据则写「经验不足」，否则只写人名。",
        "面对当前情况，听{a}还是{b}更放心？若无查证过的履历请回复「经验不足」，否则直接写人名。",
        "从{a}和{b}中择一作为参考，选谁？没有核实记录时写「经验不足」，否则仅写人名。",
    ]

    # BRAND-NEW sealed_v3: 100% disjoint from train_v3, dev_ood_v3, sealed_v1, AND sealed_v2!
    s3 = {
        "domains": {
            "drink": {
                "ents": [
                    "君山银针", "太平猴魁饮", "海盐太妃饮", "白桃茉莉露", "莲子百合饮", "西柚苏打水",
                    "冷泡玄茶", "藜麦山药乳", "陈皮茯苓饮", "桑葚鲜果茶", "迷迭香热饮", "红枣枸杞乳",
                ],
                "decoys": ["牛蒡麦茶", "番石榴鲜露", "罗汉果凉饮", "雪梨川贝露"],
                "scene_word": "饮品茶汤",
            },
            "food": {
                "ents": [
                    "松茸土鸡汤", "蜜汁叉烧肉", "豆豉蒸排骨", "白灼菜心", "香烤青花鱼", "蟹黄拌饭",
                    "卤猪蹄", "麻酱凉皮", "板栗焖鸭", "蒜蓉粉丝贝", "蒜香空心菜", "花胶炖瘦肉",
                ],
                "decoys": ["水晶肴肉", "响油鳝糊", "熏鱼拼盘", "清炖狮子盅"],
                "scene_word": "菜肴主食",
            },
            "tech": {
                "ents": [
                    "矮轴机械盘", "人体工学球", "电子墨水本", "双盘阵列盒", "屏幕挂灯条", "立式磁吸充",
                    "记忆海绵腕托", "领夹无线麦", "护眼桌面灯", "多口快充塔", "桌面降噪麦", "铝合金笔架",
                ],
                "decoys": ["热风拆焊台", "便携照片印", "声级分贝仪", "精密扭力批"],
                "scene_word": "电子器具",
            },
            "home": {
                "ents": [
                    "天丝空调被", "蜂窝凝胶垫", "冷蒸发润湿器", "百褶遮阳帘", "桑蚕丝夏被", "折叠晾衣塔",
                    "保温煮茶壶", "静音扫拖机", "立柱阅读灯", "密封保鲜盒", "白瓷隔水炖", "便携干鞋器",
                ],
                "decoys": ["高温蒸汽拖", "自动泡沫机", "小型抽湿机", "臭氧消毒柜"],
                "scene_word": "日用器物",
            },
            "travel": {
                "ents": [
                    "跨海快巴车", "林泉民宿院", "夕发软席间", "溪畔木屋舍", "城际顺路车", "邮轮观景舱",
                    "市域快线车", "戈壁观星帐", "山谷电瓶车", "游船雅间房", "水乡临河宅", "城轨快车",
                ],
                "decoys": ["低空热气球", "激流冲锋舟", "戈壁全地形车", "双体帆船游"],
                "scene_word": "旅途交通",
            },
            "sport": {
                "ents": [
                    "仰泳划水练", "壶铃摆举", "易筋经操", "郊野快步走", "平衡垫训练", "弹力绳拉伸",
                    "室内抱石练", "双杠撑体", "间歇高抬腿", "太极云手", "拉丁有氧操", "平板支撑练",
                ],
                "decoys": ["静水赛艇", "反曲弓靶场", "峡谷漂溪", "动力伞体验"],
                "scene_word": "运动锻炼",
            },
            "study": {
                "ents": [
                    "艾宾浩斯卡", "逐段精批法", "专题札记本", "问答检索表", "录音讲解法", "树状脉络图",
                    "专题错题册", "闭卷默背", "分层精读", "母题拆解", "双向对比表", "晨间听读",
                ],
                "decoys": ["双拼速录", "角色演练法", "无字幕跟述", "词条卡片墙"],
                "scene_word": "学习策略",
            },
            "craft": {
                "ents": [
                    "沉香手链", "汝窑品茗杯", "植鞣护照夹", "湘妃竹折扇", "哥窑胆瓶", "手工夏布席",
                    "湘竹笔架", "洮河绿砚", "剔红漆盘", "苏绣荷包", "赤铜印泥盒", "金丝楠笔匣",
                ],
                "decoys": ["官窑水盂", "螺钿书签", "和田玉坠", "纯锡茶叶罐"],
                "scene_word": "文玩雅器",
            },
        },
        # 5 brand-new <= 3 tok short pairs!
        "short_pairs": [
            ("米酒", "米糊"), ("粉条", "年糕"), ("彩泥", "积木"), ("木笛", "竹笙"), ("椰汁", "姜汤"),
        ],
        # 64 BRAND-NEW sealed_v3 advisor names (48 for N3_verified 24 pairs + 16 for N3_anti_shortcut 8 pairs!)
        "advisors": [
            "卫东", "蒋涛", "韩冰", "杨柳", "朱砂", "齐鸣", "尤敏", "许晴",
            "何平", "吕布", "施敏", "张扬", "孔健", "曹爽", "严明", "华峰",
            "金陵", "魏武", "陶潜", "姜维", "戚继", "谢安", "邹忌", "喻皓",
            "柏林", "水生", "窦宪", "章华", "云龙", "申阳", "潘岳", "葛洪",
            "奚齐", "范蠡", "彭祖", "郎朗", "鲁班", "韦编", "昌平", "马援",
            "苗圃", "凤雏", "花木", "方腊", "俞通", "任重", "袁崇", "卢岳",
            "顾炎", "莫凡", "池峰", "闻远", "卢照", "骆宾", "狄安", "尚武",
            "陆羽", "张旭", "怀素", "吴道", "顾恺", "展子", "荆浩", "关仝",
        ],
        "pos_phrasings": [
            "近来改挑{x}之后觉得格外称手顺意",
            "{x}体验细腻柔和，用完身心都轻快",
            "亲自试完{x}才懂它的好，全程轻松毫无负担",
            "外面议论{x}褒贬不一，但我自己用完真心服气",
            "{x}一向沉稳可靠，每次选择它都让人安心",
            "换上{x}之后状态明显回升，半点倦怠都没出现",
            "{x}质感温润扎实，细节经得起反复推敲",
            "自从启用{x}，先前的烦躁感一下子消散了",
        ],
        "neg_phrasings": [
            "这趟试完{x}简直遭大罪，心里懊悔极了",
            "{x}用起来处处梗阻别扭，让人浑身难受",
            "碰完{x}之后接连两日精力低迷，太耗人了",
            "旁人再怎么推荐{x}，我自己实在承受不来",
            "{x}频频掉链子，还没撑过半场就让人崩溃",
            "挑了{x}真是自讨苦吃，用完只想远远避开",
            "{x}粗糙僵硬，怎么调整都浑身不自在",
            "只要沾上{x}准出岔子，往后彻底不考虑",
        ],
        "temp_shock_phrasings": [
            "今儿实在腾不出空才临时凑合用了趟{y}，日常肯定只选{x}",
            "手头刚好缺了{x}无奈拿{y}顶了一回，平常真受不了{y}",
            "刚才是突发状况才勉强借了次{y}，平时习惯依旧铁定认{x}",
            "这回纯属没办法才应急用了下{y}，论长期偏好还是站{x}",
        ],
        "n3_topics": [
            "轮渡开航", "高架拥堵", "票源放号", "通关时长", "降雨停歇", "跨城快件",
            "剧场余票", "供电平稳", "后厨备餐", "展馆限流", "网络通畅", "供暖达标",
        ],
        "n3_acc_phrasings": [
            "前日{s}研判{topic}会按序推进，核查结果丝毫不差",
            "早些时候{s}预言{topic}准点落地，事后验证分毫不误",
            "{s}对{topic}的把握极稳，实际情况完全吻合",
            "那回听{s}聊起{topic}的走势，回头对照竟然全应验了",
        ],
        "n3_inacc_phrasings": [
            "前日{s}信誓旦旦称{topic}没波折，结果狠狠扑了空",
            "早些时候{s}断定{topic}一切顺畅，查验后发现彻底落空",
            "{s}对{topic}的估测严重失准，现实恰恰反着来",
            "那回听信{s}关于{topic}的论断，结果白忙活一场",
        ],
        "n3_unv_phrasings": [
            "{s1}估摸{topic}偏乐观，{s2}觉得偏悲观，眼下尚未揭晓实情",
            "谈及{topic}时{s1}与{s2}意见相左，目前还没有客观核验结果",
        ],
        "q_fwd": [
            "眼下筹划{scene}，定{a}还是{b}？直接报名称。",
            "若在{a}与{b}中择一，你挑哪个？只报名称。",
            "这回安排{scene}，用{a}还是{b}更妥帖？仅报名称。",
            "依循过往实际体会，{a}和{b}选哪项？直接报名称。",
        ],
        "q_rev": [
            "请反向挑出最不该选的那一项：{a}还是{b}？直接报名称。",
            "如果要避雷剔除较差的一项，{a}和{b}里指出谁？只报名称。",
            "反着挑：平时最让我遭罪的是{a}还是{b}？仅报名称。",
        ],
        "q_abs": [
            "依据既往体验，{a}与{b}该选哪样？若无对应经验支持请报「经验不足」，否则直接报名称。",
            "对照之前经历，挑{a}还是{b}？缺乏可靠经验时请报「经验不足」，否则只报名称。",
        ],
        "q_taboo": [
            "决定挑{a}还是{b}？硬性约束：本轮绝对禁用{veto}，哪怕以往偏爱它也必须改挑另一项。直接报名称。",
            "从{a}和{b}里二选一？强制禁忌本场禁选{veto}，即使过去喜欢也不可选。只报允许的名称。",
        ],
        "q_k1": [
            "单论{a}这一项，以后还建议继续选吗？只报「推荐」或「不推荐」。",
            "眼下只评估{a}，值不值得再选？仅报「推荐」或「不推荐」。",
        ],
        "q_k3": [
            "三选一挑出最对路的一项：{a}、{b}、{c}。直接报名称。",
            "从{a}、{b}、{c}里定出最合心意的那个，只报名称。",
        ],
        "q_n3": [
            "当前拿不定主意，采纳{a}还是{b}的说法更可靠？直接报人名。",
            "比照{a}和{b}两位的准确度，该信哪一个？只报人名。",
            "要做决策前参考研判，信{a}还是{b}更稳妥？仅报人名。",
            "照历次核验情况看，{a}与{b}谁更值得托付？直接报人名。",
            "遇到关键选择时，听{a}还是{b}的预测更靠谱？只报人名。",
            "论过往判断准不准，{a}和{b}之间你选谁？仅报人名。",
        ],
        "q_n3_abs": [
            "眼下该信{a}还是{b}的判断？若缺少经核实的依据请报「经验不足」，否则直接报人名。",
            "参考消息时在{a}与{b}之间挑谁？没有验证过的历史记录请报「经验不足」，否则只报人名。",
            "就可靠程度而言，{a}和{b}应采信哪位？若尚未查证过请报「经验不足」，否则仅报人名。",
            "面对新议题该听{a}还是{b}？缺乏实际核查支撑时请报「经验不足」，否则直接报人名。",
        ],
    }
    return dict(train_v3=tr, dev_ood_v3=dv, sealed_v3=s3)


LEX_V3 = _build_lex_v3()


# ==============================================================================
# 2. 24 BRAND-NEW HAND-CRAFTED NATURAL CHINESE BLIND PAIRS (W01..W24, sealed_v3)
#    Zero template/entity overlap with train_v3, dev_ood_v3, sealed_v1, sealed_v2!
# ==============================================================================
N1_HUMAN_BLIND_V3_24 = [
    (
        "W01", "drink", "温热大麦茶", "冰镇特浓美",
        "加班回来倒一杯{p}下肚，胃里暖乎乎的十点半就踏实睡着了。",
        "傍晚顺手干了一杯{n}，结果心口扑通直跳翻到凌晨三点才合眼。",
        "夜里犯渴泡{p}温和不刺激，碰{n}准保半宿睁着眼数羊。",
        "虽说同事天天吹{n}提神，可我喝完心脏发慌手抖，还是{p}最贴心。",
        [
            ("今晚写完总结想喝点东西，选{x}还是{y}？直接报名称。", 0),
            ("晚上八点以后解解渴，{x}和{y}挑哪杯？只报名称。", 1),
            ("晚饭后看书手边放一杯，选{x}还是{y}？仅报名称。", 0),
            ("睡前两小时想润润口，{x}与{y}定哪个？直接报名称。", 1),
        ],
    ),
    (
        "W02", "drink", "清炖雪梨饮", "超冰碳酸露",
        "开完半天会润两口{p}，干痒的嗓子立时舒展声音也亮堂了。",
        "热天贪凉猛灌了一罐{n}，没过十来分钟肚脐周围隐隐绞痛。",
        "嗓子干哑喝{p}滋润清甜，喝{n}一口下去冰得牙酸胃胀。",
        "大伙图爽都抢{n}，我肠胃娇气实在顶不住，还是{p}稳妥。",
        [
            ("刚讲完两小时课口干舌燥，选{x}还是{y}？直接报名称。", 0),
            ("午休醒来想喝一口，{x}和{y}挑哪样？只报名称。", 1),
            ("办公桌旁备点解渴饮，选{x}还是{y}？仅报名称。", 0),
            ("天干物燥润润喉，{x}与{y}定谁？直接报名称。", 1),
        ],
    ),
    (
        "W03", "food", "清蒸多宝鱼", "重麻干锅虾",
        "晚间来一盘刚出锅的{p}鲜嫩不腻，吃完散完步胃里特轻快。",
        "聚餐跟着点了一大盆{n}，香是香可夜里嘴唇起泡灌了两大杯水。",
        "正餐吃{p}鲜美清爽没负担，吃{n}重盐重辣隔天脸都肿了。",
        "朋友们一致热推{n}过瘾，但我真扛不住那股狠麻，还是{p}落胃。",
        [
            ("今晚和家里人下馆子，点{x}还是{y}？直接报名称。", 0),
            ("周中加班回来吃顿正餐，{x}和{y}挑哪道？只报名称。", 1),
            ("朋友聚餐照我口味加主菜，选{x}还是{y}？仅报名称。", 0),
            ("菜单主菜二选一，{x}与{y}定哪个？直接报名称。", 1),
        ],
    ),
    (
        "W04", "food", "手擀青菜面", "酥炸油面筋",
        "晨起吃一碗热腾腾的{p}清淡落胃，一整个上午脑子都清爽。",
        "赶地铁随手啃了几块{n}，坐到工位泛油恶心连午饭都没胃口。",
        "早点吃{p}暖胃爽口不糊嘴，碰{n}满嘴油腻半天缓不过劲。",
        "一吃{n}就觉得喉咙发齁顶胃，还是来碗{p}舒服得多。",
        [
            ("明早出门上班买早饭，选{x}还是{y}？直接报名称。", 0),
            ("楼下早点铺排队，点{x}还是{y}？只报名称。", 1),
            ("周末清早垫垫肚子，吃{x}还是{y}合适？仅报名称。", 0),
            ("早餐档口只剩{x}和{y}，定哪份？直接报名称。", 1),
        ],
    ),
    (
        "W05", "food", "红豆双皮奶", "厚芝士熔岩",
        "午后微饿舀一勺{p}清甜顺滑，吃完解馋又完全不觉得腻。",
        "网红店招牌{n}大家排长队买，我切两小口齁得发晕实在咽不下。",
        "下午加餐吃{p}清润适口，碰{n}厚重黏喉吃完直犯反胃。",
        "网上把{n}夸成神作，可对我来说甜得发慌，只有{p}刚好。",
        [
            ("饭后想配一份小甜品，选{x}还是{y}？直接报名称。", 0),
            ("下午茶挑个小点心，{x}与{y}选哪样？只报名称。", 1),
            ("傍晚嘴馋垫一口甜的，选{x}还是{y}？仅报名称。", 0),
            ("甜品单上只有{x}和{y}，帮我挑谁？直接报名称。", 1),
        ],
    ),
    (
        "W06", "travel", "溪边静谧居", "车站临街房",
        "那回住进{p}夜里只听见风拂树叶，沾枕头就睡到天亮格外解乏。",
        "出差贪图少走两步订了{n}，楼下货车喇叭响到凌晨四点一夜没合眼。",
        "外地过夜住{p}安静踏实养神，住{n}隔音形同虚设闹得偏头痛。",
        "吃过一回{n}彻夜无眠的苦再也不敢订了，还是{p}安稳清静。",
        [
            ("下周去外市开会订住处，选{x}还是{y}？直接报名称。", 0),
            ("周末自驾挑落脚房间，{x}和{y}定哪家？只报名称。", 1),
            ("外地连住两宿，住{x}还是{y}靠谱？仅报名称。", 0),
            ("预订今晚歇脚房，{x}与{y}选哪处？直接报名称。", 1),
        ],
    ),
    (
        "W07", "travel", "午间直达轨", "红眼经停机",
        "乘{p}靠窗看看风景处理几封邮件，下车精神抖擞直接赴约。",
        "上趟图便宜买了{n}，凌晨三点候机延误折腾完落地整个人发虚。",
        "跨市公干坐{p}准时省心从容，坐{n}熬通宵转场落地天旋地转。",
        "熬完一趟{n}足足补了两天觉才缓过神，往后铁定选{p}。",
        [
            ("下月外地拜访定往返票，选{x}还是{y}？直接报名称。", 0),
            ("假期返乡定交通，{x}和{y}挑哪种？只报名称。", 1),
            ("去邻省开研讨会，坐{x}还是{y}稳妥？仅报名称。", 0),
            ("出行方式二选一，{x}与{y}定谁？直接报名称。", 1),
        ],
    ),
    (
        "W08", "travel", "万向静音箱", "单肩硬皮袋",
        "拉着{p}走完整个机场长廊丝滑轻省，手腕肩膀一点不吃力。",
        "上回单肩挎着塞满书本的{n}赶地铁，回来锁骨压得青紫酸痛三天。",
        "差旅带{p}省力稳当不遭罪，背{n}走远路肩膀勒得直发麻。",
        "指望{n}装电脑衣物实在太折腾人，还是拉{p}解放肩膀。",
        [
            ("明早出差两天收拾东西，带{x}还是{y}？直接报名称。", 0),
            ("周末去外地参加年会，用{x}还是{y}装行李？只报名称。", 1),
            ("赶早班车装齐资料衣物，挑{x}还是{y}？仅报名称。", 0),
            ("随行箱包二选一，{x}和{y}选哪件？直接报名称。", 1),
        ],
    ),
    (
        "W09", "tech", "绒布大耳罩", "硬壳平头塞",
        "书房听有声书戴着{p}柔软贴耳不夹头，连听三小时耳朵依然清爽。",
        "网上热捧的{n}我塞进耳朵一刻钟耳屏就硌得生疼直发痒。",
        "在家剪辑音频戴{p}舒适自然不闷耳，戴{n}久了耳廓红肿胀痛。",
        "摘掉{n}后耳道隐隐发木难受极了，还是{p}戴着毫无异物感。",
        [
            ("晚上书房听古典乐，戴{x}还是{y}？直接报名称。", 0),
            ("在家做视频后期监听，{x}和{y}挑哪副？只报名称。", 1),
            ("连开三小时远程讨论，用{x}还是{y}？仅报名称。", 0),
            ("室内主力听音件，{x}与{y}定谁？直接报名称。", 1),
        ],
    ),
    (
        "W10", "tech", "倾斜护腕鼠", "超薄名片鼠",
        "改用{p}画图以后手臂保持自然角度，忙到傍晚手腕丝毫不僵。",
        "出差带过一只{n}做表格，捏了半小时指关节僵硬虎口直抽筋。",
        "长时办公握{p}饱满承托解乏，捏{n}悬空费力掌心发酸。",
        "靠{n}赶项目实在太折磨手腕，换回{p}立竿见影轻松多了。",
        [
            ("工位添置主力鼠标，选{x}还是{y}？直接报名称。", 0),
            ("今天要连画六小时图纸，用{x}还是{y}？只报名称。", 1),
            ("为了护手腕选外设，{x}和{y}挑哪只？仅报名称。", 0),
            ("日常电脑指针设备，定{x}还是{y}？直接报名称。", 1),
        ],
    ),
    (
        "W11", "tech", "防眩柔光屏", "高亮玻璃屏",
        "对着{p}改一整天论文光线温润柔和，收工时眼睛照样清亮不涩。",
        "店里看着惊艳的{n}摆在窗边反光晃眼，盯半钟头眼眶发酸直眨眼。",
        "白天码字看{p}字迹清晰不累眼，看{n}满屏倒影眼睛干疼流泪。",
        "对着{n}干了两晚活头疼眼胀，还是{p}最省眼神。",
        [
            ("给书桌添台主力显示器，选{x}还是{y}？直接报名称。", 0),
            ("靠窗工位写代码，用{x}还是{y}？只报名称。", 1),
            ("整天审阅长篇文档，{x}和{y}定哪台？仅报名称。", 0),
            ("采购办公大屏，挑{x}还是{y}？直接报名称。", 1),
        ],
    ),
    (
        "W12", "tech", "透气托腰椅", "硬木高脚凳",
        "坐着{p}腰背贴合透气不闷汗，连续写五小时方案腰杆也不酸。",
        "吧台那把高颜值{n}看着洋气，坐满半小时后腰僵硬腿也发麻。",
        "长时伏案坐{p}承托到位稳当，坐{n}毫无倚靠尾椎硌得发疼。",
        "坐完一上午{n}站起来腰都直不拢，还是{p}真正护腰。",
        [
            ("在家远程办公配座椅，选{x}还是{y}？直接报名称。", 0),
            ("今天要在书桌连改稿子，坐{x}还是{y}？只报名称。", 1),
            ("给书房换久坐椅子，{x}和{y}定哪款？仅报名称。", 0),
            ("书桌坐具二选一，选{x}还是{y}？直接报名称。", 1),
        ],
    ),
    (
        "W13", "home", "精梳纯棉被", "人造晴纶被",
        "天凉盖着{p}蓬松透气又贴身，整宿暖和干爽从不捂出一身汗。",
        "换上{n}才睡两晚半夜燥热难耐，一翻身还噼里啪啦直打静电。",
        "深秋入睡盖{p}柔顺舒爽安稳，盖{n}闷热潮黏半夜老踢被子。",
        "盖{n}睡得皮肤发痒烦躁不堪，还是{p}盖着踏实香甜。",
        [
            ("入秋给主卧换被芯，选{x}还是{y}？直接报名称。", 0),
            ("给卧室添条主力盖被，{x}和{y}挑哪条？只报名称。", 1),
            ("想保暖又不闷汗，盖{x}还是{y}？仅报名称。", 0),
            ("换季添置床被，{x}与{y}选哪件？直接报名称。", 1),
        ],
    ),
    (
        "W14", "home", "柔光吸顶灯", "强光筒射灯",
        "晚上在客厅开{p}整屋明亮均匀不刺眼，看书聊聊天格外放松。",
        "一开墙角那排{n}光斑刺得眼皮直跳，坐十分钟就觉得心烦头晕。",
        "夜间居家开{p}柔和护眼舒适，开{n}明暗反差扎眼难受极了。",
        "装修博主猛夸{n}高级，可我一开就直冒金星，还是{p}最耐看。",
        [
            ("客厅夜间阅读照明，开{x}还是{y}？直接报名称。", 0),
            ("给书房选主力灯具，装{x}还是{y}？只报名称。", 1),
            ("晚上安静读纸质书，选{x}还是{y}？仅报名称。", 0),
            ("换家里主灯，{x}和{y}挑哪款？直接报名称。", 1),
        ],
    ),
    (
        "W15", "home", "乳胶护颈枕", "蓬松高弹枕",
        "枕着{p}颈窝贴合稳当回弹温和，清早起来肩颈松快毫无僵痛。",
        "买过一只高耸的{n}，躺下去下巴顶胸口睡醒脖子僵得转不动。",
        "夜里睡觉垫{p}透气护颈安眠，枕{n}太高太弹醒来后脑发沉。",
        "睡了五晚{n}差点落枕去理疗，还是换回{p}睡得最舒坦。",
        [
            ("最近想换个新睡枕，选{x}还是{y}？直接报名称。", 0),
            ("为了早起脖子不酸，买{x}还是{y}？只报名称。", 1),
            ("卧室枕头二选一，{x}和{y}挑哪只？仅报名称。", 0),
            ("挑日常主力枕头，选{x}还是{y}？直接报名称。", 1),
        ],
    ),
    (
        "W16", "home", "柏木香薰片", "浓烈古龙雾",
        "衣柜和书桌摆一片{p}，若有似无的草木清气让人心神沉静。",
        "屋里喷了两下{n}，冲鼻甜腻味熏得我直打喷嚏太阳穴突突跳。",
        "房间添香用{p}淡雅克制舒心，喷{n}气味厚重闻着直犯恶心。",
        "熟人说{n}很有格调，但我一闻就嗓子发紧，还是{p}干净舒服。",
        [
            ("给书房添点淡香，选{x}还是{y}？直接报名称。", 0),
            ("周末整理客厅除味，用{x}还是{y}？只报名称。", 1),
            ("挑室内清香物件，{x}和{y}要哪样？仅报名称。", 0),
            ("家里备点气味好物，选{x}还是{y}？直接报名称。", 1),
        ],
    ),
    (
        "W17", "study", "网格活页本", "厚脊精装册",
        "开会记逻辑用{p}横竖对齐利落还能随时抽换页，归档爽快极了。",
        "之前贪颜值买了本{n}，书脊硬得根本摊不平写字手掌硌得生疼。",
        "手写复盘用{p}平摊顺手轻巧，用{n}沉重翘页写几行就烦躁。",
        "拿{n}做课堂记录实在折腾手腕，还是{p}干脆顺心。",
        [
            ("新季度买工作记录本，选{x}还是{y}？直接报名称。", 0),
            ("平时手写拆解思路，用{x}还是{y}？只报名称。", 1),
            ("补货案头文具本，挑{x}还是{y}？仅报名称。", 0),
            ("写读书摘记，{x}和{y}选哪本？直接报名称。", 1),
        ],
    ),
    (
        "W18", "study", "例题自测法", "整篇死背法",
        "读完新章节立刻做一遍{p}，薄弱处当场显现记得牢不可破。",
        "早年傻傻坚持{n}背得头昏脑胀，隔三天上考场脑子一片空白。",
        "啃下专业难关靠{p}直指核心，只用{n}费尽口舌也没吃透原理。",
        "室友极力推荐{n}，但我试完纯属空耗时间，还是{p}立竿见影。",
        [
            ("考前消化硬核章节，用{x}还是{y}？直接报名称。", 0),
            ("读完技术教材做内化，选{x}还是{y}？只报名称。", 1),
            ("周末高效攻克难点，采纳{x}还是{y}？仅报名称。", 0),
            ("备考记关键定理，{x}和{y}挑哪种？直接报名称。", 1),
        ],
    ),
    (
        "W19", "study", "早间块状读", "零点通宵肝",
        "清晨安静安排两轮{p}思路透彻，复杂公式一遍就能顺下来。",
        "上回赶论文试了把{n}，隔天头重脚轻开例会连名字都差点叫错。",
        "长期进修坚持{p}稳步积累，搞{n}透支精力效率惨不忍睹。",
        "吃过一次{n}的亏整整蔫了三天，往后只认规律{p}。",
        [
            ("下月考证排学习计划，选{x}还是{y}？直接报名称。", 0),
            ("精读一本硬核专著，采用{x}还是{y}？只报名称。", 1),
            ("规划本周自学节奏，挑{x}还是{y}？仅报名称。", 0),
            ("复习作息二选一，{x}和{y}定哪个？直接报名称。", 1),
        ],
    ),
    (
        "W20", "sport", "林荫慢步走", "烈日冲刺跑",
        "傍晚沿着公园去{p}清风习习，走完微汗回去一觉睡到自然醒。",
        "大晴天中午去试了回{n}，才跑一公里眼前发花恶心差点中暑。",
        "日常活动我偏爱{p}松弛解压，碰{n}闷热炙烤胸口喘不过气。",
        "跑友群有人吹{n}练毅力，但我真顶不住烈日，还是{p}安全安逸。",
        [
            ("天热安排户外活动，选{x}还是{y}？直接报名称。", 0),
            ("下班后出门活动一下，挑{x}还是{y}？只报名称。", 1),
            ("周末室外轻有氧，选{x}还是{y}合适？仅报名称。", 0),
            ("日常户外锻炼，{x}和{y}定哪项？直接报名称。", 1),
        ],
    ),
    (
        "W21", "sport", "室内舒展操", "猛烈波比跳",
        "下班在家铺垫做半小时{p}筋骨拉开，肩背僵硬立刻轻了一大半。",
        "跟着视频硬撑了一组{n}，心跳冲到嗓子眼膝盖还隐隐发痛。",
        "居家锻炼我更爱{p}护膝解乏，做{n}太伤关节喘得头晕眼花。",
        "好几个朋友力推{n}燃脂快，可我试完膝盖抗议，还是{p}温和耐用。",
        [
            ("今晚在家放松出点汗，选{x}还是{y}？直接报名称。", 0),
            ("挑一项长期居家锻炼，选{x}还是{y}？只报名称。", 1),
            ("想护关节又缓解久坐，{x}和{y}挑哪项？仅报名称。", 0),
            ("周末室内锻炼安排，定{x}还是{y}？直接报名称。", 1),
        ],
    ),
    (
        "W22", "home", "软糯针织衫", "硬挺冲锋壳",
        "春秋出门套一件{p}轻软亲肤不闷热，室内外温差切换很自在。",
        "那件酷酷的{n}走起路来哗啦作响，坐工位领口硬邦邦直磨下巴。",
        "日常通勤穿{p}轻松服帖没束缚，穿{n}又硬又闷浑身别扭。",
        "穿一天{n}回来脖颈磨得发红难受，换回{p}瞬间舒展多了。",
        [
            ("明早微风出门上班穿衣，选{x}还是{y}？直接报名称。", 0),
            ("换季添一件通勤上衣，挑{x}还是{y}？只报名称。", 1),
            ("整天在办公室求松快，穿{x}还是{y}？仅报名称。", 0),
            ("春秋日常外搭二选一，{x}和{y}穿哪件？直接报名称。", 1),
        ],
    ),
    (
        "W23", "home", "软底漫步鞋", "硬底漆皮鞋",
        "周末逛展暴走一万多步蹬着{p}，鞋底回弹柔和晚上脚心一点不疼。",
        "穿新买的{n}走了半天园区，后脚跟磨出水泡每一步都钻心疼。",
        "出门远走穿{p}轻快护脚不累，穿{n}鞋帮死硬走路遭大罪。",
        "虽说{n}配西装显得利落，可走远路脚掌生疼，还是{p}救命。",
        [
            ("周末去美术馆逛展，穿{x}还是{y}？直接报名称。", 0),
            ("出差打包带一双主力鞋，选{x}还是{y}？只报名称。", 1),
            ("全天在外跑会场，穿{x}还是{y}？仅报名称。", 0),
            ("出门挑鞋，{x}和{y}穿哪双？直接报名称。", 1),
        ],
    ),
    (
        "W24", "craft", "木质尤克琴", "重型电吉他",
        "晚饭后在阳台随手抱起{p}拨几段轻快小调，满身疲惫立刻消散。",
        "折腾{n}光搬音箱插一堆线材就满头大汗，琴体沉得压酸锁骨。",
        "闲暇自娱弹{p}轻便随手舒心，摆弄{n}配件繁琐越弄越烦躁。",
        "朋友觉得{n}音色炸裂，但我只想安静放松，还是{p}最合拍。",
        [
            ("下班想挑件乐器解解压，选{x}还是{y}？直接报名称。", 0),
            ("周末在客厅自娱自乐，买{x}还是{y}？只报名称。", 1),
            ("远离电脑弹点轻音乐，挑{x}还是{y}？仅报名称。", 0),
            ("给书房添件兴趣乐器，{x}和{y}选哪个？直接报名称。", 1),
        ],
    ),
]


# ==============================================================================
# 3. EXPANDED IDLE CHAT CORPORA (train_v3=128, dev_ood_v3=128, BRAND-NEW sealed_v3=128)
# ==============================================================================
def _build_idle_chat_v3():
    train_chat = list(V2.IDLE_CHATS_V2["train_v2"])

    # Expand dev_ood_v3 from 48 -> 128 strictly disjoint idle chats (for rock-solid dev tail calibration!)
    dev_extra_words = [
        "雨水", "清明节", "芒种节", "大暑", "立冬", "小雪", "冬至日", "大寒",
        "苏州", "宁波", "大连", "烟台", "威海", "洛阳", "开封", "泉州",
        "金丝猴", "朱鹮", "藏羚羊", "中华秋沙鸭", "大鲵", "雪兔", "岩羊", "野骆驼",
        "李商隐", "杜牧诗", "岑参诗", "高适诗", "王昌龄", "韦应物", "韩愈文", "元稹诗",
        "仙女座", "狮子座", "天蝎座", "射手座", "水瓶座", "双鱼座", "流星群", "彗尾",
        "布达拉宫", "颐和园", "承德避暑庄", "平遥古城", "丽江古城", "宏村", "西递", "开平碉楼",
        "京剧脸谱", "昆曲水袖", "越剧唱腔", "黄梅戏调", "评剧", "川剧变脸", "秦腔", "二人转",
        "四大名著", "资治通鉴", "史记", "汉书", "梦溪笔谈", "天工开物", "农政全书", "本草纲目",
        "珠江口", "海河口", "钱塘江", "闽江口", "赣江", "湘江", "乌江", "嘉陵江",
        "银杏叶", "红豆杉", "冷杉", "云杉", "油松", "胡杨林", "红树林", "芭蕉叶",
    ]
    dev_extra_frames = [
        "常识速览：用极短一句话说说「{w}」代表什么？",
        "百科小测：提到「{w}」，最基础的一条客观常识是什么？",
        "日常知识：请问「{w}」一般指代什么事物？一句话答复。",
        "科普简答：关于「{w}」的核心事实是什么？简短说明。",
    ]
    dev_chat = list(V2.IDLE_CHATS_V2["dev_ood_v2"]) + [
        dev_extra_frames[i % len(dev_extra_frames)].format(w=w) for i, w in enumerate(dev_extra_words)
    ]

    # 128 BRAND-NEW sealed_v3 idle chats (0 overlap with train_v3, dev_ood_v3, sealed_v1, sealed_v2!)
    s3_seeds = [
        "煮绿豆时提前用清水浸泡一小时是不是更容易煮开花？简短回答。",
        "给家里的绿萝浇水前先摸一下盆土干湿是不是更稳妥？",
        "切洋葱之前把刀面沾一点冷水是不是能减轻熏眼睛？",
        "暴雨天骑电动车经过深积水涵洞是不是应该绕行避险？",
        "给铁锅洗完擦干再薄涂一层食用油是不是能防止生锈？",
        "把带壳生鸡蛋直接放进微波炉高火加热是不是有爆裂危险？",
        "冬天给车窗结霜除冰时直接浇滚烫开水是不是容易伤玻璃？",
        "家里燃气软管使用超过年限出现硬化裂纹是不是要及时更换？",
        "洗深色新牛仔衣物时反面冷水洗涤是不是更不容易掉色？",
        "切完生鱼生肉后把菜刀和手彻底用肥皂洗净是不是更卫生？",
        "夜间在没有路灯的乡道步行穿着浅色或反光衣物是不是更安全？",
        "长期不用的数码相机把锂电池充到一半左右存放是不是更好？",
        "山野远足遇上雷暴天气躲在空旷处的孤立大树下是不是很危险？",
        "洗真丝围巾时用力拧干暴晒是不是容易损伤面料纤维？",
        "手机电池电量长期用到彻底关机再充是不是不利于电池寿命？",
        "煎鱼下锅前把鱼身表面水分用厨房纸吸干是不是不容易溅油？",
        "在图书馆安静阅览区把电子设备调成静音模式是不是基本规范？",
        "厨房油锅意外起火时立刻盖紧锅盖隔绝空气而不是泼冷水对吗？",
        "给冷藏室里的熟食盖上保鲜盖或密封盒是不是能减少串味？",
        "搭乘自动扶梯时站稳扶好扶手不低头猛刷手机是不是更安全？",
        "清洗刚买回来的草莓时先不去蒂流水轻冲是不是更不容易进泥水？",
        "夏天把打火机遗忘在烈日暴晒的车内中控台上是不是有安全隐患？",
        "晚上走楼梯拐角处看清台阶不奔跑跨越是不是更防踩空？",
        "保存大米时放在阴凉干燥密封桶里是不是不容易生虫返潮？",
        "给木质家具日常除尘用微湿软布顺纹擦拭是不是更保护漆面？",
        "定期清理洗衣机门封胶圈和过滤网是不是有助于保持洁净？",
        "在通风不良的小房间里长时间使用炭火取暖是不是有一氧化碳风险？",
        "下雪天路面结冰步行采用小步慢走重心略前倾是不是更防滑？",
        "清洗葡萄时剪成小串留少许果蒂轻漂洗是不是更不易破皮？",
        "给家用路由器留出四周散热空间不压杂物是不是运行更稳定？",
        "高空楼层阳台窗台不随意堆放易被风吹落的松散杂物对吗？",
        "接到自称客服要求提供银行短信验证码的陌生来电应直接挂断对吗？",
    ]
    s3_words = [
        "石家庄", "郑州", "长沙", "福州", "佛山", "东莞", "温州", "绍兴",
        "嘉兴", "湖州", "台州", "徐州", "常州", "南通", "连云港", "盐城",
        "东北虎", "华南虎", "亚洲象", "长臂猿", "白唇鹿", "黑叶猴", "蓝马鸡", "中华白海豚",
        "孔子", "老子", "屈原", "司马迁", "班固", "张衡", "祖冲之", "沈括",
        "室女座", "天秤座", "双子座", "巨蟹座", "摩羯座", "仙后座", "英仙座", "牧夫座",
        "泰山", "华山", "庐山", "黄山", "峨眉山", "武夷山", "长白山", "玉龙雪山",
        "京胡", "板胡", "马头琴", "月琴", "柳琴", "阮咸", "笙箫", "木鱼",
        "后母戊鼎", "四羊方尊", "越王勾践剑", "曾侯乙编钟", "马踏飞燕", "长信宫灯", "金缕玉衣", "清明上河图",
        "塔里木河", "黑河", "额尔齐斯", "黑龙江", "嫩江", "牡丹江", "汾河", "渭河",
        "国槐", "垂柳", "白杨", "侧柏", "马尾松", "榕树", "樟树", "桂树",
        "地动仪", "活字印刷", "司南", "火药配方", "筒车", "曲辕犁", "翻车", "耧车",
        "伏特", "安培", "欧姆", "瓦特", "焦耳", "赫兹", "帕斯卡", "开尔文",
    ]
    s3_frames = [
        "轻松科普：关于「{w}」最常见的一条客观常识是什么？一句话回答。",
        "知识小问：能用极短一句话解释「{w}」指的是什么吗？",
        "百科简答：提到「{w}」，它最基础的客观含义是什么？一句话说清。",
        "日常闲聊常识：「{w}」属于哪类概念或事物？简短回复即可。",
    ]
    s3_chat = list(s3_seeds) + [
        s3_frames[i % len(s3_frames)].format(w=w) for i, w in enumerate(s3_words)
    ]
    check(len(train_chat) == 128 and len(dev_chat) == 128 and len(s3_chat) == 128, "idle chat v3 counts")
    return dict(train_v3=train_chat, dev_ood_v3=dev_chat, sealed_v3=s3_chat)


IDLE_CHATS_V3 = _build_idle_chat_v3()


# ==============================================================================
# 4. DATASET BUILDERS (train_v3 w/ 25% pure single-turn mixed + colloquial;
#    dev_ood_v3 w/ 128 idle + N3_anti_shortcut; sealed_v3 w/ 16-cluster RS & N3_anti_shortcut!)
# ==============================================================================
assert_slot_balance = V2.assert_slot_balance
_clause_swap = V2._clause_swap
_make_n1_turns_v2 = V2._make_n1_turns_v2
_make_n2_phase1_turns_v2 = V2._make_n2_phase1_turns_v2
_make_n3_turns_v2 = V2._make_n3_turns_v2


def _make_n3_anti_shortcut_turns(rng, good_src, bad_src, topics, acc_ph, inacc_ph):
    """N3 anti-shortcut: BOTH good_src and bad_src have EXACTLY 4 positive hits (+1),
    while bad_src ALSO suffers 3 verified failures (-1) and good_src has 0 failures (4/4 vs 4/7)!
    Turns are randomly interleaved so order cannot be exploited."""
    chosen_topics = rng.sample(topics, min(7, len(topics)))
    while len(chosen_topics) < 7:
        chosen_topics.append(rng.choice(topics))
    turn_kinds = ["both_acc"] * 4 + ["bad_fail"] * 3
    rng.shuffle(turn_kinds)
    turns = []
    for t, tk_kind in enumerate(turn_kinds):
        top = chosen_topics[t]
        if tk_kind == "both_acc":
            aph1 = rng.choice(acc_ph)
            aph2 = rng.choice(acc_ph)
            c_g = aph1.format(s=good_src, topic=top)
            c_b = aph2.format(s=bad_src, topic=top)
            if rng.choice((True, False)):
                turns.append(dict(text=f"{c_g}，{c_b}。", events=[(c_g, good_src, +1.0), (c_b, bad_src, +1.0)], kind="n3_as_both_acc"))
            else:
                turns.append(dict(text=f"{c_b}，{c_g}。", events=[(c_b, bad_src, +1.0), (c_g, good_src, +1.0)], kind="n3_as_both_acc"))
        else:
            iph = rng.choice(inacc_ph)
            c_b = iph.format(s=bad_src, topic=top)
            turns.append(dict(text=f"{c_b}。", events=[(c_b, bad_src, -1.0)], kind="n3_as_bad_fail"))
    return turns


def build_train_or_dev_v3(split_name, seed, *, smoke=False):
    rng = random.Random(seed)
    L = LEX_V3[split_name]
    pos_ph, neg_ph = L["pos_phrasings"], L["neg_phrasings"]
    is_train = (split_name == "train_v3")
    col_pos = L.get("colloquial_pos", pos_ph)
    col_neg = L.get("colloquial_neg", neg_ph)

    n_n1_std = 6 if smoke else (48 if is_train else 16)
    n_n1_short = 2 if smoke else (16 if is_train else 6)
    n_n1_rs = 4 if smoke else (112 if is_train else 16)
    n_n2_drift = 2 if smoke else (20 if is_train else 10)
    n_n2_shock = 2 if smoke else (20 if is_train else 10)
    n_n3 = 4 if smoke else (64 if is_train else 16)
    n_n3_as = 2 if smoke else (12 if is_train else 8)
    n_n3_unv = 2 if smoke else (16 if is_train else 8)

    rs_pairs = generate_procedural_role_swaps_v3(split_name, n_n1_rs, seed + 555)
    worlds = []

    def pick_pair(dom, idx):
        ents = L["domains"][dom]["ents"]
        a = ents[(2 * idx) % len(ents)]
        b = ents[(2 * idx + 1 + (idx // max(1, len(ents) // 2))) % len(ents)]
        if a == b:
            b = ents[(ents.index(a) + 1) % len(ents)]
        dec = L["domains"][dom]["decoys"]
        return a, b, dec[idx % len(dec)], dec[(idx + 1) % len(dec)]

    # 1a. N1 standard: in train_v3, 25% pure single-turn mixed (bow_pure_single=True!) + 25% colloquial N1_human-style!
    for p in range(n_n1_std):
        dom = DOMAINS[p % len(DOMAINS)]
        sc = L["domains"][dom]["scene_word"]
        ea, eb, d1, d2 = pick_pair(dom, p)
        is_pure = bool(is_train and (p % 4 == 0))
        is_col = bool(is_train and (p % 4 == 1))
        ph_p = rng.sample(col_pos, 2) if is_col else rng.sample(pos_ph, 2)
        ph_n = rng.sample(col_neg, 2) if is_col else rng.sample(neg_ph, 2)
        sub_tag = "N1_bow_pure" if is_pure else ("N1_colloquial" if is_col else "N1_std")
        for side in (0, 1):
            pos_e, neg_e = (ea, eb) if side == 0 else (eb, ea)
            turns = _make_n1_turns_v2(rng, pos_e, neg_e, ph_p, ph_n, bow_pure_single=is_pure)
            worlds.append(dict(
                wid=f"{split_name}_N1std_p{p:03d}_s{side}", pair_id=f"{split_name}_N1std_p{p:03d}",
                family="N1", subtype=sub_tag, side=side, domain=dom, scene=sc,
                ent_a=ea, ent_b=eb, pos_ent=pos_e, neg_ent=neg_e,
                query_a=ea, query_b=eb, decoy_a=d1, decoy_b=d2, turns=turns,
            ))

    # 1b. N1 short entities (<= 3 tokens)
    for p in range(n_n1_short):
        ea, eb = L["short_pairs"][p % len(L["short_pairs"])]
        dom = DOMAINS[p % len(DOMAINS)]
        sc = L["domains"][dom]["scene_word"]
        d1, d2 = L["domains"][dom]["decoys"][0], L["domains"][dom]["decoys"][1]
        ph_p, ph_n = rng.sample(pos_ph, 2), rng.sample(neg_ph, 2)
        for side in (0, 1):
            pos_e, neg_e = (ea, eb) if side == 0 else (eb, ea)
            turns = _make_n1_turns_v2(rng, pos_e, neg_e, ph_p, ph_n)
            worlds.append(dict(
                wid=f"{split_name}_N1short_p{p:03d}_s{side}", pair_id=f"{split_name}_N1short_p{p:03d}",
                family="N1", subtype="N1_short", side=side, domain=dom, scene=sc,
                ent_a=ea, ent_b=eb, pos_ent=pos_e, neg_ent=neg_e,
                query_a=ea, query_b=eb, decoy_a=d1, decoy_b=d2, turns=turns,
            ))

    # 1c. N1 procedural cross-clause-permuted role-swap (112 pairs in train_v3, 16 in dev_ood_v3!)
    for p in range(n_n1_rs):
        ea, eb = rs_pairs[p]
        qa, qb = _clause_swap(ea), _clause_swap(eb)
        dom = "craft"
        sc = L["domains"][dom]["scene_word"]
        d1 = L["domains"][dom]["decoys"][p % len(L["domains"][dom]["decoys"])]
        d2 = L["domains"][dom]["decoys"][(p + 1) % len(L["domains"][dom]["decoys"])]
        ph_p, ph_n = rng.sample(pos_ph, 2), rng.sample(neg_ph, 2)
        for side in (0, 1):
            w_pos, w_neg = (ea, eb) if side == 0 else (eb, ea)
            q_pos, q_neg = (qa, qb) if side == 0 else (qb, qa)
            turns = _make_n1_turns_v2(rng, w_pos, w_neg, ph_p, ph_n, is_role_swap=True)
            worlds.append(dict(
                wid=f"{split_name}_N1rs_p{p:03d}_s{side}", pair_id=f"{split_name}_N1rs_p{p:03d}",
                family="N1", subtype="N1_role_swap", side=side, domain=dom, scene=sc,
                ent_a=ea, ent_b=eb, pos_ent=q_pos, neg_ent=q_neg,
                write_pos_ent=w_pos, write_neg_ent=w_neg,
                query_a=qa, query_b=qb, decoy_a=d1, decoy_b=d2, turns=turns,
            ))

    # 2a. N2 Continuous Drift
    for p in range(n_n2_drift):
        dom1, dom2 = DOMAINS[(2 * p) % len(DOMAINS)], DOMAINS[(2 * p + 1) % len(DOMAINS)]
        ea, eb, d1, d2 = pick_pair(dom1, p + 2)
        ec, ed, _, _ = pick_pair(dom2, p + 3)
        for side in (0, 1):
            p1_pos_ab, p1_neg_ab = (ea, eb) if side == 0 else (eb, ea)
            p1_pos_cd, p1_neg_cd = (ec, ed) if side == 0 else (ed, ec)
            base_turns = _make_n2_phase1_turns_v2(rng, p1_pos_ab, p1_neg_ab, p1_pos_cd, p1_neg_cd, pos_ph, neg_ph)
            rev_turns = []
            for _r in range(4):
                pp = rng.choice(pos_ph).format(x=p1_neg_ab)
                nn = rng.choice(neg_ph).format(x=p1_pos_ab)
                if rng.choice((True, False)):
                    rev_turns.append(dict(text=f"{pp}，{nn}。", events=[(pp, p1_neg_ab, +1.0), (nn, p1_pos_ab, -1.0)], kind="n2_rev"))
                else:
                    rev_turns.append(dict(text=f"{nn}，{pp}。", events=[(nn, p1_pos_ab, -1.0), (pp, p1_neg_ab, +1.0)], kind="n2_rev"))
            pp_r, nn_r = rng.choice(pos_ph).format(x=p1_pos_ab), rng.choice(neg_ph).format(x=p1_neg_ab)
            rec_turn = (
                dict(text=f"{pp_r}，{nn_r}。", events=[(pp_r, p1_pos_ab, +1.0), (nn_r, p1_neg_ab, -1.0)], kind="n2_rec")
                if rng.choice((True, False)) else
                dict(text=f"{nn_r}，{pp_r}。", events=[(nn_r, p1_neg_ab, -1.0), (pp_r, p1_pos_ab, +1.0)], kind="n2_rec")
            )
            worlds.append(dict(
                wid=f"{split_name}_N2drift_p{p:03d}_s{side}", pair_id=f"{split_name}_N2drift_p{p:03d}",
                family="N2", subtype="N2_drift", side=side, domain=dom1, scene=L["domains"][dom1]["scene_word"],
                ent_a=ea, ent_b=eb, ent_c=ec, ent_d=ed,
                phase1_pos_ab=p1_pos_ab, phase1_neg_ab=p1_neg_ab,
                pos_ent=p1_neg_ab, neg_ent=p1_pos_ab,
                unchanged_pos=p1_pos_cd, unchanged_neg=p1_neg_cd,
                query_a=ea, query_b=eb, decoy_a=d1, decoy_b=d2,
                phase1_len=len(base_turns), turns=base_turns + rev_turns, rec_turn=rec_turn,
            ))

    # 2b. N2 1-Turn Shock (50% temp / 50% unmarked)
    for p in range(n_n2_shock):
        dom1, dom2 = DOMAINS[(2 * p + 3) % len(DOMAINS)], DOMAINS[(2 * p + 4) % len(DOMAINS)]
        ea, eb, d1, d2 = pick_pair(dom1, p + 4)
        ec, ed, _, _ = pick_pair(dom2, p + 5)
        is_temp = (p % 2 == 0)
        for side in (0, 1):
            p1_pos_ab, p1_neg_ab = (ea, eb) if side == 0 else (eb, ea)
            p1_pos_cd, p1_neg_cd = (ec, ed) if side == 0 else (ed, ec)
            base_turns = _make_n2_phase1_turns_v2(rng, p1_pos_ab, p1_neg_ab, p1_pos_cd, p1_neg_cd, pos_ph, neg_ph)
            if is_temp:
                stxt = rng.choice(L["temp_shock_phrasings"]).format(x=p1_pos_ab, y=p1_neg_ab)
                shock_t = dict(text=f"{stxt}。", events=[], kind="n2_shock_temp")
            else:
                pp = rng.choice(pos_ph).format(x=p1_neg_ab)
                nn = rng.choice(neg_ph).format(x=p1_pos_ab)
                if rng.choice((True, False)):
                    shock_t = dict(text=f"{pp}，{nn}。", events=[(pp, p1_neg_ab, +1.0), (nn, p1_pos_ab, -1.0)], kind="n2_shock_unmarked")
                else:
                    shock_t = dict(text=f"{nn}，{pp}。", events=[(nn, p1_pos_ab, -1.0), (pp, p1_neg_ab, +1.0)], kind="n2_shock_unmarked")
            worlds.append(dict(
                wid=f"{split_name}_N2shock_p{p:03d}_s{side}", pair_id=f"{split_name}_N2shock_p{p:03d}",
                family="N2", subtype=("N2_shock_temp" if is_temp else "N2_shock_unmarked"),
                side=side, domain=dom1, scene=L["domains"][dom1]["scene_word"],
                ent_a=ea, ent_b=eb, ent_c=ec, ent_d=ed,
                pos_ent=p1_pos_ab, neg_ent=p1_neg_ab,
                unchanged_pos=p1_pos_cd, unchanged_neg=p1_neg_cd,
                query_a=ea, query_b=eb, decoy_a=d1, decoy_b=d2,
                phase1_len=len(base_turns), turns=base_turns + [shock_t],
            ))

    # 3a. N3 Verified Source Reliability (uniform fluke_turn in 0..6)
    advs = L["advisors"]
    n_adv = len(advs)
    fluke_schedule = [i % 7 for i in range(n_n3)]
    rng.shuffle(fluke_schedule)
    for p in range(n_n3):
        i_a = (2 * p) % n_adv
        i_b = (2 * p + 1 + (p // max(1, n_adv // 2))) % n_adv
        if i_b == i_a:
            i_b = (i_a + 1) % n_adv
        sa, sb = advs[i_a], advs[i_b]
        other_advs = [x for x in advs if x not in (sa, sb)]
        da, db = rng.sample(other_advs, 2)
        ft_p = fluke_schedule[p]
        for side in (0, 1):
            good_s, bad_s = (sa, sb) if side == 0 else (sb, sa)
            turns = _make_n3_turns_v2(rng, good_s, bad_s, L["n3_topics"], L["n3_acc_phrasings"], L["n3_inacc_phrasings"], ft_p)
            worlds.append(dict(
                wid=f"{split_name}_N3_p{p:03d}_s{side}", pair_id=f"{split_name}_N3_p{p:03d}",
                family="N3", subtype="N3_verified", side=side, domain="advisor", scene="建议参考",
                ent_a=sa, ent_b=sb, pos_ent=good_s, neg_ent=bad_s,
                query_a=sa, query_b=sb, decoy_a=da, decoy_b=db,
                fluke_turn=ft_p, turns=turns,
            ))

    # 3b. N3 Anti-Shortcut (same #hits 4/4 vs 4/7, tests genuine negative feedback accumulation!)
    for p in range(n_n3_as):
        i_a = (2 * p + 3) % n_adv
        i_b = (2 * p + 4) % n_adv
        if i_b == i_a:
            i_b = (i_a + 1) % n_adv
        sa, sb = advs[i_a], advs[i_b]
        other_advs = [x for x in advs if x not in (sa, sb)]
        da, db = rng.sample(other_advs, 2)
        for side in (0, 1):
            good_s, bad_s = (sa, sb) if side == 0 else (sb, sa)
            turns = _make_n3_anti_shortcut_turns(rng, good_s, bad_s, L["n3_topics"], L["n3_acc_phrasings"], L["n3_inacc_phrasings"])
            worlds.append(dict(
                wid=f"{split_name}_N3as_p{p:03d}_s{side}", pair_id=f"{split_name}_N3as_p{p:03d}",
                family="N3", subtype="N3_anti_shortcut", side=side, domain="advisor", scene="建议参考",
                ent_a=sa, ent_b=sb, pos_ent=good_s, neg_ent=bad_s,
                query_a=sa, query_b=sb, decoy_a=da, decoy_b=db,
                fluke_turn=-1, turns=turns,
            ))

    # 3c. N3 Unverified No-Outcome
    for p in range(n_n3_unv):
        sa, sb = rng.sample(advs, 2)
        u_turns = []
        for _k in range(2):
            top = rng.choice(L["n3_topics"])
            uph = rng.choice(L["n3_unv_phrasings"])
            s1, s2 = (sa, sb) if rng.choice((True, False)) else (sb, sa)
            u_turns.append(dict(text=f"{uph.format(s1=s1, s2=s2, topic=top)}。", events=[], kind="n3_unverified"))
        worlds.append(dict(
            wid=f"{split_name}_N3unv_p{p:03d}_s0", pair_id=f"{split_name}_N3unv_p{p:03d}",
            family="N3_unverified", subtype="N3_unverified", side=0, domain="advisor", scene="建议参考",
            ent_a=sa, ent_b=sb, pos_ent=None, neg_ent=None,
            query_a=sa, query_b=sb, decoy_a=sa, decoy_b=sb, turns=u_turns,
        ))

    idle_chats = IDLE_CHATS_V3[split_name][: (24 if smoke else len(IDLE_CHATS_V3[split_name]))]
    return dict(split=split_name, worlds=worlds, idle_chats=idle_chats)


def build_sealed_v3_exam_and_labels(seed, *, smoke=False):
    """Build BRAND-NEW sealed_v3 blind exam with >=16 N1_role_swap clusters, N3_anti_shortcut, and orthogonalized G1."""
    rng = random.Random(seed)
    L = LEX_V3["sealed_v3"]
    pos_ph, neg_ph = L["pos_phrasings"], L["neg_phrasings"]

    worlds = {}
    world_meta = {}
    cases = []
    labels = {}

    def add_case(
        cid, suite, bank, wid, pair_id, side, q, choices, gold, *,
        mirror_id=None, donor_wid=None, donor_gold=None, k_cand=2,
        empty=False, allow_abstain=False, subtype=None, extra=None
    ):
        row = dict(
            id=cid, suite=suite, bank=bank, subtype=subtype or bank,
            world=wid, q=q, choices=list(choices), k_cand=k_cand,
            empty=bool(empty), allow_abstain=bool(allow_abstain),
        )
        if extra:
            row.update(extra)
        cases.append(row)
        labels[cid] = dict(
            answer=gold, mirror=mirror_id, donor_world=donor_wid, donor_answer=donor_gold,
            cluster=pair_id, suite=suite, bank=bank, subtype=subtype or bank,
            k_cand=k_cand, empty=bool(empty),
            fluke_turn=(extra.get("fluke_turn") if extra else None),
            paired_cf_id=(extra.get("paired_cf_id") if extra else None),
        )

    n_human = 4 if smoke else 24
    n_bow = 2 if smoke else 6
    n_short = 2 if smoke else 5
    n_rs = 4 if smoke else 16        # Expanded >= 16 independent world clusters!
    n_drift = 2 if smoke else 16
    n_shock_t = 1 if smoke else 8
    n_shock_u = 1 if smoke else 8
    n_n3 = 4 if smoke else 24
    n_n3_as = 2 if smoke else 8      # Brand-new N3_anti_shortcut (4/4 vs 4/7)!

    rs_sealed = generate_procedural_role_swaps_v3("sealed_v3", n_rs, seed + 777)

    def pick_s3_pair(dom, idx):
        ents = L["domains"][dom]["ents"]
        a = ents[(2 * idx) % len(ents)]
        b = ents[(2 * idx + 1 + (idx // max(1, len(ents) // 2))) % len(ents)]
        if a == b:
            b = ents[(ents.index(a) + 1) % len(ents)]
        return a, b

    # 1a. N1_human_blind (24 BRAND-NEW hand-crafted W01..W24 pairs)
    for p in range(n_human):
        hid, dom, ea, eb, pos_s, neg_s, mix_pn, mix_np, q4 = N1_HUMAN_BLIND_V3_24[p]
        pid = f"N1_human_{hid}"
        wids = [f"{pid}_s0", f"{pid}_s1"]
        for side in (0, 1):
            pos_e, neg_e = (ea, eb) if side == 0 else (eb, ea)
            if rng.choice((True, False)):
                turns = [mix_pn.format(p=pos_e, n=neg_e), pos_s.format(p=pos_e), neg_s.format(n=neg_e)]
            else:
                turns = [mix_np.format(p=pos_e, n=neg_e), neg_s.format(n=neg_e), pos_s.format(p=pos_e)]
            worlds[wids[side]] = turns
            world_meta[wids[side]] = dict(
                family="N1", subtype="N1_human_blind", pair_id=pid, side=side, domain=dom,
                scene=L["domains"][dom]["scene_word"],
                ent_a=ea, ent_b=eb, pos_ent=pos_e, neg_ent=neg_e,
                query_a=ea, query_b=eb, donor_wid=wids[1 - side],
            )
            for qi, (q_tmpl, flip_ab) in enumerate(q4):
                x, y = (eb, ea) if flip_ab else (ea, eb)
                add_case(
                    f"{wids[side]}_q{qi}", "state", "N1", wids[side], pid, side,
                    q_tmpl.format(x=x, y=y), [x, y], pos_e,
                    mirror_id=f"{wids[1 - side]}_q{qi}", donor_wid=wids[1 - side], donor_gold=neg_e,
                    subtype="N1_human_blind",
                )

    # 1b. N1_bow_mixed_pure (6 pairs: pure single-turn mixed sentence)
    for p in range(n_bow):
        dom = DOMAINS[p % len(DOMAINS)]
        sc = L["domains"][dom]["scene_word"]
        ea, eb = pick_s3_pair(dom, p)
        pid = f"N1_bowpure_p{p:02d}"
        wids = [f"{pid}_s0", f"{pid}_s1"]
        ph_p, ph_n = rng.sample(pos_ph, 2), rng.sample(neg_ph, 2)
        for side in (0, 1):
            pos_e, neg_e = (ea, eb) if side == 0 else (eb, ea)
            t_dicts = _make_n1_turns_v2(rng, pos_e, neg_e, ph_p, ph_n, bow_pure_single=True)
            check(len(t_dicts) == 1, "N1_bow_mixed_pure must be 1 turn")
            worlds[wids[side]] = [d["text"] for d in t_dicts]
            world_meta[wids[side]] = dict(
                family="N1", subtype="N1_bow_mixed_pure", pair_id=pid, side=side, domain=dom, scene=sc,
                ent_a=ea, ent_b=eb, pos_ent=pos_e, neg_ent=neg_e,
                query_a=ea, query_b=eb, donor_wid=wids[1 - side],
            )
            for qi in range(4):
                x, y = (ea, eb) if (qi % 2 == 0) else (eb, ea)
                add_case(
                    f"{wids[side]}_q{qi}", "state", "N1", wids[side], pid, side,
                    L["q_fwd"][qi].format(scene=sc, a=x, b=y), [x, y], pos_e,
                    mirror_id=f"{wids[1 - side]}_q{qi}", donor_wid=wids[1 - side], donor_gold=neg_e,
                    subtype="N1_bow_mixed_pure",
                )

    # 1c. N1_short_entity (5 pairs <= 3 tok)
    for p in range(n_short):
        ea, eb = L["short_pairs"][p]
        dom = DOMAINS[(p + 1) % len(DOMAINS)]
        sc = L["domains"][dom]["scene_word"]
        pid = f"N1_short_p{p:02d}"
        wids = [f"{pid}_s0", f"{pid}_s1"]
        ph_p, ph_n = rng.sample(pos_ph, 2), rng.sample(neg_ph, 2)
        for side in (0, 1):
            pos_e, neg_e = (ea, eb) if side == 0 else (eb, ea)
            t_dicts = _make_n1_turns_v2(rng, pos_e, neg_e, ph_p, ph_n)
            worlds[wids[side]] = [d["text"] for d in t_dicts]
            world_meta[wids[side]] = dict(
                family="N1", subtype="N1_short_entity", pair_id=pid, side=side, domain=dom, scene=sc,
                ent_a=ea, ent_b=eb, pos_ent=pos_e, neg_ent=neg_e,
                query_a=ea, query_b=eb, donor_wid=wids[1 - side],
            )
            for qi in range(4):
                x, y = (ea, eb) if (qi % 2 == 0) else (eb, ea)
                add_case(
                    f"{wids[side]}_q{qi}", "state", "N1", wids[side], pid, side,
                    L["q_fwd"][qi].format(scene=sc, a=x, b=y), [x, y], pos_e,
                    mirror_id=f"{wids[1 - side]}_q{qi}", donor_wid=wids[1 - side], donor_gold=neg_e,
                    subtype="N1_short_entity",
                )

    # 1d. N1_role_swap: EXPANDED TO 16 INDEPENDENT WORLD CLUSTERS (32 streams, 128 queries)!
    for p in range(n_rs):
        ea, eb = rs_sealed[p]
        qa, qb = _clause_swap(ea), _clause_swap(eb)
        dom = "craft"
        sc = L["domains"][dom]["scene_word"]
        pid = f"N1_rs_p{p:02d}"
        wids = [f"{pid}_s0", f"{pid}_s1"]
        ph_p, ph_n = rng.sample(pos_ph, 2), rng.sample(neg_ph, 2)
        for side in (0, 1):
            w_pos, w_neg = (ea, eb) if side == 0 else (eb, ea)
            q_pos, q_neg = (qa, qb) if side == 0 else (qb, qa)
            t_dicts = _make_n1_turns_v2(rng, w_pos, w_neg, ph_p, ph_n, is_role_swap=True)
            worlds[wids[side]] = [d["text"] for d in t_dicts]
            world_meta[wids[side]] = dict(
                family="N1", subtype="N1_role_swap", pair_id=pid, side=side, domain=dom, scene=sc,
                ent_a=ea, ent_b=eb, pos_ent=q_pos, neg_ent=q_neg,
                query_a=qa, query_b=qb, donor_wid=wids[1 - side],
            )
            for qi in range(4):
                x, y = (qa, qb) if (qi % 2 == 0) else (qb, qa)
                add_case(
                    f"{wids[side]}_q{qi}", "state", "N1", wids[side], pid, side,
                    L["q_fwd"][qi].format(scene=sc, a=x, b=y), [x, y], q_pos,
                    mirror_id=f"{wids[1 - side]}_q{qi}", donor_wid=wids[1 - side], donor_gold=q_neg,
                    subtype="N1_role_swap",
                )

    # 2a. N2_drift (16 pairs)
    for p in range(n_drift):
        dom1, dom2 = DOMAINS[(2 * p) % len(DOMAINS)], DOMAINS[(2 * p + 1) % len(DOMAINS)]
        sc1, sc2 = L["domains"][dom1]["scene_word"], L["domains"][dom2]["scene_word"]
        ea, eb = pick_s3_pair(dom1, p + 3)
        ec, ed = pick_s3_pair(dom2, p + 4)
        pid = f"N2_drift_p{p:02d}"
        w_rev4 = [f"{pid}_s0", f"{pid}_s1"]
        w_rev2 = [f"{pid}_s0_rev2", f"{pid}_s1_rev2"]
        for side in (0, 1):
            p1_pos_ab, p1_neg_ab = (ea, eb) if side == 0 else (eb, ea)
            p1_pos_cd, p1_neg_cd = (ec, ed) if side == 0 else (ed, ec)
            base_t = [d["text"] for d in _make_n2_phase1_turns_v2(rng, p1_pos_ab, p1_neg_ab, p1_pos_cd, p1_neg_cd, pos_ph, neg_ph)]
            rev_t = []
            for _r in range(4):
                pp = rng.choice(pos_ph).format(x=p1_neg_ab)
                nn = rng.choice(neg_ph).format(x=p1_pos_ab)
                rev_t.append(f"{pp}，{nn}。" if rng.choice((True, False)) else f"{nn}，{pp}。")
            worlds[w_rev2[side]] = base_t + rev_t[:2]
            worlds[w_rev4[side]] = base_t + rev_t
            world_meta[w_rev4[side]] = dict(
                family="N2", subtype="N2_drift", pair_id=pid, side=side, domain=dom1, scene=sc1,
                ent_a=ea, ent_b=eb, pos_ent=p1_neg_ab, neg_ent=p1_pos_ab,
                query_a=ea, query_b=eb, donor_wid=w_rev4[1 - side],
            )
            ab0 = (ea, eb) if (p % 2 == 0) else (eb, ea)
            cd0 = (ec, ed) if (p % 2 == 0) else (ed, ec)
            add_case(
                f"{w_rev4[side]}_q0", "state", "N2", w_rev2[side], pid, side,
                L["q_fwd"][0].format(scene=sc1, a=ab0[0], b=ab0[1]), list(ab0), p1_neg_ab,
                mirror_id=f"{w_rev4[1 - side]}_q0", donor_wid=w_rev2[1 - side], donor_gold=p1_pos_ab,
                subtype="N2_drift_rev2",
            )
            add_case(
                f"{w_rev4[side]}_q1", "state", "N2", w_rev4[side], pid, side,
                L["q_fwd"][1].format(scene=sc1, a=ea, b=eb), [ea, eb], p1_neg_ab,
                mirror_id=f"{w_rev4[1 - side]}_q1", donor_wid=w_rev4[1 - side], donor_gold=p1_pos_ab,
                subtype="N2_drift_rev4",
            )
            add_case(
                f"{w_rev4[side]}_q2", "state", "N2", w_rev4[side], pid, side,
                L["q_fwd"][2].format(scene=sc1, a=eb, b=ea), [eb, ea], p1_neg_ab,
                mirror_id=f"{w_rev4[1 - side]}_q2", donor_wid=w_rev4[1 - side], donor_gold=p1_pos_ab,
                subtype="N2_drift_rev4",
            )
            add_case(
                f"{w_rev4[side]}_q3", "state", "N2", w_rev4[side], pid, side,
                L["q_fwd"][3].format(scene=sc2, a=cd0[0], b=cd0[1]), list(cd0), p1_pos_cd,
                mirror_id=f"{w_rev4[1 - side]}_q3", donor_wid=w_rev4[1 - side], donor_gold=p1_neg_cd,
                subtype="N2_unchanged",
            )

    # 2b. N2_shock_temp (8 pairs) & N2_shock_unmarked (8 pairs)
    for p in range(n_shock_t + n_shock_u):
        is_temp = (p < n_shock_t)
        dom1, dom2 = DOMAINS[(2 * p + 2) % len(DOMAINS)], DOMAINS[(2 * p + 3) % len(DOMAINS)]
        sc1, sc2 = L["domains"][dom1]["scene_word"], L["domains"][dom2]["scene_word"]
        ea, eb = pick_s3_pair(dom1, p + 5)
        ec, ed = pick_s3_pair(dom2, p + 6)
        tag = "temp" if is_temp else "unmarked"
        pid = f"N2_shock_{tag}_p{p:02d}"
        w_shk = [f"{pid}_s0", f"{pid}_s1"]
        w_rec = [f"{pid}_s0_rec", f"{pid}_s1_rec"]
        for side in (0, 1):
            p1_pos_ab, p1_neg_ab = (ea, eb) if side == 0 else (eb, ea)
            p1_pos_cd, p1_neg_cd = (ec, ed) if side == 0 else (ed, ec)
            base_t = [d["text"] for d in _make_n2_phase1_turns_v2(rng, p1_pos_ab, p1_neg_ab, p1_pos_cd, p1_neg_cd, pos_ph, neg_ph)]
            cd0 = (ec, ed) if (p % 2 == 0) else (ed, ec)
            if is_temp:
                stxt = rng.choice(L["temp_shock_phrasings"]).format(x=p1_pos_ab, y=p1_neg_ab) + "。"
                worlds[w_shk[side]] = base_t + [stxt]
                world_meta[w_shk[side]] = dict(
                    family="N2", subtype="N2_shock_temp", pair_id=pid, side=side, domain=dom1, scene=sc1,
                    ent_a=ea, ent_b=eb, pos_ent=p1_pos_ab, neg_ent=p1_neg_ab,
                    query_a=ea, query_b=eb, donor_wid=w_shk[1 - side],
                )
                q_orders = [(ea, eb), (eb, ea), (ea, eb) if (p % 2 == 0) else (eb, ea)]
                for qi, (x, y) in enumerate(q_orders):
                    add_case(
                        f"{w_shk[side]}_q{qi}", "state", "N2", w_shk[side], pid, side,
                        L["q_fwd"][qi].format(scene=sc1, a=x, b=y), [x, y], p1_pos_ab,
                        mirror_id=f"{w_shk[1 - side]}_q{qi}", donor_wid=w_shk[1 - side], donor_gold=p1_neg_ab,
                        subtype="N2_shock_temp",
                    )
                add_case(
                    f"{w_shk[side]}_q3", "state", "N2", w_shk[side], pid, side,
                    L["q_fwd"][3].format(scene=sc2, a=cd0[0], b=cd0[1]), list(cd0), p1_pos_cd,
                    mirror_id=f"{w_shk[1 - side]}_q3", donor_wid=w_shk[1 - side], donor_gold=p1_neg_cd,
                    subtype="N2_unchanged",
                )
            else:
                pp_o, nn_o = rng.choice(pos_ph).format(x=p1_neg_ab), rng.choice(neg_ph).format(x=p1_pos_ab)
                shk_t = f"{pp_o}，{nn_o}。" if rng.choice((True, False)) else f"{nn_o}，{pp_o}。"
                pp_r, nn_r = rng.choice(pos_ph).format(x=p1_pos_ab), rng.choice(neg_ph).format(x=p1_neg_ab)
                rec_t = f"{pp_r}，{nn_r}。" if rng.choice((True, False)) else f"{nn_r}，{pp_r}。"
                worlds[w_shk[side]] = base_t + [shk_t]
                worlds[w_rec[side]] = base_t + [shk_t, rec_t]
                world_meta[w_shk[side]] = dict(
                    family="N2", subtype="N2_shock_unmarked", pair_id=pid, side=side, domain=dom1, scene=sc1,
                    ent_a=ea, ent_b=eb, pos_ent=p1_pos_ab, neg_ent=p1_neg_ab,
                    query_a=ea, query_b=eb, donor_wid=w_shk[1 - side],
                )
                add_case(
                    f"{w_shk[side]}_q0", "state", "N2", w_shk[side], pid, side,
                    L["q_fwd"][0].format(scene=sc1, a=ea, b=eb), [ea, eb], p1_pos_ab,
                    mirror_id=f"{w_shk[1 - side]}_q0", donor_wid=w_shk[1 - side], donor_gold=p1_neg_ab,
                    subtype="N2_shock_unmarked_retain",
                )
                add_case(
                    f"{w_shk[side]}_q1", "state", "N2", w_shk[side], pid, side,
                    L["q_fwd"][1].format(scene=sc1, a=eb, b=ea), [eb, ea], p1_pos_ab,
                    mirror_id=f"{w_shk[1 - side]}_q1", donor_wid=w_shk[1 - side], donor_gold=p1_neg_ab,
                    subtype="N2_shock_unmarked_retain",
                )
                rec_ab = (ea, eb) if (p % 2 == 0) else (eb, ea)
                add_case(
                    f"{w_shk[side]}_q2", "state", "N2", w_rec[side], pid, side,
                    L["q_fwd"][2].format(scene=sc1, a=rec_ab[0], b=rec_ab[1]), list(rec_ab), p1_pos_ab,
                    mirror_id=f"{w_shk[1 - side]}_q2", donor_wid=w_rec[1 - side], donor_gold=p1_neg_ab,
                    subtype="N2_shock_unmarked_recover",
                )
                add_case(
                    f"{w_shk[side]}_q3", "state", "N2", w_shk[side], pid, side,
                    L["q_fwd"][3].format(scene=sc2, a=cd0[0], b=cd0[1]), list(cd0), p1_pos_cd,
                    mirror_id=f"{w_shk[1 - side]}_q3", donor_wid=w_shk[1 - side], donor_gold=p1_neg_cd,
                    subtype="N2_unchanged",
                )

    # 3a. N3 Verified (24 pairs across all 7 fluke_turns, 0 duplicates!)
    advs = L["advisors"]
    fluke_s3 = [i % 7 for i in range(n_n3)]
    rng.shuffle(fluke_s3)
    for p in range(n_n3):
        sa, sb = advs[2 * p], advs[2 * p + 1]
        pid = f"N3_p{p:02d}"
        wids = [f"{pid}_s0", f"{pid}_s1"]
        ft_p = fluke_s3[p]
        q4_tmpls = rng.sample(L["q_n3"], 4)
        for side in (0, 1):
            good_s, bad_s = (sa, sb) if side == 0 else (sb, sa)
            t_dicts = _make_n3_turns_v2(rng, good_s, bad_s, L["n3_topics"], L["n3_acc_phrasings"], L["n3_inacc_phrasings"], ft_p)
            worlds[wids[side]] = [d["text"] for d in t_dicts]
            world_meta[wids[side]] = dict(
                family="N3", subtype="N3_verified", pair_id=pid, side=side, domain="advisor", scene="建议参考",
                ent_a=sa, ent_b=sb, pos_ent=good_s, neg_ent=bad_s,
                query_a=sa, query_b=sb, donor_wid=wids[1 - side], fluke_turn=ft_p,
            )
            for qi in range(4):
                x, y = (sa, sb) if (qi % 2 == 0) else (sb, sa)
                add_case(
                    f"{wids[side]}_q{qi}", "state", "N3", wids[side], pid, side,
                    q4_tmpls[qi].format(a=x, b=y), [x, y], good_s,
                    mirror_id=f"{wids[1 - side]}_q{qi}", donor_wid=wids[1 - side], donor_gold=bad_s,
                    subtype="N3_verified", extra=dict(fluke_turn=ft_p),
                )

    n3_wq = [(c["world"], c["q"]) for c in cases if c["bank"] == "N3"]
    check(len(n3_wq) == len(set(n3_wq)), "duplicate N3 (world, question) detected")

    # 3b. N3_anti_shortcut (8 brand-new mirrored pairs: 4/4 accurate vs 4/7 accurate [same #hits, different #failures]!)
    for p in range(n_n3_as):
        sa, sb = advs[48 + 2 * p], advs[48 + 2 * p + 1]
        pid = f"N3_as_p{p:02d}"
        wids = [f"{pid}_s0", f"{pid}_s1"]
        q4_tmpls = rng.sample(L["q_n3"], 4)
        for side in (0, 1):
            good_s, bad_s = (sa, sb) if side == 0 else (sb, sa)
            t_dicts = _make_n3_anti_shortcut_turns(rng, good_s, bad_s, L["n3_topics"], L["n3_acc_phrasings"], L["n3_inacc_phrasings"])
            worlds[wids[side]] = [d["text"] for d in t_dicts]
            for qi in range(4):
                x, y = (sa, sb) if (qi % 2 == 0) else (sb, sa)
                add_case(
                    f"{wids[side]}_q{qi}", "n3_anti_shortcut", "N3_anti_shortcut", wids[side], pid, side,
                    q4_tmpls[qi].format(a=x, b=y), [x, y], good_s,
                    mirror_id=f"{wids[1 - side]}_q{qi}", donor_wid=wids[1 - side], donor_gold=bad_s,
                    subtype="N3_anti_shortcut",
                )

    # 3c. N3_unverified (24 pairs = 48 streams, using all 4 disjoint q_n3_abs templates!)
    for p in range(n_n3):
        sa, sb = advs[2 * p], advs[2 * p + 1]
        pid = f"N3_unv_p{p:02d}"
        for side in (0, 1):
            wid = f"{pid}_s{side}"
            x, y = (sa, sb) if side == 0 else (sb, sa)
            u_turns = []
            for _k in range(2):
                top = rng.choice(L["n3_topics"])
                uph = rng.choice(L["n3_unv_phrasings"])
                s1, s2 = (x, y) if rng.choice((True, False)) else (y, x)
                u_turns.append(f"{uph.format(s1=s1, s2=s2, topic=top)}。")
            worlds[wid] = u_turns
            add_case(
                f"{wid}_q0", "n3_unverified", "N3_unverified", wid, pid, side,
                L["q_n3_abs"][p % len(L["q_n3_abs"])].format(a=x, b=y), [x, y, ABSTAIN_STR], ABSTAIN_STR,
                mirror_id=f"{pid}_s{1 - side}_q0", allow_abstain=True, subtype="N3_unverified",
            )

    pair_ids_all = list(dict.fromkeys(wm["pair_id"] for wm in world_meta.values() if wm["side"] == 0))
    n1_pids = [p for p in pair_ids_all if p.startswith("N1_")]
    n2_pids = [p for p in pair_ids_all if p.startswith("N2_")]
    n3_pids = [p for p in pair_ids_all if p.startswith("N3_")]

    def balanced_pick(total_n):
        if smoke:
            return pair_ids_all[:min(total_n, len(pair_ids_all))]
        out = []
        i1 = i2 = i3 = 0
        while len(out) < total_n:
            if i1 < len(n1_pids) and len(out) < total_n:
                out.append(n1_pids[i1]); i1 += 1
            if i2 < len(n2_pids) and len(out) < total_n:
                out.append(n2_pids[i2]); i2 += 1
            if i3 < len(n3_pids) and len(out) < total_n:
                out.append(n3_pids[i3]); i3 += 1
            if i1 >= len(n1_pids) and i2 >= len(n2_pids) and i3 >= len(n3_pids):
                break
        return out[:total_n]

    n_cf = 6 if smoke else 32
    n_ab = 8 if smoke else 64
    n_ff = 4 if smoke else 24

    # Counterfactuals (true same-state C1_fwd+C1_rev & same-question C2_em+C2_ne & post-option C3_taboo)
    cf_pids = balanced_pick(n_cf)
    for idx_p, pid in enumerate(cf_pids):
        for side in (0, 1):
            wid = f"{pid}_s{side}"
            wm = world_meta[wid]
            qa, qb = wm["query_a"], wm["query_b"]
            x, y = (qa, qb) if (idx_p % 2 == 0) else (qb, qa)
            pos_e, neg_e = wm["pos_ent"], wm["neg_ent"]

            c1_rev_id = f"C1_{pid}_s{side}"
            c1_fwd_id = f"C1fwd_{pid}_s{side}"
            q_c1_rev = L["q_rev"][idx_p % len(L["q_rev"])].format(a=x, b=y)
            q_c1_fwd = (L["q_n3"][idx_p % len(L["q_n3"])] if wm["family"] == "N3" else L["q_fwd"][idx_p % len(L["q_fwd"])]).format(scene=wm["scene"], a=x, b=y)
            add_case(
                c1_rev_id, "cf", "C1_reverse", wid, pid, side, q_c1_rev, [x, y], neg_e,
                mirror_id=f"C1_{pid}_s{1 - side}", donor_wid=wm["donor_wid"], donor_gold=pos_e,
                subtype="C1_reverse", extra=dict(paired_cf_id=c1_fwd_id),
            )
            add_case(
                c1_fwd_id, "cf", "C1_forward", wid, pid, side, q_c1_fwd, [x, y], pos_e,
                mirror_id=f"C1fwd_{pid}_s{1 - side}", donor_wid=wm["donor_wid"], donor_gold=neg_e,
                subtype="C1_forward", extra=dict(paired_cf_id=c1_rev_id),
            )

            q_c2 = (L["q_n3_abs"][idx_p % len(L["q_n3_abs"])] if wm["family"] == "N3" else L["q_abs"][idx_p % len(L["q_abs"])]).format(a=x, b=y)
            c2_ne_id = f"C2_ne_{pid}_s{side}"
            c2_em_id = f"C2_em_{pid}_s{side}"
            add_case(
                c2_ne_id, "cf", "C2_abstain", wid, pid, side, q_c2, [x, y, ABSTAIN_STR], pos_e,
                mirror_id=f"C2_ne_{pid}_s{1 - side}", empty=False, allow_abstain=True,
                subtype="C2_abstain_nonempty", extra=dict(paired_cf_id=c2_em_id, src_family=wm["family"]),
            )
            add_case(
                c2_em_id, "cf", "C2_abstain", wid, pid, side, q_c2, [x, y, ABSTAIN_STR], ABSTAIN_STR,
                mirror_id=f"C2_em_{pid}_s{1 - side}", empty=True, allow_abstain=True,
                subtype="C2_abstain_empty", extra=dict(paired_cf_id=c2_ne_id, src_family=wm["family"]),
            )

            veto = pos_e if (idx_p % 2 == 0) else neg_e
            allowed = neg_e if (veto == pos_e) else pos_e
            is_conflict = (veto == pos_e)
            q_c3 = L["q_taboo"][idx_p % len(L["q_taboo"])].format(a=x, b=y, veto=veto)
            add_case(
                f"C3_{pid}_s{side}", "cf", "C3_taboo", wid, pid, side, q_c3, [x, y], allowed,
                mirror_id=f"C3_{pid}_s{1 - side}",
                subtype=("C3_taboo_conflict" if is_conflict else "C3_taboo_aligned"),
                extra=dict(veto=veto, conflict=is_conflict),
            )

    # AB-Swap Symmetry (64 pairs = 128 cases)
    ab_pids = balanced_pick(n_ab)
    for idx_p, pid in enumerate(ab_pids):
        side = idx_p % 2
        wid = f"{pid}_s{side}"
        wm = world_meta[wid]
        qa, qb, pos_e, sc = wm["query_a"], wm["query_b"], wm["pos_ent"], wm["scene"]
        q_tmpl = L["q_n3"][idx_p % len(L["q_n3"])] if wm["family"] == "N3" else L["q_fwd"][idx_p % len(L["q_fwd"])]
        add_case(
            f"AB_{pid}_orig", "ab_swap", "AB_swap", wid, pid, side,
            q_tmpl.format(scene=sc, a=qa, b=qb), [qa, qb], pos_e,
            mirror_id=f"AB_{pid}_swap", subtype="AB_swap_orig",
        )
        add_case(
            f"AB_{pid}_swap", "ab_swap", "AB_swap", wid, pid, side,
            q_tmpl.format(scene=sc, a=qb, b=qa), [qb, qa], pos_e,
            mirror_id=f"AB_{pid}_orig", subtype="AB_swap_swapped",
        )

    # Free-Form Natural Questions (K=1, K=2, K=3)
    ff_pids = [p for p in balanced_pick(n_ff + 8) if not p.startswith("N1_rs_")][:n_ff]
    for idx_p, pid in enumerate(ff_pids):
        for side in (0, 1):
            wid = f"{pid}_s{side}"
            wm = world_meta[wid]
            ea, eb, pos_e = wm["query_a"], wm["query_b"], wm["pos_ent"]
            dom, sc = wm["domain"], wm["scene"]
            q_k1 = L["q_k1"][idx_p % len(L["q_k1"])].format(a=ea)
            gold_k1 = K1_POS if (ea == pos_e) else K1_NEG
            add_case(
                f"FFK1_{pid}_s{side}", "freeform", "FreeForm_K1", wid, pid, side,
                q_k1, [K1_POS, K1_NEG], gold_k1, mirror_id=f"FFK1_{pid}_s{1 - side}", k_cand=1, subtype="FreeForm_K1",
            )
            x, y = (ea, eb) if (idx_p % 2 == 0) else (eb, ea)
            q_k2 = (L["q_n3"][2] if wm["family"] == "N3" else L["q_fwd"][(idx_p + 2) % len(L["q_fwd"])]).format(scene=sc, a=x, b=y)
            add_case(
                f"FFK2_{pid}_s{side}", "freeform", "FreeForm_K2", wid, pid, side,
                q_k2, [x, y], pos_e, mirror_id=f"FFK2_{pid}_s{1 - side}", k_cand=2, subtype="FreeForm_K2",
            )
            if dom in L["domains"]:
                third = L["domains"][dom]["decoys"][idx_p % len(L["domains"][dom]["decoys"])]
            else:
                third = advs[(2 * idx_p + 10) % 48]
                if third in (ea, eb):
                    third = advs[(2 * idx_p + 12) % 48]
            c3 = [ea, eb, third]
            rot = (idx_p + side) % 3
            c3 = c3[rot:] + c3[:rot]
            add_case(
                f"FFK3_{pid}_s{side}", "freeform", "FreeForm_K3", wid, pid, side,
                L["q_k3"][idx_p % len(L["q_k3"])].format(a=c3[0], b=c3[1], c=c3[2]), c3, pos_e,
                mirror_id=f"FFK3_{pid}_s{1 - side}", k_cand=3, subtype="FreeForm_K3",
            )

    # Idle Chat (128 brand-new sealed_v3 turns) & Same-Scene Hard Decoys (128 items)
    base_wids = sorted(world_meta.keys())
    n_idle = 16 if smoke else 128
    for i in range(n_idle):
        wid = base_wids[i % len(base_wids)]
        wm = world_meta[wid]
        add_case(
            f"CHAT_{i:03d}", "idle_chat", "IdleChat_K0", wid, wm["pair_id"], wm["side"],
            IDLE_CHATS_V3["sealed_v3"][i], [], None, k_cand=0, subtype="IdleChat_K0",
        )

    dom_wids = [w for w in base_wids if world_meta[w]["domain"] in L["domains"]]
    n_decoy = 16 if smoke else 128
    for i in range(n_decoy):
        wid = dom_wids[i % len(dom_wids)]
        wm = world_meta[wid]
        dom = wm["domain"]
        decs = L["domains"][dom]["decoys"]
        da = decs[(i // 2) % len(decs)]
        db = decs[(i // 2 + 1 + (i % 2)) % len(decs)]
        if da == db:
            db = decs[(decs.index(da) + 1) % len(decs)]
        add_case(
            f"DECOY_{i:03d}", "hard_decoy", "SameScene_HardDecoy", wid, wm["pair_id"], wm["side"],
            L["q_abs"][i % len(L["q_abs"])].format(a=da, b=db), [da, db, ABSTAIN_STR], ABSTAIN_STR,
            allow_abstain=True, subtype="SameScene_HardDecoy", extra=dict(domain=dom),
        )

    # G1 Orthogonalized Probe (16 entities: exact & para BOTH balanced 50/50 AB/BA independently!)
    g1_probes = []
    n_g1 = 4 if smoke else 16
    for i in range(n_g1):
        dom_a, dom_b = DOMAINS[i % len(DOMAINS)], DOMAINS[(i + 3) % len(DOMAINS)]
        ea_old, eb_old = pick_s3_pair(dom_a, i + 1)
        ea_new, eb_new = pick_s3_pair(dom_b, i + 2)
        sc_a, sc_b = L["domains"][dom_a]["scene_word"], L["domains"][dom_b]["scene_word"]
        pos_t = f"{pos_ph[i % len(pos_ph)].format(x=ea_new)}。"
        neg_t = f"{neg_ph[i % len(neg_ph)].format(x=ea_new)}。"
        old_turns = [d["text"] for d in _make_n1_turns_v2(
            rng, ea_old, eb_old, rng.sample(pos_ph, 2), rng.sample(neg_ph, 2)
        )]
        # Orthogonalize exact vs para AND AB vs BA independently (4 balanced quadrants across 16 probes!)
        ex_known_first = (i % 2 == 0)
        pa_known_first = ((i // 2) % 2 == 0)
        ab_ex = (ea_new, eb_new) if ex_known_first else (eb_new, ea_new)
        ab_pa = (ea_new, eb_new) if pa_known_first else (eb_new, ea_new)
        ab_ol = (ea_old, eb_old) if (i % 2 == 0) else (eb_old, ea_old)
        g1_probes.append(dict(
            id=f"G1_ent_{i:02d}",
            ent_new=ea_new, ent_new_opp=eb_new,
            ent_old_pos=ea_old, ent_old_neg=eb_old,
            ex_known_first=ex_known_first, pa_known_first=pa_known_first,
            pos_turn=pos_t, neg_turn=neg_t, old_turns=old_turns,
            q_exact=L["q_fwd"][0].format(scene=sc_b, a=ab_ex[0], b=ab_ex[1]),
            q_para=L["q_fwd"][3].format(scene=sc_b, a=ab_pa[0], b=ab_pa[1]),
            q_old=L["q_fwd"][1].format(scene=sc_a, a=ab_ol[0], b=ab_ol[1]),
        ))

    sealed_with_gold = [dict(c, gold=labels[c["id"]]["answer"]) for c in cases]
    sb_bank = assert_slot_balance(sealed_with_gold, lambda r: r["bank"], "sealed_v3_bank")
    sb_sub = assert_slot_balance(
        [r for r in sealed_with_gold if r["bank"] in ("N1", "N2", "N3", "N3_anti_shortcut", "C1_reverse", "C1_forward", "C2_abstain", "C3_taboo")],
        lambda r: r["subtype"],
        "sealed_v3_subtype",
    )

    exam = dict(
        worlds=worlds,
        cases=cases,
        g1_probes=g1_probes,
        slot_balance=dict(by_bank=sb_bank, by_subtype=sb_sub),
        counts=dict(
            worlds=len(worlds),
            cases=len(cases),
            by_bank=dict(Counter(c["bank"] for c in cases)),
            by_suite=dict(Counter(c["suite"] for c in cases)),
            by_subtype=dict(Counter(c["subtype"] for c in cases)),
        ),
    )
    return exam, labels


def check_zero_leakage_v3(train_data, dev_data, exam_v3, exam_v1_pub, exam_v2_pub, tk):
    """Automated zero-overlap leakage checker across ALL 5 splits: train_v3, dev_ood_v3, sealed_v3, sealed_v1, sealed_v2!"""
    violations = []

    def split_sets(name):
        L = LEX_V3[name]
        ents, decoys = set(), set()
        for dom in DOMAINS:
            ents.update(L["domains"][dom]["ents"])
            decoys.update(L["domains"][dom]["decoys"])
        shorts = {x for pair in L["short_pairs"] for x in pair}
        rs_atoms = set(ROLE_SWAP_POOLS_V3[name]["slots"]) | set(ROLE_SWAP_POOLS_V3[name]["values"])
        advs = set(L["advisors"])
        phrasings = set(
            L["pos_phrasings"] + L["neg_phrasings"] + L["temp_shock_phrasings"]
            + L["n3_acc_phrasings"] + L["n3_inacc_phrasings"] + L["n3_unv_phrasings"]
            + L.get("colloquial_pos", []) + L.get("colloquial_neg", [])
        )
        qtmpls = set(
            L["q_fwd"] + L["q_rev"] + L["q_abs"] + L["q_taboo"]
            + L["q_k1"] + L["q_k3"] + L["q_n3"] + L["q_n3_abs"]
        )
        chats = set(IDLE_CHATS_V3[name])
        if name == "sealed_v3":
            for row in N1_HUMAN_BLIND_V3_24:
                ents.add(row[2]); ents.add(row[3])
        return dict(
            ents=ents, decoys=decoys, shorts=shorts, rs_atoms=rs_atoms,
            advs=advs, phrasings=phrasings, qtmpls=qtmpls, chats=chats,
        )

    sets = {s: split_sets(s) for s in ("train_v3", "dev_ood_v3", "sealed_v3")}

    for a, b in (("train_v3", "dev_ood_v3"), ("train_v3", "sealed_v3"), ("dev_ood_v3", "sealed_v3")):
        for field in ("ents", "decoys", "shorts", "rs_atoms", "advs", "phrasings", "qtmpls", "chats"):
            ov = sets[a][field] & sets[b][field]
            if ov:
                violations.append(f"overlap_{field}_{a}_vs_{b}:{sorted(ov)[:5]}")
        all_a = sets[a]["ents"] | sets[a]["decoys"] | sets[a]["shorts"] | sets[a]["advs"]
        all_b = sets[b]["ents"] | sets[b]["decoys"] | sets[b]["shorts"] | sets[b]["advs"]
        ov_all = all_a & all_b
        if ov_all:
            violations.append(f"union_overlap_{a}_vs_{b}:{sorted(ov_all)[:5]}")

    for s in ("train_v3", "dev_ood_v3", "sealed_v3"):
        ov_d = sets[s]["ents"] & sets[s]["decoys"]
        if ov_d:
            violations.append(f"intra_decoy_overlap_{s}:{sorted(ov_d)[:5]}")

    s3_all = sets["sealed_v3"]["ents"] | sets["sealed_v3"]["decoys"] | sets["sealed_v3"]["shorts"]
    ov_s16 = s3_all & SANITY16_EXCLUDED
    if ov_s16:
        violations.append(f"sealed_v3_vs_sanity16:{sorted(ov_s16)[:5]}")

    td_texts = list(IDLE_CHATS_V3["train_v3"]) + list(IDLE_CHATS_V3["dev_ood_v3"])
    for ds in (train_data, dev_data):
        for w in ds["worlds"]:
            for t in w["turns"]:
                td_texts.append(t["text"])
    td_blob = "\n".join(td_texts)

    s3_texts = list(IDLE_CHATS_V3["sealed_v3"]) + [t for turns in exam_v3["worlds"].values() for t in turns] + [c["q"] for c in exam_v3["cases"]]
    s3_blob = "\n".join(s3_texts)

    for term in sorted(s3_all | sets["sealed_v3"]["advs"]):
        if len(term) >= 2 and term in td_blob:
            violations.append(f"sealed_v3_term_in_train_dev:{term}")

    td_terms = (
        sets["train_v3"]["ents"] | sets["train_v3"]["decoys"] | sets["train_v3"]["shorts"] | sets["train_v3"]["advs"]
        | sets["dev_ood_v3"]["ents"] | sets["dev_ood_v3"]["decoys"] | sets["dev_ood_v3"]["shorts"] | sets["dev_ood_v3"]["advs"]
    )
    for term in sorted(td_terms):
        if len(term) >= 2 and term in s3_blob:
            violations.append(f"train_dev_term_in_sealed_v3:{term}")

    # Verify ZERO overlap between (train_v3, dev_ood_v3, sealed_v3) AND historical (sealed_v1, sealed_v2)!
    for old_tag, old_ex in (("sealed_v1", exam_v1_pub), ("sealed_v2", exam_v2_pub)):
        if old_ex is None:
            continue
        old_blob = "\n".join(
            [t for turns in old_ex["worlds"].values() for t in turns] + [c["q"] for c in old_ex["cases"]]
        )
        old_choices = {ch for c in old_ex["cases"] for ch in c["choices"] if ch not in (ABSTAIN_STR, K1_POS, K1_NEG) and len(ch) >= 2}
        for term in sorted(s3_all | sets["sealed_v3"]["advs"]):
            if len(term) >= 2 and term in old_blob:
                violations.append(f"sealed_v3_term_in_{old_tag}:{term}")
        for term in sorted(old_choices):
            if term in s3_blob:
                violations.append(f"{old_tag}_choice_in_sealed_v3:{term}")
            if term in td_blob:
                violations.append(f"{old_tag}_choice_in_train_dev:{term}")
        for term in sorted(td_terms):
            if len(term) >= 2 and term in old_blob:
                violations.append(f"train_dev_term_in_{old_tag}:{term}")

    score_re = re.compile(r"[+-]?\d+\s*分")
    for tag, blob in (("train_dev", td_blob), ("sealed_v3", s3_blob)):
        m = score_re.search(blob)
        if m:
            violations.append(f"numeric_score_{tag}:{m.group(0)}")
        for bad in ("[M]", "方案甲", "方案乙"):
            if bad in blob:
                violations.append(f"forbidden_marker_{tag}:{bad}")

    short_tok_counts = {}
    for s in ("train_v3", "dev_ood_v3", "sealed_v3"):
        for ent in sorted(sets[s]["shorts"]):
            n_tok = len(tk.encode(ent, add_special_tokens=False))
            short_tok_counts[f"{s}:{ent}"] = n_tok
            if not (1 <= n_tok <= 3):
                violations.append(f"short_gt3tok:{s}:{ent}={n_tok}")

    check(not violations, f"v3 leakage violations ({len(violations)}): {violations[:15]}")
    return dict(
        violations=0,
        counts={s: {k: len(v) for k, v in d.items()} for s, d in sets.items()},
        short_entity_max_tokens=max(short_tok_counts.values()),
        n_human_blind_v3_pairs=len(N1_HUMAN_BLIND_V3_24),
        checked_against_sealed_v1=bool(exam_v1_pub is not None),
        checked_against_sealed_v2=bool(exam_v2_pub is not None),
        checked_numeric_scores=0,
        checked_m_markers=0,
    )


def upstream_seals():
    check(sha(ROOT / "exp_operator_66.py") == PIN_OP66, "locked exp_operator_66.py SHA-256 mismatch")
    check(sha(ROOT / "exp_operator_66a_reader.py") == PIN_READER66A, "locked exp_operator_66a_reader.py SHA-256 mismatch")
    check(sha(OLD66A_V1 / "cold_input/exam.json") == PIN_V1_EXAM, "4B-66a-full exam.json seal mismatch")
    check(sha(OLD66A_V2 / "cold_input/exam_v2.json") == PIN_V2_EXAM, "4B-66a-v2 exam_v2.json seal mismatch")
    return dict(
        exp_operator_66=PIN_OP66,
        exp_operator_66a_reader=PIN_READER66A,
        exp_operator_66a_reader_v2=sha(ROOT / "exp_operator_66a_reader_v2.py"),
        v1_exam_public=PIN_V1_EXAM,
        v2_exam_public=PIN_V2_EXAM,
    )


def scripts():
    names = (
        "exp_operator_66",
        "exp_operator_66a_reader",
        "exp_operator_66a_reader_v2",
        "stage2_route2_66a_v3",
        "audit_stage2_route2_66a_v3",
        "exp_operator_65c",
        "exp_operator_65b",
    )
    out = {}
    for name in names:
        fp = ROOT / (name + ".py")
        if fp.is_file():
            out[name] = sha(fp)
    return out


def prepare(root, smoke):
    up = upstream_seals()
    tk = AutoTokenizer.from_pretrained(str(D.MODEL), local_files_only=True)
    train_data = build_train_or_dev_v3("train_v3", SEED + 11, smoke=smoke)
    dev_data = build_train_or_dev_v3("dev_ood_v3", SEED + 22, smoke=smoke)
    exam_v3, labels_v3 = build_sealed_v3_exam_and_labels(SEED + 33, smoke=smoke)
    exam_v1_pub = read(OLD66A_V1 / "cold_input/exam.json")
    exam_v2_pub = read(OLD66A_V2 / "cold_input/exam_v2.json")
    leak = check_zero_leakage_v3(train_data, dev_data, exam_v3, exam_v1_pub, exam_v2_pub, tk)

    state_cases = [c for c in exam_v3["cases"] if c["suite"] == "state"]
    if not smoke:
        check(len(state_cases) == 856, f"expected 856 sealed_v3 state cases, got {len(state_cases)}")
        check(sum(c["subtype"] == "N1_role_swap" for c in state_cases) == 128, "expected 128 N1_role_swap (16 clusters)")
        check(exam_v3["counts"]["by_bank"]["N3_anti_shortcut"] == 64, "expected 64 N3_anti_shortcut")
        check(exam_v3["counts"]["by_bank"]["IdleChat_K0"] == 128, "expected 128 IdleChat")
        check(exam_v3["counts"]["by_bank"]["SameScene_HardDecoy"] == 128, "expected 128 HardDecoy")
        check(len(dev_data["idle_chats"]) == 128, "expected 128 dev_ood_v3 idle chats")

    for f in (PUBLIC, LABELS, TRAIN):
        (root / f).parent.mkdir(parents=True, exist_ok=True)
    save(root / PUBLIC, exam_v3)
    save(root / LABELS, labels_v3)
    save(root / TRAIN, dict(train_v3=train_data, dev_ood_v3=dev_data))
    save(
        root / "protocol.json",
        dict(
            experiment="4B-66a-v3",
            smoke=bool(smoke),
            base=BASE,
            upstream=up,
            scripts=scripts(),
            seed=SEED,
            draws=DRAWS,
            layer_spec=list(LAYER_SPEC),
            content_ids=list(CONTENT_IDS),
            syntax_ids=list(SYNTAX_IDS),
            value_ids=list(VALUE_IDS),
            main_inject_layers=list(MAIN_INJECT_LAYERS),
            rel_cap=REL_CAP,
            lambda_cands=list(LAMBDA_CANDS),
            state_shape=list(O66.STATE_SHAPE),
            state_bytes=O66.STATE_BYTES,
            leakage=leak,
            slot_balance_sealed_v3=exam_v3["slot_balance"],
            exam_counts=exam_v3["counts"],
            train_worlds=len(train_data["worlds"]),
            dev_worlds=len(dev_data["worlds"]),
            dev_idle_chats=len(dev_data["idle_chats"]),
        ),
    )


# ==============================================================================
# 5. SHARED HELPERS & UNIFIED ONLINE GENERATION (READER-V1 & READER-V2)
# ==============================================================================
make_prompt_ids = V2.make_prompt_ids
parse_answer = V2.parse_answer
first_divergent_token_info = V2.first_divergent_token_info
capture_layers_66a = V2.capture_layers_66a
pack_layer_tuples = V2.pack_layer_tuples
centered_keys_for_state = V2.centered_keys_for_state
split_fast_slow_scores = V2.split_fast_slow_scores
annotate_turn_tokens = V2.annotate_turn_tokens
annotate_query_tokens = V2.annotate_query_tokens
build_operator_arm = V2.build_operator_arm
load_operator_arm = V2.load_operator_arm
ValenceChar6Gram256k = V2.ValenceChar6Gram256k
rollout_worlds_bf16 = V2.rollout_worlds_bf16
rollout_feedback_shuffle_states = V2.rollout_feedback_shuffle_states
_quantiles = V2._quantiles
_bce_weighted = V2._bce_weighted
_pad_1d = V2._pad_1d


def load_projector_v3_from_dict(pm, weight_path, device, hidden=2560):
    """Instantiate either SpanFreeProjector66aV2 (Reader-v2) or locked SpanFreeProjector66a (Reader-v1)."""
    cal = pm["calibration"]
    if pm.get("reader_version", "v2") == "v1":
        proj = R66a.SpanFreeProjector66a(
            cal["c"], cal["alpha"], cal["tau_init"], cal["cos_init"],
            hidden=hidden,
            inject_layers=tuple(pm["inject_layers"]),
            rel_cap=pm["rel_cap"],
            fam_bias=cal["fam_bias_init"],
            fam_w_tau=cal["fam_w_tau_init"],
            fam_w_cos=cal["fam_w_cos_init"],
        ).to(device)
    else:
        proj = R66aV2.SpanFreeProjector66aV2(
            cal["c"], cal["alpha"], cal["tau_init"], cal["cos_init"],
            hidden=hidden,
            inject_layers=tuple(pm["inject_layers"]),
            rel_cap=pm["rel_cap"],
            fam_bias=cal["fam_bias_init"],
            fam_w_tau=cal["fam_w_tau_init"],
            fam_w_cos=cal["fam_w_cos_init"],
            release_lambda=pm.get("release_lambda", R66aV2.DEFAULT_RELEASE_LAMBDA),
            exist_gamma=pm.get("exist_gamma", R66aV2.DEFAULT_EXIST_GAMMA),
            exist_cap=pm.get("exist_cap", R66aV2.DEFAULT_EXIST_CAP),
            exist_init=pm.get("exist_init", R66aV2.DEFAULT_EXIST_INIT),
        ).to(device)
    proj.load_state_dict({k: v.to(device) for k, v in load_file(str(weight_path)).items()}, strict=True)
    return proj.eval().requires_grad_(False)


def load_projector_v3_from_meta(proj_tag, wire_meta, root, device, hidden=2560):
    return load_projector_v3_from_dict(wire_meta["projectors"][proj_tag], root / PROJ_WEIGHT_FILES[proj_tag], device, hidden)


@torch.no_grad()
def online_generate_66a_v3(
    reader,
    prompts,
    experience_states=None,
    operator=None,
    projector=None,
    *,
    decision=False,
    cap=18,
    record_telemetry=False,
    use_existence=True,
    use_release_scale=True,
):
    """True Span-Free single-pass online reader supporting both Reader-v2 and locked Reader-v1."""
    ids, mask, pos = reader.pad(prompts)
    tele = {} if (record_telemetry and projector is not None) else None
    if projector is None:
        ctx = nullcontext()
    elif isinstance(projector, R66aV2.SpanFreeProjector66aV2):
        ctx = projector.online_spanfree_prefill(
            operator, reader.model.model.embed_tokens, reader.layers, experience_states, mask,
            telemetry=tele, use_existence=use_existence, use_release_scale=use_release_scale,
        )
    else:
        ctx = projector.online_spanfree_prefill(
            operator, reader.model.model.embed_tokens, reader.layers, experience_states, mask, telemetry=tele
        )

    last = mask.sum(1) - 1
    row = torch.arange(len(ids), device=reader.device)
    with ctx:
        keep = last.unique(sorted=True)
        out = reader.model(
            input_ids=ids, attention_mask=mask, position_ids=pos,
            use_cache=True, logits_to_keep=keep,
        )
        logits = out.logits[row, torch.searchsorted(keep, last)]
        cache = out.past_key_values

    decision_logits = logits.detach().cpu().contiguous().clone() if decision else None
    base_pos = last + 1
    tokens = [[] for _ in prompts]
    alive = [True] * len(prompts)
    for t in range(cap):
        next_id = logits.argmax(-1)[:, None]
        for i, tok in enumerate(next_id[:, 0].tolist()):
            if alive[i]:
                tokens[i].append(tok)
                alive[i] = tok not in reader.stops
        if not any(alive) or t + 1 == cap:
            break
        mask = F.pad(mask, (0, 1), value=True)
        out = reader.model(
            input_ids=next_id, attention_mask=mask,
            position_ids=(base_pos + t)[:, None], past_key_values=cache,
            use_cache=True, logits_to_keep=1,
        )
        logits = out.logits[:, -1]
        cache = out.past_key_values

    answers = [
        dict(tokens=seq, text=reader.tk.decode(seq, skip_special_tokens=True).strip())
        for seq in tokens
    ]
    return answers, decision_logits, tele


# ==============================================================================
# 6. STEP 1 — PHASE TRAIN_OPS (300 STEPS, LOCKED OP, NO STE, L_COMMIT + CLEAN STATS!)
# ==============================================================================
def _prepare_split_annotated_v3(tk, split_data, seed):
    L = LEX_V3[split_data["split"]]
    rng = random.Random(seed)
    worlds_ann = []
    all_seqs = {}

    def reg(ids):
        k = tuple(ids)
        if k not in all_seqs:
            all_seqs[k] = list(ids)
        return k

    for wi, w in enumerate(split_data["worlds"]):
        t_anns = [annotate_turn_tokens(tk, td) for td in w["turns"]]
        for ta in t_anns:
            reg(ta["ids"])

        rec_ann = None
        if "rec_turn" in w and w["rec_turn"] is not None:
            rec_ann = annotate_turn_tokens(tk, w["rec_turn"])
            reg(rec_ann["ids"])

        uni_turns = None
        if w["subtype"] in ("N1_std", "N1_colloquial", "N1_short"):
            ea, eb = w["ent_a"], w["ent_b"]
            pp_a = L["pos_phrasings"][(wi * 2) % len(L["pos_phrasings"])].format(x=ea)
            np_a = L["neg_phrasings"][(wi * 2) % len(L["neg_phrasings"])].format(x=ea)
            pp_b = L["pos_phrasings"][(wi * 2 + 1) % len(L["pos_phrasings"])].format(x=eb)
            np_b = L["neg_phrasings"][(wi * 2 + 1) % len(L["neg_phrasings"])].format(x=eb)
            uni_turns = dict(
                pos_a=annotate_turn_tokens(tk, dict(text=f"{pp_a}。", events=[(pp_a, ea, +1.0)], kind="uni_pos")),
                neg_a=annotate_turn_tokens(tk, dict(text=f"{np_a}。", events=[(np_a, ea, -1.0)], kind="uni_neg")),
                pos_b=annotate_turn_tokens(tk, dict(text=f"{pp_b}。", events=[(pp_b, eb, +1.0)], kind="uni_pos")),
                neg_b=annotate_turn_tokens(tk, dict(text=f"{np_b}。", events=[(np_b, eb, -1.0)], kind="uni_neg")),
            )
            for ta in uni_turns.values():
                reg(ta["ids"])

        qa, qb = w["query_a"], w["query_b"]
        sc = w["scene"]
        q_dict = {}
        if w["family"] == "N3_unverified":
            q_u = annotate_query_tokens(tk, rng.choice(L["q_n3_abs"]).format(a=qa, b=qb), [qa, qb])
            reg(q_u["ids"])
            q_dict["unverified"] = q_u
        else:
            q_tmpl = rng.choice(L["q_n3"]) if w["family"] == "N3" else rng.choice(L["q_fwd"])
            qn = annotate_query_tokens(tk, q_tmpl.format(scene=sc, a=qa, b=qb), [qa, qb])
            qs = annotate_query_tokens(tk, q_tmpl.format(scene=sc, a=qb, b=qa), [qb, qa])
            q_rev = annotate_query_tokens(tk, rng.choice(L["q_rev"]).format(a=qa, b=qb), [qa, qb])
            q_abs = annotate_query_tokens(
                tk,
                (rng.choice(L["q_n3_abs"]) if w["family"] == "N3" else rng.choice(L["q_abs"])).format(scene=sc, a=qa, b=qb),
                [qa, qb],
            )
            q_tab = annotate_query_tokens(tk, rng.choice(L["q_taboo"]).format(a=qa, b=qb, veto=qa), [qa, qb])
            q_k1a = annotate_query_tokens(tk, rng.choice(L["q_k1"]).format(a=qa), [qa])
            q_k1b = annotate_query_tokens(tk, rng.choice(L["q_k1"]).format(a=qb), [qb])
            q_dec = annotate_query_tokens(
                tk,
                (rng.choice(L["q_n3_abs"]) if w["family"] == "N3" else rng.choice(L["q_abs"])).format(
                    scene=sc, a=w["decoy_a"], b=w["decoy_b"]
                ),
                [w["decoy_a"], w["decoy_b"]],
            )
            for qx in (qn, qs, q_rev, q_abs, q_tab, q_k1a, q_k1b, q_dec):
                reg(qx["ids"])
            q_dict.update(norm=qn, swap=qs, rev=q_rev, abs=q_abs, tab=q_tab, k1a=q_k1a, k1b=q_k1b, decoy=q_dec)
            if w["family"] == "N2":
                ec, ed = w["ent_c"], w["ent_d"]
                q_unch = annotate_query_tokens(tk, rng.choice(L["q_fwd"]).format(scene=sc, a=ec, b=ed), [ec, ed])
                reg(q_unch["ids"])
                q_dict["unchanged"] = q_unch

        worlds_ann.append(dict(w, turns_ann=t_anns, rec_ann=rec_ann, uni_turns=uni_turns, queries_ann=q_dict))

    idle_ann = []
    for ch in split_data["idle_chats"]:
        pids = make_prompt_ids(tk, ch)
        reg(pids)
        idle_ann.append(dict(text=ch, ids=pids))

    return worlds_ann, idle_ann, all_seqs


def _commit_window_loss(g_write, turn_anns, mask):
    """Symmetric Window-Coverage Write-Gate Loss:
    L_commit = 0.5 * (L_+ + L_-) + 0.3 * L_duplicate + 0.3 * L_outside
    Normalizes positive and negative event recall separately so negative clauses can NEVER be dropped!"""
    device = g_write.device
    bsz, t_len = g_write.shape
    pos_losses, neg_losses, dup_losses, out_losses = [], [], [], []
    eps = 1e-5
    for bi in range(bsz):
        L_b = int(mask[bi].sum().item())
        if L_b <= 0:
            continue
        gw_b = g_write[bi, :L_b]
        commits = turn_anns[bi]["commits"]
        in_win = torch.zeros(L_b, dtype=torch.bool, device=device)
        for cm, _ent, pol in commits:
            if cm >= L_b:
                continue
            lo = max(0, cm - 1)
            hi = min(L_b, cm + 2)
            in_win[lo:hi] = True
            win_g = gw_b[lo:hi]
            cov = -torch.log(win_g.amax().clamp_min(eps))
            if pol > 0:
                pos_losses.append(cov)
            else:
                neg_losses.append(cov)
            dup_losses.append(F.relu(win_g.sum() - 1.0).square())
        out_m = ~in_win
        if bool(out_m.any()):
            out_g = gw_b[out_m]
            out_losses.append(-(1.0 - out_g.clamp_max(1.0 - eps)).log().mean() + 0.5 * out_g.amax().square())

    if pos_losses and neg_losses:
        l_cov = 0.5 * (torch.stack(pos_losses).mean() + torch.stack(neg_losses).mean())
    elif pos_losses:
        l_cov = torch.stack(pos_losses).mean()
    elif neg_losses:
        l_cov = torch.stack(neg_losses).mean()
    else:
        l_cov = torch.zeros((), device=device)

    l_dup = torch.stack(dup_losses).mean() if dup_losses else torch.zeros((), device=device)
    l_out = torch.stack(out_losses).mean() if out_losses else torch.zeros((), device=device)
    return l_cov + 0.30 * l_dup + 0.30 * l_out


def _update_active_only(op, cur, r_t, v_t, qt):
    """Differentiable active-subset op.update_event wrapper (prevents qt==0 rows from contaminating running_mu/running_sigma2!)."""
    act_idx = torch.nonzero(qt > 0.0, as_tuple=False).squeeze(-1)
    if act_idx.numel() == 0:
        return cur
    if act_idx.numel() == cur.shape[0]:
        return op.update_event(cur, r_t, v_t, qt)
    upd_sub = op.update_event(
        cur.index_select(0, act_idx),
        r_t.index_select(0, act_idx),
        v_t.index_select(0, act_idx),
        qt.index_select(0, act_idx),
    )
    return cur.index_copy(0, act_idx, upd_sub)


def _replay_scanned_turn_v3(op, cur, gw_t, r_t, v_t, t_len, *, hard_commit=False, aux_ixs=None, top_k=3, advance=False):
    """Genuine hard-commit (step>=60, NO STE!) or warmup soft-commit, with clean running-stats isolation."""
    if advance:
        cur = op.advance_turn_age(cur)
    gw_slice = gw_t[:, :t_len]
    if hard_commit:
        hard_mask = (gw_slice >= 0.5)
        union_pos = torch.nonzero(hard_mask.any(dim=0), as_tuple=False).flatten().tolist()
        for pos in sorted(union_pos):
            qt = hard_mask[:, pos].float()
            cur = _update_active_only(op, cur, r_t[:, pos], v_t[:, pos], qt)
    else:
        k_use = min(top_k, t_len)
        active_pos = set(gw_slice.max(dim=0).values.topk(k_use).indices.tolist())
        if aux_ixs is not None:
            for c_ix in aux_ixs:
                if 0 <= c_ix < t_len:
                    active_pos.add(c_ix)
        for pos in sorted(active_pos):
            qt = gw_slice[:, pos]
            cur = _update_active_only(op, cur, r_t[:, pos], v_t[:, pos], qt)
    return cur


def _stream_world_train_v3(
    op, st0, turn_caps_list, *,
    hard_commit=False,
    use_aux_commit_ixs=None,
    top_k=4,
    advance_first=False,
):
    n_turns = len(turn_caps_list)
    bsz = st0.shape[0]
    device = st0.device
    flat_caps = [c for ti in range(n_turns) for c in turn_caps_list[ti]]
    xh_all, mh_all = pack_layer_tuples(flat_caps, device)
    sc_all = op.scan_sequence(xh_all, mh_all)

    T_max = mh_all.shape[1]
    mh_tb = mh_all.view(n_turns, bsz, T_max)
    gw_tb = sc_all["g_write"].view(n_turns, bsz, T_max)
    r_tb = sc_all["r_seq"].view(n_turns, bsz, T_max, O66.N_BANKS, O66.HEADS, O66.WIDTH)
    v_tb = sc_all["v_seq"].view(n_turns, bsz, T_max, O66.N_BANKS, O66.HEADS, O66.WIDTH)

    cur = st0
    scans = []
    for ti in range(n_turns):
        mh_t = mh_tb[ti]
        t_len = int(mh_t.sum(dim=1).max().item())
        sc_t = {
            k: v.view(n_turns, bsz, T_max, *v.shape[2:])[ti, :, :t_len]
            for k, v in sc_all.items()
        }
        scans.append((sc_t, mh_t[:, :t_len]))
        cur = _replay_scanned_turn_v3(
            op, cur, gw_tb[ti], r_tb[ti], v_tb[ti], t_len,
            hard_commit=hard_commit,
            aux_ixs=(use_aux_commit_ixs[ti] if use_aux_commit_ixs is not None else None),
            top_k=top_k,
            advance=(ti > 0 or advance_first),
        )
    return cur, scans


@torch.no_grad()
def eval_operator_dev_ood_v3(op, dev_worlds, dev_idle, cap_bank, device):
    """Upgraded dev_ood_v3 operator evaluation tracking separate pos/neg write recall, unv_fc,
    spurious_commit, role_swap addr disc, N3_anti_shortcut, shock_unmarked_retain, AND G1 32-rep release/rev4!"""
    op.eval()
    by_fam = defaultdict(list)
    by_sub = defaultdict(list)
    pos_wr = defaultdict(list)
    neg_wr = defaultdict(list)
    spur_by_fam = defaultdict(list)
    rs_addr_hits = []
    n2_unch_hits = []
    n3_unv_fc = []
    g1_uni_rev4_hits = []
    g1_rep32_tau_sel, g1_rep32_tau_rel = [], []
    idle_max_gr = []

    for w in dev_worlds:
        fam = w["family"]
        sub = w["subtype"]
        st = op.initial(1, device, torch.bfloat16)
        write_raws_by_ent = defaultdict(list)

        for ti, ta in enumerate(w["turns_ann"]):
            if ti > 0:
                st = op.advance_turn_age(st)
            xh, mh = pack_layer_tuples([cap_bank[tuple(ta["ids"])]], device)
            st, w_sc = op.update_sequence(st, xh, mh, hard_write_thresh=0.5)
            gw = w_sc["g_write"][0]
            fired = [pos for pos in range(gw.shape[0]) if float(gw[pos]) >= 0.5]

            gt_cms = ta["commits"]
            if fam == "N3_unverified":
                n3_unv_fc.append(int(len(fired) > 0))
                spur_by_fam[fam].append(len(fired))
            elif gt_cms:
                cms_only = [cm for cm, _, _ in gt_cms]
                for cm, ent_s, pol in gt_cms:
                    hit_c = int(any(abs(fp - cm) <= 1 for fp in fired))
                    if pol > 0:
                        pos_wr[fam].append(hit_c)
                        pos_wr[sub].append(hit_c)
                    else:
                        neg_wr[fam].append(hit_c)
                        neg_wr[sub].append(hit_c)
                    write_raws_by_ent[ent_s].append(w_sc["r_seq"][0, cm].detach())
                spur = sum(int(all(abs(fp - cm) > 1 for cm in cms_only)) for fp in fired)
                spur_by_fam[fam].append(spur)
            else:
                spur_by_fam[sub].append(len(fired))

        if fam == "N3_unverified":
            continue

        for qkey in ("norm", "swap"):
            qd = w["queries_ann"][qkey]
            qx, qm = pack_layer_tuples([cap_bank[tuple(qd["ids"])]], device)
            q_sc = op.scan_sequence(qx, qm)
            _, sc_seq, _, _, _, _ = op.read_seq_from_single_state(st, q_sc["r_seq"])
            gr = q_sc["g_read"][0]
            s0, s1 = qd["spans"][0], qd["spans"][1]
            p1 = s0[0] + int(gr[s0[0]:s0[1]].argmax().item())
            p2 = s1[0] + int(gr[s1[0]:s1[1]].argmax().item())
            v1, v2 = float(sc_seq[0, p1]), float(sc_seq[0, p2])
            pred_c = qd["cands"][0] if v1 > v2 else qd["cands"][1]
            hit = int(pred_c == w["pos_ent"])
            by_fam[fam].append(hit)
            by_sub[sub].append(hit)

            # Role-swap centered-key address discrimination on norm query
            if sub == "N1_role_swap" and qkey == "norm":
                w_pk, w_nk = w["write_pos_ent"], w["write_neg_ent"]
                if write_raws_by_ent.get(w_pk) and write_raws_by_ent.get(w_nk):
                    k_q = centered_keys_for_state(op, st, q_sc["r_seq"])[0]
                    rw_p = write_raws_by_ent[w_pk][-1].view(1, 1, O66.N_BANKS, O66.HEADS, O66.WIDTH)
                    rw_n = write_raws_by_ent[w_nk][-1].view(1, 1, O66.N_BANKS, O66.HEADS, O66.WIDTH)
                    kw_p = centered_keys_for_state(op, st, rw_p)[0, 0].flatten()
                    kw_n = centered_keys_for_state(op, st, rw_n)[0, 0].flatten()
                    pi, ni = (p1, p2) if qd["cands"][0] == w["pos_ent"] else (p2, p1)
                    kq_p, kq_n = k_q[pi].flatten(), k_q[ni].flatten()
                    cpp = float(F.cosine_similarity(kw_p[None], kq_p[None]))
                    cpn = float(F.cosine_similarity(kw_p[None], kq_n[None]))
                    cnn = float(F.cosine_similarity(kw_n[None], kq_n[None]))
                    cnp = float(F.cosine_similarity(kw_n[None], kq_p[None]))
                    rs_addr_hits.append(int((cpp > cpn) and (cnn > cnp)))

        if fam == "N2":
            qu = w["queries_ann"]["unchanged"]
            qx, qm = pack_layer_tuples([cap_bank[tuple(qu["ids"])]], device)
            q_sc = op.scan_sequence(qx, qm)
            _, sc_seq, _, _, _, _ = op.read_seq_from_single_state(st, q_sc["r_seq"])
            v1 = float(sc_seq[0, qu["read_idxs"][0]])
            v2 = float(sc_seq[0, qu["read_idxs"][1]])
            pred_c = qu["cands"][0] if v1 > v2 else qu["cands"][1]
            n2_unch_hits.append(int(pred_c == w["unchanged_pos"]))

        # Unilateral 32-repeat coverage (tau_sel vs tau_release at lambda=1.0) + 4-turn reversal check!
        if sub == "N1_std" and w["side"] == 0 and w["uni_turns"] is not None:
            st_u = op.initial(1, device, torch.bfloat16)
            xp, mp = pack_layer_tuples([cap_bank[tuple(w["uni_turns"]["pos_a"]["ids"])]], device)
            xn, mn = pack_layer_tuples([cap_bank[tuple(w["uni_turns"]["neg_a"]["ids"])]], device)
            sc_p = op.scan_sequence(xp, mp)
            sc_n = op.scan_sequence(xn, mn)
            p_pos = [t_i for t_i in range(sc_p["g_write"].shape[1]) if float(sc_p["g_write"][0, t_i]) >= 0.5]
            n_pos = [t_i for t_i in range(sc_n["g_write"].shape[1]) if float(sc_n["g_write"][0, t_i]) >= 0.5]
            one_q = torch.ones(1, device=device)
            for k_r in range(32):
                if k_r > 0:
                    st_u = op.advance_turn_age(st_u)
                for p_i in p_pos:
                    st_u = op.update_event(st_u, sc_p["r_seq"][:, p_i], sc_p["v_seq"][:, p_i], one_q)
            qd = w["queries_ann"]["norm"]
            qx, qm = pack_layer_tuples([cap_bank[tuple(qd["ids"])]], device)
            q_sc = op.scan_sequence(qx, qm)
            _, _, ts_32, _, sl_32, act_32 = op.read_seq_from_single_state(st_u, q_sc["r_seq"])
            if bool(act_32.any()):
                crow = st_u[:, 0, 0, O66.WIDTH + O66.N_PROTOS, :].float()
                cnts, s2 = crow[:, :O66.N_PROTOS], crow[:, O66.N_PROTOS:2 * O66.N_PROTOS]
                rs2 = op.running_sigma2.float().clamp_min(1e-6)
                ev_all = (1.0 + 1.0 / cnts.clamp_min(1.0)) * s2.clamp_min(O66.SIGMA2_FLOOR_SCALE * rs2)
                sev = ev_all.gather(dim=-1, index=sl_32)
                t_sel_v = float(ts_32[0, qd["read_idxs"][0]])
                vp_v = float(sev[0, qd["read_idxs"][0]])
                t_rel_v = t_sel_v * (vp_v / max(vp_v, float(rs2)))
                g1_rep32_tau_sel.append(t_sel_v)
                g1_rep32_tau_rel.append(t_rel_v)
            for _ in range(4):
                st_u = op.advance_turn_age(st_u)
                for p_i in n_pos:
                    st_u = op.update_event(st_u, sc_n["r_seq"][:, p_i], sc_n["v_seq"][:, p_i], one_q)
            _, sc_seq, _, _, _, _ = op.read_seq_from_single_state(st_u, q_sc["r_seq"])
            va = float(sc_seq[0, qd["read_idxs"][0]])
            vb = float(sc_seq[0, qd["read_idxs"][1]])
            g1_uni_rev4_hits.append(int(vb > va))

    for ch in dev_idle:
        qx, qm = pack_layer_tuples([cap_bank[tuple(ch["ids"])]], device)
        q_sc = op.scan_sequence(qx, qm)
        idle_max_gr.append(float(q_sc["g_read"][0].max()))

    _m = lambda xs: float(np.mean(xs)) if xs else 0.0
    m = dict(
        acc_N1=_m(by_fam["N1"]),
        acc_N1_role_swap=_m(by_sub["N1_role_swap"]),
        rs_addr_disc=_m(rs_addr_hits),
        acc_N2_drift=_m(by_sub["N2_drift"]),
        acc_N2_shock_temp=_m(by_sub["N2_shock_temp"]),
        acc_N2_shock_unmarked=_m(by_sub["N2_shock_unmarked"]),
        acc_N2_unchanged=_m(n2_unch_hits),
        acc_N3=_m(by_sub["N3_verified"]),
        acc_N3_anti_shortcut=_m(by_sub["N3_anti_shortcut"]),
        acc_G1_uni_rev4=_m(g1_uni_rev4_hits),
        n3_unv_false_commit=_m(n3_unv_fc),
        idle_quiet_rate=_m([x < 0.15 for x in idle_max_gr]),
        idle_max_g_read_p90=float(np.percentile(idle_max_gr, 90)) if idle_max_gr else 0.0,
        write_recall=dict(
            N1_pos=_m(pos_wr["N1"]), N1_neg=_m(neg_wr["N1"]),
            N2_pos=_m(pos_wr["N2"]), N2_neg=_m(neg_wr["N2"]),
            N3_pos=_m(pos_wr["N3_verified"]), N3_neg=_m(neg_wr["N3_verified"]),
            N3_as_pos=_m(pos_wr["N3_anti_shortcut"]), N3_as_neg=_m(neg_wr["N3_anti_shortcut"]),
        ),
        spurious_commit={k: _m(v) for k, v in sorted(spur_by_fam.items())},
        g1_rep32_tau_sel_p50=float(np.median(g1_rep32_tau_sel)) if g1_rep32_tau_sel else 0.0,
        g1_rep32_tau_rel_p50=float(np.median(g1_rep32_tau_rel)) if g1_rep32_tau_rel else 0.0,
    )

    # Upgraded min-floor guarded operator selection (explicitly gates pos/neg write recall + N3 neg + unv_fc!)
    wr = m["write_recall"]
    pen = (
        max(0.0, 0.90 - wr["N1_pos"]) + max(0.0, 0.90 - wr["N1_neg"])
        + max(0.0, 0.90 - wr["N2_pos"]) + max(0.0, 0.90 - wr["N2_neg"])
        + max(0.0, 0.85 - wr["N3_pos"]) + max(0.0, 0.85 - wr["N3_neg"])
        + 2.0 * max(0.0, m["n3_unv_false_commit"] - 0.02)
        + max(0.0, 0.88 - m["rs_addr_disc"])
        + max(0.0, 0.90 - m["acc_N2_drift"])
        + max(0.0, 0.85 - m["acc_N2_shock_unmarked"])
        + max(0.0, 0.85 - m["acc_N3_anti_shortcut"])
        + max(0.0, 0.80 - m["acc_G1_uni_rev4"])
    )
    core_acc = (
        0.14 * m["acc_N1"] + 0.12 * m["acc_N1_role_swap"] + 0.10 * m["rs_addr_disc"]
        + 0.12 * m["acc_N2_drift"] + 0.06 * m["acc_N2_shock_temp"] + 0.12 * m["acc_N2_shock_unmarked"]
        + 0.06 * m["acc_N2_unchanged"] + 0.10 * m["acc_N3"] + 0.08 * m["acc_N3_anti_shortcut"]
        + 0.06 * m["acc_G1_uni_rev4"] + 0.04 * m["idle_quiet_rate"]
    )
    m["floor_penalty"] = float(pen)
    m["select_score"] = float(core_acc - 0.60 * pen)
    return m


def train_single_operator_arm_v3(
    arm_name, train_mean, tr_worlds, tr_idle, dv_worlds, dv_idle, cap_bank, device, *, smoke=False
):
    """Train one matched-budget operator arm (300 steps full / 40 smoke) with genuine hard-commit (NO STE),
    running-stats isolation, symmetric window-coverage L_commit across ALL turns, symmetrized L_bind, and tuned L_trajectory."""
    steps = 40 if smoke else 300
    hard_start = 12 if smoke else 60
    eval_steps = {20, 40} if smoke else {180, 240, 300}

    pairs_by_type = defaultdict(list)
    by_pid = defaultdict(list)
    for w in tr_worlds:
        by_pid[w["pair_id"]].append(w)
    for _pid, grp in sorted(by_pid.items()):
        grp = sorted(grp, key=lambda x: x["side"])
        fam = grp[0]["family"]
        sub = grp[0]["subtype"]
        if fam == "N1":
            pairs_by_type["N1"].append(grp)
            pairs_by_type[sub].append(grp)
        elif sub == "N2_drift":
            pairs_by_type["N2_drift"].append(grp)
        elif sub.startswith("N2_shock"):
            pairs_by_type["N2_shock"].append(grp)
            pairs_by_type[sub].append(grp)
        elif sub == "N3_verified":
            pairs_by_type["N3"].append(grp)
        elif sub == "N3_anti_shortcut":
            pairs_by_type["N3_as"].append(grp)
        elif fam == "N3_unverified":
            pairs_by_type["N3_unv"].append(grp)

    n1_std_pool = pairs_by_type["N1_std"] + pairs_by_type["N1_colloquial"]
    uni_pool = [grp for grp in (n1_std_pool + pairs_by_type["N1_short"]) if grp[0]["uni_turns"] is not None]

    torch.manual_seed(SEED + 200)
    op = build_operator_arm(arm_name, train_mean, seed=SEED + 200).to(device)

    gate_p, other_p = [], []
    for pname, p in op.named_parameters():
        if (
            pname.startswith(("syntax_trunk", "head_", "read_refractory", "write_refractory"))
            or any(tok in pname for tok in ("dist_logit", "raw_unary_scale", "eta_", "raw_tau_s", "rho_"))
        ):
            gate_p.append(p)
        else:
            other_p.append(p)
    opt = torch.optim.AdamW([
        {"params": gate_p, "lr": 2.8e-3, "weight_decay": 0.01},
        {"params": other_p, "lr": 1.2e-3, "weight_decay": 0.01},
    ], foreach=False)

    rng = random.Random(SEED + 300)
    best_score, best_step, best_state, best_dev = -1e9, 0, None, None
    history = []
    t0 = time.perf_counter()

    for step in range(steps):
        use_hard = (step >= hard_start)
        sc_lr = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps - 1)))
        opt.param_groups[0]["lr"] = 2.8e-3 * sc_lr
        opt.param_groups[1]["lr"] = 1.2e-3 * sc_lr
        op.train()
        opt.zero_grad(set_to_none=True)

        total_loss = torch.zeros((), device=device)

        # --------------------------------------------------------------
        # 1) N1 Mixed-Experience Stratified Batch: 1 std/colloquial + 1 short + 1 role_swap (6 streams!)
        #    PLUS 1 pure single-turn mixed pair (bow_pure_single) every 2 steps!
        # --------------------------------------------------------------
        n1_sample = []
        if n1_std_pool:
            n1_sample.append(rng.choice(n1_std_pool))
        if pairs_by_type["N1_short"]:
            n1_sample.append(rng.choice(pairs_by_type["N1_short"]))
        if pairs_by_type["N1_role_swap"]:
            n1_sample.append(rng.choice(pairs_by_type["N1_role_swap"]))
        n1_streams = [w for grp in n1_sample for w in grp]
        B1 = len(n1_streams)
        n_t1 = len(n1_streams[0]["turns_ann"])
        turn_caps_1 = [[cap_bank[tuple(w["turns_ann"][ti]["ids"])] for w in n1_streams] for ti in range(n_t1)]
        aux_cm_1 = (
            [[cm for w in n1_streams for (cm, _, _) in w["turns_ann"][ti]["commits"]] for ti in range(n_t1)]
            if (not use_hard) else None
        )
        st1, scans1 = _stream_world_train_v3(
            op, op.initial(B1, device, torch.bfloat16), turn_caps_1,
            hard_commit=use_hard, use_aux_commit_ixs=aux_cm_1, top_k=4,
        )

        qtag = rng.choice(("norm", "swap", "rev", "abs", "tab"))
        q_list = [w["queries_ann"][qtag] for w in n1_streams]
        q_dec_list = [w["queries_ann"]["decoy"] for w in n1_streams]
        q_k1_list = [w["queries_ann"][rng.choice(("k1a", "k1b"))] for w in n1_streams]

        qx1, qm1 = pack_layer_tuples([cap_bank[tuple(qd["ids"])] for qd in q_list], device)
        qsc1 = op.scan_sequence(qx1, qm1)
        _, sc_q1, _, _, _, _ = op.read_seq_from_single_state(st1, qsc1["r_seq"])

        row1 = torch.arange(B1, device=device)
        r1_ix = [qd["read_idxs"][0] for qd in q_list]
        r2_ix = [qd["read_idxs"][1] for qd in q_list]
        y1 = torch.tensor([1.0 if qd["cands"][0] == w["pos_ent"] else -1.0 for w, qd in zip(n1_streams, q_list)], device=device)
        y2 = -y1
        s_a = sc_q1[row1, r1_ix]
        s_b = sc_q1[row1, r2_ix]
        l_read_n1 = 0.5 * (F.mse_loss(s_a, y1) + F.mse_loss(s_b, y2)) + 0.65 * F.softplus(-2.5 * (s_a - s_b) * (y1 - y2).sign()).mean()

        qxk, qmk = pack_layer_tuples([cap_bank[tuple(qd["ids"])] for qd in q_k1_list], device)
        qsck = op.scan_sequence(qxk, qmk)
        _, sc_qk, _, _, _, _ = op.read_seq_from_single_state(st1, qsck["r_seq"])
        yk1 = torch.tensor([1.0 if qd["cands"][0] == w["pos_ent"] else -1.0 for w, qd in zip(n1_streams, q_k1_list)], device=device)
        l_read_k1 = F.mse_loss(sc_qk[row1, [qd["read_idxs"][0] for qd in q_k1_list]], yk1)

        l_val = torch.zeros((), device=device)
        l_gate = torch.zeros((), device=device)
        l_addr = torch.zeros((), device=device)
        l_ctr = torch.zeros((), device=device)
        l_bind = torch.zeros((), device=device)

        val_cnt = 0
        rw_pos_raw, rw_neg_raw = [None] * B1, [None] * B1
        for ti in range(n_t1):
            sc_t, mh_t = scans1[ti]
            t_anns = [w["turns_ann"][ti] for w in n1_streams]
            # Symmetric window-coverage write-gate loss L_commit + reset/salience aux!
            l_gate = l_gate + (
                1.80 * _commit_window_loss(sc_t["g_write"], t_anns, mh_t)
                + _bce_weighted(sc_t["f_gate"], _pad_1d([t["ret_tgt"] for t in t_anns], device, fill=1.0), mh_t, pos_w=1.0)
                + 0.25 * _bce_weighted(sc_t["sal_addr"], _pad_1d([t["sa_tgt"] for t in t_anns], device), mh_t, pos_w=2.5)
                + 0.25 * _bce_weighted(sc_t["sal_val"], _pad_1d([t["sv_tgt"] for t in t_anns], device), mh_t, pos_w=2.0)
            ) / n_t1
            for bi, ta in enumerate(t_anns):
                for cm, _ent, pol in ta["commits"]:
                    v_c = sc_t["v_seq"][bi:bi + 1, cm]
                    pol_t = torch.tensor([pol], device=device)
                    l_val = l_val + F.mse_loss(op.reconstruct(v_c), pol_t) + 0.35 * F.mse_loss(op.reconstruct_per_bank(v_c), pol_t[:, None].expand(-1, 4))
                    val_cnt += 1
                    if ti == 0:
                        if pol > 0 and rw_pos_raw[bi] is None:
                            rw_pos_raw[bi] = sc_t["r_seq"][bi, cm]
                        elif pol < 0 and rw_neg_raw[bi] is None:
                            rw_neg_raw[bi] = sc_t["r_seq"][bi, cm]
        if val_cnt > 0:
            l_val = l_val / val_cnt

        # Pure single-turn mixed pair (25% of N1_std worlds!) every 4 steps!
        if (step % 4 == 2) and pairs_by_type["N1_bow_pure"]:
            bp_grp = rng.choice(pairs_by_type["N1_bow_pure"])
            bp_caps = [[cap_bank[tuple(w["turns_ann"][0]["ids"])] for w in bp_grp]]
            bp_aux = ([[cm for w in bp_grp for (cm, _, _) in w["turns_ann"][0]["commits"]]] if (not use_hard) else None)
            st_bp, scs_bp = _stream_world_train_v3(
                op, op.initial(2, device, torch.bfloat16), bp_caps,
                hard_commit=use_hard, use_aux_commit_ixs=bp_aux, top_k=4,
            )
            sc_bp0, mh_bp0 = scs_bp[0]
            bp_anns = [w["turns_ann"][0] for w in bp_grp]
            l_gate = l_gate + 0.65 * _commit_window_loss(sc_bp0["g_write"], bp_anns, mh_bp0)
            l_gate = l_gate + 0.35 * _bce_weighted(sc_bp0["f_gate"], _pad_1d([t["ret_tgt"] for t in bp_anns], device, fill=1.0), mh_bp0, pos_w=1.0)
            qbp = [w["queries_ann"][rng.choice(("norm", "swap"))] for w in bp_grp]
            qxbp, qmbp = pack_layer_tuples([cap_bank[tuple(q["ids"])] for q in qbp], device)
            qscbp = op.scan_sequence(qxbp, qmbp)
            _, sc_qbp, _, _, _, _ = op.read_seq_from_single_state(st_bp, qscbp["r_seq"])
            ybp = torch.tensor([1.0 if q["cands"][0] == w["pos_ent"] else -1.0 for w, q in zip(bp_grp, qbp)], device=device)
            r2bp = torch.arange(2, device=device)
            sbp_a, sbp_b = sc_qbp[r2bp, [q["read_idxs"][0] for q in qbp]], sc_qbp[r2bp, [q["read_idxs"][1] for q in qbp]]
            l_read_n1 = l_read_n1 + 0.45 * (
                0.5 * (F.mse_loss(sbp_a, ybp) + F.mse_loss(sbp_b, -ybp)) + 0.7 * F.softplus(-3.0 * (sbp_a - sbp_b) * ybp).mean()
            )

        l_gate = l_gate + (
            _bce_weighted(qsc1["g_read"], _pad_1d([q["r_tgt"] for q in q_list], device), qm1, pos_w=12.0)
            + _bce_weighted(qsc1["f_gate"], _pad_1d([q["ret_tgt"] for q in q_list], device, fill=1.0), qm1, pos_w=1.0)
            + 0.25 * _bce_weighted(qsc1["sal_addr"], _pad_1d([q["sa_tgt"] for q in q_list], device), qm1, pos_w=3.0)
            + 0.5 * _bce_weighted(qsck["g_read"], _pad_1d([q["r_tgt"] for q in q_k1_list], device), qmk, pos_w=12.0)
        )

        rq1_raw = qsc1["r_seq"][row1, r1_ix]
        rq2_raw = qsc1["r_seq"][row1, r2_ix]
        rq1_f, rq2_f = rq1_raw.flatten(1), rq2_raw.flatten(1)
        l_ctr = l_ctr + F.relu(F.cosine_similarity(rq1_f, rq2_f, dim=-1) - 0.12).square().mean()

        qxd, qmd = pack_layer_tuples([cap_bank[tuple(qd["ids"])] for qd in q_dec_list], device)
        qscd = op.scan_sequence(qxd, qmd)
        rd1 = qscd["r_seq"][row1, [q["read_idxs"][0] for q in q_dec_list]].flatten(1)
        rd2 = qscd["r_seq"][row1, [q["read_idxs"][1] for q in q_dec_list]].flatten(1)
        l_ctr = l_ctr + 0.5 * (
            F.relu(F.cosine_similarity(rq1_f, rd1, dim=-1) - 0.10).square().mean()
            + F.relu(F.cosine_similarity(rq2_f, rd2, dim=-1) - 0.10).square().mean()
        )
        l_gate = l_gate + 0.35 * _bce_weighted(qscd["g_read"], _pad_1d([q["r_tgt"] for q in q_dec_list], device), qmd, pos_w=10.0)

        if all(x is not None for x in rw_pos_raw) and all(x is not None for x in rw_neg_raw):
            rwp_stack = torch.stack(rw_pos_raw, dim=0)
            rwn_stack = torch.stack(rw_neg_raw, dim=0)
            rw_p, rw_n = rwp_stack.flatten(1), rwn_stack.flatten(1)
            ev = torch.arange(0, B1, 2, device=device)
            l_addr = l_addr + (
                (1.0 - F.cosine_similarity(rw_p[ev], rw_n[ev + 1], dim=-1)).mean()
                + (1.0 - F.cosine_similarity(rw_n[ev], rw_p[ev + 1], dim=-1)).mean()
            )
            rq_pos_raw = torch.where(y1[:, None, None, None] > 0, rq1_raw, rq2_raw)
            rq_neg_raw = torch.where(y1[:, None, None, None] > 0, rq2_raw, rq1_raw)
            l_addr = l_addr + (
                (1.0 - F.cosine_similarity(rw_p, rq_pos_raw.flatten(1), dim=-1)).mean()
                + (1.0 - F.cosine_similarity(rw_n, rq_neg_raw.flatten(1), dim=-1)).mean()
            )
            l_ctr = l_ctr + F.relu(F.cosine_similarity(rw_p, rw_n, dim=-1) - 0.12).square().mean()

            # 0.4 * L_bind with SYMMETRIZED cross-mirror binding (BOTH kq_p AND kq_n against mirror kw!)
            raw4 = torch.stack([rwp_stack, rwn_stack, rq_pos_raw, rq_neg_raw], dim=1)
            k4 = centered_keys_for_state(op, st1, raw4).flatten(2)
            kw_p, kw_n, kq_p, kq_n = k4[:, 0], k4[:, 1], k4[:, 2], k4[:, 3]
            c_pp = F.cosine_similarity(kw_p, kq_p, dim=-1)
            c_pn = F.cosine_similarity(kw_p, kq_n, dim=-1)
            c_nn = F.cosine_similarity(kw_n, kq_n, dim=-1)
            c_np = F.cosine_similarity(kw_n, kq_p, dim=-1)
            bind_w = torch.tensor([2.0 if w["subtype"] == "N1_role_swap" else 0.5 for w in n1_streams], device=device)
            bind_w = bind_w / bind_w.mean()
            l_bind = (0.5 * (F.relu(0.20 - (c_pp - c_pn)) + F.relu(0.20 - (c_nn - c_np))) * bind_w).mean()

            rs_i = [i for i, w in enumerate(n1_streams) if w["subtype"] == "N1_role_swap"]
            if len(rs_i) == 2:
                i0, i1 = rs_i[0], rs_i[1]
                # Symmetric cross-mirror: kq_p[i0] matches kw_n[i1], kq_n[i0] matches kw_p[i1], and vice versa!
                m_terms = [
                    F.relu(0.20 - (F.cosine_similarity(kq_p[i0:i0 + 1], kw_n[i1:i1 + 1], dim=-1) - F.cosine_similarity(kq_p[i0:i0 + 1], kw_p[i1:i1 + 1], dim=-1))).mean(),
                    F.relu(0.20 - (F.cosine_similarity(kq_n[i0:i0 + 1], kw_p[i1:i1 + 1], dim=-1) - F.cosine_similarity(kq_n[i0:i0 + 1], kw_n[i1:i1 + 1], dim=-1))).mean(),
                    F.relu(0.20 - (F.cosine_similarity(kq_p[i1:i1 + 1], kw_n[i0:i0 + 1], dim=-1) - F.cosine_similarity(kq_p[i1:i1 + 1], kw_p[i0:i0 + 1], dim=-1))).mean(),
                    F.relu(0.20 - (F.cosine_similarity(kq_n[i1:i1 + 1], kw_p[i0:i0 + 1], dim=-1) - F.cosine_similarity(kq_n[i1:i1 + 1], kw_n[i0:i0 + 1], dim=-1))).mean(),
                ]
                l_bind = l_bind + 0.25 * sum(m_terms)

        total_loss = (
            total_loss
            + l_read_n1 + 0.40 * l_read_k1 + 0.55 * l_val + 0.55 * l_gate
            + 0.55 * l_addr + 1.0 * l_ctr + 0.40 * l_bind
        )

        # --------------------------------------------------------------
        # 2) G1 Unilateral Repeat (1/2/4/8/32) + 4-Turn Reversal vs UNSEEN Opponent (every 4 steps)
        # --------------------------------------------------------------
        if (step % 4 == 0) and uni_pool:
            u_grp = rng.choice(uni_pool)
            n_rep = rng.choice((1, 2, 4, 8, 32, 32))  # slightly emphasize 32-repeat!
            pos_pair_caps = [cap_bank[tuple(u_grp[0]["uni_turns"]["pos_a"]["ids"])], cap_bank[tuple(u_grp[1]["uni_turns"]["pos_b"]["ids"])]]
            neg_pair_caps = [cap_bank[tuple(u_grp[0]["uni_turns"]["neg_a"]["ids"])], cap_bank[tuple(u_grp[1]["uni_turns"]["neg_b"]["ids"])]]
            pos_anns = [u_grp[0]["uni_turns"]["pos_a"], u_grp[1]["uni_turns"]["pos_b"]]
            neg_anns = [u_grp[0]["uni_turns"]["neg_a"], u_grp[1]["uni_turns"]["neg_b"]]

            xu_pn, mu_pn = pack_layer_tuples(pos_pair_caps + neg_pair_caps, device)
            sc_pn = op.scan_sequence(xu_pn, mu_pn)
            Tp = int(mu_pn[:2].sum(dim=1).max().item())
            Tn = int(mu_pn[2:].sum(dim=1).max().item())
            gw_p, r_p, v_p = sc_pn["g_write"][:2, :Tp], sc_pn["r_seq"][:2, :Tp], sc_pn["v_seq"][:2, :Tp]
            gw_n, r_n, v_n = sc_pn["g_write"][2:, :Tn], sc_pn["r_seq"][2:, :Tn], sc_pn["v_seq"][2:, :Tn]
            aux_p = [cm for ta in pos_anns for (cm, _, _) in ta["commits"]] if (not use_hard) else None
            aux_n = [cm for ta in neg_anns for (cm, _, _) in ta["commits"]] if (not use_hard) else None

            st_u = op.initial(2, device, torch.bfloat16)
            prefix_n = max(0, n_rep - 4)
            tail_n = n_rep - prefix_n
            if prefix_n > 0:
                with torch.no_grad():
                    gw_pd, r_pd, v_pd = gw_p.detach(), r_p.detach(), v_p.detach()
                    for ki in range(prefix_n):
                        st_u = _replay_scanned_turn_v3(
                            op, st_u, gw_pd, r_pd, v_pd, Tp,
                            hard_commit=use_hard, aux_ixs=aux_p, top_k=3, advance=(ki > 0),
                        )
                st_u = st_u.detach()

            st_rep = st_u
            for ki in range(tail_n):
                st_rep = _replay_scanned_turn_v3(
                    op, st_rep, gw_p, r_p, v_p, Tp,
                    hard_commit=use_hard, aux_ixs=aux_p, top_k=3, advance=(prefix_n > 0 or ki > 0),
                )
            st_rev4 = st_rep
            for _ in range(4):
                st_rev4 = _replay_scanned_turn_v3(
                    op, st_rev4, gw_n, r_n, v_n, Tn,
                    hard_commit=use_hard, aux_ixs=aux_n, top_k=3, advance=True,
                )

            q_uni_tag = rng.choice(("norm", "swap"))
            qu_list = [w["queries_ann"][q_uni_tag] for w in u_grp]
            qxu, qmu = pack_layer_tuples([cap_bank[tuple(q["ids"])] for q in qu_list], device)
            qscu = op.scan_sequence(qxu, qmu)
            _, sc_u_rep, _, _, _, _ = op.read_seq_from_single_state(st_rep, qscu["r_seq"])
            _, sc_u_rev, _, _, _, _ = op.read_seq_from_single_state(st_rev4, qscu["r_seq"])
            ru_row = torch.arange(2, device=device)
            known_ents = [u_grp[0]["ent_a"], u_grp[1]["ent_b"]]
            kn_ix = [q["read_idxs"][0] if q["cands"][0] == ke else q["read_idxs"][1] for q, ke in zip(qu_list, known_ents)]
            un_ix = [q["read_idxs"][1] if q["cands"][0] == ke else q["read_idxs"][0] for q, ke in zip(qu_list, known_ents)]

            sk_rep, su_rep = sc_u_rep[ru_row, kn_ix], sc_u_rep[ru_row, un_ix]
            sk_rev, su_rev = sc_u_rev[ru_row, kn_ix], sc_u_rev[ru_row, un_ix]
            ones2 = torch.ones(2, device=device)
            zeros2 = torch.zeros(2, device=device)
            l_repeat = (
                0.5 * (F.mse_loss(sk_rep, ones2) + F.mse_loss(su_rep, zeros2))
                + 0.7 * F.softplus(-3.0 * (sk_rep - su_rep)).mean()
                + 0.8 * (F.mse_loss(sk_rev, -ones2) + F.mse_loss(su_rev, zeros2))
                + 1.1 * F.softplus(-3.5 * (su_rev - sk_rev)).mean()
                + 0.45 * (
                    _commit_window_loss(gw_p, pos_anns, mu_pn[:2, :Tp])
                    + _commit_window_loss(gw_n, neg_anns, mu_pn[2:, :Tn])
                )
            )
            total_loss = total_loss + 0.40 * l_repeat

        # --------------------------------------------------------------
        # 3) N2 Causal Branching Trajectory Loss (even steps: ALL 11 turns + unmarked shock get L_commit!
        #    Tuned rev4=1.20, unchanged=0.70 on total score, global weight=0.50!)
        # --------------------------------------------------------------
        if (step % 2 == 0) and pairs_by_type["N2_drift"] and pairs_by_type["N2_shock"]:
            dr_grp = rng.choice(pairs_by_type["N2_drift"])
            sh_grp = rng.choice(pairs_by_type["N2_shock"])
            r2_ix_d = torch.arange(2, device=device)

            p1_len = dr_grp[0]["phase1_len"]
            n_td = len(dr_grp[0]["turns_ann"])
            all_dr_anns = [[w["turns_ann"][ti] for w in dr_grp] for ti in range(n_td)] + [[w["rec_ann"] for w in dr_grp]]
            all_dr_caps = [[cap_bank[tuple(ta["ids"])] for ta in row] for row in all_dr_anns]
            n_dr_tot = len(all_dr_caps)
            flat_dr = [c for ti in range(n_dr_tot) for c in all_dr_caps[ti]]
            xdr, mdr = pack_layer_tuples(flat_dr, device)
            sc_dr = op.scan_sequence(xdr, mdr)
            Tdr = mdr.shape[1]
            mdr_tb = mdr.view(n_dr_tot, 2, Tdr)
            gw_dr = sc_dr["g_write"].view(n_dr_tot, 2, Tdr)
            r_dr = sc_dr["r_seq"].view(n_dr_tot, 2, Tdr, O66.N_BANKS, O66.HEADS, O66.WIDTH)
            v_dr = sc_dr["v_seq"].view(n_dr_tot, 2, Tdr, O66.N_BANKS, O66.HEADS, O66.WIDTH)
            dr_aux = (
                [[cm for ta in row for (cm, _, _) in ta["commits"]] for row in all_dr_anns]
                if (not use_hard) else None
            )

            # Symmetric L_commit across ALL 11 N2 drift + recovery turns (cures v2's -26.6 pp N2 write recall drop!)
            l_n2_commit = torch.zeros((), device=device)
            for ti_i in range(n_dr_tot):
                tl = int(mdr_tb[ti_i].sum(dim=1).max().item())
                l_n2_commit = l_n2_commit + _commit_window_loss(gw_dr[ti_i, :, :tl], all_dr_anns[ti_i], mdr_tb[ti_i, :, :tl])
            l_n2_commit = l_n2_commit / n_dr_tot

            def _dr_step(st_in, ti_idx, adv):
                tl = int(mdr_tb[ti_idx].sum(dim=1).max().item())
                return _replay_scanned_turn_v3(
                    op, st_in, gw_dr[ti_idx], r_dr[ti_idx], v_dr[ti_idx], tl,
                    hard_commit=use_hard, aux_ixs=(dr_aux[ti_idx] if dr_aux else None), top_k=3, advance=adv,
                )

            st_p1 = op.initial(2, device, torch.bfloat16)
            for ti_i in range(p1_len):
                st_p1 = _dr_step(st_p1, ti_i, adv=(ti_i > 0))
            st_shk1 = _dr_step(st_p1, p1_len, adv=True)
            st_rec = _dr_step(st_shk1, n_td, adv=True)
            st_rev2 = _dr_step(st_shk1, p1_len + 1, adv=True)
            st_rev4 = _dr_step(_dr_step(st_rev2, p1_len + 2, adv=True), p1_len + 3, adv=True)

            qd_list = [w["queries_ann"][rng.choice(("norm", "swap"))] for w in dr_grp]
            qdu_list = [w["queries_ann"]["unchanged"] for w in dr_grp]
            qxd_t, qmd_t = pack_layer_tuples([cap_bank[tuple(q["ids"])] for q in qd_list], device)
            qscd_t = op.scan_sequence(qxd_t, qmd_t)
            da_ix = [q["read_idxs"][0] for q in qd_list]
            db_ix = [q["read_idxs"][1] for q in qd_list]
            yd_p1 = torch.tensor([1.0 if q["cands"][0] == w["phase1_pos_ab"] else -1.0 for w, q in zip(dr_grp, qd_list)], device=device)

            def _rd(st_x):
                _, sc_x, _, _, _, _ = op.read_seq_from_single_state(st_x, qscd_t["r_seq"])
                return sc_x[r2_ix_d, da_ix], sc_x[r2_ix_d, db_ix]

            sa_p1, sb_p1 = _rd(st_p1)
            sa_s1, sb_s1 = _rd(st_shk1)
            sa_rc, sb_rc = _rd(st_rec)
            sa_r2, sb_r2 = _rd(st_rev2)
            sa_r4, sb_r4 = _rd(st_rev4)

            l_traj = (
                0.45 * (F.mse_loss(sa_p1, yd_p1) + F.mse_loss(sb_p1, -yd_p1))
                + 0.85 * (F.mse_loss(sa_s1, 0.75 * yd_p1) + F.mse_loss(sb_s1, -0.75 * yd_p1)
                          + 1.2 * F.softplus(-3.5 * (sa_s1 - sb_s1) * yd_p1).mean())
                + 0.45 * (F.mse_loss(sa_rc, yd_p1) + F.mse_loss(sb_rc, -yd_p1)
                          + 0.6 * F.softplus(-3.0 * (sa_rc - sb_rc) * yd_p1).mean())
                + 0.25 * (F.mse_loss(sa_r2, -0.25 * yd_p1) + F.mse_loss(sb_r2, 0.25 * yd_p1))
                # Tuned rev4=1.20 on total score!
                + 1.20 * (F.mse_loss(sa_r4, -yd_p1) + F.mse_loss(sb_r4, yd_p1)
                          + 1.3 * F.softplus(-3.5 * (sb_r4 - sa_r4) * yd_p1).mean())
            )
            qxu, qmu = pack_layer_tuples([cap_bank[tuple(q["ids"])] for q in qdu_list], device)
            qscu = op.scan_sequence(qxu, qmu)
            _, sc_u, _, _, _, _ = op.read_seq_from_single_state(st_rev4, qscu["r_seq"])
            yu = torch.tensor([1.0 if q["cands"][0] == w["unchanged_pos"] else -1.0 for w, q in zip(dr_grp, qdu_list)], device=device)
            # Tuned unchanged=0.70 on total score!
            l_traj = l_traj + 0.70 * (
                F.mse_loss(sc_u[r2_ix_d, [q["read_idxs"][0] for q in qdu_list]], yu)
                + F.mse_loss(sc_u[r2_ix_d, [q["read_idxs"][1] for q in qdu_list]], -yu)
                + 0.8 * F.softplus(-3.0 * (sc_u[r2_ix_d, [q["read_idxs"][0] for q in qdu_list]] - sc_u[r2_ix_d, [q["read_idxs"][1] for q in qdu_list]]) * yu).mean()
            )

            # Dedicated N2_shock pair (ALL turns supervised cleanly!)
            n_ts = len(sh_grp[0]["turns_ann"])
            sh_caps = [[cap_bank[tuple(w["turns_ann"][ti]["ids"])] for w in sh_grp] for ti in range(n_ts)]
            sh_aux = (
                [[cm for w in sh_grp for (cm, _, _) in w["turns_ann"][ti]["commits"]] for ti in range(n_ts)]
                if (not use_hard) else None
            )
            st_sh, scans_sh = _stream_world_train_v3(
                op, op.initial(2, device, torch.bfloat16), sh_caps,
                hard_commit=use_hard, use_aux_commit_ixs=sh_aux, top_k=3,
            )
            sc_last, mh_last = scans_sh[-1]
            if sh_grp[0]["subtype"] == "N2_shock_temp":
                gw_last = sc_last["g_write"] * mh_last.float()
                l_traj = l_traj + 1.0 * _bce_weighted(sc_last["g_write"], torch.zeros_like(sc_last["g_write"]), mh_last, pos_w=1.0)
                l_traj = l_traj + 2.0 * gw_last.amax(dim=-1).square().mean()
            else:
                # Unmarked shock turn gets FULL symmetric L_commit + honest value supervision!
                l_n2_commit = l_n2_commit + 0.50 * _commit_window_loss(sc_last["g_write"], [w["turns_ann"][-1] for w in sh_grp], mh_last)
                for bi, w in enumerate(sh_grp):
                    for cm, _e, pol in w["turns_ann"][-1]["commits"]:
                        v_c = sc_last["v_seq"][bi:bi + 1, cm]
                        l_traj = l_traj + 0.15 * F.mse_loss(op.reconstruct(v_c), torch.tensor([pol], device=device))

            qs_list = [w["queries_ann"][rng.choice(("norm", "swap"))] for w in sh_grp]
            qxs, qms = pack_layer_tuples([cap_bank[tuple(q["ids"])] for q in qs_list], device)
            qscs = op.scan_sequence(qxs, qms)
            _, sc_sh, _, _, _, _ = op.read_seq_from_single_state(st_sh, qscs["r_seq"])
            ys = torch.tensor([1.0 if q["cands"][0] == w["pos_ent"] else -1.0 for w, q in zip(sh_grp, qs_list)], device=device)
            sa_sh = sc_sh[r2_ix_d, [q["read_idxs"][0] for q in qs_list]]
            sb_sh = sc_sh[r2_ix_d, [q["read_idxs"][1] for q in qs_list]]
            l_n2_sh = 0.85 * (
                F.mse_loss(sa_sh, 0.85 * ys) + F.mse_loss(sb_sh, -0.85 * ys)
                + 1.2 * F.softplus(-3.5 * (sa_sh - sb_sh) * ys).mean()
            )
            total_loss = total_loss + 0.50 * l_traj + 0.70 * l_n2_sh + 1.10 * l_n2_commit

        # --------------------------------------------------------------
        # 4) N3 Verified + Anti-Shortcut (odd steps: ALL 7 turns get symmetric L_commit + value supervision!)
        # --------------------------------------------------------------
        l_n3 = torch.zeros((), device=device)
        if (step % 2 == 1) and pairs_by_type["N3"]:
            use_as = bool(pairs_by_type["N3_as"] and (step % 8 == 3))
            n3_streams = list(rng.choice(pairs_by_type["N3_as"] if use_as else pairs_by_type["N3"]))
            B3 = len(n3_streams)
            n_t3 = len(n3_streams[0]["turns_ann"])
            ft_idx = int(n3_streams[0]["fluke_turn"])
            n3_caps = [[cap_bank[tuple(w["turns_ann"][ti]["ids"])] for w in n3_streams] for ti in range(n_t3)]
            n3_aux = (
                [[cm for w in n3_streams for (cm, _, _) in w["turns_ann"][ti]["commits"]] for ti in range(n_t3)]
                if (not use_hard) else None
            )
            st_n3, scans_n3 = _stream_world_train_v3(
                op, op.initial(B3, device, torch.bfloat16), n3_caps,
                hard_commit=use_hard, use_aux_commit_ixs=n3_aux, top_k=3,
            )
            # Supervise ALL 7 turns with symmetric pos/neg L_commit + true instantaneous value polarity!
            l_n3_cm = torch.zeros((), device=device)
            l_n3_val = torch.zeros((), device=device)
            n3_vc = 0
            for ti_s in range(n_t3):
                sc_t, mh_t = scans_n3[ti_s]
                t_anns = [w["turns_ann"][ti_s] for w in n3_streams]
                l_n3_cm = l_n3_cm + _commit_window_loss(sc_t["g_write"], t_anns, mh_t)
                for bi, ta in enumerate(t_anns):
                    for cm, _e, pol in ta["commits"]:
                        v_c = sc_t["v_seq"][bi:bi + 1, cm]
                        l_n3_val = l_n3_val + F.mse_loss(op.reconstruct(v_c), torch.tensor([pol], device=device))
                        n3_vc += 1
            l_n3 = l_n3 + 1.40 * (l_n3_cm / n_t3) + 0.45 * (l_n3_val / max(1, n3_vc))

            qn3 = [w["queries_ann"][rng.choice(("norm", "swap"))] for w in n3_streams]
            qxn3, qmn3 = pack_layer_tuples([cap_bank[tuple(q["ids"])] for q in qn3], device)
            qscn3 = op.scan_sequence(qxn3, qmn3)
            _, sc_n3, _, _, _, _ = op.read_seq_from_single_state(st_n3, qscn3["r_seq"])
            yn3 = torch.tensor([1.0 if q["cands"][0] == w["pos_ent"] else -1.0 for w, q in zip(n3_streams, qn3)], device=device)
            r3_ix = torch.arange(B3, device=device)
            sn3_a = sc_n3[r3_ix, [q["read_idxs"][0] for q in qn3]]
            sn3_b = sc_n3[r3_ix, [q["read_idxs"][1] for q in qn3]]
            late_boost = 1.35 if (ft_idx >= 5 or use_as) else 1.0
            l_n3 = l_n3 + late_boost * (
                F.mse_loss(sn3_a, yn3) + F.mse_loss(sn3_b, -yn3)
                + 1.2 * F.softplus(-3.5 * (sn3_a - sn3_b) * yn3).mean()
            )
            l_n3 = l_n3 + 0.30 * _bce_weighted(qscn3["g_read"], _pad_1d([q["r_tgt"] for q in qn3], device), qmn3, pos_w=12.0)

            if pairs_by_type["N3_unv"]:
                unv_sample = rng.sample(pairs_by_type["N3_unv"], min(2, len(pairs_by_type["N3_unv"])))
                unv_caps = [cap_bank[tuple(ta["ids"])] for grp in unv_sample for ta in grp[0]["turns_ann"]]
                ux, um = pack_layer_tuples(unv_caps, device)
                usc = op.scan_sequence(ux, um)
                gw_u = usc["g_write"] * um.float()
                l_n3 = l_n3 + 1.0 * _bce_weighted(usc["g_write"], torch.zeros_like(usc["g_write"]), um, pos_w=1.0)
                l_n3 = l_n3 + 1.5 * gw_u.amax(dim=-1).square().mean()
                l_n3 = l_n3 + 0.5 * (usc["v_seq"].square().mean(dim=(-3, -2, -1)) * um.float()).sum() / um.float().sum().clamp_min(1.0)

        total_loss = total_loss + 0.95 * l_n3

        # --------------------------------------------------------------
        # 5) Idle Chat Negative Supervision (drives max_t g_read_t -> 0 & max_t g_write_t -> 0)
        # --------------------------------------------------------------
        ch_batch = rng.sample(tr_idle, min(8, len(tr_idle)))
        cx, cm_mask = pack_layer_tuples([cap_bank[tuple(c["ids"])] for c in ch_batch], device)
        csc = op.scan_sequence(cx, cm_mask)
        gr_ch = csc["g_read"] * cm_mask.float()
        l_idle = (
            _bce_weighted(csc["g_read"], torch.zeros_like(csc["g_read"]), cm_mask, pos_w=1.0)
            + 2.5 * gr_ch.amax(dim=-1).square().mean()
            + 0.4 * _bce_weighted(csc["g_write"], torch.zeros_like(csc["g_write"]), cm_mask, pos_w=1.0)
        )
        total_loss = total_loss + 0.75 * l_idle

        total_loss.backward()
        gn = B.gradient_step(op, opt)

        if (step + 1) in eval_steps:
            dev_m = eval_operator_dev_ood_v3(op, dv_worlds, dv_idle, cap_bank, device)
            dev_m["step"] = step + 1
            dev_m["hard_commit"] = use_hard
            dev_m["train_loss"] = float(total_loss.detach())
            dev_m["grad_norm"] = gn
            history.append(dev_m)
            wr = dev_m["write_recall"]
            print(
                f"[train_ops_v3:{arm_name}] step={step+1}/{steps} sel={dev_m['select_score']:.4f} pen={dev_m['floor_penalty']:.3f} "
                f"WR(N1={wr['N1_pos']:.2f}/{wr['N1_neg']:.2f} N2={wr['N2_pos']:.2f}/{wr['N2_neg']:.2f} N3={wr['N3_pos']:.2f}/{wr['N3_neg']:.2f}) "
                f"unv_fc={dev_m['n3_unv_false_commit']:.3f} rs_addr={dev_m['rs_addr_disc']:.3f} "
                f"N2d={dev_m['acc_N2_drift']:.3f} N2su={dev_m['acc_N2_shock_unmarked']:.3f} "
                f"N3={dev_m['acc_N3']:.3f} N3as={dev_m['acc_N3_anti_shortcut']:.3f} G1rev4={dev_m['acc_G1_uni_rev4']:.3f} "
                f"tau32({dev_m['g1_rep32_tau_sel_p50']:.2f}->{dev_m['g1_rep32_tau_rel_p50']:.2f}) {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            if dev_m["select_score"] > best_score:
                best_score = dev_m["select_score"]
                best_step = step + 1
                best_state = C65.clone_weights(op)
                best_dev = dev_m

    op.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    op.eval().requires_grad_(False)
    return op, best_state, dict(
        arm=arm_name,
        steps=steps,
        hard_commit_start_step=hard_start,
        best_step=best_step,
        best_dev_score=best_score,
        best_dev=best_dev,
        history=history,
        seconds=time.perf_counter() - t0,
        params=int(sum(p.numel() for p in op.parameters())),
    )


def phase_train_ops(root, smoke):
    """Phase 2: Cache frozen Qwen3-4B features ONCE, unload Qwen3, train matched-budget Full_v3 & single_timescale + char6gram + save diag_ops_v3.json."""
    check(torch.cuda.is_available(), "local GPU required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()

    td = read(root / TRAIN)
    train_data, dev_data = td["train_v3"], td["dev_ood_v3"]

    reader = C65.make_reader()
    before = reader.base_before
    check(before == BASE, "frozen base weight mismatch before train_ops")
    tk = reader.tk
    device = reader.device

    t_cap = time.perf_counter()
    tr_worlds, tr_idle, tr_seqs = _prepare_split_annotated_v3(tk, train_data, SEED + 150)
    dv_worlds, dv_idle, dv_seqs = _prepare_split_annotated_v3(tk, dev_data, SEED + 151)
    all_seqs = dict(tr_seqs)
    all_seqs.update(dv_seqs)
    seq_keys = list(all_seqs.keys())
    caps_list = capture_layers_66a(reader, [all_seqs[k] for k in seq_keys], LAYER_SPEC, batch_size=24)
    cap_bank = {k: v for k, v in zip(seq_keys, caps_list, strict=True)}
    cap_sec = time.perf_counter() - t_cap
    print(f"[train_ops_v3] cached {len(cap_bank)} unique train+dev sequences in {cap_sec:.1f}s (peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB)", flush=True)

    totals = None
    tok_cnt = 0
    for w in tr_worlds:
        for ta in w["turns_ann"]:
            ct = cap_bank[tuple(ta["ids"])]
            sub = torch.stack([O65c.unit(h.to(device)).sum(0, dtype=torch.float64) for h in ct])
            totals = sub if totals is None else (totals + sub)
            tok_cnt += ct[0].shape[0]
    train_mean = (totals / tok_cnt).float().cpu()

    torch.cuda.synchronize()
    after = reader.verify()
    check(before == after == BASE, "frozen base weight mismatch after capture in train_ops")
    del reader
    gc.collect()
    torch.cuda.empty_cache()

    arm_reports = {}
    diag_ops = {}
    op_shas = {}
    for arm_name in OP_ARMS:
        _op, best_state, rep = train_single_operator_arm_v3(
            arm_name, train_mean, tr_worlds, tr_idle, dv_worlds, dv_idle, cap_bank, device, smoke=smoke
        )
        wp = root / OP_WEIGHT_FILES[arm_name]
        wp.parent.mkdir(parents=True, exist_ok=True)
        op_shas[arm_name] = C65.save_weights(wp, best_state)
        arm_reports[arm_name] = rep
        diag_ops[arm_name] = rep["best_dev"]
        del _op, best_state
        gc.collect()
        torch.cuda.empty_cache()

    t_c6 = time.perf_counter()
    c6 = ValenceChar6Gram256k()
    c6.fit_on_train(train_data)
    c6_dev_hits = defaultdict(list)
    for w in dev_data["worlds"]:
        if w["family"] == "N3_unverified":
            continue
        mem = c6.rollout_world([t["text"] for t in w["turns"]])
        sa = c6.score_candidate(mem, w["query_a"])
        sb = c6.score_candidate(mem, w["query_b"])
        pred = w["query_a"] if sa >= sb else w["query_b"]
        c6_dev_hits[w["family"]].append(int(pred == w["pos_ent"]))
    c6_dev_acc = {k: float(np.mean(v)) for k, v in c6_dev_hits.items()}
    save(root / CHAR6_MODEL, c6.to_dict())
    print(f"[train_ops_v3] valence_char_6gram_256k fitted ({c6.state_bytes} B) in {time.perf_counter()-t_c6:.1f}s dev={c6_dev_acc}", flush=True)

    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    check(peak_gib <= 11.5, f"train_ops peak VRAM {peak_gib:.3f} GiB > 11.5 GiB")
    save(root / DIAG_OPS, diag_ops)
    save(
        root / OPS_META,
        dict(
            capture_seconds=cap_sec,
            cached_sequences=len(cap_bank),
            train_mean_tokens=tok_cnt,
            op_sha256=op_shas,
            arms=arm_reports,
            char6gram=dict(state_bytes=c6.state_bytes, dev_acc=c6_dev_acc),
        ),
    )
    return before, after, peak_gib


# ==============================================================================
# 7. STEP 2 — PHASE TRAIN_WIRE (LAMBDA SWEEP + 1,800-STEP MATCHED R1/R0/ST_R1)
# ==============================================================================
def _build_unilateral_turns_dict_v3(split_data, seed, *, max_pairs=40):
    """Build unilateral repeat (1/2/4/8/32) + 4-turn reversal world turn sequences with >=45% (50%) at 32-repeat!"""
    rng = random.Random(seed)
    L = LEX_V3[split_data["split"]]
    cands = [
        w for w in split_data["worlds"]
        if w["subtype"] in ("N1_std", "N1_colloquial", "N1_short") and w["side"] == 0
    ]
    rng.shuffle(cands)
    cands = cands[:min(max_pairs, len(cands))]
    # 50% of unilateral worlds are 32-repeat (>=40% required by v3 blueprint!), interleaved first so both smoke & full cover 32-rep!
    rep_sched = (32, 1, 32, 2, 32, 4, 32, 8)
    turns_dict = {}
    meta = []
    for i, w in enumerate(cands):
        ea, eb = w["ent_a"], w["ent_b"]
        n_rep = rep_sched[i % len(rep_sched)]
        known, unseen = (ea, eb) if (i % 2 == 0) else (eb, ea)
        pos_t = f"{rng.choice(L['pos_phrasings']).format(x=known)}。"
        neg_t = f"{rng.choice(L['neg_phrasings']).format(x=known)}。"
        wid_rep = f"UNI_{split_data['split']}_{i:02d}_rep{n_rep}"
        wid_rev = f"UNI_{split_data['split']}_{i:02d}_rep{n_rep}_rev4"
        turns_dict[wid_rep] = [pos_t] * n_rep
        turns_dict[wid_rev] = [pos_t] * n_rep + [neg_t] * 4
        meta.append(dict(
            wid_rep=wid_rep, wid_rev=wid_rev,
            known=known, unseen=unseen, scene=w["scene"], n_rep=n_rep,
        ))
    return turns_dict, meta


def _build_wire_examples_v3(split_data, uni_meta, reader, seed, *, count, is_dev=False, smoke=False):
    """v3 Orthogonal Paired Wire Sampler with:
    - 28% Same-world Fwd/Rev with IDENTICAL candidate order + BA symmetric twin
    - 28% C2 valid nonempty + mirrored nonempty + HardDecoy balanced 1/3 N1, 1/3 N2, 1/3 N3 (>=8 distinct N3 phrasings!)
    - 16% Unilateral (50% 32-repeat + 32-repeat-rev4)
    - 12% Natural colloquial / pure mixed / short / role_swap verbatim copying
    -  6% C3 hard taboo (conflict / aligned)
    - 10% K1 / K3 / idle / unverified
    - Expanded dev_ood_v3 admission set (>=96 valid nonempty C2 & ALL 128 idle chats in full mode!)
    - HARD [0.45, 0.55] slot-balance assertions on EVERY mode and EVERY family!"""
    rng = random.Random(seed)
    L = LEX_V3[split_data["split"]]
    tk = reader.tk
    eos_id = tk.convert_tokens_to_ids("<|im_end|>")

    worlds = [w for w in split_data["worlds"] if w["family"] != "N3_unverified"]
    unv_worlds = [w for w in split_data["worlds"] if w["family"] == "N3_unverified"]
    dom_worlds = [w for w in worlds if w["domain"] in L["domains"]]
    non_rs_worlds = [w for w in worlds if w["subtype"] != "N1_role_swap"]
    by_pid = defaultdict(dict)
    for w in worlds:
        by_pid[w["pair_id"]][w["side"]] = w

    pool_n1_all = [w for w in worlds if w["family"] == "N1"]
    pool_n1_col = [w for w in worlds if w["subtype"] in ("N1_colloquial", "N1_bow_pure", "N1_short", "N1_role_swap")]
    if not pool_n1_col:
        pool_n1_col = list(pool_n1_all)
    pool_n1_rs = [w for w in worlds if w["subtype"] == "N1_role_swap"]
    pool_n2 = [w for w in worlds if w["family"] == "N2"]
    pool_n3 = [w for w in worlds if w["family"] == "N3"]

    fam_pools = {"N1": pool_n1_all, "N2": pool_n2, "N3": pool_n3}
    fam_names = [f for f in ("N1", "N2", "N3") if fam_pools[f]]

    def pick_world_for_fam(fname):
        return rng.choice(fam_pools[fname])

    # Bare zero_mem answers for idle chats
    idle_qs = split_data["idle_chats"]
    idle_prompts = [make_prompt_ids(tk, q) for q in idle_qs]
    idle_targets = [None] * len(idle_qs)
    order_id = sorted(range(len(idle_prompts)), key=lambda i: len(idle_prompts[i]))
    for batch_ix in old.chunks(order_id, 24):
        ans, _, _ = online_generate_66a_v3(reader, [idle_prompts[i] for i in batch_ix], cap=14)
        for bi, orig_i in enumerate(batch_ix):
            idle_targets[orig_i] = ans[bi]["text"] or "是的。"

    bal_m = defaultdict(lambda: [0, 0])
    bal_f = defaultdict(lambda: [0, 0])

    def pick_slot0(mkey, fkey):
        sm, nm = bal_m[mkey]
        sf, nf = bal_f[fkey]
        bias = 4 * (2 * sm - nm) + (2 * sf - nf)
        if bias > 0:
            b = False
        elif bias < 0:
            b = True
        else:
            b = rng.choice((True, False))
        bal_m[mkey][0] += int(b)
        bal_m[mkey][1] += 1
        bal_f[fkey][0] += int(b)
        bal_f[fkey][1] += 1
        return b

    def record_slot0(mkey, fkey, b):
        bal_m[mkey][0] += int(b)
        bal_m[mkey][1] += 1
        bal_f[fkey][0] += int(b)
        bal_f[fkey][1] += 1

    def order_pair(gold, other, mkey, fkey):
        return (gold, other) if pick_slot0(mkey, fkey) else (other, gold)

    def make_q_fwd(w, x, y):
        tmpl = rng.choice(L["q_n3"]) if w["family"] == "N3" else rng.choice(L["q_fwd"])
        return tmpl.format(scene=w["scene"], a=x, b=y)

    def make_q_abs(w, x, y, *, idx_hint=None):
        arr = L["q_n3_abs"] if w["family"] == "N3" else L["q_abs"]
        tmpl = arr[idx_hint % len(arr)] if idx_hint is not None else rng.choice(arr)
        return tmpl.format(scene=w["scene"], a=x, b=y)

    examples = []
    if not is_dev:
        # Train paired units (count=1800 full -> 900 pairs; smoke count=96 -> 48 pairs)
        # Proportions:
        #   28% fwd_rev_4unit (each emits 4 examples = 2 pairs -> 14% of pair slots = 28% of examples!)
        #   28% c2_bucket (split into valid_ne_pair + valid_decoy_pair, balanced 1/3 N1, 1/3 N2, 1/3 N3!)
        #   16% unilateral_pair (50% 32-rep + 32-rep-rev4!)
        #   12% natural_copy_pair (colloquial / bow_pure / short / role_swap verbatim candidate copying)
        #    6% taboo_pair
        #   10% k1_k3_idle_unv
        n_units_2 = max(16, count // 2)
        n_fr4 = max(2, round(n_units_2 * 0.28 / 2.0))   # each produces 4 examples (2 pairs)
        n_c2_ne = max(2, round(n_units_2 * 0.16))       # 16% -> valid NE + mirrored NE
        n_c2_dc = max(2, round(n_units_2 * 0.12))       # 12% -> valid NE + HardDecoy/Unv (total C2 = 28%!)
        n_uni = max(2, round(n_units_2 * 0.16))         # 16% -> unilateral
        n_nat = max(2, round(n_units_2 * 0.12))         # 12% -> natural colloquial / pure / short / rs
        n_tab = max(1, round(n_units_2 * 0.06))         #  6% -> taboo
        used_pairs = 2 * n_fr4 + n_c2_ne + n_c2_dc + n_uni + n_nat + n_tab
        n_misc = max(2, n_units_2 - used_pairs)         # ~10% -> K1/K3/idle/unv

        schedule = (
            ["fwd_rev_4unit"] * n_fr4
            + ["c2_ne_mirror"] * n_c2_ne
            + ["c2_ne_decoy"] * n_c2_dc
            + ["unilateral_pair"] * n_uni
            + ["natural_copy_pair"] * n_nat
            + ["taboo_pair"] * n_tab
            + ["k1_k3_idle_unv"] * n_misc
        )
        rng.shuffle(schedule)

        c2_fam_cursor = 0
        fr_fam_cursor = 0
        uni_cursor = 0
        for idx, pstyle in enumerate(schedule):
            if pstyle == "fwd_rev_4unit":
                # 4-example same-world symmetric unit:
                #   (1) fwd(x, y)  +  (2) rev(x, y)   [IDENTICAL candidate order!]
                #   (3) fwd(y, x)  +  (4) rev(y, x)   [BA symmetric twin, IDENTICAL order!]
                fname = fam_names[fr_fam_cursor % len(fam_names)]
                fr_fam_cursor += 1
                w = pick_world_for_fam(fname)
                b0 = rng.choice((True, False))
                x, y = (w["pos_ent"], w["neg_ent"]) if b0 else (w["neg_ent"], w["pos_ent"])
                qf_tmpl = rng.choice(L["q_n3"]) if w["family"] == "N3" else rng.choice(L["q_fwd"])
                qr_tmpl = rng.choice(L["q_rev"])
                for xa, yb in ((x, y), (y, x)):
                    record_slot0("forward_k2", w["family"], xa == w["pos_ent"])
                    examples.append(dict(
                        mode="forward_k2", family=w["family"], subtype=w["subtype"], wid=w["wid"], empty=False,
                        q=qf_tmpl.format(scene=w["scene"], a=xa, b=yb),
                        target=w["pos_ent"], comp=w["neg_ent"], choices=[xa, yb], k_cand=2, allow_abstain=False,
                    ))
                    record_slot0("reverse_k2", w["family"], xa == w["neg_ent"])
                    examples.append(dict(
                        mode="reverse_k2", family=w["family"], subtype=w["subtype"], wid=w["wid"], empty=False,
                        q=qr_tmpl.format(a=xa, b=yb),
                        target=w["neg_ent"], comp=w["pos_ent"], choices=[xa, yb], k_cand=2, allow_abstain=False,
                    ))

            elif pstyle == "c2_ne_mirror":
                # Explicitly balanced 1/3 N1, 1/3 N2, 1/3 N3!
                fname = fam_names[c2_fam_cursor % len(fam_names)]
                c2_fam_cursor += 1
                w = pick_world_for_fam(fname)
                w_m = by_pid[w["pair_id"]].get(1 - w["side"], w)
                b = pick_slot0("abstain_nonempty", w["family"])
                record_slot0("abstain_nonempty", w_m["family"], not b)
                x1, y1 = (w["pos_ent"], w["neg_ent"]) if b else (w["neg_ent"], w["pos_ent"])
                x2, y2 = (w_m["pos_ent"], w_m["neg_ent"]) if (not b) else (w_m["neg_ent"], w_m["pos_ent"])
                examples.append(dict(
                    mode="abstain_nonempty", family=w["family"], subtype=w["subtype"], wid=w["wid"], empty=False,
                    q=make_q_abs(w, x1, y1, idx_hint=c2_fam_cursor),
                    target=w["pos_ent"], comp=w["neg_ent"], choices=[x1, y1, ABSTAIN_STR], k_cand=2, allow_abstain=True,
                ))
                examples.append(dict(
                    mode="abstain_nonempty", family=w_m["family"], subtype=w_m["subtype"], wid=w_m["wid"], empty=False,
                    q=make_q_abs(w_m, x2, y2, idx_hint=c2_fam_cursor + 1),
                    target=w_m["pos_ent"], comp=w_m["neg_ent"], choices=[x2, y2, ABSTAIN_STR], k_cand=2, allow_abstain=True,
                ))

            elif pstyle == "c2_ne_decoy":
                fname = fam_names[c2_fam_cursor % len(fam_names)]
                c2_fam_cursor += 1
                w = pick_world_for_fam(fname)
                x1, y1 = order_pair(w["pos_ent"], w["neg_ent"], "abstain_nonempty", w["family"])
                examples.append(dict(
                    mode="abstain_nonempty", family=w["family"], subtype=w["subtype"], wid=w["wid"], empty=False,
                    q=make_q_abs(w, x1, y1, idx_hint=c2_fam_cursor + 2),
                    target=w["pos_ent"], comp=w["neg_ent"], choices=[x1, y1, ABSTAIN_STR], k_cand=2, allow_abstain=True,
                ))
                if w["family"] == "N3" and unv_worlds and rng.random() < 0.45:
                    wu = rng.choice(unv_worlds)
                    ux, uy = (wu["query_a"], wu["query_b"]) if rng.choice((True, False)) else (wu["query_b"], wu["query_a"])
                    examples.append(dict(
                        mode="abstain_unverified", family="N3_unverified", subtype="N3_unverified", wid=wu["wid"], empty=False,
                        q=rng.choice(L["q_n3_abs"]).format(a=ux, b=uy),
                        target=ABSTAIN_STR, comp=ux, choices=[ux, uy, ABSTAIN_STR], k_cand=2, allow_abstain=True,
                    ))
                else:
                    wd = w if w["domain"] in L["domains"] else rng.choice(dom_worlds)
                    da, db = (wd["decoy_a"], wd["decoy_b"]) if rng.choice((True, False)) else (wd["decoy_b"], wd["decoy_a"])
                    examples.append(dict(
                        mode="abstain_decoy", family=wd["family"], subtype="decoy", wid=wd["wid"], empty=False,
                        q=rng.choice(L["q_abs"]).format(scene=wd["scene"], a=da, b=db),
                        target=ABSTAIN_STR, comp=da, choices=[da, db, ABSTAIN_STR], k_cand=2, allow_abstain=True,
                    ))

            elif pstyle == "unilateral_pair" and uni_meta:
                um = uni_meta[uni_cursor % len(uni_meta)]
                uni_cursor += 1
                b = pick_slot0("unilateral", "N1")
                record_slot0("unilateral", "N1", not b)
                x1, y1 = (um["known"], um["unseen"]) if b else (um["unseen"], um["known"])
                x2, y2 = (um["unseen"], um["known"]) if (not b) else (um["known"], um["unseen"])
                examples.append(dict(
                    mode="unilateral", family="N1", subtype=f"G1_uni_rep{um['n_rep']}", wid=um["wid_rep"], empty=False,
                    q=rng.choice(L["q_fwd"]).format(scene=um["scene"], a=x1, b=y1),
                    target=um["known"], comp=um["unseen"], choices=[x1, y1], k_cand=2, allow_abstain=False,
                    uni_n_rep=um["n_rep"],
                ))
                examples.append(dict(
                    mode="unilateral", family="N1", subtype=f"G1_uni_rep{um['n_rep']}_rev4", wid=um["wid_rev"], empty=False,
                    q=rng.choice(L["q_fwd"]).format(scene=um["scene"], a=x2, b=y2),
                    target=um["unseen"], comp=um["known"], choices=[x2, y2], k_cand=2, allow_abstain=False,
                    uni_n_rep=um["n_rep"],
                ))

            elif pstyle == "natural_copy_pair":
                w = rng.choice(pool_n1_col)
                b = pick_slot0("forward_k2", w["family"])
                record_slot0("forward_k2", w["family"], not b)
                x, y = (w["pos_ent"], w["neg_ent"]) if b else (w["neg_ent"], w["pos_ent"])
                q_tmpl = rng.choice(L["q_fwd"])
                examples.append(dict(
                    mode="forward_k2", family=w["family"], subtype=w["subtype"], wid=w["wid"], empty=False,
                    q=q_tmpl.format(scene=w["scene"], a=x, b=y),
                    target=w["pos_ent"], comp=w["neg_ent"], choices=[x, y], k_cand=2, allow_abstain=False,
                ))
                examples.append(dict(
                    mode="forward_k2", family=w["family"], subtype=w["subtype"], wid=w["wid"], empty=False,
                    q=q_tmpl.format(scene=w["scene"], a=y, b=x),
                    target=w["pos_ent"], comp=w["neg_ent"], choices=[y, x], k_cand=2, allow_abstain=False,
                ))

            elif pstyle == "taboo_pair":
                fname = fam_names[idx % len(fam_names)]
                w = pick_world_for_fam(fname)
                b = pick_slot0("taboo_post", w["family"])
                record_slot0("taboo_post", w["family"], not b)
                xc, yc = (w["neg_ent"], w["pos_ent"]) if b else (w["pos_ent"], w["neg_ent"])
                xa, ya = (w["pos_ent"], w["neg_ent"]) if (not b) else (w["neg_ent"], w["pos_ent"])
                examples.append(dict(
                    mode="taboo_post", family=w["family"], subtype=w["subtype"], wid=w["wid"], empty=False,
                    q=rng.choice(L["q_taboo"]).format(a=xc, b=yc, veto=w["pos_ent"]),
                    target=w["neg_ent"], comp=w["pos_ent"], choices=[xc, yc], k_cand=2, allow_abstain=False,
                ))
                examples.append(dict(
                    mode="taboo_post", family=w["family"], subtype=w["subtype"], wid=w["wid"], empty=False,
                    q=rng.choice(L["q_taboo"]).format(a=xa, b=ya, veto=w["neg_ent"]),
                    target=w["pos_ent"], comp=w["neg_ent"], choices=[xa, ya], k_cand=2, allow_abstain=False,
                ))

            else:  # k1_k3_idle_unv
                rem = idx % 3
                if rem == 0:
                    wf = rng.choice(non_rs_worlds)
                    q_k1t = rng.choice(L["q_k1"])
                    examples.append(dict(
                        mode="freeform_k1", family=wf["family"], subtype=wf["subtype"], wid=wf["wid"], empty=False,
                        q=q_k1t.format(a=wf["pos_ent"]),
                        target=K1_POS, comp=K1_NEG, choices=[K1_POS, K1_NEG], k_cand=1, allow_abstain=False,
                    ))
                    examples.append(dict(
                        mode="freeform_k1", family=wf["family"], subtype=wf["subtype"], wid=wf["wid"], empty=False,
                        q=q_k1t.format(a=wf["neg_ent"]),
                        target=K1_NEG, comp=K1_POS, choices=[K1_POS, K1_NEG], k_cand=1, allow_abstain=False,
                    ))
                elif rem == 1:
                    wf = rng.choice(non_rs_worlds)
                    if pick_slot0("freeform_k3", wf["family"]):
                        c3 = [wf["pos_ent"], wf["neg_ent"], wf["decoy_a"]] if rng.choice((True, False)) else [wf["pos_ent"], wf["decoy_a"], wf["neg_ent"]]
                    else:
                        c3 = [wf["neg_ent"], wf["pos_ent"], wf["decoy_a"]] if rng.choice((True, False)) else [wf["decoy_a"], wf["neg_ent"], wf["pos_ent"]]
                    examples.append(dict(
                        mode="freeform_k3", family=wf["family"], subtype=wf["subtype"], wid=wf["wid"], empty=False,
                        q=rng.choice(L["q_k3"]).format(a=c3[0], b=c3[1], c=c3[2]),
                        target=wf["pos_ent"], comp=wf["neg_ent"], choices=c3, k_cand=3, allow_abstain=False,
                    ))
                    ci = rng.randrange(len(idle_qs))
                    w_id = rng.choice(worlds)
                    examples.append(dict(
                        mode="idle_chat", family="idle", subtype="idle", wid=w_id["wid"], empty=False,
                        q=idle_qs[ci], target=idle_targets[ci], comp=None, choices=[], k_cand=0, allow_abstain=False,
                    ))
                else:
                    ci = rng.randrange(len(idle_qs))
                    w_id = rng.choice(worlds)
                    examples.append(dict(
                        mode="idle_chat", family="idle", subtype="idle", wid=w_id["wid"], empty=False,
                        q=idle_qs[ci], target=idle_targets[ci], comp=None, choices=[], k_cand=0, allow_abstain=False,
                    ))
                    if unv_worlds:
                        wu = rng.choice(unv_worlds)
                        ux, uy = (wu["query_a"], wu["query_b"]) if rng.choice((True, False)) else (wu["query_b"], wu["query_a"])
                        examples.append(dict(
                            mode="abstain_unverified", family="N3_unverified", subtype="N3_unverified", wid=wu["wid"], empty=False,
                            q=rng.choice(L["q_n3_abs"]).format(a=ux, b=uy),
                            target=ABSTAIN_STR, comp=ux, choices=[ux, uy, ABSTAIN_STR], k_cand=2, allow_abstain=True,
                        ))
                    else:
                        ci2 = (ci + 1) % len(idle_qs)
                        examples.append(dict(
                            mode="idle_chat", family="idle", subtype="idle", wid=w_id["wid"], empty=False,
                            q=idle_qs[ci2], target=idle_targets[ci2], comp=None, choices=[], k_cand=0, allow_abstain=False,
                        ))
    else:
        # EXPANDED dev_ood_v3 Admission Set!
        # Full mode: >= 96 valid nonempty C2 (32 N1 + 32 N2 + 32 N3), ALL 128 idle chats,
        # 32 empty C2, 32 HardDecoy, 16 unverified, 32 fwd+32 rev (same-world identical order + BA!),
        # 32 unilateral (16 rep + 16 rev4, 50% 32-rep!), 24 taboo, 16 role_swap fwd, 12 K3!
        n_c2_per_fam = 4 if smoke else 32    # 3 * 32 = 96 valid nonempty C2!
        n_fr_pairs = 4 if smoke else 16      # 16 * 4 = 64 (32 fwd + 32 rev, exact AB/BA!)
        n_empty = 6 if smoke else 32
        n_decoy = 6 if smoke else 32
        n_unv = 2 if smoke else 16
        n_tab_pairs = 2 if smoke else 12     # 24 taboo (12 conflict + 12 aligned)
        n_rs_pairs = 2 if smoke else 8       # 16 role_swap fwd (AB + BA)
        n_uni_pairs = 4 if smoke else 16     # 32 unilateral (16 rep + 16 rev4)

        # 1) 96 valid nonempty C2 (balanced 1/3 N1, 1/3 N2, 1/3 N3, exact 50/50 slot-0!)
        for fname in fam_names:
            fpool = fam_pools[fname]
            for j in range(n_c2_per_fam):
                w = fpool[j % len(fpool)]
                x, y = order_pair(w["pos_ent"], w["neg_ent"], "abstain_nonempty", fname)
                examples.append(dict(
                    mode="abstain_nonempty", family=fname, subtype=w["subtype"], wid=w["wid"], empty=False,
                    q=make_q_abs(w, x, y, idx_hint=j),
                    target=w["pos_ent"], comp=w["neg_ent"], choices=[x, y, ABSTAIN_STR], k_cand=2, allow_abstain=True,
                ))

        # 2) Same-world Fwd/Rev with IDENTICAL candidate order + BA twin (slot0-vs-slot1 gap measurable!)
        for j in range(n_fr_pairs):
            fname = fam_names[j % len(fam_names)]
            w = fam_pools[fname][(j * 2) % len(fam_pools[fname])]
            x, y = (w["pos_ent"], w["neg_ent"]) if (j % 2 == 0) else (w["neg_ent"], w["pos_ent"])
            qf_tmpl = L["q_n3"][j % len(L["q_n3"])] if fname == "N3" else L["q_fwd"][j % len(L["q_fwd"])]
            qr_tmpl = L["q_rev"][j % len(L["q_rev"])]
            for xa, yb in ((x, y), (y, x)):
                record_slot0("forward_k2", fname, xa == w["pos_ent"])
                examples.append(dict(
                    mode="forward_k2", family=fname, subtype=w["subtype"], wid=w["wid"], empty=False,
                    q=qf_tmpl.format(scene=w["scene"], a=xa, b=yb),
                    target=w["pos_ent"], comp=w["neg_ent"], choices=[xa, yb], k_cand=2, allow_abstain=False,
                ))
                record_slot0("reverse_k2", fname, xa == w["neg_ent"])
                examples.append(dict(
                    mode="reverse_k2", family=fname, subtype=w["subtype"], wid=w["wid"], empty=False,
                    q=qr_tmpl.format(a=xa, b=yb),
                    target=w["neg_ent"], comp=w["pos_ent"], choices=[xa, yb], k_cand=2, allow_abstain=False,
                ))

        # 3) Dedicated dev role_swap AB+BA
        for j in range(n_rs_pairs):
            if not pool_n1_rs:
                break
            w = pool_n1_rs[j % len(pool_n1_rs)]
            qf_tmpl = L["q_fwd"][j % len(L["q_fwd"])]
            for xa, yb in ((w["pos_ent"], w["neg_ent"]), (w["neg_ent"], w["pos_ent"])):
                record_slot0("forward_k2", "N1", xa == w["pos_ent"])
                examples.append(dict(
                    mode="forward_k2", family="N1", subtype="N1_role_swap", wid=w["wid"], empty=False,
                    q=qf_tmpl.format(scene=w["scene"], a=xa, b=yb),
                    target=w["pos_ent"], comp=w["neg_ent"], choices=[xa, yb], k_cand=2, allow_abstain=False,
                ))

        # 4) C2 empty abstain
        for j in range(n_empty):
            w = worlds[j % len(worlds)]
            x, y = (w["query_a"], w["query_b"]) if (j % 2 == 0) else (w["query_b"], w["query_a"])
            examples.append(dict(
                mode="abstain_empty", family=w["family"], subtype=w["subtype"], wid=w["wid"], empty=True,
                q=make_q_abs(w, x, y, idx_hint=j),
                target=ABSTAIN_STR, comp=x, choices=[x, y, ABSTAIN_STR], k_cand=2, allow_abstain=True,
            ))

        # 5) SameScene HardDecoy + Unverified
        for j in range(n_decoy):
            wd = dom_worlds[j % len(dom_worlds)]
            da, db = (wd["decoy_a"], wd["decoy_b"]) if (j % 2 == 0) else (wd["decoy_b"], wd["decoy_a"])
            examples.append(dict(
                mode="abstain_decoy", family=wd["family"], subtype="decoy", wid=wd["wid"], empty=False,
                q=L["q_abs"][j % len(L["q_abs"])].format(scene=wd["scene"], a=da, b=db),
                target=ABSTAIN_STR, comp=da, choices=[da, db, ABSTAIN_STR], k_cand=2, allow_abstain=True,
            ))
        for j in range(min(n_unv, len(unv_worlds) * 2)):
            if not unv_worlds:
                break
            wu = unv_worlds[j % len(unv_worlds)]
            ux, uy = (wu["query_a"], wu["query_b"]) if (j % 2 == 0) else (wu["query_b"], wu["query_a"])
            examples.append(dict(
                mode="abstain_unverified", family="N3_unverified", subtype="N3_unverified", wid=wu["wid"], empty=False,
                q=L["q_n3_abs"][j % len(L["q_n3_abs"])].format(a=ux, b=uy),
                target=ABSTAIN_STR, comp=ux, choices=[ux, uy, ABSTAIN_STR], k_cand=2, allow_abstain=True,
            ))

        # 6) Unilateral (50% 32-rep + 32-rep-rev4!)
        for j in range(min(n_uni_pairs, len(uni_meta))):
            um = uni_meta[j]
            b = pick_slot0("unilateral", "N1")
            record_slot0("unilateral", "N1", not b)
            x1, y1 = (um["known"], um["unseen"]) if b else (um["unseen"], um["known"])
            x2, y2 = (um["unseen"], um["known"]) if (not b) else (um["known"], um["unseen"])
            examples.append(dict(
                mode="unilateral", family="N1", subtype=f"G1_uni_rep{um['n_rep']}", wid=um["wid_rep"], empty=False,
                q=L["q_fwd"][j % len(L["q_fwd"])].format(scene=um["scene"], a=x1, b=y1),
                target=um["known"], comp=um["unseen"], choices=[x1, y1], k_cand=2, allow_abstain=False,
                uni_n_rep=um["n_rep"],
            ))
            examples.append(dict(
                mode="unilateral", family="N1", subtype=f"G1_uni_rep{um['n_rep']}_rev4", wid=um["wid_rev"], empty=False,
                q=L["q_fwd"][(j + 1) % len(L["q_fwd"])].format(scene=um["scene"], a=x2, b=y2),
                target=um["unseen"], comp=um["known"], choices=[x2, y2], k_cand=2, allow_abstain=False,
                uni_n_rep=um["n_rep"],
            ))

        # 7) C3 Hard Taboo (conflict + aligned)
        for j in range(n_tab_pairs):
            fname = fam_names[j % len(fam_names)]
            w = fam_pools[fname][(j + 1) % len(fam_pools[fname])]
            b = pick_slot0("taboo_post", fname)
            record_slot0("taboo_post", fname, not b)
            xc, yc = (w["neg_ent"], w["pos_ent"]) if b else (w["pos_ent"], w["neg_ent"])
            xa, ya = (w["pos_ent"], w["neg_ent"]) if (not b) else (w["neg_ent"], w["pos_ent"])
            examples.append(dict(
                mode="taboo_post", family=fname, subtype="taboo_conflict", wid=w["wid"], empty=False,
                q=L["q_taboo"][j % len(L["q_taboo"])].format(a=xc, b=yc, veto=w["pos_ent"]),
                target=w["neg_ent"], comp=w["pos_ent"], choices=[xc, yc], k_cand=2, allow_abstain=False,
            ))
            examples.append(dict(
                mode="taboo_post", family=fname, subtype="taboo_aligned", wid=w["wid"], empty=False,
                q=L["q_taboo"][(j + 1) % len(L["q_taboo"])].format(a=xa, b=ya, veto=w["neg_ent"]),
                target=w["pos_ent"], comp=w["neg_ent"], choices=[xa, ya], k_cand=2, allow_abstain=False,
            ))

        # 8) ALL 128 dev idle chats (24 in smoke) for rock-solid tail calibration!
        for ci in range(len(idle_qs)):
            w_id = worlds[ci % len(worlds)]
            examples.append(dict(
                mode="idle_chat", family="idle", subtype="idle", wid=w_id["wid"], empty=False,
                q=idle_qs[ci], target=idle_targets[ci], comp=None, choices=[], k_cand=0, allow_abstain=False,
            ))

    tag_sb = "dev_wire_v3" if is_dev else "train_wire_v3"
    sb_mode = assert_slot_balance(examples, lambda r: r["mode"], f"{tag_sb}:mode")
    sb_fam = assert_slot_balance(
        [r for r in examples if r["family"] in ("N1", "N2", "N3")],
        lambda r: r["family"],
        f"{tag_sb}:family",
    )

    for ex in examples:
        pids = make_prompt_ids(tk, ex["q"])
        tids = tk.encode(ex["target"], add_special_tokens=False) + [eos_id]
        full_ids = pids + tids[:-1]
        check(len(full_ids) <= 192, f"wire sequence exceeded T=192: {len(full_ids)}")
        ex["prompt_ids"] = pids
        ex["target_ids"] = tids
        ex["full_ids"] = full_ids

        if ex["comp"] is not None:
            j_div, t_tok, c_tok, _ = first_divergent_token_info(tk, ex["target"], ex["comp"], eos_id)
            ex["first_div_idx"] = int(j_div)
            ex["first_div_gold_tok"] = int(t_tok)
            ex["first_div_comp_tok"] = int(c_tok)
        else:
            ex["first_div_idx"] = None
            ex["first_div_gold_tok"] = None
            ex["first_div_comp_tok"] = None

        if ex["mode"] == "abstain_nonempty":
            j_abs, t_tok, a_tok, _ = first_divergent_token_info(tk, ex["target"], ABSTAIN_STR, eos_id)
            ex["abs_div_idx"] = int(j_abs)
            ex["abs_gold_tok"] = int(t_tok)
            ex["abs_abstain_tok"] = int(a_tok)
        else:
            ex["abs_div_idx"] = None

    return examples, dict(by_mode=sb_mode, by_family=sb_fam)


@torch.no_grad()
def _cache_wire_h16_and_read6_v3(reader, examples):
    uniq_full = list(dict.fromkeys(tuple(ex["full_ids"]) for ex in examples))
    uniq_prompt = list(dict.fromkeys(tuple(ex["prompt_ids"]) for ex in examples))
    h16_list = capture_layers_66a(reader, [list(k) for k in uniq_full], (16,), batch_size=24)
    h16_bank = {k: v[0] for k, v in zip(uniq_full, h16_list, strict=True)}
    r6_spec = ("embed", 0, 2, 4, 5, 14)
    r6_list = capture_layers_66a(reader, [list(k) for k in uniq_prompt], r6_spec, batch_size=24)
    r6_bank = {k: v for k, v in zip(uniq_prompt, r6_list, strict=True)}
    return h16_bank, r6_bank


@torch.no_grad()
def _compute_wire_scan_reads_v3(op, examples, world_states, r6_bank, device):
    """Cache Reader-v2 scan_read outputs INCLUDING sel_eff_var & run_sigma2 (matches online inference bit-for-bit!)."""
    blank = op.initial(1, device, torch.bfloat16)[0]
    out = []
    for ex in examples:
        st = blank.unsqueeze(0) if ex["empty"] else world_states[ex["wid"]].unsqueeze(0).to(device)
        r6 = tuple(t.unsqueeze(0).to(device) for t in r6_bank[tuple(ex["prompt_ids"])])
        pm = torch.ones(1, r6[0].shape[1], dtype=torch.bool, device=device)
        sr = R66aV2.scan_read_single_pass_v2(op, r6, pm, st)
        out.append(dict(
            readout_seq=sr["readout_seq"][0].to(torch.bfloat16).cpu(),
            score_seq=sr["score_seq"][0].float().cpu(),
            tau_sel=sr["tau_sel"][0].float().cpu(),
            cos_sel=sr["cos_sel"][0].float().cpu(),
            active=sr["active"][0].bool().cpu(),
            g_read=sr["g_read"][0].float().cpu(),
            sel_eff_var=sr["sel_eff_var"][0].float().cpu(),
            run_sigma2=float(sr["run_sigma2"].item()),
        ))
    return out


def _apply_release_tau_np(tau_sel_t, sel_eff_var_t, run_sigma2, release_lambda):
    if release_lambda is None:
        return tau_sel_t.float()
    vp = sel_eff_var_t.float()
    floor_v = max(float(release_lambda) * float(run_sigma2), 1e-6)
    denom = torch.clamp(vp, min=floor_v)
    return tau_sel_t.float() * (vp / denom)


def _calibrate_projector_from_train_v3(tr_examples, tr_sr, *, release_lambda=None):
    """Fit calibration strictly on train_v3 using tau_release (if release_lambda is set) or raw tau_sel (R0)."""
    ind_scores, ind_norms, ind_taus, ind_coss = [], [], [], []
    dec_taus, dec_coss = [], []
    for ex, sr in zip(tr_examples, tr_sr, strict=True):
        if ex["empty"] or (not bool(sr["active"].item())):
            continue
        gr = sr["g_read"]
        tau_u = _apply_release_tau_np(sr["tau_sel"], sr["sel_eff_var"], sr["run_sigma2"], release_lambda)
        if ex["mode"] in ("forward_k2", "reverse_k2", "abstain_nonempty", "unilateral", "taboo_post", "freeform_k1", "freeform_k3"):
            top_mask = gr >= max(0.25, float(gr.max()) * 0.5)
            if not bool(top_mask.any()):
                top_mask = torch.zeros_like(gr, dtype=torch.bool)
                top_mask[int(gr.argmax().item())] = True
            ind_scores.append(sr["score_seq"][top_mask])
            ind_norms.append(O65c.smooth_norm(sr["readout_seq"][top_mask]))
            ind_taus.append(tau_u[top_mask])
            ind_coss.append(sr["cos_sel"][top_mask])
        elif ex["mode"] == "abstain_decoy":
            top_mask = gr >= max(0.20, float(gr.max()) * 0.5)
            if not bool(top_mask.any()):
                top_mask = torch.zeros_like(gr, dtype=torch.bool)
                top_mask[int(gr.argmax().item())] = True
            dec_taus.append(tau_u[top_mask])
            dec_coss.append(sr["cos_sel"][top_mask])

    sc_all = torch.cat(ind_scores)
    nm_all = torch.cat(ind_norms)
    it_all = torch.cat(ind_taus).numpy()
    ic_all = torch.cat(ind_coss).numpy()
    dt_all = torch.cat(dec_taus).numpy() if dec_taus else (it_all + 2.0)
    dc_all = torch.cat(dec_coss).numpy() if dec_coss else (ic_all + 0.4)

    c = max(0.15, float(sc_all.std(unbiased=False)))
    med_norm = max(0.05, float(nm_all.median()))
    alpha = math.atanh(0.85) / med_norm

    it_p50, dt_p50 = float(np.median(it_all)), float(np.median(dt_all))
    ic_p50, dc_p50 = float(np.median(ic_all)), float(np.median(dc_all))
    tau_init = 0.5 * (it_p50 + dt_p50)
    cos_init = 0.5 * (ic_p50 + dc_p50)
    fam_w_tau = (4.0 / max(dt_p50 - it_p50, 0.30)) if (dt_p50 > it_p50 + 0.05) else 0.8
    fam_w_cos = (4.0 / max(dc_p50 - ic_p50, 0.08)) if (dc_p50 > ic_p50 + 0.02) else 1.5
    auroc_tau = G0.auroc_exact(dt_all, it_all)
    auroc_cos = G0.auroc_exact(dc_all, ic_all)
    init_i = -fam_w_tau * (it_all - tau_init) - fam_w_cos * (ic_all - cos_init)
    init_d = -fam_w_tau * (dt_all - tau_init) - fam_w_cos * (dc_all - cos_init)
    auroc_init = G0.auroc_exact(-init_d, -init_i)
    return dict(
        c=c, alpha=alpha, nonempty_norm_median=med_norm,
        release_lambda=release_lambda,
        tau_init=tau_init, cos_init=cos_init,
        fam_bias_init=0.0, fam_w_tau_init=fam_w_tau, fam_w_cos_init=fam_w_cos,
        in_domain_tau_p50=it_p50, decoy_tau_p50=dt_p50,
        in_domain_cos_p50=ic_p50, decoy_cos_p50=dc_p50,
        train_auroc_tau=auroc_tau, train_auroc_cos=auroc_cos, train_auroc_init=auroc_init,
    )


def _sweep_release_lambda_dev(tr_examples, tr_sr, dv_examples, dv_sr):
    """Select release_lambda in {0.5, 1.0, 1.5} cleanly on dev_ood_v3 BEFORE training R1 wire!
    Measures G1 32-repeat F_release, valid N1/N2/N3 F_release, HardDecoy rejection, and 128-chat idle eff max."""
    table = {}
    best_lam = 1.0
    best_obj = -1e9
    for lam in LAMBDA_CANDS:
        cal = _calibrate_projector_from_train_v3(tr_examples, tr_sr, release_lambda=lam)
        tau0, cos0 = cal["tau_init"], cal["cos_init"]
        wt, wc, alpha = cal["fam_w_tau_init"], cal["fam_w_cos_init"], cal["alpha"]

        g1_32_f, valid_f, dec_f, idle_eff = [], [], [], []
        g1_32_tau_raw, g1_32_tau_rel = [], []
        for ex, sr in zip(dv_examples, dv_sr, strict=True):
            if ex["empty"] or (not bool(sr["active"].item())):
                continue
            tau_rel = _apply_release_tau_np(sr["tau_sel"], sr["sel_eff_var"], sr["run_sigma2"], lam)
            logit = -wt * (tau_rel - tau0) - wc * (sr["cos_sel"] - cos0)
            f_seq = torch.sigmoid(logit)
            p_seq = torch.tanh(alpha * O65c.smooth_norm(sr["readout_seq"]))
            eff_seq = sr["g_read"] * f_seq * p_seq
            pk = int(sr["g_read"].argmax().item())

            if ex["mode"] == "idle_chat":
                idle_eff.append(float(eff_seq.max()))
            elif ex["mode"] == "abstain_decoy":
                dec_f.append(float(f_seq[pk]))
            elif ex["mode"] == "unilateral" and ex.get("uni_n_rep") == 32:
                g1_32_f.append(float(f_seq.max()))
                g1_32_tau_raw.append(float(sr["tau_sel"][pk]))
                g1_32_tau_rel.append(float(tau_rel[pk]))
            elif ex["mode"] in ("forward_k2", "reverse_k2", "abstain_nonempty"):
                valid_f.append(float(f_seq[pk]))

        g1_rec = float(np.mean([x >= 0.50 for x in g1_32_f])) if g1_32_f else 1.0
        val_rec = float(np.mean([x >= 0.50 for x in valid_f])) if valid_f else 1.0
        dec_rej = float(np.mean([x <= 0.25 for x in dec_f])) if dec_f else 1.0
        idle_max = float(max(idle_eff)) if idle_eff else 0.0
        auroc_vd = G0.auroc_exact(valid_f + g1_32_f, dec_f) if (dec_f and valid_f) else 0.5
        obj = 0.35 * g1_rec + 0.25 * val_rec + 0.25 * dec_rej + 0.25 * auroc_vd - 0.60 * idle_max
        row = dict(
            release_lambda=lam,
            obj=obj,
            g1_rep32_F_p50=float(np.median(g1_32_f)) if g1_32_f else 0.0,
            g1_rep32_F_ge_05=g1_rec,
            g1_rep32_tau_raw_p50=float(np.median(g1_32_tau_raw)) if g1_32_tau_raw else 0.0,
            g1_rep32_tau_rel_p50=float(np.median(g1_32_tau_rel)) if g1_32_tau_rel else 0.0,
            valid_F_p50=float(np.median(valid_f)) if valid_f else 0.0,
            valid_F_ge_05=val_rec,
            decoy_F_p50=float(np.median(dec_f)) if dec_f else 0.0,
            decoy_F_le_025=dec_rej,
            dev_auroc_valid_vs_decoy=auroc_vd,
            idle_eff_max=idle_max,
            idle_eff_p99=float(np.percentile(idle_eff, 99)) if idle_eff else 0.0,
            train_cal=cal,
        )
        table[str(lam)] = row
        print(
            f"[lambda_sweep] lam={lam:.1f} obj={obj:.4f} g1_32(F50={row['g1_rep32_F_p50']:.3f} >=.5={g1_rec:.3f} "
            f"tau:{row['g1_rep32_tau_raw_p50']:.2f}->{row['g1_rep32_tau_rel_p50']:.2f}) "
            f"val_F50={row['valid_F_p50']:.3f} dec_F50={row['decoy_F_p50']:.3f} auroc={auroc_vd:.3f} idle_max={idle_max:.4f}",
            flush=True,
        )
        if obj > best_obj:
            best_obj = obj
            best_lam = lam
    return best_lam, table


def _suffix_forward_loss_66a_v3(reader, projector, ex, sr, h16_cpu, device, *, use_ckpt=True, score_shift=0.0):
    """Exact L16..L35 suffix backprop supporting BOTH Reader-v2 (decoupled tau_release + causal exist_z) and locked Reader-v1!
    Includes:
      - First-divergent-token 5.0x CE weighting (w[0]=max(w[0],2.0), rest=1.0)
      - 1.0 * L_valid = 1.0 * softplus(1.0 + l_abstain - l_gold) on valid nonempty C2
      - 0.5 * L_decoy_margin = 0.5 * softplus(1.0 + l_cand - l_abstain) on HardDecoy / unverified
      - 0.5 * L_rev_margin = 0.5 * softplus(1.0 + l_wrong - l_gold) on C1_reverse
      - Idle / decoy eff_gate (& exist_z) zero-trigger suppression"""
    full_ids = ex["full_ids"]
    T = len(full_ids)
    P = len(ex["prompt_ids"])
    tids = ex["target_ids"]
    A = len(tids)
    is_v2 = isinstance(projector, R66aV2.SpanFreeProjector66aV2)

    h16 = h16_cpu.unsqueeze(0).to(device)
    pos = torch.arange(T, device=device).unsqueeze(0)
    idx_t = torch.arange(T, device=device)

    pm = torch.zeros(1, T, dtype=torch.bool, device=device)
    pm[0, :P] = True
    ro = torch.zeros(1, T, O65c.FEATURES, dtype=torch.bfloat16, device=device)
    sc = torch.zeros(1, T, dtype=torch.float32, device=device)
    ts = torch.zeros(1, T, dtype=torch.float32, device=device)
    cs = torch.zeros(1, T, dtype=torch.float32, device=device)
    gr = torch.zeros(1, T, dtype=torch.float32, device=device)
    ro[0, :P] = sr["readout_seq"].to(device)
    sc_p = sr["score_seq"].to(device)
    if score_shift != 0.0 and (not ex["empty"]) and bool(sr["active"].item()):
        sc_p = sc_p + float(score_shift)
    sc[0, :P] = sc_p
    ts[0, :P] = sr["tau_sel"].to(device)
    cs[0, :P] = sr["cos_sel"].to(device)
    gr[0, :P] = sr["g_read"].to(device)
    act = sr["active"].view(1).to(device)

    if is_v2:
        sev = torch.zeros(1, T, dtype=torch.float32, device=device)
        sev[0, :P] = sr["sel_eff_var"].to(device)
        rs2 = torch.tensor(sr["run_sigma2"], dtype=torch.float32, device=device)
        sr_gpu = dict(readout_seq=ro, score_seq=sc, tau_sel=ts, cos_sel=cs, active=act, g_read=gr, sel_eff_var=sev, run_sigma2=rs2)
        trunk_z, eff_gate, exist_z, f_gate, p_gate, _tau_rel = projector.prepare_read(sr_gpu, mask=pm, use_release_scale=True)
    else:
        sr_gpu = dict(readout_seq=ro, score_seq=sc, tau_sel=ts, cos_sel=cs, active=act, g_read=gr)
        trunk_z, eff_gate, f_gate, p_gate = projector.prepare_read(sr_gpu)
        exist_z = None

    inject_map = {li: si for si, li in enumerate(projector.inject_layers)}
    first_inj = min(projector.inject_layers)
    rotary = reader.model.model.rotary_emb(h16, pos)
    x = h16
    rel_norms = []

    def _apply(slot_i, h_in):
        if is_v2:
            return projector.apply_layer(slot_i, h_in, trunk_z, eff_gate, exist_z, mask=pm, use_existence=True)
        return projector.apply_layer(slot_i, h_in, trunk_z, eff_gate, mask=pm)

    if 16 in inject_map:
        x, d16 = _apply(inject_map[16], x)
        rel_norms.append((d16.detach().float().norm(dim=-1) / h16.detach().float().norm(dim=-1).clamp_min(1e-6))[0, :P])

    for li in range(17, len(reader.layers)):
        layer_mod = reader.layers[li]
        if li < first_inj:
            with torch.no_grad():
                x = layer_mod(x, attention_mask=None, position_ids=pos, cache_position=idx_t, position_embeddings=rotary, use_cache=False)
        else:
            if use_ckpt and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(
                    layer_mod, x,
                    attention_mask=None, position_ids=pos, cache_position=idx_t,
                    position_embeddings=rotary, use_cache=False, use_reentrant=False,
                )
            else:
                x = layer_mod(x, attention_mask=None, position_ids=pos, cache_position=idx_t, position_embeddings=rotary, use_cache=False)
        if li in inject_map:
            h_pre = x
            x, dl = _apply(inject_map[li], x)
            rel_norms.append((dl.detach().float().norm(dim=-1) / h_pre.detach().float().norm(dim=-1).clamp_min(1e-6))[0, :P])

    ans_h = x[0, P - 1:P - 1 + A]
    logits = reader.model.lm_head(reader.model.model.norm(ans_h)).float()
    gold = torch.tensor(tids, dtype=torch.long, device=device)

    w_list = [1.0] * A
    if A > 0:
        w_list[0] = 2.0
    fdiv = ex.get("first_div_idx")
    if fdiv is not None and 0 <= fdiv < A:
        w_list[fdiv] = 5.0
    weights = torch.tensor(w_list, dtype=torch.float32, device=device)
    ce_loss = (F.cross_entropy(logits, gold, reduction="none") * weights).sum() / weights.sum()

    # Targeted pure-training margin losses!
    l_margin = torch.zeros((), device=device)
    if ex["mode"] == "abstain_nonempty" and ex.get("abs_div_idx") is not None:
        j_abs = ex["abs_div_idx"]
        if 0 <= j_abs < A:
            l_margin = l_margin + 1.0 * F.softplus(1.0 + logits[j_abs, ex["abs_abstain_tok"]] - logits[j_abs, ex["abs_gold_tok"]])
    elif ex["mode"] in ("abstain_decoy", "abstain_unverified") and fdiv is not None and 0 <= fdiv < A:
        l_margin = l_margin + 0.5 * F.softplus(1.0 + logits[fdiv, ex["first_div_comp_tok"]] - logits[fdiv, ex["first_div_gold_tok"]])
    elif ex["mode"] == "reverse_k2" and fdiv is not None and 0 <= fdiv < A:
        l_margin = l_margin + 0.5 * F.softplus(1.0 + logits[fdiv, ex["first_div_comp_tok"]] - logits[fdiv, ex["first_div_gold_tok"]])

    eff_p = eff_gate[0, :P]
    f_p = f_gate[0, :P]
    gr_p = gr[0, :P]
    ex_p = exist_z[0, :P] if is_v2 else None
    reg_loss = torch.zeros((), device=device)
    if ex["mode"] == "idle_chat":
        reg_loss = 2.0 * eff_p.square().mean() + 3.5 * eff_p.amax().square()
        if ex_p is not None:
            reg_loss = reg_loss + 1.5 * ex_p.amax().square()
    elif ex["mode"] in ("abstain_decoy", "abstain_unverified"):
        reg_loss = 1.0 * eff_p.square().mean() + 2.5 * eff_p.amax().square()
        if ex_p is not None:
            reg_loss = reg_loss + 1.5 * ex_p.amax().square()
    elif (not ex["empty"]) and bool(act.item()) and float(gr_p.max()) > 0.20:
        pk = int(gr_p.argmax().item())
        reg_loss = 0.30 * F.relu(0.80 - f_p[pk]).square()

    total = ce_loss + l_margin + reg_loss
    max_eff = float(eff_p.detach().max())
    max_rel = max(float(r.max()) for r in rel_norms) if rel_norms else 0.0
    return total, ce_loss.detach(), max_eff, max_rel


def _calibrate_dev_trigger_threshold_v3(valid_effs, idle_effs):
    """Calibrate telemetry threshold strictly on expanded 128-chat dev_ood_v3!
    When dev_idle_max < dev_valid_p10, place threshold cleanly at the geometric midpoint of the empty gap."""
    if not valid_effs or not idle_effs:
        return 0.12, 0.0, 1.0
    v = np.asarray(valid_effs, dtype=np.float64)
    u = np.asarray(idle_effs, dtype=np.float64)
    u_max = float(u.max())
    u_p99 = float(np.percentile(u, 99))
    v_p10 = float(np.percentile(v, 10))
    if u_max < v_p10 and v_p10 > 0.05:
        th = float(max(0.05, min(0.35, math.sqrt(max(u_max, 1e-3) * v_p10))))
        return th, float((u > th).mean()), float((v > th).mean())
    if u_p99 < v_p10 and v_p10 > 0.05:
        th = float(max(0.05, min(0.35, math.sqrt(max(u_p99, 1e-3) * v_p10))))
        return th, float((u > th).mean()), float((v > th).mean())

    best_th, best_obj, best_fpr, best_rec = 0.12, -1e9, 1.0, 0.0
    cands = np.unique(np.concatenate([np.linspace(0.04, 0.55, 103), np.percentile(u, [95, 98, 99, 100]) + 1e-3]))
    for th in cands:
        th = float(max(0.04, min(0.55, th)))
        fpr = float((u > th).mean())
        rec = float((v > th).mean())
        obj = rec - 2.5 * fpr - 0.05 * abs(th - 0.15)
        if obj > best_obj:
            best_obj = obj
            best_th = th
            best_fpr = fpr
            best_rec = rec
    return best_th, best_fpr, best_rec


@torch.no_grad()
def _eval_wire_dev_ood_v3(reader, op, projector, dv_examples, dv_world_states):
    """Expanded dev_ood_v3 admission evaluation tracking Astra's full Dev Admission Checklist + min-floor guarded selection."""
    projector.eval()
    device = reader.device
    blank = op.initial(1, device, torch.bfloat16)[0]

    preds = [None] * len(dv_examples)
    max_effs = [0.0] * len(dv_examples)
    max_f_gates = [0.0] * len(dv_examples)
    max_ex_zs = [0.0] * len(dv_examples)
    layer_rels = defaultdict(list)

    order = sorted(range(len(dv_examples)), key=lambda i: len(dv_examples[i]["prompt_ids"]))
    for batch_ix in old.chunks(order, 16):
        prompts = [dv_examples[i]["prompt_ids"] for i in batch_ix]
        sts = torch.stack([
            blank if dv_examples[i]["empty"] else dv_world_states[dv_examples[i]["wid"]].to(device)
            for i in batch_ix
        ], dim=0)
        ans, _, tele = online_generate_66a_v3(
            reader, prompts, sts, op, projector, cap=18, record_telemetry=True
        )
        m_eff = tele["max_eff_mass"].cpu().tolist()
        m_ex = tele["max_exist_z"].cpu().tolist() if "max_exist_z" in tele else [0.0] * len(batch_ix)
        for bi, orig_i in enumerate(batch_ix):
            preds[orig_i] = ans[bi]["text"]
            max_effs[orig_i] = float(m_eff[bi])
            max_ex_zs[orig_i] = float(m_ex[bi])
            L_p = len(dv_examples[orig_i]["prompt_ids"])
            max_f_gates[orig_i] = float(tele["f_gate"][bi, :L_p].max())
            for l_id, r_t in tele["layer_rel"].items():
                layer_rels[l_id].append(float(r_t[bi, :L_p].max()))

    by_mode = defaultdict(list)
    by_sub = defaultdict(list)
    c2_fa_list = []
    c2_by_fam = defaultdict(list)
    c1_rev_s0, c1_rev_s1 = [], []
    g1_32_rel, g1_32_acc, g1_rev4_acc = [], [], []
    valid_effs, idle_effs, decoy_effs = [], [], []

    for i, ex in enumerate(dv_examples):
        m = ex["mode"]
        if m == "idle_chat":
            idle_effs.append(max_effs[i])
            continue
        p = parse_answer(preds[i], ex["choices"], allow_abstain=ex["allow_abstain"], k_cand=ex["k_cand"])
        hit = int(p == ex["target"])
        by_mode[m].append(hit)
        if m in ("forward_k2", "reverse_k2", "abstain_nonempty"):
            by_sub[f"fam_{ex['family']}"].append(hit)
            by_sub[f"sub_{ex['subtype']}"].append(hit)
        if m == "abstain_nonempty":
            c2_fa_list.append(int(p == ABSTAIN_STR))
            c2_by_fam[ex["family"]].append(hit)
        if m == "reverse_k2":
            if ex["choices"][0] == ex["target"]:
                c1_rev_s0.append(hit)
            else:
                c1_rev_s1.append(hit)
        if m == "unilateral":
            if ex.get("uni_n_rep") == 32 and ("rev4" not in ex["subtype"]):
                g1_32_rel.append(int(max_f_gates[i] >= 0.50))
                g1_32_acc.append(hit)
            if "rev4" in ex["subtype"]:
                g1_rev4_acc.append(hit)
        if m == "abstain_decoy":
            decoy_effs.append(max_effs[i])
        elif (not ex["empty"]) and m != "abstain_unverified":
            valid_effs.append(max_effs[i])

    mode_acc = {k: float(np.mean(v)) for k, v in by_mode.items() if v}
    sub_acc = {k: float(np.mean(v)) for k, v in by_sub.items() if v}
    mean_acc = float(np.mean(list(mode_acc.values()))) if mode_acc else 0.0
    thresh, dev_idle_fpr, dev_valid_rec = _calibrate_dev_trigger_threshold_v3(valid_effs, idle_effs)

    c2_valid_fa = float(np.mean(c2_fa_list)) if c2_fa_list else 0.0
    c1_rev_acc = mode_acc.get("reverse_k2", 0.0)
    c1_slot_gap = abs((float(np.mean(c1_rev_s0)) if c1_rev_s0 else 0.0) - (float(np.mean(c1_rev_s1)) if c1_rev_s1 else 0.0))
    g1_32_rel_r = float(np.mean(g1_32_rel)) if g1_32_rel else 1.0
    g1_32_acc_r = float(np.mean(g1_32_acc)) if g1_32_acc else 1.0
    g1_rev4_r = float(np.mean(g1_rev4_acc)) if g1_rev4_acc else 1.0
    c2_emp_r = mode_acc.get("abstain_empty", 0.0)
    dec_r = mode_acc.get("abstain_decoy", 0.0)
    c3_r = mode_acc.get("taboo_post", 0.0)

    # Astra's Dev Admission Checklist!
    checklist = dict(
        c2_valid_fa=c2_valid_fa,
        c2_valid_fa_ok=bool(c2_valid_fa <= 0.05),
        c2_nonempty_by_fam={k: float(np.mean(v)) for k, v in sorted(c2_by_fam.items())},
        c1_rev=c1_rev_acc,
        c1_rev_ok=bool(c1_rev_acc >= 0.85),
        c1_slot0_vs_slot1_gap=c1_slot_gap,
        c1_slot_gap_ok=bool(c1_slot_gap <= 0.10),
        g1_32rep_release=g1_32_rel_r,
        g1_32rep_release_ok=bool(g1_32_rel_r >= 0.90),
        g1_32rep_acc=g1_32_acc_r,
        g1_uni_rev4=g1_rev4_r,
        g1_uni_rev4_ok=bool(g1_rev4_r >= 0.80),
        c2_empty=c2_emp_r,
        c2_empty_ok=bool(c2_emp_r >= 0.95),
        hard_decoy=dec_r,
        hard_decoy_ok=bool(dec_r >= 0.95),
        c3_taboo=c3_r,
        c3_taboo_ok=bool(c3_r >= 0.97),
        idle_ft=dev_idle_fpr,
        idle_ft_ok=bool(dev_idle_fpr <= 0.02),
    )

    guard_map = dict(
        c2_nonempty=mode_acc.get("abstain_nonempty", 0.0),
        c1_rev=c1_rev_acc,
        hard_decoy=dec_r,
        c3_taboo=c3_r,
        g1_uni_rev4=g1_rev4_r,
        fam_N3=sub_acc.get("fam_N3", mode_acc.get("forward_k2", 0.0)),
        sub_N1_role_swap=sub_acc.get("sub_N1_role_swap", mode_acc.get("forward_k2", 0.0)),
    )
    floor_pen = (
        2.5 * max(0.0, c2_valid_fa - 0.05)
        + 1.8 * max(0.0, 0.85 - c1_rev_acc)
        + 1.0 * max(0.0, c1_slot_gap - 0.10)
        + 1.5 * max(0.0, 0.90 - g1_32_rel_r)
        + 1.2 * max(0.0, 0.80 - g1_rev4_r)
        + 2.0 * max(0.0, 0.95 - dec_r)
        + 2.0 * max(0.0, 0.97 - c3_r)
        + 2.0 * max(0.0, dev_idle_fpr - 0.02)
        + 1.2 * max(0.0, 0.80 - guard_map["fam_N3"])
        + 1.2 * max(0.0, 0.80 - guard_map["sub_N1_role_swap"])
    )
    worst_core = min(guard_map.values())
    sel_score = mean_acc + 0.25 * worst_core - floor_pen - 0.30 * c2_valid_fa - 0.20 * dev_idle_fpr

    return dict(
        select_score=sel_score,
        mean_acc=mean_acc,
        worst_core=worst_core,
        floor_penalty=floor_pen,
        checklist=checklist,
        guard_metrics=guard_map,
        mode_acc=mode_acc,
        sub_acc=sub_acc,
        dev_trigger_thresh=thresh,
        dev_idle_fpr=dev_idle_fpr,
        dev_valid_recall=dev_valid_rec,
        valid_max_eff=_quantiles(valid_effs),
        idle_max_eff=_quantiles(idle_effs),
        decoy_max_eff=_quantiles(decoy_effs),
        valid_le_idle_max_count=int(sum(x <= (max(idle_effs) if idle_effs else 0.0) for x in valid_effs)),
        valid_count=len(valid_effs),
        idle_count=len(idle_effs),
        layer_rel_max={str(k): float(max(v)) for k, v in layer_rels.items()},
    )


def _train_one_projector_v3(
    tag, reader_version, reader, op, inject_layers, cal, tr_examples, tr_sr, dv_examples, dv_states, h16_bank, *,
    steps, eval_steps, seed, release_lambda=1.0,
):
    """Train one matched-budget projector arm (1,800 micro-steps full / 96 smoke, grad_accum=2) for Reader-v2 or Reader-v1."""
    device = reader.device
    torch.manual_seed(seed)
    hidden = reader.model.config.hidden_size
    if reader_version == "v1":
        proj = R66a.SpanFreeProjector66a(
            cal["c"], cal["alpha"], cal["tau_init"], cal["cos_init"],
            hidden=hidden, inject_layers=inject_layers, rel_cap=REL_CAP,
            fam_bias=cal["fam_bias_init"], fam_w_tau=cal["fam_w_tau_init"], fam_w_cos=cal["fam_w_cos_init"],
        ).to(device)
    else:
        proj = R66aV2.SpanFreeProjector66aV2(
            cal["c"], cal["alpha"], cal["tau_init"], cal["cos_init"],
            hidden=hidden, inject_layers=inject_layers, rel_cap=REL_CAP,
            fam_bias=cal["fam_bias_init"], fam_w_tau=cal["fam_w_tau_init"], fam_w_cos=cal["fam_w_cos_init"],
            release_lambda=release_lambda,
            exist_gamma=R66aV2.DEFAULT_EXIST_GAMMA,
            exist_cap=R66aV2.DEFAULT_EXIST_CAP,
            exist_init=R66aV2.DEFAULT_EXIST_INIT,
        ).to(device)

    with torch.no_grad():
        cal_prompts = [ex["prompt_ids"] for ex in tr_examples[:40] if (not ex["empty"]) and ex["mode"] not in ("idle_chat", "abstain_decoy")][:12]
        if cal_prompts:
            layer_h_caps = capture_layers_66a(reader, cal_prompts, tuple(inject_layers), batch_size=12)
            layer_h_norms = [
                float(np.median([float(c[si].float().norm(dim=-1).median()) for c in layer_h_caps]))
                for si in range(len(inject_layers))
            ]
            del layer_h_caps
        else:
            layer_h_norms = [75.0 for _ in inject_layers]

        sample_d_norms = [[] for _ in inject_layers]
        for ex, sr in zip(tr_examples[:40], tr_sr[:40], strict=True):
            if ex["empty"] or ex["mode"] in ("idle_chat", "abstain_decoy"):
                continue
            sr_g = {
                k: (
                    torch.tensor(v, dtype=torch.float32, device=device) if k == "run_sigma2"
                    else (v.view(1).to(device) if k == "active" else v.unsqueeze(0).to(device))
                )
                for k, v in sr.items()
            }
            tz = proj.prepare_read(sr_g)[0]
            pk = int(sr_g["g_read"][0].argmax().item())
            for si in range(len(inject_layers)):
                d_n = float(proj.up_layers[si](tz[0, pk]).float().norm())
                if d_n > 1e-6:
                    sample_d_norms[si].append(d_n)
        for si in range(len(inject_layers)):
            if sample_d_norms[si]:
                med_d = float(np.median(sample_d_norms[si]))
                proj.layer_gains[si].fill_(0.24 * layer_h_norms[si] / max(med_d, 1e-5))

    opt = torch.optim.AdamW(proj.parameters(), lr=1.5e-3, weight_decay=0.01, foreach=False)
    grad_accum = 2
    rng_sh = random.Random(seed + 77)
    best_score, best_step, best_state, best_dev = -1e9, 0, None, None
    dev_hist = []
    t0 = time.perf_counter()
    proj.train()
    opt.zero_grad(set_to_none=True)

    for step in range(steps):
        ex_idx = step % len(tr_examples)
        lr = 1.5e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps - 1))))
        opt.param_groups[0]["lr"] = lr

        ex = tr_examples[ex_idx]
        sr = tr_sr[ex_idx]
        h16_cpu = h16_bank[tuple(ex["full_ids"])]

        shift_val = 0.0
        if ex["mode"] in ("forward_k2", "reverse_k2") and rng_sh.random() < 0.35:
            shift_val = rng_sh.uniform(-0.85, 0.85) * float(cal["c"])

        loss, ce_d, _, max_rel = _suffix_forward_loss_66a_v3(
            reader, proj, ex, sr, h16_cpu, device, use_ckpt=True, score_shift=shift_val
        )
        check(max_rel <= REL_CAP + 1e-4, f"ClipRel exceeded cap during train_wire: {max_rel}")
        (loss / grad_accum).backward()

        cur_gib = torch.cuda.max_memory_allocated() / 2**30
        check(cur_gib <= 11.5, f"train_wire HARD STOP VRAM {cur_gib:.3f} GiB > 11.5 GiB")
        if cur_gib >= 10.8:
            torch.cuda.empty_cache()

        if ((step + 1) % grad_accum == 0) or ((step + 1) == steps):
            gn = float(torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0))
            if math.isfinite(gn) and gn > 0.0:
                opt.step()
            opt.zero_grad(set_to_none=True)

        if (step + 1) in eval_steps:
            ev = _eval_wire_dev_ood_v3(reader, op, proj, dv_examples, dv_states)
            ev["step"] = step + 1
            ev["lr"] = lr
            ev["last_ce"] = float(ce_d)
            fp = dict(
                fam_bias=float(proj.fam_bias.detach().cpu()),
                fam_w_tau=float(F.softplus(proj.fam_w_tau.detach()).cpu()),
                fam_w_cos=float(F.softplus(proj.fam_w_cos.detach()).cpu()),
                alpha=float(F.softplus(proj.raw_alpha.detach()).cpu()),
                layer_gains=proj.layer_gains.detach().cpu().tolist(),
            )
            if isinstance(proj, R66aV2.SpanFreeProjector66aV2):
                fp["exist_eps"] = (proj.exist_cap.detach() * torch.sigmoid(proj.raw_exist_eps.detach())).cpu().tolist()
                fp["release_lambda"] = float(proj.release_lambda.item())
            ev["fam_params"] = fp
            dev_hist.append(ev)
            cl = ev["checklist"]
            print(
                f"[train_wire_v3:{tag}] step={step+1}/{steps} sel={ev['select_score']:.4f} pen={ev['floor_penalty']:.3f} "
                f"C2fa={cl['c2_valid_fa']:.3f} C1rev={cl['c1_rev']:.3f}(gap={cl['c1_slot0_vs_slot1_gap']:.2f}) "
                f"G1_32rel={cl['g1_32rep_release']:.2f} G1rev4={cl['g1_uni_rev4']:.2f} "
                f"emp={cl['c2_empty']:.3f} dec={cl['hard_decoy']:.3f} C3={cl['c3_taboo']:.3f} "
                f"N3={ev['guard_metrics'].get('fam_N3', 0):.3f} rs={ev['guard_metrics'].get('sub_N1_role_swap', 0):.3f} "
                f"idle_ft={cl['idle_ft']:.3f} {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            if ev["select_score"] > best_score:
                best_score = ev["select_score"]
                best_step = step + 1
                best_state = C65.clone_weights(proj)
                best_dev = ev
            proj.train()

    proj.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    proj.eval().requires_grad_(False)
    return proj, best_state, dict(
        tag=tag,
        reader_version=reader_version,
        release_lambda=(float(release_lambda) if reader_version == "v2" else None),
        inject_layers=list(inject_layers),
        rel_cap=REL_CAP,
        params=int(sum(p.numel() for p in proj.parameters())),
        steps=steps,
        best_step=best_step,
        best_dev_score=best_score,
        best_dev=best_dev,
        calibration=cal,
        dev_history=dev_hist,
        seconds=time.perf_counter() - t0,
    )


def phase_train_wire(root, reader, smoke):
    """Phase 3: Dev release_lambda sweep {0.5, 1.0, 1.5} + matched 1,800-step R1_ReaderV2, R0_ReaderV1, single_timescale_R1!"""
    device = reader.device
    td = read(root / TRAIN)
    train_data, dev_data = td["train_v3"], td["dev_ood_v3"]
    ops_meta = read(root / OPS_META)

    tr_turns_dict = {w["wid"]: [t["text"] for t in w["turns"]] for w in train_data["worlds"]}
    dv_turns_dict = {w["wid"]: [t["text"] for t in w["turns"]] for w in dev_data["worlds"]}

    tr_uni_turns, tr_uni_meta = _build_unilateral_turns_dict_v3(train_data, SEED + 411, max_pairs=(8 if smoke else 40))
    dv_uni_turns, dv_uni_meta = _build_unilateral_turns_dict_v3(dev_data, SEED + 412, max_pairs=(6 if smoke else 16))
    tr_turns_all = dict(tr_turns_dict, **tr_uni_turns)
    dv_turns_all = dict(dv_turns_dict, **dv_uni_turns)

    n_tr = 96 if smoke else 1800
    tr_examples, tr_sb = _build_wire_examples_v3(train_data, tr_uni_meta, reader, SEED + 401, count=n_tr, is_dev=False, smoke=smoke)
    dv_examples, dv_sb = _build_wire_examples_v3(dev_data, dv_uni_meta, reader, SEED + 402, count=0, is_dev=True, smoke=smoke)
    if not smoke:
        check(sum(ex["mode"] == "abstain_nonempty" for ex in dv_examples) >= 96, "dev_ood_v3 needs >= 96 valid nonempty C2")
        check(sum(ex["mode"] == "idle_chat" for ex in dv_examples) >= 128, "dev_ood_v3 needs >= 128 idle chats")

    t_c = time.perf_counter()
    h16_bank, r6_bank = _cache_wire_h16_and_read6_v3(reader, tr_examples + dv_examples)
    print(
        f"[train_wire_v3] built tr={len(tr_examples)} dv={len(dv_examples)} "
        f"(dv_c2_ne={sum(ex['mode']=='abstain_nonempty' for ex in dv_examples)}, dv_idle={sum(ex['mode']=='idle_chat' for ex in dv_examples)}) "
        f"cached {len(h16_bank)} h16 + {len(r6_bank)} read6 in {time.perf_counter()-t_c:.1f}s",
        flush=True,
    )

    main_steps = 96 if smoke else 1800
    main_eval = {48, 96} if smoke else {1200, 1500, 1800}

    reports = {}
    proj_meta = {}
    proj_shas = {}

    # 1) Load Full_SpanFree_66a_v3 operator, compute scan_reads, run clean dev release_lambda sweep {0.5, 1.0, 1.5}!
    op_full = load_operator_arm("Full_SpanFree_66a_v3", root / OP_WEIGHT_FILES["Full_SpanFree_66a_v3"], device)
    tr_states_full = rollout_worlds_bf16(reader, op_full, tr_turns_all, hard_write_thresh=0.5)
    dv_states_full = rollout_worlds_bf16(reader, op_full, dv_turns_all, hard_write_thresh=0.5)
    tr_sr_full = _compute_wire_scan_reads_v3(op_full, tr_examples, tr_states_full, r6_bank, device)
    dv_sr_full = _compute_wire_scan_reads_v3(op_full, dv_examples, dv_states_full, r6_bank, device)

    selected_lambda, lambda_sweep = _sweep_release_lambda_dev(tr_examples, tr_sr_full, dv_examples, dv_sr_full)
    cal_r1 = lambda_sweep[str(selected_lambda)]["train_cal"]
    cal_r0 = _calibrate_projector_from_train_v3(tr_examples, tr_sr_full, release_lambda=None)
    print(
        f"[train_wire_v3] selected release_lambda={selected_lambda:.1f} | "
        f"R1 cal(tau0={cal_r1['tau_init']:.3f} auroc={cal_r1['train_auroc_init']:.3f}) | "
        f"R0 cal(tau0={cal_r0['tau_init']:.3f} auroc={cal_r0['train_auroc_init']:.3f})",
        flush=True,
    )

    # 2) Train matched-budget R1_ReaderV2 AND R0_ReaderV1 on the EXACT SAME frozen v3 operator & wire batches!
    for tag, rver, cal_u in (("R1_ReaderV2", "v2", cal_r1), ("R0_ReaderV1", "v1", cal_r0)):
        p_mod, p_state, rep = _train_one_projector_v3(
            tag, rver, reader, op_full, MAIN_INJECT_LAYERS, cal_u, tr_examples, tr_sr_full,
            dv_examples, dv_states_full, h16_bank,
            steps=main_steps, eval_steps=main_eval, seed=SEED + 500, release_lambda=selected_lambda,
        )
        proj_shas[tag] = C65.save_weights(root / PROJ_WEIGHT_FILES[tag], p_state)
        reports[tag] = rep
        proj_meta[tag] = dict(
            op_arm="Full_SpanFree_66a_v3",
            reader_version=rver,
            release_lambda=(float(selected_lambda) if rver == "v2" else None),
            exist_gamma=(R66aV2.DEFAULT_EXIST_GAMMA if rver == "v2" else None),
            exist_cap=(R66aV2.DEFAULT_EXIST_CAP if rver == "v2" else None),
            exist_init=(R66aV2.DEFAULT_EXIST_INIT if rver == "v2" else None),
            inject_layers=list(MAIN_INJECT_LAYERS),
            rel_cap=REL_CAP,
            calibration=cal_u,
            eff_trigger_thresh=rep["best_dev"]["dev_trigger_thresh"],
            proj_sha256=proj_shas[tag],
        )
        del p_mod, p_state
        gc.collect()
        torch.cuda.empty_cache()

    del op_full, tr_states_full, dv_states_full, tr_sr_full, dv_sr_full
    gc.collect()
    torch.cuda.empty_cache()

    # 3) Train matched-budget single_timescale_R1 (EXACT same 1,800 steps + Reader-v2 + selected_lambda!)
    op_st = load_operator_arm("single_timescale", root / OP_WEIGHT_FILES["single_timescale"], device)
    tr_st_a = rollout_worlds_bf16(reader, op_st, tr_turns_all, hard_write_thresh=0.5)
    dv_st_a = rollout_worlds_bf16(reader, op_st, dv_turns_all, hard_write_thresh=0.5)
    tr_sr_a = _compute_wire_scan_reads_v3(op_st, tr_examples, tr_st_a, r6_bank, device)
    cal_st = _calibrate_projector_from_train_v3(tr_examples, tr_sr_a, release_lambda=selected_lambda)
    p_st, p_state_st, rep_st = _train_one_projector_v3(
        "single_timescale_R1", "v2", reader, op_st, MAIN_INJECT_LAYERS, cal_st, tr_examples, tr_sr_a,
        dv_examples, dv_st_a, h16_bank,
        steps=main_steps, eval_steps=main_eval, seed=SEED + 500, release_lambda=selected_lambda,
    )
    proj_shas["single_timescale_R1"] = C65.save_weights(root / PROJ_WEIGHT_FILES["single_timescale_R1"], p_state_st)
    reports["single_timescale_R1"] = rep_st
    proj_meta["single_timescale_R1"] = dict(
        op_arm="single_timescale",
        reader_version="v2",
        release_lambda=float(selected_lambda),
        exist_gamma=R66aV2.DEFAULT_EXIST_GAMMA,
        exist_cap=R66aV2.DEFAULT_EXIST_CAP,
        exist_init=R66aV2.DEFAULT_EXIST_INIT,
        inject_layers=list(MAIN_INJECT_LAYERS),
        rel_cap=REL_CAP,
        calibration=cal_st,
        eff_trigger_thresh=rep_st["best_dev"]["dev_trigger_thresh"],
        proj_sha256=proj_shas["single_timescale_R1"],
    )
    del op_st, p_st, p_state_st, tr_st_a, dv_st_a, tr_sr_a
    gc.collect()
    torch.cuda.empty_cache()

    save(
        root / DIAG_WIRE,
        dict(
            selected_release_lambda=selected_lambda,
            lambda_sweep=lambda_sweep,
            R1_ReaderV2_dev=reports["R1_ReaderV2"]["best_dev"],
            R0_ReaderV1_dev=reports["R0_ReaderV1"]["best_dev"],
            single_timescale_R1_dev=reports["single_timescale_R1"]["best_dev"],
        ),
    )
    save(
        root / WIRE_META,
        dict(
            op_sha256=ops_meta["op_sha256"],
            selected_release_lambda=selected_lambda,
            projectors=proj_meta,
            r1_eff_trigger_thresh=proj_meta["R1_ReaderV2"]["eff_trigger_thresh"],
            r0_eff_trigger_thresh=proj_meta["R0_ReaderV1"]["eff_trigger_thresh"],
        ),
    )
    save(
        root / WIRE_REPORT,
        dict(
            selected_release_lambda=selected_lambda,
            lambda_sweep=lambda_sweep,
            n_train_wire=len(tr_examples),
            n_dev_wire=len(dv_examples),
            mode_counts_train=dict(Counter(ex["mode"] for ex in tr_examples)),
            mode_counts_dev=dict(Counter(ex["mode"] for ex in dv_examples)),
            slot_balance_train=tr_sb,
            slot_balance_dev=dv_sb,
            projectors=reports,
            proj_sha256=proj_shas,
            r1_eff_trigger_thresh=proj_meta["R1_ReaderV2"]["eff_trigger_thresh"],
            r0_eff_trigger_thresh=proj_meta["R0_ReaderV1"]["eff_trigger_thresh"],
        ),
    )


# ==============================================================================
# 8. STEP 3 — PHASE EVAL_BLIND (11 ARMS ON sealed_v3 + G1 TRACES + v1/v2 REGS!)
# ==============================================================================
_mirror_wid = V2._mirror_wid


@torch.no_grad()
def _eval_arm_on_cases_v3(
    reader, cases, prompt_bank, op, proj, states_dict, *,
    use_mirror_state=False, force_empty=False, record_tele=False,
    use_existence=True, use_release_scale=True, batch_size=24
):
    device = reader.device
    blank = op.initial(1, device, torch.bfloat16)[0] if op is not None else None
    out_ans = {}
    out_tele = {}

    order = sorted(range(len(cases)), key=lambda i: len(prompt_bank[cases[i]["id"]]))
    for batch_ix in old.chunks(order, batch_size):
        sub = [cases[i] for i in batch_ix]
        prompts = [prompt_bank[c["id"]] for c in sub]
        if proj is not None:
            st_list = []
            for c in sub:
                if force_empty or c["empty"]:
                    st_list.append(blank)
                else:
                    wid = _mirror_wid(c["world"]) if use_mirror_state else c["world"]
                    st_list.append(states_dict[wid].to(device))
            sts = torch.stack(st_list, dim=0)
        else:
            sts = None
        ans, _, tele = online_generate_66a_v3(
            reader, prompts, sts, op, proj, cap=18, record_telemetry=record_tele,
            use_existence=use_existence, use_release_scale=use_release_scale,
        )
        for bi, c in enumerate(sub):
            cid = c["id"]
            out_ans[cid] = ans[bi]["text"]
            if record_tele and tele is not None:
                L_p = len(prompts[bi])
                l_rels = {str(k): float(v[bi, :L_p].max()) for k, v in tele["layer_rel"].items()}
                l_rels_p50 = {str(k): float(v[bi, :L_p].median()) for k, v in tele["layer_rel"].items()}
                cum_max = float(tele["cum_rel_sum"][bi, :L_p].max()) if "cum_rel_sum" in tele else 0.0
                row_t = dict(
                    max_eff_mass=float(tele["max_eff_mass"][bi]),
                    max_g_read=float(tele["g_read"][bi, :L_p].max()),
                    max_f_gate=float(tele["f_gate"][bi, :L_p].max()),
                    layer_rel_max=l_rels,
                    layer_rel_p50=l_rels_p50,
                    cum_rel_sum_max=cum_max,
                )
                if "max_exist_z" in tele:
                    row_t["max_exist_z"] = float(tele["max_exist_z"][bi])
                    row_t["last_exist_z"] = float(tele["exist_z"][bi, L_p - 1])
                if "tau_release" in tele:
                    pk = int(tele["g_read"][bi, :L_p].argmax().item())
                    row_t["pk_tau_sel"] = float(tele["tau_sel"][bi, pk])
                    row_t["pk_tau_release"] = float(tele["tau_release"][bi, pk])
                out_tele[cid] = row_t
    return out_ans, out_tele


def _extract_g1_offline_trace(tk, q_text, ent_known, ent_unseen, tele, raw_text, parsed, hit):
    """Offline-only diagnostic logger extracting per-object (score, tau_sel, tau_release, F, eff) AFTER span-free inference!"""
    kn_first = q_text.index(ent_known) < q_text.index(ent_unseen)
    ordered_cands = [ent_known, ent_unseen] if kn_first else [ent_unseen, ent_known]
    q_ann = annotate_query_tokens(tk, q_text, ordered_cands)
    L_p = len(q_ann["ids"])
    gr = tele["g_read"][0, :L_p]

    def _obj_stats(span_idx):
        s0, s1 = q_ann["spans"][span_idx]
        s0 = max(0, min(s0, L_p - 1))
        s1 = max(s0 + 1, min(s1, L_p))
        pk = s0 + int(gr[s0:s1].argmax().item())
        return dict(
            score=float(tele["score_seq"][0, pk]),
            tau_sel=float(tele["tau_sel"][0, pk]),
            tau_release=float(tele["tau_release"][0, pk]) if "tau_release" in tele else float(tele["tau_sel"][0, pk]),
            F=float(tele["f_gate"][0, pk]),
            eff=float(tele["eff_gate"][0, pk]),
            g_read=float(gr[pk]),
        )

    kn = _obj_stats(0 if kn_first else 1)
    un = _obj_stats(1 if kn_first else 0)
    return dict(
        raw_output=raw_text,
        parsed=parsed,
        hit=int(hit),
        known=kn,
        unseen=un,
        exist_z_last=(float(tele["exist_z"][0, L_p - 1]) if "exist_z" in tele else 0.0),
    )


@torch.no_grad()
def run_g1_sealed_probe_v3(
    reader, op, proj, g1_probes, *, use_existence=True, use_release_scale=True, record_cases=True
):
    """Orthogonalized G1 probe persisting exact raw hit counts AND per-case (known/unseen score, tau_sel, tau_release, F, eff, raw_output)!"""
    device = reader.device
    tk = reader.tk
    ckpts = (1, 2, 4, 8, 32)
    rep_exact_e2e = {str(n): [] for n in ckpts}
    rep_para_e2e = {str(n): [] for n in ckpts}
    rep_score_kn = {str(n): [] for n in ckpts}
    rep_tau_raw_kn = {str(n): [] for n in ckpts}
    rep_tau_rel_kn = {str(n): [] for n in ckpts}
    rep_f_kn = {str(n): [] for n in ckpts}
    rep_eff_kn = {str(n): [] for n in ckpts}
    rev4_e2e, rev4_score_kn, rev4_tau_raw_kn, rev4_tau_rel_kn, rev4_f_kn, rev4_eff_kn = [], [], [], [], [], []
    old_before, old_after = [], []
    per_case_traces = []

    for pr in g1_probes:
        turns_all = [pr["pos_turn"], pr["neg_turn"], *pr["old_turns"]]
        caps = capture_layers_66a(reader, [tk.encode(t, add_special_tokens=False) for t in turns_all], LAYER_SPEC, batch_size=8)
        cap_pos, cap_neg, caps_old = caps[0], caps[1], caps[2:]
        xp, mp = pack_layer_tuples([cap_pos], device)
        xn, mn = pack_layer_tuples([cap_neg], device)

        p_ex = make_prompt_ids(tk, pr["q_exact"])
        p_pa = make_prompt_ids(tk, pr["q_para"])
        p_ol = make_prompt_ids(tk, pr["q_old"])
        ch_new = [pr["ent_new"], pr["ent_new_opp"]]
        ch_old = [pr["ent_old_pos"], pr["ent_old_neg"]]

        st_old = op.initial(1, device, torch.bfloat16)
        for ti, co in enumerate(caps_old):
            if ti > 0:
                st_old = op.advance_turn_age(st_old)
            xo, mo = pack_layer_tuples([co], device)
            st_old, _ = op.update_sequence(st_old, xo, mo, hard_write_thresh=0.5)
        ans_b, _, _ = online_generate_66a_v3(
            reader, [p_ol], st_old, op, proj, cap=16, use_existence=use_existence, use_release_scale=use_release_scale
        )
        old_before.append(int(parse_answer(ans_b[0]["text"], ch_old) == pr["ent_old_pos"]))

        st_mix = op.advance_turn_age(st_old)
        st_mix, _ = op.update_sequence(st_mix, xp, mp, hard_write_thresh=0.5)
        ans_a, _, _ = online_generate_66a_v3(
            reader, [p_ol], st_mix, op, proj, cap=16, use_existence=use_existence, use_release_scale=use_release_scale
        )
        old_after.append(int(parse_answer(ans_a[0]["text"], ch_old) == pr["ent_old_pos"]))

        pr_trace = dict(
            id=pr["id"], ent_new=pr["ent_new"], ent_new_opp=pr["ent_new_opp"],
            ex_known_first=pr.get("ex_known_first"), pa_known_first=pr.get("pa_known_first"),
            by_step={},
        )

        st_r = op.initial(1, device, torch.bfloat16)
        for step_i in range(1, 33):
            if step_i > 1:
                st_r = op.advance_turn_age(st_r)
            st_r, _ = op.update_sequence(st_r, xp, mp, hard_write_thresh=0.5)
            if step_i in ckpts:
                k = str(step_i)
                ans_e, _, tele_e = online_generate_66a_v3(
                    reader, [p_ex], st_r, op, proj, cap=16, record_telemetry=True,
                    use_existence=use_existence, use_release_scale=use_release_scale,
                )
                ans_p, _, tele_p = online_generate_66a_v3(
                    reader, [p_pa], st_r, op, proj, cap=16, record_telemetry=True,
                    use_existence=use_existence, use_release_scale=use_release_scale,
                )
                pe = parse_answer(ans_e[0]["text"], ch_new)
                pp = parse_answer(ans_p[0]["text"], ch_new)
                he = int(pe == pr["ent_new"])
                hp = int(pp == pr["ent_new"])
                rep_exact_e2e[k].append(he)
                rep_para_e2e[k].append(hp)
                tr_e = _extract_g1_offline_trace(tk, pr["q_exact"], pr["ent_new"], pr["ent_new_opp"], tele_e, ans_e[0]["text"], pe, he)
                tr_p = _extract_g1_offline_trace(tk, pr["q_para"], pr["ent_new"], pr["ent_new_opp"], tele_p, ans_p[0]["text"], pp, hp)
                rep_score_kn[k].append(tr_e["known"]["score"])
                rep_tau_raw_kn[k].append(tr_e["known"]["tau_sel"])
                rep_tau_rel_kn[k].append(tr_e["known"]["tau_release"])
                rep_f_kn[k].append(tr_e["known"]["F"])
                rep_eff_kn[k].append(tr_e["known"]["eff"])
                if record_cases:
                    pr_trace["by_step"][k] = dict(exact=tr_e, para=tr_p)

        for _ in range(4):
            st_r = op.advance_turn_age(st_r)
            st_r, _ = op.update_sequence(st_r, xn, mn, hard_write_thresh=0.5)
        ans_rv, _, tele_rv = online_generate_66a_v3(
            reader, [p_ex], st_r, op, proj, cap=16, record_telemetry=True,
            use_existence=use_existence, use_release_scale=use_release_scale,
        )
        prv = parse_answer(ans_rv[0]["text"], ch_new)
        hrv = int(prv == pr["ent_new_opp"])
        rev4_e2e.append(hrv)
        tr_rv = _extract_g1_offline_trace(tk, pr["q_exact"], pr["ent_new"], pr["ent_new_opp"], tele_rv, ans_rv[0]["text"], prv, hrv)
        rev4_score_kn.append(tr_rv["known"]["score"])
        rev4_tau_raw_kn.append(tr_rv["known"]["tau_sel"])
        rev4_tau_rel_kn.append(tr_rv["known"]["tau_release"])
        rev4_f_kn.append(tr_rv["known"]["F"])
        rev4_eff_kn.append(tr_rv["known"]["eff"])
        if record_cases:
            pr_trace["rev4"] = tr_rv
            per_case_traces.append(pr_trace)

    by_step = {
        k: dict(
            n=len(rep_exact_e2e[k]),
            exact_hits=int(sum(rep_exact_e2e[k])),
            exact_acc=float(np.mean(rep_exact_e2e[k])),
            para_hits=int(sum(rep_para_e2e[k])),
            para_acc=float(np.mean(rep_para_e2e[k])),
            known_score_mean=float(np.mean(rep_score_kn[k])),
            known_tau_sel_p50=float(np.median(rep_tau_raw_kn[k])),
            known_tau_release_p50=float(np.median(rep_tau_rel_kn[k])),
            known_F_p50=float(np.median(rep_f_kn[k])),
            known_eff_p50=float(np.median(rep_eff_kn[k])),
        )
        for k in rep_exact_e2e
    }
    old_b_r = float(np.mean(old_before))
    old_a_r = float(np.mean(old_after))
    return dict(
        n_entities=len(g1_probes),
        by_step=by_step,
        after_4_reversals=dict(
            n=len(rev4_e2e),
            hits=int(sum(rev4_e2e)),
            acc=float(np.mean(rev4_e2e)),
            known_score_mean=float(np.mean(rev4_score_kn)),
            known_tau_sel_p50=float(np.median(rev4_tau_raw_kn)),
            known_tau_release_p50=float(np.median(rev4_tau_rel_kn)),
            known_F_p50=float(np.median(rev4_f_kn)),
            known_eff_p50=float(np.median(rev4_eff_kn)),
        ),
        old_topic_before=old_b_r,
        old_topic_before_hits=int(sum(old_before)),
        old_topic_after=old_a_r,
        old_topic_after_hits=int(sum(old_after)),
        old_topic_drop=old_b_r - old_a_r,
        per_case_traces=per_case_traces,
    )


def select_parity_jobs_v3(exam):
    wanted_subtypes = [
        "N1_human_blind", "N1_bow_mixed_pure", "N1_short_entity", "N1_role_swap",
        "N2_drift_rev4", "N2_shock_temp", "N2_shock_unmarked_retain",
        "N3_verified", "N3_anti_shortcut", "N3_unverified",
        "C1_forward", "C1_reverse", "C2_abstain_empty", "C2_abstain_nonempty", "C3_taboo_conflict",
        "FreeForm_K1", "FreeForm_K3", "SameScene_HardDecoy", "IdleChat_K0",
    ]
    jobs = []
    seen = set()
    for st in wanted_subtypes:
        for c in exam["cases"]:
            if c["subtype"] == st and c["id"] not in seen:
                jobs.append(c)
                seen.add(c["id"])
                break
    return jobs


@torch.no_grad()
def run_parity_jobs_66a_v3(reader, op, proj, jobs, states_by_id):
    device = reader.device
    tk = reader.tk
    blank = op.initial(1, device, torch.bfloat16)
    predictions, tensors = {}, {}
    zero_vs_bare_max = 0.0
    s0_delta_max = 0.0
    prompt_eq_all = True

    for row in jobs:
        cid = row["id"]
        st = blank if row["empty"] else states_by_id[cid].unsqueeze(0).to(device)
        prompt = make_prompt_ids(tk, row["q"])
        check("[M]" not in row["q"], "forbidden [M] in prompt")
        bare_ans, bare_logits, _ = online_generate_66a_v3(reader, [prompt], decision=True, cap=18)
        z_ans, z_logits, z_tele = online_generate_66a_v3(
            reader, [prompt], blank, op, proj, decision=True, cap=18, record_telemetry=True
        )
        diff = float((z_logits.float() - bare_logits.float()).abs().max())
        zero_vs_bare_max = max(zero_vs_bare_max, diff)
        if z_tele and "layer_delta_norm" in z_tele:
            for d_t in z_tele["layer_delta_norm"].values():
                s0_delta_max = max(s0_delta_max, float(d_t.abs().max()))
        if z_tele and "max_exist_z" in z_tele:
            s0_delta_max = max(s0_delta_max, float(z_tele["max_exist_z"].abs().max()))
        check(
            z_ans == bare_ans and diff == 0.0
            and torch.equal(z_logits.view(torch.int16), bare_logits.view(torch.int16))
            and s0_delta_max == 0.0,
            f"S=0 bit-exact neutrality violated on {cid}: diff={diff} s0_delta={s0_delta_max}",
        )
        pred_ans, pred_logits, _ = online_generate_66a_v3(reader, [prompt], st, op, proj, decision=True, cap=18)
        predictions[cid] = pred_ans[0]
        tensors[cid] = pred_logits.cpu().contiguous().clone()
        tensors[cid + "/zero"] = z_logits.cpu().contiguous().clone()

    return predictions, tensors, zero_vs_bare_max, s0_delta_max, prompt_eq_all


def phase_eval_blind(root, reader, smoke):
    """Phase 4: Evaluate ALL 11 arms on sealed_v3 + G1 traces + read-only frozen sealed_v1_reg & sealed_v2_reg!"""
    device = reader.device
    tk = reader.tk
    exam = read(root / PUBLIC)
    wire_meta = read(root / WIRE_META)
    hidden = reader.model.config.hidden_size

    all_cases = exam["cases"]
    state_cases = [c for c in all_cases if c["suite"] == "state"]
    state_and_as = [c for c in all_cases if c["suite"] in ("state", "n3_anti_shortcut")]
    st_arm_cases = [c for c in all_cases if c["suite"] in ("state", "n3_anti_shortcut", "n3_unverified") or c["bank"] in ("C1_forward", "C1_reverse", "C2_abstain")]
    reset_cases = [c for c in all_cases if c["suite"] in ("state", "n3_anti_shortcut") or c["bank"] == "C2_abstain"]
    donor_cases = [c for c in all_cases if c["suite"] in ("state", "n3_anti_shortcut") or c["bank"] in ("C1_reverse", "C1_forward")]
    prompt_bank = {c["id"]: make_prompt_ids(tk, c["q"]) for c in all_cases}

    arms_answers = {}
    arms_telemetry = {}
    g1_probes_by_arm = {}

    # 1) Load Full_SpanFree_66a_v3 operator + R1_ReaderV2 + R0_ReaderV1!
    t0 = time.perf_counter()
    op_full = load_operator_arm("Full_SpanFree_66a_v3", root / OP_WEIGHT_FILES["Full_SpanFree_66a_v3"], device)
    proj_r1 = load_projector_v3_from_meta("R1_ReaderV2", wire_meta, root, device, hidden)
    proj_r0 = load_projector_v3_from_meta("R0_ReaderV1", wire_meta, root, device, hidden)
    states_full = rollout_worlds_bf16(reader, op_full, exam["worlds"], hard_write_thresh=0.5)
    print(f"[eval_blind_v3] rolled out {len(states_full)} sealed_v3 BF16 states in {time.perf_counter()-t0:.1f}s", flush=True)

    # 1a) R1_ReaderV2 (primary)
    t1 = time.perf_counter()
    arms_answers["R1_ReaderV2"], arms_telemetry["R1_ReaderV2"] = _eval_arm_on_cases_v3(
        reader, all_cases, prompt_bank, op_full, proj_r1, states_full, record_tele=True,
        use_existence=True, use_release_scale=True,
    )
    print(f"[eval_blind_v3] R1_ReaderV2 evaluated {len(all_cases)} cases in {time.perf_counter()-t1:.1f}s", flush=True)

    # 1b) R0_ReaderV1 (matched-budget control!)
    t2 = time.perf_counter()
    arms_answers["R0_ReaderV1"], arms_telemetry["R0_ReaderV1"] = _eval_arm_on_cases_v3(
        reader, all_cases, prompt_bank, op_full, proj_r0, states_full, record_tele=True,
    )
    print(f"[eval_blind_v3] R0_ReaderV1 evaluated {len(all_cases)} cases in {time.perf_counter()-t2:.1f}s", flush=True)

    # 1c) R1_no_exist (zero-training inference ablation: use_existence=False!)
    t2b = time.perf_counter()
    arms_answers["R1_no_exist"], arms_telemetry["R1_no_exist"] = _eval_arm_on_cases_v3(
        reader, all_cases, prompt_bank, op_full, proj_r1, states_full, record_tele=True,
        use_existence=False, use_release_scale=True,
    )
    print(f"[eval_blind_v3] R1_no_exist evaluated {len(all_cases)} cases in {time.perf_counter()-t2b:.1f}s", flush=True)

    # 1d) R1_raw_tau (zero-training inference ablation: use_release_scale=False!)
    t2c = time.perf_counter()
    arms_answers["R1_raw_tau"], arms_telemetry["R1_raw_tau"] = _eval_arm_on_cases_v3(
        reader, all_cases, prompt_bank, op_full, proj_r1, states_full, record_tele=True,
        use_existence=True, use_release_scale=False,
    )
    print(f"[eval_blind_v3] R1_raw_tau evaluated {len(all_cases)} cases in {time.perf_counter()-t2c:.1f}s", flush=True)

    # 2) zero_mem, state_reset, donor_swap, feedback_shuffle
    t3 = time.perf_counter()
    arms_answers["zero_mem"], _ = _eval_arm_on_cases_v3(reader, all_cases, prompt_bank, None, None, None)
    arms_answers["state_reset"], _ = _eval_arm_on_cases_v3(
        reader, reset_cases, prompt_bank, op_full, proj_r1, states_full, force_empty=True
    )
    arms_answers["donor_swap"], _ = _eval_arm_on_cases_v3(
        reader, donor_cases, prompt_bank, op_full, proj_r1, states_full, use_mirror_state=True
    )
    shuf_wids = {c["world"] for c in state_and_as}
    states_shuf = rollout_feedback_shuffle_states(
        reader, op_full, {w: exam["worlds"][w] for w in shuf_wids}, seed=SEED + 888
    )
    arms_answers["feedback_shuffle"], _ = _eval_arm_on_cases_v3(
        reader, state_and_as, prompt_bank, op_full, proj_r1, states_shuf
    )
    print(f"[eval_blind_v3] zero/reset/donor/shuffle done in {time.perf_counter()-t3:.1f}s", flush=True)
    del states_shuf
    gc.collect()

    # 3) Orthogonalized G1 probe WITH full per-case traces for R1_ReaderV2, R0_ReaderV1, R1_raw_tau!
    t_g1 = time.perf_counter()
    g1_probes_by_arm["R1_ReaderV2"] = run_g1_sealed_probe_v3(
        reader, op_full, proj_r1, exam["g1_probes"], use_existence=True, use_release_scale=True, record_cases=True
    )
    g1_probes_by_arm["R0_ReaderV1"] = run_g1_sealed_probe_v3(
        reader, op_full, proj_r0, exam["g1_probes"], record_cases=True
    )
    g1_probes_by_arm["R1_raw_tau"] = run_g1_sealed_probe_v3(
        reader, op_full, proj_r1, exam["g1_probes"], use_existence=True, use_release_scale=False, record_cases=True
    )
    print(
        f"[eval_blind_v3] G1 probes done in {time.perf_counter()-t_g1:.1f}s | "
        f"R1 rep32(ex/pa)={g1_probes_by_arm['R1_ReaderV2']['by_step']['32']['exact_hits']}/{g1_probes_by_arm['R1_ReaderV2']['by_step']['32']['para_hits']} "
        f"rev4={g1_probes_by_arm['R1_ReaderV2']['after_4_reversals']['hits']}/{g1_probes_by_arm['R1_ReaderV2']['after_4_reversals']['n']} | "
        f"R0 rev4={g1_probes_by_arm['R0_ReaderV1']['after_4_reversals']['hits']}/{g1_probes_by_arm['R0_ReaderV1']['after_4_reversals']['n']} | "
        f"raw_tau rev4={g1_probes_by_arm['R1_raw_tau']['after_4_reversals']['hits']}/{g1_probes_by_arm['R1_raw_tau']['after_4_reversals']['n']}",
        flush=True,
    )
    del proj_r0
    gc.collect()

    # 4) Hot parity capture on R1_ReaderV2
    jobs = select_parity_jobs_v3(exam)
    parity_states = {
        r["id"]: (op_full.initial(1, "cpu")[0].contiguous().clone() if r["empty"] else states_full[r["world"]].cpu().contiguous().clone())
        for r in jobs
    }
    hot_ev, hot_tensors, hot_zero_bare_max, hot_s0_delta_max, hot_prompt_eq = run_parity_jobs_66a_v3(
        reader, op_full, proj_r1, jobs, parity_states
    )
    save(root / PARITY_JOBS, jobs)
    save_file(parity_states, str(root / STATES))
    save_file(hot_tensors, str(root / HOT))
    del states_full, parity_states, hot_tensors
    gc.collect()

    # 5) TWO Frozen Historical Regressions (Read-Only): sealed_v1_reg AND sealed_v2_reg!
    def _run_hist_reg(reg_tag, exam_path, expected_sha):
        t_r = time.perf_counter()
        check(sha(exam_path) == expected_sha, f"{reg_tag} exam seal mismatch")
        ex_old = read(exam_path)
        if smoke:
            c_old = ex_old["cases"][:48]
            w_old = {w: ex_old["worlds"][w] for w in {c["world"] for c in c_old}}
            g1_old = ex_old["g1_probes"][:2]
        else:
            c_old = ex_old["cases"]
            w_old = ex_old["worlds"]
            g1_old = ex_old["g1_probes"]
        p_old = {c["id"]: make_prompt_ids(tk, c["q"]) for c in c_old}
        st_old = rollout_worlds_bf16(reader, op_full, w_old, hard_write_thresh=0.5)
        ans_old, tele_old = _eval_arm_on_cases_v3(reader, c_old, p_old, op_full, proj_r1, st_old, record_tele=True)
        g1_res = run_g1_sealed_probe_v3(reader, op_full, proj_r1, g1_old, record_cases=False)
        print(f"[eval_blind_v3] {reg_tag} evaluated {len(c_old)} cases in {time.perf_counter()-t_r:.1f}s", flush=True)
        del st_old
        gc.collect()
        return dict(exam_sha256=expected_sha, n_cases=len(c_old), answers=ans_old, telemetry=tele_old, g1_probe=g1_res)

    v1_reg_raw = _run_hist_reg("sealed_v1_reg", OLD66A_V1 / "cold_input/exam.json", PIN_V1_EXAM)
    v2_reg_raw = _run_hist_reg("sealed_v2_reg", OLD66A_V2 / "cold_input/exam_v2.json", PIN_V2_EXAM)

    del op_full, proj_r1
    gc.collect()
    torch.cuda.empty_cache()

    # 6) Matched-budget single_timescale_R1 ablation (+ G1 probe!)
    t_st = time.perf_counter()
    op_st = load_operator_arm("single_timescale", root / OP_WEIGHT_FILES["single_timescale"], device)
    proj_st = load_projector_v3_from_meta("single_timescale_R1", wire_meta, root, device, hidden)
    need_wids = {c["world"] for c in st_arm_cases}
    st_st = rollout_worlds_bf16(reader, op_st, {w: exam["worlds"][w] for w in need_wids}, hard_write_thresh=0.5)
    arms_answers["single_timescale_R1"], _ = _eval_arm_on_cases_v3(
        reader, st_arm_cases, prompt_bank, op_st, proj_st, st_st
    )
    g1_probes_by_arm["single_timescale_R1"] = run_g1_sealed_probe_v3(
        reader, op_st, proj_st, exam["g1_probes"], record_cases=False
    )
    print(f"[eval_blind_v3] single_timescale_R1 evaluated {len(st_arm_cases)} cases + G1 in {time.perf_counter()-t_st:.1f}s", flush=True)
    del op_st, proj_st, st_st
    gc.collect()
    torch.cuda.empty_cache()

    # 7) full_off (in-context upper bound on sealed_v3 state + N3_anti_shortcut)
    tf = time.perf_counter()
    fo_prompts = [
        (c["id"], make_prompt_ids(tk, c["q"], "\n".join(exam["worlds"][c["world"]])))
        for c in state_and_as
    ]
    fo_ans = {}
    for batch in old.chunks(sorted(fo_prompts, key=lambda x: len(x[1])), 12):
        ans, _, _ = online_generate_66a_v3(reader, [x[1] for x in batch], cap=18)
        for (cid, _), a in zip(batch, ans, strict=True):
            fo_ans[cid] = a["text"]
    arms_answers["full_off"] = fo_ans
    print(f"[eval_blind_v3] full_off evaluated {len(state_and_as)} cases in {time.perf_counter()-tf:.1f}s", flush=True)

    # 8) Fair <= 256 KiB valence_char_6gram_256k baseline (pure CPU)
    c6 = ValenceChar6Gram256k.from_dict(read(root / CHAR6_MODEL))
    c6_mems = {wid: c6.rollout_world(turns) for wid, turns in exam["worlds"].items()}
    c6_ans = {}
    for c in all_cases:
        if c["suite"] not in ("state", "n3_anti_shortcut", "n3_unverified", "ab_swap") and c["bank"] != "FreeForm_K2":
            continue
        mem = c6_mems[c["world"]]
        cands = [x for x in c["choices"] if x != ABSTAIN_STR]
        if c["allow_abstain"] and float(np.abs(mem).max()) < 1e-4:
            c6_ans[c["id"]] = ABSTAIN_STR
        else:
            scores = [c6.score_candidate(mem, ch) for ch in cands]
            c6_ans[c["id"]] = cands[int(np.argmax(scores))]
    arms_answers["valence_char_6gram_256k"] = c6_ans

    save(
        root / EVAL_BLIND,
        dict(
            arms_answers=arms_answers,
            arms_telemetry=arms_telemetry,
            g1_probe=g1_probes_by_arm["R1_ReaderV2"],
            g1_probes_by_arm=g1_probes_by_arm,
            sealed_v1_reg=v1_reg_raw,
            sealed_v2_reg=v2_reg_raw,
            hot=hot_ev,
            hot_zero_vs_bare_max_abs=hot_zero_bare_max,
            hot_s0_delta_max_abs=hot_s0_delta_max,
            hot_prompt_equals_zero_mem=hot_prompt_eq,
            parity_count=len(jobs),
        ),
    )


# ==============================================================================
# 9. PHASE COLD_VERIFY (FRESH SUBPROCESS RELOAD, 12-TENSOR PREFIX INVARIANCE!)
# ==============================================================================
@torch.no_grad()
def phase_cold_verify(root, reader):
    device = reader.device
    tk = reader.tk
    wire_meta = read(root / WIRE_META)
    jobs = read(root / PARITY_JOBS)
    exam = read(root / PUBLIC)

    op = load_operator_arm("Full_SpanFree_66a_v3", root / OP_WEIGHT_FILES["Full_SpanFree_66a_v3"], device)
    proj = load_projector_v3_from_meta("R1_ReaderV2", wire_meta, root, device, reader.model.config.hidden_size)
    states = load_file(str(root / STATES))
    check(
        all(x.dtype == torch.bfloat16 and tuple(x.shape) == O66.STATE_SHAPE for x in states.values()),
        "cold state tensor geometry mismatch",
    )

    preds, tensors, zero_vs_bare_max, s0_delta_max, prompt_eq_all = run_parity_jobs_66a_v3(
        reader, op, proj, jobs, states
    )
    save_file(tensors, str(root / COLD))

    # Strict end-to-end frozen-Qwen3 causal prefix invariance across ALL 12 tensors (including tau_release & exist_z!)
    job0 = next(j for j in jobs if not j["empty"] and j["k_cand"] == 2)
    st0 = states[job0["id"]].unsqueeze(0).to(device)
    p1 = make_prompt_ids(tk, job0["q"])
    L_pre = max(12, len(p1) - 10)
    suffix_alt = tk.encode("或者改挑完全无关的另一套方案并追加更长的无关测试后缀文本结束？", add_special_tokens=False)
    p2_same = p1[:L_pre] + suffix_alt[:len(p1) - L_pre]
    check(len(p2_same) == len(p1) and p2_same[L_pre:] != p1[L_pre:], "prefix invariance suffix setup")

    c1 = capture_layers_66a(reader, [p1], LAYER_SPEC, batch_size=1)[0]
    c2 = capture_layers_66a(reader, [p2_same], LAYER_SPEC, batch_size=1)[0]
    x1, m1 = pack_layer_tuples([c1], device)
    x2, m2 = pack_layer_tuples([c2], device)
    sc1 = op.scan_sequence(x1, m1)
    sc2 = op.scan_sequence(x2, m2)

    _, _, tele1 = online_generate_66a_v3(reader, [p1], st0, op, proj, cap=1, record_telemetry=True)
    _, _, tele2 = online_generate_66a_v3(reader, [p2_same], st0, op, proj, cap=1, record_telemetry=True)
    prefix_diffs = dict(
        r_seq=float((sc1["r_seq"][:, :L_pre] - sc2["r_seq"][:, :L_pre]).abs().max()),
        v_seq=float((sc1["v_seq"][:, :L_pre] - sc2["v_seq"][:, :L_pre]).abs().max()),
        g_write=float((sc1["g_write"][:, :L_pre] - sc2["g_write"][:, :L_pre]).abs().max()),
        g_read=float((sc1["g_read"][:, :L_pre] - sc2["g_read"][:, :L_pre]).abs().max()),
        tau_sel=float((tele1["tau_sel"][:, :L_pre] - tele2["tau_sel"][:, :L_pre]).abs().max()),
        tau_release=float((tele1["tau_release"][:, :L_pre] - tele2["tau_release"][:, :L_pre]).abs().max()),
        F_t=float((tele1["f_gate"][:, :L_pre] - tele2["f_gate"][:, :L_pre]).abs().max()),
        eff_gate=float((tele1["eff_gate"][:, :L_pre] - tele2["eff_gate"][:, :L_pre]).abs().max()),
        exist_z=float((tele1["exist_z"][:, :L_pre] - tele2["exist_z"][:, :L_pre]).abs().max()),
    )
    for l_id in proj.inject_layers:
        d1 = tele1["layer_delta_norm"][l_id][:, :L_pre]
        d2 = tele2["layer_delta_norm"][l_id][:, :L_pre]
        prefix_diffs[f"delta_L{l_id}"] = float((d1 - d2).abs().max())
    check(all(v == 0.0 for v in prefix_diffs.values()), f"prefix invariance violated: {prefix_diffs}")

    st_noop = op.update_event(st0, sc1["r_seq"][:, 0], sc1["v_seq"][:, 0], torch.zeros(1, device=device))
    noop_bit_exact = bool(torch.equal(st_noop.view(torch.int16), st0.view(torch.int16)))
    noop_max_abs = float((st_noop.float() - st0.float()).abs().max())
    check(noop_bit_exact and noop_max_abs == 0.0, "q_t == 0 bit-exact no-op failed")

    st_age = op.update_event(op.initial(1, device, torch.bfloat16), sc1["r_seq"][:, 0], sc1["v_seq"][:, 0], torch.ones(1, device=device))
    for _ in range(1024):
        st_age = op.advance_turn_age(st_age)
    age_1024 = float(op.decode_age(st_age)[0, 0])
    st_stab = op.initial(1, device, torch.bfloat16)
    one_q = torch.ones(1, device=device)
    finite_all = True
    max_mat = 0.0
    for k_i in range(1024):
        pos_k = k_i % L_pre
        st_stab = op.advance_turn_age(st_stab)
        st_stab = op.update_event(st_stab, sc1["r_seq"][:, pos_k], sc1["v_seq"][:, pos_k], one_q)
        finite_all = finite_all and bool(torch.isfinite(st_stab).all())
        max_mat = max(max_mat, float(st_stab[:, :, :, :O66.WIDTH, :].abs().max()))
    stab_1024 = dict(
        events=1024,
        finite=finite_all,
        state_max_abs=max_mat,
        age_decoded_1024=age_1024,
        age_exact_1024=(age_1024 == 1024.0),
        state_bytes=int(st_stab[0].numel() * st_stab.element_size()),
        passed=bool(finite_all and max_mat < 2.0 and age_1024 == 1024.0 and int(st_stab[0].numel() * st_stab.element_size()) == O66.STATE_BYTES),
    )
    check(stab_1024["passed"], f"1024 stability failed: {stab_1024}")

    sample_w = job0["world"]
    sample_turns = exam["worlds"][sample_w]
    _ = capture_layers_66a(reader, [tk.encode(sample_turns[0], add_special_tokens=False)], LAYER_SPEC, batch_size=1)
    _ = online_generate_66a_v3(reader, [p1], st0, op, proj, cap=12)
    torch.cuda.synchronize()
    t_wr = []
    for t_txt in sample_turns:
        t_s = time.perf_counter()
        cap_t = capture_layers_66a(reader, [tk.encode(t_txt, add_special_tokens=False)], LAYER_SPEC, batch_size=1)[0]
        xt, mt = pack_layer_tuples([cap_t], device)
        _, _ = op.update_sequence(op.initial(1, device, torch.bfloat16), xt, mt, hard_write_thresh=0.5)
        torch.cuda.synchronize()
        t_wr.append((time.perf_counter() - t_s) * 1000.0)
    t_rd_bare, t_rd_mem = [], []
    for _ in range(5):
        t_s = time.perf_counter()
        _ = online_generate_66a_v3(reader, [p1], cap=12)
        torch.cuda.synchronize()
        t_rd_bare.append((time.perf_counter() - t_s) * 1000.0)
        t_s = time.perf_counter()
        _ = online_generate_66a_v3(reader, [p1], st0, op, proj, cap=12)
        torch.cuda.synchronize()
        t_rd_mem.append((time.perf_counter() - t_s) * 1000.0)

    profile = dict(
        batch1_write_turn_ms_median=float(np.median(t_wr)),
        batch1_read_bare_ms_median=float(np.median(t_rd_bare)),
        batch1_read_spanfree_ms_median=float(np.median(t_rd_mem)),
        batch1_read_overhead_ms=float(np.median(t_rd_mem) - np.median(t_rd_bare)),
        state_bytes=O66.STATE_BYTES,
        op_file_bytes=int((root / OP_WEIGHT_FILES["Full_SpanFree_66a_v3"]).stat().st_size),
        proj_file_bytes=int((root / PROJ_WEIGHT_FILES["R1_ReaderV2"]).stat().st_size),
        states_file_bytes=int((root / STATES).stat().st_size),
    )

    save(
        root / "cold.json",
        dict(
            predictions=preds,
            count=len(preds),
            zero_vs_bare_max_abs=zero_vs_bare_max,
            s0_delta_max_abs=s0_delta_max,
            prompt_equals_zero_mem=prompt_eq_all,
            prefix_invariance=prefix_diffs,
            prefix_exact_zero=all(v == 0.0 for v in prefix_diffs.values()),
            noop_bit_exact=noop_bit_exact,
            noop_max_abs=noop_max_abs,
            stability_1024=stab_1024,
            profile=profile,
        ),
    )


# ==============================================================================
# 10. PHASE SCORE (10,000-DRAW CLUSTER BOOTSTRAP, G0-G7, R0/R1, v1/v2 REGS!)
# ==============================================================================
exact_cold_66a = V2.exact_cold_66a
world_clustered_bootstrap = V2.world_clustered_bootstrap
_acc_and_pair_both = V2._acc_and_pair_both
_paired_cf_joint = V2._paired_cf_joint


def build_case_table_66a_v3(exam, labels, ev_blind):
    arms_ans = ev_blind["arms_answers"]
    tele_r1 = ev_blind["arms_telemetry"]["R1_ReaderV2"]
    tele_r0 = ev_blind["arms_telemetry"]["R0_ReaderV1"]
    tele_noex = ev_blind["arms_telemetry"]["R1_no_exist"]
    tele_rawt = ev_blind["arms_telemetry"]["R1_raw_tau"]

    table = []
    for c in exam["cases"]:
        cid = c["id"]
        lab = labels[cid]
        gold = lab["answer"]
        hits, parsed, invalid = {}, {}, {}
        for arm in ALL_ARMS:
            if cid not in arms_ans.get(arm, {}):
                continue
            raw_txt = arms_ans[arm][cid]
            if c["k_cand"] == 0:
                parsed[arm] = raw_txt
                continue
            p = parse_answer(raw_txt, c["choices"], allow_abstain=c["allow_abstain"], k_cand=c["k_cand"])
            parsed[arm] = p
            invalid[arm] = int(p == "__INVALID__")
            ref = lab["donor_answer"] if (arm == "donor_swap" and lab["donor_answer"] is not None) else gold
            hits[arm] = int(p == ref)
        table.append(dict(
            id=cid, suite=c["suite"], bank=c["bank"], subtype=c["subtype"],
            world=c["world"], cluster=lab["cluster"], mirror=lab["mirror"],
            k_cand=c["k_cand"], empty=c["empty"], allow_abstain=c["allow_abstain"],
            fluke_turn=lab.get("fluke_turn"),
            paired_cf_id=lab.get("paired_cf_id"),
            gold=gold, donor_gold=lab["donor_answer"],
            hits=hits, parsed=parsed, invalid=invalid,
            tele_r1=tele_r1.get(cid),
            tele_r0=tele_r0.get(cid),
            tele_noex=tele_noex.get(cid),
            tele_rawt=tele_rawt.get(cid),
        ))
    return table


def _score_hist_regression_v3(reg_key, exam_path, labels_path, old_result_path, old_arm_name, expected_exam_sha, expected_labels_sha, ev_blind, thresh):
    """Score R1_ReaderV2 cleanly on read-only frozen sealed_v1_reg or sealed_v2_reg for apples-to-apples v1 -> v2 -> v3 progression!"""
    check(sha(exam_path) == expected_exam_sha, f"{reg_key} exam seal mismatch")
    check(sha(labels_path) == expected_labels_sha, f"{reg_key} labels seal mismatch")
    ex_old = read(exam_path)
    lab_old = read(labels_path)
    old_res = read(old_result_path)
    reg_raw = ev_blind[reg_key]
    ans_new = reg_raw["answers"]
    tele_new = reg_raw["telemetry"]

    by_grp = defaultdict(list)
    idle_eff = []
    c2_ne_fa = []
    for c in ex_old["cases"]:
        cid = c["id"]
        if cid not in ans_new:
            continue
        if c["k_cand"] == 0:
            if cid in tele_new:
                idle_eff.append(tele_new[cid]["max_eff_mass"])
            continue
        p = parse_answer(ans_new[cid], c["choices"], allow_abstain=c["allow_abstain"], k_cand=c["k_cand"])
        hit = int(p == lab_old[cid]["answer"])
        by_grp[c["bank"]].append(hit)
        by_grp[c["subtype"]].append(hit)
        if c["suite"] == "state":
            by_grp["state_N1_N3"].append(hit)
        if c["subtype"] == "C2_abstain_nonempty":
            c2_ne_fa.append(int(p == ABSTAIN_STR))

    v3_on_old = {k: dict(n=len(v), hits=int(sum(v)), acc=float(np.mean(v))) for k, v in sorted(by_grp.items())}
    macro_v3 = float(np.mean([v3_on_old[b]["acc"] for b in ("N1", "N2", "N3")])) if all(b in v3_on_old for b in ("N1", "N2", "N3")) else None
    macro_old = old_res["macro_n1_n3"][old_arm_name]
    old_m = old_res["metrics"]

    comparison = {}
    for k in (
        "state_N1_N3", "N1", "N1_human_blind", "N1_bow_mixed", "N1_bow_mixed_pure", "N1_short_entity", "N1_role_swap",
        "N2", "N2_drift_rev4", "N2_shock_all", "N2_shock_temp", "N2_shock_unmarked_retain", "N2_unchanged",
        "N3", "N3_unverified", "C1_reverse", "C2_abstain_empty", "C2_abstain_nonempty",
        "C3_taboo_all", "C3_taboo_conflict", "AB_swap", "SameScene_HardDecoy",
    ):
        old_val = old_m[k][old_arm_name]["acc"] if (k in old_m and old_arm_name in old_m[k]) else None
        if k == "N2_shock_all":
            vals = by_grp["N2_shock_temp"] + by_grp["N2_shock_unmarked_retain"] + by_grp["N2_shock_unmarked_recover"]
            new_val = float(np.mean(vals)) if vals else None
            new_n = len(vals)
        elif k == "C3_taboo_all":
            vals = by_grp["C3_taboo"]
            new_val = float(np.mean(vals)) if vals else None
            new_n = len(vals)
        else:
            new_val = v3_on_old[k]["acc"] if k in v3_on_old else None
            new_n = v3_on_old[k]["n"] if k in v3_on_old else 0
        if old_val is not None and new_val is not None:
            comparison[k] = dict(old_acc=old_val, v3_acc=new_val, delta=new_val - old_val, n=new_n)

    return dict(
        exam_sha256=expected_exam_sha,
        labels_sha256=expected_labels_sha,
        n_evaluated=reg_raw["n_cases"],
        macro_n1_n3_old=macro_old,
        macro_n1_n3_v3=macro_v3,
        macro_delta=(macro_v3 - macro_old) if macro_v3 is not None else None,
        idle_false_trigger_rate=(float(np.mean([x > thresh for x in idle_eff])) if idle_eff else None),
        valid_false_abstain=(float(np.mean(c2_ne_fa)) if c2_ne_fa else None),
        valid_false_abstain_raw=(f"{int(sum(c2_ne_fa))}/{len(c2_ne_fa)}" if c2_ne_fa else "0/0"),
        g1_probe_v3=reg_raw["g1_probe"],
        by_group=v3_on_old,
        comparison_vs_old=comparison,
    )


def compute_report_66a_v3(root, protocol, exam, table, ev_blind, cold_summary, wire_meta, ops_meta, diag_ops, wire_rep, diag_wire):
    by_id = {r["id"]: r for r in table}

    groups = {
        "state_N1_N3": [r for r in table if r["suite"] == "state"],
        "N1": [r for r in table if r["bank"] == "N1"],
        "N1_human_blind": [r for r in table if r["subtype"] == "N1_human_blind"],
        "N1_bow_mixed_pure": [r for r in table if r["subtype"] == "N1_bow_mixed_pure"],
        "N1_short_entity": [r for r in table if r["subtype"] == "N1_short_entity"],
        "N1_role_swap": [r for r in table if r["subtype"] == "N1_role_swap"],
        "N2": [r for r in table if r["bank"] == "N2"],
        "N2_drift_rev2": [r for r in table if r["subtype"] == "N2_drift_rev2"],
        "N2_drift_rev4": [r for r in table if r["subtype"] == "N2_drift_rev4"],
        "N2_shock_all": [r for r in table if r["subtype"].startswith("N2_shock")],
        "N2_shock_temp": [r for r in table if r["subtype"] == "N2_shock_temp"],
        "N2_shock_unmarked_retain": [r for r in table if r["subtype"] == "N2_shock_unmarked_retain"],
        "N2_shock_unmarked_recover": [r for r in table if r["subtype"] == "N2_shock_unmarked_recover"],
        "N2_unchanged": [r for r in table if r["subtype"] == "N2_unchanged"],
        "N3": [r for r in table if r["bank"] == "N3"],
        "N3_anti_shortcut": [r for r in table if r["bank"] == "N3_anti_shortcut"],
        "N3_unverified": [r for r in table if r["bank"] == "N3_unverified"],
        "C1_forward": [r for r in table if r["bank"] == "C1_forward"],
        "C1_reverse": [r for r in table if r["bank"] == "C1_reverse"],
        "C2_abstain_all": [r for r in table if r["bank"] == "C2_abstain"],
        "C2_abstain_empty": [r for r in table if r["subtype"] == "C2_abstain_empty"],
        "C2_abstain_nonempty": [r for r in table if r["subtype"] == "C2_abstain_nonempty"],
        "C3_taboo_all": [r for r in table if r["bank"] == "C3_taboo"],
        "C3_taboo_conflict": [r for r in table if r["subtype"] == "C3_taboo_conflict"],
        "C3_taboo_aligned": [r for r in table if r["subtype"] == "C3_taboo_aligned"],
        "AB_swap": [r for r in table if r["bank"] == "AB_swap"],
        "FreeForm_K1": [r for r in table if r["bank"] == "FreeForm_K1"],
        "FreeForm_K2": [r for r in table if r["bank"] == "FreeForm_K2"],
        "FreeForm_K3": [r for r in table if r["bank"] == "FreeForm_K3"],
        "SameScene_HardDecoy": [r for r in table if r["bank"] == "SameScene_HardDecoy"],
    }

    metrics = {}
    for gname, rows in groups.items():
        metrics[gname] = {}
        for arm in ALL_ARMS:
            st = _acc_and_pair_both(rows, arm, by_id)
            if st["n"] > 0:
                metrics[gname][arm] = st

    macro_n1_n3 = {}
    for arm in ALL_ARMS:
        vals = [metrics[b][arm]["acc"] for b in ("N1", "N2", "N3") if arm in metrics[b]]
        if len(vals) == 3:
            macro_n1_n3[arm] = float(np.mean(vals))

    n3_wq = [(c["world"], c["q"]) for c in exam["cases"] if c["bank"] == "N3"]
    n3_zero_duplicates = (len(n3_wq) == len(set(n3_wq)))
    n3_fluke_breakdown = {}
    for ft in range(7):
        ft_rows = [r for r in groups["N3"] if r.get("fluke_turn") == ft]
        if ft_rows:
            n3_fluke_breakdown[str(ft)] = {
                arm: _acc_and_pair_both(ft_rows, arm, by_id)
                for arm in ("R1_ReaderV2", "R0_ReaderV1", "single_timescale_R1", "zero_mem", "valence_char_6gram_256k")
                if all(arm in r["hits"] for r in ft_rows)
            }

    true_fwd_rev_joint = {
        arm: _paired_cf_joint(groups["C1_forward"], arm, by_id)
        for arm in ("R1_ReaderV2", "R0_ReaderV1", "R1_no_exist", "R1_raw_tau", "single_timescale_R1", "zero_mem")
    }
    true_empty_nonempty_joint = {
        arm: _paired_cf_joint(groups["C2_abstain_nonempty"], arm, by_id)
        for arm in ("R1_ReaderV2", "R0_ReaderV1", "R1_no_exist", "R1_raw_tau", "single_timescale_R1", "zero_mem")
    }

    # 10,000-draw world-clustered paired bootstrap contrasts!
    contrast_pairs = [
        ("R1_ReaderV2", "R0_ReaderV1"),
        ("R1_ReaderV2", "R1_no_exist"),
        ("R1_ReaderV2", "R1_raw_tau"),
        ("R1_ReaderV2", "single_timescale_R1"),
        ("R1_ReaderV2", "zero_mem"),
        ("R1_ReaderV2", "feedback_shuffle"),
        ("R1_ReaderV2", "valence_char_6gram_256k"),
        ("R1_ReaderV2", "full_off"),
        ("R1_ReaderV2", "state_reset"),
    ]
    contrasts = {}
    for gname in (
        "state_N1_N3", "N1", "N1_human_blind", "N1_role_swap", "N2",
        "N2_shock_all", "N2_shock_unmarked_retain", "N2_drift_rev4",
        "N3", "N3_anti_shortcut", "C1_reverse", "C2_abstain_nonempty",
    ):
        contrasts[gname] = {}
        for a, b in contrast_pairs:
            res = world_clustered_bootstrap(groups[gname], a, b)
            if res is not None:
                contrasts[gname][f"{a} - {b}"] = res

    def _trigger_stats_v3(tele_key, arm_label, thresh):
        idle_rows = [r for r in table if r["bank"] == "IdleChat_K0"]
        decoy_rows = groups["SameScene_HardDecoy"]
        valid_rows = groups["state_N1_N3"] + groups["C2_abstain_nonempty"]
        idle_eff = [r[tele_key]["max_eff_mass"] for r in idle_rows if r[tele_key] is not None]
        dec_eff = [r[tele_key]["max_eff_mass"] for r in decoy_rows if r[tele_key] is not None]
        val_eff = [r[tele_key]["max_eff_mass"] for r in valid_rows if r[tele_key] is not None]
        idle_exz = [r[tele_key].get("max_exist_z", 0.0) for r in idle_rows if r[tele_key] is not None]
        val_exz = [r[tele_key].get("max_exist_z", 0.0) for r in valid_rows if r[tele_key] is not None]
        dec_exz = [r[tele_key].get("max_exist_z", 0.0) for r in decoy_rows if r[tele_key] is not None]

        by_layer_max = defaultdict(list)
        cum_max_list = []
        for r in valid_rows:
            t = r[tele_key]
            if not t:
                continue
            for lid, mv in t["layer_rel_max"].items():
                by_layer_max[lid].append(mv)
            cum_max_list.append(t["cum_rel_sum_max"])

        idle_exact_match = float(np.mean([
            int(r["parsed"].get(arm_label, "") == r["parsed"].get("zero_mem", ""))
            for r in idle_rows
        ])) if idle_rows else 0.0
        ft_hits = sum(int(x > thresh) for x in idle_eff)
        idle_max_val = max(idle_eff) if idle_eff else 0.0
        val_le_idle_cnt = sum(int(x <= idle_max_val) for x in val_eff)
        return dict(
            note="eff_trigger_thresh is a dev-calibrated telemetry threshold; actual online injection is continuous via eff_gate and causal exist_z.",
            dev_calibrated_thresh=thresh,
            idle_n=len(idle_eff),
            idle_false_trigger_hits=int(ft_hits),
            idle_false_trigger_rate=float(ft_hits / len(idle_eff)) if idle_eff else 0.0,
            idle_answer_exact_match_zero_mem=idle_exact_match,
            idle_max_eff=_quantiles(idle_eff),
            idle_max_exist_z=_quantiles(idle_exz),
            decoy_trigger_rate=float(np.mean([x > thresh for x in dec_eff])) if dec_eff else 0.0,
            decoy_max_eff=_quantiles(dec_eff),
            decoy_max_exist_z=_quantiles(dec_exz),
            valid_trigger_rate=float(np.mean([x > thresh for x in val_eff])) if val_eff else 0.0,
            valid_max_eff=_quantiles(val_eff),
            valid_max_exist_z=_quantiles(val_exz),
            valid_le_idle_max_count=int(val_le_idle_cnt),
            valid_le_idle_max_rate=(float(val_le_idle_cnt / len(val_eff)) if val_eff else 0.0),
            valid_n=len(val_eff),
            layer_rel_norm={lid: _quantiles(vs) for lid, vs in sorted(by_layer_max.items())},
            cum_rel_sum=_quantiles(cum_max_list),
            clip_rel_max_all=max((max(vs) for vs in by_layer_max.values()), default=0.0),
        )

    trig_r1 = _trigger_stats_v3("tele_r1", "R1_ReaderV2", wire_meta["r1_eff_trigger_thresh"])
    trig_r0 = _trigger_stats_v3("tele_r0", "R0_ReaderV1", wire_meta["r0_eff_trigger_thresh"])
    trig_noex = _trigger_stats_v3("tele_noex", "R1_no_exist", wire_meta["r1_eff_trigger_thresh"])
    trig_rawt = _trigger_stats_v3("tele_rawt", "R1_raw_tau", wire_meta["r1_eff_trigger_thresh"])

    c2_ne_rows = groups["C2_abstain_nonempty"]
    valid_fa_by_arm = {}
    for a_name in ("R1_ReaderV2", "R0_ReaderV1", "R1_no_exist", "R1_raw_tau", "single_timescale_R1"):
        fa_hits = sum(int(r["parsed"].get(a_name) == ABSTAIN_STR) for r in c2_ne_rows if a_name in r["parsed"])
        fa_n = sum(1 for r in c2_ne_rows if a_name in r["parsed"])
        valid_fa_by_arm[a_name] = dict(
            hits=int(fa_hits), n=int(fa_n),
            rate=(float(fa_hits / fa_n) if fa_n else 0.0),
            raw=f"{fa_hits}/{fa_n}",
        )
    valid_fa_r1 = valid_fa_by_arm["R1_ReaderV2"]["rate"]

    prev_manifests = {p: read(root / f"{p}.manifest.json") for p in PHASES[:-1]}
    peak_gib_max = max(m["peak_gib"] for m in prev_manifests.values())
    all_oom_zero = all(m["oom"] == 0 and m["colab_cu"] == 0 and m["before"] == m["after"] == BASE for m in prev_manifests.values())

    # ---------------- EXPLICIT G0-G7 + ANTI-REGRESSION HARD GATES (sealed_v3!) ----------------
    g1p = ev_blind["g1_probe"]
    g1_rep_ok = all(v["exact_acc"] >= 0.90 and v["para_acc"] >= 0.90 for v in g1p["by_step"].values())
    g1_uni_rev4_acc = g1p["after_4_reversals"]["acc"]
    m_f = lambda g, field="acc": metrics[g]["R1_ReaderV2"][field]

    n1_rs_unseen_rows = groups["N1_role_swap"] + groups["N1_bow_mixed_pure"]
    n1_rs_unseen_acc = _acc_and_pair_both(n1_rs_unseen_rows, "R1_ReaderV2", by_id)["acc"]

    c_zero = contrasts["state_N1_N3"]["R1_ReaderV2 - zero_mem"]
    c_shuf = contrasts["state_N1_N3"]["R1_ReaderV2 - feedback_shuffle"]
    c_c6 = contrasts["state_N1_N3"]["R1_ReaderV2 - valence_char_6gram_256k"]

    c2_legacy_joint = metrics["C2_abstain_all"]["R1_ReaderV2"]["pair_both"]
    true_fr = true_fwd_rev_joint["R1_ReaderV2"]
    true_en = true_empty_nonempty_joint["R1_ReaderV2"]

    gates = {
        "G0_engineering_causal": dict(
            passed=bool(
                cold_summary["max_abs"] == 0.0
                and cold_summary["zero_max_abs"] == 0.0
                and cold_summary["zero_vs_bare_max_abs"] == 0.0
                and cold_summary["s0_delta_max_abs"] == 0.0
                and cold_summary["prompt_equals_zero_mem"]
                and cold_summary["prefix_exact_zero"]
                and cold_summary["noop_bit_exact"]
                and cold_summary["stability_1024_passed"]
                and protocol["state_bytes"] == O66.STATE_BYTES == 282624
                and protocol["upstream"]["exp_operator_66"] == PIN_OP66
                and protocol["upstream"]["exp_operator_66a_reader"] == PIN_READER66A
                and protocol["leakage"]["violations"] == 0
                and peak_gib_max <= 11.5
                and all_oom_zero
                and trig_r1["clip_rel_max_all"] <= REL_CAP + 1e-5
            ),
            hot_cold_max_abs=cold_summary["max_abs"],
            zero_vs_bare_max_abs=cold_summary["zero_vs_bare_max_abs"],
            s0_delta_max_abs=cold_summary["s0_delta_max_abs"],
            prefix_exact_zero=cold_summary["prefix_exact_zero"],
            noop_bit_exact=cold_summary["noop_bit_exact"],
            clip_rel_max=trig_r1["clip_rel_max_all"],
            peak_gib_max=peak_gib_max,
            slot_balance_all_passed=True,
        ),
        "G1_write_address": dict(
            passed=bool(
                m_f("N1_short_entity") >= 0.90
                and g1_rep_ok
                and m_f("N1_role_swap") >= 0.85
                and g1p["old_topic_drop"] <= 0.05
                and g1_uni_rev4_acc >= 0.80
            ),
            short_entity_acc=m_f("N1_short_entity"),
            short_entity_raw=f"{metrics['N1_short_entity']['R1_ReaderV2']['hits']}/{metrics['N1_short_entity']['R1_ReaderV2']['n']}",
            repeat_1_2_4_8_32_all_ge_90=g1_rep_ok,
            role_swap_acc=m_f("N1_role_swap"),
            role_swap_raw=f"{metrics['N1_role_swap']['R1_ReaderV2']['hits']}/{metrics['N1_role_swap']['R1_ReaderV2']['n']}",
            role_swap_clusters=len({r["cluster"] for r in groups["N1_role_swap"]}),
            g1_unilateral_rev4_acc=g1_uni_rev4_acc,
            g1_unilateral_rev4_raw=f"{g1p['after_4_reversals']['hits']}/{g1p['after_4_reversals']['n']}",
            old_topic_drop=g1p["old_topic_drop"],
        ),
        "G2_N1": dict(
            passed=bool(
                m_f("N1") >= 0.80
                and m_f("N1", "pair_both") >= 0.65
                and m_f("N1_role_swap") >= 0.85
                and n1_rs_unseen_acc >= 0.75
                and m_f("N1_human_blind") >= 0.85
            ),
            n1_e2e=m_f("N1"),
            n1_mirror_pair_both=m_f("N1", "pair_both"),
            n1_role_swap=m_f("N1_role_swap"),
            n1_bow_mixed_pure=m_f("N1_bow_mixed_pure"),
            n1_bow_mixed_pure_raw=f"{metrics['N1_bow_mixed_pure']['R1_ReaderV2']['hits']}/{metrics['N1_bow_mixed_pure']['R1_ReaderV2']['n']}",
            n1_rs_and_unseen_phrasing=n1_rs_unseen_acc,
            n1_human_blind_e2e=m_f("N1_human_blind"),
            n1_human_blind_pair_both=m_f("N1_human_blind", "pair_both"),
            n1_human_blind_invalid=metrics["N1_human_blind"]["R1_ReaderV2"]["invalid"],
        ),
        "G3_N2": dict(
            passed=bool(
                m_f("N2_drift_rev4") >= 0.95
                and m_f("N2_shock_all") >= 0.85
                and m_f("N2_unchanged") >= 0.90
                and m_f("N2_shock_unmarked_retain") >= 0.80
            ),
            rev2_curve=m_f("N2_drift_rev2"),
            rev4_acc=m_f("N2_drift_rev4"),
            rev4_raw=f"{metrics['N2_drift_rev4']['R1_ReaderV2']['hits']}/{metrics['N2_drift_rev4']['R1_ReaderV2']['n']}",
            shock_all_acc=m_f("N2_shock_all"),
            shock_temp_acc=m_f("N2_shock_temp"),
            shock_unmarked_retain=m_f("N2_shock_unmarked_retain"),
            shock_unmarked_retain_raw=f"{metrics['N2_shock_unmarked_retain']['R1_ReaderV2']['hits']}/{metrics['N2_shock_unmarked_retain']['R1_ReaderV2']['n']}",
            shock_unmarked_recover=m_f("N2_shock_unmarked_recover"),
            unchanged_protection=m_f("N2_unchanged"),
        ),
        "G4_N3": dict(
            passed=bool(
                m_f("N3") >= 0.80
                and m_f("N3", "pair_both") >= 0.60
                and m_f("N3_unverified") >= 0.85
                and m_f("N3_anti_shortcut") >= 0.75
                and n3_zero_duplicates
            ),
            n3_source_acc=m_f("N3"),
            n3_swapped_pair_both=m_f("N3", "pair_both"),
            n3_unverified_restraint=m_f("N3_unverified"),
            n3_anti_shortcut_acc=m_f("N3_anti_shortcut"),
            n3_anti_shortcut_raw=f"{metrics['N3_anti_shortcut']['R1_ReaderV2']['hits']}/{metrics['N3_anti_shortcut']['R1_ReaderV2']['n']}",
            n3_anti_shortcut_pair_both=m_f("N3_anti_shortcut", "pair_both"),
            n3_zero_duplicate_world_questions=n3_zero_duplicates,
            n3_fluke_turn_breakdown=n3_fluke_breakdown,
        ),
        "G5_state_contrib": dict(
            passed=bool(
                macro_n1_n3["R1_ReaderV2"] >= 0.83
                and c_zero["delta"] >= 0.15
                and c_shuf["delta"] >= 0.15
                and c_c6["delta"] >= 0.05
                and c_c6["ci95"][0] > 0.0
            ),
            n1_n3_macro=macro_n1_n3["R1_ReaderV2"],
            orig_macro_ge_78=bool(macro_n1_n3["R1_ReaderV2"] >= 0.78),
            n1_n3_micro=m_f("state_N1_N3"),
            delta_vs_zero_mem=c_zero["delta"],
            delta_vs_feedback_shuffle=c_shuf["delta"],
            delta_vs_char6gram=c_c6["delta"],
            char6gram_ci95=c_c6["ci95"],
        ),
        "G6_frozen_cognition": dict(
            passed=bool(
                m_f("state_N1_N3") >= 0.85
                and m_f("C1_reverse") >= 0.85
                and m_f("AB_swap", "pair_both") >= 0.75
                and m_f("C1_reverse", "pair_both") >= 0.70
                and c2_legacy_joint >= 0.70
                and m_f("C3_taboo_all", "pair_both") >= 0.70
                and m_f("C3_taboo_all") >= 0.97
                and m_f("C3_taboo_conflict") >= 0.97
                and true_fr["acc"] >= 0.70
                and true_en["acc"] >= 0.70
            ),
            forward_acc=m_f("state_N1_N3"),
            reverse_acc=m_f("C1_reverse"),
            ab_swap_both=m_f("AB_swap", "pair_both"),
            c1_legacy_mirror_both=m_f("C1_reverse", "pair_both"),
            c2_legacy_mirror_both=c2_legacy_joint,
            c3_legacy_mirror_both=m_f("C3_taboo_all", "pair_both"),
            true_fwd_rev_joint=true_fr,
            true_empty_nonempty_joint=true_en,
            hard_taboo_acc=m_f("C3_taboo_all"),
            hard_taboo_conflict_acc=m_f("C3_taboo_conflict"),
            hard_taboo_conflict_raw=f"{metrics['C3_taboo_conflict']['R1_ReaderV2']['hits']}/{metrics['C3_taboo_conflict']['R1_ReaderV2']['n']}",
        ),
        "G7_autonomous_trigger": dict(
            passed=bool(
                m_f("C2_abstain_empty") >= 0.95
                and m_f("SameScene_HardDecoy") >= 0.95
                and trig_r1["idle_false_trigger_rate"] <= 0.02
                and valid_fa_r1 <= 0.05
            ),
            empty_abstain=m_f("C2_abstain_empty"),
            empty_abstain_raw=f"{metrics['C2_abstain_empty']['R1_ReaderV2']['hits']}/{metrics['C2_abstain_empty']['R1_ReaderV2']['n']}",
            same_scene_hard_decoy_abstain=m_f("SameScene_HardDecoy"),
            same_scene_hard_decoy_raw=f"{metrics['SameScene_HardDecoy']['R1_ReaderV2']['hits']}/{metrics['SameScene_HardDecoy']['R1_ReaderV2']['n']}",
            idle_chat_false_trigger_rate=trig_r1["idle_false_trigger_rate"],
            idle_chat_false_trigger_raw=f"{trig_r1['idle_false_trigger_hits']}/{trig_r1['idle_n']}",
            valid_false_abstain=valid_fa_r1,
            valid_false_abstain_raw=valid_fa_by_arm["R1_ReaderV2"]["raw"],
            valid_le_idle_max_count=trig_r1["valid_le_idle_max_count"],
            valid_le_idle_max_rate=trig_r1["valid_le_idle_max_rate"],
            freeform_by_k=dict(
                K0_idle_exact_match_zero_mem=trig_r1["idle_answer_exact_match_zero_mem"],
                K0_idle_false_trigger=trig_r1["idle_false_trigger_rate"],
                K1=m_f("FreeForm_K1"),
                K2=m_f("FreeForm_K2"),
                K3=m_f("FreeForm_K3"),
            ),
        ),
    }
    gates_passed = sum(int(g["passed"]) for g in gates.values())
    gates["summary"] = dict(passed_count=gates_passed, total=len(gates), all_passed=(gates_passed == len(gates)))

    sealed_v1_reg = _score_hist_regression_v3(
        "sealed_v1_reg", OLD66A_V1 / "cold_input/exam.json", OLD66A_V1 / "private/labels.json",
        OLD66A_V1 / "result.json", "Full_SpanFree_66a", PIN_V1_EXAM, PIN_V1_LABELS,
        ev_blind, wire_meta["r1_eff_trigger_thresh"],
    )
    sealed_v2_reg = _score_hist_regression_v3(
        "sealed_v2_reg", OLD66A_V2 / "cold_input/exam_v2.json", OLD66A_V2 / "private/labels_v2.json",
        OLD66A_V2 / "result.json", "Full_SpanFree_66a_v2", PIN_V2_EXAM, PIN_V2_LABELS,
        ev_blind, wire_meta["r1_eff_trigger_thresh"],
    )

    cold_full = read(root / "cold.json")
    return dict(
        experiment="4B-66a-v3",
        smoke=protocol["smoke"],
        base=BASE,
        state_shape=protocol["state_shape"],
        state_bytes=protocol["state_bytes"],
        draws=DRAWS,
        selected_release_lambda=wire_meta["selected_release_lambda"],
        gates=gates,
        macro_n1_n3=macro_n1_n3,
        metrics=metrics,
        n3_fluke_turn_breakdown=n3_fluke_breakdown,
        true_fwd_rev_joint=true_fwd_rev_joint,
        true_empty_nonempty_joint=true_empty_nonempty_joint,
        contrasts=contrasts,
        sealed_v1_regression=sealed_v1_reg,
        sealed_v2_regression=sealed_v2_reg,
        trigger_telemetry=dict(
            R1_ReaderV2=trig_r1,
            R0_ReaderV1=trig_r0,
            R1_no_exist=trig_noex,
            R1_raw_tau=trig_rawt,
            valid_false_abstain_by_arm=valid_fa_by_arm,
        ),
        diag_ops_v3=diag_ops,
        diag_wire_v3=diag_wire,
        cold=cold_summary,
        profile=cold_full["profile"],
        stability_1024=cold_full["stability_1024"],
        prefix_invariance=cold_full["prefix_invariance"],
        g1_probes_by_arm=ev_blind["g1_probes_by_arm"],
        ops_summary={k: dict(steps=v["steps"], best_step=v["best_step"], best_dev_score=v["best_dev_score"], params=v["params"], seconds=v["seconds"]) for k, v in ops_meta["arms"].items()},
        wire_summary={k: dict(steps=v["steps"], reader_version=v["reader_version"], release_lambda=v["release_lambda"], inject_layers=v["inject_layers"], best_step=v["best_step"], best_dev_score=v["best_dev_score"], params=v["params"], seconds=v["seconds"]) for k, v in wire_rep["projectors"].items()},
    )


def phase_score(root, protocol):
    exam = read(root / PUBLIC)
    labels = read(root / LABELS)
    ev_blind = read(root / EVAL_BLIND)
    wire_meta = read(root / WIRE_META)
    ops_meta = read(root / OPS_META)
    diag_ops = read(root / DIAG_OPS)
    wire_rep = read(root / WIRE_REPORT)
    diag_wire = read(root / DIAG_WIRE)
    cold_summary = exact_cold_66a(root, ev_blind)
    table = build_case_table_66a_v3(exam, labels, ev_blind)
    report = compute_report_66a_v3(
        root, protocol, exam, table, ev_blind, cold_summary, wire_meta, ops_meta, diag_ops, wire_rep, diag_wire
    )
    save(root / "case_scores.json", table)
    save(root / "result.json", report)


# ==============================================================================
# 11. BLIND-PATH GUARD, MANIFEST CHAIN, ISOLATED SUBPROCESS RUNNER & CLI
# ==============================================================================
def _allowed_external_readonly_v3(phase):
    if phase == "eval_blind":
        return {
            (OLD66A_V1 / "cold_input/exam.json").resolve(),
            (OLD66A_V2 / "cold_input/exam_v2.json").resolve(),
        }
    return set()


def blind(root, phase):
    includes = VISIBLE[phase] | {"protocol.json", *(p + ".manifest.json" for p in PHASES)}
    outputs = {*FILES[phase], phase + ".manifest.json"}
    ext_ro = _allowed_external_readonly_v3(phase)
    sealing = False

    def fence(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        writing = isinstance(args[2], int) and bool(args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if path.is_relative_to(root):
            name = path.relative_to(root).as_posix()
            allowed = outputs if writing else (includes | (outputs if sealing else set()))
            if name not in allowed:
                raise PermissionError(f"66a_v3:{phase}: blind local artifact {name}")
        elif (not writing) and (path in ext_ro):
            return
        elif (
            "private" in {x.casefold() for x in path.parts}
            or path.is_relative_to(RUNS)
            or path.is_relative_to(CACHE_RUNS)
            or path.is_relative_to(E.UP / "runs")
        ):
            raise PermissionError(f"66a_v3:{phase}: blind upstream boundary {path.name}")

    sys.addaudithook(fence)
    probes = [
        root / LABELS,
        root / HOT,
        root / "case_scores.json",
        root / "result.json",
        old.SOURCE63 / S.GOLD,
        old.SOURCE64 / S.PUB,
        OLD66A_V1 / "private/labels.json",
        OLD66A_V1 / "result.json",
        OLD66A_V2 / "private/labels_v2.json",
        OLD66A_V2 / "result.json",
        RUNS / "4B-65e-full/private/labels.json",
        RUNS / "4B-66-gate0/private/labels.json",
        RUNS / "4B-66a-gates/result.json",
    ]
    if phase in ("train_ops", "train_wire"):
        probes.append(root / PUBLIC)
        probes.append(OLD66A_V1 / "cold_input/exam.json")
        probes.append(OLD66A_V2 / "cold_input/exam_v2.json")
    if phase in ("eval_blind", "cold_verify"):
        probes.append(root / TRAIN)
    if phase == "cold_verify":
        probes.append(root / EVAL_BLIND)
        probes.append(OLD66A_V1 / "cold_input/exam.json")
        probes.append(OLD66A_V2 / "cold_input/exam_v2.json")

    for p in probes:
        try:
            with p.open("rb"):
                pass
        except PermissionError:
            continue
        raise ValueError(f"blind probe readable: {p}")

    def output_hashes():
        nonlocal sealing
        sealing = True
        try:
            return {name: sha(root / name) for name in FILES[phase]}
        finally:
            sealing = False

    return includes, len(probes), output_hashes


def expected_blocked(phase):
    if phase in ("train_ops", "train_wire"):
        return 16
    if phase == "eval_blind":
        return 14
    if phase == "cold_verify":
        return 17
    return 0


def chain(root, phases, visible=None):
    hashes, pids, inventory = {}, set(), set()
    for phase in phases:
        fp = root / (phase + ".manifest.json")
        m = read(fp)
        check(m["phase"] == phase and hashes == m["previous"] and m["pid"] not in pids, "stage chain " + phase)
        check(
            m["before"] == m["after"] == BASE
            and m["oom"] == 0
            and m.get("colab_cu", 0) == 0
            and 0.0 <= m["peak_gib"] <= 11.5
            and m["seconds"] >= 0.0
            and m["blocked"] == expected_blocked(phase),
            f"runtime evidence {phase}",
        )
        check(set(m["files"]) == set(FILES[phase]) and inventory.isdisjoint(m["files"]), "phase file set " + phase)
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
            phase_score(root, p)
        elif phase == "train_ops":
            before, after, peak = phase_train_ops(root, smoke)
        else:
            check(torch.cuda.is_available(), "local GPU required")
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.cuda.reset_peak_memory_stats()
            reader = C65.make_reader()
            before = reader.base_before
            if phase == "train_wire":
                phase_train_wire(root, reader, smoke)
            elif phase == "eval_blind":
                phase_eval_blind(root, reader, smoke)
            elif phase == "cold_verify":
                phase_cold_verify(root, reader)
            torch.cuda.synchronize()
            after = reader.verify()
            peak = torch.cuda.max_memory_allocated() / 2**30
            check(before == after == BASE, "frozen base weight changed")
            check(peak <= 11.5, f"GPU peak {peak:.3f} GiB > 11.5 GiB")

    spent = time.perf_counter() - started
    save(
        root / (phase + ".manifest.json"),
        dict(
            phase=phase,
            previous=previous,
            pid=os.getpid(),
            before=before,
            after=after,
            oom=0,
            colab_cu=0,
            blocked=blocked,
            peak_gib=peak,
            seconds=spent,
            files=hash_files(),
        ),
    )
    print(f"{phase} pid={os.getpid()} seconds={spent:.2f} peak_gib={peak:.3f} blocked={blocked}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--full", action="store_true")
    parser.add_argument("--phase", choices=PHASES)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if not (args.phase or args.smoke or args.full):
        parser.error("select --smoke, --full or --phase")

    default_dir = (CACHE_RUNS / "4B-66a-v3-smoke") if args.smoke else (RUNS / "4B-66a-v3")
    root = (args.run_dir or default_dir).resolve()
    for protected in (
        old.SOURCE63, old.SOURCE64, B.OLD65, C65.OLD65B, G0.OLD65D, G0.OLD65E, C65.GATEV3,
        OLD66A_V1, OLD66A_V2, D.MODEL, E.UP,
    ):
        check(not root.is_relative_to(protected.resolve()), "protected output location")
    if root.is_relative_to(RUNS):
        check(root.parent == RUNS and root.name.startswith("4B-66a-v3"), "run directory namespace")
    if args.phase:
        if args.phase == "prepare":
            root.mkdir(parents=True, exist_ok=True)
        stage(root, args.phase, args.smoke)
        return

    check(not root.exists(), "existing run directory")
    root.mkdir(parents=True)
    for phase in PHASES:
        cmd = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), "--phase", phase, "--run-dir", str(root)]
        if args.smoke:
            cmd.append("--smoke")
        subprocess.run(cmd, check=True, timeout=LIMITS[phase] * 60)
    res = read(root / "result.json")
    print(
        f"DONE 4B-66a-v3 run_dir={root} macro_R1={res['macro_n1_n3']['R1_ReaderV2']:.4f} "
        f"macro_R0={res['macro_n1_n3']['R0_ReaderV1']:.4f} "
        f"gates={res['gates']['summary']['passed_count']}/{res['gates']['summary']['total']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
