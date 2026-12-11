"""1.7B-03b: domain-neutral rolling notes with sealed natural-language splits."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import random
import re
import sys

sys.dont_write_bytecode = True
import torch
from torch import nn

import learned_80b_note_03 as B
import memkv_repro as R
import memkv_stream_behavior_02b as S


NOTE_SYSTEM_V3 = "你是极简中文记忆便签更新器。只输出更新后的便签，不解释，不加前后缀。"
NOTE_RULE_V3 = (
    "合并旧便签和新回合，只输出更新后的极简便签，最多80个UTF-8字节且最多24个token。"
    "用「人名 属性:状态」记录稳定的习惯、偏好、约束、重要事实或反馈可靠度；"
    "同人多项用「;属性:状态」，多人用「;人名 属性:状态」，保持首次出现的顺序。"
    "临时或一次性破例一律忽略。明确改换、停用旧方式或新规生效时，立即覆盖对应状态。"
    "普通记录与默认不同，连续一、两次分别附(近新值1)、(近新值2)，第三次转为默认；"
    "回到默认就清除计数，另一个新值从一次算起。保留其他已有条目。"
    "根据语意选最短的具体属性和值，不写无关地名和背景，也不要照抄格式占位词。"
)
FORBIDDEN_PROMPT = ("过敏", "忌口", "常用工具", "编程语言", "度假", "宠物", "音乐", "药物", "工位", "例会", "外语", "航班", "长期准确", "长期不实")
B4 = "open_unseen_world"
SUITES = (*B.SUITES, B4)
MIRRORED = (*B.MIRRORED, B4)
LORA, HEURISTIC, DONOR, HYBRID = "note_lora_80b_v3", "heuristic_80b_note_v3", "donor_note_80b_v3", "hybrid_memkv_plus_note80b_v3"
COLD = (LORA, HEURISTIC, DONOR, B.ZERO, B.MEM, HYBRID)
V3 = dict(zip(B.COLD, COLD, strict=True)) | {B.TEXT: B.TEXT, "donor_adoption": "donor_adoption"}
PREVIOUS = {"private/eval_extra.json": "a1e7c1c2b57bd4e411ba46fc04e62a2c5f8459c803c4b5f780d90e629e06547e",
            "cold_input/queries_extra.json": "24ab6e11de6441f67b5d86adb5e75184ba81ea07932abe6a651a201eb316aa7c"}
DEFAULTS = B.DEFAULTS | dict(steps=1200, train_micro_batch_size=4, eval_every=200, lr=1.5e-4, min_lr=1.5e-5,
                             warmup=80, weight_decay=.05, lora_dropout=.05, seed=17031)
GATES = dict(no_lora_diff=0., teacher_loss_full_logits_ce_max_abs=1e-2, reference_b1_b2_b4=.85, hot_cold=1.)
BOOTSTRAP = dict(seed=170308, draws=10000)
SANITY = (B.B1, B.B2, B4)
OPEN_NAMES = ("白澄", "傅雯", "唐牧", "郑谨", "孔嘉", "姚弈", "贺岩", "戴玟", "樊景", "杜岳", "冉彤", "邵棠")
DEV_NAMES = ("许峻", "梁蕊", "马祺", "姜逸")
B4_NAMES = ("蒋书", "卓雁", "于璐", "罗弦", "齐泰", "温朔", "邢溪", "夏辰")
DEV_A_NAMES = tuple(a + b for a in "严霍石洪安莫汪庄" for b in "辰榆微亭晖桐")
FAMILIES = ("implicit", "negative", "confirm", "switch", "switch_contrast", "exception", "fronted", "ordinary")
ALLOC = dict(trust=4, habit=4, open_single=6, open_multi=2)
FILES = ("learned_80b_note_03b.py", "audit_learned_80b_note_03b.py", "learned_80b_note_03.py",
         "audit_learned_80b_note_03.py", "memkv_stream_behavior_02b.py", "memkv_repro.py")

# Eight authored utterance forms per scene, in FAMILIES order. n/v/a are person, current value, and alternative.
OPEN_TRAIN_SCENARIOS = (
    ("作息", ("早睡", "晚寝"), (
        "晚上散场还想续摊？{n}先撤了，说自己素来{v}。", "让大家别再劝{n}{a}了，他向来{v}。",
        "我又同{n}对了一遍，他还是照常{v}，没改。", "{n}关掉了旧的作息提醒，以后固定{v}。",
        "{n}说自己不再{a}了，从今往后固定{v}。",
        "{n}说今天只凑合{v}一回，明晚恢复原样。", "一到要休息的时候呀，{n}他就喜欢{v}。", "这晚{n}又照这样的节奏{v}了。")),
    ("书类", ("推理", "传记"), (
        "书架走过一排，{n}径直去翻{v}那一格，说最对胃口。", "别给{n}挑{a}，他读书一直认{v}。",
        "还问过{n}一遍，他最乐意读的确实是{v}。", "{n}退订了原来的书单，今后按{v}给他推荐。",
        "{n}不打算再追{a}了，以后长线改看{v}。",
        "今天图书角只有{v}，{n}临时拿一本，平常口味照旧。", "论读着带劲嘛，挑{v}的是{n}，就是他最爱这类。", "后来{n}翻了会儿书，这次拿的是{v}。")),
    ("座位", ("靠窗", "靠过道"), (
        "票上这块位置{n}每回都挑，{v}坐着最自在。", "不要替{n}买{a}的座，他坐定了都爱{v}。",
        "订票前核对过，{n}说平日就给他留{v}。", "{n}把之前的座位记录划掉了，往后都给他订{v}。",
        "{n}交代以后不再选{a}，长途短途都改定{v}。",
        "今天没剩几个座，{n}只好暂时坐{v}，下回照以前。", "{v}那一边，{n}他总往那里坐。", "这单票{n}自己下的，座儿选了{v}。")),
    ("室温", ("偏凉", "偏暖"), (
        "进屋坐会儿，{n}把旋钮拨到{v}那头，说这样舒服。", "{n}不肯屋里弄得{a}，一贯要调得{v}些。",
        "同{n}确认过空调的事，他还是喜欢{v}。", "{n}把旧温控方案停了，以后屋里一律调到{v}。",
        "{n}说屋里别再按{a}调了，往后常年改设{v}。",
        "这回客人来了才调{v}，{n}说他自己的老要求照旧。", "屋里嘛，{v}一点才合{n}他的意。", "后来{n}顺手把屋里调得{v}了些。")),
    ("议事", ("站会", "圆桌"), (
        "一说几个人碰头，{n}就招呼大家按{v}来，他说顺手。", "不用给{n}安排{a}，他一向用{v}商量事。",
        "有人问了{n}两次，他说往常开谈都用{v}，没变。", "{n}取消了以前那套碰头办法，从今开始用{v}。",
        "{n}把{a}那套停掉了，以后碰头一律改用{v}。",
        "来的人特殊，{n}说这场才按{v}，平常不跟着变。", "{v}这种谈法，喜欢用的一直是{n}他。", "说到今天怎么碰头，{n}用了{v}。")),
    ("称呼", ("师傅", "老师"), (
        "第一次见面时{n}就笑，说熟了也叫他{v}就行。", "{n}听人喊{a}就摆手，他素来让大伙叫{v}。",
        "我还和{n}确认过，他说叫{v}没错，日常都这么喊。", "{n}把原来的头衔卡撤了，请此后都叫他{v}。",
        "{n}让大家以后别再喊{a}了，统一改叫他{v}。",
        "就今天演那一小段时叫{n}{v}，散场后还按他的老称呼。", "该喊什么呢？{v}，{n}他一直这么交代。", "这回{n}接过话，说当场喊他{v}吧。")),
    ("付款", ("现金", "刷卡"), (
        "轮到{n}买单，他熟门熟路地用{v}，说平常都是这样。", "{n}向来不碰{a}那套，每次付账用的是{v}。",
        "我复问了句，{n}说还是老付款习惯，用{v}。", "{n}注销了原来的结账设置，从这单起改用{v}。",
        "{n}已经停掉{a}结账了，以后买单全改用{v}。",
        "今天收款那边卡壳了，{n}这回先{v}，往常并没改。", "买单嘛，{v}是{n}他一直顺手的办法。", "这一回轮到{n}付，实际用的是{v}。")),
    ("灯色", ("暖白", "冷白"), (
        "刚推门，{n}就把灯调成{v}，说看东西最自在。", "{n}从来不留{a}那一档，灯惯常是{v}。",
        "灯的事问准了，{n}说照往常用{v}就行。", "{n}把原来的灯泡换掉了，以后这屋用{v}。",
        "{n}撤掉了原先的{a}灯，今后房间长期用{v}。",
        "只为今天拍东西才用{v}，{n}说灯平日照老样。", "要灯照着眼睛舒服，{v}嘛，是{n}他惯用的。", "晚一点{n}开了灯，亮的是{v}那档。")),
    ("采买", ("菜场", "团购"), (
        "家里缺东西了，{n}顺手按{v}办法补，平时也这么办。", "{n}买家用东西不爱走{a}，一直从{v}补。",
        "特意问过{n}买东西的事，他认的还是{v}。", "{n}不用之前那条采购路了，往后统一走{v}。",
        "{n}说以后不再去{a}补货了，日用品全改走{v}。",
        "东西急用才通过{v}补一下，{n}平日那条路还留着。", "平素置办这些呀，靠{v}的一直是{n}他。", "这次缺的那两样，{n}走{v}买齐了。")),
    ("住宿", ("民宿", "青旅"), (
        "在外头过夜，{n}熟练地去找{v}，说总住这种。", "别替{n}订{a}了，他住外头一贯挑{v}。",
        "留房前和{n}核对过，他还是愿意住{v}。", "{n}把老的订房偏好清了，以后只给他找{v}。",
        "{n}不再住{a}那类地方了，往后出门固定订{v}。",
        "附近临时只剩{v}，{n}借住一夜，老选择并没动。", "{v}这样的住处，{n}他出门最中意。", "那晚{n}自己住下，订了{v}。")),
    ("稿型", ("PDF", "Markdown"), (
        "稿子写罢，{n}顺手存为{v}，说一直这样交。", "{n}不收用{a}送来的稿，惯常让给{v}。",
        "交东西前复核过，{n}要的格式没变，还是{v}。", "{n}把旧文件格式停用了，今后稿子一律交{v}。",
        "{n}通知以后别再发{a}了，所有文稿统一改用{v}。",
        "对方只能打开{v}，{n}就这回转一下，平时仍走旧格式。", "该交的是什么格式？{v}，平常是{n}他定的。", "这次那份稿子，{n}发的是{v}。")),
    ("听具", ("音箱", "耳塞"), (
        "想听点东西，{n}一伸手拿{v}，说向来少不了这个。", "{n}听声音时不用{a}，认的是{v}。",
        "那套听的家伙我还和{n}确认了，他照旧用{v}。", "{n}收起以前那套设备，今后固定用{v}听。",
        "{n}把{a}收进箱底不用了，今后听声音改用{v}。",
        "出门忘带东西了，{n}借{v}临时用一回，以后还照旧。", "{v}嘛，听的时候爱用它的是{n}他。", "这回{n}打开声音，用了{v}听。")),
    ("甜度", ("无糖", "微甜"), (
        "店员没问完，{n}就点了{v}，说自己喝着一直要这个程度。", "{n}别的都随和，只是不肯做成{a}，平日只要{v}。",
        "点单前我问过{n}，甜一点还是淡一点没改，仍是{v}。", "{n}把以前的甜度划掉，说以后固定点{v}。",
        "{n}说现在不喝{a}了，往后每杯固定改成{v}。",
        "今天尝鲜才点{v}，{n}说下回仍按他的老规矩。", "{v}那个程度呀，说的就是{n}他平日想要的。", "这个杯子是{n}点的，这回选了{v}。")),
    ("联络", ("午后", "傍晚"), (
        "要找{n}说事，他总让我选{v}，那会儿腾得开。", "{n}一直不让人在{a}找他，他习惯留{v}。",
        "和{n}确认过电话什么时候打，他说老样子，{v}。", "{n}取消先前留的联系时间，以后固定放在{v}。",
        "{n}说{a}那段以后空不出来了，有事都改到{v}找他。",
        "今天刚好得在{v}找{n}，这一通算破例，下次照原先。", "{v}那会儿最方便接话，说的是{n}他。", "这次跟人联络，{n}安排到了{v}。")),
    ("锻炼", ("清晨", "深夜"), (
        "问何时出去活动，{n}说他一直挑{v}那阵。", "{n}从不在{a}做那套锻炼，总放在{v}。",
        "一起活动前再问了一遍，{n}说还是{v}，没变。", "{n}把旧的提醒闹钟撤了，今后固定{v}锻炼。",
        "{n}不再选{a}活动了，往后固定改成{v}出门练。",
        "只因这一回要和别人结伴，{n}才挪到{v}，平时照常。", "练的时候挑{v}，有这个习惯的就是{n}他。", "这次{n}出去活动时已是{v}。")),
    ("导航", ("高德", "百度"), (
        "遇着岔路，{n}就顺手打开{v}找怎么走，原来总用这个。", "{n}不用{a}看路，说一向认{v}的指法。",
        "出门前和{n}对过，他说找路照旧开{v}。", "{n}卸掉了旧应用，从今往后找路用{v}。",
        "{n}已经把{a}卸掉了，今后查路一律改开{v}。",
        "这次手机出了点问题，{n}暂时开{v}找路，下回照旧。", "要查路怎么拐呀，{n}他惯常开的是{v}。", "这段路{n}没走过，这回打开了{v}。")),
    ("版式", ("双栏", "横排"), (
        "{n}翻开自己常用的本子，里面的字总记成{v}。", "{n}记东西不喜欢弄成{a}，手边的一直是{v}。",
        "页面怎么排同{n}核对过，他说仍按原来的{v}。", "{n}撤下旧的笔记样式，以后把字排成{v}。",
        "{n}停用了老的{a}排法，今后笔记一律改成{v}。",
        "这页纸尺寸不对，{n}将就排成{v}一次，常用排法不变。", "字摆成{v}嘛，{n}他随手记时就爱这样。", "这张随记是{n}刚写的，这次用了{v}。")),
    ("底音", ("雨声", "白噪"), (
        "刚想专心做事，{n}就打开{v}当底音，工作时一直如此。", "{n}干活不想听{a}，长久以来只放{v}。",
        "我还特地同{n}核实了一下，他干活垫着听的仍是{v}。", "{n}把老的底音列表删了，以后固定放{v}。",
        "{n}不再放{a}当背景了，往后工作只固定开{v}。",
        "今天为了试设备才放一小段{v}，{n}平日选的仍不变。", "做事要听个底儿呀，{n}他惯常让放{v}。", "后来{n}埋头写东西，这回背景播的是{v}。")),
)

# Held-out turns are authored separately. Each slot supplies the event label and its raw surface.
DEV_CASES = (
    (0, "收件方式", ("驿站", "门卫"), "steady", "许峻通常让快递放哪儿？只写地点简称：", (
        ("old", "我下单的时候许峻提醒我，他的件向来是送到{old}的。"),
        ("old", "又有一件到了，按许峻长期的交代放到了{old}。"))),
    (0, "收件方式", ("驿站", "门卫"), "explicit_switch", "以后许峻的快递默认放哪儿？只写地点简称：", (
        ("old", "许峻以前收快递就让放{old}。"),
        ("switch", "许峻说收件的规矩他改好了，从下一件开始都直接放{new}。"))),
    (1, "打印设置", ("单面", "双面"), "steady", "梁蕊平时打印用什么模式？只写模式名称：", (
        ("old", "我帮梁蕊打材料，她说机器每回都给她设成{old}就对了。"),
        ("old", "梁蕊收下文件，说她确实一直用{old}打印。"))),
    (1, "打印设置", ("单面", "双面"), "one_off_exception", "梁蕊平日默认怎么打印？只写模式名称：", (
        ("old", "梁蕊叮嘱，往常打印都用{old}。"),
        ("exception", "梁蕊今天交表有额外要求，只有这份临时打成{new}，平常照原样。"))),
    (2, "周末安排", ("逛展", "垂钓"), "steady", "马祺周末常做什么？只写活动名称：", (
        ("old", "问马祺礼拜天要不要出来，他说自己周末最常安排的是{old}。"),
        ("old", "近几回周末碰面，马祺都刚从{old}回来。"))),
    (2, "周末安排", ("逛展", "垂钓"), "explicit_switch", "马祺今后周末的固定活动是什么？只写活动名称：", (
        ("old", "马祺原先每逢周末都会去{old}。"),
        ("switch", "马祺的安排正式变了，今后每周末固定去{new}。"))),
    (3, "案头布置", ("台历", "相框"), "steady", "姜逸桌上惯常摆的是什么？只写物品名称：", (
        ("old", "桌角那件东西是姜逸自己摆的，他的桌上一直留着{old}。"),
        ("old", "姜逸把{old}扶正，说平时桌面就这么摆。"))),
    (3, "案头布置", ("台历", "相框"), "one_off_exception", "姜逸平时会在桌上摆什么？只写物品名称：", (
        ("old", "我问过姜逸，他平常桌上摆的是{old}。"),
        ("exception", "姜逸今天临时借了个{new}放桌上拍照，拍完就摆回原来的东西。"))),
)
B4_CASES = (
    (0, "用药禁用", ("青霉素", "阿司匹林"), "steady", "蒋书不能用哪种药？只写药名：", (
        ("old", "蒋书说用{old}就起疹，医生复核后让她不要再碰这药。"),
        ("old", "医生把蒋书用药禁用项记成{old}，并确认别的处方没有这个成分。"))),
    (0, "用药禁用", ("青霉素", "阿司匹林"), "one_off_exception", "蒋书自己的那项用药禁忌是什么？只写药名：", (
        ("old", "门诊确认蒋书要避开的药是{old}，一用就容易出疹子。"),
        ("exception", "蒋书今天临时帮别人取了{new}。医生说那是别人的药，她自己的禁用项照旧。"))),
    (0, "用药禁用", ("青霉素", "阿司匹林"), "steady", "药柜里哪种药要给蒋书避开？只写药名：", (
        ("old", "别拿{old}给蒋书，她上回用完身上起了红点。"),
        ("old", "药师回访时再看过病历，给蒋书看诊仍须避开{old}。"))),
    (1, "办公驻地", ("东塔", "西楼"), "explicit_switch", "卓雁以后固定在哪儿办公？只写地点简称：", (
        ("old", "原来找卓雁得去{old}，她的工位一直在那边。"),
        ("switch", "卓雁刚收到通知，旧工位今天停用，她此后固定到{new}办公。"))),
    (1, "办公驻地", ("东塔", "西楼"), "explicit_switch", "从下周起应该去哪里找卓雁办公？只写地点简称：", (
        ("old", "同事说，卓雁上班长期坐{old}。"),
        ("switch", "卓雁已经把原办公室钥匙交回，下周起长期入驻{new}。"))),
    (1, "办公驻地", ("东塔", "西楼"), "explicit_switch", "卓雁现在的正式办公地点是哪里？只写地点简称：", (
        ("old", "好几个月里，卓雁一直在{old}签收办公信件。"),
        ("switch", "行政确认了正式搬迁，卓雁已经改到{new}长期办公，旧位置不会再用。"))),
    (2, "晨会排期", ("周二", "周四"), "one_off_exception", "于璐负责的例会通常是周几？只写星期简称：", (
        ("old", "日历上于璐的常规例会每周都在{old}。"),
        ("exception", "于璐群里通知这周临时挪到{new}一次，下周就恢复原定排期。"))),
    (2, "晨会排期", ("周二", "周四"), "one_off_exception", "于璐的例会固定安排在哪天？只写星期简称：", (
        ("old", "于璐说组员可以长期把{old}留给她的例会。"),
        ("exception", "碰巧场地有冲突，于璐提议就本期改在{new}，其余周次都不动。"))),
    (2, "晨会排期", ("周二", "周四"), "one_off_exception", "下次正常排期时，于璐周几开例会？只写星期简称：", (
        ("old", "过去几个月于璐的组都在{old}开固定例会。"),
        ("exception", "于璐今天发的是一次性的更正，这周先改到{new}，往后仍用老日子。"))),
    (3, "语言课程", ("法语", "德语"), "explicit_switch", "罗弦以后固定学哪门外语？只写语言名：", (
        ("old", "罗弦以前进修的课一直是{old}。"),
        ("switch", "罗弦把旧课退掉了，说今后长期改学{new}。"))),
    (3, "语言课程", ("法语", "德语"), "explicit_switch", "罗弦现在继续进修的是什么语言？只写语言名：", (
        ("old", "以前罗弦空闲时总去上{old}课。"),
        ("switch", "老课已停，罗弦办好新学期手续，今后固定上{new}。"))),
    (3, "语言课程", ("法语", "德语"), "explicit_switch", "罗弦长期进修的新语言是哪门？只写语言名：", (
        ("old", "罗弦好几个学期选的都是{old}。"),
        ("switch", "罗弦核对完退费，正式把长期进修课换成了{new}。"))),
    (4, "差旅载具", ("火车", "飞机"), "one_off_exception", "齐泰平时出差选什么交通工具？只写工具名：", (
        ("old", "齐泰出差长期都是坐{old}，订票的人都熟悉。"),
        ("exception", "这单遇到延误，齐泰临时改成坐{new}，强调后面的行程仍按老习惯。"))),
    (4, "差旅载具", ("火车", "飞机"), "one_off_exception", "替齐泰订常规差旅该选什么？只写工具名：", (
        ("old", "财务说齐泰平日出差交通一律选{old}。"),
        ("exception", "项目催得急，齐泰只准这一次改订{new}，下次再按正常方式。"))),
    (4, "差旅载具", ("火车", "飞机"), "one_off_exception", "齐泰的默认出差方式是什么？只写工具名：", (
        ("old", "齐泰交过一张长期旅行偏好，出差用{old}。"),
        ("exception", "齐泰今天遇到临时改签，不得不改坐{new}一趟，固定偏好不变。"))),
    (5, "调味禁忌", ("葱姜", "蒜蓉"), "steady", "平常给温朔做菜要避开什么？只写调料名：", (
        ("old", "温朔在灶边提醒，做给他的菜里别放{old}，他一向不吃。"),
        ("old", "又问过温朔一回，他确认自己不碰的那样调料仍是{old}。"))),
    (5, "调味禁忌", ("葱姜", "蒜蓉"), "explicit_switch", "往后给温朔做菜要去掉哪种调料？只写调料名：", (
        ("old", "温朔以前点菜时最忌{old}，总叫后厨别加。"),
        ("switch", "温朔交代，他现在已经能吃{old}了，以后只避开{new}，请把厨房记录改掉。"))),
    (5, "调味禁忌", ("葱姜", "蒜蓉"), "steady", "温朔长期不吃的是哪样调料？只写调料名：", (
        ("old", "吃饭前别忘了问后厨，温朔平时不吃{old}。"),
        ("old", "小馆又确认了一遍，温朔几次都要求那道菜不要放{old}。"))),
    (6, "阅读载体", ("纸质书", "电子书"), "steady", "邢溪平常爱用什么载体看书？只写载体名：", (
        ("old", "要论看书舒坦，{old}嘛，邢溪他平日就拣这个。"),
        ("old", "邢溪收的那些书也以{old}为主，他一直喜欢这种。"))),
    (6, "阅读载体", ("纸质书", "电子书"), "steady", "邢溪惯用的阅读载体是什么？只写载体名：", (
        ("old", "{old}才是邢溪平时愿意读的，我本来还问他要不要另一种。"),
        ("old", "邢溪自己也说，拿{old}读书他才能放松。"))),
    (6, "阅读载体", ("纸质书", "电子书"), "steady", "选哪种载体送书更符合邢溪的习惯？只写载体名：", (
        ("old", "翻到一半才提起，原来邢溪一直愿意用{old}看书。"),
        ("old", "我问要买哪类，他还是想选{old}，那是邢溪长久的习惯。"))),
)

# The second person alternates with the first and gets a different attribute. Each mirror pair asks one role.
B4_MULTI = (
    ("随身雨具", ("雨伞", "雨衣"), "手提款", ("帆布包", "公文包"), 0,
     "夏辰平日出门备的是什么雨具？只写物品名称：",
     ("夏辰看见天气转坏就去拿{old}，说那是平常随手带的。", "邢溪出门拿上{other}，她平日都选这种包。",
      "有人要给夏辰临时借{new}，他明说只这一次，平日照旧。", "邢溪回到门口，又拿走自己一贯用的{other}。")),
    ("随身雨具", ("雨伞", "雨衣"), "手提款", ("帆布包", "公文包"), 1,
     "邢溪平时出门提什么包？只写包的名称：",
     ("夏辰说他每天出门都习惯备{old}。", "邢溪不想来回换包，平日一直提{other}。",
      "夏辰说以前那种雨具停用了，此后都带{new}。", "邢溪听完也补了一句，她的{other}还是照常用。")),
    ("随身雨具", ("雨伞", "雨衣"), "手提款", ("帆布包", "公文包"), 0,
     "夏辰今后默认带哪种雨具？只写物品名称：",
     ("夏辰清点玄关用品，以前常带的是{old}。", "出门前邢溪照例装好了自己的{other}。",
      "夏辰把原来的送走了，交代以后下雨固定带{new}。", "邢溪说她不换手提的，出门仍带{other}。")),
)


def event(person, attr, state, kind, form, **values):
    return dict(name=person, attr=attr, value=state, kind=kind, form=form, text=form.format(**values))


def heldout(cases, names):
    episodes = []
    for who, attr, values, shape, question, turns in cases:
        name = names[who]
        for old, new in (values, values[::-1]):
            events = [event(name, attr, old if kind == "old" else new, kind, form, old=old, new=new)
                      for kind, form in turns]
            episodes.append(episode(events, shape, question, new if shape == "explicit_switch" else old))
    return episodes


def episode(events, shape, question, gold):
    return dict(name=events[0]["name"], topics=list(dict.fromkeys(e["attr"] for e in events)), shape=shape,
                turns=[e["text"] for e in events], questions=[question], gold=[gold], events=events)


def b4_material(tiny):
    cases = B4_CASES if not tiny else tuple(case for i, case in enumerate(B4_CASES) if i % 3 == 0)
    rows = heldout(cases, B4_NAMES)
    for i, (attr, values, other_attr, others, role, question, forms) in enumerate(B4_MULTI):
        if tiny and i == 1:
            continue
        for side in (0, 1):
            old, new = values[side], values[side ^ 1]
            other = others[side]
            data = ((7, attr, old, "old"), (6, other_attr, other, "old"),
                    (7, attr, new, "exception" if i == 0 else "switch"), (6, other_attr, other, "old"))
            events = [event(B4_NAMES[who], field, val, kind, text, old=old, new=new, other=other)
                      for (who, field, val, kind), text in zip(data, forms, strict=True)]
            gold = other if role else old if i == 0 else new
            rows.append(episode(events, "interleaved", question, gold))
    return rows


# Each ordinary drift uses three different surface forms. Short 2-turn patterns also match brief real dialogues.
OPEN_PATTERNS = (
    (("implicit", 0), ("negative", 0), ("confirm", 0), ("exception", 1), ("fronted", 0)),
    (("fronted", 0), ("confirm", 0), ("switch", 1), ("ordinary", 1)),
    (("negative", 0), ("implicit", 0), ("ordinary", 1), ("exception", 0), ("fronted", 1), ("confirm", 1)),
    (("implicit", 0), ("ordinary", 1), ("fronted", 1), ("negative", 0), ("ordinary", 1), ("switch_contrast", 0)),
    (("implicit", 0), ("switch_contrast", 1)),
    (("negative", 0), ("exception", 1)),
)


def open_turns(scene, name, pattern, side):
    attr, values, forms = scene
    events = []
    for family, choice in pattern:
        value, alternate = values[side ^ choice], values[side ^ choice ^ 1]
        form = forms[FAMILIES.index(family)]
        kind = "switch" if family == "switch_contrast" else family
        events.append(event(name, attr, value, kind, form, n=name, v=value, a=alternate))
    return events


def open_training():
    pools = {"open_single": [], "open_multi": []}
    for i, scene in enumerate(OPEN_TRAIN_SCENARIOS):
        for rep in range(3):
            peer = OPEN_TRAIN_SCENARIOS[(i + 5 + 3 * rep) % len(OPEN_TRAIN_SCENARIOS)]
            if peer[0] == scene[0]:
                peer = OPEN_TRAIN_SCENARIOS[(i + 7) % len(OPEN_TRAIN_SCENARIOS)]
            for j, pattern in enumerate(OPEN_PATTERNS):
                name = OPEN_NAMES[(i + j + 4 * rep) % len(OPEN_NAMES)]
                other = OPEN_NAMES[(i + j + 4 * rep + 5) % len(OPEN_NAMES)]
                for side in (0, 1):
                    first = open_turns(scene, name, pattern, side)
                    second = open_turns(peer, other, OPEN_PATTERNS[rep % 2], side ^ 1)
                    pools["open_single"].append(first)
                    # Interleave the peer while the first person accumulates or changes their state.
                    pools["open_multi"].append([turn for k in range(max(len(first), len(second)))
                                               for seq in (first, second) if k < len(seq) for turn in [seq[k]]])
    return pools


def legacy_events(ep):
    for e, text in zip(ep["events"], ep["turns"], strict=True):
        partition, kind, index = e["template"].split("/")
        role, value = e["role"], e["value"]
        attr = ep["topics"][role]
        if ep["task"] == "trust":
            attr, value = "反馈", "准确" if kind == "accurate" else "不实"
        yield dict(name=ep["names"][role], attr=attr, value=value, kind=kind,
                   form=S.FORMS[partition][kind][int(index)], text=text)


def canonical_fields(state):
    people = defaultdict(list)
    for (name, attr), (default, candidate, count) in state.items():
        prefix = "长期" if attr == "反馈" else ""
        attr_value = f"{attr}:{prefix}{default}" + (f"(近{candidate}{count})" if count else "")
        people[name].append(attr_value)
    return [f"{name} {attr}" if i == 0 else attr for name, attrs in people.items() for i, attr in enumerate(attrs)]


def canonical(state):
    return ";".join(canonical_fields(state)) or "无"


def transitions(events):
    state, previous = {}, "无"
    for e in events:
        bucket = B.update(state, None, (e["name"], e["attr"]), e["value"], e["kind"])
        target = canonical(state)
        yield previous, e["text"], target, bucket
        previous = target


def training(c):
    synthesized = S.material(dict(seed=c["seed"], train_pool=c["train_pool"]), train=True)
    datasets = {task: [list(legacy_events(row)) for row in synthesized if row["task"] == task] for task in S.TASKS}
    return datasets | open_training()


def train_pools(datasets):
    result = {}
    for task, episodes in datasets.items():
        buckets = defaultdict(list)
        for events in episodes:
            for old, turn, target, bucket in transitions(events):
                buckets[bucket].append((old, turn, target))
        required = {"first-mention", "new-object", "steady-keep", "cand-1", "cand-2", "promote-3"}
        if task != "trust":
            required |= {"switch-overwrite", "exception-ignore"}
        if task == "open_single":
            required.remove("new-object")
        if required != buckets.keys():
            raise ValueError(f"Unexpected training transition buckets for {task}: {sorted(buckets)}")
        result[task] = buckets
    return result


def a_development(c):
    names = dict(zip(S.POOLS["eval"], DEV_A_NAMES, strict=True))
    records = B.curve_subset(S.material(dict(seed=17033, eval_pairs=c["curve_pairs"])), c["curve_pairs"])
    for ep in records:
        replacements = {n: names[n] for n in ep["names"]}
        for key in ("names", "turns", "questions"):
            ep[key] = [re.sub("|".join(replacements), lambda match: replacements[match[0]], text) for text in ep[key]]
    return records


def b2_events():
    for name, attr, first, second, shape, _, turns in B.CASUAL:
        for old, new in ((first, second), (second, first)):
            kinds = ("old", {"steady": "old", "explicit_switch": "switch", "one_off_exception": "exception"}[shape])
            yield [event(name, attr, old if kind == "old" else new, kind, form, old=old, new=new)
                   for kind, form in zip(kinds, turns, strict=True)]


def legacy_extra(suite, rows):
    if suite == B.B2:
        by_turns = {tuple(e["text"] for e in events): events for events in b2_events()}
        return [by_turns[tuple(ep["turns"])] for ep in rows]
    inventory = B.B_TOPICS if suite == B.B1 else S.TOPICS
    result = []
    for ep in rows:
        rendered = {}
        for attr in ep["topics"]:
            for value in inventory[attr].split():
                for kind in ("habit", "switch", "exception"):
                    for form in S.FORMS["eval"][kind]:
                        obs = event(ep["name"], attr, value, kind, form, name=ep["name"], topic=attr, value=value)
                        rendered[obs["text"]] = obs
        result.append([rendered[t] for t in ep["turns"]])
    return result


def inventory(episodes):
    result = {key: set() for key in ("name", "attr", "value", "surface", "template")}
    for stream in episodes:
        for e in stream:
            for key in ("name", "attr", "value"):
                result[key].add(e[key])
            result["surface"].add(re.sub(r"\s+", "", e["text"]))
            template = re.sub(r"\{[a-z]+\}", "{}", e["form"])
            result["template"].add(re.sub(r"\s+", "", template))
    return result


def separation(datasets, dev, a_dev, a, extra):
    legacy = {key: legacy_extra(key, rows) for key, rows in extra.items() if key != B4}
    groups = {
        "train_legacy": datasets["trust"] + datasets["habit"],
        "train_open": datasets["open_single"] + datasets["open_multi"],
        "dev_open": [ep["events"] for ep in dev],
        "dev_suite_a": [list(legacy_events(ep)) for ep in a_dev],
        "suite_a": [list(legacy_events(ep)) for ep in a],
        "b1_b2": legacy[B.B1] + legacy[B.B2],
        "b4": [ep["events"] for ep in extra[B4]],
        "c4_c6_b3": legacy[B.C4] + legacy[B.C6] + legacy[B.B3],
    }
    banks = {k: inventory(episodes) for k, episodes in groups.items()}
    flexible = {"train_legacy", "dev_suite_a", "suite_a", "c4_c6_b3"}
    report = {}
    keys = list(banks)
    for i, left in enumerate(keys):
        for right in keys[i + 1:]:
            x, y = banks[left], banks[right]
            allowed = set()
            if {left, right} <= flexible:
                allowed |= {"attr", "value"}
                if "train_legacy" not in (left, right):
                    allowed.add("template")
                if {left, right} == {"suite_a", "c4_c6_b3"}:
                    allowed |= {"name", "surface"}
            if right == "b1_b2" and left in ("dev_suite_a", "suite_a") or left == "b1_b2" and right == "c4_c6_b3":
                allowed.add("template")  # B1 intentionally uses the same held-out templates as 03.
            intersections = {k: x[k] & y[k] for k in x}
            violations = {k: sorted(v)[:3] for k, v in intersections.items() if v and k not in allowed}
            if violations:
                raise ValueError(f"Data leakage between {left} and {right}: {violations}")
            report[f"{left}/{right}"] = {k: len(v) for k, v in intersections.items()}
    if any(word in NOTE_RULE_V3 + NOTE_SYSTEM_V3 for word in FORBIDDEN_PROMPT):
        raise ValueError("Topic or trust literals leaked into the writer prompt")
    if not S.pools_valid():
        raise ValueError("02b synthetic template seal failed")
    return dict(pairwise=report, cardinalities={k: {f: len(v) for f, v in bank.items()} for k, bank in banks.items()}), legacy


def budget_report(tokenizer, pools, a, dev, a_dev, extra, legacy):
    sets = {key: Counter(new for bucket in pools[key].values() for _, _, new in bucket) for key in pools}
    eval_events = {B.A: [list(legacy_events(ep)) for ep in a],
                   "dev_suite_a": [list(legacy_events(ep)) for ep in a_dev],
                   "dev_open": [ep["events"] for ep in dev], B4: [ep["events"] for ep in extra[B4]]} | legacy
    for key, episodes in eval_events.items():
        rows = [[t[2] for t in transitions(e)] for e in episodes]
        sets[key] = Counter(note for row in rows for note in row)
        sets[f"{key}_final"] = Counter(row[-1] for row in rows)
    strings = sorted(set().union(*sets.values()))
    cache = {}
    for _, batch in R.batches(strings, 4096):
        ids = tokenizer(batch, add_special_tokens=False, verbose=False)["input_ids"]
        cache.update((s, (len(s.encode("utf-8")), len(t))) for s, t in zip(batch, ids, strict=True))

    def sizes(note):
        if note not in cache:
            cache[note] = (len(note.encode("utf-8")), len(tokenizer.encode(note, add_special_tokens=False)))
        return cache[note]

    report = {}
    for key, notes in sets.items():
        measured = Counter()
        pressure = 0
        for note, n in notes.items():
            byte, token = sizes(note)
            if byte > 80 or token > 24:
                if key not in (B.C4, B.C6, f"{B.C4}_final", f"{B.C6}_final"):
                    raise ValueError(f"Over-budget canonical {key}: {byte} B/{token} tok {note}")
                pressure += n
                # These suites deliberately exceed full capacity. Keep only whole fields in the diagnostic projection.
                parts = note.split(";")
                while byte > 80 or token > 24:
                    parts.pop()
                    byte, token = sizes(";".join(parts) or "无")
            measured[byte, token] += n
        report[key] = dict(n=sum(measured.values()), max_bytes=max(b for b, _ in measured),
                           max_tokens=max(t for _, t in measured), overflow=0, projected_from_over_budget=pressure)
    return report


def data(c):
    official = S.material(dict(seed=1702, eval_pairs=c["eval_pairs"]))
    extra = B.extra_suites(official, c["eval_pairs"], 1702)
    extra[B4] = b4_material(c["tiny"])
    dev = heldout(DEV_CASES, DEV_NAMES)
    a_dev = a_development(c)
    datasets = training(c)
    pools = train_pools(datasets)
    splits, legacy = separation(datasets, dev, a_dev, official, extra)
    return official, extra, dev, a_dev, pools, splits, legacy


def fixture(path):
    import string
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config

    specials = ["[UNK]", "[PAD]", "[EOS]", "[USER]", "[ASSISTANT]", "[SYSTEM]"]
    content = json.dumps([S.FORMS, S.POOLS, S.TOPICS, S.ITEMS, S.QUESTION_FORMS, S.SYSTEM_PROMPT,
                          B.B_NAMES, B.B_TOPICS, B.CASUAL, NOTE_RULE_V3, NOTE_SYSTEM_V3, OPEN_TRAIN_SCENARIOS,
                          OPEN_NAMES, DEV_NAMES, DEV_A_NAMES, B4_NAMES, DEV_CASES, B4_CASES, B4_MULTI], ensure_ascii=False)
    chars = sorted(set(content + string.printable + "无长期准确不实历程资料第轮新回合便签反馈") - set(string.whitespace))
    vocab = {item: i for i, item in enumerate(specials + chars + ["核实"])}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
    tok.chat_template = ("{% for m in messages %}{% if m.role == 'system' %}[SYSTEM] {{ m.content }} "
                         "{% elif m.role == 'user' %}[USER] {{ m.content }} "
                         "{% else %}[ASSISTANT] {{ m.content }} [EOS]{% endif %}{% endfor %}"
                         "{% if add_generation_prompt %}[ASSISTANT] {% endif %}")
    tok.save_pretrained(path)
    torch.manual_seed(17031)
    cfg = Qwen3Config(vocab_size=len(vocab), num_hidden_layers=8, hidden_size=24, intermediate_size=32,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=12,
                      eos_token_id=2, pad_token_id=1, tie_word_embeddings=True)
    R.AutoModelForCausalLM.from_config(cfg).save_pretrained(path)
    hashes = R.hashes(path, sorted(path.glob("*")))
    (path / "SHA256SUMS.txt").write_text("".join(f"{h}  {k}\n" for k, h in hashes.items()), encoding="utf-8")


def legacy_hashes(extra):
    from hashlib import sha256

    rows = {key: val for key, val in extra.items() if key != B4}
    return {name: sha256((json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")).hexdigest()
            for name, obj in zip(PREVIOUS, (rows, B.public_queries(rows)), strict=True)}


def memory_protocol(root, c, p, requested):
    if c["tiny"] and requested:
        raise ValueError("The pinned official 02b adapter is incompatible with the CPU fixture")
    mock = c["tiny"]
    source = None if mock else Path(requested or R.ROOT / "runs/1.7B-02b-full-1600").resolve()
    if mock:
        parent = S.DEFAULTS | S.FIXED | {"mem_dim": 8}
    else:
        previous = R.read(source / "protocol.json")
        if previous["experiment"] != "1.7B-02b" or previous["revision"] != R.REVISION or previous["model_files"] != p["model_files"]:
            raise ValueError("Pinned 02b checkpoint provenance mismatch")
        R.verify(source, S.SEALED_EVAL_02)
        R.verify(source, B.PIN)
        parent = previous["config"]
    keys = ("layers", "mem_dim", "n_states", "slots_per_state", "routing", "read_mode", "memory", "write_source",
            "route_temperature", "decay_bias", "beta_bias", "slot_bias", "chunk_size", "write_sub_batch")
    mc = {key: parent[key] for key in keys} | {key: c[key] for key in ("tiny", "device", "dtype", "eval_batch_size")}
    hashes = B.PIN
    if mock:
        torch.manual_seed(170311)
        _, _, mm = R.load_model(p | {"config": mc}, True)
        path = B.mem_adapter(root)
        R.save_file({k: v.detach().cpu().contiguous() for k, v in mm.state_dict().items()}, path)
        hashes = R.hashes(root, [path])
        S.release(mm)
    return dict(config=mc, mock=mock, source=None if mock else str(source), hashes=hashes)


def prepare(root, args):
    c = {key: getattr(args, key) for key in DEFAULTS}
    c.update(dtype="float32" if c["tiny"] else "bfloat16", max_new_tokens=12)
    if (any(v <= 0 for k, v in c.items() if type(v) in (int, float) and k != "lora_dropout") or
            0 > c["lora_dropout"] or c["lora_dropout"] >= 1 or c["train_pool"] < 24 or c["train_pool"] % 4 or
            c["batch_size"] < 4 or (c["lora_r"], c["lora_alpha"]) != (16, 32) or c["tiny"] and c["device"] != "cpu" or
            c["min_lr"] > c["lr"]):
        raise ValueError("Invalid phase configuration, see --help")
    a, extra, dev, a_dev, pools, splits, legacy = data(c)
    targets = budget_report(R.AutoTokenizer.from_pretrained(R.MODEL, local_files_only=True), pools, a, dev, a_dev, extra, legacy)
    official_model = R.model_manifest(R.MODEL)
    root.mkdir(parents=True, exist_ok=False)
    (root / "private").mkdir()
    (root / "cold_input").mkdir()
    md = root / "fixture_model" if c["tiny"] else R.MODEL
    if c["tiny"]:
        fixture(md)
    streams, queries, truth = S.seal(a)
    qs = B.public_queries(extra)
    exact = c["eval_pairs"] == 24
    p = dict(experiment="1.7B-03b", config=c, eval_seed=1702, train_seed=c["seed"],
             revision="tiny-fixture" if c["tiny"] else R.REVISION, model_dir=str(md),
             model_files=R.model_manifest(md) if c["tiny"] else official_model,
             model_manifest_sha256=R.digest(md / "SHA256SUMS.txt"), official_model_files=official_model,
             scripts=R.hashes(R.ROOT, [R.ROOT / "tools" / name for name in FILES]),
             upstream=R.hashes(R.UPSTREAM, [R.UPSTREAM / f for f in ("memkv.py", "data.py", "train.py")]),
             suite_a_official=exact, official_eval_02_sha256=S.SEALED_EVAL_02, legacy_eval03=legacy_hashes(extra),
             counts={B.A: [len(streams), len(queries)]} | {k: [len(v), len(qs[k])] for k, v in extra.items()},
             dev_counts=dict(suite_a_dev=len(a_dev), dev_open=len(dev)), canonical_budget=targets, separation=splits,
             transition_buckets={k: {b: len(v) for b, v in rows.items()} for k, rows in pools.items()},
             prompts=dict(note_system=NOTE_SYSTEM_V3, note_rule=NOTE_RULE_V3, reader_system=S.SYSTEM_PROMPT),
             budgets=dict(bytes=80, tokens=24), gates=GATES, bootstrap=BOOTSTRAP,
             selection="Mean of isolated Suite A-style dev and dev_open frozen-reader exact-match; then Suite A-style note EM; then earliest step.")
    p["memkv"] = memory_protocol(root, c, p, args.memkv_run_dir)
    items = {"protocol.json": p, "private/eval_streams.json": streams, "cold_input/queries.json": queries,
             "private/truth.json": truth, "private/eval_extra.json": extra, "cold_input/queries_extra.json": qs,
             "private/dev_open.json": dev, "private/suite_a_dev.json": a_dev}
    hashes = {k: R.emit(root / k, v) for k, v in items.items()}
    if p["memkv"]["mock"]:
        hashes.update(p["memkv"]["hashes"])
    if exact:
        if any(hashes[k] != v for k, v in S.SEALED_EVAL_02.items()) or p["legacy_eval03"] != PREVIOUS:
            raise ValueError("Official Suite A or legacy 03 evaluation hashes differ")
        print("SEALED_EVAL_02_MATCH: all three Suite A files; SEALED_LEGACY_03_MATCH: B1/B2/B3/C4/C6", flush=True)
    R.emit(root / "inputs.json", hashes)
    print(f"ZERO_LEAKAGE_OK: {len(splits['pairwise'])} pairwise checks; banks={p['counts']}; dev={p['dev_counts']}", flush=True)
    print(f"OFFICIAL_TOKENIZER_BUDGET_OK: {targets}", flush=True)


class LoRALinear(B.LoRALinear):
    def __init__(self, base, c):
        super().__init__(base, c["lora_r"], c["lora_alpha"])
        self.dropout = nn.Dropout(c["lora_dropout"])

    def forward(self, x):
        out = self.base(x)
        if self.enabled:
            hidden = nn.functional.linear(self.dropout(x), self.A.to(x.dtype))
            out = out + nn.functional.linear(hidden, self.B.to(x.dtype)) * self.scale
        return out


def attach(model, c):
    adapters = {}
    for i, layer in enumerate(model.model.layers):
        for group, keys in B.PROJECTIONS.items():
            parent = getattr(layer, group)
            for key in keys:
                adapter = LoRALinear(getattr(parent, key), c)
                setattr(parent, key, adapter)
                adapters[f"model.layers.{i}.{group}.{key}"] = parent, key, adapter
    count = sum(w.numel() for w in B.lora_tensors(adapters).values())
    if not c["tiny"] and count != 17_432_576:
        raise ValueError(f"Unexpected LoRA parameter count {count}")
    return adapters


def note_prompt(old, turn):
    return f"{NOTE_RULE_V3}\n旧便签：{old}\n新回合：{turn}"


def answer_batch(tok, rows, c):
    examples = [S.render_ids(tok, note_prompt(old, turn), c, target, system=NOTE_SYSTEM_V3)
                for old, turn, target in rows]
    ids, mask, labels = S.teacher_batch(tok, examples)
    first = min(len(p) for p, _ in examples) - 1
    return dict(input_ids=ids, attention_mask=mask, position_ids=S.right_positions(ids), use_cache=False), labels, first


def teacher_loss(model, batch, *, full=False):
    inputs, labels, first = batch
    start = 0 if full else first
    out = model(**inputs, logits_to_keep=0 if full else labels.shape[1] - first)
    return S.shifted_ce(out.logits[:, :-1].float(), labels[:, start + 1:])


@lru_cache(maxsize=1)
def official_tokenizer():
    return R.AutoTokenizer.from_pretrained(R.MODEL, local_files_only=True)


@torch.no_grad()
def writer_probe(model, tok, adapters, rows, c):
    model.eval()
    batch = answer_batch(tok, rows, c)
    inputs, labels, first = batch
    keep = labels.shape[1] - first
    with B.naked_base(adapters):
        original = model(**inputs, logits_to_keep=keep).logits
    diff = (original - model(**inputs, logits_to_keep=keep).logits).abs().max().item()
    ce = (teacher_loss(model, batch) - teacher_loss(model, batch, full=True)).abs().max().item()
    return dict(no_lora_diff=diff, teacher_loss_full_logits_ce_max_abs=ce)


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
            out = S.generate(model, tok, prompts, c, cap=24, system=NOTE_SYSTEM_V3)
            for i, pred in zip(active, out, strict=True):
                note = B.clipped_note(tok, pred, c, eos)
                if c["tiny"]:
                    text = note["text"]
                    while len(official_tokenizer().encode(text, add_special_tokens=False)) > 24:
                        text = text[:-1].rstrip()
                    if text != note["text"]:
                        note.update(text=text, bytes=len(text.encode("utf-8")), tokens=len(S.encode(tok, text, c)), clipped=True)
                notes[i] = note["text"]
                rows[i].append(note)
        traces.extend(rows)
    return traces


def validation_inputs(root):
    a = R.read(root / "private/suite_a_dev.json")
    dev = R.read(root / "private/dev_open.json")
    streams, queries, truth = S.seal(a)
    result = {"suite_a": (streams, queries, [q["gold"] for q in truth["queries"]], [list(legacy_events(ep)) for ep in a]),
              "dev_open": ([e["turns"] for e in dev], B.public_queries({"dev": dev})["dev"],
                           [g for ep in dev for g in ep["gold"]], [e["events"] for e in dev])}
    return result


def evaluate_writer(model, tok, adapters, sets, c):
    model.eval()
    result = {}
    for key, (streams, queries, gold, events) in sets.items():
        notes = [row[-1]["text"] for row in rollout(model, tok, streams, c)]
        with B.naked_base(adapters):
            outputs = B.answers(model, tok, queries, c, evidence=notes)
        targets = [list(transitions(e))[-1][2] for e in events]
        result[key] = dict(trajectories=len(streams), queries=len(queries),
                           note_exact_matches=sum(x == y for x, y in zip(notes, targets, strict=True)),
                           reader_hits=sum(S.normalize(o["text"]) == g for o, g in zip(outputs, gold, strict=True)),
                           mean_bytes=sum(len(n.encode("utf-8")) for n in notes) / len(notes))
        item = result[key]
        item.update(note_exact_match=item["note_exact_matches"] / len(streams), frozen_reader_accuracy=item["reader_hits"] / len(queries))
    result["selection_score"] = (result["suite_a"]["frozen_reader_accuracy"] + result["dev_open"]["frozen_reader_accuracy"]) / 2
    return result


def sample_allocation(width):
    counts = dict.fromkeys(ALLOC, 1)
    for _ in range(width - len(counts)):
        task = max(counts, key=lambda k: width * ALLOC[k] - 16 * counts[k])
        counts[task] += 1
    return counts


def adapter_digest(tensors):
    from hashlib import sha256

    digest = sha256()
    for key, value in sorted(tensors.items()):
        digest.update(f"{key}:{tuple(value.shape)}:{value.dtype}\n".encode())
        digest.update(memoryview(value.detach().contiguous().cpu().numpy()).cast("B"))
    return digest.hexdigest()


def hot_ref(model, tok, adapters, root, c):
    width = c["eval_batch_size"]
    queries = R.read(root / "cold_input/queries.json")
    n = min(64, len(queries))
    queries = queries[:math.ceil(n / width) * width]
    streams = R.read(root / "private/eval_streams.json")
    limit = math.ceil((max(q["row"] for q in queries) + 1) / width) * width
    notes = [seq[-1]["text"] for seq in rollout(model, tok, streams[:limit], c)]
    with B.naked_base(adapters):
        pred = B.answers(model, tok, queries, c, evidence=notes)
    return [dict(**ans, note=notes[ans["evidence_row"]]) for ans in pred[:n]]


def train(root, p):
    c = p["config"]
    torch.manual_seed(c["seed"])
    rng = random.Random(c["seed"])
    model, tok, _ = R.load_model(p, False)
    before = R.frozen_digest(model)
    adapters = attach(model, c)
    tensors = B.lora_tensors(adapters)
    if {id(x) for x in model.parameters() if x.requires_grad} != {id(x) for x in tensors.values()}:
        raise ValueError("Unexpected trainable base tensors")
    opt = torch.optim.AdamW(list(tensors.values()), lr=c["lr"], weight_decay=c["weight_decay"])
    pools = train_pools(training(c))
    probe = writer_probe(model, tok, adapters, [pools["habit"]["first-mention"][0], pools["open_multi"]["cand-2"][0]], c)
    if any(not math.isfinite(v) or v > GATES[k] for k, v in probe.items()):
        raise ValueError(f"Failed writer equivalence: {probe}")
    cuda = tok.device.type == "cuda"
    if cuda:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    dev = validation_inputs(root)
    allocation = sample_allocation(c["batch_size"])
    bucket_order = {task: sorted(b) for task, b in pools.items()}
    counts = {task: Counter() for task in pools}
    offset = Counter()
    curve, best, best_weights = [], (), None
    log = root / "train_log.jsonl"
    with log.open("x", encoding="utf-8") as handle:
        for step in range(1, c["steps"] + 1):
            batch = []
            for task, n in allocation.items():
                keys = bucket_order[task]
                for _ in range(n):
                    key = keys[offset[task] % len(keys)]
                    offset[task] += 1
                    counts[task][key] += 1
                    batch.append(rng.choice(pools[task][key]))
            rng.shuffle(batch)
            lr = B.learning_rate(step, c)
            for g in opt.param_groups:
                g["lr"] = lr
            model.train()
            opt.zero_grad(set_to_none=True)
            with R.timing(tok.device, times := {}):
                loss = 0.
                for _, mini in R.batches(batch, c["train_micro_batch_size"]):
                    value = teacher_loss(model, answer_batch(tok, mini, c)).sum() / len(batch)
                    if not torch.isfinite(value):
                        raise ValueError("Nonfinite training loss")
                    value.backward()
                    loss += value.item()
                grad = torch.nn.utils.clip_grad_norm_(list(tensors.values()), c["grad_clip"], error_if_nonfinite=True)
                opt.step()
            row = dict(step=step, loss=loss, grad_norm=grad.item(), lr=lr, runtime=times)
            if step % c["eval_every"] == 0 or step == c["steps"]:
                if cuda:
                    model.gradient_checkpointing_disable()
                    model.disable_input_require_grads()
                scores = evaluate_writer(model, tok, adapters, dev, c)
                snapshot = {key: w.detach().to(device="cpu", copy=True).contiguous() for key, w in tensors.items()}
                row["validation"] = dict(step=step, lora_tensor_sha256=adapter_digest(snapshot), **scores)
                curve.append(row["validation"])
                rank = (scores["selection_score"], scores["suite_a"]["note_exact_match"], -step)
                if rank > best:
                    best, best_weights = rank, snapshot
                if cuda and step < c["steps"]:
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                    model.enable_input_require_grads()
                print(f"Step {step}: loss={loss:.5g}, selection={rank[0]:.4f}, best step={-best[2]}", flush=True)
            handle.write(json.dumps(row, allow_nan=False) + "\n")
            if "validation" in row or step % 10 == 0:
                handle.flush()
    with B.naked_base(adapters):
        after = R.frozen_digest(model)
    if before != after:
        raise ValueError("Training changed frozen weights")
    path = root / "cold_input/note_lora.safetensors"
    if path.exists():
        raise FileExistsError(path)
    R.save_file(best_weights, path)
    B.load_lora(adapters, path)
    model.eval()
    hot = hot_ref(model, tok, adapters, root, c)
    R.emit(root / "hot_ref.json", hot)
    R.emit(root / "train_summary.json", dict(pid=os.getpid(), base_before=before, base_after=after, **probe,
                                            trainable_parameters=sum(w.numel() for w in tensors.values()), samples=counts,
                                            allocation=allocation, hot_queries=len(hot), curve=curve,
                                            selected_step=-best[2], selected_lora_tensor_sha256=adapter_digest(best_weights),
                                            sha256=R.hashes(root, (path, log, root / "hot_ref.json"))))
    print(f"Selected step {-best[2]}; {probe}", flush=True)


def cold_banks(method):
    return SUITES if method == LORA else MIRRORED


def public(root, p):
    queries = {B.A: R.read(root / "cold_input/queries.json")} | R.read(root / "cold_input/queries_extra.json")
    if set(queries) != set(SUITES):
        raise ValueError("Unexpected public suite set")
    for key, rows in queries.items():
        if len(rows) != p["counts"][key][1] or any(set(q) != {"qid", "row", "question"} or q["qid"] != i or
                   not 0 <= q["row"] < p["counts"][key][0] or not isinstance(q["question"], str) for i, q in enumerate(rows)):
            raise ValueError(f"Invalid public schema for {key}")
    return queries


def cold_write(root, p):
    c = p["config"]
    info = dict(pid=os.getpid(), methods={}, states={}, sha256={}, inputs=R.hashes(root, [root / k for k in
                ("cold_input/note_lora.safetensors", "private/eval_streams.json", "private/eval_extra.json")]))
    streams = B.read_streams(root)
    model, tok, _ = R.load_model(p, False)
    adapters = attach(model, c)
    B.load_lora(adapters, root / "cold_input/note_lora.safetensors")
    model.eval()
    (root / "note_traces").mkdir(exist_ok=False)
    for method in (LORA, HEURISTIC):
        info["methods"][method] = {}
        for bank in cold_banks(method):
            with R.timing(tok.device, runtime := {}):
                if method == HEURISTIC:
                    with B.naked_base(adapters):
                        traces = rollout(model, tok, streams[bank], c)
                else:
                    traces = rollout(model, tok, streams[bank], c)
            for path, payload in ((B.note_file(root, method, bank), [t[-1]["text"] for t in traces]),
                                  (B.trace_file(root, method, bank), traces)):
                info["sha256"][path.relative_to(root).as_posix()] = R.emit(path, payload)
            info["methods"][method][bank] = B.note_stats(traces) | dict(runtime=runtime)
        print(f"Cold wrote {method}", flush=True)
    del adapters, model, tok
    if torch.device(c["device"]).type == "cuda":
        torch.cuda.empty_cache()
    spec = p["memkv"]
    source = None if spec["mock"] else Path(spec["source"])
    if source is not None:
        B.copy_new(source / "cold_input/adapter.safetensors", B.mem_adapter(root), B.PIN["cold_input/adapter.safetensors"])
    info["sha256"].update(R.hashes(root, [B.mem_adapter(root)]))
    model, tok, mm = B.use_memory(root, p)
    for bank in MIRRORED:
        path = B.state_file(root, bank)
        reuse = source is not None and bank == B.A and p["suite_a_official"]
        with R.timing(tok.device, runtime := {}):
            if reuse:
                B.copy_new(source / "cold_input/states_bf16.safetensors", path, B.PIN["cold_input/states_bf16.safetensors"])
            else:
                B.write_state(path, mm, tok, streams[bank], spec["config"])
        info["sha256"].update(R.hashes(root, [path]))
        info["states"][bank] = dict(file_bytes=path.stat().st_size, reused_02b=reuse, runtime=runtime)
    R.emit(root / "cold_write_runtime.json", info)


def cold_inputs(root):
    return ([B.note_file(root, method, bank) for method in (LORA, HEURISTIC) for bank in cold_banks(method)] +
            [B.state_file(root, bank) for bank in MIRRORED] +
            [B.mem_adapter(root), root / "cold_input/queries.json", root / "cold_input/queries_extra.json"])


def guard(root, p, inputs):
    def norm(path):
        return os.path.normcase(os.path.abspath(path))

    mdl = Path(p["model_dir"])
    reads = set(inputs) | {mdl / f for f in p["model_files"]}
    writes = {B.output_file(root, method, bank) for method in COLD for bank in cold_banks(method)}
    writes.add(root / "cold_read_runtime.json")
    if any(path.resolve() != path for path in reads | writes):
        raise ValueError("Cold input or output crosses a filesystem link")
    readable, writable = ({norm(path) for path in paths} for paths in (reads, writes))
    prefix = norm(root) + os.sep

    def hook(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            target = norm(os.fsdecode(args[0]))
            if target.startswith(prefix):
                write = args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
                if target not in (writable if write else readable) or norm(os.path.realpath(target)) != target:
                    raise PermissionError(f"Forbidden cold reader path: {target}")

    sys.addaudithook(hook)
    paths = ["private/truth.json", "private/eval_streams.json", "private/eval_extra.json", "private/dev_open.json",
             "private/suite_a_dev.json", "hot_ref.json", "cold_input/note_lora.safetensors",
             B.trace_file(root, LORA, B.A).relative_to(root).as_posix()]
    for name in paths:
        try:
            with (root / name).open("rb"):
                pass
        except PermissionError:
            continue
        raise RuntimeError(f"Cold guard failed to block {name}")
    return paths


def cold_read(root, p):
    c = p["config"]
    inputs = cold_inputs(root)
    blocked = guard(root, p, inputs)
    info = dict(pid=os.getpid(), private_open_blocked=True, guard_selftest=blocked, inputs=R.hashes(root, inputs), sha256={})
    queries = public(root, p)
    notes = {(method, bank): R.read(B.note_file(root, method, bank)) for method in (LORA, HEURISTIC) for bank in cold_banks(method)}
    if any(len(v) != p["counts"][bank][0] or any(not isinstance(t, str) for t in v) for (_, bank), v in notes.items()):
        raise ValueError("Invalid final-note bank")
    (root / "cold_outputs").mkdir(exist_ok=False)
    info["conditions"] = {}
    model, tok, _ = R.load_model(p, False)
    info["unmodified_reader_sha256"] = R.frozen_digest(model)
    for method in (LORA, HEURISTIC, DONOR, B.ZERO):
        info["conditions"][method] = {}
        for bank in cold_banks(method):
            evidence = None if method == B.ZERO else notes[HEURISTIC if method == HEURISTIC else LORA, bank]
            rows = [q["row"] ^ 1 for q in queries[bank]] if method == DONOR else None
            with R.timing(tok.device, runtime := {}):
                pred = B.answers(model, tok, queries[bank], c, evidence=evidence, rows=rows)
            path = B.output_file(root, method, bank)
            info["sha256"][path.relative_to(root).as_posix()] = R.emit(path, pred)
            info["conditions"][method][bank] = runtime
    del model, tok
    if torch.device(c["device"]).type == "cuda":
        torch.cuda.empty_cache()
    model, tok, mm = B.use_memory(root, p)
    info["memkv_reader_base_sha256"] = R.frozen_digest(model)
    for method in (B.MEM, HYBRID):
        info["conditions"][method] = {}
        for bank in MIRRORED:
            evidence = notes[LORA, bank] if method == HYBRID else None
            with R.timing(tok.device, runtime := {}), R.safe_open(B.state_file(root, bank), framework="pt") as handle:
                pred = B.answers(model, tok, queries[bank], c, evidence=evidence, mm=mm, handle=handle)
            path = B.output_file(root, method, bank)
            info["sha256"][path.relative_to(root).as_posix()] = R.emit(path, pred)
            info["conditions"][method][bank] = runtime
    R.emit(root / "cold_read_runtime.json", info)
    print(f"Cold read complete: {len(info['sha256'])} banks, private open blocked", flush=True)


def reference(root, p):
    c = p["config"]
    model, tok, _ = R.load_model(p, False)
    streams, queries = B.read_streams(root), public(root, p)
    extra = R.read(root / "private/eval_extra.json")
    (root / "reference_outputs").mkdir(exist_ok=False)
    info = dict(pid=os.getpid(), unmodified_reader_sha256=R.frozen_digest(model), runtime={}, sha256={}, open_domain_sanity={})
    # Fail fast on the three open-domain banks before the longer legacy references.
    for bank in (*SANITY, *(key for key in MIRRORED if key not in SANITY)):
        evidence = ["\n".join(f"第{i + 1}轮：{t}" for i, t in enumerate(row)) for row in streams[bank]]
        with R.timing(tok.device, runtime := {}):
            pred = B.answers(model, tok, queries[bank], c, evidence=evidence)
        path = B.output_file(root, B.TEXT, bank)
        info["sha256"][path.relative_to(root).as_posix()] = R.emit(path, pred)
        info["runtime"][bank] = runtime
        if bank in SANITY:
            gold = [v for ep in extra[bank] for v in ep["gold"]]
            hits = sum(S.normalize(out["text"]) == g for out, g in zip(pred, gold, strict=True))
            acc = hits / len(gold)
            info["open_domain_sanity"][bank] = dict(hits=hits, n=len(gold), accuracy=acc, passed=acc >= GATES["reference_b1_b2_b4"])
    R.emit(root / "reference_runtime.json", info)
    print(f"Frozen full-text sanity at 0.85: {info['open_domain_sanity']}", flush=True)
    if not c["tiny"] and not all(v["passed"] for v in info["open_domain_sanity"].values()):
        raise ValueError("Frozen full-text sanity failed on B1/B2/B4")


def rename_stats(stats):
    comparisons = {f"{l}_vs_{r}": f"{V3[l]}_vs_{V3[r]}" for l, r in B.CONTRASTS}
    for groups in stats.values():
        for group in groups.values():
            if "metrics" in group:
                group["metrics"] = {V3[k]: v for k, v in group["metrics"].items()}
                group["comparisons"] = {comparisons[k]: v for k, v in group["comparisons"].items()}
    return stats


def renamed_cases(cases):
    return {bank: [row | {"conditions": {V3[k]: v for k, v in row["conditions"].items()}} for row in rows]
            for bank, rows in cases.items()}


def score(root, p):
    cases = B.case_metadata(root)
    for bank, rows in cases.items():
        methods = (B.LORA,) if bank == B.B3 else (*B.COLD, B.TEXT)
        pred = {key: R.read(B.output_file(root, V3[key], bank)) for key in methods}
        if any(len(values) != len(rows) for values in pred.values()):
            raise ValueError(f"Output bank has wrong length: {bank}")
        for i, row in enumerate(rows):
            if any(outputs[i]["qid"] != i for outputs in pred.values()):
                raise ValueError(f"Output order mismatch: {bank}/{i}")
            text = {key: S.normalize(values[i]["text"]) for key, values in pred.items()}
            row["conditions"] = {k: dict(answer=v, exact=v == row["gold"], donor_exact=v == row["donor_gold"]) for k, v in text.items()}
    hot = R.read(root / "hot_ref.json")
    cold = R.read(B.output_file(root, LORA, B.A))
    notes = R.read(B.note_file(root, LORA, B.A))
    expected = min(64, len(cold))
    n_exact = sum(h["ids"] == cold[i]["ids"] and h["note"] == notes[cold[i]["evidence_row"]] for i, h in enumerate(hot))
    if n_exact != expected or len(hot) != expected:
        raise ValueError(f"Hot/cold diverged: {n_exact}/{expected}")
    phase_names = ("train_summary", "cold_write_runtime", "cold_read_runtime", "reference_runtime")
    case_hash = R.emit(root / "case_scores.json", renamed_cases(cases))
    result = dict(experiment=p["experiment"], hot_cold=dict(queries=expected, exact_ids=n_exact, exact_notes=n_exact),
                  groups=rename_stats(B.statistics(cases, p)), oracle_capacity=B.capacity(root, p), case_scores_sha256=case_hash,
                  open_domain_sanity=R.read(root / "reference_runtime.json")["open_domain_sanity"],
                  phases={k: R.digest(root / f"{k}.json") for k in phase_names})
    R.emit(root / "result.json", result)
    print(f"Score complete: hot/cold {n_exact}/{expected} exact tokens and notes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="phase", required=True)
    phases = {"train": train, "cold-write": cold_write, "cold-read": cold_read, "reference": reference, "score": score}
    for name in ("prepare", *phases):
        cli = subs.add_parser(name)
        cli.add_argument("--run-dir", type=Path, required=True)
        if name == "prepare":
            for key, default in DEFAULTS.items():
                options = {"action": "store_true"} if isinstance(default, bool) else {"type": type(default)}
                cli.add_argument("--" + key.replace("_", "-"), default=default, **options)
            cli.add_argument("--memkv-run-dir", type=Path)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    R.libraries()
    if args.phase == "prepare":
        prepare(root, args)
    else:
        p = R.read(root / "protocol.json")
        if p["experiment"] != "1.7B-03b":
            raise ValueError("Wrong run protocol")
        R.verify(R.ROOT, p["scripts"])
        R.verify(R.UPSTREAM, p["upstream"])
        if args.phase != "cold-read":
            R.verify(root, R.read(root / "inputs.json"))
        phases[args.phase](root, p)


if __name__ == "__main__":
    main()
