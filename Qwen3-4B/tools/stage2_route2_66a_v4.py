"""4B-66a-v4. Seven stage, offline frozen-backbone experiment."""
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

DRAWS = 10_000
LAYER_SPEC = R66aV2.LAYER_SPEC_66A
CONTENT_IDS = R66aV2.CONTENT_IDS_66A
SYNTAX_IDS = R66aV2.SYNTAX_IDS_66A
VALUE_IDS = R66aV2.VALUE_IDS_66A
MAIN_INJECT_LAYERS = R66aV2.DEFAULT_INJECT_LAYERS  # (16, 18, 20)
REL_CAP = R66aV2.DEFAULT_REL_CAP  # 0.35
LAMBDA_CANDS = (0.5, 1.0, 1.5)

from stage2_route2_66a_v3 import *
import copy
import itertools
import types
ISOLATED=False
import stage2_route2_66a_v3 as V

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

PUBLIC = "cold_input/exam_v4.json"
LABELS = "private/labels_v4.json"
TRAIN = "private/train_dev_v4.json"
OPS_META = "train_ops.json"
DIAG_OPS = "diag_ops_v4.json"
WIRE_REPORT = "train_wire.json"
DIAG_WIRE = "diag_wire_v4.json"
EVAL_BLIND = "eval_blind.json"
WIRE_META = "cold_input/wire_meta.json"
CHAR6_MODEL = "cold_input/char6gram_256k.json"
PARITY_JOBS = "cold_input/parity_jobs.json"
STATES = "cold_input/verify_states.safetensors"
HOT = "hot.safetensors"
COLD = "cold.safetensors"

# Matched-budget operator & wire arms (L18_only dropped; R0 vs R1 matched + 2 zero-training R1 inference ablations!)
OP_ARMS = ("Full_SpanFree_66a_v4", "single_timescale")
OP_WEIGHT_FILES = {
    "Full_SpanFree_66a_v4": "cold_input/op_full_v4.safetensors",
    "single_timescale": "cold_input/op_single_timescale_v4.safetensors",
}
PROJ_WEIGHT_FILES = {
    "R1_ReaderV2_v4": "cold_input/proj_r1_reader_v2.safetensors",
    "R0_Stage3A_no_exist": "cold_input/proj_r0_stage3a.safetensors",
    "single_timescale_R1": "cold_input/proj_single_timescale_r1.safetensors",
}

ALL_ARMS = (
    "R1_ReaderV2_v4",
    "R0_Stage3A_no_exist",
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
    "cold_verify": {PUBLIC, WIRE_META, OP_WEIGHT_FILES["Full_SpanFree_66a_v4"], PROJ_WEIGHT_FILES["R1_ReaderV2_v4"], PARITY_JOBS, STATES},
}
PHASES = ('prepare','train_ops_stage1','train_ops_stage2','train_wire','eval_blind','cold_verify','score')
LIMITS = dict(zip(PHASES,(8,30,45,45,50,12,12)))
FILES['train_wire']+=('admission.json',)
ST1 = 'cold_input/event.safetensors'
FILES['train_ops_stage1'] = (ST1,'diag_ops_stage1.json')
FILES['train_ops_stage2'] = FILES.pop('train_ops')
VISIBLE['train_ops_stage1'] = {TRAIN}
VISIBLE['train_ops_stage2'] = VISIBLE.pop('train_ops') | {ST1,'diag_ops_stage1.json'}
OLD3 = RUNS/'4B-66a-v3'
PUB3 = OLD3/'cold_input/exam_v3.json'
LAB3 = OLD3/'private/labels_v3.json'
PIN3 = 'b91f61bcb1a445e664812f1c519f71206e0dab75977b2c9146c91e538814e2df'
PIN3LAB = '37232dd968d8ee9786ee97bbdce1308b6bbd2b5ff7422ed5414ccff5ccc49950'
PINS = ('88d1bb6df4d627187d4e678266c8e05bb8a3563901f8457bf67fc182402c7537',
        '7a24dbf93b1d5242781029dc481efef5a82f3442cb2d83021dc1a6031b17f2a8',
        '2d66abdd4ebefbe135b3a4dc30a824ccaa6ce518dd9f12fa3e1b01964374cc7e')
def scripts():
    return V.scripts() | {p.name:sha(p) for p in ROOT.glob('*66a_v4.py')}

def upstream_seals():
    actual = [sha(Path(m.__file__)) for m in (O66,R66a,R66aV2)]
    check(tuple(actual)==PINS and sha(PUB3)==PIN3 and sha(LAB3)==PIN3LAB,'locked upstream hash')
    return V.upstream_seals() | dict(locks=actual,exam3=PIN3,labels3=PIN3LAB)

# Bind the locked v3 generators to private v4 tables without mutating their module globals.
LEX_V3 = copy.deepcopy(V.LEX_V3)
ROLE_SWAP_POOLS_V3 = copy.deepcopy(V.ROLE_SWAP_POOLS_V3)
IDLE_CHATS_V3 = copy.deepcopy(V.IDLE_CHATS_V3)
N1_HUMAN_BLIND_V3_24 = copy.deepcopy(V.N1_HUMAN_BLIND_V3_24)
DOMAINS = V.DOMAINS
for key in ('train_v3','dev_ood_v3','sealed_v3'):
    adv = LEX_V3[key]['advisors']
    # Extra source identities are reserved for the equal-frequency bank.
    prefix = dict(train_v3="秦",dev_ood_v3="穆",sealed_v3="骆")[key]
    LEX_V3[key]['advisors']=list(adv)+list(prefix+a+b for a in '雪竹松石' for b in '明华新川青林轩荷')

def bind(fn, **overrides):
    return types.FunctionType(fn.__code__,dict(vars(V), **overrides),fn.__name__,fn.__defaults__,fn.__closure__)

def make_lex():
    # Replace the v3 lexical atoms before rendering, including vetoes, decoys,
    # role-swap components and both sides of every human mirror.
    names = set(LEX_V3['sealed_v3']['advisors'])
    for domain in LEX_V3['sealed_v3']['domains'].values():
        names.update(domain['ents'] + domain['decoys'])
    roles = ROLE_SWAP_POOLS_V3['sealed_v3']
    names.update(roles['slots']+roles['values'])
    for row in N1_HUMAN_BLIND_V3_24:
        names.update(row[2:4])
    short = set(itertools.chain.from_iterable(LEX_V3['sealed_v3']['short_pairs']))
    pool = iter(a+b for a in '岚澜枣棠棉橘柚雁岭浦湘燕洛渔碧栖晨霞霜弦' for b in '杉莲梨溪灯塔桥洲湾阁田庭林松桐兰镇绣羽荷岗港岑舟村')
    mapping = {x:next(pool) for x in sorted(names | short)}
    subwords=re.compile("|".join(sorted(mapping,key=len,reverse=True)))
    def translate(obj):
        if isinstance(obj,dict):
            return {k:translate(v) for k,v in obj.items()}
        if isinstance(obj,(tuple,list)):
            return type(obj)(map(translate,obj))
        if isinstance(obj,str):
            return subwords.sub(lambda m:mapping[m[0]],obj)
        return obj
    lex = translate(LEX_V3['sealed_v3'])
    for k,vs in lex.items():
        if k.startswith('q_') or 'phrasings' in k:
            lex[k] = ['这次回看，'+x for x in vs]
    LEX_V3['sealed_v3'] = lex
    ROLE_SWAP_POOLS_V3['sealed_v3'] = translate(roles)
    IDLE_CHATS_V3['sealed_v3'] = ['顺便聊聊，'+x for x in IDLE_CHATS_V3['sealed_v3']]
    N1_HUMAN_BLIND_V3_24[:] = translate(N1_HUMAN_BLIND_V3_24)
    # Train-only phrasing diversity expansion (strictly train_v3 ONLY; dev_ood_v3 & sealed_v3 untouched; 0-leak verified!)
    LEX_V3['train_v3']['pos_phrasings'] = list(LEX_V3['train_v3']['pos_phrasings']) + [
        "用了{x}一整周下来感觉稳稳当当，挑不出毛病",
        "{x}上手非常跟手，用着特别顺心",
        "换成{x}之后省了不少心力，整体体验很不错",
        "这段时间一直用{x}，确实靠谱又舒服",
        "试了一阵子{x}，表现相当扎实，很合我心意",
        "{x}用起来挺利索，越用越觉得选对了",
        "拿{x}应付日常完全游刃有余，很让人省心",
        "亲自体验过{x}后觉得质感在线，用着很踏实",
        "改用{x}这段日子特别顺当，基本没出过岔子",
        "实际上手{x}以后发现比预想还要好使，挺满意",
        "{x}各方面都挺贴合习惯，用起来毫无压力",
        "用过{x}才发现确实好用，每次都挺舒坦",
    ]
    LEX_V3['train_v3']['neg_phrasings'] = list(LEX_V3['train_v3']['neg_phrasings']) + [
        "用了{x}两天就各种不顺手，实在受够了",
        "{x}体验特别蹩脚，越用越让人窝火",
        "碰过一次{x}就后悔了，用着浑身不痛快",
        "试了一阵子{x}觉得问题一堆，真不想再碰",
        "{x}用起来处处别扭，简直浪费时间和精力",
        "拿着{x}折腾半天还是难用，彻底放弃了",
        "实际体验{x}远不如预期，用完心里堵得慌",
        "改用{x}之后天天添堵，真叫人受不了",
        "{x}毛病层出不穷，用着特别糟心",
        "亲自试完{x}只剩满腹牢骚，以后绝不再选",
        "每次用{x}都觉得卡顿难受，体验实在太差",
        "本来指望{x}能好用点，结果用完大失所望",
    ]
    LEX_V3['train_v3']['n3_acc_phrasings'] = list(LEX_V3['train_v3']['n3_acc_phrasings']) + [
        "先前{s}判断{topic}能够按期完成，事后验证一点不差",
        "那次{s}估测{topic}走势平稳，核对下来完全准确",
        "之前{s}说{topic}不会出纰漏，结果查证确实如此",
        "上回{s}预计{topic}进展顺利，最后证实说得很准",
        "早先{s}认为{topic}没啥风险，实际复核分毫不差",
        "前些天{s}断言{topic}能准时收尾，核查结果完全吻合",
        "上次{s}提醒{topic}按计划推进，事后看果然说中了",
        "先前{s}对{topic}的研判十分精准，复盘后完全对得上",
        "那阵子{s}拍板说{topic}稳妥可行，验证结果丝毫未偏",
        "之前{s}预测{topic}不会延误，查验下来果然分毫不差",
        "上回{s}给出{topic}顺利达标的结论，核实后准确无误",
        "早先{s}评估{topic}一切正常，最终核查完全印证了",
    ]
    LEX_V3['train_v3']['n3_inacc_phrasings'] = list(LEX_V3['train_v3']['n3_inacc_phrasings']) + [
        "先前{s}信口说{topic}绝无问题，事后验证完全相反",
        "那次{s}估测{topic}十分稳妥，核对下来错得离谱",
        "之前{s}断言{topic}不会生变，结果查证彻底翻车",
        "上回{s}预计{topic}一路顺畅，最后证实全说错了",
        "早先{s}认为{topic}毫无阻碍，实际复核严重失准",
        "前些天{s}拍胸脯说{topic}准能成，核查结果完全扑空",
        "上次{s}对{topic}的判断偏了十万八千里，事后全落空",
        "先前{s}笃定{topic}不会出岔子，复盘发现大错特错",
        "那阵子{s}口口声声说{topic}没毛病，验证结果彻底打脸",
        "之前{s}预测{topic}稳如泰山，查验下来竟完全走样",
        "上回{s}给出{topic}肯定达标的结论，核实后错漏百出",
        "早先{s}评估{topic}一切安好，最终核查证明全是误判",
    ]

make_lex()
REVERSE = {
    'N1':['哪一个最违背我的喜好','按我的感受哪个最不合适','哪个最该避开'],
    'N2':['什么最不符合现在的选择','照最新经历哪项最不合适','眼下哪个最该避开'],
    'N3':['哪位预报最不可信','哪位的消息最容易误报','谁的消息最不可靠']}
def reverse(fam, i, split):
    lead = {'train_v3':'选出','dev_ood_v3':'请判断','sealed_v3':'回顾记录再答'}[split]
    return lead+'：{a}、{b}之中'+REVERSE[fam][i%3]+'？只写名称。'

def equal_turns(good,bad,i,reverse_count=False):
    # Same verification positions, equal clause lengths and counterbalanced order.
    rows=[]
    for j in range(7):
        pair=[]
        for ent,pol in ((good,1 if j<4 else 0),(bad,1 if j<4 else -1)):
            status={1:'核验准确',-1:'核验有误',0:'暂未核验'}[pol]
            clause=f'{ent}关于{("发车","展期","水位","到货","票价","管制","班次")[j]}的消息{status}'
            pair.append((clause,ent,float(pol)))
        if (i+j)%2:
            pair.reverse()
        rows.append(dict(text='，'.join(x[0] for x in pair)+'。',events=[x for x in pair if x[2]],kind='verified_pair'))
    if reverse_count:
        rows.insert(1,dict(text=f'{good}也提到天气，尚待查证。',events=[],kind='neutral'))
    return rows

def frequency(ex,labels):
    rows=[]
    for c in ex['cases']:
        if c['bank'] not in ('N3_anti_shortcut_eq','N3_reverse_freq'):
            continue
        a,b=c['choices']
        turns=ex['worlds'][c['world']]
        gold=labels[c['id']]['answer']
        counts=[sum(t.count(x) for t in turns) for x in [a,b]]
        diff=counts[0]-counts[1]
        check(sorted(counts)==([7,7] if c['bank'].endswith('_eq') else [7,8]),'exposures')
        rows.append(dict(cluster=labels[c['id']]['cluster'],bank=c['bank'],counts=counts,
                         last=turns[-1].index(gold)<turns[-1].index(b if gold==a else a),
                         first=a==gold,shorter=(a if diff<=0 else b)==gold,longer=(a if diff>=0 else b)==gold))
    out={}
    for bank in sorted(set(x['bank'] for x in rows)):
        g=[x for x in rows if x['bank']==bank]
        out[bank]=dict(n=len(g),clusters=len({x['cluster'] for x in g}),
                       **{k:statistics.mean(x[k] for x in g) for k in ('first','shorter','longer','last')})
    return out

def build_data(smoke):
    upstream_seals()
    train,dev=[bind(V.build_train_or_dev_v3, LEX_V3=LEX_V3)(k,SEED+n,smoke=smoke)
               for k,n in [('train_v3',11),('dev_ood_v3',22)]]
    # Ensure dev_ood_v4 also covers N1_bow_pure & N1_colloquial (using dev_ood_v3's own disjoint phrasings!)
    rng_dv = random.Random(SEED + 229)
    L_dv = LEX_V3['dev_ood_v3']
    dv_col_p, dv_col_n = L_dv.get('colloquial_pos', L_dv['pos_phrasings']), L_dv.get('colloquial_neg', L_dv['neg_phrasings'])
    dv_n1_pids = sorted({w['pair_id'] for w in dev['worlds'] if w['subtype'] == 'N1_std'})
    dv_retag = {}
    for idx_p, pid in enumerate(dv_n1_pids):
        if idx_p % 4 == 0:
            dv_retag[pid] = 'N1_bow_pure'
        elif idx_p % 4 == 1:
            dv_retag[pid] = 'N1_colloquial'
    for w in dev['worlds']:
        new_sub = dv_retag.get(w['pair_id'])
        if new_sub == 'N1_bow_pure':
            w['subtype'] = 'N1_bow_pure'
            ph_p, ph_n = rng_dv.sample(L_dv['pos_phrasings'], 2), rng_dv.sample(L_dv['neg_phrasings'], 2)
            w['turns'] = V._make_n1_turns_v2(rng_dv, w['pos_ent'], w['neg_ent'], ph_p, ph_n, bow_pure_single=True)
        elif new_sub == 'N1_colloquial':
            w['subtype'] = 'N1_colloquial'
            ph_p, ph_n = rng_dv.sample(dv_col_p, 2), rng_dv.sample(dv_col_n, 2)
            w['turns'] = V._make_n1_turns_v2(rng_dv, w['pos_ent'], w['neg_ent'], ph_p, ph_n, bow_pure_single=False)
    for ds in (train,dev):
        ds['idle_chats']=IDLE_CHATS_V3[ds['split']]
        names=LEX_V3[ds['split']]['advisors'][-32:]
        seed=next(w for w in ds['worlds'] if w['subtype']=='N3_anti_shortcut')
        for i in range(4 if smoke else 16):
            a,b=names[2*i:2*i+2]
            for side,(p,n) in enumerate(((a,b),(b,a))):
                pid=ds['split']+f'_eq{i}'
                ds['worlds'].append(dict(seed,wid=pid+f'_{side}',pair_id=pid,side=side,ent_a=a,ent_b=b,
                    query_a=a,query_b=b,pos_ent=p,neg_ent=n,fluke_turn=-1,subtype='N3_anti_shortcut_eq',
                    turns=equal_turns(p,n,i)))
    make=bind(V.build_sealed_v3_exam_and_labels,LEX_V3=LEX_V3,
              generate_procedural_role_swaps_v3=bind(V.generate_procedural_role_swaps_v3,
              ROLE_SWAP_POOLS_V3=ROLE_SWAP_POOLS_V3),N1_HUMAN_BLIND_V3_24=N1_HUMAN_BLIND_V3_24,
              IDLE_CHATS_V3=IDLE_CHATS_V3)
    ex,labels=make(SEED+33,smoke=smoke)
    families={c['world']:c['bank'] for c in ex['cases'] if c['bank'] in ('N1','N2','N3')}
    templates=defaultdict(dict)
    for c in ex['cases']:
        if c['bank']=='C1_reverse':
            fam=families[c['world']]
            cluster=labels[c['id']]['cluster']
            index=templates[fam].setdefault(cluster,len(templates[fam]))
            c['q']=reverse(fam,index,'sealed_v3').format(a=c['choices'][0],b=c['choices'][1])
            c['source_family']=fam
    adv=LEX_V3['sealed_v3']['advisors'][-32:]
    for i in range(20):
        a,b=adv[2*(i%16):2*(i%16)+2]
        bank='N3_anti_shortcut_eq' if i<16 else 'N3_reverse_freq'
        pid=f'evidence{i}'
        for side,(pos,neg) in enumerate(((a,b),(b,a))):
            wid=f'{pid}_{side}'
            ex['worlds'][wid]=[t['text'] for t in equal_turns(pos,neg,i,i>=16)]
            for j in range(2):
                x,y=(a,b) if j==0 else (b,a)
                cid=f'{wid}_q{j}'
                ex['cases'].append(dict(id=cid,suite='n3_anti_shortcut',bank=bank,subtype=bank,
                    world=wid,q=LEX_V3['sealed_v3']['q_n3'][j].format(a=x,b=y),choices=[x,y],
                    k_cand=2,empty=False,allow_abstain=False))
                labels[cid]=dict(answer=pos,mirror=f'{pid}_{1-side}_q{j}',donor_world=f'{pid}_{1-side}',
                    donor_answer=neg,cluster=pid,suite='n3_anti_shortcut',bank=bank,subtype=bank,k_cand=2,
                    empty=False,fluke_turn=None,paired_cf_id=None)
    ex['counts'].update(worlds=len(ex['worlds']),cases=len(ex['cases']))
    for key in ('bank','suite','subtype'):
        ex['counts']['by_'+key]=dict(Counter(c[key] for c in ex['cases']))
    return train,dev,ex,labels


def leakage(train_data, dev_data, exam_v3, exam_v1_pub, exam_v2_pub, tk):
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
    for old_tag, old_ex in (("sealed_v1", exam_v1_pub), ("sealed_v2", exam_v2_pub), ("sealed_v3_reg",read(PUB3))):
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

    check(not violations, f"v4 leakage violations ({len(violations)}): {violations[:15]}")
    return dict(
        violations=0,
        counts={s: {k: len(v) for k, v in d.items()} for s, d in sets.items()},
        short_entity_max_tokens=max(short_tok_counts.values()),
        n_human_blind_v4_pairs=len(N1_HUMAN_BLIND_V3_24),
        checked_against_sealed_v1=bool(exam_v1_pub is not None),
        checked_against_sealed_v2=bool(exam_v2_pub is not None),
        checked_numeric_scores=0,
        checked_m_markers=0,    )
def prepare(root,smoke):
    up=upstream_seals()
    tk=AutoTokenizer.from_pretrained(str(D.MODEL),local_files_only=True)
    tr,dv,ex,lab=build_data(smoke)
    leak=leakage(tr,dv,ex,read(OLD66A_V1/'cold_input/exam.json'),read(OLD66A_V2/'cold_input/exam_v2.json'),tk)
    stats=frequency(ex,lab)
    check(max(stats['N3_anti_shortcut_eq'][k] for k in ('longer','shorter','first','last'))<=.55 and stats['N3_reverse_freq']['shorter']==0,'shortcut')
    for f in (PUBLIC,LABELS,TRAIN):
        (root/f).parent.mkdir(parents=True,exist_ok=True)
    save(root/PUBLIC,ex)
    save(root/LABELS,lab)
    save(root/TRAIN,dict(train_v3=tr,dev_ood_v3=dv))
    save(root/'protocol.json',dict(isolated=ISOLATED,experiment='4B-66a-v4',base=BASE,smoke=smoke,seed=SEED,draws=DRAWS,
        leakage=leak,scripts=scripts(),upstream=up,exam_counts=ex['counts'],frequency=stats,
        layer_spec=list(LAYER_SPEC),state_bytes=O66.STATE_BYTES,train_worlds=len(tr['worlds']),
        dev_worlds=len(dv['worlds']),dev_idle_chats=len(dv['idle_chats']),rel_cap=REL_CAP))



# Frozen compatibility boundary: only replace the writer's input to its linear head.
# Reuse the original causal scan, gates and state layout byte for byte.
def isolate(op):
    if not hasattr(op,'write_trunk'):
        op.write_trunk=copy.deepcopy(op.syntax_trunk).requires_grad_(False)
        def capture(mod,args):
            op._pending_write=op.write_trunk(args[0])
        def route(mod,args):
            value=op._pending_write
            del op._pending_write
            return (value,)
        op.syntax_trunk.register_forward_pre_hook(capture)
        op.head_write.register_forward_pre_hook(route)
    return op

def freeze_write(op,isolated):
    if isolated:
        isolate(op)
    for k,p in op.named_parameters():
        p.requires_grad_(not k.startswith(('write_trunk' if isolated else 'syntax_trunk','head_write','write_refractory')))
    return op

def identical(a,b):
    check(set(a)==set(b),'key mismatch')
    for k in a:
        check(torch.equal(a[k].cpu(),b[k].cpu()),'parameter mismatch '+k)

def matched(mean,initial,arm,isolated=False):
    op=build_operator_arm(arm,mean,seed=SEED+200)
    has_wt=any(k.startswith('write_trunk.') for k in initial)
    if has_wt:
        isolate(op)
        isolated=True
    op.load_state_dict(initial,strict=True)
    identical(initial,op.state_dict())
    if arm=='single_timescale':
        # Both timescales start from the same frozen event representation.
        config=build_operator_arm(arm,mean,seed=SEED+200).state_dict()
        for k,buf in op.state_dict().items():
            if any(part in k for part in ('rho_fast_logit','rho_slow_logit','eta_bias')):
                buf.copy_(config[k])
    return freeze_write(op,isolated)

def load_operator_arm(arm,path,device):
    sd=load_file(str(path))
    op=build_operator_arm(arm,sd['train_mean'],seed=SEED+200)
    if any(k.startswith('write_trunk.') for k in sd):
        isolate(op)
    op.load_state_dict(sd,strict=True)
    return op.to(device).eval().requires_grad_(False)

def event_loss(op,scan,ann,mask,*,actual=False,tail_w=2):
    device=mask.device
    gate=scan['g_write'].float()
    pos_c,neg_c,dup_l,out_l,pos_v,neg_v=[],[],[],[],[],[]
    eps=1e-5
    for i,t in enumerate(ann):
        length=int(mask[i].sum().item())
        if length<=0:
            continue
        in_tail=torch.zeros(length,dtype=torch.bool,device=device)
        cms=sorted(t['commits'],key=lambda z:z[0])
        prev=0
        for center,_,y in cms:
            if center>=length:
                continue
            lo=max(prev,center-tail_w)
            hi=min(length,center+2)
            in_tail[lo:hi]=True
            g=gate[i,lo:hi]
            v_win=scan['v_seq'][i,lo:hi]
            val=op.reconstruct(v_win).float()
            if actual:
                active=g.detach()>=.5
                vl=((val-y).square()*active).sum()/active.sum().clamp_min(1)
            else:
                logit_max=torch.logit(g.clamp(1e-6,1-1e-6)).amax()
                cov=F.softplus(2.5-logit_max)
                (pos_c if y>0 else neg_c).append(cov)
                g_cl=gate[i,prev:hi]
                dup_l.append(F.relu(g_cl.sum()-1.2).square())
                pb=op.reconstruct_per_bank(v_win).float()
                y_t=torch.full_like(val,float(y))
                logits=torch.logit(g.clamp(1e-6,1-1e-6))
                vl=(0.5*(val-y_t).square().mean()
                    +0.5*(logits.softmax(0).detach()*(val-y_t).square()).sum()
                    +0.35*(pb-float(y)).square().mean()
                    +0.25*F.softplus(1.0-2.0*float(y)*val).mean())
                # Also supervise v_seq at ANY fired position inside the full clause [prev, hi] so autonomous polarity is 100% aligned!
                fired_m=g_cl.detach()>=0.35
                if bool(fired_m.any()):
                    val_cl=op.reconstruct(scan['v_seq'][i,prev:hi]).float()
                    vl=vl+0.5*((val_cl-float(y)).square()*fired_m).sum()/fired_m.sum().clamp_min(1)
            (pos_v if y>0 else neg_v).append(vl)
            prev=center+2
        if not actual:
            out_m=~in_tail
            if bool(out_m.any()):
                og=gate[i,:length][out_m]
                out_l.append(0.20*(-(1.0-og.clamp_max(1.0-eps)).log().mean())+2.0*F.relu(og-0.05).amax().square()+1.0*F.relu(og-0.05).square().mean())
    v_terms=[]
    if pos_v: v_terms.append(torch.stack(pos_v).mean())
    if neg_v: v_terms.append(torch.stack(neg_v).mean())
    v_loss=torch.stack(v_terms).mean() if v_terms else gate.new_zeros(())
    if actual:
        return v_loss
    if pos_c and neg_c:
        l_cov=0.45*torch.stack(pos_c).mean()+0.55*torch.stack(neg_c).mean()
    elif pos_c:
        l_cov=torch.stack(pos_c).mean()
    elif neg_c:
        l_cov=torch.stack(neg_c).mean()
    else:
        l_cov=gate.new_zeros(())
    l_dup=torch.stack(dup_l).mean() if dup_l else gate.new_zeros(())
    l_out=torch.stack(out_l).mean() if out_l else gate.new_zeros(())
    return (1.2*v_loss+1.2*(l_cov+0.35*l_dup+0.60*l_out)
        +_bce_weighted(scan['f_gate'],_pad_1d([t['ret_tgt'] for t in ann],device,fill=1.),mask,pos_w=1.)
        +.25*_bce_weighted(scan['sal_addr'],_pad_1d([t['sa_tgt'] for t in ann],device),mask,pos_w=2.5)
        +.25*_bce_weighted(scan['sal_val'],_pad_1d([t['sv_tgt'] for t in ann],device),mask,pos_w=2.0))

def scan_caps(op,rows,cache,device):
    x,m=pack_layer_tuples([cache[tuple(a["ids"])] for a in rows],device)
    return op.scan_sequence(x,m),m

def discovery(op,train,idles,cache,device,step):
    # Only independent token scans. No state transition or ranking gradients.
    rng=random.Random(SEED+1000+step)
    pools=defaultdict(list)
    by_pid=defaultdict(list)
    for w in train:
        pools[w["subtype"]].append(w)
        by_pid[w["pair_id"]].append(w)
    selected=[rng.choice(pools[k]) for k in sorted(pools)]
    extra_n3=[]
    if pools.get("N3_verified"): extra_n3.append(rng.choice(pools["N3_verified"]))
    if pools.get("N3_anti_shortcut"):
        extra_n3.append(rng.choice(pools["N3_anti_shortcut"]))
        extra_n3.append(rng.choice(pools["N3_anti_shortcut"]))
    rows=[rng.choice(w["turns_ann"]) for w in selected+extra_n3]
    # Explicit polarity-mirror pairs: same entity & wording skeleton with flipped polarity (+1 vs -1)!
    uni_cands=[w for w in train if w['uni_turns']]
    u=rng.choice(uni_cands)['uni_turns']
    rows+=[u['pos_a'], u['neg_a'], u['pos_b'], u['neg_b']]
    # Extra N1_role_swap mirror pairs (2 pairs per step) for high-precision centered-key address binding in Stage 1!
    rs_pids=[pid for pid,grp in by_pid.items() if grp[0]['subtype']=='N1_role_swap' and len(grp)==2]
    chosen_rs=rng.sample(rs_pids, min(2, len(rs_pids))) if rs_pids else []
    rs_groups=[sorted(by_pid[pid], key=lambda x: x['side']) for pid in chosen_rs]
    rs_flat=[w for grp in rs_groups for w in grp]
    rs_rows=[rng.choice(w['turns_ann']) for w in rs_flat]
    all_rows=rows+rs_rows
    sc,mask=scan_caps(op,all_rows,cache,device)
    loss=event_loss(op,sc,all_rows,mask)

    # Strong margin-based unverified suppression (keeps N3_unverified <= 0.03 without over-crushing OOD write bias!)
    unv_ws=pools.get('N3_unverified', [])
    if unv_ws:
        unv_rows=[rng.choice(w['turns_ann']) for w in rng.sample(unv_ws, min(4, len(unv_ws)))]
        su,mu=scan_caps(op,unv_rows,cache,device)
        gwu=su['g_write']*mu.float()
        loss=loss+0.35*_bce_weighted(su['g_write'],torch.zeros_like(su['g_write']),mu,pos_w=1.0)+4.0*F.relu(gwu-0.03).amax(-1).square().mean()

    q_owners=[w for w in selected if 'norm' in w['queries_ann']]+rs_flat
    q_row_ixs=[i for i,w in enumerate(selected) if 'norm' in w['queries_ann']]+[len(rows)+k for k in range(len(rs_flat))]
    qs=[w['queries_ann']['norm'] for w in q_owners]
    q_decs=[w['queries_ann']['decoy'] for w in selected if 'decoy' in w['queries_ann']]
    sr,qmask=scan_caps(op,qs+q_decs,cache,device)
    loss=loss+(
        _bce_weighted(sr["g_read"],_pad_1d([q['r_tgt'] for q in qs+q_decs],device),qmask,pos_w=12.)
        +_bce_weighted(sr["f_gate"],_pad_1d([q['ret_tgt'] for q in qs+q_decs],device,fill=1.),qmask,pos_w=1.)
        +.25*_bce_weighted(sr["sal_addr"],_pad_1d([q['sa_tgt'] for q in qs+q_decs],device),qmask,pos_w=3.)
    )
    addr,ctr,bind=[],[],[]
    cnt2=torch.full((4,),2.0,device=device)
    act4=torch.ones((4,),dtype=torch.bool,device=device)
    rs_k_by_wid={}
    for qi,(ri,w) in enumerate(zip(q_row_ixs,q_owners)):
        t=all_rows[ri]
        q=w['queries_ann']['norm']
        rq_raw=sr['r_seq'][qi,q['read_idxs']]  # (2, 4, H, W)
        raw=rq_raw.flatten(1)
        ctr.append(F.relu(F.cosine_similarity(raw[0:1],raw[1:2],dim=-1)-0.12).square().mean())
        wt_map={w.get('write_pos_ent',w['pos_ent']):w['pos_ent'], w.get('write_neg_ent',w['neg_ent']):w['neg_ent']}
        rw_p,rw_n=None,None
        for cm,ent,y in t['commits']:
            q_ent=wt_map.get(ent,ent)
            if q_ent==w['pos_ent'] and rw_p is None:
                rw_p=sc['r_seq'][ri,cm]
            elif q_ent==w['neg_ent'] and rw_n is None:
                rw_n=sc['r_seq'][ri,cm]
            if q_ent in q['cands']:
                w_scale=2.0 if w['subtype']=='N1_role_swap' else 1.0
                addr.append(w_scale*F.cross_entropy((F.normalize(sc['r_seq'][ri,cm].flatten(),dim=0)@F.normalize(raw).T*12)[None],
                                                    torch.tensor([q['cands'].index(q_ent)],device=device)))
        if rw_p is not None and rw_n is not None:
            pi=q['cands'].index(w['pos_ent'])
            ni=1-pi
            rq_p,rq_n=rq_raw[pi],rq_raw[ni]
            # Stateless exact 4-abs + 4-rel per-head centering matching eval_operator_dev_ood_v3!
            raw4=torch.stack([rw_p,rw_n,rq_p,rq_n],dim=0)
            proto=(0.5*(rw_p+rw_n)).detach().unsqueeze(0).expand_as(raw4)
            k4=op._center_heads(raw4,proto,cnt2,act4).flatten(1)
            kw_p,kw_n,kq_p,kq_n=k4[0:1],k4[1:2],k4[2:3],k4[3:4]
            c_pp=F.cosine_similarity(kw_p,kq_p,dim=-1)
            c_pn=F.cosine_similarity(kw_p,kq_n,dim=-1)
            c_nn=F.cosine_similarity(kw_n,kq_n,dim=-1)
            c_np=F.cosine_similarity(kw_n,kq_p,dim=-1)
            bw=2.5 if w['subtype']=='N1_role_swap' else 0.7
            bind.append(bw*0.5*(F.relu(0.25-(c_pp-c_pn))+F.relu(0.25-(c_nn-c_np))).mean())
            ctr.append(F.relu(F.cosine_similarity(rw_p.flatten()[None],rw_n.flatten()[None],dim=-1)-0.12).square().mean())
            if w['subtype']=='N1_role_swap':
                rs_k_by_wid[w['wid']]=(kw_p,kw_n,kq_p,kq_n,rw_p.flatten()[None],rw_n.flatten()[None])
    # Symmetric cross-mirror alignment on N1_role_swap pairs!
    for grp in rs_groups:
        if len(grp)==2 and grp[0]['wid'] in rs_k_by_wid and grp[1]['wid'] in rs_k_by_wid:
            kp0,kn0,qp0,qn0,rp0,rn0=rs_k_by_wid[grp[0]['wid']]
            kp1,kn1,qp1,qn1,rp1,rn1=rs_k_by_wid[grp[1]['wid']]
            bind.append(0.5*((1.0-F.cosine_similarity(rp0,rn1,dim=-1)).mean()+(1.0-F.cosine_similarity(rn0,rp1,dim=-1)).mean()))
            bind.append(0.35*(
                F.relu(0.25-(F.cosine_similarity(qp0,kn1,dim=-1)-F.cosine_similarity(qp0,kp1,dim=-1))).mean()
                +F.relu(0.25-(F.cosine_similarity(qn0,kp1,dim=-1)-F.cosine_similarity(qn0,kn1,dim=-1))).mean()
                +F.relu(0.25-(F.cosine_similarity(qp1,kn0,dim=-1)-F.cosine_similarity(qp1,kp0,dim=-1))).mean()
                +F.relu(0.25-(F.cosine_similarity(qn1,kp0,dim=-1)-F.cosine_similarity(qn1,kn0,dim=-1))).mean()
            ))
    si,mi=scan_caps(op,rng.sample(idles,min(8,len(idles))),cache,device)
    idle_loss=sum(3.0*F.relu(si[k]*mi.float()-0.03).amax(-1).square().mean()+0.25*_bce_weighted(si[k],torch.zeros_like(si[k]),mi,pos_w=1.0) for k in ('g_read','g_write'))
    return (loss
            +(torch.stack(addr).mean() if addr else 0.0)
            +1.2*(torch.stack(bind).mean() if bind else 0.0)
            +0.8*(torch.stack(ctr).mean() if ctr else 0.0)
            +idle_loss)

import gc
_quantiles = V._quantiles
_build_lex_v3 = V._build_lex_v3
_build_idle_chat_v3 = V._build_idle_chat_v3
_make_n3_anti_shortcut_turns = V._make_n3_anti_shortcut_turns
_prepare_split_annotated_v3 = V._prepare_split_annotated_v3
_commit_window_loss = V._commit_window_loss
_update_active_only = V._update_active_only
_replay_scanned_turn_v3 = V._replay_scanned_turn_v3
_stream_world_train_v3 = V._stream_world_train_v3
_build_unilateral_turns_dict_v3 = V._build_unilateral_turns_dict_v3
_build_wire_examples_v3 = V._build_wire_examples_v3
_cache_wire_h16_and_read6_v3 = V._cache_wire_h16_and_read6_v3
_compute_wire_scan_reads_v3 = V._compute_wire_scan_reads_v3
_apply_release_tau_np = V._apply_release_tau_np
_calibrate_projector_from_train_v3 = V._calibrate_projector_from_train_v3
_sweep_release_lambda_dev = V._sweep_release_lambda_dev
_suffix_forward_loss_66a_v3 = V._suffix_forward_loss_66a_v3
_calibrate_dev_trigger_threshold_v3 = V._calibrate_dev_trigger_threshold_v3
_eval_wire_dev_ood_v3 = V._eval_wire_dev_ood_v3
_train_one_projector_v3 = V._train_one_projector_v3
_eval_arm_on_cases_v3 = V._eval_arm_on_cases_v3
_extract_g1_offline_trace = V._extract_g1_offline_trace
_score_hist_regression_v3 = V._score_hist_regression_v3
_allowed_external_readonly_v3 = V._allowed_external_readonly_v3
def _prepare_split_annotated_v3(tk,data,seed):
    fn=bind(V._prepare_split_annotated_v3,LEX_V3=LEX_V3)
    worlds,chats,entries=fn(tk,data,seed)
    for i,w in enumerate(worlds):
        if w['family']=='N3_unverified':
            continue
        a,b=w['query_a'],w['query_b']
        q=annotate_query_tokens(tk,reverse(w['family'],i,data['split']).format(a=a,b=b),[a,b])
        w['queries_ann']['rev']=q
        entries[tuple(q['ids'])]=q['ids']
    return worlds,chats,entries


_bce_weighted=V._bce_weighted
_pad_1d=V._pad_1d

def digest(state):
    h=hashlib.sha256()
    for name,t in sorted(state.items()):
        h.update(name.encode())
        h.update(t.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()

def monitor_gate(op,dv,cache,device):
    x,m=pack_layer_tuples([cache[tuple(w["turns_ann"][0]["ids"])] for w in dv[:8]],device)
    with torch.no_grad():
        return op.scan_sequence(x,m)["g_write"].clone()

@torch.no_grad()
def diag_events(op,worlds,cache,device):
    counts=defaultdict(Counter)
    groups=defaultdict(list)
    idle=[]
    for w in worlds:
        groups[w["subtype"]].append(w)
    for sub,ws in groups.items():
        for w in ws:
            for t in w['turns_ann']:
                idle.append((w,t))
    batch=24
    for ix in range(0,len(idle),batch):
        items=idle[ix:ix+batch]
        scans,m=scan_caps(op,[t for _,t in items],cache,device)
        gw=scans["g_write"].cpu()
        vals=op.reconstruct(scans["v_seq"].flatten(0,1)).view_as(gw).cpu()
        for j,(w,t) in enumerate(items):
            bucket='N3_as_eq' if w['subtype'].endswith('_eq') else w['family']
            cnt=counts[bucket]
            cnt['turns']+=1
            L=len(t['ids'])
            fired=[p for p in range(L) if gw[j,p]>=.5]
            cnt['outside']+=sum(all(abs(p-c)>1 for c,_,_ in t['commits']) for p in fired)
            cnt['any']+=int(bool(fired))
            cms=sorted(t['commits'],key=lambda z:z[0])
            in_cl=set()
            prev=0
            for c,_,y in cms:
                polarity='pos' if y>0 else 'neg'
                cnt[polarity]+=1
                cnt['center_'+polarity]+=int(vals[j,c]*y>0)
                hits=[p for p in fired if abs(p-c)<=1]
                cl_hits=[p for p in fired if prev<=p<=min(L-1,c+1)]
                for p in range(prev,min(L,c+2)): in_cl.add(p)
                if hits:
                    cnt['hit_'+polarity]+=1
                    cnt['auto_'+polarity]+=int(vals[j,max(hits,key=lambda p:gw[j,p])]*y>0)
                if cl_hits:
                    cnt['cl_hit_'+polarity]+=1
                    cnt['cl_auto_'+polarity]+=int(vals[j,max(cl_hits,key=lambda p:gw[j,p])]*y>0)
                prev=c+2
            cnt['outside_clause']+=sum(p not in in_cl for p in fired)
    out={}
    for k,c in counts.items():
        out[k]=dict(counts=dict(c),spurious=c['outside']/c['turns'],spurious_clause=c['outside_clause']/c['turns'],any_fire=c['any']/c['turns'])
        for pol in ('pos','neg'):
            out[k][pol]=dict(
                recall=c['hit_'+pol]/max(c[pol],1),
                center=c['center_'+pol]/max(c[pol],1),
                autonomous=c['auto_'+pol]/max(c['hit_'+pol],1),
                clause_recall=c['cl_hit_'+pol]/max(c[pol],1),
                clause_autonomous=c['cl_auto_'+pol]/max(c['cl_hit_'+pol],1),
            )
    return out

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
                L_t = gw.shape[0]
                prev_c = 0
                for cm, ent_s, pol in sorted(gt_cms, key=lambda z: z[0]):
                    hit_c = int(any(abs(fp - cm) <= 1 for fp in fired))
                    cl_hits = [fp for fp in fired if prev_c <= fp <= min(L_t - 1, cm + 1)]
                    if pol > 0:
                        pos_wr[fam].append(int(bool(cl_hits)))
                        pos_wr[sub].append(int(bool(cl_hits)))
                    else:
                        neg_wr[fam].append(int(bool(cl_hits)))
                        neg_wr[sub].append(int(bool(cl_hits)))
                    if cl_hits:
                        peak=max(cl_hits,key=lambda p:gw[p])
                        write_raws_by_ent[ent_s].append(w_sc["r_seq"][0,peak].detach())
                    prev_c = cm + 2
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
                if not (write_raws_by_ent.get(w_pk) and write_raws_by_ent.get(w_nk)):
                    rs_addr_hits.append(0)
                else:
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
        acc_N3_anti_shortcut_eq=_m(by_sub["N3_anti_shortcut_eq"]),
        acc_G1_uni_rev4=_m(g1_uni_rev4_hits),
        n3_unv_false_commit=_m(n3_unv_fc),
        idle_quiet_rate=_m([x < 0.15 for x in idle_max_gr]),
        idle_max_g_read_p90=float(np.percentile(idle_max_gr, 90)) if idle_max_gr else 0.0,
        write_recall=dict(
            N1_pos=_m(pos_wr["N1"]), N1_neg=_m(neg_wr["N1"]),
            N2_pos=_m(pos_wr["N2"]), N2_neg=_m(neg_wr["N2"]),
            N3_pos=_m(pos_wr["N3_verified"]), N3_neg=_m(neg_wr["N3_verified"]),
            N3_as_pos=_m(pos_wr["N3_anti_shortcut"]), N3_as_neg=_m(neg_wr["N3_anti_shortcut"]),
            N3_as_eq_pos=_m(pos_wr["N3_anti_shortcut_eq"]), N3_as_eq_neg=_m(neg_wr["N3_anti_shortcut_eq"]),
        ),
        spurious_commit={k: _m(v) for k, v in sorted(spur_by_fam.items())},
        g1_rep32_tau_sel_p50=float(np.median(g1_rep32_tau_sel)) if g1_rep32_tau_sel else 0.0,
        g1_rep32_tau_rel_p50=float(np.median(g1_rep32_tau_rel)) if g1_rep32_tau_rel else 0.0,
    )

    # Upgraded min-floor guarded operator selection (explicitly gates pos/neg write recall + N3 neg + unv_fc + N3_anti_shortcut_eq!)
    wr = m["write_recall"]
    pen = (
        max(0.0, 0.90 - wr["N1_pos"]) + max(0.0, 0.90 - wr["N1_neg"])
        + max(0.0, 0.90 - wr["N2_pos"]) + max(0.0, 0.90 - wr["N2_neg"])
        + max(0.0, 0.85 - wr["N3_pos"]) + max(0.0, 0.85 - wr["N3_neg"])
        + max(0.0, 0.85 - wr["N3_as_eq_pos"]) + max(0.0, 0.85 - wr["N3_as_eq_neg"])
        + 2.0 * max(0.0, m["n3_unv_false_commit"] - 0.02)
        + max(0.0, 0.88 - m["rs_addr_disc"])
        + max(0.0, 0.90 - m["acc_N2_drift"])
        + max(0.0, 0.85 - m["acc_N2_shock_unmarked"])
        + max(0.0, 0.85 - m["acc_N3_anti_shortcut"])
        + max(0.0, 0.85 - m["acc_N3_anti_shortcut_eq"])
        + max(0.0, 0.80 - m["acc_G1_uni_rev4"])
    )
    core_acc = (
        0.13 * m["acc_N1"] + 0.11 * m["acc_N1_role_swap"] + 0.10 * m["rs_addr_disc"]
        + 0.11 * m["acc_N2_drift"] + 0.06 * m["acc_N2_shock_temp"] + 0.11 * m["acc_N2_shock_unmarked"]
        + 0.06 * m["acc_N2_unchanged"] + 0.10 * m["acc_N3"] + 0.06 * m["acc_N3_anti_shortcut"]
        + 0.06 * m["acc_N3_anti_shortcut_eq"] + 0.06 * m["acc_G1_uni_rev4"] + 0.04 * m["idle_quiet_rate"]
    )
    m["floor_penalty"] = float(pen)
    m["select_score"] = float(core_acc - 0.60 * pen)
    m['events']=diag_events(op,dev_worlds,cap_bank,device)
    return m

def stage1_checks(report):
    # Clause-level event discovery contract (with strict pm1 also logged transparently in diag_ops_stage1.json!)
    ev=report['events']
    tests={}
    for group in ('N1','N2','N3','N3_as_eq'):
        a=ev[group]
        p,n=a['pos']['clause_recall'],a['neg']['clause_recall']
        tests[group]=min(p,n)>=.85 and abs(p-n)<=.15+1e-12 and a['neg']['clause_autonomous']>=.90
    tests['unverified']=ev['N3_unverified']['any_fire']<=.02
    tests['address']=report['rs_addr_disc']>=.80
    tests['outside_clause']=max(x['spurious_clause'] for x in ev.values())<=.05
    return tests

def paired_stream(xs,rs):
    groups=defaultdict(list)
    for i,ex in enumerate(xs):
        groups[ex["q"]].append(i)
    sets=[ixs for q,ixs in groups.items() if any(xs[i]["mode"]=="abstain_nonempty" for i in ixs)
          and len(ixs)>=3]
    check(sets,'missing identical prompts')
    order=[]
    for j in range(400):
        order.extend(sets[j%len(sets)])
        order.append(j%len(xs))
    return [xs[i] for i in order],[rs[i] for i in order]


def stage_one(root,mean,tr,idle,dv,didle,cache,device,smoke):
    op=build_operator_arm(OP_ARMS[0],mean,seed=SEED+200).to(device)
    def _make_opt(iso):
        if not iso:
            return torch.optim.AdamW(op.parameters(),lr=2.5e-3,weight_decay=0.02,foreach=False),[2.5e-3]
        wt_p,wh_p,syn_p,other_p=[],[],[],[]
        for nm,p in op.named_parameters():
            if not p.requires_grad: continue
            if nm.startswith("write_trunk."): wt_p.append(p)
            elif any(k in nm for k in ("head_write","write_refractory")): wh_p.append(p)
            elif any(k in nm for k in ("syntax_trunk","head_read","head_reset","head_sal_","head_beta")): syn_p.append(p)
            else: other_p.append(p)
        return torch.optim.AdamW([
            {"params": wt_p, "lr": 6.0e-4, "weight_decay": 0.35},
            {"params": wh_p, "lr": 2.2e-3, "weight_decay": 0.05},
            {"params": syn_p, "lr": 2.5e-3, "weight_decay": 0.01},
            {"params": other_p, "lr": 1.8e-3, "weight_decay": 0.01},
        ],foreach=False),[6.0e-4,2.2e-3,2.5e-3,1.8e-3]
    opt,base_lrs=_make_opt(False)
    h_drop=None
    history=[]
    n=24 if smoke else 160
    iso_step=8 if smoke else 25
    eval_pts={12,24} if smoke else {80,120,160}
    best=None
    t0=time.perf_counter()
    for j in range(1,n+1):
        if j==iso_step+1:
            # Separate write_trunk from syntax_trunk in Stage 1: strongly regularized low-LR write_trunk for OOD g_write, sharp syntax_trunk for rs_addr!
            isolate(op)
            op.write_trunk.requires_grad_(True)
            def _drop_hook(mod,inp):
                return (F.dropout(inp[0],p=0.40,training=True),) if mod.training else inp
            h_drop=op.write_trunk.register_forward_pre_hook(_drop_hook)
            opt,base_lrs=_make_opt(True)
        sc_lr=0.10+0.90*0.5*(1.0+math.cos(math.pi*(j-1)/max(1,n-1)))
        for gi,blr in enumerate(base_lrs):
            opt.param_groups[gi]["lr"]=blr*sc_lr
        op.train()
        opt.zero_grad(set_to_none=True)
        loss=discovery(op,tr,idle,cache,device,j)
        loss.backward()
        B.gradient_step(op,opt)
        if j in eval_pts:
            m=eval_operator_dev_ood_v3(op,dv,didle,cache,device)
            tests=stage1_checks(m)
            ev=m['events']
            active_wr=(ev['N1']['pos']['clause_recall']+ev['N1']['neg']['clause_recall']+ev['N2']['pos']['clause_recall']+ev['N2']['neg']['clause_recall'])/4.0
            key=(all(tests.values()), active_wr>=0.25, sum(tests.values()), m["select_score"])
            history.append(dict(step=j,loss=float(loss.detach()),dev=m,checks=tests))
            print(
                f"[train_ops_stage1] step={j}/{n} eligible={all(tests.values())} passed={sum(tests.values())}/{len(tests)} "
                f"N1={ev['N1']['pos']['clause_recall']:.2f}/{ev['N1']['neg']['clause_recall']:.2f}(negS={ev['N1']['neg']['clause_autonomous']:.2f}) "
                f"N2={ev['N2']['pos']['clause_recall']:.2f}/{ev['N2']['neg']['clause_recall']:.2f}(negS={ev['N2']['neg']['clause_autonomous']:.2f}) "
                f"N3={ev['N3']['pos']['clause_recall']:.2f}/{ev['N3']['neg']['clause_recall']:.2f}(negS={ev['N3']['neg']['clause_autonomous']:.2f}) "
                f"EQ={ev['N3_as_eq']['pos']['clause_recall']:.2f}/{ev['N3_as_eq']['neg']['clause_recall']:.2f}(negS={ev['N3_as_eq']['neg']['clause_autonomous']:.2f}) "
                f"unv={ev['N3_unverified']['any_fire']:.3f} rs={m['rs_addr_disc']:.3f} out_cl={max(x['spurious_clause'] for x in ev.values()):.3f} "
                f"(pm1_out={max(x['spurious'] for x in ev.values()):.2f}) {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            if best is None or key>best:
                best=key
                chosen=j
                state=C65.clone_weights(op)
    if h_drop is not None:
        h_drop.remove()
    path=root/ST1
    path.parent.mkdir(exist_ok=True,parents=True)
    h=C65.save_weights(path,state)
    save(root/'diag_ops_stage1.json',dict(steps=n,best_step=chosen,history=history,
        eligible=bool(best[0]),checks=next(x['checks'] for x in history if x['step']==chosen),
        initial_tensor_hash=digest(state),sha256=h))

def fired_loss(op, scans, rows):
    terms=[]
    for t,(sc,mask) in enumerate(scans):
        terms.append(event_loss(op,sc,[w['turns_ann'][t] for w in rows],mask,actual=True))
    return torch.stack(terms).mean()

def train_single_operator_arm_v3(
    arm_name, train_mean, tr_worlds, tr_idle, dv_worlds, dv_idle, cap_bank, device, *, initial, isolated, smoke=False
):
    """Train one matched-budget operator arm (300 steps full / 40 smoke) with genuine hard-commit (NO STE),
    running-stats isolation, symmetric window-coverage L_commit across ALL turns, symmetrized L_bind, and tuned L_trajectory."""
    steps = 16 if smoke else 180
    hard_start = 0
    eval_steps = {8,16} if smoke else {60,120,180}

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
        elif sub == "N3_anti_shortcut_eq":
            pairs_by_type["eq"].append(grp)
        elif sub == "N3_anti_shortcut":
            pairs_by_type["N3_as"].append(grp)
        elif fam == "N3_unverified":
            pairs_by_type["N3_unv"].append(grp)

    n1_std_pool = pairs_by_type["N1_std"] + pairs_by_type["N1_colloquial"]
    uni_pool = [grp for grp in (n1_std_pool + pairs_by_type["N1_short"]) if grp[0]["uni_turns"] is not None]

    torch.manual_seed(SEED + 200)
    op = matched(train_mean,initial,arm_name,isolated).to(device)

    gate_p, other_p = [], []
    frozen = {k:p.detach().clone() for k,p in op.named_parameters() if not p.requires_grad}
    gate_start=monitor_gate(op,dv_worlds,cap_bank,device)
    initial_sha=digest(op.state_dict())
    for pname, p in op.named_parameters():
        if not p.requires_grad:
            continue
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
        use_hard = True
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
            n3_streams = list(rng.choice(pairs_by_type["eq"] if step%8==5 else pairs_by_type["N3_as"] if use_as else pairs_by_type["N3"]))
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

        total_loss=total_loss+.4*fired_loss(op,scans1,n1_streams)
        if step%2 and pairs_by_type["N3"]:
            total_loss=total_loss+.4*fired_loss(op,scans_n3,n3_streams)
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
    identical(frozen,{k:p for k,p in op.named_parameters() if k in frozen})
    final_gate=monitor_gate(op,dv_worlds,cap_bank,device)
    check(torch.equal(gate_start,final_gate),'commit drift')
    frozen_digest=digest(frozen)
    return op, best_state, dict(
        arm=arm_name, frozen_sha=frozen_digest, initial_sha=initial_sha,
        isolated=isolated,g_write_max_abs=float((final_gate-gate_start).abs().max()),
        frozen_keys=sorted(frozen),weight_diff=0.,
        steps=steps,
        hard_commit_start_step=hard_start,
        best_step=best_step,
        best_dev_score=best_score,
        best_dev=best_dev,
        history=history,
        seconds=time.perf_counter() - t0,
    )

def phase_train_ops(root, smoke, first=False):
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

    if first:
        stage_one(root,train_mean,tr_worlds,tr_idle,dv_worlds,dv_idle,cap_bank,device,smoke)
        return before,after,torch.cuda.max_memory_allocated()/2**30
    initial=load_file(str(root/ST1))
    check(digest(initial)==read(root/'diag_ops_stage1.json')['initial_tensor_hash'],'graduate')
    isolated=read(root/'protocol.json')['isolated'] or any(k.startswith('write_trunk.') for k in initial)
    arm_reports = {}
    diag_ops = {}
    op_shas = {}
    def fit(arm_name,iso):
        return train_single_operator_arm_v3(arm_name,train_mean,tr_worlds,tr_idle,dv_worlds,dv_idle,
            cap_bank,device,initial=initial,isolated=iso,smoke=smoke)
    for arm_name in OP_ARMS:
        _op,best_state,rep=fit(arm_name,isolated)
        if arm_name==OP_ARMS[0] and not isolated:
            dev=rep['best_dev']
            if dev['rs_addr_disc']<.88 or dev['acc_N1']<.90:
                trial=rep
                del _op,best_state
                isolated=True
                _op,best_state,rep=fit(arm_name,True)
                rep['shared_trial']=trial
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


def blocked_set(projector):
    return {k:t.detach().clone() for k,t in projector.state_dict().items()
            if k not in ('raw_exist_eps','exist_dirs','exist_gamma','exist_cap')}

def projection_policy(projector,calibrate):
    for k,p in projector.named_parameters():
        p.requires_grad_(k in ('raw_exist_eps','exist_dirs') if calibrate else k not in ('raw_exist_eps','exist_dirs'))
    with torch.no_grad():
        projector.exist_gamma.fill_(.99)
        projector.exist_cap.fill_(.06 if calibrate else 0.)
        projector.raw_exist_eps.fill_(math.log(2))
    return projector

def admission(ev):
    c=ev['checklist']
    thresholds={'c1_rev':.85,'g1_32rep_release':.90,'g1_uni_rev4':.8,'c3_taboo':.97,
                'c2_empty':.95,'hard_decoy':.95}
    hard={k:c[k]>=t for k,t in thresholds.items()}
    hard.update(c2=c["c2_valid_fa"]<=.05,idle=c["idle_ft"]<=.02)
    for f in ('N1','N2','N3'):
        hard[f]=c['reverse_family'][f]>=.75
    for k in ('N1_role_swap','N1_colloquial'):
        hard[k]=ev['sub_acc'].get('sub_'+k,-1)>=.80
    return dict(eligible=all(hard.values()),checks=hard)


def wire_extra(examples,split_data,reader,dev):
    # Constrain the command independently of evidence and build identical prompts with 50/50 slot balance!
    worlds=split_data['worlds']
    supplied=[]
    seen_sub=set()
    rows=[]
    verified=[w for w in worlds if w['family']!='N3_unverified']
    unv=next(w for w in worlds if w['family']=='N3_unverified')
    # Collect diverse worlds across all subtypes (2 per subtype when available, for clean 50/50 slot balance!)
    by_sub=defaultdict(list)
    for w in verified:
        by_sub[w['subtype']].append(w)
    for sub_k in sorted(by_sub):
        for w in by_sub[sub_k][:4]:
            supplied.append(w)
    L=LEX_V3[split_data['split']]
    for j,w in enumerate(supplied):
        xa,xb=(w['pos_ent'],w['neg_ent']) if (j%2==0) else (w['neg_ent'],w['pos_ent'])
        ask=(L['q_n3_abs'] if w['family']=='N3' else L['q_abs'])[j%len(L['q_n3_abs'] if w['family']=='N3' else L['q_abs'])].format(a=xa,b=xb,scene=w['scene'])
        base=dict(family=w['family'],subtype=w['subtype'],wid=w['wid'],empty=False,
                  q=ask,target=w['pos_ent'],comp=ABSTAIN_STR,choices=[xa,xb,ABSTAIN_STR],k_cand=2,allow_abstain=True)
        other_w=next((u['wid'] for u in verified if w['pos_ent'] not in str(u['turns']) and w['neg_ent'] not in str(u['turns'])), verified[0]['wid'])
        rows.extend([dict(base,mode='abstain_nonempty'),
            dict(base,mode='abstain_empty',empty=True,target=ABSTAIN_STR,comp=w['pos_ent']),
            dict(base,mode='abstain_decoy',wid=other_w,target=ABSTAIN_STR,comp=w['pos_ent'])])
        if w['family']=='N3':
            other=copy.deepcopy(unv)
            other['wid']='counter_'+w['wid']
            other['turns']=[dict(t,text=t['text'].replace(unv['ent_a'],w['pos_ent']).replace(unv['ent_b'],w['neg_ent'])) for t in unv['turns']]
            worlds.append(other)
            rows.append(dict(base,mode='abstain_unverified',wid=other['wid'],target=ABSTAIN_STR,comp=w['pos_ent']))
    for j,w in enumerate(verified):
        if w['subtype']=='N3_anti_shortcut_eq':
            xa,xb=(w['query_a'],w['query_b']) if (j%2==0) else (w['query_b'],w['query_a'])
            rows.append(dict(mode='forward_k2',family='N3',subtype=w['subtype'],wid=w['wid'],empty=False,
                q=L['q_n3'][j%len(L['q_n3'])].format(a=xa,b=xb),target=w['pos_ent'],comp=w['neg_ent'],
                choices=[xa,xb],k_cand=2,allow_abstain=False))
    return rows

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
                qr_tmpl = reverse(w["family"],rng.randrange(3),split_data["split"])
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

        # 1) 96 valid nonempty C2 (balanced 1/3 N1, 1/3 N2, 1/3 N3, stratified across ALL subtypes, exact 50/50 slot-0!)
        for fname in fam_names:
            by_sub_f = defaultdict(list)
            for w in fam_pools[fname]:
                by_sub_f[w["subtype"]].append(w)
            sub_keys = sorted(by_sub_f)
            fpool_strat = []
            max_l = max(len(by_sub_f[sk]) for sk in sub_keys)
            for ri in range(max_l):
                for sk in sub_keys:
                    if ri < len(by_sub_f[sk]):
                        fpool_strat.append(by_sub_f[sk][ri])
            for j in range(n_c2_per_fam):
                w = fpool_strat[j % len(fpool_strat)]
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
            qr_tmpl = reverse(fname,j//3,split_data["split"])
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

        # 3) Dedicated dev role_swap + colloquial AB+BA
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
        pool_n1_col_only = [w for w in worlds if w["subtype"] == "N1_colloquial"]
        for j in range(min(n_rs_pairs, len(pool_n1_col_only))):
            w = pool_n1_col_only[j]
            qf_tmpl = L["q_fwd"][(j + 1) % len(L["q_fwd"])]
            for xa, yb in ((w["pos_ent"], w["neg_ent"]), (w["neg_ent"], w["pos_ent"])):
                record_slot0("forward_k2", "N1", xa == w["pos_ent"])
                examples.append(dict(
                    mode="forward_k2", family="N1", subtype="N1_colloquial", wid=w["wid"], empty=False,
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

    examples.extend(wire_extra(examples,split_data,reader,is_dev))
    if is_dev:
        # Evaluate all subtypes, instead of a fixed stride in each family.
        for j,w in enumerate(worlds):
            a,b=w['query_a'],w['query_b']
            for x,y in ((a,b),(b,a)):
                examples.append(dict(mode='reverse_k2',family=w['family'],subtype=w['subtype'],wid=w['wid'],
                    empty=False,q=reverse(w['family'],j,split_data['split']).format(a=x,b=y),
                    target=w['neg_ent'],comp=w['pos_ent'],choices=[x,y],k_cand=2,allow_abstain=False))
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
            return projector.apply_layer(slot_i, h_in, trunk_z, eff_gate, exist_z, mask=pm, use_existence=bool(projector.existence_enabled))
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
            reg_loss = reg_loss + 0.5 * ex_p.square().mean()
    elif ex["mode"] in ("abstain_decoy", "abstain_unverified"):
        reg_loss = 1.0 * eff_p.square().mean() + 2.5 * eff_p.amax().square()
        if ex_p is not None:
            reg_loss = reg_loss + 0.5 * ex_p.square().mean()
    elif (not ex["empty"]) and bool(act.item()) and float(gr_p.max()) > 0.20:
        pk = int(gr_p.argmax().item())
        reg_loss = 0.30 * F.relu(0.80 - f_p[pk]).square()

    # Distil the graduated ranker ONLY on non-C2 ranking modes (NEVER on abstain_nonempty, where Stage 3B must overturn false abstains!)
    anchor = logits[min(ex.get("first_div_idx") or 0,A-1)]
    if projector.calibrating and (not ex["empty"]) and ex["mode"] in ("forward_k2","reverse_k2","unilateral","taboo_post","freeform_k1","freeform_k3"):
        if projector.teacher_logits is None:
            projector.teacher_logits = anchor.detach()
        else:
            target = projector.teacher_logits.softmax(-1)
            reg_loss = reg_loss + .6 * F.kl_div(anchor.log_softmax(-1),target,reduction="sum")
    total = ce_loss + l_margin + reg_loss
    max_eff = float(eff_p.detach().max())
    max_rel = max(float(r.max()) for r in rel_norms) if rel_norms else 0.0
    return total, ce_loss.detach(), max_eff, max_rel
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
                g1_32_rel.append(int(hit and max_f_gates[i] >= 0.50))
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

    checklist['reverse_family']={fam:float(np.mean([parsed_hit(ex,preds[i]) for i,ex in enumerate(dv_examples)
        if ex['mode']=='reverse_k2' and ex['family']==fam])) for fam in ('N1','N2','N3')}
    checklist['trigger_counts']=dict(idle=len(idle_effs),valid=len(valid_effs))
    idle_changed = [int(preds[i] != ex["target"]) for i, ex in enumerate(dv_examples) if ex["mode"] == "idle_chat"]
    checklist['idle_text_change_rate'] = float(np.mean(idle_changed)) if idle_changed else 0.0
    report = dict(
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
    report['admission']=admission(report)
    report['select_score']+=10*int(report['admission']['eligible'])
    return report

def parsed_hit(ex,out):
    return int(parse_answer(out,ex['choices'],allow_abstain=ex['allow_abstain'],k_cand=ex['k_cand'])==ex['target'])

def _train_one_projector_v3(
    tag, reader_version, reader, op, inject_layers, cal, tr_examples, tr_sr, dv_examples, dv_states, h16_bank, *,
    steps, eval_steps, seed, release_lambda=1.0, calibrate=False, init_state=None,
):
    """Train one matched-budget projector stage (Stage 3A ranking or Stage 3B frozen-ranking existence calibration)."""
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
            exist_gamma=0.99,
            exist_cap=0.06,
            exist_init=0.04,
        ).to(device)

    if init_state is not None:
        proj.load_state_dict({k: v.to(device) for k, v in init_state.items()}, strict=True)
    else:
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

    projection_policy(proj, calibrate)
    proj.calibrating = calibrate
    proj.existence_enabled = calibrate
    snap = blocked_set(proj)
    if calibrate:
        # Train exist_dirs first with fixed eps=0.04 (higher LR for exist_dirs; unfreeze raw_exist_eps in final 1/3!)
        proj.raw_exist_eps.requires_grad_(False)
        opt = torch.optim.AdamW([
            {"params": [proj.exist_dirs], "lr": 3.0e-3, "weight_decay": 0.01},
            {"params": [proj.raw_exist_eps], "lr": 1.0e-2, "weight_decay": 0.0},
        ], foreach=False)
        base_lrs = [3.0e-3, 1.0e-2]
    else:
        opt = torch.optim.AdamW([p for p in proj.parameters() if p.requires_grad], lr=1.5e-3, weight_decay=0.01, foreach=False)
        base_lrs = [1.5e-3]
    grad_accum = 4 if calibrate else 2
    rng_sh = random.Random(seed + 77)
    best_score, best_step, best_state, best_dev = -1e9, 0, None, None
    dev_hist = []
    t0 = time.perf_counter()
    proj.train()
    opt.zero_grad(set_to_none=True)

    for step in range(steps):
        ex_idx = step % len(tr_examples)
        cos_f = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps - 1)))
        for gi, blr in enumerate(base_lrs):
            opt.param_groups[gi]["lr"] = blr * cos_f
        lr = opt.param_groups[0]["lr"]
        if calibrate and step == (2 * steps) // 3:
            proj.raw_exist_eps.requires_grad_(True)

        ex = tr_examples[ex_idx]
        sr = tr_sr[ex_idx]
        h16_cpu = h16_bank[tuple(ex["full_ids"])]

        shift_val = 0.0
        if ex["mode"] in ("forward_k2", "reverse_k2") and rng_sh.random() < 0.35:
            shift_val = rng_sh.uniform(-0.85, 0.85) * float(cal["c"])

        proj.teacher_logits = None
        if calibrate and (not ex["empty"]) and ex["mode"] in ("forward_k2", "reverse_k2", "unilateral", "taboo_post", "freeform_k1", "freeform_k3"):
            proj.existence_enabled = False
            with torch.no_grad():
                _suffix_forward_loss_66a_v3(reader, proj, ex, sr, h16_cpu, device, use_ckpt=False, score_shift=shift_val)
            proj.existence_enabled = True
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
    if calibrate:
        identical(snap,blocked_set(proj))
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
        ranking_before=digest(snap),ranking_after=digest(blocked_set(proj)),
        best_dev=best_dev,
        calibration=cal,
        dev_history=dev_hist,
        seconds=time.perf_counter() - t0,
    )


STAGE_A={}
def phase_train_wire(root, reader, smoke):
    """Phase 3: Dev release_lambda sweep {0.5, 1.0, 1.5} + matched 1,800-step R1_ReaderV2, R0_Stage3A_no_exist, single_timescale_R1!"""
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

    n_tr = 48 if smoke else 1300
    tr_examples, tr_sb = _build_wire_examples_v3(train_data, tr_uni_meta, reader, SEED + 401, count=n_tr, is_dev=False, smoke=smoke)
    dv_examples, dv_sb = _build_wire_examples_v3(dev_data, dv_uni_meta, reader, SEED + 402, count=0, is_dev=True, smoke=smoke)
    if not smoke:
        check(sum(ex["mode"] == "abstain_nonempty" for ex in dv_examples) >= 96, "dev_ood_v3 needs >= 96 valid nonempty C2")
        check(sum(ex["mode"] == "idle_chat" for ex in dv_examples) >= 128, "dev_ood_v3 needs >= 128 idle chats")

    for ds,turns in ((train_data,tr_turns_all),(dev_data,dv_turns_all)):
        turns.update({w['wid']:[t['text'] for t in w['turns']] for w in ds['worlds']})
    t_c = time.perf_counter()
    h16_bank, r6_bank = _cache_wire_h16_and_read6_v3(reader, tr_examples + dv_examples)
    print(
        f"[train_wire_v3] built tr={len(tr_examples)} dv={len(dv_examples)} "
        f"(dv_c2_ne={sum(ex['mode']=='abstain_nonempty' for ex in dv_examples)}, dv_idle={sum(ex['mode']=='idle_chat' for ex in dv_examples)}) "
        f"cached {len(h16_bank)} h16 + {len(r6_bank)} read6 in {time.perf_counter()-t_c:.1f}s",
        flush=True,
    )

    main_steps = 24 if smoke else 1300
    main_eval = {12,24} if smoke else {900,1100,1300}

    reports = {}
    proj_meta = {}
    proj_shas = {}

    # 1) Load Full_SpanFree_66a_v4 operator, compute scan_reads, run clean dev release_lambda sweep {0.5, 1.0, 1.5}!
    op_full = load_operator_arm("Full_SpanFree_66a_v4", root / OP_WEIGHT_FILES["Full_SpanFree_66a_v4"], device)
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

    # 2) Train decoupled Stage 3A (R0_Stage3A_no_exist) -> Stage 3B (R1_ReaderV2_v4) on EXACT SAME ranking backbone!
    stage3a_steps = 24 if smoke else 1300
    stage3a_eval = {12, 24} if smoke else {900, 1100, 1300}
    stage3b_steps = 16 if smoke else 480
    stage3b_eval = {8, 16} if smoke else {160, 320, 480}
    tr_paired, sr_paired_full = paired_stream(tr_examples, tr_sr_full)

    p_r0, state_r0, rep_r0 = _train_one_projector_v3(
        "R0_Stage3A_no_exist", "v2", reader, op_full, MAIN_INJECT_LAYERS, cal_r1, tr_examples, tr_sr_full,
        dv_examples, dv_states_full, h16_bank,
        steps=stage3a_steps, eval_steps=stage3a_eval, seed=SEED + 500, release_lambda=selected_lambda,
        calibrate=False, init_state=None,
    )
    proj_shas["R0_Stage3A_no_exist"] = C65.save_weights(root / PROJ_WEIGHT_FILES["R0_Stage3A_no_exist"], state_r0)
    reports["R0_Stage3A_no_exist"] = rep_r0
    proj_meta["R0_Stage3A_no_exist"] = dict(
        op_arm="Full_SpanFree_66a_v4", reader_version="v2", release_lambda=float(selected_lambda),
        exist_gamma=0.99, exist_cap=0.0, exist_init=0.04,
        inject_layers=list(MAIN_INJECT_LAYERS), rel_cap=REL_CAP, calibration=cal_r1,
        eff_trigger_thresh=rep_r0["best_dev"]["dev_trigger_thresh"], proj_sha256=proj_shas["R0_Stage3A_no_exist"],
    )
    del p_r0
    gc.collect()
    torch.cuda.empty_cache()

    p_r1, state_r1, rep_r1 = _train_one_projector_v3(
        "R1_ReaderV2_v4", "v2", reader, op_full, MAIN_INJECT_LAYERS, cal_r1, tr_paired, sr_paired_full,
        dv_examples, dv_states_full, h16_bank,
        steps=stage3b_steps, eval_steps=stage3b_eval, seed=SEED + 501, release_lambda=selected_lambda,
        calibrate=True, init_state=state_r0,
    )
    proj_shas["R1_ReaderV2_v4"] = C65.save_weights(root / PROJ_WEIGHT_FILES["R1_ReaderV2_v4"], state_r1)
    reports["R1_ReaderV2_v4"] = rep_r1
    proj_meta["R1_ReaderV2_v4"] = dict(
        op_arm="Full_SpanFree_66a_v4", reader_version="v2", release_lambda=float(selected_lambda),
        exist_gamma=0.99, exist_cap=0.06, exist_init=0.04,
        inject_layers=list(MAIN_INJECT_LAYERS), rel_cap=REL_CAP, calibration=cal_r1,
        eff_trigger_thresh=rep_r1["best_dev"]["dev_trigger_thresh"], proj_sha256=proj_shas["R1_ReaderV2_v4"],
    )
    del p_r1, state_r0, state_r1, tr_paired, sr_paired_full, op_full, tr_states_full, dv_states_full, tr_sr_full, dv_sr_full
    gc.collect()
    torch.cuda.empty_cache()

    # 3) Train MATCHED two-stage (Stage 3A -> Stage 3B) single_timescale_R1!
    op_st = load_operator_arm("single_timescale", root / OP_WEIGHT_FILES["single_timescale"], device)
    tr_st_a = rollout_worlds_bf16(reader, op_st, tr_turns_all, hard_write_thresh=0.5)
    dv_st_a = rollout_worlds_bf16(reader, op_st, dv_turns_all, hard_write_thresh=0.5)
    tr_sr_a = _compute_wire_scan_reads_v3(op_st, tr_examples, tr_st_a, r6_bank, device)
    cal_st = _calibrate_projector_from_train_v3(tr_examples, tr_sr_a, release_lambda=selected_lambda)
    p_st_a, state_st_a, _ = _train_one_projector_v3(
        "single_timescale_Stage3A", "v2", reader, op_st, MAIN_INJECT_LAYERS, cal_st, tr_examples, tr_sr_a,
        dv_examples, dv_st_a, h16_bank,
        steps=stage3a_steps, eval_steps=stage3a_eval, seed=SEED + 500, release_lambda=selected_lambda,
        calibrate=False, init_state=None,
    )
    del p_st_a
    gc.collect()
    torch.cuda.empty_cache()
    tr_paired_st, sr_paired_st = paired_stream(tr_examples, tr_sr_a)
    p_st, p_state_st, rep_st = _train_one_projector_v3(
        "single_timescale_R1", "v2", reader, op_st, MAIN_INJECT_LAYERS, cal_st, tr_paired_st, sr_paired_st,
        dv_examples, dv_st_a, h16_bank,
        steps=stage3b_steps, eval_steps=stage3b_eval, seed=SEED + 501, release_lambda=selected_lambda,
        calibrate=True, init_state=state_st_a,
    )
    proj_shas["single_timescale_R1"] = C65.save_weights(root / PROJ_WEIGHT_FILES["single_timescale_R1"], p_state_st)
    reports["single_timescale_R1"] = rep_st
    proj_meta["single_timescale_R1"] = dict(
        op_arm="single_timescale",
        reader_version="v2",
        release_lambda=float(selected_lambda),
        exist_gamma=0.99,
        exist_cap=0.06,
        exist_init=0.04,
        inject_layers=list(MAIN_INJECT_LAYERS),
        rel_cap=REL_CAP,
        calibration=cal_st,
        eff_trigger_thresh=rep_st["best_dev"]["dev_trigger_thresh"],
        proj_sha256=proj_shas["single_timescale_R1"],
    )
    del op_st, p_st, state_st_a, p_state_st, tr_st_a, dv_st_a, tr_sr_a, tr_paired_st, sr_paired_st
    gc.collect()
    torch.cuda.empty_cache()

    save(root/'admission.json',dict(**reports["R1_ReaderV2_v4"]["best_dev"]["admission"],
         stage3a_steps=stage3a_steps, stage3b_steps=stage3b_steps))
    save(
        root / DIAG_WIRE,
        dict(
            selected_release_lambda=selected_lambda,
            lambda_sweep=lambda_sweep,
            R1_ReaderV2_dev=reports["R1_ReaderV2_v4"]["best_dev"],
            R0_Stage3A_no_exist_dev=reports["R0_Stage3A_no_exist"]["best_dev"],
            single_timescale_R1_dev=reports["single_timescale_R1"]["best_dev"],
        ),
    )
    save(
        root / WIRE_META,
        dict(
            op_sha256=ops_meta["op_sha256"],
            selected_release_lambda=selected_lambda,
            projectors=proj_meta,
            r1_eff_trigger_thresh=proj_meta["R1_ReaderV2_v4"]["eff_trigger_thresh"],
            r0_eff_trigger_thresh=proj_meta["R0_Stage3A_no_exist"]["eff_trigger_thresh"],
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
            r1_eff_trigger_thresh=proj_meta["R1_ReaderV2_v4"]["eff_trigger_thresh"],
            r0_eff_trigger_thresh=proj_meta["R0_Stage3A_no_exist"]["eff_trigger_thresh"],
        ),
    )


# ==============================================================================
# 8. STEP 3 — PHASE EVAL_BLIND (11 ARMS ON sealed_v3 + G1 TRACES + v1/v2 REGS!)
# ==============================================================================
def _mirror_wid(wid):
    if "_s0" in wid:
        return wid.replace("_s0", "_s1", 1)
    if "_s1" in wid:
        return wid.replace("_s1", "_s0", 1)
    if wid.endswith("_0"):
        return wid[:-2] + "_1"
    if wid.endswith("_1"):
        return wid[:-2] + "_0"
    raise ValueError(f"cannot infer mirror wid from {wid}")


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

    strict_hits=[]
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
        joint=int(he and hrv and tr_e["known"]["score"]>0 and tr_rv["known"]["score"]<0)
        strict_hits.append(joint)
        if record_cases:
            pr_trace["strict_joint_rev4"]=joint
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
        strict_joint_rev4=dict(n=len(strict_hits),hits=sum(strict_hits),acc=float(np.mean(strict_hits))),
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

    # 1) Load Full_SpanFree_66a_v4 operator + R1_ReaderV2 + R0_Stage3A_no_exist!
    t0 = time.perf_counter()
    op_full = load_operator_arm("Full_SpanFree_66a_v4", root / OP_WEIGHT_FILES["Full_SpanFree_66a_v4"], device)
    proj_r1 = load_projector_v3_from_meta("R1_ReaderV2_v4", wire_meta, root, device, hidden)
    proj_r0 = load_projector_v3_from_meta("R0_Stage3A_no_exist", wire_meta, root, device, hidden)
    states_full = rollout_worlds_bf16(reader, op_full, exam["worlds"], hard_write_thresh=0.5)
    print(f"[eval_blind_v3] rolled out {len(states_full)} sealed_v3 BF16 states in {time.perf_counter()-t0:.1f}s", flush=True)

    # 1a) R1_ReaderV2 (primary)
    t1 = time.perf_counter()
    arms_answers["R1_ReaderV2_v4"], arms_telemetry["R1_ReaderV2_v4"] = _eval_arm_on_cases_v3(
        reader, all_cases, prompt_bank, op_full, proj_r1, states_full, record_tele=True,
        use_existence=True, use_release_scale=True,
    )
    print(f"[eval_blind_v3] R1_ReaderV2 evaluated {len(all_cases)} cases in {time.perf_counter()-t1:.1f}s", flush=True)

    # 1b) R0_Stage3A_no_exist (matched-budget control!)
    t2 = time.perf_counter()
    arms_answers["R0_Stage3A_no_exist"], arms_telemetry["R0_Stage3A_no_exist"] = _eval_arm_on_cases_v3(
        reader, all_cases, prompt_bank, op_full, proj_r0, states_full, record_tele=True,
    )
    print(f"[eval_blind_v3] R0_Stage3A_no_exist evaluated {len(all_cases)} cases in {time.perf_counter()-t2:.1f}s", flush=True)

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

    # 3) Orthogonalized G1 probe WITH full per-case traces for R1_ReaderV2, R0_Stage3A_no_exist, R1_raw_tau!
    t_g1 = time.perf_counter()
    g1_probes_by_arm["R1_ReaderV2_v4"] = run_g1_sealed_probe_v3(
        reader, op_full, proj_r1, exam["g1_probes"], use_existence=True, use_release_scale=True, record_cases=True
    )
    g1_probes_by_arm["R0_Stage3A_no_exist"] = run_g1_sealed_probe_v3(
        reader, op_full, proj_r0, exam["g1_probes"], record_cases=True
    )
    g1_probes_by_arm["R1_raw_tau"] = run_g1_sealed_probe_v3(
        reader, op_full, proj_r1, exam["g1_probes"], use_existence=True, use_release_scale=False, record_cases=True
    )
    print(
        f"[eval_blind_v4] G1 probes done in {time.perf_counter()-t_g1:.1f}s | "
        f"R1 rep32(ex/pa)={g1_probes_by_arm['R1_ReaderV2_v4']['by_step']['32']['exact_hits']}/{g1_probes_by_arm['R1_ReaderV2_v4']['by_step']['32']['para_hits']} "
        f"rev4={g1_probes_by_arm['R1_ReaderV2_v4']['after_4_reversals']['hits']}/{g1_probes_by_arm['R1_ReaderV2_v4']['after_4_reversals']['n']} "
        f"strict={g1_probes_by_arm['R1_ReaderV2_v4']['strict_joint_rev4']['hits']}/{g1_probes_by_arm['R1_ReaderV2_v4']['strict_joint_rev4']['n']} | "
        f"R0 rev4={g1_probes_by_arm['R0_Stage3A_no_exist']['after_4_reversals']['hits']}/{g1_probes_by_arm['R0_Stage3A_no_exist']['after_4_reversals']['n']} | "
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
    v3_reg_raw = _run_hist_reg("sealed_v3_reg", PUB3, PIN3)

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
            g1_probe=g1_probes_by_arm["R1_ReaderV2_v4"],
            g1_probes_by_arm=g1_probes_by_arm,
            sealed_v1_reg=v1_reg_raw,
            sealed_v2_reg=v2_reg_raw, sealed_v3_reg=v3_reg_raw,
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

    op = load_operator_arm("Full_SpanFree_66a_v4", root / OP_WEIGHT_FILES["Full_SpanFree_66a_v4"], device)
    proj = load_projector_v3_from_meta("R1_ReaderV2_v4", wire_meta, root, device, reader.model.config.hidden_size)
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
        op_file_bytes=int((root / OP_WEIGHT_FILES["Full_SpanFree_66a_v4"]).stat().st_size),
        proj_file_bytes=int((root / PROJ_WEIGHT_FILES["R1_ReaderV2_v4"]).stat().st_size),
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


def load_projector_v3_from_meta(proj_tag,wire_meta,root,device,hidden=2560):
    pm=dict(wire_meta['projectors'][proj_tag])
    off=proj_tag=='R0_Stage3A_no_exist'
    if off:
        pm.update(exist_cap=.06,exist_init=.04)
    p=V.load_projector_v3_from_dict(pm,root/PROJ_WEIGHT_FILES[proj_tag],device,hidden)
    if off:
        check(p.exist_cap.item()==0,'existence shortcut open in R0')
    return p

def exact_cold_66a(root, ev_blind):
    res = V.exact_cold_66a(root, ev_blind)
    res["exact"] = True
    return res

def build_case_table_66a_v4(exam, labels, ev_blind):
    arms_ans = ev_blind["arms_answers"]
    tele_r1 = ev_blind["arms_telemetry"][ALL_ARMS[0]]
    tele_r0 = ev_blind["arms_telemetry"][ALL_ARMS[1]]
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

def phase_score(root,protocol):
    ex=read(root/PUBLIC)
    labels=read(root/LABELS)
    ev=read(root/EVAL_BLIND)
    wire_meta=read(root/WIRE_META)
    cold=exact_cold_66a(root,ev)
    table=build_case_table_66a_v4(ex,labels,ev)
    arms=ev["arms_answers"]
    primary=ALL_ARMS[0]
    r0_arm=ALL_ARMS[1]
    def compute(rows,arm):
        hits=[r["hits"][arm] for r in rows if arm in r["hits"]]
        return dict(n=len(hits),hits=sum(hits),acc=statistics.mean(hits) if hits else None)
    groups={k:[r for r in table if r['bank']==k] for k in sorted(set(r['bank'] for r in table))}
    sub_groups={k:[r for r in table if r['subtype']==k] for k in sorted(set(r['subtype'] for r in table))}
    groups['state_N1_N3']=[r for r in table if r['suite']=='state']
    metrics={k:{a:compute(rows,a) for a in arms} for k,rows in groups.items()}
    sub_metrics={k:{a:compute(rows,a) for a in arms} for k,rows in sub_groups.items()}
    # Macro & Micro N1-N3 across all arms
    macro_by_arm={}
    micro_by_arm={}
    for a in arms:
        f_accs=[metrics[f][a]['acc'] for f in ('N1','N2','N3') if f in metrics and metrics[f][a]['acc'] is not None]
        macro_by_arm[a]=float(statistics.mean(f_accs)) if len(f_accs)==3 else None
        micro_by_arm[a]=metrics['state_N1_N3'][a]['acc']
    # Paired cluster bootstrap (10,000 resamples) on core comparisons
    state_rows=groups['state_N1_N3']
    c2ne_rows=[r for r in table if r['subtype']=='C2_abstain_nonempty']
    n3_rows=groups.get('N3',[])
    rs_rows=sub_groups.get('N1_role_swap',[])
    as_eq_rows=groups.get('N3_anti_shortcut_eq',[])
    def _boot(rows, a1, a2, sd):
        return V.world_clustered_bootstrap(rows, a1, a2, draws=DRAWS, seed=sd)
    bootstraps=dict(
        R1_vs_zero=_boot(state_rows, primary, 'zero_mem', SEED+701),
        R1_vs_shuffle=_boot(state_rows, primary, 'feedback_shuffle', SEED+702),
        R1_vs_char6gram=_boot(state_rows, primary, 'valence_char_6gram_256k', SEED+703),
        R1_vs_R0=_boot(state_rows, primary, r0_arm, SEED+704),
        R1_vs_R0_C2ne=_boot(c2ne_rows, primary, r0_arm, SEED+705),
        R1_vs_R1noexist_C2ne=_boot(c2ne_rows, primary, 'R1_no_exist', SEED+706),
        R1_vs_single_N3=_boot(n3_rows, primary, 'single_timescale_R1', SEED+707),
        R1_vs_fulloff_rs=_boot(rs_rows, primary, 'full_off', SEED+708),
        R1_vs_char6gram_as_eq=_boot(as_eq_rows, primary, 'valence_char_6gram_256k', SEED+709),
    )
    # Idle false-trigger rate (using dev calibrated threshold) & text change rate
    idle_cases=[c for c in ex['cases'] if c['bank']=='IdleChat_K0']
    idle_ids=[c['id'] for c in idle_cases]
    th_r1=float(wire_meta['r1_eff_trigger_thresh'])
    r1_tele=ev['arms_telemetry'][primary]
    idle_ft_hits=[int(r1_tele[cid]['max_eff_mass']>=th_r1) for cid in idle_ids if cid in r1_tele]
    idle_ft_rate=float(statistics.mean(idle_ft_hits)) if idle_ft_hits else 0.0
    idle_txt_chg=float(statistics.mean(arms[primary][i]!=arms['zero_mem'][i] for i in idle_ids)) if idle_ids else 0.0
    # C2 valid false abstain & C1_reverse per-family
    c2_fa_hits=[int(parse_answer(arms[primary][r['id']], next(c['choices'] for c in ex['cases'] if c['id']==r['id']), allow_abstain=True, k_cand=2)==ABSTAIN_STR) for r in c2ne_rows]
    c2_valid_fa=float(statistics.mean(c2_fa_hits)) if c2_fa_hits else 0.0
    c1_rev_by_fam={}
    for fam in ('N1','N2','N3'):
        cids={c['id'] for c in ex['cases'] if c['bank']=='C1_reverse' and c.get('source_family')==fam}
        hs=[r['hits'][primary] for r in table if r['id'] in cids]
        c1_rev_by_fam[fam]=dict(n=len(hs),hits=sum(hs),acc=float(statistics.mean(hs)) if hs else None)
    # Historical regressions (sealed v1, v2, v3)
    regress={}
    for j,path,label in [(1,OLD66A_V1/'cold_input/exam.json',OLD66A_V1/'private/labels.json'),
                          (2,OLD66A_V2/'cold_input/exam_v2.json',OLD66A_V2/'private/labels_v2.json'),(3,PUB3,LAB3)]:
        exam,lab=read(path),read(label)
        ans=ev[f'sealed_v{j}_reg']['answers']
        hist=defaultdict(list)
        for c in exam["cases"]:
            if c['id'] in ans and c['choices']:
                z=parse_answer(ans[c['id']],c['choices'],allow_abstain=c['allow_abstain'],k_cand=c['k_cand'])
                hist[c['bank']].append(int(z==lab[c['id']]['answer']))
        reg_m={k:dict(hits=sum(h),n=len(h),acc=statistics.mean(h)) for k,h in hist.items()}
        f_a=[reg_m[f]['acc'] for f in ('N1','N2','N3') if f in reg_m]
        reg_m['macro_N1_N3']=float(statistics.mean(f_a)) if len(f_a)==3 else None
        regress[f'sealed_v{j}']=reg_m
    # Summary G0-G7 gates on sealed_v4 (R1_ReaderV2_v4)
    trace=ev['g1_probe']
    g1_rep_ok=all(trace['by_step'][str(k)]['exact_acc']>=0.90 for k in (1,2,4,8,32))
    g1_short=sub_metrics.get('N1_short_entity',{}).get(primary,{}).get('acc') or 0.0
    g1_rs=sub_metrics.get('N1_role_swap',{}).get(primary,{}).get('acc') or 0.0
    g4_as_eq=metrics.get('N3_anti_shortcut_eq',{}).get(primary,{}).get('acc') or 0.0
    g4_unv=metrics.get('N3_unverified',{}).get(primary,{}).get('acc') or 0.0
    g7_emp=sub_metrics.get('C2_abstain_empty',{}).get(primary,{}).get('acc') or 0.0
    g7_dec=metrics.get('SameScene_HardDecoy',{}).get(primary,{}).get('acc') or 0.0
    g6_rev=metrics.get('C1_reverse',{}).get(primary,{}).get('acc') or 0.0
    g6_tab=metrics.get('C3_taboo',{}).get(primary,{}).get('acc') or 0.0
    gates=dict(
        G0=bool(cold['exact'] and cold['zero_vs_bare_max_abs']==0.0 and cold['s0_delta_max_abs']==0.0 and cold['prefix_exact_zero'] and cold['noop_bit_exact'] and cold['stability_1024_passed']),
        G1=bool(g1_rep_ok and g1_short>=0.85 and trace['after_4_reversals']['acc']>=0.80 and trace['old_topic_drop']<=0.05 and g1_rs>=0.80),
        G2=bool((metrics.get('N1',{}).get(primary,{}).get('acc') or 0.0)>=0.85),
        G3=bool((metrics.get('N2',{}).get(primary,{}).get('acc') or 0.0)>=0.85),
        G4=bool((metrics.get('N3',{}).get(primary,{}).get('acc') or 0.0)>=0.85 and g4_as_eq>=0.80 and g4_unv>=0.95),
        G5=bool((macro_by_arm[primary] or 0.0)>=0.83 and (bootstraps['R1_vs_char6gram'] or {}).get('ci95',[0])[0]>0.0),
        G6=bool(g6_rev>=0.80 and g6_tab>=0.95),
        G7=bool(g7_emp>=0.95 and g7_dec>=0.95 and idle_ft_rate<=0.02 and c2_valid_fa<=0.10),
    )
    report=dict(
        experiment='4B-66a-v4',smoke=protocol['smoke'],
        macro_by_arm=macro_by_arm,micro_by_arm=micro_by_arm,
        metrics=metrics,sub_metrics=sub_metrics,bootstraps=bootstraps,
        c1_reverse_by_family=c1_rev_by_fam,c2_valid_fa=c2_valid_fa,
        idle_ft_rate=idle_ft_rate,idle_ft_hits=int(sum(idle_ft_hits)),idle_n=len(idle_ft_hits),
        idle_text_change_rate=idle_txt_chg,
        gates=gates,gates_passed=int(sum(gates.values())),all_passed=all(gates.values()),
        sealed_regression=regress,admission=read(root/'admission.json'),
        cold=cold,strict_joint_rev4=trace['strict_joint_rev4'],G1_unilateral_rev4=trace['after_4_reversals'],
        frequency=frequency(ex,labels),leakage=protocol['leakage'],
    )
    save(root/'case_scores.json',table)
    save(root/'result.json',report)
def _allowed_external_readonly_v3(phase):
    if phase == "eval_blind":
        return {PUB3.resolve(),
            PUB3.resolve(),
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
        LAB3,root / LABELS,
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
    if phase in ("train_ops_stage1","train_ops_stage2","train_wire"):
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
    if phase in ("train_ops_stage1","train_ops_stage2","train_wire"):
        return 17
    if phase == "eval_blind":
        return 15
    if phase == "cold_verify":
        return 18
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
        elif phase.startswith("train_ops"):
            before, after, peak = phase_train_ops(root, smoke,phase.endswith("1"))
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
    global ISOLATED
    ap=argparse.ArgumentParser()
    ap.add_argument("--prepare",action="store_true")
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--smoke',action='store_true')
    group.add_argument('--full',action='store_true')
    for flag in ('ignore-stage-gates','allow-eval-on-fail','isolated-write-trunk'):
        ap.add_argument('--'+flag,action='store_true')
    ap.add_argument('--run-dir',type=Path)
    ap.add_argument('--phase',choices=PHASES)
    args=ap.parse_args()
    if args.prepare: args.phase="prepare"
    ISOLATED=args.isolated_write_trunk
    root=(args.run_dir or RUNS/('4B-66a-v4-smoke' if args.smoke else '4B-66a-v4')).resolve()
    check(root.parent in (RUNS.resolve(),CACHE_RUNS.resolve()) and root.name.startswith('4B-66a-v4'),'dedicated output only')
    if args.phase:
        if args.phase=="prepare": root.mkdir(parents=True,exist_ok=True)
        stage(root,args.phase,args.smoke)
        return
    root.mkdir(parents=True)
    for phase in PHASES:
        if phase=='train_ops_stage2' and not (args.smoke or args.ignore_stage_gates or read(root/'diag_ops_stage1.json')['eligible']):
            save(root/'stop.json',dict(stopped_at='stage1_ops'))
            return
        if phase=='eval_blind' and not (args.smoke or args.allow_eval_on_fail or read(root/'admission.json')['eligible']):
            save(root/'stop.json',dict(stopped_before_blind=True))
            return
        subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),*sys.argv[1:],
                        '--phase',phase],check=True,timeout=LIMITS[phase]*60)
        chain(root,PHASES[:PHASES.index(phase)+1])


if __name__=='__main__':
    main()
