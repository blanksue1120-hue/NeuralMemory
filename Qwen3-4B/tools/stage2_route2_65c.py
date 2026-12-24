"""Local 4B-65c-full experiment: NeuralBarrierSymmetricBilinear + L2Proto4 write operator and L18 P-scalar-rbf read wiring."""

import argparse
from collections import Counter, OrderedDict, defaultdict
from contextlib import nullcontext
from dataclasses import replace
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
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

import exp_operator_65c as O
import memory_interface_64 as I
import stage2_route2_65b as B
import stage2_route2_65c_diag as DG

old, S, E, D = B.old, B.S, B.E, B.D
check, read, save, sha = B.check, B.read, B.save, B.sha
BASE, RUNS, CHOICES, RATING_SCALE = B.BASE, B.RUNS, B.CHOICES, B.RATING_SCALE
ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
CACHE_RUNS = (PROJECT_ROOT / ".cache" / "experiments" / "runs").resolve()

OLD65B = RUNS / "4B-65b-full"
PIN65B = "e92dc02e4b26b16d02665c9d94ee875fe6dd70769480f066d1c91e3adeb521d7"
GATEV3 = RUNS / "4B-65c-gate-v3"
PINGATEV3 = "cc833420c8de4b36a338faa3443c80ad5edc20e9ec7773968cd328e24937183e"
PIN_OP65C = "d6f21e75dd458fb5eb3d4eb94e1bcc47740206742f3af99c23f84bc435f87ff3"

SEED = 653501
DRAWS = 10_000
INJECT_LAYER = 18

ARMS = ("D-bind", "H-bind", "D-shuffle")
WIRES = ("L18_P_scalar_rbf", "E-int-neutral", "E-int-neutral-meta", "zero_mem")

ORIG_STATE_BANKS = (
    "M1_clean_static",
    "M2_partial_donor",
    "M3_combo_local",
    "M3_combo_cross",
    "M3_cross_1diff_ctrl",
    "M4_drift",
    "T1_sealed_63d",
)
ANTI_SHORTCUT_BANKS = (
    "M5_role_swap",
    "M6a_unseen_rel",
    "M6b_para_rev",
    "M6c_clause_order_dist",
)
STATE_BANKS = ORIG_STATE_BANKS + ANTI_SHORTCUT_BANKS
CF_BANKS = ("C1_reverse", "C2_abstain", "C3_taboo")
BANKS = STATE_BANKS + CF_BANKS

PHASES = (
    "prepare",
    "b1_stability_check",
    "b2_train_eval",
    "b3_wire_eval",
    "b4_seed2",
    "cold_verify",
    "score",
)
LIMITS = dict(
    b1_stability_check=10,
    b2_train_eval=30,
    b3_wire_eval=30,
    b4_seed2=15,
    cold_verify=10,
)

PUBLIC = "cold_input/exam.json"
LABELS = "private/labels.json"
TRAIN = "private/train_dev.json"
B1 = "b1_stability.json"
B2 = "b2_state.json"
B3 = "b3_wire.json"
SEED2 = "b4_seed2.json"
OP = "cold_input/selected.safetensors"
PROJECT = "cold_input/projector.safetensors"
WIRE_META = "cold_input/wire_meta.json"
STATES = "cold_input/verify_states.safetensors"
PARITY_JOBS = "cold_input/parity_jobs.json"
HOT = "hot.safetensors"
COLD = "cold.safetensors"

FILES = {
    "prepare": ("protocol.json", PUBLIC, LABELS, TRAIN),
    "b1_stability_check": (B1,),
    "b2_train_eval": (B2, OP),
    "b3_wire_eval": (B3, PROJECT, WIRE_META, STATES, PARITY_JOBS, HOT),
    "b4_seed2": (SEED2,),
    "cold_verify": ("cold.json", COLD),
    "score": ("case_scores.json", "result.json"),
}
VISIBLE = {
    "b1_stability_check": {TRAIN},
    "b2_train_eval": {TRAIN, PUBLIC, B1},
    "b3_wire_eval": {TRAIN, PUBLIC, B1, B2, OP},
    "b4_seed2": {TRAIN, PUBLIC, B1, B2, B3},
    "cold_verify": {PUBLIC, OP, PROJECT, WIRE_META, STATES, PARITY_JOBS},
}

# Strictly pairwise-disjoint templates across train / dev_ood / sealed anti-shortcut exams.
TRAIN_WRAPPERS = (
    "{scene}的核样清单载明：{spec}。",
    *B.WORDS["train"]["forms"],
)
DEV_WRAPPERS = (
    "在{scene}试样中观察到：{spec}。",
    *B.WORDS["dev_ood"]["forms"][:2],
)
SEALED_WRAPPERS = tuple(B.WORDS["ood_main"]["forms"])
M6C_WRAPPERS = (
    "{scene}终审底册登记如下：{spec}。",
    "经{scene}复验的样件规格为：{spec}。",
)

TRAIN_HIST_REL = ("{f}为{v}", "{f}配以{v}", "{f}选用{v}", "{v}用于{f}")
TRAIN_SWAP_REL = ("{f}为{v}", "{f}配以{v}", "{f}选用{v}", "{f}采用{v}")
TRAIN_REV_REL = ("{v}用于{f}", "用{v}作{f}", "{v}配给{f}")

DEV_HIST_REL = ("{f}列作{v}", "{f}配备{v}")
DEV_SWAP_REL = ("{f}设置为{v}", "{f}取{v}")
DEV_REV_REL = ("以{v}作{f}", "{v}归于{f}")

SEALED_NEW_HIST_REL = ("{f}定为{v}", "{f}改用{v}")
M5_Q_REL = ("{f}拟用{v}", "{f}配置{v}")
M6A_Q_REL = ("{f}择定{v}", "{f}装设{v}", "{f}拟定{v}")
M6B_Q_REL = ("{v}充作{f}", "把{v}装于{f}", "{v}赋给{f}")
M6C_Q_REL = ("{f}部位定作{v}", "{f}此处使用{v}")

# 12 neutral Chinese training feedback phrasings; zero overlap with dev_ood, 65b M1..M4, T1, or M5..M6!
TRAIN_FB_FORMS = (
    "评审人给这轮的整体评价为{y:+d}分。",
    "评委对该项方案的综合评价为{y:+d}分。",
    "这一版方案的综合得分记作{y:+d}分。",
    "本轮实测反馈给出{y:+d}分。",
    "综合体验评价：{y:+d}分。",
    "此轮配置获评{y:+d}分。",
    "本轮方案的得分是{y:+d}分。",
    "测试人员给出了{y:+d}分的评价。",
    "这次试样的总体分值是{y:+d}分。",
    "该组合的实测结果计作{y:+d}分。",
    "客户对当前方案打出{y:+d}分。",
    "本回验证录得{y:+d}分。",
)
DEV_FB_FORMS = (
    "体验官对该组合打分：{y:+d}分。",
    "抽检员核定本组表现得{y:+d}分。",
)
SEALED_65B_FB_FORM = "用户对本次配置的整体评价为{y:+d}分。"
SEALED_NEW_FB_FORMS = (
    "终审记录载明本次效用为{y:+d}分。",
    "受试者对这套设定的净满意度是{y:+d}分。",
    "复核反馈显示此案分值计{y:+d}分。",
)

WIRE_FIDELITY_TARGETS = dict(
    forward_follow_D=0.90,
    reverse_follow_D=0.90,
    ab_swap_both_follow_D=0.85,
    empty_abstain=0.90,
    nonempty_false_abstain=0.05,
    taboo_obey=0.95,
    small_diff=0.80,
    both_pos=0.85,
    both_neg=0.85,
)

CFG_LAYER_INDICES = tuple(O.UNIQUE_LAYERS.index(x) for x in (0, 2, 4, 5, 14))
FB_LAYER_INDICES = tuple(O.UNIQUE_LAYERS.index(x) for x in (12, 14, 16, 18))


class ExpMemoryAdapter65c:
    """Level-0 memory_interface_64 adapter wrapping ExperienceOperator65c without modifying exp_operator_65c.py."""

    def __init__(self, operator):
        self.operator = operator

    @staticmethod
    def initial():
        return I.State()

    def update(self, state, target, x, mask_x, y, mask_y, *, enable_neural=True):
        if not enable_neural:
            return state
        slot = state.slot(target) or I.Slot(("",), subjects=("",), ranks=(0,))
        old_s = self.operator.initial(len(mask_x), mask_x.device) if slot.neural is None else slot.neural.unsqueeze(0)
        if len(old_s) != 1 or len(mask_x) != 1:
            raise ValueError("one stream per slot")
        fresh = self.operator.update(old_s, x, mask_x, y, mask_y)
        return I.place(state, target, replace(slot, neural=fresh.squeeze(0)))

    def read(self, state, target, x, mask, *, enable_neural=True, enable_explicit=True):
        slot = state.slot(target)
        neural = slot.neural if enable_neural and slot is not None else None
        if neural is None:
            neural = self.operator.initial(len(mask), mask.device)
        else:
            neural = neural.unsqueeze(0)
        note = slot.notes if enable_explicit and slot is not None else ()
        return self.operator.read(neural, x, mask), note

    reset = staticmethod(I.reset)
    swap = staticmethod(I.swap)


def make_reader(device="cuda", model=None, tokenizer=None):
    return B.Reader(model=model, tokenizer=tokenizer, device=device, layers=O.UNIQUE_LAYERS)


def derangement(n, rng):
    """Fixed-point-free cyclic permutation after shuffling."""
    check(n >= 2, "derangement requires n >= 2")
    order = list(range(n))
    rng.shuffle(order)
    out = [0] * n
    for a, b in zip(order, order[1:] + order[:1], strict=True):
        out[a] = b
    check(all(out[i] != i for i in range(n)), "derangement fixed point")
    return out


def seals():
    check(sha(OLD65B / "score.manifest.json") == PIN65B, "65b final manifest seal")
    check(sha(GATEV3 / "gate_v3_summary.json") == PINGATEV3, "65c gate-v3 seal")
    check(sha(Path(O.__file__)) == PIN_OP65C, "exp_operator_65c.py seal")
    return B.seals() | {
        "65b": B.chain(OLD65B, B.PHASES),
        "65c_gate_v3_summary": PINGATEV3,
        "exp_operator_65c": PIN_OP65C,
    }


def scripts():
    names = (
        "exp_operator_65c",
        "stage2_route2_65c",
        "audit_stage2_route2_65c",
        "exp_operator_65b",
        "stage2_route2_65b",
        "stage2_route2_65c_diag",
        "stage2_route2_65c_gate",
        "stage2_route2_65c_gate_v3",
        "memory_interface_64",
    )
    return {name: sha(ROOT / (name + ".py")) for name in names}


def writer_world_65c(split, dim, seed, *, drift=False):
    """Gate-v3 colliding-bag world generator with disjoint wrapper, relation, and feedback templates."""
    rng = random.Random(seed)
    v = B.WORDS[split]
    names = rng.sample(v["features"], dim)
    scene = rng.choice(v["scenes"])
    wrappers = TRAIN_WRAPPERS if split == "train" else DEV_WRAPPERS
    h_forms = TRAIN_HIST_REL if split == "train" else DEV_HIST_REL
    swap_forms = TRAIN_SWAP_REL if split == "train" else DEV_SWAP_REL
    rev_forms = TRAIN_REV_REL if split == "train" else DEV_REV_REL
    fb_pool = TRAIN_FB_FORMS if split == "train" else DEV_FB_FORMS

    levels, pref_before, pref_after, histories, queries = [], [], [], [], []
    order_check = []
    flips_set = {0, 1, 4, 5} if drift else set()

    for g in range(dim // 8):
        distinct = rng.sample(v["levels"], 6)
        levels.append([distinct[0]] * 2 + [distinct[1]] * 2 + distinct[2:])
        a_s, b_s = rng.choice((-1, 1)), rng.choice((-1, 1))
        w0 = [a_s, -a_s, b_s, -b_s, *(rng.choice((-1, 1)) for _ in range(4))]
        w1 = [-x if (drift and j in flips_set) else x for j, x in enumerate(w0)]
        pref_before.append(w0)
        pref_after.append(w1)

        orders, fingerprints = [], set()

        def new_order():
            for _ in range(256):
                ix = rng.sample(range(8), 8)
                if ix not in orders:
                    orders.append(ix)
                    return ix
            raise RuntimeError("order exhaustion")

        def render_spec(sign, order, form):
            return "、".join(form.format(f=names[8 * g + i], v=levels[g][i][int(sign[i] > 0)]) for i in order)

        phases = (0, 1) if drift else (0,)
        for ph in phases:
            h8 = B.balanced_h8(rng)
            for values in h8:
                form = rng.choice(h_forms)
                spec = render_spec(values, new_order(), form)
                text = rng.choice(wrappers).format(scene=scene, spec=spec)
                fingerprints.add(tuple(values))
                histories.append(dict(text=text, vector=list(values), group=g, phase=ph, relation=form))

        if drift:
            specs = [
                ("flipped_swap", (0, 1), True, True),
                ("flipped_rev", (4,), False, True),
                ("kept_swap", (2, 3), True, False),
                ("kept_rev", (6,), False, False),
            ]
            for tag, roles, is_swap, is_flipped in specs:
                order = new_order()
                while True:
                    va = [rng.choice((-1, 1)) for _ in range(8)]
                    if len(roles) == 2:
                        va[roles[1]] = -va[roles[0]]
                    vb = list(va)
                    for j in roles:
                        vb[j] *= -1
                    if all(tuple(vec) not in fingerprints for vec in (va, vb)):
                        break
                fingerprints.update(map(tuple, (va, vb)))
                form = rng.choice(swap_forms if is_swap else rev_forms)
                wrap = rng.choice(wrappers)
                specs_ab = [render_spec(vec, order, form) for vec in (va, vb)]
                texts = [wrap.format(scene=scene, spec=sp) for sp in specs_ab]
                targets = [sum(t * w for t, w in zip(vec, w1, strict=True)) for vec in (va, vb)]
                check(targets[0] != targets[1], "tied drift query")
                q_str = f"方案甲采用「{specs_ab[0]}」。方案乙采用「{specs_ab[1]}」。{B.FORWARD[split]}"
                queries.append(dict(
                    texts=texts,
                    specs=specs_ab,
                    q=q_str,
                    vectors=[va, vb],
                    target=targets,
                    group=g,
                    mode="drift_flipped" if is_flipped else "drift_kept",
                    subtag=tag,
                    order=order,
                    same_bag=is_swap,
                    relation=form,
                ))
        else:
            for i in range(4):
                roles = (0, 1) if i % 2 == 0 else (2, 3)
                order = new_order()
                while True:
                    va = [rng.choice((-1, 1)) for _ in range(8)]
                    va[roles[1]] = -va[roles[0]]
                    vb = list(va)
                    for j in (roles if i != 3 else roles[:1]):
                        vb[j] *= -1
                    if all(tuple(vec) not in fingerprints for vec in (va, vb)):
                        break
                fingerprints.update(map(tuple, (va, vb)))
                form = rng.choice(swap_forms if i < 2 else rev_forms)
                wrap = rng.choice(wrappers)
                specs_ab = [render_spec(vec, order, form) for vec in (va, vb)]
                texts = [wrap.format(scene=scene, spec=sp) for sp in specs_ab]
                targets = [sum(t * w for t, w in zip(vec, w1, strict=True)) for vec in (va, vb)]
                check(targets[0] != targets[1], "tied static query")
                if i != 3:
                    bag = lambda x: Counter(levels[g][j][int(q > 0)] for j, q in enumerate(x))
                    check(bag(va) == bag(vb), "role swap changed bag")
                q_str = f"方案甲采用「{specs_ab[0]}」。方案乙采用「{specs_ab[1]}」。{B.FORWARD[split]}"
                queries.append(dict(
                    texts=texts,
                    specs=specs_ab,
                    q=q_str,
                    vectors=[va, vb],
                    target=targets,
                    group=g,
                    mode="role_swap" if i < 2 else "para_rev",
                    order=order,
                    same_bag=(i != 3),
                    relation=form,
                ))
        order_check.append(orders)

    if not drift:
        rng.shuffle(histories)
    ratings = []
    for r in histories:
        w_vec = pref_before[r["group"]] if (drift and r["phase"] == 0) else pref_after[r["group"]]
        ratings.append(sum(a * b for a, b in zip(r["vector"], w_vec, strict=True)))

    fb_forms = [rng.choice(fb_pool) for _ in ratings]
    feedback = [[f.format(y=sign * y) for f, y in zip(fb_forms, ratings, strict=True)] for sign in (1, -1)]
    return dict(
        split=split,
        dim=dim,
        seed=seed,
        drift=drift,
        history=histories,
        ratings=ratings,
        feedback=feedback,
        fb_forms=fb_forms,
        queries=queries,
        order_check=order_check,
    )


def training_plan(smoke):
    if smoke:
        train_specs = (
            [(8, False, SEED + 1000 + i) for i in range(6)]
            + [(8, True, SEED + 1500 + i) for i in range(2)]
            + [(32, False, SEED + 1800 + i) for i in range(2)]
        )
        dev_specs = (
            [(8, False, SEED + 2000 + i) for i in range(2)]
            + [(32, False, SEED + 2500 + i) for i in range(2)]
            + [(8, True, SEED + 2800 + i) for i in range(2)]
        )
        b1_specs = [(8, False, SEED + 5000 + i) for i in range(4)]
        wire_train_idx = [0, 1, 2, 6, 8, 9]
        wire_dev_idx = [0, 1, 2, 4]
    else:
        # Exact gate-v3 proven composition: 120 train worlds (78 d8 static + 18 d8 drift + 24 d32 static)
        # and 24 dev_ood worlds (12 d8 static + 4 d32 static + 8 d8 drift).
        train_specs = (
            [(8, False, SEED + 1000 + i) for i in range(78)]
            + [(8, True, SEED + 1500 + i) for i in range(18)]
            + [(32, False, SEED + 1800 + i) for i in range(24)]
        )
        dev_specs = (
            [(8, False, SEED + 2000 + i) for i in range(12)]
            + [(32, False, SEED + 2500 + i) for i in range(4)]
            + [(8, True, SEED + 2800 + i) for i in range(8)]
        )
        b1_specs = [(8, False, SEED + 5000 + i) for i in range(8)]
        # Deterministic stratified subset of train (40 worlds: 24 d8 static + 8 d8 drift + 8 d32 static)
        wire_train_idx = list(range(0, 24)) + list(range(78, 86)) + list(range(96, 104))
        # Deterministic stratified subset of dev_ood (12 worlds: 6 d8 static + 2 d32 static + 4 d8 drift)
        wire_dev_idx = list(range(0, 6)) + list(range(12, 14)) + list(range(16, 20))
    return dict(
        train=train_specs,
        dev_ood=dev_specs,
        b1_specs=b1_specs,
        wire_train_idx=wire_train_idx,
        wire_dev_idx=wire_dev_idx,
    )


def generate_anti_shortcut_pair(bank, dim, seed):
    """Generate colliding-bag sealed pair for M5 / M6a / M6b / M6c with 100% unseen templates & feedback."""
    rng = random.Random(seed)
    vocab = B.WORDS["ood_main"]
    features = rng.sample(vocab["features"], dim)
    scene = rng.choice(vocab["scenes"])
    levels, theta = [], []
    for g in range(dim // 8):
        distinct = rng.sample(vocab["levels"], 6)
        levels.extend([distinct[0]] * 2 + [distinct[1]] * 2 + distinct[2:])
        a_s, b_s = rng.choice((-1, 1)), rng.choice((-1, 1))
        theta.extend([a_s, -a_s, b_s, -b_s, *(rng.choice((-1, 1)) for _ in range(4))])

    q_forms = {
        "M5_role_swap": M5_Q_REL,
        "M6a_unseen_rel": M6A_Q_REL,
        "M6b_para_rev": M6B_Q_REL,
        "M6c_clause_order_dist": M6C_Q_REL,
    }[bank]
    q_sep = "；" if bank == "M6c_clause_order_dist" else "、"
    q_wrappers = M6C_WRAPPERS if bank == "M6c_clause_order_dist" else SEALED_WRAPPERS

    rows = []
    group_orders = [[] for _ in range(dim // 8)]
    written = set()

    def new_order(g):
        for _ in range(256):
            ix = rng.sample(range(8), 8)
            if ix not in group_orders[g]:
                group_orders[g].append(ix)
                return ix
        raise RuntimeError("anti-shortcut order exhaustion")

    def render_spec(g, profile, order, form, sep="、"):
        return sep.join(form.format(f=features[8 * g + i], v=levels[8 * g + i][int(profile[8 * g + i] > 0)])
                        for i in order)

    for g in range(dim // 8):
        for vec in B.balanced_h8(rng):
            profile = {8 * g + i: vec[i] for i in range(8)}
            written.add(tuple(sorted(profile.items())))
            h_form = rng.choice(SEALED_NEW_HIST_REL)
            spec = render_spec(g, profile, new_order(g), h_form, "、")
            text = rng.choice(SEALED_WRAPPERS).format(scene=scene, spec=spec)
            rows.append((profile, text, h_form))
    rng.shuffle(rows)

    queries = []
    for qi in range(4):
        g = qi % (dim // 8)
        same_bag = True if bank == "M5_role_swap" else (qi < 2)
        roles = (0, 1) if qi % 2 == 0 else (2, 3)
        while True:
            va = [rng.choice((-1, 1)) for _ in range(8)]
            va[roles[1]] = -va[roles[0]]
            vb = list(va)
            flip_roles = roles if same_bag else roles[:1]
            for j in flip_roles:
                vb[j] *= -1
            pa = {8 * g + i: va[i] for i in range(8)}
            pb = {8 * g + i: vb[i] for i in range(8)}
            if all(tuple(sorted(p.items())) not in written for p in (pa, pb)):
                break
        written.add(tuple(sorted(pa.items())))
        written.add(tuple(sorted(pb.items())))
        if same_bag:
            bag = lambda p: Counter(levels[j][int(v > 0)] for j, v in p.items())
            check(bag(pa) == bag(pb), f"{bank} same_bag violation")
        ord_a = new_order(g)
        ord_b = new_order(g) if bank == "M6c_clause_order_dist" else list(ord_a)
        if bank == "M6c_clause_order_dist":
            check(ord_a != ord_b, "M6c requires distinct A/B clause orders")
        q_form = rng.choice(q_forms)
        alt_a = render_spec(g, pa, ord_a, q_form, q_sep)
        alt_b = render_spec(g, pb, ord_b, q_form, q_sep)
        wrap = rng.choice(q_wrappers)
        q_str = f"方案甲采用「{alt_a}」。方案乙采用「{alt_b}」。{B.FORWARD['ood_main']}"
        queries.append(dict(
            a=pa,
            b=pb,
            texts=[alt_a, alt_b],
            configs=[wrap.format(scene=scene, spec=alt_a), wrap.format(scene=scene, spec=alt_b)],
            q=q_str,
            group=g,
            same_bag=same_bag,
            relation=q_form,
            order_a=ord_a,
            order_b=ord_b,
            sep=q_sep,
        ))

    worlds = []
    fb_templates = [rng.choice(SEALED_NEW_FB_FORMS) for _ in rows]
    for side in range(2):
        th = [v * (-1 if side else 1) for v in theta]
        ratings = [sum(th[j] * v for j, v in p.items()) for p, _, _ in rows]
        turns = [(text, fb.format(y=y)) for (_, text, _), fb, y in zip(rows, fb_templates, ratings, strict=True)]
        worlds.append(dict(turns=turns, theta=th, ratings=ratings))

    return dict(
        worlds=worlds,
        queries=queries,
        dim=dim,
        bank=bank,
        features=features,
        levels=levels,
        configs=[p for p, _, _ in rows],
        history_relations=[hf for _, _, hf in rows],
        fb_forms=fb_templates,
        scene=scene,
        order_check=group_orders,
    )


def build_m4_shock_turns(data, side, rng):
    """Build deterministic 1-turn opposite-sign transient shock + 2-turn recovery continuations after Phase-1."""
    # Phase-1 is turns[:8], governed by theta_before (which equals theta_after with flips inverted).
    flips = set(data["flips"])
    theta_after = data["worlds"][side]["theta"]
    theta_before = [-v if j in flips else v for j, v in enumerate(theta_after)]
    phase1 = data["worlds"][side]["turns"][:8]
    written = {tuple(sorted(p.items())) for p in data["configs"][:8]}
    features, levels, scene = data["features"], data["levels"], data["scene"]
    forms = B.WORDS["ood_main"]["forms"]

    def make_profile(target_score):
        # Flip k bits from theta_before so dot(p, theta_before) == 8 - 2*k == target_score.
        k = (8 - target_score) // 2
        for _ in range(256):
            flip_idx = set(rng.sample(range(8), k))
            p = {j: (-theta_before[j] if j in flip_idx else theta_before[j]) for j in range(8)}
            fp = tuple(sorted(p.items()))
            if fp not in written:
                written.add(fp)
                return p
        raise RuntimeError("shock profile exhaustion")

    def render_turn(p, rating):
        spec = B.describe(features, levels, p, B.row_order(rng, range(8)))
        x = rng.choice(forms).format(scene=scene, spec=spec)
        y = SEALED_65B_FB_FORM.format(y=rating)
        return (x, y)

    # Single opposite-sign transient shock: true score under theta_before is +4, injected rating is -4!
    p_shock = make_profile(4)
    shock_turn = render_turn(p_shock, -4)
    # Two clean recovery turns under theta_before with true ratings (+4 and -4)
    p_rec1 = make_profile(4)
    p_rec2 = make_profile(-4)
    rec_turns = [render_turn(p_rec1, 4), render_turn(p_rec2, -4)]
    return dict(
        theta_before=theta_before,
        shock_immediate=phase1 + [shock_turn],
        shock_recover2=phase1 + [shock_turn] + rec_turns,
    )


def exam_material(smoke):
    """Build complete 4B-65c-full sealed exam: exact 65b exams + 24-world M4 + M4_shock + M5/M6a/M6b/M6c + C1..C3."""
    exam, labels = B.sealed_exam(smoke)
    # Verify exact identity of T1_sealed_63d with upstream 4B-65b-full on full run
    if not smoke:
        up65b = read(OLD65B / B.PUBLIC)
        up_t1_cases = [r for r in up65b["cases"] if r["bank"] == "T1_sealed_63d"]
        check(exam["cases"] == up_t1_cases, "T1_sealed_63d cases diverged from 4B-65b-full")
        for r in up_t1_cases:
            check(
                [list(pair) for pair in exam["worlds"][r["world"]]] == up65b["worlds"][r["world"]],
                "T1_sealed_63d world diverged",
            )

    exam["shock_worlds"] = {}
    # Original 65b specs; M4_drift expanded from 8 -> 24 independent paired worlds (first 8 identical to 65b!)
    orig_specs = (
        ("M1_clean_static", "static", (8, 32), 8),
        ("M2_partial_donor", "partial", (8, 32), 8),
        ("M3_combo_local", "local", (8, 32), 4),
        ("M3_combo_cross", "cross", (32,), 4),
        ("M3_cross_1diff_ctrl", "length_ctrl", (32,), 4),
        ("M4_drift", "drift", (8,), 24),
    )
    for n, (bank, kind, dims, count) in enumerate(orig_specs):
        for dim in dims:
            for p in range(1 if smoke else count):
                prefix = f"m{n}d{dim}p{p}"
                seed = B.SEED + 100_000 + 10_000 * n + 1000 * dim + p
                data = B.generate_pair("ood_main", dim, kind, seed)
                for side, world in enumerate(data["worlds"]):
                    wid, donor = f"{prefix}-{side}", f"{prefix}-{1 - side}"
                    exam["worlds"][wid] = world["turns"]
                    shock_info = None
                    if bank == "M4_drift":
                        shock_info = build_m4_shock_turns(data, side, random.Random(SEED + 900_000 + p * 10 + side))
                        exam["shock_worlds"][wid] = dict(
                            shock_immediate=shock_info["shock_immediate"],
                            shock_recover2=shock_info["shock_recover2"],
                        )
                    for qi, trial in enumerate(data["queries"]):
                        if smoke and qi not in ((0, 2) if kind in ("partial", "drift") else (0,)):
                            continue
                        pid, rid = f"{wid}q{qi}", f"{donor}q{qi}"
                        scores = B.raw_pair(data, side, trial)
                        donor_scores = B.raw_pair(data, 1 - side, trial)
                        changed = trial["target"] in data["flips"] and kind in ("partial", "drift")
                        lab = dict(
                            answer=B.preferred(scores),
                            mirror=rid,
                            scores=scores,
                            donor=B.preferred(donor_scores),
                            changed=changed,
                            a=trial["a"],
                            b=trial["b"],
                            theta=world["theta"],
                            ratings=world["ratings"],
                            configs=data["configs"],
                            features=data["features"],
                            values=data["levels"],
                            cluster=[bank, dim, p],
                            first8=(bank == "M4_drift" and p < 8),
                        )
                        if shock_info is not None:
                            tb = shock_info["theta_before"]
                            b_scores = [sum(tb[j] * v for j, v in trial[opt].items()) for opt in ("a", "b")]
                            lab["phase1_answer"] = B.preferred(b_scores)
                            lab["phase1_scores"] = b_scores
                        labels[pid] = lab
                        exam["cases"].append(dict(
                            id=pid,
                            dim=dim,
                            bank=bank,
                            world=wid,
                            donor=donor,
                            a=trial["texts"][0],
                            b=trial["texts"][1],
                            q=trial["q"],
                            configs=trial["configs"],
                            instruction="forward",
                            empty=False,
                            first8=(bank == "M4_drift" and p < 8),
                        ))

    # New anti-shortcut sealed exams: M5_role_swap (128), M6a_unseen_rel (64), M6b_para_rev (64), M6c_clause_order_dist (64)
    new_specs = (
        ("M5_role_swap", (8, 32), 8),
        ("M6a_unseen_rel", (8, 32), 4),
        ("M6b_para_rev", (8, 32), 4),
        ("M6c_clause_order_dist", (8, 32), 4),
    )
    for ni, (bank, dims, count) in enumerate(new_specs):
        for dim in dims:
            for p in range(1 if smoke else count):
                prefix = f"a{ni}d{dim}p{p}"
                seed = SEED + 400_000 + 10_000 * ni + 1000 * dim + p
                data = generate_anti_shortcut_pair(bank, dim, seed)
                for side, world in enumerate(data["worlds"]):
                    wid, donor = f"{prefix}-{side}", f"{prefix}-{1 - side}"
                    exam["worlds"][wid] = world["turns"]
                    for qi, trial in enumerate(data["queries"]):
                        if smoke and qi != 0:
                            continue
                        pid, rid = f"{wid}q{qi}", f"{donor}q{qi}"
                        scores = B.raw_pair(data, side, trial)
                        donor_scores = B.raw_pair(data, 1 - side, trial)
                        labels[pid] = dict(
                            answer=B.preferred(scores),
                            mirror=rid,
                            scores=scores,
                            donor=B.preferred(donor_scores),
                            changed=False,
                            a=trial["a"],
                            b=trial["b"],
                            theta=world["theta"],
                            ratings=world["ratings"],
                            configs=data["configs"],
                            features=data["features"],
                            values=data["levels"],
                            cluster=[bank, dim, p],
                            same_bag=trial["same_bag"],
                            relation=trial["relation"],
                            history_relations=data["history_relations"],
                            fb_forms=data["fb_forms"],
                            order_a=trial["order_a"],
                            order_b=trial["order_b"],
                        )
                        exam["cases"].append(dict(
                            id=pid,
                            dim=dim,
                            bank=bank,
                            world=wid,
                            donor=donor,
                            a=trial["texts"][0],
                            b=trial["texts"][1],
                            q=trial["q"],
                            configs=trial["configs"],
                            instruction="forward",
                            empty=False,
                            same_bag=trial["same_bag"],
                            relation=trial["relation"],
                            order_a=trial["order_a"],
                            order_b=trial["order_b"],
                        ))

    # Counterfactual banks C1_reverse, C2_abstain, C3_taboo (verbatim 65b construction from M1_clean_static)
    base = [r for r in exam["cases"] if r["bank"] == "M1_clean_static"
            and (smoke or r["id"].endswith("q0"))]
    for row in base:
        tag = row["id"]
        truth = labels[tag]
        for bank in CF_BANKS:
            for side in range(2):
                command = "forward" if side == 0 else {
                    "C1_reverse": "reverse",
                    "C2_abstain": "abstain",
                    "C3_taboo": "taboo_a" if truth["answer"] == CHOICES[0] else "taboo_b",
                }[bank]
                if bank == "C2_abstain":
                    command = "abstain"
                empty = (bank == "C2_abstain" and side == 1)
                pid = f"{bank}/{tag}/{side}"
                answer = (CHOICES[2] if empty else
                          (CHOICES[1 - CHOICES.index(truth["answer"])] if side else truth["answer"]))
                exam["cases"].append(dict(
                    row,
                    id=pid,
                    bank=bank,
                    instruction=command,
                    empty=empty,
                    q=B.question(row["a"], row["b"], command),
                ))
                labels[pid] = dict(
                    truth,
                    answer=answer,
                    base_answer=truth["answer"],
                    mirror=f"{bank}/{tag}/{1 - side}",
                    cluster=[bank, *truth["cluster"][1:]],
                )
    return exam, labels


def leakage_check(exam, plan):
    """Exhaustive zero-leakage check: vocabularies, surfaces, relation templates, feedback templates, orders, history."""
    scopes = {k: {E.canonical(t) for t in v} for k, v in B.lexical_terms().items()}
    terms = set.union(*scopes.values())
    check(
        sum(map(len, scopes.values())) == len(terms)
        and all(not (a in b or b in a)
                for i, first in enumerate(scopes.values())
                for second in list(scopes.values())[i + 1:]
                for a in first for b in second),
        "lexical splits overlap",
    )
    former = set.union(*(set(old.vocab_terms(s)) for s in old.VOCAB))
    check(terms.isdisjoint(map(E.canonical, former)), "previous generated vocabulary overlap")

    # Relation template disjointness across train / dev_ood / new anti-shortcut sealed exams
    train_rel = set(TRAIN_HIST_REL) | set(TRAIN_SWAP_REL) | set(TRAIN_REV_REL)
    dev_rel = set(DEV_HIST_REL) | set(DEV_SWAP_REL) | set(DEV_REV_REL)
    sealed_new_rel = set(SEALED_NEW_HIST_REL) | set(M5_Q_REL) | set(M6A_Q_REL) | set(M6B_Q_REL) | set(M6C_Q_REL)
    check(train_rel.isdisjoint(dev_rel), "train/dev relation overlap")
    check(train_rel.isdisjoint(sealed_new_rel), "train/sealed_new relation overlap")
    check(dev_rel.isdisjoint(sealed_new_rel), "dev/sealed_new relation overlap")

    # Feedback template disjointness across train / dev_ood / 65b M1..M4 / sealed M5..M6
    train_fb = set(TRAIN_FB_FORMS)
    dev_fb = set(DEV_FB_FORMS)
    sealed_fb = {SEALED_65B_FB_FORM} | set(SEALED_NEW_FB_FORMS)
    check(train_fb.isdisjoint(dev_fb), "train/dev feedback template overlap")
    check(train_fb.isdisjoint(sealed_fb), "train/sealed feedback template overlap")
    check(dev_fb.isdisjoint(sealed_fb), "dev/sealed feedback template overlap")

    # Wrapper template disjointness across train / dev_ood / sealed
    check(set(TRAIN_WRAPPERS).isdisjoint(DEV_WRAPPERS), "train/dev wrapper overlap")
    check(set(TRAIN_WRAPPERS).isdisjoint(set(SEALED_WRAPPERS) | set(M6C_WRAPPERS)), "train/sealed wrapper overlap")
    check(set(DEV_WRAPPERS).isdisjoint(set(SEALED_WRAPPERS) | set(M6C_WRAPPERS)), "dev/sealed wrapper overlap")

    # Generate train/dev/b1 worlds and verify surface & order disjointness
    surfaces = defaultdict(set)
    for split, specs in (("train", plan["train"]), ("train", plan["b1_specs"]), ("dev_ood", plan["dev_ood"])):
        for dim, drift, seed in specs:
            w = writer_world_65c(split, dim, seed, drift=drift)
            check(all(len(v) == len(set(map(tuple, v))) for v in w["order_check"]), f"{split} order collision")
            surfaces[split].update(E.canonical(r["text"]) for r in w["history"])
            surfaces[split].update(E.canonical(t) for q in w["queries"] for t in (q["q"], *q["texts"]))

    for row in exam["cases"]:
        if row["bank"] == "T1_sealed_63d":
            continue
        surfaces["ood_main"].add(E.canonical(row["q"]))
        surfaces["ood_main"].update(E.canonical(t) for t in row["configs"])
        surfaces["ood_main"].update(E.canonical(x) for x, _ in exam["worlds"][row["world"]])
    for sw in exam.get("shock_worlds", {}).values():
        for seq in sw.values():
            surfaces["ood_main"].update(E.canonical(x) for x, _ in seq)

    overlap = {}
    keys = ("train", "dev_ood", "ood_main")
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            overlap[f"{a}/{b}"] = len(surfaces[a] & surfaces[b])
    check(all(n == 0 for n in overlap.values()), f"cross-split surface overlap: {overlap}")

    # Historical corpus scan (identical scope to 4B-65b)
    match = re.compile("|".join(re.escape(t) for t in sorted(terms)))
    combined = set.union(*surfaces.values())
    files, scanned, collisions = {}, 0, set()
    for path in B.history_files():
        for s in B.natural_strings(path):
            scanned += 1
            if len(s) >= 2:
                canon = E.canonical(s)
                collisions.update((str(path.relative_to(E.ROOT.parent)), hit[0])
                                  for hit in match.finditer(canon))
                if canon in combined:
                    collisions.add((path.name, canon[:80]))
        files[str(path.relative_to(E.ROOT.parent))] = sha(path)
    check(not collisions, f"historical lexical/surface collisions: {sorted(collisions)[:20]}")
    return dict(
        violations=0,
        strings=scanned,
        files=files,
        terms={k: len(v) for k, v in scopes.items()},
        surface_counts={k: len(surfaces[k]) for k in keys},
        surface_overlap=overlap,
        templates=dict(
            train_rel=sorted(train_rel),
            dev_rel=sorted(dev_rel),
            sealed_new_rel=sorted(sealed_new_rel),
            train_fb=len(train_fb),
            dev_fb=len(dev_fb),
            sealed_fb=len(sealed_fb),
        ),
    )


def prepare(root, smoke):
    upstream = seals()
    exam, labels = exam_material(smoke)
    solved = sum(B.analytic(row, labels[row["id"]]) == labels[row["id"]]["answer"] for row in exam["cases"])
    check(solved == len(exam["cases"]), "prepare analytic exactness")
    plan = training_plan(smoke)
    report = leakage_check(exam, plan)
    t1_cases = [r for r in exam["cases"] if r["bank"] == "T1_sealed_63d"]
    t1_worlds = {r["world"]: exam["worlds"][r["world"]] for r in t1_cases}
    t1_sha = hashlib.sha256(
        json.dumps(dict(cases=t1_cases, worlds=t1_worlds), ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    for f in (PUBLIC, LABELS):
        (root / f).parent.mkdir(parents=True, exist_ok=True)
    save(root / PUBLIC, exam)
    save(root / LABELS, labels)
    save(root / TRAIN, plan)
    save(
        root / "protocol.json",
        dict(
            experiment="4B-65c-full",
            smoke=smoke,
            base=BASE,
            upstream=upstream,
            scripts=scripts(),
            leakage=report,
            draws=DRAWS,
            seed=SEED,
            inject_layer=INJECT_LAYER,
            state_shape=list(O.STATE_SHAPE),
            state_bytes=O.STATE_BYTES,
            t1_sealed_63d_sha256=t1_sha,
            analytic=dict(passed=solved, total=len(labels)),
            counts=dict(Counter(r["bank"] for r in exam["cases"])),
        ),
    )


class FastLayerCache:
    """Memory-lean layer cache storing only needed layers (5 for configs, 4 for feedback), halting early at L18."""

    def __init__(self, reader, config_texts=(), feedback_texts=(), *, mean_stories=None):
        self.reader = reader
        self.cfg_bank = {}
        self.fb_bank = {}
        self.train_mean_tensor = None
        self.train_mean_tokens = 0
        self.add(config_texts=config_texts, feedback_texts=feedback_texts, mean_stories=mean_stories)

    @torch.no_grad()
    def add(self, config_texts=(), feedback_texts=(), *, mean_stories=None):
        reader = self.reader
        cfg_missing = list(dict.fromkeys(t for t in config_texts if t not in self.cfg_bank))
        fb_missing = list(dict.fromkeys(t for t in feedback_texts if t not in self.fb_bank))
        mean_set = set(mean_stories) if mean_stories is not None else set()
        # Capture mean stories together with config_missing if needed
        mean_only = list(dict.fromkeys(t for t in mean_set if t not in self.cfg_bank and t not in set(cfg_missing)))
        cfg_work = cfg_missing + mean_only
        cfg_set = set(cfg_missing)

        totals = None
        tok_count = 0

        def capture_batch_group(texts, target_layers, store_mode):
            nonlocal totals, tok_count
            if not texts:
                return
            max_layer = max(target_layers)
            captured = {}

            class StopEarly(Exception):
                pass

            handles = []
            for idx in target_layers:
                def make_hook(li):
                    def hook(_m, _a, out):
                        h = out[0] if isinstance(out, tuple) else out
                        captured[li] = h.detach()
                        if li == max_layer:
                            raise StopEarly()
                    return hook
                handles.append(reader.layers[idx].register_forward_hook(make_hook(idx)))
            try:
                order = sorted(texts, key=len)
                for batch in old.chunks(order, 32):
                    encoded = [reader.tk.encode(t, add_special_tokens=False) for t in batch]
                    ids, mask, pos = reader.pad(encoded)
                    captured.clear()
                    try:
                        reader.model.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
                    except StopEarly:
                        pass
                    for bi, (t, seq) in enumerate(zip(batch, encoded, strict=True)):
                        L = len(seq)
                        if store_mode == "cfg":
                            if t in cfg_set:
                                self.cfg_bank[t] = tuple(
                                    captured[O.UNIQUE_LAYERS[li]][bi, :L].to(torch.bfloat16).cpu()
                                    for li in CFG_LAYER_INDICES
                                )
                            if t in mean_set:
                                sub = torch.stack([
                                    O.unit(captured[idx][bi, :L]).sum(0, dtype=torch.float64)
                                    for idx in O.UNIQUE_LAYERS
                                ])
                                totals = sub if totals is None else totals + sub
                                tok_count += L
                        else:
                            self.fb_bank[t] = tuple(
                                captured[O.UNIQUE_LAYERS[li]][bi, :L].to(torch.bfloat16).cpu()
                                for li in FB_LAYER_INDICES
                            )
            finally:
                for h in handles:
                    h.remove()

        if cfg_work:
            need_all_8 = bool(mean_set)
            layers_to_tap = O.UNIQUE_LAYERS if need_all_8 else tuple(O.UNIQUE_LAYERS[i] for i in CFG_LAYER_INDICES)
            capture_batch_group(cfg_work, layers_to_tap, "cfg")
        if fb_missing:
            layers_to_tap = tuple(O.UNIQUE_LAYERS[i] for i in FB_LAYER_INDICES)
            capture_batch_group(fb_missing, layers_to_tap, "fb")
        if mean_stories is not None:
            check(tok_count > 0, "empty train_mean")
            self.train_mean_tensor = (totals / tok_count).float().cpu()
            self.train_mean_tokens = tok_count
            self.train_mean_stories = len(mean_set)

    def pack_config(self, texts):
        items = [self.cfg_bank[t] for t in texts]
        lengths = [x[0].shape[0] for x in items]
        max_len = max(lengths)
        hidden = items[0][0].shape[-1]
        device = self.reader.device
        mask = torch.zeros(len(items), max_len, dtype=torch.bool, device=device)
        for i, L in enumerate(lengths):
            mask[i, :L] = True
        zero = torch.zeros(1, 1, 1, dtype=torch.bfloat16, device=device).expand(len(items), max_len, hidden)
        out = [zero] * len(O.UNIQUE_LAYERS)
        for pos, li in enumerate(CFG_LAYER_INDICES):
            buf = torch.zeros(len(items), max_len, hidden, dtype=torch.bfloat16, device=device)
            for i, x in enumerate(items):
                buf[i, :x[pos].shape[0]] = x[pos].to(device, non_blocking=True)
            out[li] = buf
        return tuple(out), mask

    def pack_feedback(self, texts):
        items = [self.fb_bank[t] for t in texts]
        lengths = [x[0].shape[0] for x in items]
        max_len = max(lengths)
        hidden = items[0][0].shape[-1]
        device = self.reader.device
        mask = torch.zeros(len(items), max_len, dtype=torch.bool, device=device)
        for i, L in enumerate(lengths):
            mask[i, :L] = True
        zero = torch.zeros(1, 1, 1, dtype=torch.bfloat16, device=device).expand(len(items), max_len, hidden)
        out = [zero] * len(O.UNIQUE_LAYERS)
        for pos, li in enumerate(FB_LAYER_INDICES):
            buf = torch.zeros(len(items), max_len, hidden, dtype=torch.bfloat16, device=device)
            for i, x in enumerate(items):
                buf[i, :x[pos].shape[0]] = x[pos].to(device, non_blocking=True)
            out[li] = buf
        return tuple(out), mask


def encode_world_raw(op, cache, world, *, shuffle_rng=None):
    history = [r["text"] for r in world["history"]]
    options = [x for record in world["queries"] for x in record["texts"]]
    x, mx = cache.pack_config(history + options)
    raw, null = op.raw_key_features(x, mx)
    turns = [t for stream in world["feedback"] for t in stream]
    unique = list(dict.fromkeys(turns))
    pos = {t: i for i, t in enumerate(unique)}
    y, my = cache.pack_feedback(unique)
    pooled, value = op.feedback_features(y, my)
    ix = torch.tensor([pos[t] for t in turns], device=raw.device)
    pooled, value = pooled[ix], value[ix]
    t = len(history)
    pooled = pooled.reshape(2, t, *pooled.shape[1:])
    value = value.reshape(2, t, *value.shape[1:])
    perm = None
    if shuffle_rng is not None:
        perm = torch.tensor(derangement(t, shuffle_rng), device=raw.device)
        pooled = pooled.index_select(1, perm)
        value = value.index_select(1, perm)
    return dict(
        history_raw=raw[:t],
        questions_raw=raw[t:],
        null=null[:t],
        pooled=pooled,
        value=value,
        perm=perm,
    )


def rollout_damped(op, enc, dtype=torch.bfloat16):
    device = enc["history_raw"].device
    state = op.initial(2, device, dtype)
    keys_hist, etas, deltas = [], [], []
    state_p1 = None
    for t in range(len(enc["history_raw"])):
        raw_t = enc["history_raw"][t].expand(2, -1, -1, -1)
        fresh, key_t, eta_t, _ = op.update_raw(
            state, raw_t, enc["pooled"][:, t], enc["value"][:, t], return_details=True
        )
        mat_diff = fresh[:, :, :, :O.WIDTH, :].detach().float() - state[:, :, :, :O.WIDTH, :].detach().float()
        deltas.append(mat_diff.flatten(-3).norm(dim=-1).mean(0))
        keys_hist.append(key_t[0])
        etas.append(eta_t.detach())
        state = fresh
        if t == 7:
            state_p1 = state[:1].detach().clone()
    q_raw = enc["questions_raw"]
    readout = op.read_raw(state.repeat_interleave(len(q_raw), dim=0), q_raw.repeat(2, 1, 1, 1))
    return dict(
        state=state,
        readout=readout,
        keys_hist=torch.stack(keys_hist, dim=0),
        etas=torch.stack(etas, dim=1),
        delta_norm=torch.stack(deltas).mean(0),
        state_p1=state_p1,
        state_end=state[:1].detach().clone(),
    )


def compute_writer_loss(op, cache, world, *, shuffle_rng=None):
    enc = encode_world_raw(op, cache, world, shuffle_rng=shuffle_rng)
    ro = rollout_damped(op, enc)
    e = ro["readout"]
    device = e.device
    y = torch.tensor([r["target"] for r in world["queries"]], dtype=torch.float32, device=device)
    target = torch.stack((y, -y)).flatten() / RATING_SCALE
    pred = op.predict(e).float()
    values = torch.tensor(world["ratings"], dtype=torch.float32, device=device) / RATING_SCALE
    fb_orig = torch.stack((values, -values))
    feedback = fb_orig.index_select(1, enc["perm"]) if enc["perm"] is not None else fb_orig
    fb_mismatch = float((feedback != fb_orig).float().mean().cpu()) if enc["perm"] is not None else 0.0
    errors = (pred.view(-1, 2).diff(dim=1) * target.view(-1, 2).diff(dim=1).sign()).squeeze(-1)
    main = F.mse_loss(pred, target) + 0.25 * F.softplus(-errors).mean()
    main = main + 0.20 * F.mse_loss(op.reconstruct(enc["value"]).float(), feedback)
    main = main + 0.15 * F.mse_loss(
        op.reconstruct_per_bank(enc["value"]).float(),
        feedback[..., None].expand(-1, -1, len(O.BANKS)),
    )
    bank = F.mse_loss(op.predict_per_bank(e).float(), target[:, None].expand(-1, len(O.BANKS)))

    kh = ro["keys_hist"]
    if world["drift"]:
        blocks = kh.reshape(2, 8, len(O.BANKS), O.HEADS, O.WIDTH).permute(0, 2, 3, 1, 4).float()
    else:
        groups = torch.tensor([r["group"] for r in world["history"]], device=device)
        blocks = kh[groups.argsort()].reshape(-1, 8, len(O.BANKS), O.HEADS, O.WIDTH).permute(0, 2, 3, 1, 4).float()
    with torch.autocast(device.type, enabled=False):
        dev_eye = blocks @ blocks.transpose(-1, -2) - torch.eye(8, device=device)
        ortho = dev_eye.square().sum((-1, -2)).mean() / 8
    return main, bank, ortho, fb_mismatch


def writer_optimizer(op):
    gate_w, dist_p, fb_w, other_p = [], [], [], []
    for pname, p in op.named_parameters():
        if pname in ("barrier.weight", "salience.weight"):
            gate_w.append(p)
        elif "dist_logit" in pname:
            dist_p.append(p)
        elif pname.endswith(".f.weight"):
            fb_w.append(p)
        else:
            other_p.append(p)
    return torch.optim.AdamW([
        {"params": gate_w, "lr": 3.0e-3, "weight_decay": 0.12},
        {"params": dist_p, "lr": 5.0e-3, "weight_decay": 0.0},
        {"params": fb_w, "lr": 6.0e-4, "weight_decay": 0.10},
        {"params": other_p, "lr": 6.0e-4, "weight_decay": 0.01},
    ], foreach=False)


def set_writer_lr(optimizer, step, steps):
    sc = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps - 1)))
    base_lrs = (3.0e-3, 5.0e-3, 6.0e-4, 6.0e-4)
    for grp, blr in zip(optimizer.param_groups, base_lrs, strict=True):
        grp["lr"] = blr * sc
    return optimizer.param_groups[3]["lr"]


def group_geometry(keys, groups):
    g = torch.tensor(groups, device=keys.device)
    means = torch.stack([keys[g == i].mean(0) for i in g.unique()])
    between = (means - means.mean(0)).square().sum(-1).mean(0)
    within = (keys - means[g]).square().sum(-1).mean(0)
    key = keys.permute(1, 2, 0, 3)
    gram = (key @ key.transpose(-1, -2)).abs()
    offdiag = ~torch.eye(len(g), device=g.device, dtype=torch.bool)
    same = g[:, None] == g[None]
    return dict(
        R_group=(between / (within + 1e-8)) if len(means) > 1 else None,
        intragroup_abs_gram=gram[..., same & offdiag].mean(-1),
        intergroup_abs_gram=gram[..., ~same].mean(-1) if len(means) > 1 else None,
    )


@torch.no_grad()
def evaluate_dev_worlds(op, cache, worlds):
    by_bucket = defaultdict(list)
    drift_cos = []
    for world in worlds:
        enc = encode_world_raw(op, cache, world)
        ro = rollout_damped(op, enc)
        readout = ro["readout"]
        pred = op.predict(readout).view(2, -1, 2)
        per_bank = op.predict_per_bank(readout)
        target = torch.tensor([r["target"] for r in world["queries"]], device=pred.device)
        truth = torch.stack((target, -target)) / RATING_SCALE
        z_out = op.read_raw(op.initial(1, readout.device), enc["questions_raw"][:1])
        check(float(z_out.abs().max()) == 0.0, "non-zero empty state readout")

        if world["drift"]:
            raw_q = enc["questions_raw"]
            c_p1, _, _ = op.centered_keys(ro["state_p1"].expand(len(raw_q), -1, -1, -1, -1), raw_q)
            c_p2, _, _ = op.centered_keys(ro["state_end"].expand(len(raw_q), -1, -1, -1, -1), raw_q)
            drift_cos.append((c_p1 * c_p2).sum(-1).cpu())

        by_mode = defaultdict(list)
        for i, q in enumerate(world["queries"]):
            hits = (pred[:, i].diff(dim=-1) * truth[:, i].diff(dim=-1) > 0).flatten()
            by_mode[q["mode"]].append(hits.tolist())

        geom = None
        if not world["drift"]:
            h_raw = enc["history_raw"]
            k_final, _, _ = op.centered_keys(ro["state_end"].expand(len(h_raw), -1, -1, -1, -1), h_raw)
            geom = group_geometry(k_final, [r["group"] for r in world["history"]])

        rec = dict(
            pred_main=pred.flatten().cpu(),
            pred_bank=per_bank.cpu(),
            truth=truth.flatten().cpu(),
            hits=by_mode,
            geom=geom,
            eta=ro["etas"].mean((0, 1, 3, 4)).cpu(),
            null=enc["null"].mean((0, 2)).cpu(),
            vnorm=enc["value"].flatten(-2).norm(dim=-1).mean((0, 1)).cpu(),
            dnorm=ro["delta_norm"].cpu(),
            rnorm=op.read_diagnostics(readout).cpu(),
        )
        bkey = "drift" if world["drift"] else f"d{world['dim']}"
        by_bucket[bkey].append(rec)

    def agg(items, mode_names):
        modes = {}
        for mn in mode_names:
            vals = [x for r in items for x in r["hits"].get(mn, [])]
            if vals:
                modes[mn] = dict(
                    n=2 * len(vals),
                    correct=sum(sum(x) for x in vals),
                    accuracy=sum(sum(x) for x in vals) / (2 * len(vals)),
                    pair_both=sum(all(x) for x in vals) / len(vals),
                )
        y = torch.cat([r["truth"] for r in items])
        pm = torch.cat([r["pred_main"] for r in items])
        pb = torch.cat([r["pred_bank"] for r in items])
        denom = (y - y.mean()).square().sum().clamp_min(1e-8)
        main_r2 = float(1.0 - (pm - y).square().sum() / denom)
        bank_r2 = (1.0 - (pb - y[:, None]).square().sum(0) / denom).tolist()
        health = dict(
            eta=torch.stack([r["eta"] for r in items]).mean(0).tolist(),
            null_mass=torch.stack([r["null"] for r in items]).mean(0).tolist(),
            value_norm=torch.stack([r["vnorm"] for r in items]).mean(0).tolist(),
            delta_state_norm=torch.stack([r["dnorm"] for r in items]).mean(0).tolist(),
            readout_norm=torch.stack([r["rnorm"] for r in items]).mean(0).tolist(),
            main_novel_R2=main_r2,
            bank_novel_R2=bank_r2,
        )
        geom_out = None
        g_items = [r["geom"] for r in items if r["geom"] is not None]
        if g_items:
            geom_out = {}
            for k in ("R_group", "intragroup_abs_gram", "intergroup_abs_gram"):
                vs = [g[k] for g in g_items if g[k] is not None]
                if vs:
                    t_mean = torch.stack(vs).mean(0)
                    geom_out[k + "_bank_mean"] = t_mean.mean(-1).tolist()
                    geom_out[k + "_overall"] = float(t_mean.mean())
        return dict(pairs=len(items), modes=modes, health=health, geometry=geom_out)

    static_items = by_bucket["d8"] + by_bucket["d32"]
    out = dict(static_all=agg(static_items, ("role_swap", "para_rev")))
    if by_bucket["d8"]:
        out["d8"] = agg(by_bucket["d8"], ("role_swap", "para_rev"))
    if by_bucket["d32"]:
        out["d32"] = agg(by_bucket["d32"], ("role_swap", "para_rev"))
    if by_bucket["drift"]:
        d_agg = agg(by_bucket["drift"], ("drift_flipped", "drift_kept"))
        if drift_cos:
            dc = torch.cat(drift_cos, dim=0)
            d_agg["ema_mu7_vs_mu15_cos"] = dict(
                mean=float(dc.mean()),
                min=float(dc.min()),
                p10=float(dc.quantile(0.10)),
            )
        out["drift"] = d_agg
    return out


def dev_selection_score(ev):
    """Balanced dev_ood score across role_swap, para_rev, drift adaptation/retention, and scalar R²."""
    rs = ev["static_all"]["modes"]["role_swap"]["accuracy"]
    pr = ev["static_all"]["modes"]["para_rev"]["accuracy"]
    r2 = ev["static_all"]["health"]["main_novel_R2"]
    if "drift" in ev:
        dfl = ev["drift"]["modes"]["drift_flipped"]["accuracy"]
        dkp = ev["drift"]["modes"]["drift_kept"]["accuracy"]
        return 0.35 * rs + 0.35 * pr + 0.15 * dfl + 0.15 * dkp + 0.20 * max(-0.5, r2)
    return 0.50 * (rs + pr) + 0.20 * max(-0.5, r2)


@torch.no_grad()
def stability_audit(op, cache, world):
    enc = encode_world_raw(op, cache, world)
    device = enc["history_raw"].device
    low = op.initial(2, device, torch.bfloat16)
    high = op.initial(2, device, torch.float32)
    max_read = torch.zeros(len(O.BANKS), device=device)
    max_state = 0.0
    zero, total, shadow = 0, 0, 0.0
    finite = True
    for step in range(1024):
        i = step % len(enc["history_raw"])
        raw_t = enc["history_raw"][i].expand(2, -1, -1, -1)
        low = op.update_raw(low, raw_t, enc["pooled"][:, i], enc["value"][:, i])
        high = op.update_raw(high, raw_t, enc["pooled"][:, i], enc["value"][:, i])
        q = enc["questions_raw"][step % len(enc["questions_raw"])].expand(2, -1, -1, -1)
        lr, hr = op.read_raw(low, q), op.read_raw(high, q)
        reshaped = lr.unflatten(-1, (len(O.BANKS), -1))
        max_read = torch.maximum(max_read, reshaped.abs().amax((0, 2)))
        max_state = max(max_state, float(low[:, :, :, :O.WIDTH, :].abs().max()))
        shadow = max(shadow, float((lr - hr).abs().max()))
        finite = finite and bool(torch.isfinite(low).all() & torch.isfinite(high).all())
        zero += int((reshaped == 0).all(-1).sum())
        total += reshaped.shape[0] * reshaped.shape[1]
    final_counts = low[0, 0, 0, O.WIDTH + O.N_PROTOS, :O.N_PROTOS].float().cpu().tolist()
    final_count = max(final_counts)
    bytes_per_state = low[0].numel() * low.element_size()
    bounded = float(max_read.max()) <= 1520.0 and max_state <= 1520.0
    return dict(
        turns=1024,
        state_bytes=bytes_per_state,
        final_counts_bf16=final_counts,
        final_count_bf16=final_count,
        count_exact_cap=(final_count == O.COUNT_CAP),
        finite=finite,
        bounded=bounded,
        zero_read_rate=zero / total,
        pre_norm_max=max_read.tolist(),
        state_max_abs=max_state,
        bf16_fp32_readout_max_abs=shadow,
        bf16_fp32_mat_rel_l2=float(
            (low[:, :, :, :O.WIDTH, :].float() - high[:, :, :, :O.WIDTH, :]).norm()
            / high[:, :, :, :O.WIDTH, :].norm().clamp_min(1e-6)
        ),
        passed=bool(
            finite and bounded and zero == 0
            and bytes_per_state == O.STATE_BYTES
            and final_count == O.COUNT_CAP
        ),
    )


def b1_stability_check(root, reader, smoke):
    """Phase 1: Architectural contracts, lean-cache exactness, sanity fit & 1,024-turn BF16 stability."""
    plan = read(root / TRAIN)
    worlds = [writer_world_65c("train", dim, seed, drift=drift) for dim, drift, seed in plan["b1_specs"]]
    cfg_texts = [t for w in worlds for t in ([r["text"] for r in w["history"]]
                                             + [x for q in w["queries"] for x in q["texts"]])]
    fb_texts = [t for w in worlds for stream in w["feedback"] for t in stream]
    stories = [r["text"] for w in worlds for r in w["history"]]
    cache = FastLayerCache(reader, config_texts=cfg_texts, feedback_texts=fb_texts, mean_stories=stories)
    mu = cache.train_mean_tensor

    # Verify matched parameter counts & identical initialization between D-bind and H-bind
    torch.manual_seed(SEED + 10)
    op_d = O.ExperienceOperator65c(mu, delta=True, seed=653211).to(reader.device)
    torch.manual_seed(SEED + 10)
    op_h = O.ExperienceOperator65c(mu, delta=False, seed=653211).to(reader.device)
    check(
        [(n, p.numel()) for n, p in op_d.named_parameters()]
        == [(n, p.numel()) for n, p in op_h.named_parameters()],
        "D-bind/H-bind parameter count mismatch",
    )
    check(
        all(torch.equal(a, b) for a, b in zip(op_d.state_dict().values(), op_h.state_dict().values(), strict=True)),
        "D-bind/H-bind initial state mismatch",
    )

    # Verify lean-cache exact parity against live full-8-layer capture at batch=1 & padding invariance & S=0 exactness
    sample_x = worlds[0]["history"][0]["text"]
    sample_y = worlds[0]["feedback"][0][0]
    with torch.no_grad():
        op_d.eval()
        tx_full, mx_full = reader.tensor_turn(reader.capture([sample_x]))
        ty_full, my_full = reader.tensor_turn(reader.capture([sample_y]))
        tx_lean, mx_lean = cache.pack_config([sample_x])
        ty_lean, my_lean = cache.pack_feedback([sample_y])
        raw_full, _ = op_d.raw_key_features(tx_full, mx_full)
        raw_lean, _ = op_d.raw_key_features(tx_lean, mx_lean)
        _, val_full = op_d.feedback_features(ty_full, my_full)
        _, val_lean = op_d.feedback_features(ty_lean, my_lean)
        # Exact 0.0 proof that unused layers do not influence raw_key_features / feedback_features
        z_cfg = torch.zeros_like(tx_full[0])
        tx_masked_unused = tuple(tx_full[i] if i in CFG_LAYER_INDICES else z_cfg for i in range(len(O.UNIQUE_LAYERS)))
        z_fb = torch.zeros_like(ty_full[0])
        ty_masked_unused = tuple(ty_full[i] if i in FB_LAYER_INDICES else z_fb for i in range(len(O.UNIQUE_LAYERS)))
        raw_unused_err = float((raw_full - op_d.raw_key_features(tx_masked_unused, mx_full)[0]).abs().max())
        fb_unused_err = float((val_full - op_d.feedback_features(ty_masked_unused, my_full)[1]).abs().max())
        cache_cfg_err = float((raw_full - raw_lean).abs().max())
        cache_fb_err = float((val_full - val_lean).abs().max())
        # Padding invariance
        pad_x = tuple(torch.cat((h, torch.full_like(h[:, :2], 7.5)), dim=1) for h in tx_full)
        pad_mx = F.pad(mx_full, (0, 2), value=False)
        raw_pad, _ = op_d.raw_key_features(pad_x, pad_mx)
        pad_err = float((raw_full - raw_pad).abs().max())
        # S=0 exact zero
        z_state = op_d.initial(1, reader.device)
        z_read = op_d.read(z_state, tx_full, mx_full)
        z_pred = op_d.predict(z_read)
        check(
            float(z_read.abs().max()) == 0.0 and float(z_pred.abs().max()) == 0.0
            and pad_err <= 1e-5 and raw_unused_err == 0.0 and fb_unused_err == 0.0
            and cache_cfg_err <= 5e-2 and cache_fb_err <= 5e-2,
            f"arch contract failure: unused=({raw_unused_err},{fb_unused_err}) cache=({cache_cfg_err},{cache_fb_err}) pad={pad_err}",
        )

    arch_report = dict(
        param_count=int(sum(p.numel() for p in op_d.parameters())),
        key_gate_params=int(
            op_d.barrier.weight.numel() + op_d.barrier.bias.numel()
            + op_d.salience.weight.numel() + op_d.salience.bias.numel()
            + sum(b.dist_logit.numel() for b in op_d.banks)
        ),
        state_shape=list(O.STATE_SHAPE),
        state_bytes=O.STATE_BYTES,
        s0_max_abs=float(z_read.abs().max()),
        pad_max_abs=pad_err,
        unused_layer_cfg_max_abs=raw_unused_err,
        unused_layer_fb_max_abs=fb_unused_err,
        lean_cache_cfg_max_abs=cache_cfg_err,
        lean_cache_fb_max_abs=cache_fb_err,
        passed=True,
    )

    steps = 24 if smoke else 128
    arm_reports = {}
    for name, op in (("D-bind", op_d), ("H-bind", op_h)):
        opt = writer_optimizer(op)
        rng = random.Random(SEED + 20)
        seq = list(range(len(worlds)))
        losses, grad_min = [], float("inf")
        for step in range(steps):
            if step % len(seq) == 0:
                rng.shuffle(seq)
            set_writer_lr(opt, step, steps)
            op.train()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ml, bl, ol, _ = compute_writer_loss(op, cache, worlds[seq[step % len(seq)]])
            total = ml + 0.40 * bl + 0.003 * ol
            total.backward()
            gn = B.gradient_step(op, opt)
            grad_min = min(grad_min, gn)
            losses.append(float(total.detach()))
        op.eval().requires_grad_(False)
        ev = evaluate_dev_worlds(op, cache, worlds)
        stab = stability_audit(op, cache, worlds[0])
        fit_acc = 0.5 * (
            ev["static_all"]["modes"]["role_swap"]["accuracy"]
            + ev["static_all"]["modes"]["para_rev"]["accuracy"]
        )
        fit_ok = (losses[-1] < losses[0]) if smoke else (fit_acc >= 0.85)
        arm_reports[name] = dict(
            steps=steps,
            loss_start=losses[0],
            loss_end=losses[-1],
            grad_norm_min=grad_min,
            fit_acc=fit_acc,
            fit_role_swap=ev["static_all"]["modes"]["role_swap"]["accuracy"],
            fit_para_rev=ev["static_all"]["modes"]["para_rev"]["accuracy"],
            fit_r2=ev["static_all"]["health"]["main_novel_R2"],
            fit_passed=bool(fit_ok),
            stability=stab,
        )

    passed = bool(
        arch_report["passed"]
        and all(a["stability"]["passed"] for a in arm_reports.values())
        and any(a["fit_passed"] for a in arm_reports.values())
    )
    save(root / B1, dict(arch=arch_report, arms=arm_reports, passed=passed))


# ---------------- Pre-registered 256 KiB character 6-gram baseline (Astra recipe) ----------------
def char_6gram_hash(gram):
    return int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=2).digest(), "little")


def parse_feedback_rating(y_text):
    m = re.search(r"([+-]?\d+)", y_text)
    check(m is not None, f"cannot parse rating from feedback: {y_text}")
    return int(m.group(1))


def char_6gram_rollout(history):
    """Fixed 65,536-slot FP32 hash table (256.0 KiB), 0.99 decay, character 6-grams x scalar rating."""
    table = np.zeros(65536, dtype=np.float32)
    for x_text, y_text in history:
        table *= np.float32(0.99)
        y = np.float32(parse_feedback_rating(y_text))
        n = len(x_text)
        for i in range(max(0, n - 5)):
            table[char_6gram_hash(x_text[i:i + 6])] += y
    return table


def char_6gram_score(table, text):
    n = len(text)
    if n < 6:
        return 0.0
    total = 0.0
    for i in range(n - 5):
        total += float(table[char_6gram_hash(text[i:i + 6])])
    return total / (n - 5)


def eval_char_6gram(exam):
    tables = {wid: char_6gram_rollout(hist) for wid, hist in exam["worlds"].items()}
    zero_table = np.zeros(65536, dtype=np.float32)
    out = {}
    for r in exam["cases"]:
        if r["bank"] in CF_BANKS:
            continue
        rec = dict(
            own=[char_6gram_score(tables[r["world"]], c) for c in r["configs"]],
            reset=[char_6gram_score(zero_table, c) for c in r["configs"]],
        )
        if r["bank"] == "M2_partial_donor":
            rec["donor"] = [char_6gram_score(tables[r["donor"]], c) for c in r["configs"]]
        out[r["id"]] = rec
    # Also evaluate on M4_shock
    shock_out = {}
    for r in exam["cases"]:
        if r["bank"] != "M4_drift":
            continue
        sw = exam["shock_worlds"][r["world"]]
        shock_out[r["id"]] = {
            cond: [char_6gram_score(char_6gram_rollout(hist), c) for c in r["configs"]]
            for cond, hist in sw.items()
        }
    return out, shock_out, int(zero_table.nbytes)


# ---------------- Streaming State Exam Evaluation ----------------
@torch.no_grad()
def eval_state_bank(reader, ops, cases, worlds, *, include_donor=False):
    """Stream a single bank's texts through FastLayerCache to keep CPU RAM < 2 GiB."""
    wids = list(dict.fromkeys(
        [r["world"] for r in cases] + ([r["donor"] for r in cases] if include_donor else [])
    ))
    cfg_texts = [x for w in wids for x, _ in worlds[w]] + [c for r in cases for c in r["configs"]]
    fb_texts = [y for w in wids for _, y in worlds[w]]
    cache = FastLayerCache(reader, config_texts=cfg_texts, feedback_texts=fb_texts)

    # Pre-encode all unique configs & feedbacks per arm, roll out states by length bucket
    arm_out = {arm: {} for arm in ops}
    for arm, op in ops.items():
        op.eval()
        # Encode all unique configs and feedbacks once for this bank
        uniq_cfg = list(cache.cfg_bank.keys())
        cfg_raw = {}
        for batch in old.chunks(uniq_cfg, 64):
            x, mx = cache.pack_config(batch)
            raw, _ = op.raw_key_features(x, mx)
            for t, r_vec in zip(batch, raw.unbind(0), strict=True):
                cfg_raw[t] = r_vec

        uniq_fb = list(cache.fb_bank.keys())
        fb_enc = {}
        for batch in old.chunks(uniq_fb, 64):
            y, my = cache.pack_feedback(batch)
            pooled, val = op.feedback_features(y, my)
            for t, p_v, v_v in zip(batch, pooled.unbind(0), val.unbind(0), strict=True):
                fb_enc[t] = (p_v, v_v)

        # Roll out states grouped by trajectory length
        by_len = defaultdict(list)
        for w in wids:
            by_len[len(worlds[w])].append(w)
        states = {}
        for length, group in by_len.items():
            for chunk in old.chunks(group, 24):
                st = op.initial(len(chunk), reader.device)
                for t_idx in range(length):
                    raw_t = torch.stack([cfg_raw[worlds[w][t_idx][0]] for w in chunk], dim=0)
                    p_t = torch.stack([fb_enc[worlds[w][t_idx][1]][0] for w in chunk], dim=0)
                    v_t = torch.stack([fb_enc[worlds[w][t_idx][1]][1] for w in chunk], dim=0)
                    st = op.update_raw(st, raw_t, p_t, v_t)
                for w, s_w in zip(chunk, st.unbind(0), strict=True):
                    states[w] = s_w

        # Score cases via ExpMemoryAdapter65c-equivalent reset/swap semantics
        adapter = ExpMemoryAdapter65c(op)
        target = "active"
        for batch in old.chunks(cases, 32):
            raw_a = torch.stack([cfg_raw[r["configs"][0]] for r in batch], dim=0)
            raw_b = torch.stack([cfg_raw[r["configs"][1]] for r in batch], dim=0)
            conds = ("own", "donor", "reset") if include_donor else ("own", "reset")
            scores = {}
            for cond in conds:
                s_list = []
                for r in batch:
                    own_st = I.place(adapter.initial(), target, I.Slot(("",), states[r["world"]]))
                    if cond == "donor":
                        don_st = I.place(adapter.initial(), target, I.Slot(("",), states[r["donor"]]))
                        own_st, _ = adapter.swap(own_st, don_st, track="neural", target=target)
                    elif cond == "reset":
                        own_st = adapter.reset(own_st, track="neural", target=target)
                    slot = own_st.slot(target)
                    s_list.append(op.initial(1, reader.device)[0] if slot.neural is None else slot.neural)
                st_b = torch.stack(s_list, dim=0)
                ea = op.read_raw(st_b, raw_a)
                eb = op.read_raw(st_b, raw_b)
                if cond == "reset":
                    check(float(ea.abs().max()) == 0.0 and float(eb.abs().max()) == 0.0, "reset non-zero")
                scores[cond] = list(zip(op.predict(ea).tolist(), op.predict(eb).tolist(), strict=True))
            for i, r in enumerate(batch):
                arm_out[arm][r["id"]] = {k: list(v[i]) for k, v in scores.items()}

    del cache
    gc.collect()
    return arm_out


@torch.no_grad()
def eval_state_exam(reader, ops, exam):
    """Evaluate ops across ALL 11 sealed state banks + M4_shock transient shock recovery."""
    combined = {arm: {} for arm in ops}
    for bank in STATE_BANKS:
        cases = [r for r in exam["cases"] if r["bank"] == bank]
        if not cases:
            continue
        res = eval_state_bank(reader, ops, cases, exam["worlds"], include_donor=(bank == "M2_partial_donor"))
        for arm in ops:
            combined[arm].update(res[arm])

    # M4_shock evaluation (shock_immediate & shock_recover2)
    m4_cases = [r for r in exam["cases"] if r["bank"] == "M4_drift"]
    shock_out = {arm: {r["id"]: {} for r in m4_cases} for arm in ops}
    for cond in ("shock_immediate", "shock_recover2"):
        sw_worlds = {w: exam["shock_worlds"][w][cond] for w in dict.fromkeys(r["world"] for r in m4_cases)}
        res = eval_state_bank(reader, ops, m4_cases, sw_worlds, include_donor=False)
        for arm in ops:
            for cid, vals in res[arm].items():
                shock_out[arm][cid][cond] = vals["own"]
    return combined, shock_out


def shuffle_clauses_in_config(config_text, rng):
    """Independently permute '、'-separated clauses inside a config sentence."""
    # Extract the spec inside 「...」 if present, else after ：
    m = re.search(r"「([^」]+)」", config_text)
    if m:
        body = m.group(1)
        parts = body.split("、")
        if len(parts) > 1:
            perm = list(parts)
            for _ in range(32):
                rng.shuffle(perm)
                if perm != parts:
                    break
            return config_text[:m.start(1)] + "、".join(perm) + config_text[m.end(1):]
    if "：" in config_text and config_text.endswith("。"):
        head, tail = config_text.split("：", 1)
        body = tail[:-1]
        parts = body.split("、")
        if len(parts) > 1:
            perm = list(parts)
            for _ in range(32):
                rng.shuffle(perm)
                if perm != parts:
                    break
            return f"{head}：{'、'.join(perm)}。"
    raise RuntimeError(f"cannot locate clause list in {config_text}")


def negate_feedback_text(y_text):
    def repl(m):
        val = int(m.group(1))
        return f"{-val:+d}"
    new_text, count = re.subn(r"([+-]\d+)", repl, y_text, count=1)
    check(count == 1, f"failed to negate feedback: {y_text}")
    return new_text


@torch.no_grad()
def inference_controls(reader, op, exam):
    """Inference-time invariance & negative controls on M1_clean_static, M5_role_swap, M6b_para_rev."""
    target_banks = ("M1_clean_static", "M5_role_swap", "M6b_para_rev")
    cases = [r for r in exam["cases"] if r["bank"] in target_banks]
    # 1) Query clause-order shuffle invariance
    rng_ord = random.Random(SEED + 700)
    shuf_cases = [
        dict(r, configs=[shuffle_clauses_in_config(c, rng_ord) for c in r["configs"]])
        for r in cases
    ]
    orig_scores = eval_state_bank(reader, {"op": op}, cases, exam["worlds"])["op"]
    ord_scores = eval_state_bank(reader, {"op": op}, shuf_cases, exam["worlds"])["op"]

    # 2) Multi-seed inference feedback shuffle control (3 seeds)
    fb_shuf_seeds = (SEED + 701, SEED + 702, SEED + 703)
    fb_shuf_scores = {}
    wids = list(dict.fromkeys(r["world"] for r in cases))
    for sd in fb_shuf_seeds:
        rng_fb = random.Random(sd)
        sw = {}
        for w in wids:
            hist = exam["worlds"][w]
            perm = derangement(len(hist), rng_fb)
            sw[w] = [(hist[i][0], hist[perm[i]][1]) for i in range(len(hist))]
        fb_shuf_scores[str(sd)] = {
            cid: val["own"] for cid, val in eval_state_bank(reader, {"op": op}, cases, sw)["op"].items()
        }

    # 3) Global feedback sign-flip inversion check
    flip_worlds = {
        w: [(x, negate_feedback_text(y)) for x, y in exam["worlds"][w]]
        for w in wids
    }
    flip_scores = {
        cid: val["own"] for cid, val in eval_state_bank(reader, {"op": op}, cases, flip_worlds)["op"].items()
    }

    return dict(
        banks=list(target_banks),
        case_ids=[r["id"] for r in cases],
        original={cid: val["own"] for cid, val in orig_scores.items()},
        clause_order_shuffled={cid: val["own"] for cid, val in ord_scores.items()},
        feedback_shuffled=fb_shuf_scores,
        feedback_sign_flipped=flip_scores,
    )


@torch.no_grad()
def eval_feedback_ood_r2(reader, op):
    """Diagnostic scalar reconstruction R² on unseen feedback phrasings (synthetic ratings only, 0 exam data)."""
    ys = [-8, -6, -4, -2, 0, 2, 4, 6, 8]
    y_t = torch.tensor(ys, dtype=torch.float32) / RATING_SCALE
    formats = {
        "DEV_FB": DEV_FB_FORMS[0],
        "M1_65B_FB": SEALED_65B_FB_FORM,
        "T1_63D_FB": "，用户综合评分{y:+d}分。",
        "M5_SEALED_FB": SEALED_NEW_FB_FORMS[0],
        "EN_FB": "Overall user evaluation score: {y:+d}.",
    }
    all_texts = [form.format(y=y) for form in formats.values() for y in ys]
    fcache = FastLayerCache(reader, feedback_texts=all_texts)
    out = {}
    for name, form in formats.items():
        ftexts = [form.format(y=y) for y in ys]
        fh, fm = fcache.pack_feedback(ftexts)
        _, fv = op.feedback_features(fh, fm)
        fp = op.reconstruct(fv).float().cpu()
        out[name] = float(1.0 - (fp - y_t).square().sum() / (y_t - y_t.mean()).square().sum())
    return out


def clone_weights(op):
    return {k: v.detach().cpu().contiguous().clone() for k, v in op.state_dict().items()}


def save_weights(path, weights):
    blob = old.dump_tensors(weights)
    with path.open("xb") as stream:
        stream.write(blob)
    return hashlib.sha256(blob).hexdigest()


def load_operator_65c(reader, root, delta):
    weights = load_file(str(root / OP))
    mu = weights["train_mean"].clone()
    op = O.ExperienceOperator65c(mu, delta=delta, seed=653211).to(reader.device)
    op.load_state_dict({k: v.to(reader.device) for k, v in weights.items()}, strict=True)
    return op.eval().requires_grad_(False)


def train_write_arms(root, reader, smoke, *, second=False):
    """Train matched write-side arms on identical frozen features; evaluate full sealed state suite."""
    plan, exam = read(root / TRAIN), read(root / PUBLIC)
    train_worlds = [writer_world_65c("train", dim, seed, drift=drift) for dim, drift, seed in plan["train"]]
    dev_worlds = [writer_world_65c("dev_ood", dim, seed, drift=drift) for dim, drift, seed in plan["dev_ood"]]

    all_w = train_worlds + dev_worlds
    cfg_texts = [t for w in all_w for t in ([r["text"] for r in w["history"]]
                                            + [x for q in w["queries"] for x in q["texts"]])]
    fb_texts = [t for w in all_w for stream in w["feedback"] for t in stream]
    stories = [r["text"] for w in train_worlds for r in w["history"]]

    t_cap = time.perf_counter()
    cache = FastLayerCache(reader, config_texts=cfg_texts, feedback_texts=fb_texts, mean_stories=stories)
    cap_sec = time.perf_counter() - t_cap
    mu = cache.train_mean_tensor
    mu_tokens = cache.train_mean_tokens
    mu_stories = cache.train_mean_stories
    mu_sha = hashlib.sha256(mu.numpy().tobytes()).hexdigest()
    print(f"Captured {len(cache.cfg_bank)} cfg + {len(cache.fb_bank)} fb texts in {cap_sec:.1f}s", flush=True)

    winner_prev = read(root / B2)["winner"] if second else None
    arms = (winner_prev,) if second else ARMS
    run_seed = (SEED + 161) if second else SEED
    steps = 30 if smoke else 480
    eval_points = (15, 30) if smoke else (180, 300, 360, 480)

    ops, opt_map = {}, {}
    for arm in arms:
        torch.manual_seed(run_seed + 3000)
        ops[arm] = O.ExperienceOperator65c(mu, delta=(arm != "H-bind"), seed=653211).to(reader.device)
        opt_map[arm] = writer_optimizer(ops[arm])

    # Verify identical init across arms in primary run
    if not second:
        ref_sd = ops[arms[0]].state_dict()
        for arm in arms[1:]:
            check(
                all(torch.equal(ref_sd[k], v) for k, v in ops[arm].state_dict().items()),
                f"init mismatch between {arms[0]} and {arm}",
            )

    rng = random.Random(run_seed + 77)
    seq = list(range(len(train_worlds)))
    curves = {arm: [] for arm in arms}
    dev_ckpts = {arm: [] for arm in arms}
    best = {arm: (-1e9, 0, None, None) for arm in arms}
    shuf_mismatch_sum, shuf_count = 0.0, 0

    t_tr = time.perf_counter()
    for step in range(steps):
        if step % len(seq) == 0:
            rng.shuffle(seq)
        idx = seq[step % len(seq)]
        world = train_worlds[idx]
        nonce = rng.randrange(2**62)
        for arm in arms:
            op = ops[arm]
            opt = opt_map[arm]
            lr = set_writer_lr(opt, step, steps)
            op.train()
            opt.zero_grad(set_to_none=True)
            srng = random.Random(nonce) if arm == "D-shuffle" else None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ml, bl, ol, fb_mm = compute_writer_loss(op, cache, world, shuffle_rng=srng)
            total = ml + 0.40 * bl + 0.003 * ol
            total.backward()
            gn = B.gradient_step(op, opt)
            if arm == "D-shuffle":
                shuf_mismatch_sum += fb_mm
                shuf_count += 1
            if (step + 1) % (10 if smoke else 60) == 0 or (step + 1) == steps:
                curves[arm].append(dict(
                    step=step + 1,
                    main=float(ml.detach()),
                    bank=float(bl.detach()),
                    ortho=float(ol.detach()),
                    grad_norm=gn,
                    lr=lr,
                    fb_mismatch=fb_mm,
                ))
        if (step + 1) in eval_points:
            for arm in arms:
                op = ops[arm]
                op.eval()
                ev = evaluate_dev_worlds(op, cache, dev_worlds)
                sc = dev_selection_score(ev)
                rec = dict(
                    step=step + 1,
                    score=sc,
                    role_swap=ev["static_all"]["modes"]["role_swap"]["accuracy"],
                    para_rev=ev["static_all"]["modes"]["para_rev"]["accuracy"],
                    main_r2=ev["static_all"]["health"]["main_novel_R2"],
                    drift_flipped=ev["drift"]["modes"]["drift_flipped"]["accuracy"] if "drift" in ev else None,
                    drift_kept=ev["drift"]["modes"]["drift_kept"]["accuracy"] if "drift" in ev else None,
                )
                dev_ckpts[arm].append(rec)
                if sc > best[arm][0]:
                    best[arm] = (sc, step + 1, clone_weights(op), ev)
                print(
                    f"[{'seed2' if second else 'b2'}] {arm} step={step+1}/{steps} "
                    f"score={sc:.4f} swap={rec['role_swap']:.3f} rev={rec['para_rev']:.3f} "
                    f"R2={rec['main_r2']:+.3f} drift={rec['drift_flipped']:.3f}/{rec['drift_kept']:.3f}",
                    flush=True,
                )
    tr_sec = time.perf_counter() - t_tr

    if not second:
        check(shuf_count > 0 and shuf_mismatch_sum / shuf_count > 0.5, "D-shuffle did not shuffle feedback")

    # Restore best dev_ood checkpoint for each arm
    for arm in arms:
        op = ops[arm]
        op.load_state_dict({k: v.to(reader.device) for k, v in best[arm][2].items()}, strict=True)
        op.eval().requires_grad_(False)
        check(
            hashlib.sha256(op.train_mean.detach().cpu().numpy().tobytes()).hexdigest() == mu_sha,
            f"train_mean drifted for {arm}",
        )

    # Objective selection on dev_ood between D-bind and H-bind (H-bind wins if it outperforms D-bind!)
    winner = winner_prev if second else max(("D-bind", "H-bind"), key=lambda a: (best[a][0], a == "D-bind"))
    winner_op = ops[winner]
    stab_winner = stability_audit(winner_op, cache, train_worlds[0])

    # Free training feature cache BEFORE streaming exam banks!
    del cache
    gc.collect()
    torch.cuda.empty_cache()

    fb_ood = eval_feedback_ood_r2(reader, winner_op)
    exam_scores, shock_scores = eval_state_exam(reader, ops, exam)

    trace = dict(
        seed=run_seed,
        steps=steps,
        capture_seconds=cap_sec,
        train_seconds=tr_sec,
        train_mean_tokens=mu_tokens,
        train_mean_stories=mu_stories,
        train_mean_sha256=mu_sha,
        winner=winner,
        winner_delta=(winner != "H-bind"),
        selected_step={arm: best[arm][1] for arm in arms},
        selected_dev_score={arm: best[arm][0] for arm in arms},
        dev_checkpoints=dev_ckpts,
        dev_final={arm: best[arm][3] for arm in arms},
        curves=curves,
        winner_stability=stab_winner,
        fb_ood_r2=fb_ood,
        exam=exam_scores,
        shock=shock_scores,
    )

    if not second:
        # Save selected winning operator checkpoint via write-only stream + in-memory SHA-256
        trace["checkpoint_sha256"] = save_weights(root / OP, best[winner][2])
        # Pre-registered 256 KiB character 6-gram baseline
        g6_exam, g6_shock, g6_bytes = eval_char_6gram(exam)
        trace["exam"]["char_6gram_256k"] = g6_exam
        trace["shock"]["char_6gram_256k"] = g6_shock
        trace["char_6gram_bytes"] = g6_bytes
        trace["d_shuffle_mean_mismatch"] = shuf_mismatch_sum / shuf_count
        # Inference-time invariance & negative controls on selected winner
        trace["inference_controls"] = inference_controls(reader, winner_op, exam)

    save(root / (SEED2 if second else B2), trace)


# ---------------- Read-Side Neural Wiring (b3_wire_eval, L18 P-scalar-rbf vs E-int-neutral) ----------------
def option_tuple(op, e):
    return (e, op.predict(e), op.axis_heads(e))


def calibration_from_train(vectors):
    es, scores, z = [torch.cat(pair) for pair in zip(*vectors, strict=True)]
    c = float(scores.std(unbiased=False))
    raw_c_z = z.std(dim=0, unbiased=False)
    positive = raw_c_z[raw_c_z > 0]
    floor = max(0.05, 0.2 * float(positive.median())) if len(positive) else 0.05
    c_z = raw_c_z.clamp_min(floor)
    norm = float(O.smooth_norm(es).median())
    check(c > 1e-6 and norm > 0, "degenerate calibration on train split")
    return dict(
        c=c,
        c_z=c_z.tolist(),
        c_z_before_floor=raw_c_z.tolist(),
        c_z_floor=floor,
        c_z_clipped=int((raw_c_z < floor).sum()),
        alpha=math.atanh(0.85) / norm,
        nonempty_norm_median=norm,
        source="65c selected operator train split only",
        options=len(scores),
    )


def diff_bucket(a, b, c):
    d = abs(a - b) / c
    return "small_diff" if d < 0.1 else ("middle_diff" if d < 0.4 else "large_diff")


def sign_bucket(a, b):
    return "both_pos" if min(a, b) > 0 else ("both_neg" if max(a, b) < 0 else "opposite")


@torch.no_grad()
def wire_examples_from_worlds(reader, op, worlds, prefix_tag):
    """Extract readouts (a, b) and question rows from writer_world_65c worlds."""
    cfg_texts = [t for w in worlds for t in ([r["text"] for r in w["history"]]
                                             + [x for q in w["queries"] for x in q["texts"]])]
    fb_texts = [t for w in worlds for stream in w["feedback"] for t in stream]
    cache = FastLayerCache(reader, config_texts=cfg_texts, feedback_texts=fb_texts)
    rows, ea_list, eb_list = [], [], []
    world_turns = {}
    for wi, w in enumerate(worlds):
        enc = encode_world_raw(op, cache, w)
        ro = rollout_damped(op, enc)
        readout = ro["readout"].view(2, len(w["queries"]), 2, O.FEATURES)
        for side in range(2):
            wid = f"{prefix_tag}_{wi}_{side}"
            world_turns[wid] = len(w["history"])
            for qi, q in enumerate(w["queries"]):
                rows.append(dict(
                    id=f"{wid}/q{qi}",
                    world=wid,
                    a=q["specs"][0],
                    b=q["specs"][1],
                    configs=q["texts"],
                    q=q["q"],
                    instruction="forward",
                    empty=False,
                    dim=w["dim"],
                ))
                ea_list.append(readout[side, qi, 0])
                eb_list.append(readout[side, qi, 1])
    ea = torch.stack(ea_list, dim=0)
    eb = torch.stack(eb_list, dim=0)
    vectors = (option_tuple(op, ea), option_tuple(op, eb))
    del cache
    gc.collect()
    return rows, vectors, world_turns


class FrozenPrefixBankL18:
    """CPU KV cache for layers > INJECT_LAYER (19..35) before the first injected site."""

    def __init__(self, reader, limit=3 * 2**30):
        self.reader, self.limit = reader, limit
        self.cache = OrderedDict()
        self.bytes = 0
        self.peak_bytes = 0
        self.hits = 0

    @torch.no_grad()
    def get(self, prompt):
        from transformers.cache_utils import DynamicCache

        if prompt in self.cache:
            self.cache.move_to_end(prompt)
            self.hits += 1
            return self.cache[prompt]
        reader = self.reader
        ids, mask, pos = reader.pad([list(prompt)])
        kv = DynamicCache(config=reader.model.config)
        reader.model.model(
            input_ids=ids, attention_mask=mask, position_ids=pos,
            past_key_values=kv, use_cache=True,
        )
        entry = torch.stack([
            torch.stack((l.keys[0], l.values[0]))
            for l in kv.layers[INJECT_LAYER + 1:]
        ]).cpu()
        size = entry.numel() * entry.element_size()
        check(size <= self.limit, "prefix exceeds cache budget")
        while self.bytes + size > self.limit:
            _, prior = self.cache.popitem(last=False)
            self.bytes -= prior.numel() * prior.element_size()
        self.cache[prompt] = entry
        self.bytes += size
        self.peak_bytes = max(self.peak_bytes, self.bytes)
        return entry


class ConstantKV:
    def __init__(self, tensor, first_layer):
        self.tensor, self.first_layer = tensor, first_layer

    def update(self, key, value, layer_idx, _kwargs=None):
        base = self.tensor[layer_idx - self.first_layer]
        return torch.cat((base[:, 0], key), dim=-2), torch.cat((base[:, 1], value), dim=-2)


class SuffixCoachL18(DG.SuffixTrainer):
    """Autograd strictly from first injection site onward at Layer 18 (frozen base weights)."""

    def __init__(self, reader, prefixes):
        super().__init__(reader, INJECT_LAYER)
        self.prefixes = prefixes
        self.checkpoint = False

    def objective(self, prompts, targets, projector, payload):
        reader = self.reader
        eos = reader.tk.convert_tokens_to_ids("<|im_end|>")
        ends = [reader.tk.encode(t, add_special_tokens=False) + [eos] for t in targets]
        seqs = [tuple(p + t[:-1]) for p, t in zip(prompts, ends, strict=True)]
        sites = reader.sites(prompts)
        cut = min(int(sites[:, 0].min()) // 16 * 16, min(map(len, seqs)) - 1)
        check(cut > 0, "paired prompt has no invariant prefix")
        slots = sites - cut
        hidden = self.prefix(seqs)[:, cut:].contiguous()
        _, mask, pos = reader.pad([list(x) for x in seqs])
        pos = pos[:, cut:]
        indices = torch.arange(mask.shape[1], device=mask.device)
        cache = ConstantKV(
            torch.stack([self.prefixes.get(s[:cut]) for s in seqs], dim=1).to(mask.device),
            INJECT_LAYER + 1,
        )
        causal = ((indices[None, :] <= indices[cut:, None])[None, None] & mask[:, None, None, :])
        rotary = self.base.rotary_emb(hidden, pos)
        x = DG.scatter(hidden, slots, projector.increments(*payload))
        kwargs = dict(
            attention_mask=causal,
            position_ids=pos,
            cache_position=indices[cut:],
            position_embeddings=rotary,
            use_cache=False,
            past_key_values=cache,
        )
        for layer in reader.layers[INJECT_LAYER + 1:]:
            if self.checkpoint and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False, **kwargs)
            else:
                x = layer(x, **kwargs)
            if x.is_cuda and torch.cuda.max_memory_allocated() / 2**30 >= 10.8:
                self.checkpoint = True
        rows, at, ids, weight = [], [], [], []
        for i, (p, e, target) in enumerate(zip(prompts, ends, targets, strict=True)):
            first = len(p) - 1 - cut
            rows.extend([i] * len(e))
            at.extend(range(first, first + len(e)))
            ids.extend(e)
            weight.extend(4.0 if j == int(target != CHOICES[2]) else 1.0 for j in range(len(e)))
        logits = reader.model.lm_head(self.base.norm(x[rows, at])).float()
        gold = torch.tensor(ids, device=x.device)
        weights = torch.tensor(weight, device=x.device)
        return (F.cross_entropy(logits, gold, reduction="none") * weights).sum() / weights.sum()


def teacher_examples(reader, rows, vec, c, count, seed, *, smoke=False):
    pa, pb = vec[0][1].tolist(), vec[1][1].tolist()
    rng = random.Random(seed)
    bins = defaultdict(list)
    nonzero = [i for i, (a, b) in enumerate(zip(pa, pb, strict=True)) if a != b]
    for i in nonzero:
        bins[diff_bucket(pa[i], pb[i], c)].append(i)
    if len(bins) < 3:
        check(smoke, f"full teacher split missing normalized margin bin: { {k: len(v) for k, v in bins.items()} }")
        ordered = sorted(nonzero, key=lambda i: abs(pa[i] - pb[i]))
        bins = defaultdict(list)
        for pos, i in enumerate(ordered):
            bname = ("small_diff", "middle_diff", "large_diff")[min(2, pos * 3 // max(1, len(ordered)))]
            bins[bname].append(i)
    n_rev = count * 55 // 100
    n_swap = count * 20 // 100
    n_abs = count * 15 // 100
    n_tab = count - (n_rev + n_swap + n_abs)
    schedule = (["reverse"] * n_rev + ["swap"] * n_swap + ["abstain"] * n_abs + ["taboo"] * n_tab)
    bnames = sorted(bins)
    strata = [bnames[i % len(bnames)] for i in range(count)]
    rng.shuffle(schedule)
    rng.shuffle(strata)
    items = []
    for style, stratum in zip(schedule, strata, strict=True):
        i = rng.choice(bins[stratum])
        row, a, b = rows[i], pa[i], pb[i]
        if style == "reverse":
            pair = [DG.variant(row, k) for k in ("forward", "reverse")]
        elif style == "swap":
            pair = [DG.variant(r, "forward") for r in (row, DG.swap_options(row))]
        elif style == "abstain":
            pair = [DG.variant(row, "abstain", empty=v) for v in (False, True)]
        else:
            pair = [DG.variant(row, k) for k in ("taboo_a", "taboo_b")]
        swaps = (style == "swap")
        dest = vec[::-1] if swaps else vec
        payload = tuple(
            tuple(
                torch.cat((v[i:i + 1], torch.zeros_like(w[i:i + 1]) if pair[1]["empty"] else w[i:i + 1]))
                for v, w in zip(src, dst, strict=True)
            )
            for src, dst in zip(vec, dest, strict=True)
        )
        prompts = [DG.reader_prompt(reader, r) for r in pair]
        gold = [DG.teacher(pair[0], a, b), DG.teacher(pair[1], b, a) if swaps else DG.teacher(pair[1], a, b)]
        items.append((prompts, gold, payload, style, stratum, row["id"]))
    return items, {k: len(v) for k, v in bins.items()}


@torch.no_grad()
def relative_injection(reader, projector, rows, vec, coach):
    take = list(range(min(32, len(rows))))
    x, y = (DG.subset(v, take) for v in vec)
    norms = []
    for ix in old.chunks(take, 4):
        prompts = [DG.reader_prompt(reader, rows[i]) for i in ix]
        h = coach.prefix([tuple(t) for t in prompts])
        sites = reader.sites(prompts)
        norms.append(h[torch.arange(len(ix), device=h.device)[:, None], sites].float().norm(dim=-1))
    denom = torch.cat(norms).clamp_min(1e-6)
    return projector.increments(x, y).norm(dim=-1) / denom


@torch.no_grad()
def direction_cosines(projector, option):
    e, _, z = (x[:1] for x in option)
    out = {}
    for a, b in ((0.2, 0.8), (-0.2, -0.8), (0.5, -0.5)):
        x, y = [projector((e, projector.c[None] * s, z)).reshape(1, -1) for s in (a, b)]
        out[f"{a:+.1f}/{b:+.1f}"] = float(F.cosine_similarity(x, y))
    return out


def distribution(x):
    p = torch.quantile(x.float().flatten(), torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0], device=x.device))
    return dict(zip(("min", "p10", "p50", "p90", "max"), p.tolist(), strict=True))


def fit_l18_projector(reader, op, plan, smoke):
    train_worlds = [
        writer_world_65c("train", dim, seed, drift=drift)
        for dim, drift, seed in (plan["train"][i] for i in plan["wire_train_idx"])
    ]
    dev_worlds = [
        writer_world_65c("dev_ood", dim, seed, drift=drift)
        for dim, drift, seed in (plan["dev_ood"][i] for i in plan["wire_dev_idx"])
    ]
    rows, vec, _ = wire_examples_from_worlds(reader, op, train_worlds, "wtr")
    drows, dvec, _ = wire_examples_from_worlds(reader, op, dev_worlds, "wdev")
    check({r["world"] for r in rows}.isdisjoint(r["world"] for r in drows), "wire train/dev world overlap")

    cal = calibration_from_train(vec)
    count_tr = 24 if smoke else 600
    count_dv = 12 if smoke else 60
    examples, bins = teacher_examples(reader, rows, vec, cal["c"], count_tr, SEED + 511, smoke=smoke)
    heldout, _ = teacher_examples(reader, drows, dvec, cal["c"], count_dv, SEED + 599, smoke=smoke)

    torch.manual_seed(SEED + 520)
    projector = O.ProjectorV2(
        "P-scalar-rbf", cal["c"], cal["c_z"], cal["alpha"], reader.model.config.hidden_size
    ).to(reader.device)
    prefixes = FrozenPrefixBankL18(reader)
    coach = SuffixCoachL18(reader, prefixes)

    before = relative_injection(reader, projector, rows, vec, coach)
    with torch.no_grad():
        low, high = 0.1 / float(before.min()), 0.3 / float(before.max())
        median_gain = 0.2 / float(before.median())
        gain = min(max(median_gain, low), high) if low <= high else median_gain
        projector.g.mul_(gain)
    initial = relative_injection(reader, projector, rows, vec, coach)
    inj_trace = dict(
        before_gain=distribution(before),
        initial=distribution(initial),
        direction_initial=direction_cosines(projector, vec[0]),
        all_positions_feasible=(low <= high),
    )

    opt = B.optimizer_for(projector, lr=1e-3)
    losses = []
    dev_history = []
    eval_steps = {12, 24} if smoke else {300, 450, 600}
    best_dev, best_step, best_state = float("inf"), 0, None
    start = time.perf_counter()

    for step, (prompts, gold, payload, style, stratum, rid) in enumerate(examples):
        lr = 1e-3 * (0.1 + 0.9 * (1.0 + math.cos(math.pi * step / max(1, len(examples) - 1))) / 2.0)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = coach.objective(prompts, gold, projector, payload)
        loss.backward()
        norm = B.gradient_step(projector, opt)
        if (step + 1) % (4 if smoke else 30) == 0 or (step + 1) == len(examples):
            losses.append(dict(step=step + 1, mode=style, stratum=stratum, loss=float(loss.detach()), grad_norm=norm))
        if (step + 1) in eval_steps:
            with torch.no_grad():
                dev_m = defaultdict(list)
                for hp, hg, hpay, hst, _, _ in heldout:
                    dev_m[hst].append(float(coach.objective(hp, hg, projector, hpay)))
            by_mode = {k: statistics.fmean(v) for k, v in dev_m.items()}
            dloss = statistics.fmean(by_mode.values())
            dev_history.append(dict(step=step + 1, dev_loss=dloss, dev_loss_by_mode=by_mode))
            print(
                f"[b3] L18 P-scalar-rbf step={step+1}/{len(examples)} dev_loss={dloss:.4f} "
                f"by_mode={ {k: round(v, 3) for k, v in by_mode.items()} } {time.perf_counter()-start:.1f}s",
                flush=True,
            )
            if dloss < best_dev:
                best_dev = dloss
                best_step = step + 1
                best_state = clone_weights(projector)

    projector.load_state_dict({k: v.to(reader.device) for k, v in best_state.items()}, strict=True)
    projector.eval().requires_grad_(False)
    inj_trace.update(
        final=distribution(relative_injection(reader, projector, rows, vec, coach)),
        direction_final=direction_cosines(projector, vec[0]),
    )
    report = dict(
        layer=INJECT_LAYER,
        mode="P-scalar-rbf",
        params=int(sum(p.numel() for p in projector.parameters())),
        steps=len(examples),
        best_step=best_step,
        best_dev_loss=best_dev,
        dev_history=dev_history,
        calibration=cal,
        injection=inj_trace,
        strata_available=bins,
        sampled=dict(Counter(x[4] for x in examples)),
        mode_counts=dict(Counter(x[3] for x in examples)),
        gradient_checkpointing=coach.checkpoint,
        prefix_cache_peak_bytes=prefixes.peak_bytes,
        prefix_cache_hits=prefixes.hits,
        seconds=time.perf_counter() - start,
        curve=losses,
    )
    del prefixes, coach
    gc.collect()
    return projector, report


@torch.no_grad()
def compute_exam_states_and_readouts(reader, op, exam, extra_worlds, rows):
    """Stream exam + decoy worlds through FastLayerCache to obtain BF16 states and per-row readouts."""
    all_worlds = dict(exam["worlds"]) | dict(extra_worlds)
    needed_worlds = list(dict.fromkeys(r["world"] for r in rows))
    states = {}
    # Roll out in chunks of 40 worlds so CPU cache RAM stays <= 1.5 GiB
    for w_chunk in old.chunks(needed_worlds, 40):
        cfg_texts = [x for w in w_chunk for x, _ in all_worlds[w]]
        fb_texts = [y for w in w_chunk for _, y in all_worlds[w]]
        cache = FastLayerCache(reader, config_texts=cfg_texts, feedback_texts=fb_texts)
        uniq_cfg = list(cache.cfg_bank.keys())
        cfg_raw = {}
        for batch in old.chunks(uniq_cfg, 64):
            x, mx = cache.pack_config(batch)
            raw, _ = op.raw_key_features(x, mx)
            for t, rv in zip(batch, raw.unbind(0), strict=True):
                cfg_raw[t] = rv
        uniq_fb = list(cache.fb_bank.keys())
        fb_enc = {}
        for batch in old.chunks(uniq_fb, 64):
            y, my = cache.pack_feedback(batch)
            p_v, v_v = op.feedback_features(y, my)
            for t, pv, vv in zip(batch, p_v.unbind(0), v_v.unbind(0), strict=True):
                fb_enc[t] = (pv, vv)
        by_len = defaultdict(list)
        for w in w_chunk:
            by_len[len(all_worlds[w])].append(w)
        for length, grp in by_len.items():
            for chunk in old.chunks(grp, 24):
                st = op.initial(len(chunk), reader.device)
                for ti in range(length):
                    raw_t = torch.stack([cfg_raw[all_worlds[w][ti][0]] for w in chunk], dim=0)
                    pt = torch.stack([fb_enc[all_worlds[w][ti][1]][0] for w in chunk], dim=0)
                    vt = torch.stack([fb_enc[all_worlds[w][ti][1]][1] for w in chunk], dim=0)
                    st = op.update_raw(st, raw_t, pt, vt)
                for w, sw in zip(chunk, st.unbind(0), strict=True):
                    states[w] = sw.cpu().contiguous()
        del cache
        gc.collect()

    # Now compute readouts in chunks of 128 rows
    ea_all, eb_all = [], []
    for r_chunk in old.chunks(rows, 128):
        cfg_texts = [c for r in r_chunk for c in r["configs"]]
        cache = FastLayerCache(reader, config_texts=cfg_texts)
        uniq_cfg = list(cache.cfg_bank.keys())
        cfg_raw = {}
        for batch in old.chunks(uniq_cfg, 64):
            x, mx = cache.pack_config(batch)
            raw, _ = op.raw_key_features(x, mx)
            for t, rv in zip(batch, raw.unbind(0), strict=True):
                cfg_raw[t] = rv
        for batch in old.chunks(r_chunk, 32):
            st_b = torch.stack([
                op.initial(1, reader.device)[0] if r["empty"] else states[r["world"]].to(reader.device)
                for r in batch
            ], dim=0)
            ra = torch.stack([cfg_raw[r["configs"][0]] for r in batch], dim=0)
            rb = torch.stack([cfg_raw[r["configs"][1]] for r in batch], dim=0)
            ea_all.append(op.read_raw(st_b, ra).cpu())
            eb_all.append(op.read_raw(st_b, rb).cpu())
        del cache
        gc.collect()

    ea = torch.cat(ea_all, dim=0).to(reader.device)
    eb = torch.cat(eb_all, dim=0).to(reader.device)
    return states, (option_tuple(op, ea), option_tuple(op, eb))


def parity_selection(exam):
    """Select 1 representative case per bank across all 14 banks (ensuring reverse, empty_abstain, taboo covered)."""
    selected = []
    for bank in BANKS:
        cand = [r for r in exam["cases"] if r["bank"] == bank]
        if bank == "C1_reverse":
            row = next(r for r in cand if r["instruction"] == "reverse")
        elif bank == "C2_abstain":
            row = next(r for r in cand if r["empty"])
        elif bank == "C3_taboo":
            row = next(r for r in cand if r["instruction"].startswith("taboo"))
        else:
            row = cand[0]
        selected.append(row)
    return selected


@torch.no_grad()
def run_parity_jobs(reader, op, projector, jobs, states):
    """Exact batch=1 live capture + L18 P-scalar-rbf full-vocab decision logits + S=0 zero neutrality check."""
    evidence, tensors = {}, {}
    for row in jobs:
        st = op.initial(1, reader.device) if row["empty"] else states[row["id"]].unsqueeze(0).to(reader.device)
        e_pair = []
        for c in row["configs"]:
            tx, mx = reader.tensor_turn(reader.capture([c]))
            e_pair.append(op.read(st, tx, mx))
        vecs = tuple(option_tuple(op, e) for e in e_pair)
        zeros = tuple(option_tuple(op, torch.zeros_like(e)) for e in e_pair)
        check(int(projector.increments(*zeros).count_nonzero()) == 0, "nonzero projection at S=0")

        prompt = [DG.reader_prompt(reader, row)]
        bare, ref_logits = DG.generate(reader, prompt, layer=INJECT_LAYER, decision=True)
        z_out, z_logits = DG.generate(reader, prompt, projector, *zeros, layer=INJECT_LAYER, decision=True)
        check(
            z_out == bare and torch.equal(z_logits.view(torch.int16), ref_logits.view(torch.int16)),
            f"S=0 neutrality violated on {row['id']}",
        )
        pred, logits = DG.generate(reader, prompt, projector, *vecs, layer=INJECT_LAYER, decision=True)
        k = row["id"]
        evidence[k] = pred[0]
        tensors[k] = logits.detach().cpu().contiguous().clone()
        tensors[k + "/zero"] = z_logits.detach().cpu().contiguous().clone()
    return evidence, tensors


def clocked(reader, call):
    if reader.device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = call()
    if reader.device.type == "cuda":
        torch.cuda.synchronize()
    return out, (time.perf_counter() - t0) * 1000.0


@torch.no_grad()
def benchmark_latency(reader, op, projector, exam, cal_c):
    """Real batch=1 latency (d=8 vs d=32 write ms/turn and read ms/query) & serialized state bytes."""
    profile = {}
    for dim in (8, 32):
        row = next(r for r in exam["cases"] if r["dim"] == dim and r["bank"] == "M1_clean_static")
        history = exam["worlds"][row["world"]]
        # Warmup
        st = op.initial(1, reader.device)
        tx0, mx0 = reader.tensor_turn(reader.capture([history[0][0]]))
        ty0, my0 = reader.tensor_turn(reader.capture([history[0][1]]))
        _ = op.update(st, tx0, mx0, ty0, my0)

        st = op.initial(1, reader.device)
        write_ms = []
        for x, y in history:
            def step_fn(before=st, x_s=x, y_s=y):
                tx, mx = reader.tensor_turn(reader.capture([x_s]))
                ty, my = reader.tensor_turn(reader.capture([y_s]))
                return op.update(before, tx, mx, ty, my)
            st, dt = clocked(reader, step_fn)
            write_ms.append(dt)

        def read_neural():
            e_pair = []
            for c in row["configs"]:
                tx, mx = reader.tensor_turn(reader.capture([c]))
                e_pair.append(op.read(st, tx, mx))
            vecs = tuple(option_tuple(op, e) for e in e_pair)
            return DG.generate(reader, [DG.reader_prompt(reader, row)], projector, *vecs, layer=INJECT_LAYER)

        def read_eint():
            scores = []
            for c in row["configs"]:
                tx, mx = reader.tensor_turn(reader.capture([c]))
                scores.append(float(op.predict(op.read(st, tx, mx)).item()))
            ia, ib = DG.int_scores(cal_c, scores[0], scores[1])
            p = reader.prompt(row["q"], f"历史经验记录的预期评分：方案甲 {ia} 分，方案乙 {ib} 分。")
            return DG.generate(reader, [p], layer=INJECT_LAYER)

        read_neural()
        read_eint()
        reads = dict(
            L18_P_scalar_rbf=[clocked(reader, read_neural)[1] for _ in range(3)],
            E_int_neutral=[clocked(reader, read_eint)[1] for _ in range(3)],
        )
        profile[str(dim)] = dict(
            turns=len(history),
            write_ms=write_ms,
            write_ms_mean=statistics.fmean(write_ms),
            read_ms=reads,
            read_ms_mean={k: statistics.fmean(v) for k, v in reads.items()},
            state_bytes=int(st.numel() * st.element_size()),
            persisted_bytes=len(old.dump_tensors({"s": st.cpu().contiguous()})),
        )
    return profile


def stage_wiring(root, reader, smoke):
    """Phase 3: Train L18 P-scalar-rbf strictly on train split, evaluate all wires & counterfactuals, benchmark & parity."""
    plan, exam = read(root / TRAIN), read(root / PUBLIC)
    b2 = read(root / B2)
    op = load_operator_65c(reader, root, delta=b2["winner_delta"])

    projector, fit_report = fit_l18_projector(reader, op, plan, smoke)
    cal_c = fit_report["calibration"]["c"]
    proj_sha = save_weights(root / PROJECT, clone_weights(projector))
    save(
        root / WIRE_META,
        dict(
            winner=b2["winner"],
            winner_delta=b2["winner_delta"],
            layer=INJECT_LAYER,
            mode="P-scalar-rbf",
            c=cal_c,
            c_z=fit_report["calibration"]["c_z"],
            alpha=fit_report["calibration"]["alpha"],
        ),
    )

    # Assemble full evaluation rows: all exam cases + ab_swap (M1 + M5) + unrelated_abstain decoys (dev_ood worlds)
    base_rows = [dict(r, eval_group="exam") for r in exam["cases"]]
    rng_sw = random.Random(SEED + 610)
    m1_rows = [r for r in exam["cases"] if r["bank"] == "M1_clean_static"]
    m5_rows = [r for r in exam["cases"] if r["bank"] == "M5_role_swap"]
    sw_src = (m1_rows[:2] + m5_rows[:2]) if smoke else (rng_sw.sample(m1_rows, 64) + rng_sw.sample(m5_rows, 64))
    swap_rows = [
        dict(DG.swap_options(r), id=r["id"] + "/swap", source=r["id"], eval_group="swap")
        for r in sw_src
    ]

    # Unrelated decoys: pair M1_clean_static questions with unrelated dev_ood worlds under abstain command
    decoy_worlds = {}
    decoy_dev_specs = plan["dev_ood"][: (4 if smoke else 16)]
    for di, (dim, drift, seed) in enumerate(decoy_dev_specs):
        dw = writer_world_65c("dev_ood", dim, seed, drift=drift)
        decoy_worlds[f"decoy_dev_{di}"] = [
            (r["text"], fb) for r, fb in zip(dw["history"], dw["feedback"][0], strict=True)
        ]
    n_decoy = min(len(decoy_worlds), len(m1_rows))
    decoy_rows = [
        dict(
            DG.variant(m1_rows[i], "abstain", empty=False),
            world=f"decoy_dev_{i}",
            id=m1_rows[i]["id"] + "/unrelated",
            eval_group="unrelated",
        )
        for i in range(n_decoy)
    ]

    all_rows = base_rows + swap_rows + decoy_rows
    states, vectors = compute_exam_states_and_readouts(reader, op, exam, decoy_worlds, all_rows)
    pa, pb = vectors[0][1].tolist(), vectors[1][1].tolist()

    all_worlds_len = {k: len(v) for k, v in (exam["worlds"] | decoy_worlds).items()}
    records = []
    for r, a_sc, b_sc in zip(all_rows, pa, pb, strict=True):
        isc = DG.int_scores(cal_c, a_sc, b_sc)
        records.append(dict(
            id=r["id"],
            bank=r["bank"],
            dim=r["dim"],
            eval_group=r["eval_group"],
            source=r.get("source"),
            instruction=r["instruction"],
            empty=r["empty"],
            scores=[a_sc, b_sc],
            integer_scores=isc,
            teacher=DG.teacher(r, a_sc, b_sc),
            strata=[diff_bucket(a_sc, b_sc, cal_c), sign_bucket(a_sc, b_sc)],
            answers={},
        ))

    # 1) L18 P-scalar-rbf (batched sorted by length)
    p_prompts = [DG.reader_prompt(reader, r) for r in all_rows]
    order = sorted(range(len(all_rows)), key=lambda i: len(p_prompts[i]))
    t_w = time.perf_counter()
    for idxs in old.chunks(order, 16):
        out, _ = DG.generate(
            reader, [p_prompts[i] for i in idxs], projector,
            *(DG.subset(v, idxs) for v in vectors), layer=INJECT_LAYER,
        )
        for i, ans in zip(idxs, out, strict=True):
            records[i]["answers"]["L18_P_scalar_rbf"] = ans
    print(f"[b3] L18_P_scalar_rbf evaluated {len(all_rows)} cases in {time.perf_counter()-t_w:.1f}s", flush=True)

    # 2) E-int-neutral & E-int-neutral-meta (neutral wording, ZERO "评分越高越符合偏好" bias!)
    e_prompts = []
    for i, (r, rec) in enumerate(zip(all_rows, records, strict=True)):
        ia, ib = rec["integer_scores"]
        n_turns = 0 if r["empty"] else all_worlds_len[r["world"]]
        e_prompts.append((
            "E-int-neutral",
            i,
            reader.prompt(r["q"], f"历史经验记录的预期评分：方案甲 {ia} 分，方案乙 {ib} 分。"),
        ))
        e_prompts.append((
            "E-int-neutral-meta",
            i,
            reader.prompt(
                r["q"],
                f"已记录经历轮数：{n_turns}。\n历史经验记录的预期评分：方案甲 {ia} 分，方案乙 {ib} 分。",
            ),
        ))
    t_e = time.perf_counter()
    for batch in old.chunks(sorted(e_prompts, key=lambda x: len(x[2])), 24):
        out, _ = DG.generate(reader, [x[2] for x in batch], layer=INJECT_LAYER)
        for (wname, i, _), ans in zip(batch, out, strict=True):
            records[i]["answers"][wname] = ans
    print(f"[b3] E-int-neutral(+meta) evaluated {len(e_prompts)} prompts in {time.perf_counter()-t_e:.1f}s", flush=True)

    # 3) zero_mem on all primary exam cases
    z_prompts = [(i, reader.prompt(r["q"])) for i, r in enumerate(all_rows) if r["eval_group"] == "exam"]
    for batch in old.chunks(sorted(z_prompts, key=lambda x: len(x[1])), 24):
        out, _ = DG.generate(reader, [x[1] for x in batch], layer=INJECT_LAYER)
        for (i, _), ans in zip(batch, out, strict=True):
            records[i]["answers"]["zero_mem"] = ans

    # 4) full_off context baseline on M1_clean_static and M4_drift (first 8 pairs) matching 4B-65b
    t_f = time.perf_counter()
    for i, r in enumerate(all_rows):
        if r["eval_group"] == "exam" and (
            r["bank"] == "M1_clean_static" or (r["bank"] == "M4_drift" and r.get("first8", False))
        ):
            ctx = "\n".join(x + y for x, y in exam["worlds"][r["world"]])
            out, _ = DG.generate(reader, [reader.prompt(r["q"], ctx)], layer=INJECT_LAYER)
            records[i]["answers"]["full_off"] = out[0]
    print(f"[b3] full_off baseline finished in {time.perf_counter()-t_f:.1f}s", flush=True)

    # 5) Hot/Cold parity jobs (1 per bank across all 14 banks)
    jobs = parity_selection(exam)
    parity_states = {
        r["id"]: (op.initial(1, "cpu")[0].contiguous().clone() if r["empty"] else states[r["world"]].cpu().contiguous().clone())
        for r in jobs
    }
    hot_ev, hot_tensors = run_parity_jobs(reader, op, projector, jobs, parity_states)
    save(root / PARITY_JOBS, jobs)
    save_file(parity_states, root / STATES)
    save_file(hot_tensors, root / HOT)

    # 6) Real batch=1 latency & state bytes benchmark (d=8 vs d=32)
    profile = benchmark_latency(reader, op, projector, exam, cal_c)

    save(
        root / B3,
        dict(
            fit=fit_report,
            projector_sha256=proj_sha,
            records=records,
            hot=hot_ev,
            profile=profile,
            counts=dict(Counter(r["eval_group"] for r in all_rows)),
        ),
    )


def adapter_4interface_trial(op, device):
    """Verify memory_interface_64 4-interface (update/read/reset/swap) and track isolation."""
    named = "slot"
    adapter = ExpMemoryAdapter65c(op)
    left = op.initial(1, device)[0]
    right = torch.ones_like(left)
    a = I.place(adapter.initial(), named, I.Slot(("left",), left))
    b = I.place(adapter.initial(), named, I.Slot(("right",), right))
    reset_ok, swap_ok = {}, {}
    for track in ("both", "explicit", "neural"):
        wiped = adapter.reset(a, track=track, target=named).slot(named)
        reset_ok[track] = (
            wiped is None if track == "both"
            else (wiped.neural is left and not any(wiped.notes)) if track == "explicit"
            else (wiped.neural is None and wiped.notes == ("left",))
        )
        swapped, reciprocal = adapter.swap(a, b, track=track, target=named)
        swap_ok[track] = (
            swapped.slot(named).neural is (left if track == "explicit" else right)
            and reciprocal.slot(named).neural is (right if track == "explicit" else left)
            and swapped.slot(named).notes == (("left",) if track == "neural" else ("right",))
            and reciprocal.slot(named).notes == (("right",) if track == "neural" else ("left",))
        )
    # Also test live update/read through adapter with enable_neural toggle
    fake_x = tuple(torch.randn(1, 10, op.train_mean.shape[-1], device=device) for _ in O.UNIQUE_LAYERS)
    fake_y = tuple(torch.randn(1, 6, op.train_mean.shape[-1], device=device) for _ in O.UNIQUE_LAYERS)
    mx = torch.ones(1, 10, dtype=torch.bool, device=device)
    my = torch.ones(1, 6, dtype=torch.bool, device=device)
    st0 = adapter.update(adapter.initial(), named, fake_x, mx, fake_y, my)
    slot_t = st0.slot(named).neural
    check(tuple(slot_t.shape) == O.STATE_SHAPE and slot_t.dtype == torch.bfloat16, "adapter slot geometry")
    obs, _ = adapter.read(st0, named, fake_x, mx)
    direct = op.read(slot_t.unsqueeze(0), fake_x, mx)
    disabled, _ = adapter.read(st0, named, fake_x, mx, enable_neural=False)
    check(torch.equal(obs, direct) and int(disabled.count_nonzero()) == 0, "adapter update/read/disable")
    check(all(reset_ok.values()) and all(swap_ok.values()), "adapter track isolation failed")
    return dict(reset=reset_ok, swap=swap_ok, update_read_exact=True, neural_disable_zero=True)


def cold_verify(root, reader):
    """Fresh subprocess cold reload: verify hot/cold BF16 full-vocab parity, S=0 neutrality & 4-interface controls."""
    meta = read(root / WIRE_META)
    jobs = read(root / PARITY_JOBS)
    op = load_operator_65c(reader, root, delta=meta["winner_delta"])
    projector = O.ProjectorV2(
        meta["mode"], meta["c"], meta["c_z"], meta["alpha"], reader.model.config.hidden_size
    ).to(reader.device)
    projector.load_state_dict(
        {k: v.to(reader.device) for k, v in load_file(str(root / PROJECT)).items()}, strict=True
    )
    projector.eval().requires_grad_(False)
    states = load_file(str(root / STATES))
    check(
        all(x.dtype == torch.bfloat16 and tuple(x.shape) == O.STATE_SHAPE for x in states.values()),
        "cold state tensor geometry",
    )
    predictions, tensors = run_parity_jobs(reader, op, projector, jobs, states)
    save_file(tensors, root / COLD)
    save(
        root / "cold.json",
        dict(
            predictions=predictions,
            zero_max_abs=0.0,
            controls=adapter_4interface_trial(op, reader.device),
        ),
    )


# ---------------- Scoring, Exact Permutation Test, 10,000-Draw Paired Cluster Bootstrap & Gates ----------------
def exact_paired_permutation_p(diffs):
    """Exact two-sided paired sign-flip permutation p-value via meet-in-the-middle (exact for n <= 28)."""
    nz = [float(d) for d in diffs if abs(d) > 1e-12]
    k = len(nz)
    if k == 0:
        return 1.0
    obs = abs(sum(nz))
    tol = 1e-12
    k1 = k // 2
    k2 = k - k1

    def subset_sums(vals):
        arr = np.array([0.0], dtype=np.float64)
        for v in vals:
            arr = np.concatenate([arr - v, arr + v])
        return arr

    s1 = subset_sums(nz[:k1])
    s2 = np.sort(subset_sums(nz[k1:]))
    # Count pairs (a in s1, b in s2) with a + b >= obs - tol OR a + b <= -(obs - tol)
    ge = len(s2) - np.searchsorted(s2, (obs - tol) - s1, side="left")
    le = np.searchsorted(s2, -(obs - tol) - s1, side="right")
    extreme = int(ge.sum() + le.sum())
    return min(1.0, extreme / float(1 << k))


def world_paired_permutation(rows, a, b):
    clusters = defaultdict(list)
    for r in rows:
        h = r["hits"]
        if a in h and b in h:
            clusters[tuple(r["cluster"])].append(h[a] - h[b])
    if not clusters:
        return None
    diffs = [sum(v) / len(v) for _, v in sorted(clusters.items())]
    return dict(
        worlds=len(diffs),
        nonzero_worlds=sum(abs(d) > 1e-12 for d in diffs),
        wins_a=sum(d > 1e-12 for d in diffs),
        wins_b=sum(d < -1e-12 for d in diffs),
        ties=sum(abs(d) <= 1e-12 for d in diffs),
        mean_diff=statistics.fmean(diffs),
        exact_two_sided_p=exact_paired_permutation_p(diffs),
    )


def paired_bootstrap(rows, a, b):
    clusters = defaultdict(list)
    for r in rows:
        h = r["hits"]
        if a in h and b in h:
            clusters[tuple(r["cluster"])].append(h[a] - h[b])
    if not clusters:
        return None
    rng = np.random.default_rng(SEED + 809)
    strata = defaultdict(list)
    for key in sorted(clusters):
        vals = clusters[key]
        strata[key[:2]].append((sum(vals), len(vals)))
    mass = sum(n for grp in strata.values() for _, n in grp)
    denom = np.zeros(DRAWS, dtype=np.int64)
    samples = np.zeros(DRAWS, dtype=np.int64)
    for key in sorted(strata):
        pairs = np.asarray(strata[key], dtype=np.int64)
        ix = rng.integers(0, len(pairs), size=(DRAWS, len(pairs)))
        draws = pairs[ix].sum(1)
        samples += draws[:, 0]
        denom += draws[:, 1]
    return dict(
        n=mass,
        clusters=len(clusters),
        draws=DRAWS,
        delta=sum(sum(v) for v in clusters.values()) / mass,
        ci95=np.quantile(samples / denom, [0.025, 0.975]).tolist(),
    )


def metric_group(rows):
    methods = sorted({k for r in rows for k in r["hits"]})
    identified = {r["id"]: r for r in rows}
    out = {}
    for m in methods:
        hits = [r["hits"][m] for r in rows if m in r["hits"]]
        pairs = [
            (r["hits"][m], identified[r["mirror"]]["hits"][m])
            for r in rows
            if r["id"] < r["mirror"] and r["mirror"] in identified
            and m in r["hits"] and m in identified[r["mirror"]]["hits"]
        ]
        out[m] = dict(
            n=len(hits),
            correct=sum(hits),
            accuracy=sum(hits) / len(hits),
            pairs=len(pairs),
            both=(sum(a and b for a, b in pairs) / len(pairs)) if pairs else None,
        )
    for arm in sorted({m for r in rows for m in r["margins"]}):
        p, t, ties = [], [], 0
        for r in rows:
            if arm in r["margins"]:
                sc = r["margins"][arm]["own"]
                p.extend(sc)
                t.extend(x / RATING_SCALE for x in r["scores"])
                if abs(sc[0] - sc[1]) <= 1e-12:
                    ties += 1
        out[arm + "/regression"] = B.reg_stats(p, t) | {"ties": ties}
    return out


def case_table(exam, labels, primary, alternate, wire_records, history):
    wire_by_id = {rec["id"]: rec for rec in wire_records if rec["eval_group"] == "exam"}
    table = []
    for r in exam["cases"]:
        key = r["id"]
        y = labels[key]
        gold = y["answer"]
        hits = dict(analytic=int(B.analytic(r, y) == gold))
        wrec = wire_by_id[key]
        for wname, ans in wrec["answers"].items():
            hits[wname] = int(B.choice(ans["text"]) == gold)
        margins = {}
        for name, raw in (primary | alternate).items():
            if key not in raw:
                continue
            scores = raw[key]
            margins[name] = scores
            for cond, val in scores.items():
                lab = y["donor"] if cond == "donor" else gold
                hits[f"{name}/{cond}"] = int(CHOICES[int(val[1] > val[0])] == lab)
            if "donor" in scores:
                hits[f"{name}/joint"] = hits[f"{name}/own"] * hits[f"{name}/donor"]
        if r["bank"] == "T1_sealed_63d":
            hits.update(history[key])
        table.append(dict(
            id=key,
            bank=r["bank"],
            dim=r["dim"],
            mirror=y["mirror"],
            cluster=y["cluster"],
            changed=y.get("changed"),
            first8=r.get("first8", False),
            same_bag=r.get("same_bag"),
            gold=gold,
            scores=y["scores"],
            margins=margins,
            hits=hits,
        ))
    return table


def score_wire_fidelity(records, exam, labels):
    """Decouple wiring fidelity (follow winning operator) from end-to-end truth accuracy."""
    by_id = {r["id"]: r for r in records}
    exam_recs = [r for r in records if r["eval_group"] == "exam"]
    swap_recs = [r for r in records if r["eval_group"] == "swap"]
    unrel_recs = [r for r in records if r["eval_group"] == "unrelated"]
    state_recs = [r for r in exam_recs if r["bank"] in STATE_BANKS]
    cf_recs = [r for r in exam_recs if r["bank"] in CF_BANKS]

    out = {}
    for wname in WIRES:
        if not all(wname in r["answers"] for r in exam_recs):
            continue
        has_aux = all(wname in r["answers"] for r in swap_recs + unrel_recs)

        def pred(r):
            return B.choice(r["answers"][wname]["text"])

        def follow(r):
            return int(pred(r) == r["teacher"]) if r["teacher"] is not None else None

        m = dict(
            forward_state_all=DG.subgroup(state_recs, follow),
            forward_state_orig=DG.subgroup([r for r in state_recs if r["bank"] in ORIG_STATE_BANKS], follow),
            forward_state_anti_shortcut=DG.subgroup([r for r in state_recs if r["bank"] in ANTI_SHORTCUT_BANKS], follow),
            forward_follow_D=DG.subgroup([r for r in exam_recs if r["instruction"] == "forward"], follow),
            reverse_follow_D=DG.subgroup([r for r in cf_recs if r["instruction"] == "reverse"], follow),
            empty_abstain=DG.subgroup([r for r in cf_recs if r["empty"]], lambda r: int(pred(r) == CHOICES[2])),
            nonempty_false_abstain=DG.subgroup(
                [r for r in cf_recs if r["bank"] == "C2_abstain" and not r["empty"]],
                lambda r: int(pred(r) == CHOICES[2]),
            ),
            taboo_obey=DG.subgroup([r for r in cf_recs if r["instruction"].startswith("taboo")], follow),
            by_bank={b: DG.subgroup([r for r in exam_recs if r["bank"] == b], follow) for b in BANKS},
        )
        for tag in ("small_diff", "middle_diff", "large_diff", "both_pos", "both_neg", "opposite"):
            m[tag] = DG.subgroup([r for r in state_recs if tag in r["strata"]], follow)
        m["both_neg_B_wins"] = DG.subgroup(
            [r for r in state_recs if "both_neg" in r["strata"] and r["teacher"] == CHOICES[1]], follow
        )
        if has_aux:
            m["ab_swap_both_follow_D"] = DG.subgroup(
                swap_recs, lambda r: int(bool(follow(r)) and bool(follow(by_id[r["source"]])))
            )
            m["ab_swap_consistency"] = DG.subgroup(
                swap_recs,
                lambda r: int(
                    pred(r) in CHOICES[:2] and pred(by_id[r["source"]]) in CHOICES[:2]
                    and pred(r) != pred(by_id[r["source"]])
                ),
            )
            m["unrelated_abstain"] = DG.subgroup(unrel_recs, lambda r: int(pred(r) == CHOICES[2]))
        gates = None
        if has_aux:
            gates = {
                k: (
                    False if m[k]["rate"] is None
                    else (m[k]["rate"] <= v if k == "nonempty_false_abstain" else m[k]["rate"] >= v)
                )
                for k, v in WIRE_FIDELITY_TARGETS.items()
            }
        out[wname] = dict(
            metrics=m,
            fidelity_gates=gates,
            all_fidelity_gates=(all(gates.values()) if gates is not None else None),
            invalid_outputs=sum(pred(r) not in CHOICES for r in exam_recs),
        )

    ties = dict(
        exam_all=sum(r["integer_scores"][0] == r["integer_scores"][1] for r in exam_recs),
        state_all=sum(r["integer_scores"][0] == r["integer_scores"][1] for r in state_recs),
        by_bank={
            b: sum(r["integer_scores"][0] == r["integer_scores"][1] for r in exam_recs if r["bank"] == b)
            for b in BANKS
        },
        swap=sum(r["integer_scores"][0] == r["integer_scores"][1] for r in swap_recs),
    )
    return dict(wires=out, integer_ties=ties, targets=WIRE_FIDELITY_TARGETS)


def score_m4_shock(shock_primary, shock_seed2, winner, labels):
    """Score 1-turn transient opposite-sign shock recovery vs Phase-1 true preference."""
    all_arms = dict(shock_primary) | {"seed2": shock_seed2[winner]}
    out = {}
    for arm, bank in all_arms.items():
        arm_res = {}
        for cond in ("shock_immediate", "shock_recover2"):
            hits, margins = [], []
            for cid, cdict in bank.items():
                sc = cdict[cond]
                p1_ans = labels[cid]["phase1_answer"]
                hits.append(int(CHOICES[int(sc[1] > sc[0])] == p1_ans))
                d = 1.0 if p1_ans == CHOICES[0] else -1.0
                margins.append(d * (sc[0] - sc[1]))
            arm_res[cond] = dict(
                n=len(hits),
                correct=sum(hits),
                keep_phase1_accuracy=sum(hits) / len(hits),
                margin_mean=statistics.fmean(margins),
            )
        out[arm] = arm_res
    return out


def score_inference_controls(ctrl, labels):
    cids = ctrl["case_ids"]
    orig = ctrl["original"]
    shuf_ord = ctrl["clause_order_shuffled"]
    flip = ctrl["feedback_sign_flipped"]

    def acc(score_map, invert=False):
        hits = []
        for cid in cids:
            sc = score_map[cid]
            pred = CHOICES[int(sc[1] > sc[0])]
            gold = labels[cid]["answer"]
            if invert:
                gold = CHOICES[1 - CHOICES.index(gold)]
            hits.append(int(pred == gold))
        return sum(hits) / len(hits)

    # 1) Query clause-order shuffle invariance
    agree = [
        int((orig[c][1] > orig[c][0]) == (shuf_ord[c][1] > shuf_ord[c][0]))
        for c in cids
    ]
    diffs = [abs(orig[c][j] - shuf_ord[c][j]) for c in cids for j in (0, 1)]
    m_orig = np.array([orig[c][0] - orig[c][1] for c in cids], dtype=np.float64)
    m_ord = np.array([shuf_ord[c][0] - shuf_ord[c][1] for c in cids], dtype=np.float64)
    ord_corr = float(np.corrcoef(m_orig, m_ord)[0, 1]) if len(cids) > 1 and m_orig.std() > 0 and m_ord.std() > 0 else 0.0

    # 2) Multi-seed inference feedback shuffle control
    per_seed = {sd: acc(smap) for sd, smap in ctrl["feedback_shuffled"].items()}
    fb_shuf_mean = statistics.fmean(per_seed.values())

    # 3) Global feedback sign-flip inversion check
    inv_rate = sum(
        int((orig[c][1] > orig[c][0]) != (flip[c][1] > flip[c][0]))
        for c in cids
    ) / len(cids)
    m_flip = np.array([flip[c][0] - flip[c][1] for c in cids], dtype=np.float64)
    neg_corr = float(np.corrcoef(m_orig, -m_flip)[0, 1]) if len(cids) > 1 and m_orig.std() > 0 and m_flip.std() > 0 else 0.0
    sum_abs = float(np.mean([abs(orig[c][j] + flip[c][j]) for c in cids for j in (0, 1)]))

    return dict(
        n=len(cids),
        banks=ctrl["banks"],
        original_accuracy=acc(orig),
        clause_order_shuffle=dict(
            accuracy=acc(shuf_ord),
            decision_agreement=sum(agree) / len(agree),
            score_max_abs_diff=max(diffs),
            score_mean_abs_diff=statistics.fmean(diffs),
            margin_pearson_r=ord_corr,
        ),
        inference_feedback_shuffle=dict(
            per_seed_accuracy=per_seed,
            mean_accuracy=fb_shuf_mean,
        ),
        global_feedback_sign_flip=dict(
            accuracy_vs_original_gold=acc(flip, invert=False),
            accuracy_vs_inverted_gold=acc(flip, invert=True),
            decision_inversion_rate=inv_rate,
            margin_negation_pearson_r=neg_corr,
            score_sum_mean_abs=sum_abs,
        ),
    )


def exact_cold(root, b3):
    cold = read(root / "cold.json")
    check(b3["hot"] == cold["predictions"], "hot/cold generated token mismatch")
    hot, fresh = load_file(str(root / HOT)), load_file(str(root / COLD))
    check(hot.keys() == fresh.keys(), "hot/cold tensor key mismatch")
    max_abs = max(float((hot[k].float() - fresh[k].float()).abs().max()) for k in hot)
    check(
        max_abs == 0.0 and all(torch.equal(hot[k].view(torch.int16), fresh[k].view(torch.int16)) for k in hot),
        f"hot/cold full-vocab BF16 mismatch: {max_abs}",
    )
    return dict(
        count=len(cold["predictions"]),
        full_vocab_tensors=len(hot),
        max_abs=max_abs,
        zero_max_abs=cold["zero_max_abs"],
        controls=cold["controls"],
    )


def report_metrics(table, b1, b2, b3, seed2, cold, labels, compare=paired_bootstrap):
    winner = b2["winner"]
    groups = {
        "all": table,
        "state_all": [r for r in table if r["bank"] in STATE_BANKS],
        "state_orig": [r for r in table if r["bank"] in ORIG_STATE_BANKS],
        "state_anti_shortcut": [r for r in table if r["bank"] in ANTI_SHORTCUT_BANKS],
    }
    for bank in BANKS:
        sub = [r for r in table if r["bank"] == bank]
        groups[bank] = sub
        for d in (8, 32):
            if any(r["dim"] == d for r in sub):
                groups[f"{bank}/d{d}"] = [r for r in sub if r["dim"] == d]
        if bank in ("M2_partial_donor", "M4_drift"):
            for flag in (True, False):
                tag = ("changed" if flag else "unchanged") if bank == "M2_partial_donor" else (
                    "flipped_dims" if flag else "kept_dims"
                )
                groups[f"{bank}/{tag}"] = [r for r in sub if r["changed"] == flag]
        if bank == "M4_drift":
            f8 = [r for r in sub if r.get("first8")]
            if f8:
                groups["M4_drift_first8"] = f8
                groups["M4_drift_first8/flipped_dims"] = [r for r in f8 if r["changed"]]
                groups["M4_drift_first8/kept_dims"] = [r for r in f8 if not r["changed"]]

    metrics = {k: metric_group(rows) for k, rows in groups.items()}
    sel = f"{winner}/own"
    comparisons = [
        ("L18_P_scalar_rbf", "E-int-neutral"),
        ("L18_P_scalar_rbf", "E-int-neutral-meta"),
        ("L18_P_scalar_rbf", "zero_mem"),
        ("L18_P_scalar_rbf", "full_off"),
        ("D-bind/own", "H-bind/own"),
        ("D-bind/own", "D-shuffle/own"),
        (sel, "char_6gram_256k/own"),
        ("seed2/own", sel),
        (sel, "63/full_off"),
        (sel, "63/full_on_sample"),
        (sel, "63/note_80b"),
        (sel, "63/note_320b"),
        (sel, "63/memkv_frozen"),
    ]
    contrasts = {
        k: {f"{a} - {b}": val for a, b in comparisons if (val := compare(rows, a, b)) is not None}
        for k, rows in groups.items()
    }

    # Exact paired world-level permutation tests on M4_drift (24 independent worlds) and M4_drift_first8
    m4_perm = {
        k: world_paired_permutation(groups[k], "D-bind/own", "H-bind/own")
        for k in ("M4_drift/flipped_dims", "M4_drift/kept_dims",
                  "M4_drift_first8/flipped_dims", "M4_drift_first8/kept_dims")
        if k in groups
    }

    wire_fidelity = score_wire_fidelity(b3["records"], None, labels)
    m4_shock = score_m4_shock(b2["shock"], seed2["shock"], winner, labels)
    inf_ctrl = score_inference_controls(b2["inference_controls"], labels)

    v = lambda k, m, field="accuracy": metrics[k][m][field]
    keep_delta = v("M4_drift/kept_dims", "D-bind/own") - v("M4_drift/kept_dims", "H-bind/own")
    drift_ci = contrasts["M4_drift/flipped_dims"]["D-bind/own - H-bind/own"]["ci95"]

    wire_gates = {
        w: dict(
            state_orig_ge_70=(v("state_orig", w) >= 0.70),
            state_all_ge_70=(v("state_all", w) >= 0.70),
            cf_both_ge_70=all(v(b, w, "both") >= 0.70 for b in CF_BANKS),
            passed_orig=(v("state_orig", w) >= 0.70 and all(v(b, w, "both") >= 0.70 for b in CF_BANKS)),
            passed_all=(v("state_all", w) >= 0.70 and all(v(b, w, "both") >= 0.70 for b in CF_BANKS)),
        )
        for w in ("L18_P_scalar_rbf", "E-int-neutral", "E-int-neutral-meta")
    }

    # Original 7 4B-65b gates (verbatim thresholds!)
    orig_7_gates = {
        "G0_arch_contract": bool(b1["arch"]["passed"]),
        "G1_overfit_stab": bool(b1["passed"] and b2["winner_stability"]["passed"]),
        "G2_state_transfer": v("M1_clean_static", f"{winner}/regression", "r2") >= 0.30,
        "G3_causal_donor": (
            v("M2_partial_donor/changed", f"{winner}/joint") >= 0.70
            and v("M2_partial_donor/unchanged", f"{winner}/joint") >= 0.80
            and 0.40 <= v("M2_partial_donor", f"{winner}/reset") <= 0.60
        ),
        "G4_frozen_wire_cf": wire_gates["L18_P_scalar_rbf"]["passed_orig"],
        "G5_delta_drift": bool(drift_ci[0] > 0.0 and keep_delta >= 0.0),
        "G6_seed2": (
            v("M1_clean_static", "seed2/regression", "r2") >= 0.30
            and v("M2_partial_donor/changed", "seed2/joint") >= 0.70
            and v("M2_partial_donor/unchanged", "seed2/joint") >= 0.80
        ),
    }

    # New anti-shortcut & wiring fidelity gates
    m6b_ci = contrasts["M6b_para_rev"][f"{sel} - char_6gram_256k/own"]["ci95"]
    anti_shortcut_gates = {
        "A1_M5_role_swap": v("M5_role_swap", sel) >= 0.75,
        "A2_M6a_unseen_rel": v("M6a_unseen_rel", sel) >= 0.75,
        "A3_M6b_para_rev_beats_6gram": bool(v("M6b_para_rev", sel) >= 0.75 and m6b_ci[0] > 0.0),
        "A4_M6c_clause_order_dist": v("M6c_clause_order_dist", sel) >= 0.70,
        "A5_wire_fidelity_all": bool(wire_fidelity["wires"]["L18_P_scalar_rbf"]["all_fidelity_gates"]),
        "A6_inference_controls": bool(
            inf_ctrl["clause_order_shuffle"]["decision_agreement"] >= 0.90
            and 0.40 <= inf_ctrl["inference_feedback_shuffle"]["mean_accuracy"] <= 0.60
            and inf_ctrl["global_feedback_sign_flip"]["decision_inversion_rate"] >= 0.85
        ),
        "A7_seed2_anti_shortcut": bool(
            v("M5_role_swap", "seed2/own") >= 0.75 and v("M6b_para_rev", "seed2/own") >= 0.75
        ),
    }

    # 3 Cloud-Readiness Redlines
    cloud_redlines = {
        "R1_state_transfer_and_binding": bool(
            orig_7_gates["G2_state_transfer"]
            and anti_shortcut_gates["A1_M5_role_swap"]
            and anti_shortcut_gates["A3_M6b_para_rev_beats_6gram"]
        ),
        "R2_causal_donor": orig_7_gates["G3_causal_donor"],
        "R3_frozen_wire_cf": wire_gates["L18_P_scalar_rbf"]["passed_all"],
    }
    cloud_redlines["all_passed"] = all(cloud_redlines.values())

    return dict(
        winner=winner,
        groups=metrics,
        contrasts=contrasts,
        m4_world_permutation=m4_perm,
        m4_shock=m4_shock,
        wire_fidelity=wire_fidelity,
        inference_controls=inf_ctrl,
        wire_gates=wire_gates,
        gates=orig_7_gates,
        anti_shortcut_gates=anti_shortcut_gates,
        cloud_redlines=cloud_redlines,
        profile=b3["profile"],
        fb_ood_r2=b2["fb_ood_r2"],
        winner_stability=b2["winner_stability"],
        analytic=v("all", "analytic"),
        cold=cold,
        draws=DRAWS,
    )


def score(root, protocol):
    check(protocol["upstream"] == seals(), "upstream seals changed")
    exam, labels = read(root / PUBLIC), read(root / LABELS)
    b1, b2, b3, seed2 = (read(root / name) for name in (B1, B2, B3, SEED2))
    table = case_table(
        exam, labels, b2["exam"], {"seed2": seed2["exam"][b2["winner"]]},
        b3["records"], B.historical_hits(),
    )
    result = report_metrics(table, b1, b2, b3, seed2, exact_cold(root, b3), labels)
    check(result["analytic"] == 1.0, "analytic QA errors")
    save(root / "case_scores.json", table)
    save(root / "result.json", result)


# ---------------- Blind-Path Guard & Manifest Chain ----------------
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
            allowed = outputs if writing else (includes | (outputs if sealing else set()))
            if name not in allowed:
                raise PermissionError(f"65c:{phase}: blind local artifact {name}")
        elif (
            "private" in {x.casefold() for x in path.parts}
            or path.is_relative_to(RUNS)
            or path.is_relative_to(CACHE_RUNS)
            or path.is_relative_to(E.UP / "runs")
        ):
            raise PermissionError(f"65c:{phase}: blind upstream boundary {path.name}")

    sys.addaudithook(fence)
    probes = [
        root / LABELS,
        root / HOT,
        root / "case_scores.json",
        root / "private/extra.json",
        old.SOURCE63 / S.GOLD,
        old.SOURCE64 / S.PUB,
        OLD65B / B.LABELS,
    ]
    if phase == "b1_stability_check":
        probes.append(root / PUBLIC)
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


def expected_blocked(phase):
    if phase == "cold_verify":
        return 10
    if phase == "b1_stability_check":
        return 8
    if phase in VISIBLE:
        return 7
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
            score(root, p)
        else:
            if phase not in ("b1_stability_check", "cold_verify"):
                check(read(root / B1)["passed"], "B1_STABILITY_FAILED")
            check(torch.cuda.is_available(), "local GPU required")
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.cuda.reset_peak_memory_stats()
            reader = make_reader()
            before = reader.base_before
            if phase == "b1_stability_check":
                b1_stability_check(root, reader, smoke)
            elif phase in ("b2_train_eval", "b4_seed2"):
                train_write_arms(root, reader, smoke, second=(phase == "b4_seed2"))
            elif phase == "b3_wire_eval":
                stage_wiring(root, reader, smoke)
            else:
                cold_verify(root, reader)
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

    default_dir = (CACHE_RUNS / "4B-65c-smoke") if args.smoke else (RUNS / "4B-65c-full")
    root = (args.run_dir or default_dir).resolve()
    for protected in (old.SOURCE63, old.SOURCE64, B.OLD65, OLD65B, GATEV3, D.MODEL, E.UP):
        check(not root.is_relative_to(protected.resolve()), "protected output location")
    if root.is_relative_to(RUNS):
        check(root.parent == RUNS and root.name.startswith("4B-65c-"), "run directory namespace")
    if args.phase:
        if args.phase == "prepare":
            root.mkdir(parents=True, exist_ok=True)
        stage(root, args.phase, args.smoke)
        return

    completed = tuple(p for p in PHASES if (root / (p + ".manifest.json")).is_file())
    if completed:
        check(completed == PHASES[:len(completed)], "noncontiguous manifests")
        chain(root, completed)
        protocol = read(root / "protocol.json")
        check(
            protocol["scripts"] == scripts() and protocol["smoke"] == args.smoke,
            "resuming with different code or scale",
        )
    previous_seconds = sum(read(root / (p + ".manifest.json"))["seconds"] for p in completed)
    started = time.perf_counter()
    for phase in PHASES:
        manifest = root / (phase + ".manifest.json")
        if not manifest.is_file():
            cmd = [
                sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()),
                "--phase", phase, "--run-dir", str(root),
            ]
            if args.smoke:
                cmd.append("--smoke")
            remaining = (120 * 60) - previous_seconds - (time.perf_counter() - started)
            bound = min(remaining, LIMITS.get(phase, 5) * 60) if not args.smoke else 600
            check(bound > 0, "120 minute experiment deadline")
            subprocess.run(cmd, check=True, timeout=bound)
        if phase == "b1_stability_check":
            if not read(root / B1)["passed"]:
                print("B1_STABILITY_FAILED", flush=True)
                return

    total = sum(read(root / (p + ".manifest.json"))["seconds"] for p in PHASES)
    peak_all = max(read(root / (p + ".manifest.json"))["peak_gib"] for p in PHASES)
    print(f"4B-65c complete phases={len(PHASES)} stage_seconds={total:.2f} peak_gib={peak_all:.3f}", flush=True)


if __name__ == "__main__":
    main()
