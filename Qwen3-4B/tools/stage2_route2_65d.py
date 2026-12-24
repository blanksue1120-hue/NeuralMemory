"""Local 4B-65d-full experiment: balanced multi-regime dev_ood selection + bounded-RBF L18 ProjectorV3 with joint (diff, sign) stratification."""

import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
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
from safetensors.torch import load_file

import exp_operator_65c as O65c
import exp_operator_65d as O
import stage2_route2_65b as B
import stage2_route2_65c as C65
import stage2_route2_65c_diag as DG

old, S, E, D = B.old, B.S, B.E, B.D
check, read, save, sha = B.check, B.read, B.save, B.sha
BASE, RUNS, CHOICES, RATING_SCALE = B.BASE, B.RUNS, B.CHOICES, B.RATING_SCALE
ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
CACHE_RUNS = (PROJECT_ROOT / ".cache" / "experiments" / "runs").resolve()

OLD65C = RUNS / "4B-65c-full"
PIN65C = "252a6fd355b5e0809efb418adb20836f3b227ef00bd4b44476f3f82c07a9d54d"
PIN_OP65D = "9326cc818414297e1ef9803ed0e4dc9b734ca1b48f8e0530d5897bafaf7dedc7"

SEED = C65.SEED
DRAWS = C65.DRAWS
INJECT_LAYER = C65.INJECT_LAYER
PROJ_MODE = "P-scalar-rbf-bounded"

ARMS = C65.ARMS
WIRES = C65.WIRES
ORIG_STATE_BANKS = C65.ORIG_STATE_BANKS
ANTI_SHORTCUT_BANKS = C65.ANTI_SHORTCUT_BANKS
STATE_BANKS = C65.STATE_BANKS
CF_BANKS = C65.CF_BANKS
BANKS = C65.BANKS
PHASES = C65.PHASES

LIMITS = dict(
    b1_stability_check=10,
    b2_train_eval=30,
    b3_wire_eval=35,
    b4_seed2=15,
    cold_verify=10,
)

PUBLIC, LABELS, TRAIN = C65.PUBLIC, C65.LABELS, C65.TRAIN
B1, B2, B3, SEED2 = C65.B1, C65.B2, C65.B3, C65.SEED2
OP, PROJECT, WIRE_META = C65.OP, C65.PROJECT, C65.WIRE_META
STATES, PARITY_JOBS, HOT, COLD = C65.STATES, C65.PARITY_JOBS, C65.HOT, C65.COLD
FILES = C65.FILES
VISIBLE = C65.VISIBLE


def seals():
    check(sha(OLD65C / "score.manifest.json") == PIN65C, "65c final manifest seal")
    check(sha(Path(O.__file__)) == PIN_OP65D, "exp_operator_65d.py seal")
    return C65.seals() | {
        "65c": C65.chain(OLD65C, C65.PHASES),
        "exp_operator_65d": PIN_OP65D,
    }


def scripts():
    names = (
        "exp_operator_65c",
        "exp_operator_65d",
        "stage2_route2_65c",
        "stage2_route2_65d",
        "audit_stage2_route2_65d",
        "exp_operator_65b",
        "stage2_route2_65b",
        "stage2_route2_65c_diag",
        "memory_interface_64",
    )
    return {name: sha(ROOT / (name + ".py")) for name in names}


def writer_world_65d(split, dim, seed, *, drift=False, extra_1diff=0):
    """Exact 65c world generator, optionally appending deterministic unwritten 1-diff queries for wire training."""
    rng = random.Random(seed)
    v = B.WORDS[split]
    names = rng.sample(v["features"], dim)
    scene = rng.choice(v["scenes"])
    wrappers = C65.TRAIN_WRAPPERS if split == "train" else C65.DEV_WRAPPERS
    h_forms = C65.TRAIN_HIST_REL if split == "train" else C65.DEV_HIST_REL
    swap_forms = C65.TRAIN_SWAP_REL if split == "train" else C65.DEV_SWAP_REL
    rev_forms = C65.TRAIN_REV_REL if split == "train" else C65.DEV_REV_REL
    fb_pool = C65.TRAIN_FB_FORMS if split == "train" else C65.DEV_FB_FORMS

    levels, pref_before, pref_after, histories, queries = [], [], [], [], []
    order_check, group_fingerprints = [], []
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
        group_fingerprints.append(fingerprints)

    if not drift:
        rng.shuffle(histories)
    ratings = []
    for r in histories:
        w_vec = pref_before[r["group"]] if (drift and r["phase"] == 0) else pref_after[r["group"]]
        ratings.append(sum(a * b for a, b in zip(r["vector"], w_vec, strict=True)))

    fb_forms = [rng.choice(fb_pool) for _ in ratings]
    feedback = [[f.format(y=sign * y) for f, y in zip(fb_forms, ratings, strict=True)] for sign in (1, -1)]

    # Optional extra unwritten 1-diff queries (used ONLY in b3_wire_eval to provide rich same-sign training pairs)
    if extra_1diff > 0:
        erng = random.Random(seed + 777_000)
        all_rel = swap_forms + rev_forms
        for qi in range(extra_1diff):
            g = qi % (dim // 8)
            w1 = pref_after[g]
            fps = group_fingerprints[g]
            ords = order_check[g]
            # Deliberately balance target signs (both_pos, both_neg, unconstrained) for wire training diversity
            want_sign = qi % 3  # 0: both_pos, 1: both_neg, 2: any
            va, vb, targets = None, None, None
            for _ in range(256):
                cand_a = [erng.choice((-1, 1)) for _ in range(8)]
                bit = erng.randrange(8)
                cand_b = list(cand_a)
                cand_b[bit] *= -1
                if tuple(cand_a) in fps or tuple(cand_b) in fps:
                    continue
                tg = [sum(t * w for t, w in zip(vec, w1, strict=True)) for vec in (cand_a, cand_b)]
                if tg[0] == tg[1]:
                    continue
                if want_sign == 0 and min(tg) <= 0:
                    continue
                if want_sign == 1 and max(tg) >= 0:
                    continue
                va, vb, targets = cand_a, cand_b, tg
                break
            check(va is not None, "extra_1diff query exhaustion")
            fps.add(tuple(va))
            fps.add(tuple(vb))
            order = erng.sample(range(8), 8)
            while order in ords:
                order = erng.sample(range(8), 8)
            ords.append(order)
            form = erng.choice(all_rel)
            wrap = erng.choice(wrappers)
            specs_ab = [
                "、".join(form.format(f=names[8 * g + i], v=levels[g][i][int(vec[i] > 0)]) for i in order)
                for vec in (va, vb)
            ]
            texts = [wrap.format(scene=scene, spec=sp) for sp in specs_ab]
            q_str = f"方案甲采用「{specs_ab[0]}」。方案乙采用「{specs_ab[1]}」。{B.FORWARD[split]}"
            queries.append(dict(
                texts=texts,
                specs=specs_ab,
                q=q_str,
                vectors=[va, vb],
                target=targets,
                group=g,
                mode="wire_1diff",
                order=order,
                same_bag=False,
                relation=form,
            ))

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


def training_plan_65d(smoke):
    base = C65.training_plan(smoke)
    if not smoke:
        # 80 train worlds (52 d8 static + 16 d8 drift + 12 d32 static) and 16 dev_ood worlds for wire training/monitoring
        base["wire_train_idx"] = list(range(0, 52)) + list(range(78, 94)) + list(range(96, 108))
        base["wire_dev_idx"] = list(range(0, 8)) + list(range(12, 16)) + list(range(16, 20))
    base["wire_extra_1diff"] = 2 if smoke else 4
    return base


def leakage_check_65d(exam, plan):
    """Exhaustive zero-leakage check including extra wire 1-diff queries on train/dev_ood."""
    report = C65.leakage_check(exam, plan)
    # Also explicitly scan all extra_1diff wire queries against sealed ood_main and cross-splits
    extra_n = plan["wire_extra_1diff"]
    extra_surf = {"train": set(), "dev_ood": set()}
    for split, idxs in (("train", plan["wire_train_idx"]), ("dev_ood", plan["wire_dev_idx"])):
        specs = plan[split]
        for i in idxs:
            dim, drift, seed = specs[i]
            w = writer_world_65d(split, dim, seed, drift=drift, extra_1diff=extra_n)
            check(all(len(v) == len(set(map(tuple, v))) for v in w["order_check"]), f"{split} wire order collision")
            for q in w["queries"]:
                extra_surf[split].add(E.canonical(q["q"]))
                extra_surf[split].update(E.canonical(t) for t in q["texts"])

    sealed_surf = set()
    for row in exam["cases"]:
        if row["bank"] == "T1_sealed_63d":
            continue
        sealed_surf.add(E.canonical(row["q"]))
        sealed_surf.update(E.canonical(t) for t in row["configs"])
        sealed_surf.update(E.canonical(x) for x, _ in exam["worlds"][row["world"]])
    for sw in exam.get("shock_worlds", {}).values():
        for seq in sw.values():
            sealed_surf.update(E.canonical(x) for x, _ in seq)

    check(extra_surf["train"].isdisjoint(extra_surf["dev_ood"]), "extra wire train/dev overlap")
    check(extra_surf["train"].isdisjoint(sealed_surf), "extra wire train/sealed overlap")
    check(extra_surf["dev_ood"].isdisjoint(sealed_surf), "extra wire dev/sealed overlap")
    report["wire_extra_surfaces"] = {k: len(v) for k, v in extra_surf.items()}
    return report


def prepare(root, smoke):
    upstream = seals()
    exam, labels = C65.exam_material(smoke)
    # Verify exact identity of sealed exam with 4B-65c-full on full run!
    if not smoke:
        up65c_exam = read(OLD65C / PUBLIC)
        check(
            json.dumps(exam, ensure_ascii=False) == json.dumps(up65c_exam, ensure_ascii=False),
            "65d sealed exam diverged from 4B-65c-full",
        )
    solved = sum(B.analytic(row, labels[row["id"]]) == labels[row["id"]]["answer"] for row in exam["cases"])
    check(solved == len(exam["cases"]), "prepare analytic exactness")
    plan = training_plan_65d(smoke)
    report = leakage_check_65d(exam, plan)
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
            experiment="4B-65d-full",
            smoke=smoke,
            base=BASE,
            upstream=upstream,
            scripts=scripts(),
            leakage=report,
            draws=DRAWS,
            seed=SEED,
            inject_layer=INJECT_LAYER,
            projector_mode=PROJ_MODE,
            state_shape=list(O.STATE_SHAPE),
            state_bytes=O.STATE_BYTES,
            t1_sealed_63d_sha256=t1_sha,
            analytic=dict(passed=solved, total=len(labels)),
            counts=dict(Counter(r["bank"] for r in exam["cases"])),
        ),
    )


def score_range_summary(scores_tensor, c_ref=None):
    arr = scores_tensor.detach().float().flatten()
    std = float(arr.std(unbiased=False))
    c_val = float(c_ref) if (c_ref is not None and c_ref > 1e-6) else max(std, 1e-6)
    ratio = (arr / c_val).abs()
    s_eff = (3.0 * (arr / (2.0 * c_val)).tanh()).abs()
    qs = torch.quantile(ratio, torch.tensor([0.50, 0.90, 0.99], device=ratio.device)).tolist()
    eqs = torch.quantile(s_eff, torch.tensor([0.50, 0.90], device=s_eff.device)).tolist()
    return dict(
        n=int(arr.numel()),
        pred_std=std,
        c_ref=c_val,
        abs_over_c_p50=qs[0],
        abs_over_c_p90=qs[1],
        abs_over_c_p99=qs[2],
        abs_over_c_max=float(ratio.max()),
        pct_abs_over_c_gt_3=float((ratio > 3.0).float().mean()),
        s_eff_abs_p50=eqs[0],
        s_eff_abs_p90=eqs[1],
        s_eff_abs_max=float(s_eff.max()),
        pct_s_eff_gt_3=float((s_eff > 3.0).float().mean()),
    )


@torch.no_grad()
def evaluate_dev_worlds_65d(op, cache, worlds):
    """Evaluate dev_ood worlds including scalar calibration & cross-horizon scale stats."""
    ev = C65.evaluate_dev_worlds(op, cache, worlds)
    bucket_preds = defaultdict(list)
    for world in worlds:
        enc = C65.encode_world_raw(op, cache, world)
        ro = C65.rollout_damped(op, enc)
        pred = op.predict(ro["readout"]).detach().float().cpu()
        bkey = "drift" if world["drift"] else f"d{world['dim']}"
        bucket_preds[bkey].append(pred)
    static_p = torch.cat(bucket_preds["d8"] + bucket_preds["d32"])
    d8_p = torch.cat(bucket_preds["d8"])
    d32_p = torch.cat(bucket_preds["d32"])
    dr_p = torch.cat(bucket_preds["drift"])
    c_static = float(static_p.std(unbiased=False))
    ev["static_all"]["score_stats"] = score_range_summary(static_p, c_static)
    ev["d8"]["score_stats"] = score_range_summary(d8_p, c_static)
    ev["d32"]["score_stats"] = score_range_summary(d32_p, c_static)
    ev["drift"]["score_stats"] = score_range_summary(dr_p, c_static)
    d8_std = ev["d8"]["score_stats"]["pred_std"]
    dr_std = ev["drift"]["score_stats"]["pred_std"]
    ev["scale_stability"] = dict(
        d8_static_std=d8_std,
        drift_std=dr_std,
        drift_to_d8_std_ratio=dr_std / max(d8_std, 1e-6),
    )
    return ev


def dev_selection_score_65d(ev, *, smoke=False):
    """Balanced multi-regime dev_ood objective: equal weight on static binding/R2 and drift adapt/keep/R2 + scale bound."""
    rs = ev["static_all"]["modes"]["role_swap"]["accuracy"]
    pr = ev["static_all"]["modes"]["para_rev"]["accuracy"]
    r2_static = ev["static_all"]["health"]["main_novel_R2"]
    dfl = ev["drift"]["modes"]["drift_flipped"]["accuracy"]
    dkp = ev["drift"]["modes"]["drift_kept"]["accuracy"]
    r2_drift = ev["drift"]["health"]["main_novel_R2"]
    scale_ratio = ev["scale_stability"]["drift_to_d8_std_ratio"]
    disq = (-1.0) if (not smoke and (r2_static <= 0.0 or r2_drift <= 0.0)) else 0.0
    scale_pen = -0.15 * max(0.0, scale_ratio - 1.20)
    return (
        0.25 * (rs + pr + dfl + dkp)
        + 0.25 * (max(-0.5, r2_static) + max(-0.5, r2_drift))
        + disq
        + scale_pen
    )


def train_write_arms_65d(root, reader, smoke, *, second=False):
    """Train matched write-side arms on identical frozen features; select winner via balanced multi-regime dev_ood objective."""
    plan, exam = read(root / TRAIN), read(root / PUBLIC)
    train_worlds = [writer_world_65d("train", dim, seed, drift=drift) for dim, drift, seed in plan["train"]]
    dev_worlds = [writer_world_65d("dev_ood", dim, seed, drift=drift) for dim, drift, seed in plan["dev_ood"]]

    all_w = train_worlds + dev_worlds
    cfg_texts = [t for w in all_w for t in ([r["text"] for r in w["history"]]
                                            + [x for q in w["queries"] for x in q["texts"]])]
    fb_texts = [t for w in all_w for stream in w["feedback"] for t in stream]
    stories = [r["text"] for w in train_worlds for r in w["history"]]

    t_cap = time.perf_counter()
    cache = C65.FastLayerCache(reader, config_texts=cfg_texts, feedback_texts=fb_texts, mean_stories=stories)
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
        opt_map[arm] = C65.writer_optimizer(ops[arm])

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
            lr = C65.set_writer_lr(opt, step, steps)
            op.train()
            opt.zero_grad(set_to_none=True)
            srng = random.Random(nonce) if arm == "D-shuffle" else None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ml, bl, ol, fb_mm = C65.compute_writer_loss(op, cache, world, shuffle_rng=srng)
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
                ev = evaluate_dev_worlds_65d(op, cache, dev_worlds)
                sc = dev_selection_score_65d(ev, smoke=smoke)
                rec = dict(
                    step=step + 1,
                    score=sc,
                    role_swap=ev["static_all"]["modes"]["role_swap"]["accuracy"],
                    para_rev=ev["static_all"]["modes"]["para_rev"]["accuracy"],
                    main_r2=ev["static_all"]["health"]["main_novel_R2"],
                    drift_flipped=ev["drift"]["modes"]["drift_flipped"]["accuracy"],
                    drift_kept=ev["drift"]["modes"]["drift_kept"]["accuracy"],
                    drift_r2=ev["drift"]["health"]["main_novel_R2"],
                    scale_ratio=ev["scale_stability"]["drift_to_d8_std_ratio"],
                )
                dev_ckpts[arm].append(rec)
                if sc > best[arm][0]:
                    best[arm] = (sc, step + 1, C65.clone_weights(op), ev)
                print(
                    f"[{'seed2' if second else 'b2'}] {arm:9s} step={step+1}/{steps} "
                    f"score={sc:.4f} swap={rec['role_swap']:.3f} rev={rec['para_rev']:.3f} "
                    f"sR2={rec['main_r2']:+.3f} drift={rec['drift_flipped']:.3f}/{rec['drift_kept']:.3f} "
                    f"dR2={rec['drift_r2']:+.3f} ratio={rec['scale_ratio']:.2f}",
                    flush=True,
                )
    tr_sec = time.perf_counter() - t_tr

    if not second:
        check(shuf_count > 0 and shuf_mismatch_sum / shuf_count > 0.5, "D-shuffle did not shuffle feedback")

    for arm in arms:
        op = ops[arm]
        op.load_state_dict({k: v.to(reader.device) for k, v in best[arm][2].items()}, strict=True)
        op.eval().requires_grad_(False)
        check(
            hashlib.sha256(op.train_mean.detach().cpu().numpy().tobytes()).hexdigest() == mu_sha,
            f"train_mean drifted for {arm}",
        )

    winner = winner_prev if second else max(("D-bind", "H-bind"), key=lambda a: (best[a][0], a == "D-bind"))
    winner_op = ops[winner]
    stab_winner = C65.stability_audit(winner_op, cache, train_worlds[0])

    del cache
    gc.collect()
    torch.cuda.empty_cache()

    fb_ood = C65.eval_feedback_ood_r2(reader, winner_op)
    exam_scores, shock_scores = C65.eval_state_exam(reader, ops, exam)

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
        selection_policy="balanced_6metric_multi_regime_dev_ood_with_scale_bound",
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
        trace["checkpoint_sha256"] = C65.save_weights(root / OP, best[winner][2])
        g6_exam, g6_shock, g6_bytes = C65.eval_char_6gram(exam)
        trace["exam"]["char_6gram_256k"] = g6_exam
        trace["shock"]["char_6gram_256k"] = g6_shock
        trace["char_6gram_bytes"] = g6_bytes
        trace["d_shuffle_mean_mismatch"] = shuf_mismatch_sum / shuf_count
        trace["inference_controls"] = C65.inference_controls(reader, winner_op, exam)

    save(root / (SEED2 if second else B2), trace)


# ---------------- Read-Side L18 ProjectorV3 with Joint (diff, sign) Stratification ----------------
def teacher_examples_65d(reader, rows, vec, c, count, seed, *, smoke=False):
    """Jointly stratify across diff_bucket (small/middle/large) AND sign_bucket (both_pos/both_neg/opposite)."""
    pa, pb = vec[0][1].tolist(), vec[1][1].tolist()
    rng = random.Random(seed)
    nonzero = [i for i, (a, b) in enumerate(zip(pa, pb, strict=True)) if a != b]
    diff_names = ("small_diff", "middle_diff", "large_diff")
    sign_names = ("both_pos", "both_neg", "opposite")

    cells = defaultdict(list)
    by_diff = defaultdict(list)
    by_sign = defaultdict(list)
    for i in nonzero:
        db = C65.diff_bucket(pa[i], pb[i], c)
        sb = C65.sign_bucket(pa[i], pb[i])
        cells[(db, sb)].append(i)
        by_diff[db].append(i)
        by_sign[sb].append(i)

    if len(by_diff) < 3 or len(by_sign) < 3:
        check(smoke, f"full wire split missing strata: diff={ {k: len(v) for k, v in by_diff.items()} } sign={ {k: len(v) for k, v in by_sign.items()} }")

    n_rev = count * 55 // 100
    n_swap = count * 20 // 100
    n_abs = count * 15 // 100
    n_tab = count - (n_rev + n_swap + n_abs)
    schedule = ["reverse"] * n_rev + ["swap"] * n_swap + ["abstain"] * n_abs + ["taboo"] * n_tab
    rng.shuffle(schedule)

    # Balanced 9-cell Latin-square target schedule -> exact 1/3 marginal balance on both diff and sign
    grid = [(diff_names[k % 3], sign_names[(k // 3) % 3]) for k in range(9)]
    targets_ds = [grid[i % 9] for i in range(count)]
    rng.shuffle(targets_ds)

    items = []
    sampled_cells = Counter()
    for style, (db, sb) in zip(schedule, targets_ds, strict=True):
        if cells[(db, sb)]:
            pool = cells[(db, sb)]
            actual_d, actual_s = db, sb
        elif by_sign[sb]:
            pool = by_sign[sb]
            actual_s = sb
            actual_d = None
        elif by_diff[db]:
            pool = by_diff[db]
            actual_d = db
            actual_s = None
        else:
            pool = nonzero
            actual_d = actual_s = None
        i = rng.choice(pool)
        actual_d = actual_d or C65.diff_bucket(pa[i], pb[i], c)
        actual_s = actual_s or C65.sign_bucket(pa[i], pb[i])
        sampled_cells[f"{actual_d}/{actual_s}"] += 1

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
        items.append((prompts, gold, payload, style, actual_d, actual_s, row["id"]))

    stats = dict(
        available_diff={k: len(v) for k, v in by_diff.items()},
        available_sign={k: len(v) for k, v in by_sign.items()},
        available_cells={f"{d}/{s}": len(cells[(d, s)]) for d in diff_names for s in sign_names},
        sampled_cells=dict(sampled_cells),
    )
    return items, stats


def fit_l18_projector_v3(reader, op, plan, smoke):
    extra_n = plan["wire_extra_1diff"]
    train_worlds = [
        writer_world_65d("train", dim, seed, drift=drift, extra_1diff=extra_n)
        for dim, drift, seed in (plan["train"][i] for i in plan["wire_train_idx"])
    ]
    dev_worlds = [
        writer_world_65d("dev_ood", dim, seed, drift=drift, extra_1diff=extra_n)
        for dim, drift, seed in (plan["dev_ood"][i] for i in plan["wire_dev_idx"])
    ]
    rows, vec, _ = C65.wire_examples_from_worlds(reader, op, train_worlds, "wtr")
    drows, dvec, _ = C65.wire_examples_from_worlds(reader, op, dev_worlds, "wdev")
    check({r["world"] for r in rows}.isdisjoint(r["world"] for r in drows), "wire train/dev world overlap")

    cal = C65.calibration_from_train(vec)
    cal["source"] = "65d selected operator train split only"
    dev_range = score_range_summary(torch.cat((dvec[0][1], dvec[1][1])), cal["c"])

    count_tr = 24 if smoke else 800
    count_dv = 12 if smoke else 72
    examples, tr_stats = teacher_examples_65d(reader, rows, vec, cal["c"], count_tr, SEED + 511, smoke=smoke)
    heldout, dv_stats = teacher_examples_65d(reader, drows, dvec, cal["c"], count_dv, SEED + 599, smoke=smoke)

    torch.manual_seed(SEED + 520)
    projector = O.ProjectorV3(
        PROJ_MODE, cal["c"], cal["c_z"], cal["alpha"], reader.model.config.hidden_size
    ).to(reader.device)
    prefixes = C65.FrozenPrefixBankL18(reader)
    coach = C65.SuffixCoachL18(reader, prefixes)

    before = C65.relative_injection(reader, projector, rows, vec, coach)
    with torch.no_grad():
        low, high = 0.1 / float(before.min()), 0.3 / float(before.max())
        median_gain = 0.2 / float(before.median())
        gain = min(max(median_gain, low), high) if low <= high else median_gain
        projector.g.mul_(gain)
    initial = C65.relative_injection(reader, projector, rows, vec, coach)
    inj_trace = dict(
        before_gain=C65.distribution(before),
        initial=C65.distribution(initial),
        direction_initial=C65.direction_cosines(projector, vec[0]),
        all_positions_feasible=(low <= high),
    )

    opt = B.optimizer_for(projector, lr=1e-3)
    losses = []
    dev_history = []
    eval_steps = {12, 24} if smoke else {400, 600, 800}
    best_dev, best_step, best_state = float("inf"), 0, None
    start = time.perf_counter()

    for step, (prompts, gold, payload, style, d_stratum, s_stratum, rid) in enumerate(examples):
        lr = 1e-3 * (0.1 + 0.9 * (1.0 + math.cos(math.pi * step / max(1, len(examples) - 1))) / 2.0)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = coach.objective(prompts, gold, projector, payload)
        loss.backward()
        norm = B.gradient_step(projector, opt)
        if (step + 1) % (4 if smoke else 40) == 0 or (step + 1) == len(examples):
            losses.append(dict(
                step=step + 1, mode=style, diff_stratum=d_stratum, sign_stratum=s_stratum,
                loss=float(loss.detach()), grad_norm=norm,
            ))
        if (step + 1) in eval_steps:
            with torch.no_grad():
                dev_m = defaultdict(list)
                for hp, hg, hpay, hst, _, _, _ in heldout:
                    dev_m[hst].append(float(coach.objective(hp, hg, projector, hpay)))
            by_mode = {k: statistics.fmean(v) for k, v in dev_m.items()}
            dloss = statistics.fmean(by_mode.values())
            dev_history.append(dict(step=step + 1, dev_loss=dloss, dev_loss_by_mode=by_mode))
            print(
                f"[b3] L18 ProjectorV3 step={step+1}/{len(examples)} dev_loss={dloss:.4f} "
                f"by_mode={ {k: round(v, 3) for k, v in by_mode.items()} } {time.perf_counter()-start:.1f}s",
                flush=True,
            )
            if dloss < best_dev:
                best_dev = dloss
                best_step = step + 1
                best_state = C65.clone_weights(projector)

    projector.load_state_dict({k: v.to(reader.device) for k, v in best_state.items()}, strict=True)
    projector.eval().requires_grad_(False)
    inj_trace.update(
        final=C65.distribution(C65.relative_injection(reader, projector, rows, vec, coach)),
        direction_final=C65.direction_cosines(projector, vec[0]),
    )
    report = dict(
        layer=INJECT_LAYER,
        mode=PROJ_MODE,
        params=int(sum(p.numel() for p in projector.parameters())),
        steps=len(examples),
        best_step=best_step,
        best_dev_loss=best_dev,
        dev_history=dev_history,
        calibration=cal,
        dev_score_range=dev_range,
        injection=inj_trace,
        train_strata=tr_stats,
        dev_strata=dv_stats,
        sampled_diff=dict(Counter(x[4] for x in examples)),
        sampled_sign=dict(Counter(x[5] for x in examples)),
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


def stage_wiring_65d(root, reader, smoke):
    """Phase 3: Train L18 ProjectorV3 strictly on train split, evaluate all wires & counterfactuals, benchmark & parity."""
    plan, exam = read(root / TRAIN), read(root / PUBLIC)
    b2 = read(root / B2)
    op = C65.load_operator_65c(reader, root, delta=b2["winner_delta"])

    projector, fit_report = fit_l18_projector_v3(reader, op, plan, smoke)
    cal_c = fit_report["calibration"]["c"]
    proj_sha = C65.save_weights(root / PROJECT, C65.clone_weights(projector))
    save(
        root / WIRE_META,
        dict(
            winner=b2["winner"],
            winner_delta=b2["winner_delta"],
            layer=INJECT_LAYER,
            mode=PROJ_MODE,
            c=cal_c,
            c_z=fit_report["calibration"]["c_z"],
            alpha=fit_report["calibration"]["alpha"],
        ),
    )

    base_rows = [dict(r, eval_group="exam") for r in exam["cases"]]
    rng_sw = random.Random(SEED + 610)
    m1_rows = [r for r in exam["cases"] if r["bank"] == "M1_clean_static"]
    m5_rows = [r for r in exam["cases"] if r["bank"] == "M5_role_swap"]
    sw_src = (m1_rows[:2] + m5_rows[:2]) if smoke else (rng_sw.sample(m1_rows, 64) + rng_sw.sample(m5_rows, 64))
    swap_rows = [
        dict(DG.swap_options(r), id=r["id"] + "/swap", source=r["id"], eval_group="swap")
        for r in sw_src
    ]

    decoy_worlds = {}
    decoy_dev_specs = plan["dev_ood"][: (4 if smoke else 16)]
    for di, (dim, drift, seed) in enumerate(decoy_dev_specs):
        dw = writer_world_65d("dev_ood", dim, seed, drift=drift)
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
    states, vectors = C65.compute_exam_states_and_readouts(reader, op, exam, decoy_worlds, all_rows)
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
            strata=[C65.diff_bucket(a_sc, b_sc, cal_c), C65.sign_bucket(a_sc, b_sc)],
            answers={},
        ))

    # Log |s|/c and |s_eff| range statistics on sealed banks
    exam_recs = [r for r in records if r["eval_group"] == "exam"]
    sealed_range = {}
    for gname, filt in (
        ("state_all", lambda r: r["bank"] in STATE_BANKS),
        ("state_orig", lambda r: r["bank"] in ORIG_STATE_BANKS),
        ("state_anti_shortcut", lambda r: r["bank"] in ANTI_SHORTCUT_BANKS),
        *((b, lambda r, bb=b: r["bank"] == bb) for b in STATE_BANKS),
    ):
        vals = [x for r in exam_recs if filt(r) for x in r["scores"]]
        if vals:
            sealed_range[gname] = score_range_summary(torch.tensor(vals, dtype=torch.float32), cal_c)

    # 1) L18 ProjectorV3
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
    print(f"[b3] L18_ProjectorV3 evaluated {len(all_rows)} cases in {time.perf_counter()-t_w:.1f}s", flush=True)

    # 2) E-int-neutral & E-int-neutral-meta
    e_prompts = []
    for i, (r, rec) in enumerate(zip(all_rows, records, strict=True)):
        ia, ib = rec["integer_scores"]
        n_turns = 0 if r["empty"] else all_worlds_len[r["world"]]
        e_prompts.append((
            "E-int-neutral", i,
            reader.prompt(r["q"], f"历史经验记录的预期评分：方案甲 {ia} 分，方案乙 {ib} 分。"),
        ))
        e_prompts.append((
            "E-int-neutral-meta", i,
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

    # 3) zero_mem on primary exam cases
    z_prompts = [(i, reader.prompt(r["q"])) for i, r in enumerate(all_rows) if r["eval_group"] == "exam"]
    for batch in old.chunks(sorted(z_prompts, key=lambda x: len(x[1])), 24):
        out, _ = DG.generate(reader, [x[1] for x in batch], layer=INJECT_LAYER)
        for (i, _), ans in zip(batch, out, strict=True):
            records[i]["answers"]["zero_mem"] = ans

    # 4) full_off baseline on M1_clean_static & M4_drift first8
    t_f = time.perf_counter()
    for i, r in enumerate(all_rows):
        if r["eval_group"] == "exam" and (
            r["bank"] == "M1_clean_static" or (r["bank"] == "M4_drift" and r.get("first8", False))
        ):
            ctx = "\n".join(x + y for x, y in exam["worlds"][r["world"]])
            out, _ = DG.generate(reader, [reader.prompt(r["q"], ctx)], layer=INJECT_LAYER)
            records[i]["answers"]["full_off"] = out[0]
    print(f"[b3] full_off baseline finished in {time.perf_counter()-t_f:.1f}s", flush=True)

    # 5) Hot/Cold parity jobs (14 banks)
    jobs = C65.parity_selection(exam)
    parity_states = {
        r["id"]: (op.initial(1, "cpu")[0].contiguous().clone() if r["empty"] else states[r["world"]].cpu().contiguous().clone())
        for r in jobs
    }
    hot_ev, hot_tensors = C65.run_parity_jobs(reader, op, projector, jobs, parity_states)
    save(root / PARITY_JOBS, jobs)
    C65.save_file(parity_states, root / STATES)
    C65.save_file(hot_tensors, root / HOT)

    # 6) Real batch=1 latency & serialized bytes benchmark
    profile = C65.benchmark_latency(reader, op, projector, exam, cal_c)

    save(
        root / B3,
        dict(
            fit=fit_report,
            projector_sha256=proj_sha,
            sealed_score_range=sealed_range,
            records=records,
            hot=hot_ev,
            profile=profile,
            counts=dict(Counter(r["eval_group"] for r in all_rows)),
        ),
    )


def cold_verify_65d(root, reader):
    """Fresh subprocess cold reload for ProjectorV3 + ExperienceOperator65c."""
    meta = read(root / WIRE_META)
    jobs = read(root / PARITY_JOBS)
    op = C65.load_operator_65c(reader, root, delta=meta["winner_delta"])
    projector = O.ProjectorV3(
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
    predictions, tensors = C65.run_parity_jobs(reader, op, projector, jobs, states)
    C65.save_file(tensors, root / COLD)
    save(
        root / "cold.json",
        dict(
            predictions=predictions,
            zero_max_abs=0.0,
            controls=C65.adapter_4interface_trial(op, reader.device),
        ),
    )


def report_metrics_65d(table, b1, b2, b3, seed2, cold, labels, compare=C65.paired_bootstrap):
    res = C65.report_metrics(table, b1, b2, b3, seed2, cold, labels, compare=compare)
    res["dev_score_range"] = b3["fit"]["dev_score_range"]
    res["sealed_score_range"] = b3["sealed_score_range"]
    res["projector_mode"] = PROJ_MODE
    return res


def score(root, protocol):
    check(protocol["upstream"] == seals(), "upstream seals changed")
    exam, labels = read(root / PUBLIC), read(root / LABELS)
    b1, b2, b3, seed2 = (read(root / name) for name in (B1, B2, B3, SEED2))
    table = C65.case_table(
        exam, labels, b2["exam"], {"seed2": seed2["exam"][b2["winner"]]},
        b3["records"], B.historical_hits(),
    )
    result = report_metrics_65d(table, b1, b2, b3, seed2, C65.exact_cold(root, b3), labels)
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
                raise PermissionError(f"65d:{phase}: blind local artifact {name}")
        elif (
            "private" in {x.casefold() for x in path.parts}
            or path.is_relative_to(RUNS)
            or path.is_relative_to(CACHE_RUNS)
            or path.is_relative_to(E.UP / "runs")
        ):
            raise PermissionError(f"65d:{phase}: blind upstream boundary {path.name}")

    sys.addaudithook(fence)
    probes = [
        root / LABELS,
        root / HOT,
        root / "case_scores.json",
        root / "private/extra.json",
        old.SOURCE63 / S.GOLD,
        old.SOURCE64 / S.PUB,
        C65.OLD65B / B.LABELS,
        OLD65C / LABELS,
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
        return 11
    if phase == "b1_stability_check":
        return 9
    if phase in VISIBLE:
        return 8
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
            reader = C65.make_reader()
            before = reader.base_before
            if phase == "b1_stability_check":
                C65.b1_stability_check(root, reader, smoke)
            elif phase in ("b2_train_eval", "b4_seed2"):
                train_write_arms_65d(root, reader, smoke, second=(phase == "b4_seed2"))
            elif phase == "b3_wire_eval":
                stage_wiring_65d(root, reader, smoke)
            else:
                cold_verify_65d(root, reader)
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

    default_dir = (CACHE_RUNS / "4B-65d-smoke") if args.smoke else (RUNS / "4B-65d-full")
    root = (args.run_dir or default_dir).resolve()
    for protected in (old.SOURCE63, old.SOURCE64, B.OLD65, C65.OLD65B, OLD65C, C65.GATEV3, D.MODEL, E.UP):
        check(not root.is_relative_to(protected.resolve()), "protected output location")
    if root.is_relative_to(RUNS):
        check(root.parent == RUNS and root.name.startswith("4B-65d-"), "run directory namespace")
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
    print(f"4B-65d complete phases={len(PHASES)} stage_seconds={total:.2f} peak_gib={peak_all:.3f}", flush=True)


if __name__ == "__main__":
    main()
