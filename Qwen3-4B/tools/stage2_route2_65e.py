"""Local 4B-65e-full experiment: surgical read-side L18 ProjectorV3 training fix on frozen pinned 65d D-bind write operator."""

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

import torch
from safetensors.torch import load_file

import exp_operator_65d as O
import stage2_route2_65b as B
import stage2_route2_65c as C65
import stage2_route2_65c_diag as DG
import stage2_route2_65d as D65

old, S, E, D = B.old, B.S, B.E, B.D
check, read, save, sha = B.check, B.read, B.save, B.sha
BASE, RUNS, CHOICES, RATING_SCALE = B.BASE, B.RUNS, B.CHOICES, B.RATING_SCALE
ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
CACHE_RUNS = (PROJECT_ROOT / ".cache" / "experiments" / "runs").resolve()

OLD65D = RUNS / "4B-65d-full"
PIN65D = "b7b11680ea25989bc20f945d12542af58a1d376e8d5aa233777faeeda9839034"
PIN_OP65D_WEIGHTS = "37a0f1dee13ff7f074d9173fb44dcb40c4ef43b0b2d45092df25454e57c73244"

SEED = 653601
DRAWS = C65.DRAWS
INJECT_LAYER = C65.INJECT_LAYER
PROJ_MODE = D65.PROJ_MODE

STATE_BANKS = C65.STATE_BANKS
ORIG_STATE_BANKS = C65.ORIG_STATE_BANKS
ANTI_SHORTCUT_BANKS = C65.ANTI_SHORTCUT_BANKS
CF_BANKS = C65.CF_BANKS
BANKS = C65.BANKS

PHASES = ("prepare", "b3_wire_eval", "cold_verify", "score")
LIMITS = dict(b3_wire_eval=35, cold_verify=10)

PUBLIC, LABELS, TRAIN = C65.PUBLIC, C65.LABELS, C65.TRAIN
B3 = C65.B3
PROJECT, WIRE_META = C65.PROJECT, C65.WIRE_META
STATES, PARITY_JOBS, HOT, COLD = C65.STATES, C65.PARITY_JOBS, C65.HOT, C65.COLD

FILES = {
    "prepare": ("protocol.json", PUBLIC, LABELS, TRAIN),
    "b3_wire_eval": (B3, PROJECT, WIRE_META, STATES, PARITY_JOBS, HOT),
    "cold_verify": ("cold.json", COLD),
    "score": ("case_scores.json", "result.json"),
}
VISIBLE = {
    "b3_wire_eval": {TRAIN, PUBLIC},
    "cold_verify": {PUBLIC, PROJECT, WIRE_META, STATES, PARITY_JOBS},
}

MODES_5 = ("fwd_rev", "reverse_swap", "forward_swap", "abstain", "taboo")
MODE_QUOTAS = (("fwd_rev", 35), ("reverse_swap", 20), ("forward_swap", 20), ("abstain", 15), ("taboo", 10))


def seals():
    check(sha(OLD65D / "score.manifest.json") == PIN65D, "65d final manifest seal")
    check(sha(OLD65D / C65.OP) == PIN_OP65D_WEIGHTS, "65d selected D-bind weights seal")
    return D65.seals() | {
        "65d": D65.chain(OLD65D, D65.PHASES),
        "65d_selected_op": PIN_OP65D_WEIGHTS,
    }


def scripts():
    names = (
        "exp_operator_65c",
        "exp_operator_65d",
        "stage2_route2_65c",
        "stage2_route2_65d",
        "stage2_route2_65e",
        "audit_stage2_route2_65e",
        "exp_operator_65b",
        "stage2_route2_65b",
        "stage2_route2_65c_diag",
        "memory_interface_64",
    )
    return {name: sha(ROOT / (name + ".py")) for name in names}


def prepare(root, smoke):
    upstream = seals()
    exam, labels = C65.exam_material(smoke)
    if not smoke:
        up65d_exam = read(OLD65D / PUBLIC)
        up65d_labels = read(OLD65D / LABELS)
        check(
            json.dumps(exam, ensure_ascii=False) == json.dumps(up65d_exam, ensure_ascii=False)
            and json.dumps(labels, ensure_ascii=False) == json.dumps(up65d_labels, ensure_ascii=False),
            "65e sealed exam/labels diverged from pinned 4B-65d-full",
        )
    solved = sum(B.analytic(row, labels[row["id"]]) == labels[row["id"]]["answer"] for row in exam["cases"])
    check(solved == len(exam["cases"]), "prepare analytic exactness")

    plan = D65.training_plan_65d(smoke)
    if not smoke:
        check(
            json.dumps(plan, ensure_ascii=False) == json.dumps(read(OLD65D / TRAIN), ensure_ascii=False),
            "65e train_dev plan diverged from pinned 4B-65d-full",
        )
    report = D65.leakage_check_65d(exam, plan)

    b2_65d = read(OLD65D / C65.B2)
    check(b2_65d["winner"] == "D-bind" and b2_65d["winner_delta"] is True, "expected pinned D-bind winner from 65d")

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
            experiment="4B-65e-full",
            smoke=smoke,
            base=BASE,
            upstream=upstream,
            scripts=scripts(),
            leakage=report,
            draws=DRAWS,
            seed=SEED,
            inject_layer=INJECT_LAYER,
            projector_mode=PROJ_MODE,
            pinned_winner=b2_65d["winner"],
            pinned_winner_delta=b2_65d["winner_delta"],
            pinned_selected_op_sha256=PIN_OP65D_WEIGHTS,
            state_shape=list(O.STATE_SHAPE),
            state_bytes=O.STATE_BYTES,
            t1_sealed_63d_sha256=t1_sha,
            analytic=dict(passed=solved, total=len(labels)),
            counts=dict(Counter(r["bank"] for r in exam["cases"])),
        ),
    )


def load_pinned_operator(reader):
    op_path = OLD65D / C65.OP
    check(sha(op_path) == PIN_OP65D_WEIGHTS, "pinned 65d selected operator SHA-256 mismatch")
    weights = load_file(str(op_path))
    mu = weights["train_mean"].clone()
    op = O.ExperienceOperator65c(mu, delta=True, seed=653211).to(reader.device)
    op.load_state_dict({k: v.to(reader.device) for k, v in weights.items()}, strict=True)
    return op.eval().requires_grad_(False)


@torch.no_grad()
def build_within_world_option_bank(reader, op, worlds, prefix_tag):
    """Roll out frozen operator on worlds and store unique option vectors + rich within-world distinct pairs."""
    cfg_texts = [
        t for w in worlds
        for t in ([r["text"] for r in w["history"]] + [x for q in w["queries"] for x in q["texts"]])
    ]
    fb_texts = [t for w in worlds for stream in w["feedback"] for t in stream]
    cache = C65.FastLayerCache(reader, config_texts=cfg_texts, feedback_texts=fb_texts)

    options = []        # list of dicts: spec, config, group, wid, split, dim
    opt_e = []          # list of (2048,) tensors on CPU
    orig_pairs = []     # (idx_a, idx_b, orig_q_id, is_orig)
    by_wsg = defaultdict(list)  # (wid, group) -> list of option indices

    for wi, w in enumerate(worlds):
        enc = C65.encode_world_raw(op, cache, w)
        ro = C65.rollout_damped(op, enc)
        readout = ro["readout"].view(2, len(w["queries"]), 2, O.FEATURES)
        for side in range(2):
            wid = f"{prefix_tag}_{wi}_{side}"
            seen_spec = {}
            for qi, q in enumerate(w["queries"]):
                g = q["group"]
                pair_ix = []
                for opt_j in (0, 1):
                    sp = q["specs"][opt_j]
                    key = (g, sp)
                    if key not in seen_spec:
                        idx = len(options)
                        seen_spec[key] = idx
                        options.append(dict(
                            spec=sp,
                            config=q["texts"][opt_j],
                            group=g,
                            wid=wid,
                            split=w["split"],
                            dim=w["dim"],
                        ))
                        opt_e.append(readout[side, qi, opt_j].cpu())
                        by_wsg[(wid, g)].append(idx)
                    pair_ix.append(seen_spec[key])
                orig_pairs.append((pair_ix[0], pair_ix[1], f"{wid}/orig_q{qi}", True))

    e_all = torch.stack(opt_e, dim=0).to(reader.device)
    vec_all = C65.option_tuple(op, e_all)
    scores = vec_all[1].tolist()

    # Build all unique unordered within-world same-group pairs (preserving original pairs first)
    all_pairs = []
    seen_pair = set()
    for ia, ib, pid, is_orig in orig_pairs:
        if options[ia]["spec"] == options[ib]["spec"]:
            continue
        if abs(scores[ia] - scores[ib]) < 1e-4:
            continue
        canon = (min(ia, ib), max(ia, ib))
        if canon not in seen_pair:
            seen_pair.add(canon)
            all_pairs.append((ia, ib, pid, is_orig))

    for (wid, g), idxs in sorted(by_wsg.items()):
        m = len(idxs)
        for p in range(m):
            ia = idxs[p]
            for q in range(p + 1, m):
                ib = idxs[q]
                if options[ia]["spec"] == options[ib]["spec"]:
                    continue
                if abs(scores[ia] - scores[ib]) < 1e-4:
                    continue
                canon = (min(ia, ib), max(ia, ib))
                if canon not in seen_pair:
                    seen_pair.add(canon)
                    all_pairs.append((ia, ib, f"{wid}/g{g}_{ia}_{ib}", False))

    del cache
    gc.collect()
    return dict(options=options, vec_all=vec_all, scores=scores, pairs=all_pairs)


def calibration_from_options(vec_all):
    es, scores, z = vec_all
    c = float(scores.std(unbiased=False))
    raw_c_z = z.std(dim=0, unbiased=False)
    positive = raw_c_z[raw_c_z > 0]
    floor = max(0.05, 0.2 * float(positive.median())) if len(positive) else 0.05
    c_z = raw_c_z.clamp_min(floor)
    norm = float(O.smooth_norm(es).median())
    check(c > 1e-6 and norm > 0, "degenerate train calibration")
    return dict(
        c=c,
        c_z=c_z.tolist(),
        c_z_before_floor=raw_c_z.tolist(),
        c_z_floor=floor,
        c_z_clipped=int((raw_c_z < floor).sum()),
        alpha=math.atanh(0.85) / norm,
        nonempty_norm_median=norm,
        source="65e pinned D-bind train unique options only",
        options=len(scores),
    )


def make_pair_row(bank, ia, ib, pid):
    oa, ob = bank["options"][ia], bank["options"][ib]
    return dict(
        id=pid,
        world=oa["wid"],
        a=oa["spec"],
        b=ob["spec"],
        configs=[oa["config"], ob["config"]],
        q=B.question(oa["spec"], ob["spec"], "forward"),
        instruction="forward",
        empty=False,
        dim=oa["dim"],
    )


def build_symmetric_examples(reader, bank, c, count, seed, *, smoke=False, min_cell_count=30, max_reuse_target=2):
    """Build non-repeating stratified examples (40% both_pos, 40% both_neg, 20% opposite) with exact 50/50 A/B balance."""
    scores = bank["scores"]
    vec_all = bank["vec_all"]
    rng = random.Random(seed)
    diff_names = ("small_diff", "middle_diff", "large_diff")
    sign_names = ("both_pos", "both_neg", "opposite")

    # Bucket all distinct pairs by (diff_bucket, sign_bucket)
    cells = defaultdict(list)
    by_diff = defaultdict(list)
    by_sign = defaultdict(list)
    for ia, ib, pid, is_orig in bank["pairs"]:
        sa, sb = scores[ia], scores[ib]
        db = C65.diff_bucket(sa, sb, c)
        sb_tag = C65.sign_bucket(sa, sb)
        rec = (ia, ib, pid, is_orig)
        cells[(db, sb_tag)].append(rec)
        by_diff[db].append(rec)
        by_sign[sb_tag].append(rec)

    # All 8 populated non-degenerate cells (6 same-sign cells + opposite middle/large; small_diff/opposite is geometrically tiny)
    core_cells = (
        ("small_diff", "both_pos"), ("middle_diff", "both_pos"), ("large_diff", "both_pos"),
        ("small_diff", "both_neg"), ("middle_diff", "both_neg"), ("large_diff", "both_neg"),
        ("middle_diff", "opposite"), ("large_diff", "opposite"),
    )
    if not smoke:
        for d_name, s_name in core_cells:
            check(
                len(cells[(d_name, s_name)]) >= min_cell_count,
                f"insufficient unique pairs in core cell {d_name}/{s_name}: {len(cells[(d_name, s_name)])}",
            )

    cell_queues = {}
    for k, lst in cells.items():
        shuffled = list(lst)
        rng.shuffle(shuffled)
        cell_queues[k] = shuffled
    cell_cursor = defaultdict(int)

    # 5-mode schedule: fwd_rev (35%), reverse_swap (20%), forward_swap (20%), abstain (15%), taboo (10%)
    quotas = [count * pct // 100 for _, pct in MODE_QUOTAS[:-1]]
    quotas.append(count - sum(quotas))
    schedule = [m for (m, _), n in zip(MODE_QUOTAS, quotas, strict=True) for _ in range(n)]
    rng.shuffle(schedule)

    # Target cell schedule: 40% both_pos (equal small/middle/large), 40% both_neg (equal small/middle/large),
    # 20% opposite (split across middle/large, plus capped non-repeating small_diff/opposite).
    n_pos = count * 40 // 100
    n_neg = count * 40 // 100
    n_opp = count - n_pos - n_neg
    targets_ds = []
    for s_tag, n_s in (("both_pos", n_pos), ("both_neg", n_neg)):
        for i in range(n_s):
            targets_ds.append((diff_names[i % 3], s_tag))
    n_opp_small = min(len(cells[("small_diff", "opposite")]), n_opp // 6)
    targets_ds.extend([("small_diff", "opposite")] * n_opp_small)
    for i in range(n_opp - n_opp_small):
        targets_ds.append((("middle_diff", "large_diff")[i % 2], "opposite"))
    rng.shuffle(targets_ds)

    # Per-sign orientation parity toggle -> GUARANTEES |n_A - n_B| <= 1 in EVERY sign stratum!
    orient_toggle = defaultdict(int)
    pair_reuse = Counter()
    sampled_cells = Counter()
    ab_balance = defaultdict(lambda: [0, 0])  # sign_tag -> [count(A>B), count(B>A)]

    items = []
    for style, (db, sb_tag) in zip(schedule, targets_ds, strict=True):
        key = (db, sb_tag)
        if not cell_queues.get(key):
            avail = [k for k, q in cell_queues.items() if q and k[1] == sb_tag] or [
                k for k, q in cell_queues.items() if q
            ]
            key = rng.choice(avail)
        qlist = cell_queues[key]
        cur = cell_cursor[key]
        if cur >= len(qlist):
            rng.shuffle(qlist)
            cur = 0
        ia, ib, pid, _ = qlist[cur]
        cell_cursor[key] = cur + 1
        pair_reuse[pid] += 1

        actual_d, actual_s = key
        want_a_wins = (orient_toggle[actual_s] % 2 == 0)
        orient_toggle[actual_s] += 1
        if (scores[ia] > scores[ib]) != want_a_wins:
            ia, ib = ib, ia
        sa, sb = scores[ia], scores[ib]
        sampled_cells[f"{actual_d}/{actual_s}"] += 1
        ab_balance[actual_s][0 if sa > sb else 1] += 1

        row = make_pair_row(bank, ia, ib, pid)
        swaps = style in ("forward_swap", "reverse_swap")
        if style == "fwd_rev":
            pair = [DG.variant(row, "forward"), DG.variant(row, "reverse")]
        elif style == "forward_swap":
            pair = [DG.variant(row, "forward"), DG.variant(DG.swap_options(row), "forward")]
        elif style == "reverse_swap":
            pair = [DG.variant(row, "reverse"), DG.variant(DG.swap_options(row), "reverse")]
        elif style == "abstain":
            pair = [DG.variant(row, "abstain", empty=False), DG.variant(row, "abstain", empty=True)]
        else:
            pair = [DG.variant(row, "taboo_a"), DG.variant(row, "taboo_b")]

        # Build payload (opt_a, opt_b) for batch=2
        opt_a_src = tuple(t[ia:ia + 1] for t in vec_all)
        opt_b_src = tuple(t[ib:ib + 1] for t in vec_all)
        if swaps:
            p_a = tuple(torch.cat((a0, b0), dim=0) for a0, b0 in zip(opt_a_src, opt_b_src, strict=True))
            p_b = tuple(torch.cat((b0, a0), dim=0) for a0, b0 in zip(opt_a_src, opt_b_src, strict=True))
        elif style == "abstain":
            p_a = tuple(torch.cat((a0, torch.zeros_like(a0)), dim=0) for a0 in opt_a_src)
            p_b = tuple(torch.cat((b0, torch.zeros_like(b0)), dim=0) for b0 in opt_b_src)
        else:
            p_a = tuple(torch.cat((a0, a0), dim=0) for a0 in opt_a_src)
            p_b = tuple(torch.cat((b0, b0), dim=0) for b0 in opt_b_src)

        prompts = [DG.reader_prompt(reader, r) for r in pair]
        gold = [
            DG.teacher(pair[0], sa, sb),
            DG.teacher(pair[1], sb, sa) if swaps else DG.teacher(pair[1], sa, sb),
        ]
        items.append((prompts, gold, (p_a, p_b), style, actual_d, actual_s, pid, (sa > sb)))

    max_reuse = max(pair_reuse.values()) if pair_reuse else 0
    if not smoke:
        check(max_reuse <= max_reuse_target, f"pair reuse {max_reuse} exceeded cap {max_reuse_target}")
    stats = dict(
        total_unique_pairs=len(bank["pairs"]),
        unique_pairs_used=len(pair_reuse),
        max_pair_reuse=max_reuse,
        available_diff={k: len(v) for k, v in by_diff.items()},
        available_sign={k: len(v) for k, v in by_sign.items()},
        available_cells={f"{d}/{s}": len(cells[(d, s)]) for d in diff_names for s in sign_names},
        sampled_cells=dict(sampled_cells),
        ab_balance_by_sign=dict(ab_balance),
    )
    return items, stats


@torch.no_grad()
def eval_dev_heldout(reader, projector, coach, heldout):
    """Evaluate BOTH per-mode teacher-forced dev_loss AND per-mode greedy discrete decision accuracy on dev_ood."""
    loss_by_mode = defaultdict(list)
    for prompts, gold, payload, style, _, _, _, _ in heldout:
        loss_by_mode[style].append(float(coach.objective(prompts, gold, projector, payload)))
    by_mode_loss = {k: statistics.fmean(v) for k, v in loss_by_mode.items()}
    mean_loss = statistics.fmean(by_mode_loss.values())

    # Batched greedy decoding across all 2*len(heldout) dev_ood prompts
    flat_prompts = []
    flat_pa = [[], [], []]
    flat_pb = [[], [], []]
    meta = []  # (idx, seq_j, style, d_tag, s_tag, gold_str, a_wins)
    for idx, (prompts, gold, (pa, pb), style, d_tag, s_tag, _, a_wins) in enumerate(heldout):
        for j in (0, 1):
            flat_prompts.append(prompts[j])
            for k in range(3):
                flat_pa[k].append(pa[k][j:j + 1])
                flat_pb[k].append(pb[k][j:j + 1])
            meta.append((idx, j, style, d_tag, s_tag, gold[j], a_wins))
    cat_pa = tuple(torch.cat(x, dim=0) for x in flat_pa)
    cat_pb = tuple(torch.cat(x, dim=0) for x in flat_pb)

    order = sorted(range(len(flat_prompts)), key=lambda i: len(flat_prompts[i]))
    preds = [None] * len(flat_prompts)
    for idxs in old.chunks(order, 24):
        out, _ = DG.generate(
            reader, [flat_prompts[i] for i in idxs], projector,
            DG.subset(cat_pa, idxs), DG.subset(cat_pb, idxs), layer=INJECT_LAYER,
        )
        for i, ans in zip(idxs, out, strict=True):
            preds[i] = B.choice(ans["text"])

    # Aggregate discrete accuracies by mode & sign stratum (strictly on dev_ood!)
    pair_hits = defaultdict(lambda: [0, 0])
    mode_acc = defaultdict(list)
    sign_acc = defaultdict(list)
    sign_a_vs_b = defaultdict(lambda: [0, 0, 0, 0])  # [hit_A, tot_A, hit_B, tot_B]

    for pos, (idx, j, style, d_tag, s_tag, g_str, _) in enumerate(meta):
        hit = int(preds[pos] == g_str)
        pair_hits[idx][j] = hit
        if style == "fwd_rev":
            mode_acc["forward" if j == 0 else "reverse"].append(hit)
            if j == 0:
                sign_acc[s_tag].append(hit)
                st = sign_a_vs_b[s_tag]
                if g_str == CHOICES[0]:
                    st[0] += hit
                    st[1] += 1
                elif g_str == CHOICES[1]:
                    st[2] += hit
                    st[3] += 1
        elif style == "forward_swap":
            mode_acc["forward"].append(hit)
            sign_acc[s_tag].append(hit)
            st = sign_a_vs_b[s_tag]
            if g_str == CHOICES[0]:
                st[0] += hit
                st[1] += 1
            elif g_str == CHOICES[1]:
                st[2] += hit
                st[3] += 1
        elif style == "reverse_swap":
            mode_acc["reverse"].append(hit)
        elif style == "abstain":
            mode_acc["abstain_nonempty" if j == 0 else "abstain_empty"].append(hit)
        elif style == "taboo":
            mode_acc["taboo"].append(hit)

    for idx, (_, _, _, style, _, _, _, _) in enumerate(heldout):
        both = int(pair_hits[idx][0] == 1 and pair_hits[idx][1] == 1)
        if style == "forward_swap":
            mode_acc["forward_swap_both"].append(both)
        elif style == "reverse_swap":
            mode_acc["reverse_swap_both"].append(both)

    acc_summary = {k: statistics.fmean(v) for k, v in mode_acc.items() if v}
    sign_summary = {k: statistics.fmean(v) for k, v in sign_acc.items() if v}
    balance_summary = {
        k: dict(
            acc_A=(v[0] / v[1]) if v[1] else None,
            acc_B=(v[2] / v[3]) if v[3] else None,
            n_A=v[1],
            n_B=v[3],
        )
        for k, v in sign_a_vs_b.items()
    }
    # Equal-capability discrete accuracy across forward, reverse, swap_both, reverse_swap_both, abstain_nonempty, taboo
    core_keys = ("forward", "reverse", "forward_swap_both", "reverse_swap_both", "abstain_nonempty", "taboo")
    present_core = [acc_summary[k] for k in core_keys if k in acc_summary]
    mean_acc = statistics.fmean(present_core)
    # Primary dev selection objective: discrete equal-mode accuracy (immune to single-example CE spikes) - 0.05 * dev_loss
    sel_score = mean_acc - 0.05 * mean_loss
    return dict(
        dev_loss=mean_loss,
        dev_loss_by_mode=by_mode_loss,
        dev_acc=acc_summary,
        dev_mean_acc=mean_acc,
        dev_sign_acc=sign_summary,
        dev_sign_ab_balance=balance_summary,
        dev_select_score=sel_score,
    )


def fit_l18_projector_65e(reader, op, plan, smoke):
    extra_n = plan["wire_extra_1diff"]
    train_worlds = [
        D65.writer_world_65d("train", dim, seed, drift=drift, extra_1diff=extra_n)
        for dim, drift, seed in (plan["train"][i] for i in plan["wire_train_idx"])
    ]
    dev_worlds = [
        D65.writer_world_65d("dev_ood", dim, seed, drift=drift, extra_1diff=extra_n)
        for dim, drift, seed in (plan["dev_ood"][i] for i in plan["wire_dev_idx"])
    ]
    tr_bank = build_within_world_option_bank(reader, op, train_worlds, "etr")
    dv_bank = build_within_world_option_bank(reader, op, dev_worlds, "edv")
    check(
        {o["wid"] for o in tr_bank["options"]}.isdisjoint(o["wid"] for o in dv_bank["options"]),
        "wire train/dev world overlap",
    )

    cal = calibration_from_options(tr_bank["vec_all"])
    dev_range = D65.score_range_summary(dv_bank["vec_all"][1], cal["c"])

    count_tr = 30 if smoke else 800
    count_dv = 15 if smoke else 160
    examples, tr_stats = build_symmetric_examples(
        reader, tr_bank, cal["c"], count_tr, SEED + 511, smoke=smoke, min_cell_count=30, max_reuse_target=2
    )
    heldout, dv_stats = build_symmetric_examples(
        reader, dv_bank, cal["c"], count_dv, SEED + 599, smoke=smoke, min_cell_count=5, max_reuse_target=4
    )

    torch.manual_seed(SEED + 520)
    projector = O.ProjectorV3(
        PROJ_MODE, cal["c"], cal["c_z"], cal["alpha"], reader.model.config.hidden_size
    ).to(reader.device)
    prefixes = C65.FrozenPrefixBankL18(reader)
    coach = C65.SuffixCoachL18(reader, prefixes)

    # Initial gain calibration to [0.1, 0.3] relative residual injection norm
    sample_rows = [make_pair_row(tr_bank, ia, ib, pid) for ia, ib, pid, _ in tr_bank["pairs"][:32]]
    ia_ix = [ia for ia, _, _, _ in tr_bank["pairs"][:32]]
    ib_ix = [ib for _, ib, _, _ in tr_bank["pairs"][:32]]
    sample_vec = (DG.subset(tr_bank["vec_all"], ia_ix), DG.subset(tr_bank["vec_all"], ib_ix))
    before = C65.relative_injection(reader, projector, sample_rows, sample_vec, coach)
    with torch.no_grad():
        low, high = 0.1 / float(before.min()), 0.3 / float(before.max())
        median_gain = 0.2 / float(before.median())
        gain = min(max(median_gain, low), high) if low <= high else median_gain
        projector.g.mul_(gain)
    initial = C65.relative_injection(reader, projector, sample_rows, sample_vec, coach)
    inj_trace = dict(
        before_gain=C65.distribution(before),
        initial=C65.distribution(initial),
        direction_initial=C65.direction_cosines(projector, sample_vec[0]),
        all_positions_feasible=(low <= high),
    )

    opt = B.optimizer_for(projector, lr=1e-3)
    losses = []
    dev_history = []
    # Evaluate strictly inside cooled final LR window (lr <= 0.10 * lr_max)
    eval_steps = {20, 30} if smoke else {680, 740, 800}
    best_score, best_step, best_state, best_dev_rec = -1e9, 0, None, None
    start = time.perf_counter()

    for step, (prompts, gold, payload, style, d_stratum, s_stratum, pid, _) in enumerate(examples):
        # Clean cosine cooldown from 1e-3 down to 0.05 * 1e-3 (5e-5)
        lr = 1e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, len(examples) - 1))))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = coach.objective(prompts, gold, projector, payload)
        loss.backward()
        norm = B.gradient_step(projector, opt)
        if (step + 1) % (5 if smoke else 40) == 0 or (step + 1) == len(examples):
            losses.append(dict(
                step=step + 1, lr=lr, mode=style, diff_stratum=d_stratum, sign_stratum=s_stratum,
                loss=float(loss.detach()), grad_norm=norm,
            ))
        if (step + 1) in eval_steps:
            projector.eval()
            ev = eval_dev_heldout(reader, projector, coach, heldout)
            dcos = C65.direction_cosines(projector, sample_vec[0])
            ev["step"] = step + 1
            ev["lr"] = lr
            ev["direction_cosines"] = dcos
            dev_history.append(ev)
            print(
                f"[b3-65e] step={step+1}/{len(examples)} lr={lr:.1e} dev_score={ev['dev_select_score']:.4f} "
                f"mean_acc={ev['dev_mean_acc']:.3f} loss={ev['dev_loss']:.4f} "
                f"fwd={ev['dev_acc'].get('forward', 0):.3f} rev={ev['dev_acc'].get('reverse', 0):.3f} "
                f"fsw={ev['dev_acc'].get('forward_swap_both', 0):.3f} rsw={ev['dev_acc'].get('reverse_swap_both', 0):.3f} "
                f"abs={ev['dev_acc'].get('abstain_nonempty', 0):.3f} cos={ {k: round(v, 3) for k, v in dcos.items()} } "
                f"{time.perf_counter()-start:.1f}s",
                flush=True,
            )
            if ev["dev_select_score"] > best_score:
                best_score = ev["dev_select_score"]
                best_step = step + 1
                best_state = C65.clone_weights(projector)
                best_dev_rec = ev
            projector.train()

    projector.load_state_dict({k: v.to(reader.device) for k, v in best_state.items()}, strict=True)
    projector.eval().requires_grad_(False)
    inj_trace.update(
        final=C65.distribution(C65.relative_injection(reader, projector, sample_rows, sample_vec, coach)),
        direction_final=C65.direction_cosines(projector, sample_vec[0]),
    )
    report = dict(
        layer=INJECT_LAYER,
        mode=PROJ_MODE,
        params=int(sum(p.numel() for p in projector.parameters())),
        steps=len(examples),
        best_step=best_step,
        best_dev_score=best_score,
        best_dev_loss=best_dev_rec["dev_loss"],
        best_dev_mean_acc=best_dev_rec["dev_mean_acc"],
        selection_policy="cooled_window_dev_ood_equal_mode_acc_minus_0.05_loss",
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
    del prefixes, coach, tr_bank, dv_bank
    gc.collect()
    return projector, report


def stage_wiring_65e(root, reader, smoke):
    """Phase 2: Train L18 ProjectorV3 on pinned 65d D-bind, evaluate all wires & counterfactuals, benchmark & parity."""
    plan, exam = read(root / TRAIN), read(root / PUBLIC)
    proto = read(root / "protocol.json")
    op = load_pinned_operator(reader)

    projector, fit_report = fit_l18_projector_65e(reader, op, plan, smoke)
    cal_c = fit_report["calibration"]["c"]
    proj_sha = C65.save_weights(root / PROJECT, C65.clone_weights(projector))
    save(
        root / WIRE_META,
        dict(
            winner=proto["pinned_winner"],
            winner_delta=proto["pinned_winner_delta"],
            pinned_selected_op_sha256=PIN_OP65D_WEIGHTS,
            layer=INJECT_LAYER,
            mode=PROJ_MODE,
            c=cal_c,
            c_z=fit_report["calibration"]["c_z"],
            alpha=fit_report["calibration"]["alpha"],
        ),
    )

    base_rows = [dict(r, eval_group="exam") for r in exam["cases"]]
    rng_sw = random.Random(C65.SEED + 610)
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
        dw = D65.writer_world_65d("dev_ood", dim, seed, drift=drift)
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
            sealed_range[gname] = D65.score_range_summary(torch.tensor(vals, dtype=torch.float32), cal_c)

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
    print(f"[b3-65e] L18_ProjectorV3 evaluated {len(all_rows)} cases in {time.perf_counter()-t_w:.1f}s", flush=True)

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
    print(f"[b3-65e] E-int-neutral(+meta) evaluated {len(e_prompts)} prompts in {time.perf_counter()-t_e:.1f}s", flush=True)

    # 3) zero_mem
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
    print(f"[b3-65e] full_off baseline finished in {time.perf_counter()-t_f:.1f}s", flush=True)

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


def cold_verify_65e(root, reader):
    """Fresh subprocess cold reload of pinned 65d D-bind + new 65e ProjectorV3 + BF16 states."""
    meta = read(root / WIRE_META)
    jobs = read(root / PARITY_JOBS)
    op = load_pinned_operator(reader)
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


def slice_write_side_for_exam(b2, seed2, exam, labels):
    """Reuse exact pinned 65d write-side evidence; slice cleanly to exam IDs on smoke runs."""
    valid_ids = {r["id"] for r in exam["cases"]}
    m4_ids = {r["id"] for r in exam["cases"] if r["bank"] == "M4_drift"}
    b2_s = dict(b2)
    b2_s["exam"] = {arm: {k: v for k, v in bank.items() if k in valid_ids} for arm, bank in b2["exam"].items()}
    b2_s["shock"] = {arm: {k: v for k, v in bank.items() if k in m4_ids} for arm, bank in b2["shock"].items()}
    ctrl = b2["inference_controls"]
    keep_c = [cid for cid in ctrl["case_ids"] if cid in labels]
    b2_s["inference_controls"] = dict(
        banks=ctrl["banks"],
        case_ids=keep_c,
        original={cid: ctrl["original"][cid] for cid in keep_c},
        clause_order_shuffled={cid: ctrl["clause_order_shuffled"][cid] for cid in keep_c},
        feedback_shuffled={sd: {cid: smap[cid] for cid in keep_c} for sd, smap in ctrl["feedback_shuffled"].items()},
        feedback_sign_flipped={cid: ctrl["feedback_sign_flipped"][cid] for cid in keep_c},
    )
    s2_s = dict(seed2)
    s2_s["exam"] = {arm: {k: v for k, v in bank.items() if k in valid_ids} for arm, bank in seed2["exam"].items()}
    s2_s["shock"] = {arm: {k: v for k, v in bank.items() if k in m4_ids} for arm, bank in seed2["shock"].items()}
    return b2_s, s2_s


def report_metrics_65e(table, b1, b2, b3, seed2, cold, labels, compare=C65.paired_bootstrap):
    res = D65.report_metrics_65d(table, b1, b2, b3, seed2, cold, labels, compare=compare)
    # Add explicit A/B sign-stratum balance diagnostics for L18_P_scalar_rbf
    exam_recs = [r for r in b3["records"] if r["eval_group"] == "exam" and r["bank"] in STATE_BANKS]
    ab_diag = {}
    for tag in ("both_pos", "both_neg", "opposite"):
        sub = [r for r in exam_recs if tag in r["strata"]]
        t_a = [r for r in sub if r["teacher"] == CHOICES[0]]
        t_b = [r for r in sub if r["teacher"] == CHOICES[1]]
        ok_a = sum(B.choice(r["answers"]["L18_P_scalar_rbf"]["text"]) == CHOICES[0] for r in t_a)
        ok_b = sum(B.choice(r["answers"]["L18_P_scalar_rbf"]["text"]) == CHOICES[1] for r in t_b)
        pred_counts = Counter(B.choice(r["answers"]["L18_P_scalar_rbf"]["text"]) for r in sub)
        ab_diag[tag] = dict(
            pred_A=pred_counts.get(CHOICES[0], 0),
            pred_B=pred_counts.get(CHOICES[1], 0),
            follow_when_A=(ok_a / len(t_a)) if t_a else None,
            follow_when_B=(ok_b / len(t_b)) if t_b else None,
            n_A=len(t_a),
            n_B=len(t_b),
        )
    res["l18_sign_ab_balance"] = ab_diag
    res["pinned_write_source"] = "4B-65d-full"
    return res


def score(root, protocol):
    check(protocol["upstream"] == seals(), "upstream seals changed")
    exam, labels = read(root / PUBLIC), read(root / LABELS)
    b1 = read(OLD65D / C65.B1)
    b2_full = read(OLD65D / C65.B2)
    s2_full = read(OLD65D / C65.SEED2)
    b2, seed2 = slice_write_side_for_exam(b2_full, s2_full, exam, labels)
    b3 = read(root / B3)
    table = C65.case_table(
        exam, labels, b2["exam"], {"seed2": seed2["exam"][b2["winner"]]},
        b3["records"], B.historical_hits(),
    )
    result = report_metrics_65e(table, b1, b2, b3, seed2, C65.exact_cold(root, b3), labels)
    check(result["analytic"] == 1.0, "analytic QA errors")
    save(root / "case_scores.json", table)
    save(root / "result.json", result)


# ---------------- Blind-Path Guard & Manifest Chain ----------------
def blind(root, phase):
    includes = VISIBLE[phase] | {"protocol.json", *(p + ".manifest.json" for p in PHASES)}
    outputs = {*FILES[phase], phase + ".manifest.json"}
    pinned_op = (OLD65D / C65.OP).resolve()
    sealing = False

    def fence(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        writing = args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
        if path == pinned_op:
            if writing:
                raise PermissionError(f"65e:{phase}: pinned operator is read-only")
            return
        if path.is_relative_to(root):
            name = path.relative_to(root).as_posix()
            allowed = outputs if writing else (includes | (outputs if sealing else set()))
            if name not in allowed:
                raise PermissionError(f"65e:{phase}: blind local artifact {name}")
        elif (
            "private" in {x.casefold() for x in path.parts}
            or path.is_relative_to(RUNS)
            or path.is_relative_to(CACHE_RUNS)
            or path.is_relative_to(E.UP / "runs")
        ):
            raise PermissionError(f"65e:{phase}: blind upstream boundary {path.name}")

    sys.addaudithook(fence)
    probes = [
        root / LABELS,
        root / HOT,
        root / "case_scores.json",
        root / "private/extra.json",
        old.SOURCE63 / S.GOLD,
        old.SOURCE64 / S.PUB,
        C65.OLD65B / B.LABELS,
        D65.OLD65C / LABELS,
        OLD65D / LABELS,
        OLD65D / B3,
    ]
    if phase == "cold_verify":
        probes.extend([root / B3, root / TRAIN])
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
        return 12
    if phase == "b3_wire_eval":
        return 10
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
            check(torch.cuda.is_available(), "local GPU required")
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.cuda.reset_peak_memory_stats()
            reader = C65.make_reader()
            before = reader.base_before
            if phase == "b3_wire_eval":
                stage_wiring_65e(root, reader, smoke)
            else:
                cold_verify_65e(root, reader)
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

    default_dir = (CACHE_RUNS / "4B-65e-smoke") if args.smoke else (RUNS / "4B-65e-full")
    root = (args.run_dir or default_dir).resolve()
    for protected in (old.SOURCE63, old.SOURCE64, B.OLD65, C65.OLD65B, D65.OLD65C, OLD65D, C65.GATEV3, D.MODEL, E.UP):
        check(not root.is_relative_to(protected.resolve()), "protected output location")
    if root.is_relative_to(RUNS):
        check(root.parent == RUNS and root.name.startswith("4B-65e-"), "run directory namespace")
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
            remaining = (90 * 60) - previous_seconds - (time.perf_counter() - started)
            bound = min(remaining, LIMITS.get(phase, 5) * 60) if not args.smoke else 600
            check(bound > 0, "90 minute experiment deadline")
            subprocess.run(cmd, check=True, timeout=bound)

    total = sum(read(root / (p + ".manifest.json"))["seconds"] for p in PHASES)
    peak_all = max(read(root / (p + ".manifest.json"))["peak_gib"] for p in PHASES)
    print(f"4B-65e complete phases={len(PHASES)} stage_seconds={total:.2f} peak_gib={peak_all:.3f}", flush=True)


if __name__ == "__main__":
    main()
