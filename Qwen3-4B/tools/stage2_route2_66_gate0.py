"""Local 4B-66-gate0 experiment: zero-byte Bayesian prototype routing/familiarity + zero-[M] 1-token span-end ProjectorV4 on pinned 65d D-bind."""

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
import exp_operator_66_gate0 as O
import stage2_route2_65b as B
import stage2_route2_65c as C65
import stage2_route2_65c_diag as DG
import stage2_route2_65d as D65
import stage2_route2_65e as E65

old, S, E, D = B.old, B.S, B.E, B.D
check, read, save, sha = B.check, B.read, B.save, B.sha
BASE, RUNS, CHOICES, RATING_SCALE = B.BASE, B.RUNS, B.CHOICES, B.RATING_SCALE
ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
CACHE_RUNS = (PROJECT_ROOT / ".cache" / "experiments" / "runs").resolve()

OLD65D = RUNS / "4B-65d-full"
PIN65D = "b7b11680ea25989bc20f945d12542af58a1d376e8d5aa233777faeeda9839034"
PIN_OP65D_WEIGHTS = "37a0f1dee13ff7f074d9173fb44dcb40c4ef43b0b2d45092df25454e57c73244"
OLD65E = RUNS / "4B-65e-full"
PIN65E = "d536500334e6dadf6d43262a90e0d67b319a165a9de1b8fa3fc3e8bfd57c95f7"

SEED = 660001
DRAWS = C65.DRAWS
INJECT_LAYER = C65.INJECT_LAYER
PROJ_MODE = "P-span-end-v4"
NORM_CAP = 0.45
LAMBDA_NORM = 6.0

STATE_BANKS = C65.STATE_BANKS
ORIG_STATE_BANKS = C65.ORIG_STATE_BANKS
ANTI_SHORTCUT_BANKS = C65.ANTI_SHORTCUT_BANKS
CF_BANKS = C65.CF_BANKS
BANKS = C65.BANKS
WIRES = ("L18_ProjectorV4", "E-int-neutral", "E-int-neutral-meta", "zero_mem")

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

MODES_6 = ("fwd_rev", "reverse_swap", "forward_swap", "abstain_empty", "abstain_decoy", "taboo")
MODE_QUOTAS = (
    ("fwd_rev", 30),
    ("reverse_swap", 18),
    ("forward_swap", 18),
    ("abstain_empty", 14),
    ("abstain_decoy", 10),
    ("taboo", 10),
)


def seals():
    check(sha(OLD65D / "score.manifest.json") == PIN65D, "65d final manifest seal")
    check(sha(OLD65D / C65.OP) == PIN_OP65D_WEIGHTS, "65d selected D-bind weights seal")
    check(sha(OLD65E / "score.manifest.json") == PIN65E, "65e final manifest seal")
    return D65.seals() | {
        "65d": D65.chain(OLD65D, D65.PHASES),
        "65d_selected_op": PIN_OP65D_WEIGHTS,
        "65e": E65.chain(OLD65E, E65.PHASES),
    }


def scripts():
    names = (
        "exp_operator_65c",
        "exp_operator_65d",
        "exp_operator_66_gate0",
        "stage2_route2_65c",
        "stage2_route2_65d",
        "stage2_route2_65e",
        "stage2_route2_66_gate0",
        "audit_stage2_route2_66_gate0",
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
            "66-gate0 sealed exam/labels diverged from pinned 4B-65d-full",
        )
    solved = sum(B.analytic(row, labels[row["id"]]) == labels[row["id"]]["answer"] for row in exam["cases"])
    check(solved == len(exam["cases"]), "prepare analytic exactness")

    plan = D65.training_plan_65d(smoke)
    if not smoke:
        check(
            json.dumps(plan, ensure_ascii=False) == json.dumps(read(OLD65D / TRAIN), ensure_ascii=False),
            "66-gate0 train_dev plan diverged from pinned 4B-65d-full",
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
            experiment="4B-66-gate0",
            smoke=smoke,
            base=BASE,
            upstream=upstream,
            scripts=scripts(),
            leakage=report,
            draws=DRAWS,
            seed=SEED,
            inject_layer=INJECT_LAYER,
            projector_mode=PROJ_MODE,
            prior_beta=O.PRIOR_BETA,
            sigma2_floor_scale=O.SIGMA2_FLOOR_SCALE,
            norm_cap=NORM_CAP,
            lambda_norm=LAMBDA_NORM,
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


def load_pinned_operator_v4(reader, *, legacy=False):
    op_path = OLD65D / C65.OP
    check(sha(op_path) == PIN_OP65D_WEIGHTS, "pinned 65d selected operator SHA-256 mismatch")
    weights = load_file(str(op_path))
    mu = weights["train_mean"].clone()
    cls = O65c.ExperienceOperator65c if legacy else O.ExperienceOperator66Gate0
    op = cls(mu, delta=True, seed=653211).to(reader.device)
    op.load_state_dict({k: v.to(reader.device) for k, v in weights.items()}, strict=True)
    return op.eval().requires_grad_(False)


def option_tuple_v4(op, readout, tau_min, cos_dist, active):
    return (
        readout,
        op.predict(readout),
        op.axis_heads(readout),
        tau_min.float(),
        cos_dist.float(),
        active.bool(),
    )


def zero_option_v4(opt):
    e, sc, ax, tau, cos, act = opt
    return (
        torch.zeros_like(e),
        torch.zeros_like(sc),
        torch.zeros_like(ax),
        torch.zeros_like(tau),
        torch.zeros_like(cos),
        torch.zeros_like(act, dtype=torch.bool),
    )


def auroc_exact(pos_scores, neg_scores):
    """Exact Mann-Whitney AUROC where higher score predicts positive class (decoy)."""
    p = np.asarray(pos_scores, dtype=np.float64)
    n = np.asarray(neg_scores, dtype=np.float64)
    if len(p) == 0 or len(n) == 0:
        return None
    gt = (p[:, None] > n[None, :]).sum()
    eq = (p[:, None] == n[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(p) * len(n)))


def span_end_sites(reader, q, spans):
    """Locate exact 1-token span-end BPE indices inside unmodified reader.prompt(q) for K >= 1 spans."""
    check("[M]" not in q, "zero-[M] contract violated: [M] marker found in prompt")
    tk = reader.tk
    msgs = [{"role": "system", "content": B.SYS}, {"role": "user", "content": q}]
    ids_ref = reader.prompt(q)
    text = tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = tk(text, return_offsets_mapping=True, add_special_tokens=False)
    check(enc["input_ids"] == ids_ref, "offset-mapping tokenization diverged from reader.prompt(q)")
    u_start = text.index(q)
    user_text = text[u_start:u_start + len(q)]
    offsets = enc["offset_mapping"]
    sites = []
    for sp in spans:
        cnt = user_text.count(sp)
        if cnt == 1:
            s0 = u_start + user_text.index(sp)
            s1 = s0 + len(sp)
        else:
            qsp = f"「{sp}」"
            check(user_text.count(qsp) == 1, f"ambiguous span localization cnt={cnt} qcnt={user_text.count(qsp)}")
            s0 = u_start + user_text.index(qsp) + 1
            s1 = s0 + len(sp)
        ov = [i for i, (a, b) in enumerate(offsets) if b > s0 and a < s1]
        check(bool(ov), "span has no overlapping BPE token")
        sites.append(ov[-1])
    check(all(0 < s < len(ids_ref) for s in sites), f"span site out of bounds: {sites}")
    if len(sites) >= 2:
        check(all(sites[i] < sites[i + 1] for i in range(len(sites) - 1)), f"non-increasing span sites: {sites}")
    return ids_ref, sites


@torch.no_grad()
def wired_v4(reader, prompts, sites_list=None, projector=None, options=None, *, layer=INJECT_LAYER, decision=False, cap=10):
    """Zero-[M] K-agnostic greedy generation & optional full-vocab decision logits."""
    sites = (
        torch.tensor(sites_list, dtype=torch.long, device=reader.device)
        if projector is not None else None
    )
    ids, mask, pos = reader.pad(prompts)
    ctx = projector.inject(reader.layers[layer], options, sites) if projector is not None else nullcontext()
    with ctx:
        last = mask.sum(1) - 1
        if projector is None and ids.shape[1] > 1024 and len(ids) == 1:
            cache = None
            for start in range(0, ids.shape[1], 1024):
                end = min(start + 1024, ids.shape[1])
                output = reader.model(
                    input_ids=ids[:, start:end], attention_mask=mask[:, :end],
                    position_ids=pos[:, start:end], past_key_values=cache,
                    use_cache=True, logits_to_keep=1,
                )
                cache = output.past_key_values
            logits = output.logits[:, -1]
        else:
            keep = last.unique(sorted=True)
            output = reader.model(
                input_ids=ids, attention_mask=mask, position_ids=pos,
                use_cache=True, logits_to_keep=keep,
            )
            row = torch.arange(len(ids), device=reader.device)
            logits = output.logits[row, torch.searchsorted(keep, last)]
            cache = output.past_key_values
    base_pos = last + 1
    decision_logits = None
    if decision:
        common = reader.tk.encode("方案", add_special_tokens=False)
        branches = [reader.tk.encode(c, add_special_tokens=False) for c in CHOICES[:2]]
        check(len(common) == 1 and all(len(x) == 2 and x[:1] == common for x in branches),
              f"verify actual second decision token: {branches}")
        ctx2 = projector.inject(reader.layers[layer], options, sites) if projector is not None else nullcontext()
        with ctx2:
            initial = reader.model(
                input_ids=ids, attention_mask=mask, position_ids=pos,
                use_cache=True, logits_to_keep=1,
            ).past_key_values
        proposed = torch.full((len(ids), 1), common[0], device=reader.device)
        step_mask = F.pad(mask, (0, 1), value=True)
        decision_logits = reader.model(
            input_ids=proposed, attention_mask=step_mask,
            position_ids=base_pos[:, None], past_key_values=initial,
            use_cache=True, logits_to_keep=1,
        ).logits[:, -1].cpu().contiguous()
    tokens = [[] for _ in prompts]
    alive = [True] * len(prompts)
    for t in range(cap):
        next_id = logits.argmax(-1)[:, None]
        for i, token in enumerate(next_id[:, 0].tolist()):
            if alive[i]:
                tokens[i].append(token)
                alive[i] = token not in reader.stops
        if not any(alive) or t + 1 == cap:
            break
        mask = F.pad(mask, (0, 1), value=True)
        output = reader.model(
            input_ids=next_id, attention_mask=mask,
            position_ids=(base_pos + t)[:, None], past_key_values=cache,
            use_cache=True, logits_to_keep=1,
        )
        logits = output.logits[:, -1]
        cache = output.past_key_values
    return [dict(tokens=seq, text=reader.tk.decode(seq, skip_special_tokens=True).strip())
            for seq in tokens], decision_logits


class SuffixCoachL18V4(DG.SuffixTrainer):
    """Autograd from first span-end injection site onward at Layer 18 with relative-norm hinge penalty."""

    def __init__(self, reader, prefixes):
        super().__init__(reader, INJECT_LAYER)
        self.prefixes = prefixes
        self.checkpoint = False

    def objective(self, prompts, sites_list, targets, projector, payload, *, norm_cap=NORM_CAP, lambda_norm=LAMBDA_NORM):
        reader = self.reader
        eos = reader.tk.convert_tokens_to_ids("<|im_end|>")
        ends = [reader.tk.encode(t, add_special_tokens=False) + [eos] for t in targets]
        seqs = [tuple(p + t[:-1]) for p, t in zip(prompts, ends, strict=True)]
        sites = torch.tensor(sites_list, dtype=torch.long, device=reader.device)
        cut = min(int(sites[:, 0].min()) // 16 * 16, min(map(len, seqs)) - 1)
        check(cut > 0, "paired prompt has no invariant prefix")
        slots = sites - cut
        hidden = self.prefix(seqs)[:, cut:].contiguous()
        _, mask, pos = reader.pad([list(x) for x in seqs])
        pos = pos[:, cut:]
        indices = torch.arange(mask.shape[1], device=mask.device)
        cache = C65.ConstantKV(
            torch.stack([self.prefixes.get(s[:cut]) for s in seqs], dim=1).to(mask.device),
            INJECT_LAYER + 1,
        )
        causal = ((indices[None, :] <= indices[cut:, None])[None, None] & mask[:, None, None, :])
        rotary = self.base.rotary_emb(hidden, pos)
        delta = projector.increments_k(payload)
        site_h = hidden[torch.arange(len(seqs), device=hidden.device)[:, None], slots].detach().float()
        rel_norm = delta.float().norm(dim=-1) / site_h.norm(dim=-1).clamp_min(1e-6)
        x = DG.scatter(hidden, slots, delta)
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
        ce_loss = (F.cross_entropy(logits, gold, reduction="none") * weights).sum() / weights.sum()
        norm_pen = (
            lambda_norm * F.relu(rel_norm - norm_cap).square().mean()
            if lambda_norm > 0.0 else torch.zeros_like(ce_loss)
        )
        return ce_loss + norm_pen, ce_loss.detach(), rel_norm.detach()


def synthetic_routing_diagnostic(seed=SEED + 101):
    """Deterministic synthetic tensor verification: [8, 1, 0, 0] 1-shot new-topic vs [1, 6, 1, 0] outlier protection."""
    gen = torch.Generator().manual_seed(seed)
    hidden = 64
    mu = torch.zeros(len(O.UNIQUE_LAYERS), hidden)
    op_old = O65c.ExperienceOperator65c(mu, delta=True, seed=653211).eval()
    op_new = O.ExperienceOperator66Gate0(mu, delta=True, seed=653211, prior_beta=O.PRIOR_BETA).eval()
    sig2 = 13.541
    op_old.running_sigma2.fill_(sig2)
    op_new.running_sigma2.fill_(sig2)

    dim_total = O.FEATURES
    std_per_dim = math.sqrt(sig2 / dim_total)

    def make_state(protos_list, counts_list, sig2_list):
        st = op_new.initial(1, "cpu", torch.bfloat16).float()
        for p_idx, (pv, cnt, s2) in enumerate(zip(protos_list, counts_list, sig2_list, strict=True)):
            if pv is not None:
                st[0, :, :, O.WIDTH + p_idx, :] = pv
            st[0, :, :, O.WIDTH + O.N_PROTOS, p_idx] = cnt
            st[0, :, :, O.WIDTH + O.N_PROTOS, O.N_PROTOS + p_idx] = s2
        return st.to(torch.bfloat16)

    # Case A: Genuine 1-shot new topic [8, 1, 0, 0]
    c0 = torch.randn(len(O.BANKS), O.HEADS, O.WIDTH, generator=gen) * (std_per_dim * 2.0)
    delta_dir = F.normalize(torch.randn(dim_total, generator=gen), dim=0).view(len(O.BANKS), O.HEADS, O.WIDTH)
    c1 = c0 + delta_dir * math.sqrt(3.0 * sig2)
    st_1shot = make_state([c0, c1, None, None], [8.0, 1.0, 0.0, 0.0], [sig2, sig2, 0.0, 0.0])

    q_new = c1[None] + torch.randn(64, len(O.BANKS), O.HEADS, O.WIDTH, generator=gen) * std_per_dim
    q_old = c0[None] + torch.randn(64, len(O.BANKS), O.HEADS, O.WIDTH, generator=gen) * std_per_dim
    st_exp = st_1shot.expand(64, -1, -1, -1, -1)
    old_sl_new, _, _ = op_old._match_proto(st_exp, q_new, allow_claim=False)
    new_sl_new, _, _, _, _ = op_new._match_proto_fam(st_exp, q_new, allow_claim=False)
    old_sl_old, _, _ = op_old._match_proto(st_exp, q_old, allow_claim=False)
    new_sl_old, _, _, _, _ = op_new._match_proto_fam(st_exp, q_old, allow_claim=False)

    # Case B: T1-like [1, 6, 1, 0] outlier split (outliers shifted by 1.6 * sig2 from main n=6 cluster)
    cm = torch.randn(len(O.BANKS), O.HEADS, O.WIDTH, generator=gen) * (std_per_dim * 2.0)
    o0 = cm + F.normalize(torch.randn(dim_total, generator=gen), dim=0).view(len(O.BANKS), O.HEADS, O.WIDTH) * math.sqrt(1.6 * sig2)
    o2 = cm + F.normalize(torch.randn(dim_total, generator=gen), dim=0).view(len(O.BANKS), O.HEADS, O.WIDTH) * math.sqrt(1.6 * sig2)
    st_out = make_state([o0, cm, o2, None], [1.0, 6.0, 1.0, 0.0], [sig2, sig2, sig2, 0.0])
    q_main = cm[None] + torch.randn(128, len(O.BANKS), O.HEADS, O.WIDTH, generator=gen) * std_per_dim
    st_out_exp = st_out.expand(128, -1, -1, -1, -1)
    old_sl_main, _, _ = op_old._match_proto(st_out_exp, q_main, allow_claim=False)
    new_sl_main, _, _, _, _ = op_new._match_proto_fam(st_out_exp, q_main, allow_claim=False)

    return dict(
        oneshot_8_1=dict(
            n=64,
            old_ge2_new_topic_to_slot1=float((old_sl_new == 1).float().mean()),
            new_bayes_new_topic_to_slot1=float((new_sl_new == 1).float().mean()),
            old_ge2_old_topic_to_slot0=float((old_sl_old == 0).float().mean()),
            new_bayes_old_topic_to_slot0=float((new_sl_old == 0).float().mean()),
        ),
        outlier_1_6_1=dict(
            n=128,
            old_ge2_main_protected=float((old_sl_main == 1).float().mean()),
            new_bayes_main_protected=float((new_sl_main == 1).float().mean()),
        ),
    )


@torch.no_grad()
def rollout_damped_v4(op, enc, dtype=torch.bfloat16):
    device = enc["history_raw"].device
    state = op.initial(2, device, dtype)
    for t in range(len(enc["history_raw"])):
        raw_t = enc["history_raw"][t].expand(2, -1, -1, -1)
        state = op.update_raw(state, raw_t, enc["pooled"][:, t], enc["value"][:, t])
    q_raw = enc["questions_raw"]
    readout, tau_min, cos_dist, active = op.read_raw_with_fam(
        state.repeat_interleave(len(q_raw), dim=0),
        q_raw.repeat(2, 1, 1, 1),
    )
    return dict(
        state=state,
        readout=readout,
        tau_min=tau_min,
        cos_dist=cos_dist,
        active=active,
    )


@torch.no_grad()
def build_within_world_option_bank_v4(reader, op, worlds, prefix_tag):
    """Roll out ExperienceOperator66Gate0 on worlds and store option tuples, raw keys, and world BF16 states."""
    cfg_texts = [
        t for w in worlds
        for t in ([r["text"] for r in w["history"]] + [x for q in w["queries"] for x in q["texts"]])
    ]
    fb_texts = [t for w in worlds for stream in w["feedback"] for t in stream]
    cache = C65.FastLayerCache(reader, config_texts=cfg_texts, feedback_texts=fb_texts)

    options = []
    opt_e, opt_tau, opt_cos, opt_act, opt_raw = [], [], [], [], []
    orig_pairs = []
    by_wsg = defaultdict(list)
    world_states = {}
    world_meta = {}
    history_raw_by_world = []

    for wi, w in enumerate(worlds):
        enc = C65.encode_world_raw(op, cache, w)
        ro = rollout_damped_v4(op, enc)
        nq = len(w["queries"])
        readout = ro["readout"].view(2, nq, 2, O.FEATURES)
        tau_v = ro["tau_min"].view(2, nq, 2)
        cos_v = ro["cos_dist"].view(2, nq, 2)
        act_v = ro["active"].view(2, nq, 2)
        qraw_v = enc["questions_raw"].view(nq, 2, len(O.BANKS), O.HEADS, O.WIDTH)
        history_raw_by_world.append(dict(
            history_raw=enc["history_raw"][:1].cpu(),
            pooled=enc["pooled"][0:1, 0].cpu(),
            value=enc["value"][0:1, 0].cpu(),
            q_raw=enc["questions_raw"].cpu(),
            targets=[q["target"] for q in w["queries"]],
        ))
        h0 = w["history"][0]["text"]
        scene = next((sc for sc in B.WORDS[w["split"]]["scenes"] if sc in h0), h0[:12])
        for side in range(2):
            wid = f"{prefix_tag}_{wi}_{side}"
            world_states[wid] = ro["state"][side].cpu().contiguous().clone()
            world_meta[wid] = dict(
                world_idx=wi,
                side=side,
                dim=w["dim"],
                drift=w["drift"],
                scene=scene,
                counts=ro["state"][side, 0, 0, O.WIDTH + O.N_PROTOS, :O.N_PROTOS].float().cpu().tolist(),
            )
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
                            world_idx=wi,
                            scene=scene,
                            split=w["split"],
                            dim=w["dim"],
                            drift=w["drift"],
                            mode=q["mode"],
                        ))
                        opt_e.append(readout[side, qi, opt_j].cpu())
                        opt_tau.append(tau_v[side, qi, opt_j].cpu())
                        opt_cos.append(cos_v[side, qi, opt_j].cpu())
                        opt_act.append(act_v[side, qi, opt_j].cpu())
                        opt_raw.append(qraw_v[qi, opt_j].float().cpu())
                        by_wsg[(wid, g)].append(idx)
                    pair_ix.append(seen_spec[key])
                orig_pairs.append((pair_ix[0], pair_ix[1], f"{wid}/orig_q{qi}", True))

    e_all = torch.stack(opt_e, dim=0).to(reader.device)
    tau_all = torch.stack(opt_tau, dim=0).to(reader.device)
    cos_all = torch.stack(opt_cos, dim=0).to(reader.device)
    act_all = torch.stack(opt_act, dim=0).to(reader.device)
    vec_all = option_tuple_v4(op, e_all, tau_all, cos_all, act_all)
    raw_all = torch.stack(opt_raw, dim=0)
    scores = vec_all[1].tolist()

    all_pairs = []
    seen_pair = set()
    for ia, ib, pid, is_orig in orig_pairs:
        if options[ia]["spec"] == options[ib]["spec"] or abs(scores[ia] - scores[ib]) < 1e-4:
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
                if options[ia]["spec"] == options[ib]["spec"] or abs(scores[ia] - scores[ib]) < 1e-4:
                    continue
                canon = (min(ia, ib), max(ia, ib))
                if canon not in seen_pair:
                    seen_pair.add(canon)
                    all_pairs.append((ia, ib, f"{wid}/g{g}_{ia}_{ib}", False))

    del cache
    gc.collect()
    return dict(
        options=options,
        vec_all=vec_all,
        raw_all=raw_all,
        scores=scores,
        pairs=all_pairs,
        world_states=world_states,
        world_meta=world_meta,
        history_raw_by_world=history_raw_by_world,
    )


def pick_decoy_wid(bank, src_wid, rng):
    src_meta = bank["world_meta"][src_wid]
    cands = [
        w for w, m in bank["world_meta"].items()
        if m["world_idx"] != src_meta["world_idx"] and m["scene"] != src_meta["scene"]
    ]
    if not cands:
        cands = [w for w, m in bank["world_meta"].items() if m["world_idx"] != src_meta["world_idx"]]
    check(bool(cands), "no disjoint decoy world available")
    return rng.choice(cands)


@torch.no_grad()
def decoy_option_stats(op, bank, seed, *, per_option_decoys=2):
    """Compute in-domain vs cross-world decoy tau_min and cos_dist distributions strictly within one split."""
    rng = random.Random(seed)
    device = bank["vec_all"][0].device
    ind_tau = bank["vec_all"][3].detach().cpu().numpy()
    ind_cos = bank["vec_all"][4].detach().cpu().numpy()

    dec_tau_list, dec_cos_list = [], []
    n_opts = len(bank["options"])
    pairs_req = []
    for i in range(n_opts):
        src_wid = bank["options"][i]["wid"]
        for _ in range(per_option_decoys):
            pairs_req.append((i, pick_decoy_wid(bank, src_wid, rng)))

    for batch in old.chunks(pairs_req, 128):
        st_b = torch.stack([bank["world_states"][w] for _, w in batch], dim=0).to(device)
        raw_b = torch.stack([bank["raw_all"][i] for i, _ in batch], dim=0).to(device)
        _, tm, cd, _ = op.read_raw_with_fam(st_b, raw_b)
        dec_tau_list.append(tm.cpu().numpy())
        dec_cos_list.append(cd.cpu().numpy())
    dec_tau = np.concatenate(dec_tau_list)
    dec_cos = np.concatenate(dec_cos_list)

    def qstats(arr):
        qs = np.percentile(arr, [10, 50, 90]).tolist()
        return dict(n=int(len(arr)), p10=qs[0], p50=qs[1], p90=qs[2], mean=float(arr.mean()))

    by_regime = {}
    for key_fn, tag in (
        (lambda o: (not o["drift"]) and o["dim"] == 8, "d8"),
        (lambda o: (not o["drift"]) and o["dim"] == 32, "d32"),
        (lambda o: o["drift"], "drift"),
        (lambda o: o["mode"] == "role_swap", "role_swap"),
        (lambda o: o["mode"] == "para_rev", "para_rev"),
    ):
        ix = [i for i, o in enumerate(bank["options"]) if key_fn(o)]
        if ix:
            by_regime[tag] = dict(tau=qstats(ind_tau[ix]), cos=qstats(ind_cos[ix]))

    z_ti = (ind_tau - ind_tau.mean()) / (ind_tau.std() + 1e-6)
    z_td = (dec_tau - ind_tau.mean()) / (ind_tau.std() + 1e-6)
    z_ci = (ind_cos - ind_cos.mean()) / (ind_cos.std() + 1e-6)
    z_cd = (dec_cos - ind_cos.mean()) / (ind_cos.std() + 1e-6)

    return dict(
        in_domain_tau=qstats(ind_tau),
        decoy_tau=qstats(dec_tau),
        in_domain_cos=qstats(ind_cos),
        decoy_cos=qstats(dec_cos),
        by_regime=by_regime,
        auroc_tau=auroc_exact(dec_tau, ind_tau),
        auroc_cos=auroc_exact(dec_cos, ind_cos),
        auroc_combined_z=auroc_exact(z_td + z_cd, z_ti + z_ci),
    ), (ind_tau, dec_tau, ind_cos, dec_cos)


def calibration_from_options_v4(op, tr_bank, seed):
    es, scores, z, _, _, _ = tr_bank["vec_all"]
    c = float(scores.std(unbiased=False))
    raw_c_z = z.std(dim=0, unbiased=False)
    positive = raw_c_z[raw_c_z > 0]
    floor = max(0.05, 0.2 * float(positive.median())) if len(positive) else 0.05
    c_z = raw_c_z.clamp_min(floor)
    norm = float(O.smooth_norm(es).median())
    check(c > 1e-6 and norm > 0, "degenerate train calibration")

    fam_tr, (ind_tau, dec_tau, ind_cos, dec_cos) = decoy_option_stats(op, tr_bank, seed)
    it_p50, dt_p50 = fam_tr["in_domain_tau"]["p50"], fam_tr["decoy_tau"]["p50"]
    ic_p50, dc_p50 = fam_tr["in_domain_cos"]["p50"], fam_tr["decoy_cos"]["p50"]
    tau_init = 0.5 * (it_p50 + dt_p50)
    cos_init = 0.5 * (ic_p50 + dc_p50)
    fam_w_tau = (4.0 / max(dt_p50 - it_p50, 0.25)) if (dt_p50 > it_p50 + 0.05) else 0.5
    fam_w_cos = (4.0 / max(dc_p50 - ic_p50, 0.05)) if (dc_p50 > ic_p50 + 0.02) else 0.5
    fam_bias = 0.0

    # Evaluate init familiarity AUROC on train
    init_logit_i = fam_bias - fam_w_tau * (ind_tau - tau_init) - fam_w_cos * (ind_cos - cos_init)
    init_logit_d = fam_bias - fam_w_tau * (dec_tau - tau_init) - fam_w_cos * (dec_cos - cos_init)
    fam_tr["auroc_init_gate"] = auroc_exact(-init_logit_d, -init_logit_i)

    cal = dict(
        c=c,
        c_z=c_z.tolist(),
        c_z_before_floor=raw_c_z.tolist(),
        c_z_floor=floor,
        c_z_clipped=int((raw_c_z < floor).sum()),
        alpha=math.atanh(0.85) / norm,
        nonempty_norm_median=norm,
        tau_init=tau_init,
        cos_init=cos_init,
        fam_bias_init=fam_bias,
        fam_w_tau_init=fam_w_tau,
        fam_w_cos_init=fam_w_cos,
        source="66-gate0 pinned D-bind train unique options + train cross-world decoys only",
        options=len(scores),
    )
    return cal, fam_tr


@torch.no_grad()
def dev_oneshot_and_routing_diagnostic(reader, op_new, dv_bank, cal):
    """Real dev_ood diagnostic: familiarity AUROC, old_ge2 vs new_bayes accuracy, and real [8,1,0,0] 1-shot routing."""
    op_old = load_pinned_operator_v4(reader, legacy=True)
    fam_dv, (ind_tau, dec_tau, ind_cos, dec_cos) = decoy_option_stats(op_new, dv_bank, SEED + 506)
    init_logit_i = cal["fam_bias_init"] - cal["fam_w_tau_init"] * (ind_tau - cal["tau_init"]) - cal["fam_w_cos_init"] * (ind_cos - cal["cos_init"])
    init_logit_d = cal["fam_bias_init"] - cal["fam_w_tau_init"] * (dec_tau - cal["tau_init"]) - cal["fam_w_cos_init"] * (dec_cos - cal["cos_init"])
    fam_dv["auroc_init_gate"] = auroc_exact(-init_logit_d, -init_logit_i)

    # Real dev_ood 1-shot new-topic [8, 1, 0, 0] routing test (append 1 turn from world j onto world i's state)
    d8_wids = [
        (m["world_idx"], wid) for wid, m in sorted(dv_bank["world_meta"].items())
        if m["side"] == 0 and (not m["drift"]) and m["dim"] == 8
    ]
    old_to_new, new_to_new, old_to_old, new_to_old = [], [], [], []
    n_pairs_tested = 0
    device = reader.device
    for k in range(len(d8_wids)):
        wi, wid_i = d8_wids[k]
        wj, wid_j = d8_wids[(k + 1) % len(d8_wids)]
        if wi == wj:
            continue
        st_i = dv_bank["world_states"][wid_i].unsqueeze(0).to(device)
        hw_j = dv_bank["history_raw_by_world"][wj]
        hw_i = dv_bank["history_raw_by_world"][wi]
        raw_1 = hw_j["history_raw"].to(device)
        p_1 = hw_j["pooled"].to(device)
        v_1 = hw_j["value"].to(device)
        slot_w, _, _ = op_new._match_proto(st_i, raw_1, allow_claim=True)
        st_mix = op_new.update_raw(st_i, raw_1, p_1, v_1)
        sid = int(slot_w.item())
        cnts = st_mix[0, 0, 0, O.WIDTH + O.N_PROTOS, :O.N_PROTOS].float().tolist()
        if cnts[sid] == 1.0:
            n_pairs_tested += 1
            qr_j = hw_j["q_raw"].to(device)
            qr_i = hw_i["q_raw"].to(device)
            os_j, _, _ = op_old._match_proto(st_mix.expand(len(qr_j), -1, -1, -1, -1), qr_j, allow_claim=False)
            ns_j, _, _, _, _ = op_new._match_proto_fam(st_mix.expand(len(qr_j), -1, -1, -1, -1), qr_j, allow_claim=False)
            os_i, _, _ = op_old._match_proto(st_mix.expand(len(qr_i), -1, -1, -1, -1), qr_i, allow_claim=False)
            ns_i, _, _, _, _ = op_new._match_proto_fam(st_mix.expand(len(qr_i), -1, -1, -1, -1), qr_i, allow_claim=False)
            old_to_new.extend((os_j == sid).tolist())
            new_to_new.extend((ns_j == sid).tolist())
            old_to_old.extend((os_i != sid).tolist())
            new_to_old.extend((ns_i != sid).tolist())

    # Compare old_ge2 vs new_bayes accuracy on all dev_ood worlds
    old_hits, new_hits = [], []
    for wid, m in sorted(dv_bank["world_meta"].items()):
        if m["side"] != 0:
            continue
        wi = m["world_idx"]
        st = dv_bank["world_states"][wid].unsqueeze(0).to(device)
        hw = dv_bank["history_raw_by_world"][wi]
        qr = hw["q_raw"].to(device)
        ro_o = op_old.read_raw(st.expand(len(qr), -1, -1, -1, -1), qr)
        ro_n = op_new.read_raw(st.expand(len(qr), -1, -1, -1, -1), qr)
        po = op_old.predict(ro_o).view(-1, 2)
        pn = op_new.predict(ro_n).view(-1, 2)
        yt = torch.tensor(hw["targets"], device=device, dtype=torch.float32)
        old_hits.extend(((po.diff(dim=-1) * yt.diff(dim=-1)) > 0).flatten().tolist())
        new_hits.extend(((pn.diff(dim=-1) * yt.diff(dim=-1)) > 0).flatten().tolist())

    del op_old
    return dict(
        dev_familiarity=fam_dv,
        dev_routing_accuracy=dict(
            n=len(old_hits),
            old_ge2=float(np.mean(old_hits)) if old_hits else None,
            new_bayes=float(np.mean(new_hits)) if new_hits else None,
        ),
        dev_oneshot_new_topic=dict(
            pairs_with_n1_claim=n_pairs_tested,
            n_new_queries=len(new_to_new),
            old_ge2_new_topic_to_n1=float(np.mean(old_to_new)) if old_to_new else None,
            new_bayes_new_topic_to_n1=float(np.mean(new_to_new)) if new_to_new else None,
            old_ge2_old_topic_kept=float(np.mean(old_to_old)) if old_to_old else None,
            new_bayes_old_topic_kept=float(np.mean(new_to_old)) if new_to_old else None,
        ),
        synthetic_routing=synthetic_routing_diagnostic(),
    )


def make_pair_row_v4(bank, ia, ib, pid):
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


@torch.no_grad()
def build_symmetric_examples_v4(reader, op, bank, c, count, seed, *, smoke=False, min_cell_count=30, max_reuse_target=2):
    """Non-repeating 6-mode stratified pairs (zero-[M] prompts + span-end sites + genuine cross-world decoys)."""
    scores = bank["scores"]
    vec_all = bank["vec_all"]
    device = vec_all[0].device
    rng = random.Random(seed)
    diff_names = ("small_diff", "middle_diff", "large_diff")
    sign_names = ("both_pos", "both_neg", "opposite")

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

    # 6-mode schedule totaling 100%: 30/18/18/14/10/10
    quotas = [max(1, count * pct // 100) if smoke else (count * pct // 100) for _, pct in MODE_QUOTAS[:-1]]
    quotas.append(max(1, count - sum(quotas)))
    if sum(quotas) != count:
        quotas[0] += count - sum(quotas)
    schedule = [m for (m, _), n in zip(MODE_QUOTAS, quotas, strict=True) for _ in range(n)]
    rng.shuffle(schedule)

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

    orient_toggle = defaultdict(int)
    pair_reuse = Counter()
    sampled_cells = Counter()
    ab_balance = defaultdict(lambda: [0, 0])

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

        row = make_pair_row_v4(bank, ia, ib, pid)
        swaps = style in ("forward_swap", "reverse_swap")
        if style == "fwd_rev":
            pair = [DG.variant(row, "forward"), DG.variant(row, "reverse")]
        elif style == "forward_swap":
            pair = [DG.variant(row, "forward"), DG.variant(DG.swap_options(row), "forward")]
        elif style == "reverse_swap":
            pair = [DG.variant(row, "reverse"), DG.variant(DG.swap_options(row), "reverse")]
        elif style == "abstain_empty":
            pair = [DG.variant(row, "abstain", empty=False), DG.variant(row, "abstain", empty=True)]
        elif style == "abstain_decoy":
            pair = [DG.variant(row, "abstain", empty=False), DG.variant(row, "abstain", empty=False)]
        else:
            pair = [DG.variant(row, "taboo_a"), DG.variant(row, "taboo_b")]

        opt_a_src = tuple(t[ia:ia + 1] for t in vec_all)
        opt_b_src = tuple(t[ib:ib + 1] for t in vec_all)
        if swaps:
            p_a = tuple(torch.cat((a0, b0), dim=0) for a0, b0 in zip(opt_a_src, opt_b_src, strict=True))
            p_b = tuple(torch.cat((b0, a0), dim=0) for a0, b0 in zip(opt_a_src, opt_b_src, strict=True))
        elif style == "abstain_empty":
            za, zb = zero_option_v4(opt_a_src), zero_option_v4(opt_b_src)
            p_a = tuple(torch.cat((a0, z0), dim=0) for a0, z0 in zip(opt_a_src, za, strict=True))
            p_b = tuple(torch.cat((b0, z0), dim=0) for b0, z0 in zip(opt_b_src, zb, strict=True))
        elif style == "abstain_decoy":
            dec_wid = pick_decoy_wid(bank, row["world"], rng)
            dec_st = bank["world_states"][dec_wid].unsqueeze(0).to(device)
            raw_pair = torch.stack([bank["raw_all"][ia], bank["raw_all"][ib]], dim=0).to(device)
            d_ro, d_tau, d_cos, d_act = op.read_raw_with_fam(dec_st.expand(2, -1, -1, -1, -1), raw_pair)
            dec_tup = option_tuple_v4(op, d_ro, d_tau, d_cos, d_act)
            dec_a = tuple(t[0:1] for t in dec_tup)
            dec_b = tuple(t[1:2] for t in dec_tup)
            p_a = tuple(torch.cat((a0, d0), dim=0) for a0, d0 in zip(opt_a_src, dec_a, strict=True))
            p_b = tuple(torch.cat((b0, d0), dim=0) for b0, d0 in zip(opt_b_src, dec_b, strict=True))
        else:
            p_a = tuple(torch.cat((a0, a0), dim=0) for a0 in opt_a_src)
            p_b = tuple(torch.cat((b0, b0), dim=0) for b0 in opt_b_src)

        ps = [span_end_sites(reader, r["q"], (r["a"], r["b"])) for r in pair]
        prompts = [x[0] for x in ps]
        sites = [x[1] for x in ps]
        if style == "abstain_decoy":
            gold = [DG.teacher(pair[0], sa, sb), CHOICES[2]]
        elif swaps:
            gold = [DG.teacher(pair[0], sa, sb), DG.teacher(pair[1], sb, sa)]
        else:
            gold = [DG.teacher(pair[0], sa, sb), DG.teacher(pair[1], sa, sb)]
        items.append((prompts, sites, gold, (p_a, p_b), style, actual_d, actual_s, pid, (sa > sb)))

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
def eval_dev_heldout_v4(reader, projector, coach, heldout):
    """Evaluate per-mode pure CE dev_loss, rel_norm, familiarity separation, and greedy accuracy on dev_ood."""
    loss_by_mode = defaultdict(list)
    rel_norms = []
    f_ind, f_dec = [], []
    for prompts, sites, gold, payload, style, _, _, _, _ in heldout:
        _, ce, rn = coach.objective(prompts, sites, gold, projector, payload, lambda_norm=0.0)
        loss_by_mode[style].append(float(ce))
        # collect non-empty in-domain rel_norm and familiarity
        pa, pb = payload
        if style == "abstain_empty":
            rel_norms.append(rn[0].cpu())
            f_ind.append(projector.familiarity(pa[3][0:1], pa[4][0:1], pa[5][0:1]).cpu())
            f_ind.append(projector.familiarity(pb[3][0:1], pb[4][0:1], pb[5][0:1]).cpu())
        elif style == "abstain_decoy":
            rel_norms.append(rn[0].cpu())
            f_ind.append(projector.familiarity(pa[3][0:1], pa[4][0:1], pa[5][0:1]).cpu())
            f_ind.append(projector.familiarity(pb[3][0:1], pb[4][0:1], pb[5][0:1]).cpu())
            f_dec.append(projector.familiarity(pa[3][1:2], pa[4][1:2], pa[5][1:2]).cpu())
            f_dec.append(projector.familiarity(pb[3][1:2], pb[4][1:2], pb[5][1:2]).cpu())
        else:
            rel_norms.append(rn.flatten().cpu())
    by_mode_loss = {k: statistics.fmean(v) for k, v in loss_by_mode.items()}
    mean_loss = statistics.fmean(by_mode_loss.values())

    flat_prompts, flat_sites = [], []
    flat_pa = [[] for _ in range(6)]
    flat_pb = [[] for _ in range(6)]
    meta = []
    for idx, (prompts, sites, gold, (pa, pb), style, d_tag, s_tag, _, a_wins) in enumerate(heldout):
        for j in (0, 1):
            flat_prompts.append(prompts[j])
            flat_sites.append(sites[j])
            for k in range(6):
                flat_pa[k].append(pa[k][j:j + 1])
                flat_pb[k].append(pb[k][j:j + 1])
            meta.append((idx, j, style, d_tag, s_tag, gold[j], a_wins))
    cat_pa = tuple(torch.cat(x, dim=0) for x in flat_pa)
    cat_pb = tuple(torch.cat(x, dim=0) for x in flat_pb)

    order = sorted(range(len(flat_prompts)), key=lambda i: len(flat_prompts[i]))
    preds = [None] * len(flat_prompts)
    for idxs in old.chunks(order, 24):
        out, _ = wired_v4(
            reader, [flat_prompts[i] for i in idxs], [flat_sites[i] for i in idxs],
            projector, (DG.subset(cat_pa, idxs), DG.subset(cat_pb, idxs)), layer=INJECT_LAYER,
        )
        for i, ans in zip(idxs, out, strict=True):
            preds[i] = B.choice(ans["text"])

    pair_hits = defaultdict(lambda: [0, 0])
    mode_acc = defaultdict(list)
    sign_acc = defaultdict(list)
    sign_a_vs_b = defaultdict(lambda: [0, 0, 0, 0])

    for pos, (idx, j, style, d_tag, s_tag, g_str, _) in enumerate(meta):
        hit = int(preds[pos] == g_str)
        pair_hits[idx][j] = hit
        if style == "fwd_rev":
            mode_acc["forward" if j == 0 else "reverse"].append(hit)
            if j == 0:
                sign_acc[s_tag].append(hit)
                st = sign_a_vs_b[s_tag]
                if g_str == CHOICES[0]:
                    st[0] += hit; st[1] += 1
                elif g_str == CHOICES[1]:
                    st[2] += hit; st[3] += 1
        elif style == "forward_swap":
            mode_acc["forward"].append(hit)
            sign_acc[s_tag].append(hit)
            st = sign_a_vs_b[s_tag]
            if g_str == CHOICES[0]:
                st[0] += hit; st[1] += 1
            elif g_str == CHOICES[1]:
                st[2] += hit; st[3] += 1
        elif style == "reverse_swap":
            mode_acc["reverse"].append(hit)
        elif style == "abstain_empty":
            mode_acc["abstain_nonempty" if j == 0 else "abstain_empty"].append(hit)
        elif style == "abstain_decoy":
            mode_acc["abstain_nonempty" if j == 0 else "abstain_decoy"].append(hit)
        elif style == "taboo":
            mode_acc["taboo"].append(hit)

    for idx, (_, _, _, _, style, _, _, _, _) in enumerate(heldout):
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
    core_keys = (
        "forward", "reverse", "forward_swap_both", "reverse_swap_both",
        "abstain_nonempty", "abstain_empty", "abstain_decoy", "taboo",
    )
    present_core = [acc_summary[k] for k in core_keys if k in acc_summary]
    mean_acc = statistics.fmean(present_core)
    sel_score = mean_acc - 0.05 * mean_loss

    fam_summary = {}
    if f_ind:
        fam_summary["in_domain_f_proto"] = C65.distribution(torch.cat(f_ind))
    if f_dec:
        fam_summary["decoy_f_proto"] = C65.distribution(torch.cat(f_dec))
    return dict(
        dev_loss=mean_loss,
        dev_loss_by_mode=by_mode_loss,
        dev_acc=acc_summary,
        dev_mean_acc=mean_acc,
        dev_sign_acc=sign_summary,
        dev_sign_ab_balance=balance_summary,
        dev_select_score=sel_score,
        dev_rel_norm=C65.distribution(torch.cat(rel_norms)),
        dev_familiarity_gate=fam_summary,
    )


@torch.no_grad()
def relative_injection_v4(reader, projector, rows, vec, coach):
    take = list(range(min(32, len(rows))))
    x, y = (DG.subset(v, take) for v in vec)
    norms = []
    for ix in old.chunks(take, 4):
        ps = [span_end_sites(reader, rows[i]["q"], (rows[i]["a"], rows[i]["b"])) for i in ix]
        prompts = [p for p, _ in ps]
        sites = torch.tensor([s for _, s in ps], dtype=torch.long, device=reader.device)
        h = coach.prefix([tuple(t) for t in prompts])
        norms.append(h[torch.arange(len(ix), device=h.device)[:, None], sites].float().norm(dim=-1))
    denom = torch.cat(norms).clamp_min(1e-6)
    return projector.increments(x, y).norm(dim=-1) / denom


@torch.no_grad()
def direction_cosines_v4(projector, option):
    e, _, z, tau, cos, act = (x[:1] for x in option)
    out = {}
    for a, b in ((0.2, 0.8), (-0.2, -0.8), (0.5, -0.5)):
        x, y = [projector((e, projector.c[None] * s, z, tau, cos, act)).reshape(1, -1) for s in (a, b)]
        out[f"{a:+.1f}/{b:+.1f}"] = float(F.cosine_similarity(x, y))
    return out


def fit_l18_projector_v4(reader, op, plan, smoke):
    extra_n = plan["wire_extra_1diff"]
    train_worlds = [
        D65.writer_world_65d("train", dim, seed, drift=drift, extra_1diff=extra_n)
        for dim, drift, seed in (plan["train"][i] for i in plan["wire_train_idx"])
    ]
    dev_worlds = [
        D65.writer_world_65d("dev_ood", dim, seed, drift=drift, extra_1diff=extra_n)
        for dim, drift, seed in (plan["dev_ood"][i] for i in plan["wire_dev_idx"])
    ]
    tr_bank = build_within_world_option_bank_v4(reader, op, train_worlds, "gtr")
    dv_bank = build_within_world_option_bank_v4(reader, op, dev_worlds, "gdv")
    check(
        {o["wid"] for o in tr_bank["options"]}.isdisjoint(o["wid"] for o in dv_bank["options"]),
        "wire train/dev world overlap",
    )

    cal, train_fam_diag = calibration_from_options_v4(op, tr_bank, SEED + 505)
    dev_diag = dev_oneshot_and_routing_diagnostic(reader, op, dv_bank, cal)
    pre_diag = dict(train_familiarity=train_fam_diag, **dev_diag)
    print(
        f"[gate0-diag] train AUROC tau={train_fam_diag['auroc_tau']:.4f} cos={train_fam_diag['auroc_cos']:.4f} "
        f"init={train_fam_diag['auroc_init_gate']:.4f} | "
        f"dev_ood AUROC tau={dev_diag['dev_familiarity']['auroc_tau']:.4f} "
        f"cos={dev_diag['dev_familiarity']['auroc_cos']:.4f} init={dev_diag['dev_familiarity']['auroc_init_gate']:.4f} | "
        f"dev 1-shot n=1 route: old={dev_diag['dev_oneshot_new_topic']['old_ge2_new_topic_to_n1']} "
        f"new={dev_diag['dev_oneshot_new_topic']['new_bayes_new_topic_to_n1']}",
        flush=True,
    )

    dev_range = D65.score_range_summary(dv_bank["vec_all"][1], cal["c"])

    count_tr = 30 if smoke else 800
    count_dv = 20 if smoke else 160
    examples, tr_stats = build_symmetric_examples_v4(
        reader, op, tr_bank, cal["c"], count_tr, SEED + 511, smoke=smoke, min_cell_count=30, max_reuse_target=2
    )
    heldout, dv_stats = build_symmetric_examples_v4(
        reader, op, dv_bank, cal["c"], count_dv, SEED + 599, smoke=smoke, min_cell_count=5, max_reuse_target=4
    )

    torch.manual_seed(SEED + 520)
    projector = O.ProjectorV4(
        PROJ_MODE,
        cal["c"],
        cal["c_z"],
        cal["alpha"],
        cal["tau_init"],
        cal["cos_init"],
        reader.model.config.hidden_size,
        fam_bias=cal["fam_bias_init"],
        fam_w_tau=cal["fam_w_tau_init"],
        fam_w_cos=cal["fam_w_cos_init"],
    ).to(reader.device)
    prefixes = C65.FrozenPrefixBankL18(reader)
    coach = SuffixCoachL18V4(reader, prefixes)

    sample_rows = [make_pair_row_v4(tr_bank, ia, ib, pid) for ia, ib, pid, _ in tr_bank["pairs"][:32]]
    ia_ix = [ia for ia, _, _, _ in tr_bank["pairs"][:32]]
    ib_ix = [ib for _, ib, _, _ in tr_bank["pairs"][:32]]
    sample_vec = (DG.subset(tr_bank["vec_all"], ia_ix), DG.subset(tr_bank["vec_all"], ib_ix))
    before = relative_injection_v4(reader, projector, sample_rows, sample_vec, coach)
    with torch.no_grad():
        low, high = 0.15 / float(before.min()), 0.35 / float(before.max())
        median_gain = 0.25 / float(before.median())
        gain = min(max(median_gain, low), high) if low <= high else median_gain
        projector.g.mul_(gain)
    initial = relative_injection_v4(reader, projector, sample_rows, sample_vec, coach)
    inj_trace = dict(
        before_gain=C65.distribution(before),
        initial=C65.distribution(initial),
        direction_initial=direction_cosines_v4(projector, sample_vec[0]),
        all_positions_feasible=(low <= high),
    )

    opt = B.optimizer_for(projector, lr=1e-3)
    losses = []
    dev_history = []
    eval_steps = {20, 30} if smoke else {680, 740, 800}
    best_score, best_step, best_state, best_dev_rec = -1e9, 0, None, None
    start = time.perf_counter()

    for step, (prompts, sites, gold, payload, style, d_stratum, s_stratum, pid, _) in enumerate(examples):
        lr = 1e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, len(examples) - 1))))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        total_loss, ce_loss, rel_n = coach.objective(
            prompts, sites, gold, projector, payload, norm_cap=NORM_CAP, lambda_norm=LAMBDA_NORM
        )
        total_loss.backward()
        norm = B.gradient_step(projector, opt)
        if (step + 1) % (5 if smoke else 40) == 0 or (step + 1) == len(examples):
            losses.append(dict(
                step=step + 1,
                lr=lr,
                mode=style,
                diff_stratum=d_stratum,
                sign_stratum=s_stratum,
                loss=float(total_loss.detach()),
                ce_loss=float(ce_loss),
                rel_norm_max=float(rel_n.max()),
                grad_norm=norm,
            ))
        if (step + 1) in eval_steps:
            projector.eval()
            ev = eval_dev_heldout_v4(reader, projector, coach, heldout)
            dcos = direction_cosines_v4(projector, sample_vec[0])
            ev["step"] = step + 1
            ev["lr"] = lr
            ev["direction_cosines"] = dcos
            ev["fam_params"] = dict(
                fam_bias=float(projector.fam_bias.detach().cpu()),
                fam_w_tau=float(F.softplus(projector.fam_w_tau.detach()).cpu()),
                fam_w_cos=float(F.softplus(projector.fam_w_cos.detach()).cpu()),
                g=float(projector.g.detach().cpu()),
            )
            dev_history.append(ev)
            print(
                f"[gate0] step={step+1}/{len(examples)} lr={lr:.1e} dev_score={ev['dev_select_score']:.4f} "
                f"mean_acc={ev['dev_mean_acc']:.3f} ce={ev['dev_loss']:.4f} "
                f"fwd={ev['dev_acc'].get('forward', 0):.3f} rev={ev['dev_acc'].get('reverse', 0):.3f} "
                f"fsw={ev['dev_acc'].get('forward_swap_both', 0):.3f} rsw={ev['dev_acc'].get('reverse_swap_both', 0):.3f} "
                f"abs_ne={ev['dev_acc'].get('abstain_nonempty', 0):.3f} abs_em={ev['dev_acc'].get('abstain_empty', 0):.3f} "
                f"abs_dec={ev['dev_acc'].get('abstain_decoy', 0):.3f} rn_p50/p90={ev['dev_rel_norm']['p50']:.3f}/{ev['dev_rel_norm']['p90']:.3f} "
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
        final=C65.distribution(relative_injection_v4(reader, projector, sample_rows, sample_vec, coach)),
        direction_final=direction_cosines_v4(projector, sample_vec[0]),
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
        norm_cap=NORM_CAP,
        lambda_norm=LAMBDA_NORM,
        selection_policy="cooled_window_dev_ood_8mode_acc_minus_0.05_ce_loss",
        dev_history=dev_history,
        calibration=cal,
        pretraining_diagnostics=pre_diag,
        dev_score_range=dev_range,
        injection=inj_trace,
        final_fam_params=dict(
            fam_bias=float(projector.fam_bias.detach().cpu()),
            fam_w_tau=float(F.softplus(projector.fam_w_tau.detach()).cpu()),
            fam_w_cos=float(F.softplus(projector.fam_w_cos.detach()).cpu()),
            g=float(projector.g.detach().cpu()),
            alpha=float(F.softplus(projector.raw_alpha.detach()).cpu()),
        ),
        train_strata=tr_stats,
        dev_strata=dv_stats,
        sampled_diff=dict(Counter(x[5] for x in examples)),
        sampled_sign=dict(Counter(x[6] for x in examples)),
        mode_counts=dict(Counter(x[4] for x in examples)),
        gradient_checkpointing=coach.checkpoint,
        prefix_cache_peak_bytes=prefixes.peak_bytes,
        prefix_cache_hits=prefixes.hits,
        seconds=time.perf_counter() - start,
        curve=losses,
    )
    del prefixes, coach, tr_bank, dv_bank
    gc.collect()
    return projector, report


@torch.no_grad()
def compute_exam_states_and_readouts_v4(reader, op, exam, extra_worlds, rows):
    """Stream exam + decoy worlds through FastLayerCache to obtain BF16 states and 6-tuple familiarity readouts."""
    all_worlds = dict(exam["worlds"]) | dict(extra_worlds)
    needed_worlds = list(dict.fromkeys(r["world"] for r in rows))
    states = {}
    for w_chunk in old.chunks(needed_worlds, 40):
        cfg_texts = [x for w in w_chunk for x, _ in all_worlds[w]]
        fb_texts = [y for w in w_chunk for _, y in all_worlds[w]]
        cache = C65.FastLayerCache(reader, config_texts=cfg_texts, feedback_texts=fb_texts)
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

    ea_l, eb_l = [], []
    ta_l, tb_l = [], []
    ca_l, cb_l = [], []
    aa_l, ab_l = [], []
    for r_chunk in old.chunks(rows, 128):
        cfg_texts = [c for r in r_chunk for c in r["configs"]]
        cache = C65.FastLayerCache(reader, config_texts=cfg_texts)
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
            ea, ta, ca, aa = op.read_raw_with_fam(st_b, ra)
            eb, tb, cb, ab = op.read_raw_with_fam(st_b, rb)
            ea_l.append(ea.cpu()); ta_l.append(ta.cpu()); ca_l.append(ca.cpu()); aa_l.append(aa.cpu())
            eb_l.append(eb.cpu()); tb_l.append(tb.cpu()); cb_l.append(cb.cpu()); ab_l.append(ab.cpu())
        del cache
        gc.collect()

    opt_a = option_tuple_v4(
        op,
        torch.cat(ea_l, dim=0).to(reader.device),
        torch.cat(ta_l, dim=0).to(reader.device),
        torch.cat(ca_l, dim=0).to(reader.device),
        torch.cat(aa_l, dim=0).to(reader.device),
    )
    opt_b = option_tuple_v4(
        op,
        torch.cat(eb_l, dim=0).to(reader.device),
        torch.cat(tb_l, dim=0).to(reader.device),
        torch.cat(cb_l, dim=0).to(reader.device),
        torch.cat(ab_l, dim=0).to(reader.device),
    )
    return states, (opt_a, opt_b)


@torch.no_grad()
def run_parity_jobs_v4(reader, op, projector, jobs, states):
    """Exact batch=1 live capture + L18 ProjectorV4 full-vocab decision logits + S=0 bit-equal zero_mem check."""
    evidence, tensors = {}, {}
    zero_vs_bare_max = 0.0
    prompt_eq_all = True
    for row in jobs:
        st = op.initial(1, reader.device) if row["empty"] else states[row["id"]].unsqueeze(0).to(reader.device)
        z_st = op.initial(1, reader.device)
        vecs, zeros = [], []
        for c in row["configs"]:
            tx, mx = reader.tensor_turn(reader.capture([c]))
            ro, tm, cd, act = op.read_with_fam(st, tx, mx)
            vecs.append(option_tuple_v4(op, ro, tm, cd, act))
            z_ro, z_tm, z_cd, z_act = op.read_with_fam(z_st, tx, mx)
            zeros.append(option_tuple_v4(op, z_ro, z_tm, z_cd, z_act))
        vecs = tuple(vecs)
        zeros = tuple(zeros)
        check(int(projector.increments(*zeros).count_nonzero()) == 0, "nonzero ProjectorV4 increment at S=0")

        prompt, sites = span_end_sites(reader, row["q"], (row["a"], row["b"]))
        ref_prompt = reader.prompt(row["q"])
        prompt_eq_all = prompt_eq_all and (prompt == ref_prompt) and ("[M]" not in row["q"])
        check(prompt == ref_prompt, f"prompt diverged from zero_mem on {row['id']}")

        bare, ref_logits = wired_v4(reader, [ref_prompt], layer=INJECT_LAYER, decision=True)
        z_out, z_logits = wired_v4(reader, [prompt], [sites], projector, zeros, layer=INJECT_LAYER, decision=True)
        diff = float((z_logits.float() - ref_logits.float()).abs().max())
        zero_vs_bare_max = max(zero_vs_bare_max, diff)
        check(
            z_out == bare and diff == 0.0 and torch.equal(z_logits.view(torch.int16), ref_logits.view(torch.int16)),
            f"S=0 bit-for-bit zero_mem neutrality violated on {row['id']}: max_abs={diff}",
        )
        pred, logits = wired_v4(reader, [prompt], [sites], projector, vecs, layer=INJECT_LAYER, decision=True)
        k = row["id"]
        evidence[k] = pred[0]
        tensors[k] = logits.detach().cpu().contiguous().clone()
        tensors[k + "/zero"] = z_logits.detach().cpu().contiguous().clone()
    return evidence, tensors, zero_vs_bare_max, prompt_eq_all


@torch.no_grad()
def benchmark_latency_v4(reader, op, projector, exam, cal_c):
    """Real batch=1 latency (d=8 vs d=32 write ms/turn and read ms/query) & serialized state bytes."""
    profile = {}
    for dim in (8, 32):
        row = next(r for r in exam["cases"] if r["dim"] == dim and r["bank"] == "M1_clean_static")
        history = exam["worlds"][row["world"]]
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
            st, dt = C65.clocked(reader, step_fn)
            write_ms.append(dt)

        def read_neural():
            vecs = []
            for c in row["configs"]:
                tx, mx = reader.tensor_turn(reader.capture([c]))
                ro, tm, cd, act = op.read_with_fam(st, tx, mx)
                vecs.append(option_tuple_v4(op, ro, tm, cd, act))
            prompt, sites = span_end_sites(reader, row["q"], (row["a"], row["b"]))
            return wired_v4(reader, [prompt], [sites], projector, tuple(vecs), layer=INJECT_LAYER)

        def read_eint():
            scores = []
            for c in row["configs"]:
                tx, mx = reader.tensor_turn(reader.capture([c]))
                scores.append(float(op.predict(op.read(st, tx, mx)).item()))
            ia, ib = DG.int_scores(cal_c, scores[0], scores[1])
            p = reader.prompt(row["q"], f"历史经验记录的预期评分：方案甲 {ia} 分，方案乙 {ib} 分。")
            return wired_v4(reader, [p], layer=INJECT_LAYER)

        read_neural()
        read_eint()
        reads = dict(
            L18_ProjectorV4=[C65.clocked(reader, read_neural)[1] for _ in range(3)],
            E_int_neutral=[C65.clocked(reader, read_eint)[1] for _ in range(3)],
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


def stage_wiring_66_gate0(root, reader, smoke):
    """Phase 2: Diagnostics + train ProjectorV4 on pinned 65d D-bind + full sealed eval + op66 state check + parity."""
    plan, exam = read(root / TRAIN), read(root / PUBLIC)
    proto = read(root / "protocol.json")
    op = load_pinned_operator_v4(reader)

    projector, fit_report = fit_l18_projector_v4(reader, op, plan, smoke)
    cal = fit_report["calibration"]
    cal_c = cal["c"]
    proj_sha = C65.save_weights(root / PROJECT, C65.clone_weights(projector))
    save(
        root / WIRE_META,
        dict(
            winner=proto["pinned_winner"],
            winner_delta=proto["pinned_winner_delta"],
            pinned_selected_op_sha256=PIN_OP65D_WEIGHTS,
            prior_beta=O.PRIOR_BETA,
            layer=INJECT_LAYER,
            mode=PROJ_MODE,
            c=cal_c,
            c_z=cal["c_z"],
            alpha=cal["alpha"],
            tau_init=cal["tau_init"],
            cos_init=cal["cos_init"],
            fam_bias_init=cal["fam_bias_init"],
            fam_w_tau_init=cal["fam_w_tau_init"],
            fam_w_cos_init=cal["fam_w_cos_init"],
        ),
    )

    # Evaluate pinned 65d D-bind under new ExperienceOperator66Gate0 Bayesian routing across ALL 11 state banks + M4_shock
    t_op = time.perf_counter()
    op66_state_exam, op66_m4_shock = C65.eval_state_exam(reader, {"D-bind-op66": op}, exam)
    print(f"[gate0] op66 state exam evaluated in {time.perf_counter()-t_op:.1f}s", flush=True)

    # Exact same 1,216 exam + 128 swap + 16 unrelated = 1,360 rows as 4B-65e-full!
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
    states, vectors = compute_exam_states_and_readouts_v4(reader, op, exam, decoy_worlds, all_rows)
    pa, pb = vectors[0][1].tolist(), vectors[1][1].tolist()
    with torch.no_grad():
        fa = projector.familiarity(vectors[0][3], vectors[0][4], vectors[0][5]).cpu().tolist()
        fb = projector.familiarity(vectors[1][3], vectors[1][4], vectors[1][5]).cpu().tolist()
    ta_l, tb_l = vectors[0][3].cpu().tolist(), vectors[1][3].cpu().tolist()
    ca_l, cb_l = vectors[0][4].cpu().tolist(), vectors[1][4].cpu().tolist()

    all_worlds_len = {k: len(v) for k, v in (exam["worlds"] | decoy_worlds).items()}
    records = []
    for i, (r, a_sc, b_sc) in enumerate(zip(all_rows, pa, pb, strict=True)):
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
            tau_min=[ta_l[i], tb_l[i]],
            cos_dist=[ca_l[i], cb_l[i]],
            f_proto=[fa[i], fb[i]],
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

    # Telemetry of sealed familiarity gate values per bank + unrelated decoys (strictly post-freeze!)
    sealed_fam_telemetry = {}
    for gname, filt in (
        ("state_all", lambda r: r["eval_group"] == "exam" and r["bank"] in STATE_BANKS),
        ("C2_nonempty", lambda r: r["eval_group"] == "exam" and r["bank"] == "C2_abstain" and not r["empty"]),
        ("C2_empty", lambda r: r["eval_group"] == "exam" and r["bank"] == "C2_abstain" and r["empty"]),
        ("unrelated_decoy", lambda r: r["eval_group"] == "unrelated"),
        *((b, lambda r, bb=b: r["eval_group"] == "exam" and r["bank"] == bb) for b in STATE_BANKS),
    ):
        sub = [r for r in records if filt(r)]
        if sub:
            sealed_fam_telemetry[gname] = dict(
                n_options=2 * len(sub),
                tau_p50=statistics.median(x for r in sub for x in r["tau_min"]),
                cos_p50=statistics.median(x for r in sub for x in r["cos_dist"]),
                f_proto_p10=float(np.percentile([x for r in sub for x in r["f_proto"]], 10)),
                f_proto_p50=statistics.median(x for r in sub for x in r["f_proto"]),
                f_proto_p90=float(np.percentile([x for r in sub for x in r["f_proto"]], 90)),
            )

    # 1) L18_ProjectorV4 (zero-[M] unmodified prompts!)
    ps_all = [span_end_sites(reader, r["q"], (r["a"], r["b"])) for r in all_rows]
    p_prompts = [x[0] for x in ps_all]
    p_sites = [x[1] for x in ps_all]
    prompt_eq_zero_mem = all(
        p == reader.prompt(r["q"]) and ("[M]" not in r["q"])
        for p, r in zip(p_prompts, all_rows, strict=True)
    )
    check(prompt_eq_zero_mem, "L18_ProjectorV4 prompt diverged from zero_mem")

    order = sorted(range(len(all_rows)), key=lambda i: len(p_prompts[i]))
    t_w = time.perf_counter()
    for idxs in old.chunks(order, 16):
        out, _ = wired_v4(
            reader, [p_prompts[i] for i in idxs], [p_sites[i] for i in idxs],
            projector, (DG.subset(vectors[0], idxs), DG.subset(vectors[1], idxs)), layer=INJECT_LAYER,
        )
        for i, ans in zip(idxs, out, strict=True):
            records[i]["answers"]["L18_ProjectorV4"] = ans
    print(f"[gate0] L18_ProjectorV4 evaluated {len(all_rows)} cases in {time.perf_counter()-t_w:.1f}s", flush=True)

    # 2) E-int-neutral & E-int-neutral-meta references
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
        out, _ = wired_v4(reader, [x[2] for x in batch], layer=INJECT_LAYER)
        for (wname, i, _), ans in zip(batch, out, strict=True):
            records[i]["answers"][wname] = ans
    print(f"[gate0] E-int-neutral(+meta) evaluated {len(e_prompts)} prompts in {time.perf_counter()-t_e:.1f}s", flush=True)

    # 3) zero_mem on all primary exam cases
    z_prompts = [(i, reader.prompt(r["q"])) for i, r in enumerate(all_rows) if r["eval_group"] == "exam"]
    for batch in old.chunks(sorted(z_prompts, key=lambda x: len(x[1])), 24):
        out, _ = wired_v4(reader, [x[1] for x in batch], layer=INJECT_LAYER)
        for (i, _), ans in zip(batch, out, strict=True):
            records[i]["answers"]["zero_mem"] = ans

    # 4) full_off baseline on M1_clean_static & M4_drift first8
    t_f = time.perf_counter()
    for i, r in enumerate(all_rows):
        if r["eval_group"] == "exam" and (
            r["bank"] == "M1_clean_static" or (r["bank"] == "M4_drift" and r.get("first8", False))
        ):
            ctx = "\n".join(x + y for x, y in exam["worlds"][r["world"]])
            out, _ = wired_v4(reader, [reader.prompt(r["q"], ctx)], layer=INJECT_LAYER)
            records[i]["answers"]["full_off"] = out[0]
    print(f"[gate0] full_off baseline finished in {time.perf_counter()-t_f:.1f}s", flush=True)

    # 5) Hot/Cold parity jobs (14 banks)
    jobs = C65.parity_selection(exam)
    parity_states = {
        r["id"]: (op.initial(1, "cpu")[0].contiguous().clone() if r["empty"] else states[r["world"]].cpu().contiguous().clone())
        for r in jobs
    }
    hot_ev, hot_tensors, zero_vs_bare_max, parity_prompt_eq = run_parity_jobs_v4(
        reader, op, projector, jobs, parity_states
    )
    save(root / PARITY_JOBS, jobs)
    C65.save_file(parity_states, root / STATES)
    C65.save_file(hot_tensors, root / HOT)

    # 6) Real batch=1 latency & serialized bytes benchmark
    profile = benchmark_latency_v4(reader, op, projector, exam, cal_c)

    save(
        root / B3,
        dict(
            fit=fit_report,
            projector_sha256=proj_sha,
            prompt_equals_zero_mem=bool(prompt_eq_zero_mem and parity_prompt_eq),
            hot_zero_vs_bare_max_abs=zero_vs_bare_max,
            sealed_score_range=sealed_range,
            sealed_familiarity_telemetry=sealed_fam_telemetry,
            op66_state_exam=op66_state_exam,
            op66_m4_shock=op66_m4_shock,
            records=records,
            hot=hot_ev,
            profile=profile,
            counts=dict(Counter(r["eval_group"] for r in all_rows)),
        ),
    )


def cold_verify_66_gate0(root, reader):
    """Fresh subprocess cold reload of pinned 65d D-bind (ExperienceOperator66Gate0) + ProjectorV4 + BF16 states."""
    meta = read(root / WIRE_META)
    jobs = read(root / PARITY_JOBS)
    op = load_pinned_operator_v4(reader)
    projector = O.ProjectorV4(
        meta["mode"],
        meta["c"],
        meta["c_z"],
        meta["alpha"],
        meta["tau_init"],
        meta["cos_init"],
        reader.model.config.hidden_size,
        fam_bias=meta["fam_bias_init"],
        fam_w_tau=meta["fam_w_tau_init"],
        fam_w_cos=meta["fam_w_cos_init"],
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
    predictions, tensors, zero_vs_bare_max, prompt_eq_all = run_parity_jobs_v4(
        reader, op, projector, jobs, states
    )
    C65.save_file(tensors, root / COLD)
    save(
        root / "cold.json",
        dict(
            predictions=predictions,
            zero_max_abs=0.0,
            zero_vs_bare_max_abs=zero_vs_bare_max,
            prompt_equals_zero_mem=prompt_eq_all,
            controls=C65.adapter_4interface_trial(op, reader.device),
        ),
    )


def exact_cold_v4(root, b3):
    cold_raw = read(root / "cold.json")
    base = C65.exact_cold(root, b3)
    base["zero_vs_bare_max_abs"] = cold_raw["zero_vs_bare_max_abs"]
    base["prompt_equals_zero_mem"] = cold_raw["prompt_equals_zero_mem"]
    check(
        base["zero_vs_bare_max_abs"] == 0.0 and base["prompt_equals_zero_mem"] is True,
        "cold zero_vs_bare or prompt_equals_zero_mem failed",
    )
    return base


def score_wire_fidelity_v4(records, labels):
    """Decouple wiring fidelity (follow ExperienceOperator66Gate0) including C1/C2/C3 decoupled pair-both."""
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

        cf_fid_both = {}
        for bank in CF_BANKS:
            b_recs = [r for r in cf_recs if r["bank"] == bank and r["id"] < labels[r["id"]]["mirror"]]
            cf_fid_both[bank] = DG.subgroup(
                b_recs,
                lambda r: int(bool(follow(r)) and bool(follow(by_id[labels[r["id"]]["mirror"]]))),
            )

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
            cf_fid_both=cf_fid_both,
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
                for k, v in C65.WIRE_FIDELITY_TARGETS.items()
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
    return dict(wires=out, integer_ties=ties, targets=C65.WIRE_FIDELITY_TARGETS)


def report_metrics_66_gate0(table, b1, b2, b3, seed2, cold, labels, compare=C65.paired_bootstrap):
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

    metrics = {k: C65.metric_group(rows) for k, rows in groups.items()}
    sel = f"{winner}/own"
    comparisons = [
        ("L18_ProjectorV4", "E-int-neutral"),
        ("L18_ProjectorV4", "E-int-neutral-meta"),
        ("L18_ProjectorV4", "zero_mem"),
        ("L18_ProjectorV4", "full_off"),
        ("D-bind-op66/own", "D-bind/own"),
        ("D-bind/own", "H-bind/own"),
        ("D-bind/own", "D-shuffle/own"),
        (sel, "char_6gram_256k/own"),
        ("seed2/own", sel),
    ]
    contrasts = {
        k: {f"{a} - {b}": val for a, b in comparisons if (val := compare(rows, a, b)) is not None}
        for k, rows in groups.items()
    }

    m4_perm = {
        k: C65.world_paired_permutation(groups[k], "D-bind/own", "H-bind/own")
        for k in ("M4_drift/flipped_dims", "M4_drift/kept_dims",
                  "M4_drift_first8/flipped_dims", "M4_drift_first8/kept_dims")
        if k in groups
    }

    wire_fidelity = score_wire_fidelity_v4(b3["records"], labels)
    m4_shock = C65.score_m4_shock(
        b2["shock"] | b3["op66_m4_shock"], seed2["shock"], winner, labels
    )
    inf_ctrl = C65.score_inference_controls(b2["inference_controls"], labels)

    # Explicit write-side regression table: ExperienceOperator66Gate0 (Bayesian routing) vs pinned 65d D-bind (ge2)
    op66_delta = {}
    for gk in (
        "state_all", "state_orig", "state_anti_shortcut", *STATE_BANKS,
        "M2_partial_donor/changed", "M2_partial_donor/unchanged",
        "M4_drift/flipped_dims", "M4_drift/kept_dims",
    ):
        if gk in metrics and "D-bind-op66/own" in metrics[gk] and "D-bind/own" in metrics[gk]:
            a66 = metrics[gk]["D-bind-op66/own"]
            a65 = metrics[gk]["D-bind/own"]
            r66 = metrics[gk]["D-bind-op66/regression"]
            r65 = metrics[gk]["D-bind/regression"]
            op66_delta[gk] = dict(
                n=a66["n"],
                op66_acc=a66["accuracy"],
                op65d_acc=a65["accuracy"],
                delta_acc=a66["accuracy"] - a65["accuracy"],
                op66_both=a66["both"],
                op65d_both=a65["both"],
                op66_r2=r66["r2"],
                op65d_r2=r65["r2"],
                delta_r2=(r66["r2"] - r65["r2"]) if (r66["r2"] is not None and r65["r2"] is not None) else None,
            )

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
        for w in ("L18_ProjectorV4", "E-int-neutral", "E-int-neutral-meta")
    }

    orig_7_gates = {
        "G0_arch_contract": bool(b1["arch"]["passed"]),
        "G1_overfit_stab": bool(b1["passed"] and b2["winner_stability"]["passed"]),
        "G2_state_transfer": v("M1_clean_static", f"{winner}/regression", "r2") >= 0.30,
        "G3_causal_donor": (
            v("M2_partial_donor/changed", f"{winner}/joint") >= 0.70
            and v("M2_partial_donor/unchanged", f"{winner}/joint") >= 0.80
            and 0.40 <= v("M2_partial_donor", f"{winner}/reset") <= 0.60
        ),
        "G4_frozen_wire_cf": wire_gates["L18_ProjectorV4"]["passed_orig"],
        "G5_delta_drift": bool(drift_ci[0] > 0.0 and keep_delta >= 0.0),
        "G6_seed2": (
            v("M1_clean_static", "seed2/regression", "r2") >= 0.30
            and v("M2_partial_donor/changed", "seed2/joint") >= 0.70
            and v("M2_partial_donor/unchanged", "seed2/joint") >= 0.80
        ),
    }

    m6b_ci = contrasts["M6b_para_rev"][f"{sel} - char_6gram_256k/own"]["ci95"]
    anti_shortcut_gates = {
        "A1_M5_role_swap": v("M5_role_swap", sel) >= 0.75,
        "A2_M6a_unseen_rel": v("M6a_unseen_rel", sel) >= 0.75,
        "A3_M6b_para_rev_beats_6gram": bool(v("M6b_para_rev", sel) >= 0.75 and m6b_ci[0] > 0.0),
        "A4_M6c_clause_order_dist": v("M6c_clause_order_dist", sel) >= 0.70,
        "A5_wire_fidelity_all": bool(wire_fidelity["wires"]["L18_ProjectorV4"]["all_fidelity_gates"]),
        "A6_inference_controls": bool(
            inf_ctrl["clause_order_shuffle"]["decision_agreement"] >= 0.90
            and 0.40 <= inf_ctrl["inference_feedback_shuffle"]["mean_accuracy"] <= 0.60
            and inf_ctrl["global_feedback_sign_flip"]["decision_inversion_rate"] >= 0.85
        ),
        "A7_seed2_anti_shortcut": bool(
            v("M5_role_swap", "seed2/own") >= 0.75 and v("M6b_para_rev", "seed2/own") >= 0.75
        ),
    }

    cloud_redlines = {
        "R1_state_transfer_and_binding": bool(
            orig_7_gates["G2_state_transfer"]
            and anti_shortcut_gates["A1_M5_role_swap"]
            and anti_shortcut_gates["A3_M6b_para_rev_beats_6gram"]
        ),
        "R2_causal_donor": orig_7_gates["G3_causal_donor"],
        "R3_frozen_wire_cf": wire_gates["L18_ProjectorV4"]["passed_all"],
    }
    cloud_redlines["all_passed"] = all(cloud_redlines.values())

    # Gate-0 explicit checks
    wf_l18 = wire_fidelity["wires"]["L18_ProjectorV4"]["metrics"]
    c1_fid_both = wf_l18["cf_fid_both"]["C1_reverse"]["rate"]
    c2_fid_both = wf_l18["cf_fid_both"]["C2_abstain"]["rate"]
    c3_fid_both = wf_l18["cf_fid_both"]["C3_taboo"]["rate"]
    c1_fid_case = wf_l18["by_bank"]["C1_reverse"]["rate"]
    c2_fid_case = wf_l18["by_bank"]["C2_abstain"]["rate"]
    c3_fid_case = wf_l18["by_bank"]["C3_taboo"]["rate"]
    rel_final = b3["fit"]["injection"]["final"]

    gate0_checks = {
        "G0_zero_neutral": bool(
            cold["zero_max_abs"] == 0.0
            and cold["zero_vs_bare_max_abs"] == 0.0
            and b3["prompt_equals_zero_mem"] is True
            and cold["prompt_equals_zero_mem"] is True
        ),
        "G0_empty_abstain": bool(wf_l18["empty_abstain"]["rate"] == 1.0),
        "G0_unrelated_abstain": bool(wf_l18["unrelated_abstain"]["rate"] >= 0.75),
        "G0_nonempty_false_abstain": bool(wf_l18["nonempty_false_abstain"]["rate"] <= 0.0625),
        "G0_decoupled_cf": bool(c1_fid_both >= 0.70 and c2_fid_both >= 0.70 and c3_fid_both >= 0.70),
        "G0_taboo": bool(wf_l18["taboo_obey"]["rate"] >= 0.9375),
        "G0_state_all": bool(v("state_all", "L18_ProjectorV4") >= 0.730),
        "G0_rel_norm": bool(rel_final["p50"] <= 0.45),
        "G0_hot_cold": bool(cold["max_abs"] == 0.0),
    }
    gate0_checks["all_passed"] = all(gate0_checks.values())

    gate0_details = dict(
        zero_max_abs=cold["zero_max_abs"],
        zero_vs_bare_max_abs=cold["zero_vs_bare_max_abs"],
        prompt_equals_zero_mem=bool(b3["prompt_equals_zero_mem"] and cold["prompt_equals_zero_mem"]),
        empty_abstain=wf_l18["empty_abstain"],
        unrelated_abstain=wf_l18["unrelated_abstain"],
        nonempty_false_abstain=wf_l18["nonempty_false_abstain"],
        C1_fid_both=wf_l18["cf_fid_both"]["C1_reverse"],
        C2_fid_both=wf_l18["cf_fid_both"]["C2_abstain"],
        C3_fid_both=wf_l18["cf_fid_both"]["C3_taboo"],
        C1_fid_case=wf_l18["by_bank"]["C1_reverse"],
        C2_fid_case=wf_l18["by_bank"]["C2_abstain"],
        C3_fid_case=wf_l18["by_bank"]["C3_taboo"],
        C1_e2e_both=v("C1_reverse", "L18_ProjectorV4", "both"),
        C2_e2e_both=v("C2_abstain", "L18_ProjectorV4", "both"),
        C3_e2e_both=v("C3_taboo", "L18_ProjectorV4", "both"),
        taboo_obey=wf_l18["taboo_obey"],
        state_all_acc=v("state_all", "L18_ProjectorV4"),
        all_acc=v("all", "L18_ProjectorV4"),
        final_rel_norm=rel_final,
        hot_cold_max_abs=cold["max_abs"],
        R3_end_to_end_passed=cloud_redlines["R3_frozen_wire_cf"],
        both_pos_fid=wf_l18["both_pos"],
        both_neg_fid=wf_l18["both_neg"],
        reverse_follow_D=wf_l18["reverse_follow_D"],
        ab_swap_both_follow_D=wf_l18["ab_swap_both_follow_D"],
    )

    # Explicit A/B sign-stratum balance diagnostics for L18_ProjectorV4
    exam_recs = [r for r in b3["records"] if r["eval_group"] == "exam" and r["bank"] in STATE_BANKS]
    ab_diag = {}
    for tag in ("both_pos", "both_neg", "opposite"):
        sub = [r for r in exam_recs if tag in r["strata"]]
        t_a = [r for r in sub if r["teacher"] == CHOICES[0]]
        t_b = [r for r in sub if r["teacher"] == CHOICES[1]]
        ok_a = sum(B.choice(r["answers"]["L18_ProjectorV4"]["text"]) == CHOICES[0] for r in t_a)
        ok_b = sum(B.choice(r["answers"]["L18_ProjectorV4"]["text"]) == CHOICES[1] for r in t_b)
        pred_counts = Counter(B.choice(r["answers"]["L18_ProjectorV4"]["text"]) for r in sub)
        ab_diag[tag] = dict(
            pred_A=pred_counts.get(CHOICES[0], 0),
            pred_B=pred_counts.get(CHOICES[1], 0),
            follow_when_A=(ok_a / len(t_a)) if t_a else None,
            follow_when_B=(ok_b / len(t_b)) if t_b else None,
            n_A=len(t_a),
            n_B=len(t_b),
        )

    return dict(
        winner=winner,
        groups=metrics,
        contrasts=contrasts,
        m4_world_permutation=m4_perm,
        m4_shock=m4_shock,
        op66_vs_65d_write_delta=op66_delta,
        wire_fidelity=wire_fidelity,
        inference_controls=inf_ctrl,
        wire_gates=wire_gates,
        gates=orig_7_gates,
        anti_shortcut_gates=anti_shortcut_gates,
        cloud_redlines=cloud_redlines,
        gate0_checks=gate0_checks,
        gate0_details=gate0_details,
        profile=b3["profile"],
        fb_ood_r2=b2["fb_ood_r2"],
        winner_stability=b2["winner_stability"],
        analytic=v("all", "analytic"),
        cold=cold,
        draws=DRAWS,
        dev_score_range=b3["fit"]["dev_score_range"],
        sealed_score_range=b3["sealed_score_range"],
        sealed_familiarity_telemetry=b3["sealed_familiarity_telemetry"],
        pretraining_diagnostics=b3["fit"]["pretraining_diagnostics"],
        projector_mode=PROJ_MODE,
        l18_sign_ab_balance=ab_diag,
        pinned_write_source="4B-65d-full",
    )


def score(root, protocol):
    check(protocol["upstream"] == seals(), "upstream seals changed")
    exam, labels = read(root / PUBLIC), read(root / LABELS)
    b1 = read(OLD65D / C65.B1)
    b2_full = read(OLD65D / C65.B2)
    s2_full = read(OLD65D / C65.SEED2)
    b2, seed2 = E65.slice_write_side_for_exam(b2_full, s2_full, exam, labels)
    b3 = read(root / B3)
    table = C65.case_table(
        exam,
        labels,
        b2["exam"],
        {"seed2": seed2["exam"][b2["winner"]], "D-bind-op66": b3["op66_state_exam"]["D-bind-op66"]},
        b3["records"],
        B.historical_hits(),
    )
    result = report_metrics_66_gate0(table, b1, b2, b3, seed2, exact_cold_v4(root, b3), labels)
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
                raise PermissionError(f"66-gate0:{phase}: pinned operator is read-only")
            return
        if path.is_relative_to(root):
            name = path.relative_to(root).as_posix()
            allowed = outputs if writing else (includes | (outputs if sealing else set()))
            if name not in allowed:
                raise PermissionError(f"66-gate0:{phase}: blind local artifact {name}")
        elif (
            "private" in {x.casefold() for x in path.parts}
            or path.is_relative_to(RUNS)
            or path.is_relative_to(CACHE_RUNS)
            or path.is_relative_to(E.UP / "runs")
        ):
            raise PermissionError(f"66-gate0:{phase}: blind upstream boundary {path.name}")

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
        OLD65E / LABELS,
        OLD65E / B3,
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
        return 14
    if phase == "b3_wire_eval":
        return 12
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
                stage_wiring_66_gate0(root, reader, smoke)
            else:
                cold_verify_66_gate0(root, reader)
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

    default_dir = (CACHE_RUNS / "4B-66-gate0-smoke") if args.smoke else (RUNS / "4B-66-gate0")
    root = (args.run_dir or default_dir).resolve()
    for protected in (
        old.SOURCE63, old.SOURCE64, B.OLD65, C65.OLD65B, D65.OLD65C, OLD65D, OLD65E, C65.GATEV3, D.MODEL, E.UP
    ):
        check(not root.is_relative_to(protected.resolve()), "protected output location")
    if root.is_relative_to(RUNS):
        check(root.parent == RUNS and root.name.startswith("4B-66-gate0"), "run directory namespace")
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
    print(f"4B-66-gate0 complete phases={len(PHASES)} stage_seconds={total:.2f} peak_gib={peak_all:.3f}", flush=True)


if __name__ == "__main__":
    main()
