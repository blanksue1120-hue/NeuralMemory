"""Stage 66a-0 (dev_ood zero-training pre-checks) + Stage 66a-1 (16-pair natural Chinese mixed-valence overfit sanity gate & 1,024-event stability)."""

import argparse
import ast
from collections import Counter, defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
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
import exp_operator_66 as O66
import exp_operator_66_causal as O66c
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
PIN_OP65D_WEIGHTS = "37a0f1dee13ff7f074d9173fb44dcb40c4ef43b0b2d45092df25454e57c73244"
OUT_DIR = RUNS / "4B-66a-gates"
SEED = 661001

# 16 self-contained natural-Chinese mixed-valence mirrored pairs (SANITY_VOCAB disjoint from sealed ood_main)
# Each tuple: (id, category, ent_a, ent_b, pos_tmpl, neg_tmpl, query_intro)
SANITY_PAIRS_16 = (
    # 4 short-entity pairs (<= 3 tokens per entity!)
    ("S01_short_tea_latte", "short_entity", "茶", "拿铁", "我平时喝{x}觉得很清爽", "喝{x}总会觉得腻", "下午想喝点热的，你推荐"),
    ("S02_short_longjing_iced", "short_entity", "龙井", "冰美式", "{x}喝着很顺口", "{x}喝完晚上睡不着", "今晚想喝点东西，你推荐"),
    ("S03_short_xihu_latte", "short_entity", "西湖龙井", "拿铁", "{x}泡出来香气很足", "{x}喝完胃里发酸", "待会儿点杯饮品，选"),
    ("S04_short_matcha_cola", "short_entity", "抹茶", "可乐", "{x}入口清爽回甘", "{x}喝完觉得嗓子发黏", "解渴的话更适合选"),
    # 4 implicit-consequence pairs (no explicit like/dislike/score words!)
    ("S05_impl_pour_americano", "implicit_conseq", "浅焙手冲", "重焙美式", "{x}喝完一下午精神很稳", "喝完{x}以后我连续三晚两点才睡着", "明天加班提神，选"),
    ("S06_impl_anc_bone", "implicit_conseq", "降噪耳机", "骨传导耳机", "地铁上戴{x}总算能专心看书了", "{x}一到车厢里什么都听不清", "通勤路上听播客，带"),
    ("S07_impl_red_membrane", "implicit_conseq", "机械红轴", "薄膜键盘", "{x}敲一整天代码手指也不酸", "{x}打半小时就觉得指尖发僵", "给新工位挑键盘，选"),
    ("S08_impl_cotton_poly", "implicit_conseq", "纯棉床单", "涤纶床单", "换上{x}以后整晚睡得很踏实", "{x}盖着半夜总是闷出一身汗", "换季买床上用品，选"),
    # 4 same-bag-of-words role-swap multi-clause pairs (anti-shortcut test for unary_only!)
    ("S09_swap_frame_glaze", "role_swap", "木框配青釉、铜扣配白瓷", "木框配白瓷、铜扣配青釉", "{x}看着特别顺眼", "{x}摆在一起显得很别扭", "这两套陈设方案里，选"),
    ("S10_swap_pen_nib", "role_swap", "蓝柄装细尖、灰柄装粗尖", "蓝柄装粗尖、灰柄装细尖", "{x}写字非常顺手", "{x}用起来处处别扭", "练字挑笔的话，选"),
    ("S11_swap_lid_cup", "role_swap", "红盖配玻璃、黑盖配陶瓷", "红盖配陶瓷、黑盖配玻璃", "{x}拿在手里很称心", "{x}用着实在不习惯", "办公水杯组合，选"),
    ("S12_swap_table_win", "role_swap", "圆桌放北窗、方桌放南窗", "圆桌放南窗、方桌放北窗", "{x}光线刚刚好", "{x}看书特别刺眼", "书房家具摆法，选"),
    # 4 everyday mixed-valence natural preferences
    ("S13_nat_beef_fish", "natural_mixed", "番茄牛腩", "香辣烤鱼", "{x}吃着温润开胃", "{x}吃完第二天喉咙一直发干", "今晚聚餐点主菜，选"),
    ("S14_nat_jog_bike", "natural_mixed", "清晨慢跑", "深夜骑行", "{x}完一整天头脑都很清醒", "{x}回来反而兴奋得难以入睡", "这周安排锻炼，选"),
    ("S15_nat_paper_tablet", "natural_mixed", "纸质笔记本", "平板手写", "{x}随手翻找思路特别快", "{x}写久了眼睛总觉得发涩", "开会记笔记更适合用"),
    ("S16_nat_train_flight", "natural_mixed", "靠窗高铁", "中排航班", "坐{x}一路看风景轻松自在", "{x}挤在中间腰背僵硬得难受", "下周出差订票，选"),
)


def install_blind_guard(out_dir):
    """Strict sys.addaudithook blocking ALL sealed exam/label/result/private paths across 4B-65* and 4B-66-gate0."""
    out_res = out_dir.resolve()
    pinned_op = (OLD65D / C65.OP).resolve()
    blocked_names = {
        "exam.json", "labels.json", "case_scores.json",
        "b3_wire.json", "b2_state.json", "b4_seed2.json",
        "hot.safetensors", "cold.safetensors",
    }

    def fence(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        writing = isinstance(args[2], int) and bool(args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if path == pinned_op:
            if writing:
                raise PermissionError("66a-gates: pinned operator is read-only")
            return
        if path.is_relative_to(out_res):
            return
        if (
            path.name.casefold() in blocked_names
            or "private" in {x.casefold() for x in path.parts}
            or path.is_relative_to(RUNS)
            or path.is_relative_to(CACHE_RUNS)
            or path.is_relative_to(E.UP / "runs")
        ):
            raise PermissionError(f"66a-gates: blind boundary blocked {path}")

    sys.addaudithook(fence)
    probes = [
        OLD65D / "cold_input/exam.json",
        OLD65D / "private/labels.json",
        OLD65D / "private/train_dev.json",
        OLD65D / "b2_state.json",
        OLD65D / "b3_wire.json",
        OLD65D / "case_scores.json",
        RUNS / "4B-65e-full/b3_wire.json",
        RUNS / "4B-65e-full/private/labels.json",
        RUNS / "4B-66-gate0/b3_wire.json",
        RUNS / "4B-66-gate0/private/labels.json",
        RUNS / "4B-66-gate0/case_scores.json",
        RUNS / "4B-65c-full/private/labels.json",
        RUNS / "4B-65b-full/private/labels.json",
        old.SOURCE63 / S.GOLD,
        old.SOURCE64 / S.PUB,
    ]
    for p in probes:
        try:
            with p.open("rb"):
                pass
        except PermissionError:
            continue
        raise RuntimeError(f"blind probe readable: {p}")
    return len(probes)


def static_scan_exp_operator_66():
    """Strict AST static scan verifying exp_operator_66.py is 100% pure tensor-only."""
    op_path = Path(O66.__file__)
    src = op_path.read_text("utf-8")
    check(all(ord(ch) < 128 for ch in src), "non-ASCII character in exp_operator_66.py")
    tree = ast.parse(src)
    legal_imports = {"math", "torch", "torch.nn", "exp_operator_65b", "exp_operator_65c"}
    allowed_attrs = {
        "Generator", "Linear", "Module", "ModuleList", "Parameter", "Sequential", "SiLU", "__init__",
        "_center_heads", "_match_write_slot", "_norm_w_val", "_run_mu", "abs_head_mask", "any", "append",
        "argmax", "argmin", "autocast", "axis_heads", "banks", "basis_u", "basis_unary", "bfloat16",
        "bias", "bool", "cat", "clamp", "clamp_max", "clamp_min", "clone", "constant_", "content_ids",
        "copy_", "cosine_similarity", "cumsum", "delta", "detach", "device", "dist_logit", "dtype",
        "einsum", "encode_value", "eta_bias", "eta_v_w", "exp", "expand", "expm1", "f", "fill_",
        "flatten", "float", "float32", "floor", "full", "gather", "has_mu", "has_sigma2", "head_beta",
        "head_read", "head_reset", "head_sal_addr", "head_sal_val", "head_scale", "head_write", "init",
        "kappa", "lerp", "lerp_", "linear", "log", "manual_seed", "masked_fill", "mean", "min", "ndim",
        "no_grad", "norm", "normalize", "one_hot", "ones", "ones_like", "predict", "prior_beta", "randn",
        "rates", "raw_tau_s", "raw_unary_scale", "read_refractory", "read_seq_from_single_state",
        "register_buffer", "res_pred", "reshape", "rho_fast_logit", "rho_slow_logit", "rho_vec",
        "running_mu", "running_sigma2", "scan_sequence", "shape", "sigmoid", "silu", "softplus", "sqrt",
        "square", "squeeze", "stack", "sum", "syntax_gates", "syntax_ids", "syntax_trunk", "tanh",
        "tensor", "to", "train_mean", "training", "type", "unary_only", "unflatten", "unsqueeze",
        "update_event", "v", "value_ids", "view", "w_val", "weight", "where", "write_refractory",
        "zeros", "zeros_", "zeros_like",
    }
    allowed_literals = {
        "4 Absolute (0,1,4,5) + 4 Relative (2,3,6,7) head centering with a_p = 0.8*(1 - 1/n_p); identical for write & read.",
        "Batched single-state reading with R3_log_var routing, 4-abs+4-rel centering, and unified (tau_sel, cos_sel).",
        "Event-level causal update; exact bit-for-bit no-op when commit_weight == 0.",
        "Fixed orthogonal bilinear + unary bank with sign-symmetric magnitude-rectified dual-timescale rates.",
        "Run causal scan and commit events along the sequence; returns updated state and scan outputs.",
        "Span-Free causal Delta operator with 276 KiB BF16 state, D=1..16 + unary address, 4-abs+4-rel dual-timescale heads, and R3_log_var routing.",
        "Strictly causal O(T*D_max) scan returning per-token address R_seq, value v_seq, and syntax gates.",
        "Tensor-only 66 Span-Free operator: 276 KiB BF16 state, D=1..16 causal bilinear+unary address, 4-abs+4-rel dual-timescale heads, and R3_log_var routing.",
        "abs_head_mask", "basis_u", "basis_unary", "beta", "bghkv,bghk->bghv", "bghkv,btghk->btghv",
        "f_gate", "g_write", "has_mu", "has_sigma2", "kappa", "operator layer geometry", "r_seq",
        "running_mu", "running_sigma2", "sal_addr", "sal_val", "train_mean", "v_seq",
    }
    forbidden_names = {
        "eval", "exec", "compile", "open", "globals", "locals", "getattr", "setattr",
        "__import__", "vars", "input", "chr", "ord", "re", "json", "os", "Path", "sys",
        "hashlib", "subprocess", "tokenizer", "encode", "decode",
    }
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.Import):
            check(all(n.name in legal_imports and n.asname is None for n in node.names), "66 operator imports")
        elif isinstance(node, ast.ImportFrom):
            check(
                node.level == 0 and node.module in legal_imports and all(n.name != "*" for n in node.names),
                f"66 operator import-from {node.module}",
            )
        elif isinstance(node, ast.Attribute):
            check(node.attr in allowed_attrs, f"unexpected 66 attr: {node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            check(node.value in allowed_literals, f"unexpected 66 literal: {node.value!r}")
        elif isinstance(node, ast.Name):
            check(
                node.id not in forbidden_names and not node.id.startswith("__"),
                f"unsafe 66 name: {node.id}",
            )
    funcs = {n.name: tuple(a.arg for a in n.args.args) for n in nodes if isinstance(n, ast.FunctionDef)}
    check(
        funcs["scan_sequence"] == ("self", "hidden", "mask")
        and funcs["update_event"] == ("self", "state", "raw", "value", "commit_weight")
        and funcs["update_sequence"] == ("self", "state", "hidden", "mask")
        and funcs["read_seq_from_single_state"] == ("self", "state", "raw_seq")
        and funcs["advance_turn_age"] == ("state",),
        f"unexpected 66 signatures: {funcs}",
    )
    return len(nodes)


def load_pinned_65d_causal(reader):
    op_path = OLD65D / C65.OP
    check(sha(op_path) == PIN_OP65D_WEIGHTS, "pinned 65d selected operator SHA-256 mismatch")
    weights = load_file(str(op_path))
    mu = weights["train_mean"].clone()
    op = O66c.ExperienceOperator66Causal(mu, delta=True, seed=653211).to(reader.device)
    op.load_state_dict({k: v.to(reader.device) for k, v in weights.items()}, strict=True)
    return op.eval().requires_grad_(False), weights


@torch.no_grad()
def capture_layers_66(reader, id_seqs, layer_spec):
    """Capture arbitrary layer_spec containing 'embed' and/or integer block indices, halting early at max block."""
    need_embed = "embed" in layer_spec
    int_layers = sorted({x for x in layer_spec if isinstance(x, int)})
    max_layer = max(int_layers) if int_layers else -1
    captured = {}

    class StopEarly(Exception):
        pass

    handles = []
    if need_embed:
        def emb_hook(_m, _a, out):
            captured["embed"] = out.detach()
            if max_layer < 0:
                raise StopEarly()
        handles.append(reader.model.model.embed_tokens.register_forward_hook(emb_hook))
    for idx in int_layers:
        def make_hook(li):
            def hook(_m, _a, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[li] = h.detach()
                if li == max_layer:
                    raise StopEarly()
            return hook
        handles.append(reader.layers[idx].register_forward_hook(make_hook(idx)))

    results = [None] * len(id_seqs)
    try:
        order = sorted(range(len(id_seqs)), key=lambda i: len(id_seqs[i]))
        for batch_ix in old.chunks(order, 24):
            seqs = [id_seqs[i] for i in batch_ix]
            ids, mask, pos = reader.pad(seqs)
            captured.clear()
            try:
                reader.model.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
            except StopEarly:
                pass
            for bi, orig_i in enumerate(batch_ix):
                L = len(id_seqs[orig_i])
                results[orig_i] = tuple(captured[k][bi, :L].to(torch.bfloat16).cpu() for k in layer_spec)
    finally:
        for h in handles:
            h.remove()
    return results


def pack_layer_tuples(tuples_list, device):
    n_layers = len(tuples_list[0])
    lengths = [x[0].shape[0] for x in tuples_list]
    max_len = max(lengths)
    hidden = tuples_list[0][0].shape[-1]
    mask = torch.zeros(len(tuples_list), max_len, dtype=torch.bool, device=device)
    for i, L in enumerate(lengths):
        mask[i, :L] = True
    out = []
    for li in range(n_layers):
        buf = torch.zeros(len(tuples_list), max_len, hidden, dtype=torch.bfloat16, device=device)
        for i, x in enumerate(tuples_list):
            buf[i, :x[li].shape[0]] = x[li].to(device, non_blocking=True)
        out.append(buf)
    return tuple(out), mask


def find_subspan_tokens(tk, full_text, sub_text, *, base_offset=0):
    enc = tk(full_text, return_offsets_mapping=True, add_special_tokens=False)
    idx = full_text.index(sub_text, base_offset)
    c0, c1 = idx, idx + len(sub_text)
    ov = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if b > c0 and a < c1]
    check(bool(ov), f"span not found: {sub_text!r}")
    return enc["input_ids"], (ov[0], ov[-1] + 1)


def locate_prompt_spans(reader, q, spans):
    tk = reader.tk
    msgs = [{"role": "system", "content": B.SYS}, {"role": "user", "content": q}]
    ids_ref = reader.prompt(q)
    text = tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = tk(text, return_offsets_mapping=True, add_special_tokens=False)
    check(enc["input_ids"] == ids_ref, "prompt offset_mapping ids mismatch")
    u_start = text.index(q)
    user_text = text[u_start:u_start + len(q)]
    offsets = enc["offset_mapping"]
    ranges = []
    cur_pos = 0
    for sp in spans:
        idx = user_text.index(sp, cur_pos)
        c0 = u_start + idx
        c1 = c0 + len(sp)
        ov = [i for i, (a, b) in enumerate(offsets) if b > c0 and a < c1]
        check(bool(ov), f"prompt span not found: {sp!r}")
        ranges.append((ov[0], ov[-1] + 1))
        cur_pos = idx + len(sp)
    return ids_ref, ranges, text, u_start, offsets


# ==============================================================================
# STAGE 66a-0: Zero-Training Pre-Checks on dev_ood ONLY
# ==============================================================================
@torch.no_grad()
def run_check_0a(reader, op, dev_worlds, states_by_world):
    """4-cell A2 contextualization drift crossover (token-ID aligned + A/B swap + embed vs L0/2/4/5)."""
    device = reader.device
    probe_spec = ("embed", 0, 2, 4, 5, 14)
    # Build all unique queries + swapped queries + standalone quoted options
    q_records = []
    seq_ids = []
    seq_meta = []  # index -> info
    for wi, w in enumerate(dev_worlds):
        for qi, q in enumerate(w["queries"]):
            sp_a, sp_b = q["specs"][0], q["specs"][1]
            row = dict(a=sp_a, b=sp_b, q=q["q"], configs=q["texts"])
            row_sw = DG.swap_options(row)

            ids_sa, rng_sa = find_subspan_tokens(reader.tk, f"「{sp_a}」", sp_a)
            ids_sb, rng_sb = find_subspan_tokens(reader.tk, f"「{sp_b}」", sp_b)
            ids_co, rng_co, _, _, _ = locate_prompt_spans(reader, row["q"], (sp_a, sp_b))
            ids_cs, rng_cs, _, _, _ = locate_prompt_spans(reader, row_sw["q"], (sp_b, sp_a))

            tok_sa = ids_sa[rng_sa[0]:rng_sa[1]]
            tok_sb = ids_sb[rng_sb[0]:rng_sb[1]]
            tok_oa = ids_co[rng_co[0][0]:rng_co[0][1]]
            tok_ob = ids_co[rng_co[1][0]:rng_co[1][1]]
            tok_sw_b = ids_cs[rng_cs[0][0]:rng_cs[0][1]]
            tok_sw_a = ids_cs[rng_cs[1][0]:rng_cs[1][1]]
            aligned = (tok_sa == tok_oa == tok_sw_a) and (tok_sb == tok_ob == tok_sw_b)

            base_i = len(seq_ids)
            seq_ids.extend([ids_sa, ids_sb, ids_co, ids_cs])
            q_records.append(dict(
                wi=wi, qi=qi, target=q["target"], aligned=aligned,
                idx_sa=base_i, rng_sa=rng_sa,
                idx_sb=base_i + 1, rng_sb=rng_sb,
                idx_co=base_i + 2, rng_co=rng_co,
                idx_cs=base_i + 3, rng_cs=rng_cs,
            ))

    n_aligned = sum(r["aligned"] for r in q_records)
    check(n_aligned == len(q_records), f"token-ID alignment failed: {n_aligned}/{len(q_records)}")
    caps = capture_layers_66(reader, seq_ids, probe_spec)

    # Helper: compute raw_key from chosen content slice (4 layers: L0,2,4,5) and chosen gate slice (L14)
    # Note: op.train_mean indices for (0, 2, 4, 5, 14) are (0, 1, 2, 3, 5) in O65c.UNIQUE_LAYERS!
    mu_content = [op.train_mean[O65c.UNIQUE_LAYERS.index(li)].float() for li in (0, 2, 4, 5)]
    mu_gate = op.train_mean[O65c.UNIQUE_LAYERS.index(14)].float()
    dw_all = torch.stack([F.softplus(b.dist_logit.float()) for b in op.banks], dim=0)

    def raw_from_aligned_slices(u_slices_4, g_slice):
        """u_slices_4: list of 4 tensors (L, H) for L0,2,4,5; g_slice: (L, H) for L14."""
        L = g_slice.shape[0]
        gh = O65c.unit(g_slice.unsqueeze(0).to(device)).float() - mu_gate[None, None]
        beta = F.softplus(op.barrier(gh).squeeze(-1))  # (1, L)
        sal = torch.sigmoid(op.salience(gh).squeeze(-1))
        csum = torch.cat((torch.zeros(1, 1, device=device), beta.cumsum(dim=1)), dim=1)
        u_list = []
        for bank, hs, mu_c in zip(op.banks, u_slices_4, mu_content, strict=True):
            cf = O65c.unit(hs.unsqueeze(0).to(device)).float() - mu_c[None, None]
            u_list.append(F.linear(cf, bank.basis_u.float().flatten(0, 1)).unflatten(-1, (O65c.HEADS, O65c.WIDTH)))
        u_all = torch.stack(u_list, dim=1)  # (1, 4, L, 8, 64)
        b_tot = torch.zeros(1, 4, O65c.HEADS, O65c.WIDTH, device=device)
        m_tot = torch.zeros(1, 4, device=device)
        for idx_d, d in enumerate(range(O65c.D_MIN, O65c.D_MAX + 1)):
            if d >= L:
                break
            between = (csum[:, d:L] - csum[:, 1:L - d + 1]).clamp_min(0.0)
            aff = sal[:, d:] * sal[:, :-d] * torch.exp(-between)
            w_aff = aff[:, None, :] * dw_all[None, :, idx_d, None]
            m_tot = m_tot + w_aff.sum(dim=-1)
            b_tot = b_tot + (w_aff[..., None, None] * (u_all[:, :, d:] * u_all[:, :, :-d])).sum(dim=2)
        return (b_tot / m_tot.clamp_min(5e-7)[..., None, None])[0]  # (4, 8, 64)

    # 1) Measure per-layer raw hidden drift cos(h_ctx, h_std) on Option A and Option B
    layer_cos = {str(k): dict(A=[], B=[], A_sw=[], B_sw=[]) for k in probe_spec}
    embed_max_abs = 0.0
    # 2) Compute raw keys for all 4 cells on orig & swap
    cells = ("std_u_std_gate", "ctx_u_std_gate", "std_u_ctx_gate", "ctx_u_ctx_gate")
    cell_raw_orig = {c: [] for c in cells}  # list of (ra, rb)
    cell_raw_swap = {c: [] for c in cells}  # list of (rb_sw, ra_sw) where index 0 is first option in swap (=B), index 1 is second (=A)

    for rec in q_records:
        ca_std = caps[rec["idx_sa"]]
        cb_std = caps[rec["idx_sb"]]
        co = caps[rec["idx_co"]]
        cs = caps[rec["idx_cs"]]
        sa0, sa1 = rec["rng_sa"]
        sb0, sb1 = rec["rng_sb"]
        oa0, oa1 = rec["rng_co"][0]
        ob0, ob1 = rec["rng_co"][1]
        swb0, swb1 = rec["rng_cs"][0]
        swa0, swa1 = rec["rng_cs"][1]

        for li, lname in enumerate(probe_spec):
            h_sa = ca_std[li][sa0:sa1].float()
            h_sb = cb_std[li][sb0:sb1].float()
            h_oa = co[li][oa0:oa1].float()
            h_ob = co[li][ob0:ob1].float()
            h_swa = cs[li][swa0:swa1].float()
            h_swb = cs[li][swb0:swb1].float()
            if lname == "embed":
                embed_max_abs = max(embed_max_abs, float((h_sa - h_oa).abs().max()), float((h_sb - h_ob).abs().max()))
            layer_cos[str(lname)]["A"].append(float(F.cosine_similarity(h_sa, h_oa, dim=-1).mean()))
            layer_cos[str(lname)]["B"].append(float(F.cosine_similarity(h_sb, h_ob, dim=-1).mean()))
            layer_cos[str(lname)]["A_sw"].append(float(F.cosine_similarity(h_sa, h_swa, dim=-1).mean()))
            layer_cos[str(lname)]["B_sw"].append(float(F.cosine_similarity(h_sb, h_swb, dim=-1).mean()))

        # Slices for L0,2,4,5 (indices 1,2,3,4 in probe_spec) and L14 (index 5)
        u_sa = [ca_std[i][sa0:sa1] for i in (1, 2, 3, 4)]
        u_sb = [cb_std[i][sb0:sb1] for i in (1, 2, 3, 4)]
        g_sa = ca_std[5][sa0:sa1]
        g_sb = cb_std[5][sb0:sb1]

        u_oa = [co[i][oa0:oa1] for i in (1, 2, 3, 4)]
        u_ob = [co[i][ob0:ob1] for i in (1, 2, 3, 4)]
        g_oa = co[5][oa0:oa1]
        g_ob = co[5][ob0:ob1]

        u_swb = [cs[i][swb0:swb1] for i in (1, 2, 3, 4)]
        u_swa = [cs[i][swa0:swa1] for i in (1, 2, 3, 4)]
        g_swb = cs[5][swb0:swb1]
        g_swa = cs[5][swa0:swa1]

        r_ss_a, r_ss_b = raw_from_aligned_slices(u_sa, g_sa), raw_from_aligned_slices(u_sb, g_sb)
        cell_raw_orig["std_u_std_gate"].append((r_ss_a, r_ss_b))
        cell_raw_swap["std_u_std_gate"].append((r_ss_b, r_ss_a))

        cell_raw_orig["ctx_u_std_gate"].append((raw_from_aligned_slices(u_oa, g_sa), raw_from_aligned_slices(u_ob, g_sb)))
        cell_raw_swap["ctx_u_std_gate"].append((raw_from_aligned_slices(u_swb, g_sb), raw_from_aligned_slices(u_swa, g_sa)))

        cell_raw_orig["std_u_ctx_gate"].append((raw_from_aligned_slices(u_sa, g_oa), raw_from_aligned_slices(u_sb, g_ob)))
        cell_raw_swap["std_u_ctx_gate"].append((raw_from_aligned_slices(u_sb, g_swb), raw_from_aligned_slices(u_sa, g_swa)))

        cell_raw_orig["ctx_u_ctx_gate"].append((raw_from_aligned_slices(u_oa, g_oa), raw_from_aligned_slices(u_ob, g_ob)))
        cell_raw_swap["ctx_u_ctx_gate"].append((raw_from_aligned_slices(u_swb, g_swb), raw_from_aligned_slices(u_swa, g_swa)))

    # Evaluate all 4 cells against pinned 65d BF16 states under R3_log_var
    ref_scores_by_idx = {}
    ref_keys_by_idx = {}
    cell_metrics = {}
    for cname in cells:
        orig_hits, swap_hits, swap_consist = [], [], []
        cos_r_a, cos_r_b, cos_k_a, cos_k_b = [], [], [], []
        mae_a, mae_b = [], []
        bank_cos_a = [[] for _ in range(4)]
        bank_cos_b = [[] for _ in range(4)]

        for idx_q, rec in enumerate(q_records):
            wi = rec["wi"]
            ra, rb = cell_raw_orig[cname][idx_q]
            rs0, rs1 = cell_raw_swap[cname][idx_q]
            ref_a, ref_b = cell_raw_orig["std_u_std_gate"][idx_q]

            cos_r_a.append(float(F.cosine_similarity(ra.flatten()[None], ref_a.flatten()[None])))
            cos_r_b.append(float(F.cosine_similarity(rb.flatten()[None], ref_b.flatten()[None])))
            for bi in range(4):
                bank_cos_a[bi].append(float(F.cosine_similarity(ra[bi].flatten()[None], ref_a[bi].flatten()[None])))
                bank_cos_b[bi].append(float(F.cosine_similarity(rb[bi].flatten()[None], ref_b[bi].flatten()[None])))

            st_both = states_by_world[wi].to(device)
            q4 = torch.stack((ra, rb, rs0, rs1), dim=0).unsqueeze(0)
            for side in range(2):
                st1 = st_both[side:side + 1]
                ro, sc, _, _, _, sl, act = op.read_seq_from_single_state(
                    st1, q4, routing_mode="log_var", prior_beta=0.15, n1_align_running_mu=True
                )
                sa_v, sb_v, ssw0, ssw1 = sc[0].cpu().tolist()
                sign = 1.0 if side == 0 else -1.0
                ta = sign * rec["target"][0]
                tb = sign * rec["target"][1]
                win_o = int(sb_v > sa_v)
                win_s = int(ssw1 > ssw0)  # in swap, index 0 is B, index 1 is A, so A wins iff ssw1 > ssw0 -> matches orig B wins iff win_s != win_o
                orig_hits.append(int(win_o == int(tb > ta)))
                swap_hits.append(int((1 - win_s) == int(tb > ta)))
                swap_consist.append(int(win_s != win_o))

                # Centered key cosine vs std_u_std_gate
                protos = st1[:, :, :, O65c.WIDTH:O65c.WIDTH + O65c.N_PROTOS, :].float()
                sl0, sl1 = int(sl[0, 0]), int(sl[0, 1])
                ka = F.normalize(ra - protos[0, :, :, sl0, :], dim=-1)
                kb = F.normalize(rb - protos[0, :, :, sl1, :], dim=-1)
                if cname == "std_u_std_gate":
                    ref_scores_by_idx[(idx_q, side)] = (sa_v, sb_v)
                    ref_keys_by_idx[(idx_q, side)] = (ka, kb)
                rsa, rsb = ref_scores_by_idx[(idx_q, side)]
                rka, rkb = ref_keys_by_idx[(idx_q, side)]
                mae_a.append(abs(sa_v - rsa))
                mae_b.append(abs(sb_v - rsb))
                cos_k_a.append(float(F.cosine_similarity(ka.flatten()[None], rka.flatten()[None])))
                cos_k_b.append(float(F.cosine_similarity(kb.flatten()[None], rkb.flatten()[None])))

        cell_metrics[cname] = dict(
            accuracy=float(np.mean(orig_hits)),
            swap_accuracy=float(np.mean(swap_hits)),
            ab_swap_consistency=float(np.mean(swap_consist)),
            cos_R_A=float(np.mean(cos_r_a)),
            cos_R_B=float(np.mean(cos_r_b)),
            cos_k_A=float(np.mean(cos_k_a)),
            cos_k_B=float(np.mean(cos_k_b)),
            score_mae_A=float(np.mean(mae_a)),
            score_mae_B=float(np.mean(mae_b)),
            per_bank_cos_R_A={f"L{li}": float(np.mean(bank_cos_a[i])) for i, li in enumerate((0, 2, 4, 5))},
            per_bank_cos_R_B={f"L{li}": float(np.mean(bank_cos_b[i])) for i, li in enumerate((0, 2, 4, 5))},
        )

    # Objective Layer Decision Rule
    acc_ref = cell_metrics["std_u_std_gate"]["accuracy"]
    acc_cu = cell_metrics["ctx_u_std_gate"]["accuracy"]
    acc_cg = cell_metrics["std_u_ctx_gate"]["accuracy"]
    acc_cc = cell_metrics["ctx_u_ctx_gate"]["accuracy"]
    content_drop = acc_ref - acc_cu
    gate_drop = acc_ref - acc_cg
    total_drop = acc_ref - acc_cc

    layer_summary = {
        k: {sub: float(np.mean(v)) for sub, v in d.items()}
        for k, d in layer_cos.items()
    }
    drift_l02 = 0.5 * (
        (1.0 - 0.5 * (layer_summary["0"]["A"] + layer_summary["0"]["B"]))
        + (1.0 - 0.5 * (layer_summary["2"]["A"] + layer_summary["2"]["B"]))
    )
    drift_l45 = 0.5 * (
        (1.0 - 0.5 * (layer_summary["4"]["A"] + layer_summary["4"]["B"]))
        + (1.0 - 0.5 * (layer_summary["5"]["A"] + layer_summary["5"]["B"]))
    )
    use_embed = bool(content_drop > 0.04 and drift_l45 > drift_l02)
    selected_content = ("embed", 0, 2, 4) if use_embed else (0, 2, 4, 5)

    del caps
    gc.collect()
    return dict(
        n_queries_unique=len(q_records),
        token_id_exact_aligned=n_aligned,
        embed_tokens_max_abs_drift=embed_max_abs,
        layer_hidden_cos_ctx_vs_std=layer_summary,
        drift_L0_L2_mean=drift_l02,
        drift_L4_L5_mean=drift_l45,
        cells=cell_metrics,
        content_drop_pp=content_drop,
        gate_drop_pp=gate_drop,
        total_drop_pp=total_drop,
        selected_content_layers=list(selected_content),
        decision_rule="content_drop > 0.04 and drift_L45 > drift_L02 -> ('embed',0,2,4) else (0,2,4,5)",
    ), selected_content


@torch.no_grad()
def run_check_0b(reader, op, dev_worlds, states_by_world, encoded_worlds):
    """Joint R3_log_var + fixed_mu_run verification on 16 paired [8,1,0,0] dev_ood streams."""
    device = reader.device
    topic_a_ids = [wi for wi, w in enumerate(dev_worlds) if w["dim"] == 8][:16]
    d8_static = [wi for wi, w in enumerate(dev_worlds) if (not w["drift"]) and w["dim"] == 8]
    world_scenes = [
        next(sc for sc in B.WORDS["dev_ood"]["scenes"] if sc in w["history"][0]["text"])
        for w in dev_worlds
    ]

    fb_pos_str = C65.DEV_FB_FORMS[0].format(y=+4)
    fb_neg_str = C65.DEV_FB_FORMS[0].format(y=-4)
    fb_cache = C65.FastLayerCache(reader, feedback_texts=[fb_pos_str, fb_neg_str])
    y_fb, my_fb = fb_cache.pack_feedback([fb_pos_str, fb_neg_str])
    p_fb, v_fb = op.feedback_features(y_fb, my_fb)
    p_pos, v_pos, p_neg, v_neg = p_fb[0:1], v_fb[0:1], p_fb[1:2], v_fb[1:2]
    del fb_cache

    rng = random.Random(SEED + 2001)
    pair_specs, extra_texts = [], []
    val_flip = {}
    for lv0, lv1 in B.WORDS["dev_ood"]["levels"]:
        val_flip[lv0] = lv1
        val_flip[lv1] = lv0
    for k, wi in enumerate(topic_a_ids):
        cands_b = [j for j in d8_static if j != wi and world_scenes[j] != world_scenes[wi]]
        wj = cands_b[k % len(cands_b)]
        turn0 = dev_worlds[wj]["history"][0]
        vb_text = turn0["text"]
        scene_b = world_scenes[wj]
        spec_body = vb_text.split("「", 1)[1].split("」", 1)[0] if "「" in vb_text else vb_text.split("：", 1)[1].rstrip("。")
        sep_tok = turn0["relation"].replace("{f}", "").replace("{v}", "")
        fv_pairs = [c.split(sep_tok, 1) for c in spec_body.split("、")]
        alt_rel = C65.DEV_REV_REL[k % len(C65.DEV_REV_REL)]
        alt_wrap = C65.DEV_WRAPPERS[(k + 1) % len(C65.DEV_WRAPPERS)]
        perm = list(range(8))
        rng.shuffle(perm)
        if perm == list(range(8)):
            perm = perm[::-1]
        para_text = alt_wrap.format(scene=scene_b, spec="、".join(alt_rel.format(f=fv_pairs[i][0], v=fv_pairs[i][1]) for i in perm))
        opp_text = alt_wrap.format(scene=scene_b, spec="、".join(alt_rel.format(f=fv_pairs[i][0], v=val_flip[fv_pairs[i][1]]) for i in perm))
        extra_texts.extend([vb_text, para_text, opp_text])
        pair_specs.append((wi, wj, vb_text, para_text, opp_text))

    uniq_b = list(dict.fromkeys(extra_texts))
    b_ids = [reader.tk.encode(t, add_special_tokens=False) for t in uniq_b]
    b_caps = capture_layers_66(reader, b_ids, (0, 2, 4, 5, 14))
    b_raw = {}
    for ix_c in old.chunks(list(range(len(uniq_b))), 64):
        xh_sub, mh = pack_layer_tuples([b_caps[i] for i in ix_c], device)
        z = torch.zeros_like(xh_sub[0])
        full_x = [z] * len(O65c.UNIQUE_LAYERS)
        for pos, li in enumerate(C65.CFG_LAYER_INDICES):
            full_x[li] = xh_sub[pos]
        rk, _ = op.causal_raw_key_full(tuple(full_x), mh)
        for j, i in enumerate(ix_c):
            b_raw[uniq_b[i]] = rk[j].cpu()
    del b_caps

    built = []
    for wi, wj, ex_t, pa_t, op_t in pair_specs:
        enc_a = encoded_worlds[wi]
        st_a = op.initial(1, device, torch.bfloat16)
        for t in range(8):
            st_a = op.update_raw(st_a, enc_a["history_raw"][t:t + 1].to(device), enc_a["pooled"][0:1, t].to(device), enc_a["value"][0:1, t].to(device))
        rb1 = b_raw[ex_t].unsqueeze(0).to(device)
        sl_b, _, _ = op._match_proto(st_a, rb1, allow_claim=True)
        st_pos = op.update_raw(st_a, rb1, p_pos, v_pos)
        st_neg = op.update_raw(st_a, rb1, p_neg, v_neg)
        built.append((wi, int(sl_b.item()), st_pos.cpu(), st_neg.cpu(), ex_t, pa_t, op_t))

    regimes = (
        ("R0_ge2", "ge2", False),
        ("R3_log_var_mu_p_bug", "log_var", False),
        ("R3_log_var_fixed_mu_run", "log_var", True),
    )
    out = {}
    for rname, rmode, n1_align in regimes:
        ex_s, ex_m, ex_f, pa_s, pa_m, pa_f, pair_acc, old_a, sl_ex, sl_pa = ([] for _ in range(10))
        for wi, sid_b, st_pc, st_nc, ex_t, pa_t, op_t in built:
            q3 = torch.stack([b_raw[ex_t], b_raw[pa_t], b_raw[op_t]], dim=0).unsqueeze(0).to(device)
            _, scp, _, _, _, slp, _ = op.read_seq_from_single_state(st_pc.to(device), q3, routing_mode=rmode, prior_beta=0.15, n1_align_running_mu=n1_align)
            _, scn, _, _, _, _, _ = op.read_seq_from_single_state(st_nc.to(device), q3, routing_mode=rmode, prior_beta=0.15, n1_align_running_mu=n1_align)
            sp0, sp1, sp2 = scp[0].cpu().tolist()
            sn0, sn1, sn2 = scn[0].cpu().tolist()
            sl_ex.append(int(int(slp[0, 0]) == sid_b))
            sl_pa.append(int(int(slp[0, 1]) == sid_b))
            ex_s.extend([int(sp0 > 0), int(sn0 < 0)]); ex_m.append(sp0 - sn0); ex_f.append(int(sp0 > sn0))
            pa_s.extend([int(sp1 > 0), int(sn1 < 0)]); pa_m.append(sp1 - sn1); pa_f.append(int(sp1 > sn1))
            pair_acc.extend([int(sp1 > sp2), int(sn2 > sn1)])
            if not dev_worlds[wi]["drift"]:
                qra = encoded_worlds[wi]["questions_raw"].to(device)
                Q = len(dev_worlds[wi]["queries"])
                _, sco, _, _, _, _, _ = op.read_seq_from_single_state(st_pc.to(device), qra.unsqueeze(0), routing_mode=rmode, prior_beta=0.15, n1_align_running_mu=n1_align)
                sc_p = sco[0].view(Q, 2).cpu().tolist()
                for qi, q in enumerate(dev_worlds[wi]["queries"]):
                    old_a.append(int((sc_p[qi][1] > sc_p[qi][0]) == (q["target"][1] > q["target"][0])))
        out[rname] = dict(
            slot1_hit_exact=float(np.mean(sl_ex)),
            slot1_hit_para=float(np.mean(sl_pa)),
            exact_sign_acc=float(np.mean(ex_s)),
            exact_margin_mean=float(np.mean(ex_m)),
            exact_flip_rate=float(np.mean(ex_f)),
            para_sign_acc=float(np.mean(pa_s)),
            para_margin_mean=float(np.mean(pa_m)),
            para_flip_rate=float(np.mean(pa_f)),
            pairwise_vs_opp_acc=float(np.mean(pair_acc)),
            old_topic_a_acc=float(np.mean(old_a)),
        )
    return out, (b_raw, pair_specs, p_pos, v_pos, p_neg, v_neg)


@torch.no_grad()
def run_check_0c(op_old, weights_65d, dev_aux):
    """Direct 1->2->4->8->32 identical-repeat collapse proof (n=2 bug vs 4-Abs+4-Rel heads) + 4-turn reversal."""
    b_raw, pair_specs, p_pos, v_pos, p_neg, v_neg = dev_aux
    device = op_old.train_mean.device
    checkpoints = (1, 2, 4, 8, 32)

    # Construct an ExperienceOperator66 initialized with pinned 65d readout/running_mu/running_sigma2 for exact apples-to-apples geometry check
    op66 = O66.ExperienceOperator66(op_old.train_mean.clone(), seed=660211).to(device).eval()
    op66.running_sigma2.copy_(op_old.running_sigma2)
    op66.w_val.copy_(op_old.w_val)
    op66.head_scale.copy_(op_old.head_scale)
    op66.res_pred[0].weight.copy_(op_old.res_pred[0].weight)
    op66.res_pred[2].weight.copy_(op_old.res_pred[2].weight)
    for i in range(4):
        op66.banks[i].running_mu.copy_(op_old.banks[i].running_mu)
        op66.banks[i].has_mu.fill_(True)

    old_traj = {str(n): dict(exact_sc=[], para_sc=[], exact_sign=[], para_sign=[]) for n in checkpoints}
    new_traj = {str(n): dict(exact_sc=[], para_sc=[], exact_sign=[], para_sign=[]) for n in checkpoints}
    new_out1 = dict(exact_sc=[], exact_sign=[], para_sc=[], para_sign=[])
    old_rev4, new_rev4 = dict(exact_sc=[], exact_sign=[], para_sc=[], para_sign=[]), dict(exact_sc=[], exact_sign=[], para_sc=[], para_sign=[])

    one_q = torch.ones(1, device=device)
    for _, _, ex_t, pa_t, _ in pair_specs:
        r_ex = b_raw[ex_t].unsqueeze(0).to(device)
        r_pa = b_raw[pa_t].unsqueeze(0).to(device)
        st_old = op_old.initial(1, device, torch.bfloat16)
        st_new = op66.initial(1, device, torch.bfloat16)
        for step in range(1, 33):
            st_old = op_old.update_raw(st_old, r_ex, p_pos, v_pos)
            st_new = op66.update_event(st_new, r_ex, v_pos, one_q)
            if step in checkpoints:
                k = str(step)
                _, sc_o_ex, _, _, _, _, _ = op_old.read_raw_mode(st_old, r_ex, routing_mode="log_var", n1_align_running_mu=True)
                _, sc_o_pa, _, _, _, _, _ = op_old.read_raw_mode(st_old, r_pa, routing_mode="log_var", n1_align_running_mu=True)
                _, sc_n_ex, _, _, _, _ = op66.read_single(st_new, r_ex)
                _, sc_n_pa, _, _, _, _ = op66.read_single(st_new, r_pa)
                voe, vop = float(sc_o_ex.item()), float(sc_o_pa.item())
                vne, vnp = float(sc_n_ex.item()), float(sc_n_pa.item())
                old_traj[k]["exact_sc"].append(voe); old_traj[k]["para_sc"].append(vop)
                old_traj[k]["exact_sign"].append(int(voe > 0)); old_traj[k]["para_sign"].append(int(vop > 0))
                new_traj[k]["exact_sc"].append(vne); new_traj[k]["para_sc"].append(vnp)
                new_traj[k]["exact_sign"].append(int(vne > 0)); new_traj[k]["para_sign"].append(int(vnp > 0))
        # Apply 4 opposite-polarity (-4) reversal writes; also log after 1 single outlier turn!
        for rev_i in range(4):
            st_old = op_old.update_raw(st_old, r_ex, p_neg, v_neg)
            st_new = op66.update_event(st_new, r_ex, v_neg, one_q)
            if rev_i == 0:
                _, sc_n1_ex, _, _, _, _ = op66.read_single(st_new, r_ex)
                _, sc_n1_pa, _, _, _, _ = op66.read_single(st_new, r_pa)
                new_out1["exact_sc"].append(float(sc_n1_ex.item())); new_out1["exact_sign"].append(int(float(sc_n1_ex.item()) > 0))
                new_out1["para_sc"].append(float(sc_n1_pa.item())); new_out1["para_sign"].append(int(float(sc_n1_pa.item()) > 0))
        _, sc_o_ex, _, _, _, _, _ = op_old.read_raw_mode(st_old, r_ex, routing_mode="log_var", n1_align_running_mu=True)
        _, sc_o_pa, _, _, _, _, _ = op_old.read_raw_mode(st_old, r_pa, routing_mode="log_var", n1_align_running_mu=True)
        _, sc_n_ex, _, _, _, _ = op66.read_single(st_new, r_ex)
        _, sc_n_pa, _, _, _, _ = op66.read_single(st_new, r_pa)
        old_rev4["exact_sc"].append(float(sc_o_ex.item())); old_rev4["exact_sign"].append(int(float(sc_o_ex.item()) < 0))
        old_rev4["para_sc"].append(float(sc_o_pa.item())); old_rev4["para_sign"].append(int(float(sc_o_pa.item()) < 0))
        new_rev4["exact_sc"].append(float(sc_n_ex.item())); new_rev4["exact_sign"].append(int(float(sc_n_ex.item()) < 0))
        new_rev4["para_sc"].append(float(sc_n_pa.item())); new_rev4["para_sign"].append(int(float(sc_n_pa.item()) < 0))

    def summarize(d):
        return {
            k: dict(
                exact_score_mean=float(np.mean(v["exact_sc"])),
                exact_sign_acc=float(np.mean(v["exact_sign"])),
                para_score_mean=float(np.mean(v["para_sc"])),
                para_sign_acc=float(np.mean(v["para_sign"])),
            )
            for k, v in d.items()
        }

    return dict(
        n_entities=len(pair_specs),
        legacy_relative_only_repeat=summarize(old_traj),
        legacy_after_4_reversals=dict(
            exact_score_mean=float(np.mean(old_rev4["exact_sc"])),
            exact_sign_acc=float(np.mean(old_rev4["exact_sign"])),
            para_score_mean=float(np.mean(old_rev4["para_sc"])),
            para_sign_acc=float(np.mean(old_rev4["para_sign"])),
        ),
        new_4abs_4rel_repeat=summarize(new_traj),
        new_4abs_4rel_after_1_outlier_retained=dict(
            exact_score_mean=float(np.mean(new_out1["exact_sc"])),
            exact_pos_retained_rate=float(np.mean(new_out1["exact_sign"])),
            para_score_mean=float(np.mean(new_out1["para_sc"])),
            para_pos_retained_rate=float(np.mean(new_out1["para_sign"])),
        ),
        new_4abs_4rel_after_4_reversals=dict(
            exact_score_mean=float(np.mean(new_rev4["exact_sc"])),
            exact_sign_acc=float(np.mean(new_rev4["exact_sign"])),
            para_score_mean=float(np.mean(new_rev4["para_sc"])),
            para_sign_acc=float(np.mean(new_rev4["para_sign"])),
        ),
    )


# ==============================================================================
# STAGE 66a-1: 16-Pair Natural-Chinese Mixed-Valence Overfit Sanity Gate
# ==============================================================================
def build_sanity_dataset(reader):
    """Build 16 mirrored mixed-valence natural Chinese pairs (both pos,neg & neg,pos orders + clause-permuted role swaps + single-clause + queries)."""
    tk = reader.tk

    def make_mix_meta(c1_text, e1_str, pol1, c2_text, e2_str, pol2):
        mix_text = f"{c1_text}，{c2_text}。"
        enc_m = tk(mix_text, return_offsets_mapping=True, add_special_tokens=False)
        m_ids = enc_m["input_ids"]
        m_off = enc_m["offset_mapping"]
        L_m = len(m_ids)

        def tok_range(sub, start_char=0):
            i0 = mix_text.index(sub, start_char)
            i1 = i0 + len(sub)
            ov = [i for i, (a, b) in enumerate(m_off) if b > i0 and a < i1]
            check(bool(ov), f"missing sub {sub!r} in {mix_text!r}")
            return ov[0], ov[-1] + 1, i1

        c1_0, c1_1, c1_end_ch = tok_range(c1_text, 0)
        e1_0, e1_1, _ = tok_range(e1_str, 0)
        comma_0, _, comma_end_ch = tok_range("，", c1_end_ch - 1)
        c2_0, c2_1, _ = tok_range(c2_text, comma_end_ch)
        e2_0, e2_1, _ = tok_range(e2_str, comma_end_ch)

        w_tgt = [0.0] * L_m
        w_tgt[c1_1 - 1] = 1.0
        w_tgt[c2_1 - 1] = 1.0
        ret_tgt = [1.0] * L_m
        for idx_r in range(comma_0, min(L_m, c2_0 + 1)):
            ret_tgt[idx_r] = 0.0
        sa_tgt = [0.0] * L_m
        sv_tgt = [0.0] * L_m
        for i in range(c1_0, c1_1):
            if e1_0 <= i < e1_1:
                sa_tgt[i] = 1.0
            else:
                sv_tgt[i] = 1.0
        for i in range(c2_0, c2_1):
            if e2_0 <= i < e2_1:
                sa_tgt[i] = 1.0
            else:
                sv_tgt[i] = 1.0
        return dict(
            mix_text=mix_text, mix_ids=m_ids,
            commit1=c1_1 - 1, commit2=c2_1 - 1,
            pol1=pol1, pol2=pol2,
            pos_commit=(c1_1 - 1) if pol1 > 0 else (c2_1 - 1),
            neg_commit=(c2_1 - 1) if pol1 > 0 else (c1_1 - 1),
            w_tgt=w_tgt, ret_tgt=ret_tgt, sa_tgt=sa_tgt, sv_tgt=sv_tgt,
        )

    def make_single_meta(stext, ent_str, pol, ent_key):
        enc_s = tk(stext, return_offsets_mapping=True, add_special_tokens=False)
        s_ids = enc_s["input_ids"]
        s_off = enc_s["offset_mapping"]
        Ls = len(s_ids)
        bi0 = stext.index(ent_str)
        bi1 = bi0 + len(ent_str)
        eov = [i for i, (a, b) in enumerate(s_off) if b > bi0 and a < bi1]
        pe_ch = stext.rindex("。")
        pov = [i for i, (a, b) in enumerate(s_off) if b > 0 and a < pe_ch]
        cm = pov[-1]
        wt = [0.0] * Ls; wt[cm] = 1.0
        rt = [1.0] * Ls
        sat = [1.0 if (eov[0] <= i <= eov[-1]) else 0.0 for i in range(Ls)]
        svt = [1.0 if (i <= cm and not (eov[0] <= i <= eov[-1])) else 0.0 for i in range(Ls)]
        return dict(text=stext, ids=s_ids, commit_idx=cm, ent_span=(eov[0], eov[-1] + 1),
                    pol=pol, ent_key=ent_key, w_tgt=wt, ret_tgt=rt, sa_tgt=sat, sv_tgt=svt)

    def make_query_meta(q_intro, o1, o2, k1, k2):
        q_str = f"{q_intro}{o1}还是{o2}？"
        q_ids, q_rngs, q_full_t, q_u0, q_off = locate_prompt_spans(reader, q_str, (o1, o2))
        Lq = len(q_ids)
        (q1_0, q1_1), (q2_0, q2_1) = q_rngs
        sep_ch = q_full_t.index("还是", q_u0 + q_str.index(o1) + len(o1))
        sep_ov = [i for i, (a, b) in enumerate(q_off) if b > sep_ch and a < sep_ch + 2]
        r_tgt = [0.0] * Lq
        r_tgt[q1_1 - 1] = 1.0
        r_tgt[q2_1 - 1] = 1.0
        ret_q = [1.0] * Lq
        ret_q[q1_0] = 0.0
        for i in range(sep_ov[0], min(Lq, q2_0 + 1)):
            ret_q[i] = 0.0
        sa_q = [0.0] * Lq
        for i in range(q1_0, q1_1):
            sa_q[i] = 1.0
        for i in range(q2_0, q2_1):
            sa_q[i] = 1.0
        return dict(
            q=q_str, ids=q_ids, opt1=o1, opt2=o2, key1=k1, key2=k2,
            opt1_span=(q1_0, q1_1), opt2_span=(q2_0, q2_1),
            read_idx1=q1_1 - 1, read_idx2=q2_1 - 1,
            r_tgt=r_tgt, ret_tgt=ret_q, sa_tgt=sa_q,
        )

    items = []
    for pid, cat, ent_a, ent_b, pos_t, neg_t, q_intro in SANITY_PAIRS_16:
        tok_a = tk.encode(ent_a, add_special_tokens=False)
        tok_b = tk.encode(ent_b, add_special_tokens=False)
        # Clause-permuted entities for role_swap (destroys clause-2 positional shortcut for unary_only!)
        if cat == "role_swap":
            pa0, pa1 = ent_a.split("、", 1)
            pb0, pb1 = ent_b.split("、", 1)
            ent_variants = [(ent_a, ent_b), (f"{pa1}、{pa0}", f"{pb1}、{pb0}")]
        else:
            ent_variants = [(ent_a, ent_b)]

        sides = []
        for side in (0, 1):
            pos_key, neg_key = ("A", "B") if side == 0 else ("B", "A")
            mix_by_perm = []
            for ea_v, eb_v in ent_variants:
                w_pos_ent, w_neg_ent = (ea_v, eb_v) if side == 0 else (eb_v, ea_v)
                c_pos = pos_t.format(x=w_pos_ent)
                c_neg = neg_t.format(x=w_neg_ent)
                mix_by_perm.append(dict(
                    pn=make_mix_meta(c_pos, w_pos_ent, +1.0, c_neg, w_neg_ent, -1.0),
                    np=make_mix_meta(c_neg, w_neg_ent, -1.0, c_pos, w_pos_ent, +1.0),
                ))
            w_pos_0, w_neg_0 = (ent_a, ent_b) if side == 0 else (ent_b, ent_a)
            sides.append(dict(
                side=side,
                pos_key=pos_key,
                neg_key=neg_key,
                pos_ent=w_pos_0,
                neg_ent=w_neg_0,
                mix_by_perm=mix_by_perm,
                single_pos=make_single_meta(f"{pos_t.format(x=w_pos_0)}。", w_pos_0, +1.0, pos_key),
                single_neg=make_single_meta(f"{neg_t.format(x=w_neg_0)}。", w_neg_0, -1.0, neg_key),
            ))

        queries_by_perm = []
        for ea_v, eb_v in ent_variants:
            queries_by_perm.append(dict(
                norm=make_query_meta(q_intro, ea_v, eb_v, "A", "B"),
                swap=make_query_meta(q_intro, eb_v, ea_v, "B", "A"),
            ))

        items.append(dict(
            id=pid, category=cat, ent_a=ent_a, ent_b=ent_b,
            n_tok_a=len(tok_a), n_tok_b=len(tok_b),
            has_clause_perm=(len(ent_variants) == 2),
            sides=sides, queries_by_perm=queries_by_perm,
        ))
    return items


def self_detect_top2_read_peaks(g_read_1d, min_sep=2):
    """Purely causal self-detected top-2 release peaks of g_read_t (ZERO external span indices!)."""
    arr = g_read_1d.detach().float().cpu().numpy()
    T = len(arr)
    order = np.argsort(-arr)
    p1 = int(order[0])
    p2 = None
    for cand in order[1:]:
        c = int(cand)
        if abs(c - p1) >= min_sep:
            p2 = c
            break
    if p2 is None:
        p2 = min(T - 1, p1 + 1)
    return (p1, p2) if p1 < p2 else (p2, p1)


def train_and_eval_66a1(reader, selected_content, sanity_items, *, unary_only=False, steps=300, seed=SEED + 500):
    device = reader.device
    if selected_content == ("embed", 0, 2, 4):
        layer_spec = ("embed", 0, 2, 4, 5, 12, 14, 16, 18)
        content_ids = (0, 1, 2, 3)
        syntax_ids = (4, 6)
        value_ids = (5, 6, 7, 8)
    else:
        layer_spec = (0, 2, 4, 5, 12, 14, 16, 18)
        content_ids = (0, 1, 2, 3)
        syntax_ids = (3, 5)
        value_ids = (4, 5, 6, 7)

    # Pre-capture ALL write utterances (both pn/np & clause-permuted role swaps + single-clause) & contextualized queries ONCE
    all_id_seqs = {}
    for it in sanity_items:
        for s in it["sides"]:
            for mp in s["mix_by_perm"]:
                for ord_k in ("pn", "np"):
                    all_id_seqs[tuple(mp[ord_k]["mix_ids"])] = mp[ord_k]["mix_ids"]
            all_id_seqs[tuple(s["single_pos"]["ids"])] = s["single_pos"]["ids"]
            all_id_seqs[tuple(s["single_neg"]["ids"])] = s["single_neg"]["ids"]
        for qp in it["queries_by_perm"]:
            for qd in qp.values():
                all_id_seqs[tuple(qd["ids"])] = qd["ids"]
    seq_keys = list(all_id_seqs.keys())
    caps_list = capture_layers_66(reader, [all_id_seqs[k] for k in seq_keys], layer_spec)
    cap_bank = {k: v for k, v in zip(seq_keys, caps_list, strict=True)}

    # Compute train_mean strictly from the sanity write utterances (unit-normalized per layer)
    totals = None
    tok_cnt = 0
    for it in sanity_items:
        for s in it["sides"]:
            for ord_k in ("pn", "np"):
                ct = cap_bank[tuple(s["mix_by_perm"][0][ord_k]["mix_ids"])]
                sub = torch.stack([O65c.unit(h.to(device)).sum(0, dtype=torch.float64) for h in ct])
                totals = sub if totals is None else (totals + sub)
                tok_cnt += ct[0].shape[0]
    train_mean = (totals / tok_cnt).float().cpu()

    torch.manual_seed(seed)
    op = O66.ExperienceOperator66(
        train_mean,
        content_ids=content_ids,
        syntax_ids=syntax_ids,
        value_ids=value_ids,
        delta=True,
        unary_only=unary_only,
        seed=seed + 17,
        kappa_init=0.25,
    ).to(device)

    # Separate parameter groups: higher LR for syntax gates/dist, clean LR for value/rates/readout
    gate_p, other_p = [], []
    for pname, p in op.named_parameters():
        if pname.startswith(("syntax_trunk", "head_", "read_refractory", "write_refractory")) or "dist_logit" in pname or "raw_unary_scale" in pname:
            gate_p.append(p)
        else:
            other_p.append(p)
    opt = torch.optim.AdamW([
        {"params": gate_p, "lr": 3.0e-3, "weight_decay": 0.01},
        {"params": other_p, "lr": 1.2e-3, "weight_decay": 0.01},
    ], foreach=False)

    def bce_weighted(prob, target, mask, pos_w=6.0):
        p = prob.clamp(1e-5, 1.0 - 1e-5)
        w = torch.where(target > 0.5, torch.full_like(target, pos_w), torch.ones_like(target)) * mask.float()
        loss = -(target * p.log() + (1.0 - target) * (1.0 - p).log()) * w
        return loss.sum() / w.sum().clamp_min(1.0)

    def pad_1d(lists, fill=0.0):
        ml = max(len(x) for x in lists)
        t = torch.full((len(lists), ml), fill, dtype=torch.float32, device=device)
        for i, row in enumerate(lists):
            t[i, :len(row)] = torch.tensor(row, dtype=torch.float32, device=device)
        return t

    # Pre-pack reusable tensors for fast batched training!
    rng = random.Random(seed + 99)
    t_start = time.perf_counter()
    t_100_start = None
    sec_per_100 = None
    curve = []

    for step in range(steps):
        if step == 100:
            torch.cuda.synchronize()
            t_100_start = time.perf_counter()
        if step == 200:
            torch.cuda.synchronize()
            sec_per_100 = time.perf_counter() - t_100_start

        sc = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps - 1)))
        opt.param_groups[0]["lr"] = 3.0e-3 * sc
        opt.param_groups[1]["lr"] = 1.2e-3 * sc
        op.train()
        opt.zero_grad(set_to_none=True)

        # Sample 8 pairs (both mirrored sides = 16 mixed streams; 50/50 pn & np clause order + independent write/query clause-perm on role_swap!)
        batch_pairs = rng.sample(sanity_items, 8)
        w_caps, w_wt, w_rt, w_sa, w_sv, pos_c_ix, neg_c_ix = [], [], [], [], [], [], []
        q_caps, q_rtg, q_ret, q_sa, r1_ix, r2_ix, q_y1, q_y2 = [], [], [], [], [], [], [], []

        for it in batch_pairs:
            qtag = "norm" if (step % 2 == 0) else "swap"
            q_perm = rng.randrange(len(it["queries_by_perm"]))
            qd = it["queries_by_perm"][q_perm][qtag]
            for s in it["sides"]:
                w_perm = rng.randrange(len(s["mix_by_perm"]))
                ord_k = rng.choice(("pn", "np"))
                md = s["mix_by_perm"][w_perm][ord_k]
                w_caps.append(cap_bank[tuple(md["mix_ids"])])
                w_wt.append(md["w_tgt"]); w_rt.append(md["ret_tgt"])
                w_sa.append(md["sa_tgt"]); w_sv.append(md["sv_tgt"])
                pos_c_ix.append(md["pos_commit"]); neg_c_ix.append(md["neg_commit"])

                q_caps.append(cap_bank[tuple(qd["ids"])])
                q_rtg.append(qd["r_tgt"]); q_ret.append(qd["ret_tgt"]); q_sa.append(qd["sa_tgt"])
                r1_ix.append(qd["read_idx1"]); r2_ix.append(qd["read_idx2"])
                y1 = 1.0 if qd["key1"] == s["pos_key"] else -1.0
                y2 = 1.0 if qd["key2"] == s["pos_key"] else -1.0
                q_y1.append(y1); q_y2.append(y2)

        Bsz = len(w_caps)
        wx, wm = pack_layer_tuples(w_caps, device)
        qx, qm = pack_layer_tuples(q_caps, device)
        row_ix = torch.arange(Bsz, device=device)

        st0 = op.initial(Bsz, device, torch.bfloat16)
        st_end, w_scan = op.update_sequence(st0, wx, wm, hard_write_thresh=None)
        q_scan = op.scan_sequence(qx, qm)
        _, q_scores, _, _, _, _ = op.read_seq_from_single_state(st_end, q_scan["r_seq"])

        # 1) Gate auxiliary losses (LOSS ONLY — never passed into forward!)
        l_gate = (
            bce_weighted(w_scan["g_write"], pad_1d(w_wt), wm, pos_w=8.0)
            + bce_weighted(w_scan["f_gate"], pad_1d(w_rt, fill=1.0), wm, pos_w=1.0)
            + 0.25 * bce_weighted(w_scan["sal_addr"], pad_1d(w_sa), wm, pos_w=2.0)
            + 0.25 * bce_weighted(w_scan["sal_val"], pad_1d(w_sv), wm, pos_w=2.0)
            + bce_weighted(q_scan["g_read"], pad_1d(q_rtg), qm, pos_w=12.0)
            + bce_weighted(q_scan["f_gate"], pad_1d(q_ret, fill=1.0), qm, pos_w=1.0)
            + 0.25 * bce_weighted(q_scan["sal_addr"], pad_1d(q_sa), qm, pos_w=3.0)
        )

        # 2) Value reconstruction loss at event commit sites (+1 on pos clause, -1 on neg clause — independent of clause order!)
        v_pos_c = w_scan["v_seq"][row_ix, pos_c_ix]
        v_neg_c = w_scan["v_seq"][row_ix, neg_c_ix]
        ones_b = torch.ones(Bsz, device=device)
        l_val = (
            F.mse_loss(op.reconstruct(v_pos_c), ones_b)
            + F.mse_loss(op.reconstruct(v_neg_c), -ones_b)
            + 0.4 * F.mse_loss(op.reconstruct_per_bank(v_pos_c), ones_b[:, None].expand(-1, 4))
            + 0.4 * F.mse_loss(op.reconstruct_per_bank(v_neg_c), -ones_b[:, None].expand(-1, 4))
        )

        # 3) Address consistency (write R == query R AND pos R == neg R for same entity across clause perms!) + contrastive separation
        rw_pos = w_scan["r_seq"][row_ix, pos_c_ix].flatten(1)
        rw_neg = w_scan["r_seq"][row_ix, neg_c_ix].flatten(1)
        rq1 = q_scan["r_seq"][row_ix, r1_ix].flatten(1)
        rq2 = q_scan["r_seq"][row_ix, r2_ix].flatten(1)
        ev_idx = torch.arange(0, Bsz, 2, device=device)
        od_idx = ev_idx + 1
        l_addr_pn = (
            (1.0 - F.cosine_similarity(rw_pos[ev_idx], rw_neg[od_idx], dim=-1)).mean()
            + (1.0 - F.cosine_similarity(rw_neg[ev_idx], rw_pos[od_idx], dim=-1)).mean()
        )
        rq_pos = torch.where(torch.tensor(q_y1, device=device)[:, None] > 0, rq1, rq2)
        rq_neg = torch.where(torch.tensor(q_y1, device=device)[:, None] > 0, rq2, rq1)
        l_addr_wq = (
            (1.0 - F.cosine_similarity(rw_pos, rq_pos, dim=-1)).mean()
            + (1.0 - F.cosine_similarity(rw_neg, rq_neg, dim=-1)).mean()
        )
        l_contrast = (
            F.relu(F.cosine_similarity(rw_pos, rw_neg, dim=-1) - 0.15).square().mean()
            + F.relu(F.cosine_similarity(rq1, rq2, dim=-1) - 0.15).square().mean()
        )

        # 4) Single-clause utterance supervision (4 pairs -> 8 streams: pos & neg of same entity -> eliminates multi-clause-only bias!)
        s_pairs = rng.sample(sanity_items, 4)
        sc_caps, sc_wt, sc_rt, sc_sa, sc_sv, sc_cm, sc_pol = [], [], [], [], [], [], []
        for it in s_pairs:
            # Alternate entity A (sides[0].single_pos + sides[1].single_neg) and entity B (sides[1].single_pos + sides[0].single_neg)
            pair_s = (
                (it["sides"][0]["single_pos"], it["sides"][1]["single_neg"])
                if ((step + hash(it["id"])) % 2 == 0)
                else (it["sides"][1]["single_pos"], it["sides"][0]["single_neg"])
            )
            for sd in pair_s:
                sc_caps.append(cap_bank[tuple(sd["ids"])])
                sc_wt.append(sd["w_tgt"]); sc_rt.append(sd["ret_tgt"])
                sc_sa.append(sd["sa_tgt"]); sc_sv.append(sd["sv_tgt"])
                sc_cm.append(sd["commit_idx"]); sc_pol.append(sd["pol"])
        sx, sm = pack_layer_tuples(sc_caps, device)
        s_scan = op.scan_sequence(sx, sm)
        s_rix = torch.arange(len(sc_caps), device=device)
        s_pol_t = torch.tensor(sc_pol, dtype=torch.float32, device=device)
        sv_c = s_scan["v_seq"][s_rix, sc_cm]
        sr_c = s_scan["r_seq"][s_rix, sc_cm].flatten(1)
        s_ev = torch.arange(0, len(sc_caps), 2, device=device)
        l_single = (
            0.5 * (
                bce_weighted(s_scan["g_write"], pad_1d(sc_wt), sm, pos_w=8.0)
                + bce_weighted(s_scan["f_gate"], pad_1d(sc_rt, fill=1.0), sm, pos_w=1.0)
                + 0.25 * bce_weighted(s_scan["sal_addr"], pad_1d(sc_sa), sm, pos_w=2.0)
                + 0.25 * bce_weighted(s_scan["sal_val"], pad_1d(sc_sv), sm, pos_w=2.0)
            )
            + 0.8 * (
                F.mse_loss(op.reconstruct(sv_c), s_pol_t)
                + 0.4 * F.mse_loss(op.reconstruct_per_bank(sv_c), s_pol_t[:, None].expand(-1, 4))
            )
            + 0.4 * (1.0 - F.cosine_similarity(sr_c[s_ev], sr_c[s_ev + 1], dim=-1)).mean()
        )

        # 5) End-to-end differentiable read loss (MSE + pairwise logistic margin)
        sc1 = q_scores[row_ix, r1_ix]
        sc2 = q_scores[row_ix, r2_ix]
        ty1 = torch.tensor(q_y1, device=device)
        ty2 = torch.tensor(q_y2, device=device)
        margin = (sc1 - sc2) * (ty1 - ty2).sign()
        l_read = 0.5 * (F.mse_loss(sc1, ty1) + F.mse_loss(sc2, ty2)) + 0.5 * F.softplus(-2.0 * margin).mean()

        total = l_read + 0.6 * l_val + 0.5 * l_gate + 0.5 * (l_addr_pn + l_addr_wq) + 1.0 * l_contrast + 0.5 * l_single
        total.backward()
        gn = B.gradient_step(op, opt)
        if (step + 1) % 60 == 0 or (step + 1) == steps:
            curve.append(dict(
                step=step + 1, total=float(total.detach()), read=float(l_read.detach()),
                val=float(l_val.detach()), gate=float(l_gate.detach()),
                addr=float((l_addr_pn + l_addr_wq).detach()), contrast=float(l_contrast.detach()),
                grad_norm=gn,
            ))
            if not unary_only:
                print(
                    f"[66a-1] step={step+1}/{steps} tot={float(total.detach()):.4f} "
                    f"read={float(l_read.detach()):.4f} val={float(l_val.detach()):.4f} "
                    f"gate={float(l_gate.detach()):.4f} addr={float((l_addr_pn+l_addr_wq).detach()):.4f} "
                    f"ctr={float(l_contrast.detach()):.4f}",
                    flush=True,
                )

    train_sec = time.perf_counter() - t_start
    op.eval().requires_grad_(False)

    # ---------------- Full Zero-Span-At-Eval Verification ----------------
    with torch.no_grad():
        pair_both_norm, pair_both_swap, pair_both_np, swap_consist_list = [], [], [], []
        by_cat = defaultdict(list)
        role_swap_cross_hits = []
        short_hits = []
        same_addr_cos, opp_val_hits = [], []
        g_read_loc_hits = []

        def eval_query_pure(st_s, qd, pos_key):
            qx, qm = pack_layer_tuples([cap_bank[tuple(qd["ids"])]], device)
            q_sc = op.scan_sequence(qx, qm)
            _, sc_seq, _, _, _, _ = op.read_seq_from_single_state(st_s, q_sc["r_seq"])
            p1, p2 = self_detect_top2_read_peaks(q_sc["g_read"][0], min_sep=2)
            loc_ok = int(
                (qd["opt1_span"][0] <= p1 <= qd["opt1_span"][1])
                and (qd["opt2_span"][0] <= p2 <= qd["opt2_span"][1])
            )
            chosen_key = qd["key1"] if float(sc_seq[0, p1]) > float(sc_seq[0, p2]) else qd["key2"]
            return int(chosen_key == pos_key), chosen_key, loc_ok

        for it in sanity_items:
            # Write each side on BOTH pn and np mixed utterances using pure causal hard_write_thresh=0.5 (ZERO external spans!)
            side_states_pn, side_states_np = [], []
            for s in it["sides"]:
                wx_pn, wm_pn = pack_layer_tuples([cap_bank[tuple(s["mix_by_perm"][0]["pn"]["mix_ids"])]], device)
                st_pn, _ = op.update_sequence(op.initial(1, device, torch.bfloat16), wx_pn, wm_pn, hard_write_thresh=0.5)
                side_states_pn.append(st_pn)
                wx_np, wm_np = pack_layer_tuples([cap_bank[tuple(s["mix_by_perm"][0]["np"]["mix_ids"])]], device)
                st_np, _ = op.update_sequence(op.initial(1, device, torch.bfloat16), wx_np, wm_np, hard_write_thresh=0.5)
                side_states_np.append(st_np)

            side_norm_ok, side_swap_ok, side_np_ok = [], [], []
            for side_i, s in enumerate(it["sides"]):
                st_pn = side_states_pn[side_i]
                st_np = side_states_np[side_i]
                h_n, ch_n, l_n = eval_query_pure(st_pn, it["queries_by_perm"][0]["norm"], s["pos_key"])
                h_s, ch_s, l_s = eval_query_pure(st_pn, it["queries_by_perm"][0]["swap"], s["pos_key"])
                h_np, _, l_np = eval_query_pure(st_np, it["queries_by_perm"][0]["norm"], s["pos_key"])
                g_read_loc_hits.extend([l_n, l_s, l_np])
                side_norm_ok.append(h_n); side_swap_ok.append(h_s); side_np_ok.append(h_np)
                swap_consist_list.append(int(ch_n == ch_s))
                if it["category"] == "short_entity":
                    short_hits.extend([h_n, h_s])

            both_n = int(all(side_norm_ok))
            both_s = int(all(side_swap_ok))
            both_np = int(all(side_np_ok))
            pair_both_norm.append(both_n)
            pair_both_swap.append(both_s)
            pair_both_np.append(both_np)
            by_cat[it["category"]].append(both_n)

            # Role-swap cross-clause-permutation anti-shortcut evaluation (write perm 0 -> query perm 1, AND write perm 1 -> query perm 0!)
            if it["has_clause_perm"]:
                for w_p, q_p in ((0, 1), (1, 0)):
                    ok_pair = []
                    for s in it["sides"]:
                        wx_c, wm_c = pack_layer_tuples([cap_bank[tuple(s["mix_by_perm"][w_p]["pn"]["mix_ids"])]], device)
                        st_c, _ = op.update_sequence(op.initial(1, device, torch.bfloat16), wx_c, wm_c, hard_write_thresh=0.5)
                        hc, _, _ = eval_query_pure(st_c, it["queries_by_perm"][q_p]["norm"], s["pos_key"])
                        ok_pair.append(hc)
                    role_swap_cross_hits.append(int(all(ok_pair)))

            # G1_same_addr_opp_val: compare single_pos vs single_neg for BOTH ent_a and ent_b
            for sp_d, sn_d in (
                (it["sides"][0]["single_pos"], it["sides"][1]["single_neg"]),
                (it["sides"][1]["single_pos"], it["sides"][0]["single_neg"]),
            ):
                xp, mp = pack_layer_tuples([cap_bank[tuple(sp_d["ids"])]], device)
                xn, mn = pack_layer_tuples([cap_bank[tuple(sn_d["ids"])]], device)
                scp = op.scan_sequence(xp, mp)
                scn = op.scan_sequence(xn, mn)
                cp_idx = int(scp["g_write"][0].argmax().item())
                cn_idx = int(scn["g_write"][0].argmax().item())
                rp = scp["r_seq"][0, cp_idx].flatten()
                rn = scn["r_seq"][0, cn_idx].flatten()
                same_addr_cos.append(float(F.cosine_similarity(rp[None], rn[None])))
                vp = float(op.reconstruct(scp["v_seq"][0:1, cp_idx]).item())
                vn = float(op.reconstruct(scn["v_seq"][0:1, cn_idx]).item())
                opp_val_hits.append(int(vp > 0.0 and vn < 0.0))

        # G1_repeat_reinforce: 1, 2, 4, 8, 32 identical repeats + 4 reversals on 8 diverse pairs (first 2 of each category!)
        rep_pairs = [sanity_items[i] for i in (0, 1, 4, 5, 8, 9, 12, 13)]
        rep_ckpts = (1, 2, 4, 8, 32)
        rep_hits = {str(n): [] for n in rep_ckpts}
        rep_scores = {str(n): [] for n in rep_ckpts}
        rev4_hits, rev4_scores = [], []
        for it in rep_pairs:
            sp_d = it["sides"][0]["single_pos"]
            sn_d = it["sides"][1]["single_neg"]
            xp, mp = pack_layer_tuples([cap_bank[tuple(sp_d["ids"])]], device)
            xn, mn = pack_layer_tuples([cap_bank[tuple(sn_d["ids"])]], device)
            qd = it["queries_by_perm"][0]["norm"]
            qx, qm = pack_layer_tuples([cap_bank[tuple(qd["ids"])]], device)
            q_sc = op.scan_sequence(qx, qm)
            p1, p2 = self_detect_top2_read_peaks(q_sc["g_read"][0], min_sep=2)

            st_r = op.initial(1, device, torch.bfloat16)
            for step_i in range(1, 33):
                st_r, _ = op.update_sequence(st_r, xp, mp, hard_write_thresh=0.5)
                if step_i in rep_ckpts:
                    _, sc_r, _, _, _, _ = op.read_seq_from_single_state(st_r, q_sc["r_seq"])
                    sv = float(sc_r[0, p1])
                    rep_scores[str(step_i)].append(sv)
                    rep_hits[str(step_i)].append(int(sv > 0.0))
            for _ in range(4):
                st_r, _ = op.update_sequence(st_r, xn, mn, hard_write_thresh=0.5)
            _, sc_rev, _, _, _, _ = op.read_seq_from_single_state(st_r, q_sc["r_seq"])
            sv_rev = float(sc_rev[0, p1])
            rev4_scores.append(sv_rev)
            rev4_hits.append(int(sv_rev < 0.0))

        # G1_zero_noop_and_prefix + sign-symmetric eta verification
        it0 = sanity_items[0]
        wx0, wm0 = pack_layer_tuples([cap_bank[tuple(it0["sides"][0]["mix_by_perm"][0]["pn"]["mix_ids"])]], device)
        st_nz, sc_w0 = op.update_sequence(op.initial(1, device, torch.bfloat16), wx0, wm0, hard_write_thresh=0.5)
        st_noop = op.update_event(st_nz, sc_w0["r_seq"][:, 0], sc_w0["v_seq"][:, 0], torch.zeros(1, device=device))
        noop_exact = bool(torch.equal(st_noop.view(torch.int16), st_nz.view(torch.int16)))
        noop_max_abs = float((st_noop.float() - st_nz.float()).abs().max())

        # S=0 exact zero readout & score
        qx0, qm0 = pack_layer_tuples([cap_bank[tuple(it0["queries_by_perm"][0]["norm"]["ids"])]], device)
        q_sc0 = op.scan_sequence(qx0, qm0)
        z_ro, z_sc, z_ts, z_cs, _, z_act = op.read_seq_from_single_state(op.initial(1, device, torch.bfloat16), q_sc0["r_seq"])
        s0_max_abs = max(float(z_ro.abs().max()), float(z_sc.abs().max()), float(z_ts.abs().max()), float(z_cs.abs().max()))

        # Sign-symmetric eta(+v) == eta(-v) check
        v_test = sc_w0["v_seq"][:, 0]
        e_test = torch.randn_like(v_test)
        eta_p = torch.stack([b.rates(v_test[:, i], e_test[:, i])[0] for i, b in enumerate(op.banks)], dim=1)
        eta_m = torch.stack([b.rates(-v_test[:, i], -e_test[:, i])[0] for i, b in enumerate(op.banks)], dim=1)
        eta_sym_max_abs = float((eta_p - eta_m).abs().max())

        # Strict causal prefix invariance on full contextualized query prompt (same prefix through opt1, different opt2 & suffix)
        qd0 = it0["queries_by_perm"][0]["norm"]
        L_pre = qd0["opt1_span"][1]
        ids_q1 = qd0["ids"]
        ids_q2 = ids_q1[:L_pre] + reader.tk.encode("还是完全不同的另一款替代品并且加长测试后缀文本？", add_special_tokens=False)
        cap_pre = capture_layers_66(reader, [ids_q1, ids_q2], layer_spec)
        xh1, mh1 = pack_layer_tuples([cap_pre[0]], device)
        xh2, mh2 = pack_layer_tuples([cap_pre[1]], device)
        sc1_p = op.scan_sequence(xh1, mh1)
        sc2_p = op.scan_sequence(xh2, mh2)
        _, sq1_p, ts1_p, cs1_p, _, _ = op.read_seq_from_single_state(st_nz, sc1_p["r_seq"])
        _, sq2_p, ts2_p, cs2_p, _, _ = op.read_seq_from_single_state(st_nz, sc2_p["r_seq"])
        prefix_diffs = dict(
            r_seq=float((sc1_p["r_seq"][:, :L_pre] - sc2_p["r_seq"][:, :L_pre]).abs().max()),
            v_seq=float((sc1_p["v_seq"][:, :L_pre] - sc2_p["v_seq"][:, :L_pre]).abs().max()),
            g_write=float((sc1_p["g_write"][:, :L_pre] - sc2_p["g_write"][:, :L_pre]).abs().max()),
            g_read=float((sc1_p["g_read"][:, :L_pre] - sc2_p["g_read"][:, :L_pre]).abs().max()),
            f_gate=float((sc1_p["f_gate"][:, :L_pre] - sc2_p["f_gate"][:, :L_pre]).abs().max()),
            score=float((sq1_p[:, :L_pre] - sq2_p[:, :L_pre]).abs().max()),
        )

        # G1_1024_stability: 1,024 sequential BF16 event updates + dialogue-turn aging (including untouched slot reaching age=1024 exact!)
        st_stab = op.initial(1, device, torch.bfloat16)
        st_age_test = op.update_event(op.initial(1, device, torch.bfloat16), sc_w0["r_seq"][:, 0], sc_w0["v_seq"][:, 0], torch.ones(1, device=device))
        for _ in range(1024):
            st_age_test = op.advance_turn_age(st_age_test)
        age_crow = st_age_test[0, 0, 0, O66.WIDTH + O66.N_PROTOS, :].float().cpu()
        age_lo_1024 = float(age_crow[2 * O66.N_PROTOS])
        age_hi_1024 = float(age_crow[3 * O66.N_PROTOS])
        age_dec_1024 = float(op.decode_age(st_age_test)[0, 0])

        ev_pool = []
        for it in sanity_items[:8]:
            for side_i in (0, 1):
                md_e = it["sides"][side_i]["mix_by_perm"][0]["pn"]
                wx_e, wm_e = pack_layer_tuples([cap_bank[tuple(md_e["mix_ids"])]], device)
                sc_e = op.scan_sequence(wx_e, wm_e)
                ev_pool.append((sc_e["r_seq"][:, md_e["pos_commit"]], sc_e["v_seq"][:, md_e["pos_commit"]]))
        finite_all = True
        zero_reads = 0
        max_mat_abs = 0.0
        one_q = torch.ones(1, device=device)
        for t_s in range(1024):
            r_ev, v_ev = ev_pool[t_s % len(ev_pool)]
            st_stab = op.advance_turn_age(st_stab)
            st_stab = op.update_event(st_stab, r_ev, v_ev, one_q)
            ro_s, _, _, _, _, _ = op.read_single(st_stab, r_ev)
            finite_all = finite_all and bool(torch.isfinite(st_stab).all() and torch.isfinite(ro_s).all())
            max_mat_abs = max(max_mat_abs, float(st_stab[:, :, :, :O66.WIDTH, :].abs().max()))
            if float(ro_s.abs().max()) == 0.0:
                zero_reads += 1

        stability_1024 = dict(
            events=1024,
            state_bytes=int(st_stab[0].numel() * st_stab.element_size()),
            state_shape=list(st_stab[0].shape),
            finite=finite_all,
            zero_read_rate=zero_reads / 1024.0,
            state_max_abs=max_mat_abs,
            age_lo_1024=age_lo_1024,
            age_hi_1024=age_hi_1024,
            age_decoded_1024=age_dec_1024,
            age_exact_1024=bool(age_lo_1024 == 0.0 and age_hi_1024 == 4.0 and age_dec_1024 == 1024.0),
            passed=bool(
                finite_all and zero_reads == 0 and max_mat_abs < 2.0
                and age_lo_1024 == 0.0 and age_hi_1024 == 4.0
                and int(st_stab[0].numel() * st_stab.element_size()) == O66.STATE_BYTES
            ),
        )

    return dict(
        unary_only=unary_only,
        selected_content_layers=list(selected_content),
        params=int(sum(p.numel() for p in op.parameters())),
        steps=steps,
        train_seconds=train_sec,
        seconds_per_100_steps=sec_per_100,
        curve=curve,
        mirror_pair_both_norm=float(np.mean(pair_both_norm)),
        mirror_pair_both_norm_hits=int(sum(pair_both_norm)),
        mirror_pair_both_swap=float(np.mean(pair_both_swap)),
        mirror_pair_both_np=float(np.mean(pair_both_np)),
        ab_swap_consistency=float(np.mean(swap_consist_list)),
        g_read_peak_loc_rate=float(np.mean(g_read_loc_hits)),
        by_category_pair_both={k: dict(n=len(v), hits=int(sum(v)), rate=float(np.mean(v))) for k, v in sorted(by_cat.items())},
        role_swap_cross_perm=dict(
            n=len(role_swap_cross_hits),
            hits=int(sum(role_swap_cross_hits)),
            rate=float(np.mean(role_swap_cross_hits)),
        ),
        short_entity_acc=float(np.mean(short_hits)),
        short_entity_hits=int(sum(short_hits)),
        short_entity_total=len(short_hits),
        same_addr_opp_val=dict(
            n_entities=len(same_addr_cos),
            cos_R_pos_vs_neg_mean=float(np.mean(same_addr_cos)),
            cos_R_pos_vs_neg_min=float(np.min(same_addr_cos)),
            opp_value_sign_rate=float(np.mean(opp_val_hits)),
        ),
        repeat_reinforce=dict(
            n_entities=len(rep_pairs),
            by_step={
                k: dict(sign_acc=float(np.mean(rep_hits[k])), score_mean=float(np.mean(rep_scores[k])))
                for k in rep_hits
            },
            after_4_reversals=dict(sign_acc=float(np.mean(rev4_hits)), score_mean=float(np.mean(rev4_scores))),
        ),
        zero_noop_and_prefix=dict(
            noop_exact_bit_equal=noop_exact,
            noop_max_abs=noop_max_abs,
            s0_max_abs=s0_max_abs,
            eta_sign_sym_max_abs=eta_sym_max_abs,
            prefix_invariance_max_abs=prefix_diffs,
            prefix_exact_zero=all(v == 0.0 for v in prefix_diffs.values()),
        ),
        stability_1024=stability_1024,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    out_dir = args.run_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    blocked = install_blind_guard(out_dir)
    static_nodes_66 = static_scan_exp_operator_66()
    print(f"[66a-gates] blind guard active ({blocked} probes blocked) | AST static scan exp_operator_66.py PASSED ({static_nodes_66} nodes)", flush=True)

    check(torch.cuda.is_available(), "local GPU required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()

    reader = C65.make_reader()
    before = reader.base_before
    check(before == BASE, "frozen base weight mismatch before run")
    op65d, weights_65d = load_pinned_65d_causal(reader)

    # ---------------- STAGE 66a-0 ----------------
    t0_start = time.perf_counter()
    plan = D65.training_plan_65d(False)
    dev_worlds = [D65.writer_world_65d("dev_ood", dim, seed, drift=drift, extra_1diff=0) for dim, drift, seed in plan["dev_ood"]]

    cfg_texts = [t for w in dev_worlds for t in ([r["text"] for r in w["history"]] + [x for q in w["queries"] for x in q["texts"]])]
    fb_texts = [t for w in dev_worlds for stream in w["feedback"] for t in stream]
    cache = C65.FastLayerCache(reader, config_texts=cfg_texts, feedback_texts=fb_texts)
    states_by_world, encoded_worlds = [], []
    with torch.no_grad():
        for w in dev_worlds:
            enc = C65.encode_world_raw(op65d, cache, w)
            st = op65d.initial(2, reader.device, torch.bfloat16)
            for t in range(len(enc["history_raw"])):
                st = op65d.update_raw(st, enc["history_raw"][t].expand(2, -1, -1, -1), enc["pooled"][:, t], enc["value"][:, t])
            states_by_world.append(st.cpu().contiguous())
            encoded_worlds.append(dict(
                history_raw=enc["history_raw"].cpu(),
                questions_raw=enc["questions_raw"].cpu(),
                pooled=enc["pooled"].cpu(),
                value=enc["value"].cpu(),
            ))
    del cache
    gc.collect()

    check_0a, selected_content = run_check_0a(reader, op65d, dev_worlds, states_by_world)
    print(
        f"[66a-0A] cells: std/std={check_0a['cells']['std_u_std_gate']['accuracy']:.4f} "
        f"ctxU/stdG={check_0a['cells']['ctx_u_std_gate']['accuracy']:.4f} "
        f"stdU/ctxG={check_0a['cells']['std_u_ctx_gate']['accuracy']:.4f} "
        f"ctxU/ctxG={check_0a['cells']['ctx_u_ctx_gate']['accuracy']:.4f} | "
        f"drift L0/2={check_0a['drift_L0_L2_mean']:.4f} vs L4/5={check_0a['drift_L4_L5_mean']:.4f} | "
        f"SELECTED CONTENT={selected_content}",
        flush=True,
    )
    check_0b, dev_aux = run_check_0b(reader, op65d, dev_worlds, states_by_world, encoded_worlds)
    print(
        f"[66a-0B] R3_log_var+fixed_mu_run: exact_sign={check_0b['R3_log_var_fixed_mu_run']['exact_sign_acc']:.3f} "
        f"para_flip={check_0b['R3_log_var_fixed_mu_run']['para_flip_rate']:.3f} "
        f"pair_opp={check_0b['R3_log_var_fixed_mu_run']['pairwise_vs_opp_acc']:.3f} "
        f"oldA={check_0b['R3_log_var_fixed_mu_run']['old_topic_a_acc']:.3f}",
        flush=True,
    )
    check_0c = run_check_0c(op65d, weights_65d, dev_aux)
    print(
        f"[66a-0C] legacy n=1/2/32 exact_sc: "
        f"{check_0c['legacy_relative_only_repeat']['1']['exact_score_mean']:+.3f} / "
        f"{check_0c['legacy_relative_only_repeat']['2']['exact_score_mean']:+.3f} / "
        f"{check_0c['legacy_relative_only_repeat']['32']['exact_score_mean']:+.3f} | "
        f"new 4abs+4rel n=1/2/32/rev4: "
        f"{check_0c['new_4abs_4rel_repeat']['1']['exact_score_mean']:+.3f} / "
        f"{check_0c['new_4abs_4rel_repeat']['2']['exact_score_mean']:+.3f} / "
        f"{check_0c['new_4abs_4rel_repeat']['32']['exact_score_mean']:+.3f} / "
        f"{check_0c['new_4abs_4rel_after_4_reversals']['exact_score_mean']:+.3f} "
        f"(rev_sign={check_0c['new_4abs_4rel_after_4_reversals']['exact_sign_acc']:.3f})",
        flush=True,
    )
    sec_66a0 = time.perf_counter() - t0_start

    # Free 66a-0 state buffers before 66a-1
    del op65d, weights_65d, states_by_world, encoded_worlds, dev_aux
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- STAGE 66a-1 ----------------
    t1_start = time.perf_counter()
    sanity_items = build_sanity_dataset(reader)
    res_full = train_and_eval_66a1(reader, selected_content, sanity_items, unary_only=False, steps=args.steps, seed=SEED + 500)
    res_unary = train_and_eval_66a1(reader, selected_content, sanity_items, unary_only=True, steps=args.steps, seed=SEED + 500)
    sec_66a1 = time.perf_counter() - t1_start

    # Evaluate all 7 hard 66a-1 pass criteria!
    full_rs_canon = res_full["by_category_pair_both"]["role_swap"]["rate"]
    unary_rs_canon = res_unary["by_category_pair_both"]["role_swap"]["rate"]
    full_rs = res_full["role_swap_cross_perm"]["rate"]
    unary_rs = res_unary["role_swap_cross_perm"]["rate"]
    rep_all_ok = all(v["sign_acc"] >= 0.95 for v in res_full["repeat_reinforce"]["by_step"].values())
    rev_ok = res_full["repeat_reinforce"]["after_4_reversals"]["sign_acc"] >= 0.95
    gates_66a1 = {
        "G1_overfit_mirror_pair_both": bool(
            res_full["mirror_pair_both_norm"] >= 0.90
            and res_full["mirror_pair_both_np"] >= 0.90
            and res_full["ab_swap_consistency"] >= 0.90
        ),
        "G1_short_entity": bool(res_full["short_entity_acc"] >= 0.90),
        "G1_repeat_reinforce_and_reversal": bool(rep_all_ok and rev_ok),
        "G1_same_addr_opp_val": bool(
            res_full["same_addr_opp_val"]["cos_R_pos_vs_neg_mean"] >= 0.70
            and res_full["same_addr_opp_val"]["opp_value_sign_rate"] == 1.0
        ),
        "G1_unary_only_anti_shortcut": bool(full_rs >= 0.75 and (full_rs - unary_rs) >= 0.25),
        "G1_zero_noop_and_prefix": bool(
            res_full["zero_noop_and_prefix"]["noop_exact_bit_equal"]
            and res_full["zero_noop_and_prefix"]["prefix_exact_zero"]
            and res_full["zero_noop_and_prefix"]["s0_max_abs"] == 0.0
            and res_full["zero_noop_and_prefix"]["eta_sign_sym_max_abs"] == 0.0
        ),
        "G1_1024_stability": bool(res_full["stability_1024"]["passed"]),
    }
    gates_66a1["all_passed"] = all(gates_66a1.values())

    torch.cuda.synchronize()
    after = reader.verify()
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    check(before == after == BASE, "frozen base weight changed")
    check(peak_gib <= 11.5, f"peak VRAM {peak_gib:.3f} GiB > 11.5 GiB")
    spent = time.perf_counter() - started

    scripts = {
        "exp_operator_66": sha(ROOT / "exp_operator_66.py"),
        "stage2_route2_66a_gates": sha(ROOT / "stage2_route2_66a_gates.py"),
        "exp_operator_66_causal": sha(ROOT / "exp_operator_66_causal.py"),
        "exp_operator_65c": sha(ROOT / "exp_operator_65c.py"),
    }
    result = dict(
        experiment="4B-66a-gates",
        base=BASE,
        pinned_selected_op_sha256=PIN_OP65D_WEIGHTS,
        scripts=scripts,
        static_nodes_66=static_nodes_66,
        blocked_probes=blocked,
        seconds_total=spent,
        seconds_66a0=sec_66a0,
        seconds_66a1=sec_66a1,
        peak_gib=peak_gib,
        oom=0,
        colab_cu=0,
        stage_66a0=dict(check_0a=check_0a, check_0b=check_0b, check_0c=check_0c),
        stage_66a1=dict(
            full=res_full,
            unary_only_ablation=dict(
                mirror_pair_both_norm=res_unary["mirror_pair_both_norm"],
                mirror_pair_both_np=res_unary["mirror_pair_both_np"],
                by_category_pair_both=res_unary["by_category_pair_both"],
                role_swap_cross_perm=res_unary["role_swap_cross_perm"],
                role_swap_canon_gap_full_minus_unary=(full_rs_canon - unary_rs_canon),
                role_swap_cross_gap_full_minus_unary=(full_rs - unary_rs),
                train_seconds=res_unary["train_seconds"],
            ),
            gates=gates_66a1,
        ),
    )
    res_path = out_dir / "result.json"
    if res_path.exists():
        res_path.unlink()
    save(res_path, result)

    man_path = out_dir / "gates.manifest.json"
    if man_path.exists():
        man_path.unlink()
    save(
        man_path,
        dict(
            phase="66a_0_and_1",
            pid=os.getpid(),
            before=before,
            after=after,
            oom=0,
            colab_cu=0,
            blocked=blocked,
            peak_gib=peak_gib,
            seconds=spent,
            scripts=scripts,
            files={"result.json": sha(res_path)},
        ),
    )
    n_pass = sum(int(v) for k, v in gates_66a1.items() if k != "all_passed")
    print(
        f"GATES_66A_OK static_nodes={static_nodes_66} content={list(selected_content)} "
        f"mirror_both={res_full['mirror_pair_both_norm']:.4f} swap_cons={res_full['ab_swap_consistency']:.4f} "
        f"short={res_full['short_entity_acc']:.4f} role_swap(full/unary)={full_rs:.2f}/{unary_rs:.2f} "
        f"gates={n_pass}/7 all_passed={gates_66a1['all_passed']} "
        f"sec_100={res_full['seconds_per_100_steps']:.1f}s peak_gib={peak_gib:.3f} seconds={spent:.1f}s oom=0 colab_cu=0",
        flush=True,
    )


if __name__ == "__main__":
    main()
