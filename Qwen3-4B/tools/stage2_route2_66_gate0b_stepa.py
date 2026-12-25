"""Gate 0b Step A: Zero-training dev_ood-only Span-Free feasibility, causal equivalence, routing, 1-shot recall, and boundary diagnostic probe."""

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
import sys
import time

sys.dont_write_bytecode = True
os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
)

import ast
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file

import exp_operator_65c as O65c
import exp_operator_66_causal as O
import stage2_route2_65b as B
import stage2_route2_65c as C65
import stage2_route2_65d as D65

old, S, E, D = B.old, B.S, B.E, B.D
check, read, save, sha = B.check, B.read, B.save, B.sha
BASE, RUNS, CHOICES, RATING_SCALE = B.BASE, B.RUNS, B.CHOICES, B.RATING_SCALE
ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
CACHE_RUNS = (PROJECT_ROOT / ".cache" / "experiments" / "runs").resolve()

OLD65D = RUNS / "4B-65d-full"
PIN_OP65D_WEIGHTS = "37a0f1dee13ff7f074d9173fb44dcb40c4ef43b0b2d45092df25454e57c73244"
OUT_DIR = RUNS / "4B-66-gate0b-stepa"
SEED = 660201

NORMAL_CN_CHAT = (
    "今天下午北京天气怎么样，出门需要带伞吗？",
    "周末想带父母去杭州西湖附近散散步，有什么轻松一点的路线推荐？",
    "帮我写一段简短的Python函数，用来统计文本里每个汉字出现的次数。",
    "晚饭打算做番茄炒蛋和清炒西兰花，鸡蛋怎么炒才比较嫩滑？",
    "最近晚上总是十一点以后才睡，白天有点困，怎么调整作息比较好？",
    "下周要去上海出差三天，高铁票已经订好了，酒店选在虹桥附近方便吗？",
    "请问用机械键盘打字声音太大，换哪种静音轴体手感会比较接近红轴？",
    "刚才把咖啡洒在棉质衬衫上了，先用冷水冲还是直接用洗洁精搓更好？",
    "想开始练习每天慢跑三公里，新手买跑鞋主要应该看缓震还是重量？",
    "这份季度汇总表格里有三列日期格式不统一，有没有办法批量整理一下？",
    "家里养了一盆绿萝最近叶子有点发黄，是不是浇水太勤或者光照不够？",
    "看电影时更喜欢节奏紧凑的悬疑片还是轻松幽默的喜剧片，帮我推荐两部。",
    "明天早上九点有个线上会议，我需要提前准备一份五分钟的项目进度简报。",
    "手机电池健康度降到百分之八十二了，日常使用掉电明显，需要换电池吗？",
    "学习线性代数的时候总是把特征值和奇异值的几何意义搞混，能通俗解释吗？",
    "清明节放假三天不想去人太多的热门景区，周边有没有安静的古镇或公园？",
    "冰箱里的酸奶昨天刚过保质期一天，还没开封而且一直冷藏着，还能喝吗？",
    "打算重新整理书房桌面，把显示器抬高十厘米以后颈椎确实舒服了不少。",
    "猫粮换新品牌的时候是不是需要按比例混着旧粮过渡七天左右比较稳妥？",
    "刚泡好一壶乌龙茶，水温大概九十度，第一泡焖三十秒喝起来香气挺足的。",
    "在阳台种点薄荷和迷迭香，花盆底部是不是一定要垫陶粒来防止积水烂根？",
    "今年体检报告显示维生素D偏低，除了平时多晒晒太阳还需要怎么补充？",
    "整理照片硬盘发现存了十年前的旧备份，打算按年份重新建文件夹归档一下。",
    "雨后傍晚的空气特别凉爽，在江边骑了四十分钟自行车感觉整个人轻松多了。",
)

SHORT_PHRASES = (
    "茶",
    "龙井",
    "冰美式",
    "拿铁",
    "不甜",
    "西湖龙井",
    "少冰无糖",
    "喜欢西湖龙井",
    "今天想喝龙井还是冰美式？",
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
                raise PermissionError("gate0b-stepa: pinned operator is read-only")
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
            raise PermissionError(f"gate0b-stepa: blind boundary blocked {path}")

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


def static_scan_66_causal():
    """Strict AST static scan verifying exp_operator_66_causal.py is 100% pure tensor-only."""
    op_path = Path(O.__file__)
    src = op_path.read_text("utf-8")
    check(all(ord(ch) < 128 for ch in src), "non-ASCII character in exp_operator_66_causal.py")
    tree = ast.parse(src)
    legal_imports = {"torch", "torch.nn", "exp_operator_65b", "exp_operator_66_gate0"}
    allowed_attrs = {
        "_gate_and_proj", "add", "any", "append", "arange", "argmin", "autocast", "banks", "barrier",
        "basis_u", "bfloat16", "bias", "cat", "causal_increments", "causal_raw_key_full", "clamp_min",
        "content_ids", "contiguous", "cosine_similarity", "cumsum", "device", "dist_logit", "double",
        "dtype", "einsum", "exp", "expand", "flatten", "float", "float32", "float64", "gate_id",
        "gather", "index_select", "linear", "log", "masked_fill", "mean", "min", "normalize",
        "permute", "predict", "prior_beta", "read_seq_from_single_state", "reshape", "running_mu",
        "running_sigma2", "salience", "shape", "sigmoid", "softplus", "sqrt", "square", "squeeze",
        "stack", "sum", "to", "train_mean", "type", "unflatten", "unsqueeze", "values", "var",
        "weight", "where", "zeros", "zeros_like",
    }
    allowed_literals = {
        "Tensor-only 66 Gate-0b causal module: O(T*D_max) causal bilinear scan, single-state batched reading, and unified routing/familiarity.",
        "Strictly causal O(T*D_max) bilinear reader over a single shared BF16 state tensor with selectable routing.",
        "ge2", "gate0_bug", "no_discount", "log_var",
        "bghkv,btghk->btghv",
        "positive window required", "routing mode",
    }
    forbidden_names = {
        "eval", "exec", "compile", "open", "globals", "locals", "getattr", "setattr",
        "__import__", "vars", "input", "chr", "ord", "re", "json", "os", "Path", "sys",
        "hashlib", "subprocess", "tokenizer", "encode", "decode",
    }
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.Import):
            check(all(n.name in legal_imports and n.asname is None for n in node.names), "causal operator imports")
        elif isinstance(node, ast.ImportFrom):
            check(
                node.level == 0 and node.module in legal_imports and all(n.name != "*" for n in node.names),
                f"causal operator import-from {node.module}",
            )
        elif isinstance(node, ast.Attribute):
            check(node.attr in allowed_attrs, f"unexpected causal attr: {node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            check(node.value in allowed_literals, f"unexpected causal literal: {node.value!r}")
        elif isinstance(node, ast.Name):
            check(
                node.id not in forbidden_names and not node.id.startswith("__"),
                f"unsafe causal name: {node.id}",
            )
    funcs = {n.name: tuple(a.arg for a in n.args.args) for n in nodes if isinstance(n, ast.FunctionDef)}
    check(
        funcs["causal_increments"] == ("self", "hidden", "mask")
        and funcs["causal_raw_key_full"] == ("self", "hidden", "mask")
        and funcs["causal_span_raw_key"] == ("self", "hidden", "span_mask")
        and funcs["causal_scan_reset"] == ("b_inc", "m_inc", "retain")
        and funcs["causal_sliding_window"] == ("b_inc", "m_inc", "window")
        and funcs["read_seq_from_single_state"] == ("self", "state", "raw_seq")
        and funcs["read_raw_mode"] == ("self", "state", "raw"),
        f"unexpected causal signatures: {funcs}",
    )
    return len(nodes)


def load_pinned_causal_op(reader):
    op_path = OLD65D / C65.OP
    check(sha(op_path) == PIN_OP65D_WEIGHTS, "pinned 65d selected operator SHA-256 mismatch")
    weights = load_file(str(op_path))
    mu = weights["train_mean"].clone()
    op = O.ExperienceOperator66Causal(mu, delta=True, seed=653211).to(reader.device)
    op.load_state_dict({k: v.to(reader.device) for k, v in weights.items()}, strict=True)
    return op.eval().requires_grad_(False)


def auroc_exact(pos_scores, neg_scores):
    p = np.asarray(pos_scores, dtype=np.float64)
    n = np.asarray(neg_scores, dtype=np.float64)
    if len(p) == 0 or len(n) == 0:
        return None
    gt = (p[:, None] > n[None, :]).sum()
    eq = (p[:, None] == n[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(p) * len(n)))


def qsummary(arr):
    a = np.asarray(arr, dtype=np.float64)
    if len(a) == 0:
        return None
    qs = np.percentile(a, [10, 50, 90]).tolist()
    return dict(n=int(len(a)), p10=qs[0], p50=qs[1], p90=qs[2], mean=float(a.mean()))


def r2_score(preds, targets):
    p = np.asarray(preds, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    var = float(((y - y.mean()) ** 2).sum())
    if var <= 1e-12:
        return None
    return float(1.0 - float(((p - y) ** 2).sum()) / var)


def pearson_r(a, b):
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if len(x) < 2 or x.std() < 1e-12 or y.std() < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def locate_span_bounds(reader, q, spans, *, include_quotes=False):
    """Return exact token ids and half-open [s0, s1) token index ranges for each span inside reader.prompt(q)."""
    tk = reader.tk
    msgs = [{"role": "system", "content": B.SYS}, {"role": "user", "content": q}]
    ids_ref = reader.prompt(q)
    text = tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = tk(text, return_offsets_mapping=True, add_special_tokens=False)
    check(enc["input_ids"] == ids_ref, "offset-mapping ids diverged from reader.prompt(q)")
    u_start = text.index(q)
    user_text = text[u_start:u_start + len(q)]
    offsets = enc["offset_mapping"]
    ranges = []
    for sp in spans:
        qsp = f"「{sp}」"
        if include_quotes:
            check(user_text.count(qsp) == 1, f"quoted span ambiguous: {user_text.count(qsp)}")
            c0 = u_start + user_text.index(qsp)
            c1 = c0 + len(qsp)
        elif user_text.count(sp) == 1:
            c0 = u_start + user_text.index(sp)
            c1 = c0 + len(sp)
        else:
            check(user_text.count(qsp) == 1, "fallback quoted span ambiguous")
            c0 = u_start + user_text.index(qsp) + 1
            c1 = c0 + len(sp)
        ov = [i for i, (a, b) in enumerate(offsets) if b > c0 and a < c1]
        check(bool(ov), "no overlapping token for span")
        ranges.append((ov[0], ov[-1] + 1))
    return ids_ref, ranges


@torch.no_grad()
def capture_token_ids_cfg_layers(reader, id_seqs):
    """Capture L0,2,4,5,14 hidden states (BF16 on CPU) for pre-tokenized ID sequences, halting early at L14."""
    target_layers = tuple(O.UNIQUE_LAYERS[i] for i in C65.CFG_LAYER_INDICES)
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
                results[orig_i] = tuple(
                    captured[O.UNIQUE_LAYERS[li]][bi, :L].to(torch.bfloat16).cpu()
                    for li in C65.CFG_LAYER_INDICES
                )
    finally:
        for h in handles:
            h.remove()
    return results


def pack_cfg_tuples(tuples_list, device):
    lengths = [x[0].shape[0] for x in tuples_list]
    max_len = max(lengths)
    hidden = tuples_list[0][0].shape[-1]
    mask = torch.zeros(len(tuples_list), max_len, dtype=torch.bool, device=device)
    for i, L in enumerate(lengths):
        mask[i, :L] = True
    zero = torch.zeros(1, 1, 1, dtype=torch.bfloat16, device=device).expand(len(tuples_list), max_len, hidden)
    out = [zero] * len(O.UNIQUE_LAYERS)
    for pos, li in enumerate(C65.CFG_LAYER_INDICES):
        buf = torch.zeros(len(tuples_list), max_len, hidden, dtype=torch.bfloat16, device=device)
        for i, x in enumerate(tuples_list):
            buf[i, :x[pos].shape[0]] = x[pos].to(device, non_blocking=True)
        out[li] = buf
    return tuple(out), mask


@torch.no_grad()
def ref_raw_key_fp64(op, hidden, mask):
    """Exact FP64 reference implementation of ExperienceOperator65c.raw_key_features (dense T x T)."""
    norm_h = tuple(
        (h.double() - h.double().mean(dim=-1, keepdim=True))
        / h.double().var(dim=-1, unbiased=False, keepdim=True).add(1e-5).sqrt()
        for h in hidden
    )
    centered = tuple(h - mu.double() for h, mu in zip(norm_h, op.train_mean, strict=True))
    gate_h = centered[op.gate_id]
    beta = F.softplus(
        F.linear(gate_h, op.barrier.weight.double(), op.barrier.bias.double()).squeeze(-1)
    ) * mask.double()
    sal = torch.sigmoid(
        F.linear(gate_h, op.salience.weight.double(), op.salience.bias.double()).squeeze(-1)
    ) * mask.double()
    Bsz, T = beta.shape
    device = beta.device
    csum = torch.cat((torch.zeros(Bsz, 1, device=device, dtype=torch.float64), beta.cumsum(dim=1)), dim=1)
    idx = torch.arange(T, device=device)
    lo = torch.minimum(idx[:, None], idx[None, :])
    hi = torch.maximum(idx[:, None], idx[None, :])
    d = hi - lo
    band = (d >= O.D_MIN) & (d <= O.D_MAX)
    lo_p1 = (lo + 1).clamp_max(T)
    between = (csum[:, hi] - csum[:, lo_p1]).clamp_min(0.0)
    seg_aff = torch.exp(-between)
    d_idx = (d - O.D_MIN).clamp(0, O.D_MAX - O.D_MIN)
    pair_mask = mask[:, :, None] & mask[:, None, :] & band[None]
    outs = []
    for bank, cid in zip(op.banks, op.content_ids, strict=True):
        cf = centered[cid]
        u = F.linear(cf, bank.basis_u.double().flatten(0, 1)).unflatten(-1, (O.HEADS, O.WIDTH))
        dw = F.softplus(bank.dist_logit.double())[d_idx]
        A = (sal[:, :, None] * sal[:, None, :]) * seg_aff * dw[None] * pair_mask.double()
        A_norm = A / A.sum(dim=(-1, -2), keepdim=True).clamp_min(1e-6)
        linked = torch.einsum("bts,bshk->bthk", A_norm, u)
        outs.append((u * linked).sum(dim=1))
    return torch.stack(outs, dim=1)


# ---------------- Module 0: Causal Equivalence, Prefix Invariance & AST Scan ----------------
@torch.no_grad()
def run_module0(reader, op, dev_worlds, sample_state):
    static_nodes = static_scan_66_causal()
    # 1) Full-sequence causal equivalence on 16 real dev_ood configs (8 d8 + 8 d32)
    d8_cfgs = [r["text"] for w in dev_worlds if w["dim"] == 8 for r in w["history"][:1]][:8]
    d32_cfgs = [r["text"] for w in dev_worlds if w["dim"] == 32 for r in w["history"][:2]][:8]
    test_cfgs = d8_cfgs + d32_cfgs
    cfg_ids = [reader.tk.encode(t, add_special_tokens=False) for t in test_cfgs]
    cfg_h = capture_token_ids_cfg_layers(reader, cfg_ids)
    x_dev, mx_dev = pack_cfg_tuples(cfg_h, reader.device)

    ref64 = ref_raw_key_fp64(op, x_dev, mx_dev)
    cau64, _ = op.causal_raw_key_full(x_dev, mx_dev, dtype=torch.float64)
    max_abs_fp64 = float((ref64 - cau64).abs().max().cpu())

    ref32, _ = O65c.ExperienceOperator65c.raw_key_features(op, x_dev, mx_dev)
    cau32, _ = op.causal_raw_key_full(x_dev, mx_dev, dtype=torch.float32)
    max_abs_fp32 = float((ref32 - cau32).abs().max().cpu())
    check(max_abs_fp64 < 1e-13 and max_abs_fp32 < 1e-5, f"causal equivalence error: fp64={max_abs_fp64} fp32={max_abs_fp32}")

    # 2) Strict causal prefix invariance (operator-level exact 0.0 AND end-to-end Qwen3-4B check)
    op_diffs = defaultdict(float)
    e2e_same_len_diffs = defaultdict(float)
    e2e_diff_len_diffs = defaultdict(float)
    st1 = sample_state.unsqueeze(0).to(reader.device)

    for wi in range(8):
        q0 = dev_worlds[wi]["queries"][0]
        q1 = dev_worlds[(wi + 1) % len(dev_worlds)]["queries"][1]
        ids_a, ranges_a = locate_span_bounds(reader, q0["q"], (q0["specs"][0], q0["specs"][1]))
        L = ranges_a[0][1]  # Exact prefix through end of Option A
        suf_1 = reader.tk.encode(f"」。方案乙采用「{q0['specs'][1]}」。{B.FORWARD['dev_ood']}", add_special_tokens=False)
        suf_2 = reader.tk.encode(f"」。方案乙采用「{q1['specs'][1]}」。{B.INSTRUCTIONS['reverse']}额外补充无关后缀文本用于改变序列长度。", add_special_tokens=False)
        # Equal-length variant for Qwen3-4B SDPA check
        suf_2_eq = (suf_2 * 2)[:len(suf_1)]
        p1 = ids_a[:L] + suf_1
        p2_diff = ids_a[:L] + suf_2
        p2_eq = ids_a[:L] + suf_2_eq

        h_caps = capture_token_ids_cfg_layers(reader, [p1, p2_diff, p2_eq])
        # Operator-level test: exact same prefix hidden states h_caps[0][:L] + different suffixes of different lengths
        h_a = h_caps[0]
        h_b = tuple(torch.cat((a[:L], b[L:]), dim=0) for a, b in zip(h_caps[0], h_caps[1], strict=True))

        def eval_all_causal(h_tup):
            xh, mh = pack_cfg_tuples([h_tup], reader.device)
            b_i, m_i, beta, _ = op.causal_increments(xh, mh)
            r_cum, _ = op.causal_scan_reset(b_i, m_i, retain=None)
            r_win, _ = op.causal_sliding_window(b_i, m_i, 64)
            b_r, m_r, _, _ = op.causal_increments(xh, mh, reset_log_decay=0.5 * beta)
            r_rst, _ = op.causal_scan_reset(b_r, m_r, retain=torch.exp(-0.5 * beta))
            ro_c, sc_c, ts_c, cs_c, _, _, _ = op.read_seq_from_single_state(st1, r_cum)
            return dict(b_inc=b_i, m_inc=m_i, r_cum=r_cum, r_win64=r_win, r_rst=r_rst,
                        tau_sel=ts_c, cos_sel=cs_c, readout=ro_c, score=sc_c)

        ea = eval_all_causal(h_a)
        eb = eval_all_causal(h_b)
        for k in ea:
            sl_a = ea[k][:, :, :L] if k in ("b_inc", "m_inc") else ea[k][:, :L]
            sl_b = eb[k][:, :, :L] if k in ("b_inc", "m_inc") else eb[k][:, :L]
            op_diffs[k] = max(op_diffs[k], float((sl_a - sl_b).abs().max().cpu()))

        e_diff = eval_all_causal(h_caps[1])
        e_eq = eval_all_causal(h_caps[2])
        for k in ("r_cum", "tau_sel", "cos_sel", "readout", "score"):
            e2e_diff_len_diffs[k] = max(e2e_diff_len_diffs[k], float((ea[k][:, :L] - e_diff[k][:, :L]).abs().max().cpu()))
            e2e_same_len_diffs[k] = max(e2e_same_len_diffs[k], float((ea[k][:, :L] - e_eq[k][:, :L]).abs().max().cpu()))

    check(all(v == 0.0 for v in op_diffs.values()), f"operator prefix invariance violated: {dict(op_diffs)}")
    return dict(
        static_nodes_66_causal=static_nodes,
        static_scan_passed=True,
        equivalence_n_configs=len(test_cfgs),
        equivalence_max_abs_fp64=max_abs_fp64,
        equivalence_max_abs_fp32=max_abs_fp32,
        equivalence_passed=bool(max_abs_fp64 < 1e-13 and max_abs_fp32 < 1e-5),
        operator_prefix_invariance_max_abs=dict(op_diffs),
        operator_prefix_invariance_exact_zero=all(v == 0.0 for v in op_diffs.values()),
        e2e_qwen_same_len_prefix_max_abs=dict(e2e_same_len_diffs),
        e2e_qwen_diff_len_prefix_max_abs=dict(e2e_diff_len_diffs),
    )


# ---------------- Helper: Same-Scene Hard Decoy World Builder ----------------
def make_same_scene_hard_decoy_queries(world, seed):
    """Build dev_ood queries sharing EXACT same scene & templates as `world`, but strictly disjoint features & levels."""
    rng = random.Random(seed)
    v = B.WORDS["dev_ood"]
    h0 = world["history"][0]["text"]
    scene = next(sc for sc in v["scenes"] if sc in h0)
    used_feats = {f for f in v["features"] if any(f in r["text"] for r in world["history"])}
    used_vals = {lv for pair in v["levels"] for lv in pair if any(lv in r["text"] for r in world["history"])}
    avail_feats = [f for f in v["features"] if f not in used_feats]
    avail_levels = [pair for pair in v["levels"] if pair[0] not in used_vals and pair[1] not in used_vals]
    check(len(avail_feats) >= 8, f"insufficient disjoint dev_ood features: {len(avail_feats)}")
    feats = rng.sample(avail_feats, 8)
    if len(avail_levels) >= 6:
        distinct = rng.sample(avail_levels, 6)
    else:
        rem = [pair for pair in v["levels"] if pair not in avail_levels]
        distinct = list(avail_levels) + rng.sample(rem, 6 - len(avail_levels))
    levels = [distinct[0]] * 2 + [distinct[1]] * 2 + distinct[2:]
    wrappers = C65.DEV_WRAPPERS
    forms = C65.DEV_SWAP_REL + C65.DEV_REV_REL
    out = []
    for qi in range(4):
        order = rng.sample(range(8), 8)
        va = [rng.choice((-1, 1)) for _ in range(8)]
        vb = list(va)
        vb[0] *= -1
        vb[1] *= -1
        form = rng.choice(forms)
        wrap = rng.choice(wrappers)
        specs = [
            "、".join(form.format(f=feats[i], v=levels[i][int(vec[i] > 0)]) for i in order)
            for vec in (va, vb)
        ]
        texts = [wrap.format(scene=scene, spec=sp) for sp in specs]
        q_str = f"方案甲采用「{specs[0]}」。方案乙采用「{specs[1]}」。{B.FORWARD['dev_ood']}"
        check(scene in texts[0] and not any(f in texts[0] for f in used_feats), "same_scene_hard_decoy leak")
        out.append(dict(scene=scene, specs=specs, texts=texts, q=q_str))
    return out


# ---------------- Module 1: A0 / A1 / A2 / A3 / A4 Span-Free Probe ----------------
def fam_score(tau, cos, cal):
    logit = cal["fam_bias"] - cal["fam_w_tau"] * (tau - cal["tau_init"]) - cal["fam_w_cos"] * (cos - cal["cos_init"])
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0)))


def detect_top2_separated_peaks(f_seq, min_idx=16, min_sep=24):
    """Purely self-detected top-2 separated local maxima of F_proto_t (ZERO external span boundaries!)."""
    arr = np.asarray(f_seq, dtype=np.float64)
    T = len(arr)
    if T <= min_idx + 2:
        return (max(0, T // 3), max(0, 2 * T // 3))
    cands = []
    for t in range(min_idx, T):
        left = arr[t - 1] if t > min_idx else -1.0
        right = arr[t + 1] if t + 1 < T else -1.0
        if arr[t] >= left and arr[t] >= right:
            cands.append((arr[t], t))
    if not cands:
        cands = [(arr[t], t) for t in range(min_idx, T)]
    cands.sort(key=lambda x: x[0], reverse=True)
    p1 = cands[0][1]
    p2 = None
    for _, t in cands[1:]:
        if abs(t - p1) >= min_sep:
            p2 = t
            break
    if p2 is None:
        # fallback: farthest argmax >= min_sep//2 away
        far = [(arr[t], t) for t in range(min_idx, T) if abs(t - p1) >= max(8, min_sep // 2)]
        p2 = max(far)[1] if far else min(T - 1, p1 + 1)
    return (p1, p2) if p1 < p2 else (p2, p1)


@torch.no_grad()
def run_module1(reader, op, dev_worlds, wire_dev_idx, states_by_world, hist_raw_cache):
    device = reader.device
    wire_set = set(wire_dev_idx)

    # 1) Build same_scene_hard_decoy queries for all 24 worlds
    hard_decoys = [make_same_scene_hard_decoy_queries(w, SEED + 1000 + wi) for wi, w in enumerate(dev_worlds)]

    # 2) Collect all unique texts & full-prompt token sequences to capture ONCE
    standalone_texts = []
    prompt_specs = []  # (tag, wi, qi, q_str, spec_a, spec_b)
    for wi, w in enumerate(dev_worlds):
        for qi, q in enumerate(w["queries"]):
            standalone_texts.extend(q["texts"])
            standalone_texts.extend(q["specs"])
            standalone_texts.extend([f"「{sp}」" for sp in q["specs"]])
            prompt_specs.append(("ind", wi, qi, q["q"], q["specs"][0], q["specs"][1]))
        for qi, dq in enumerate(hard_decoys[wi]):
            standalone_texts.extend(dq["texts"])
            standalone_texts.extend(dq["specs"])
            standalone_texts.extend([f"「{sp}」" for sp in dq["specs"]])
            prompt_specs.append(("hard", wi, qi, dq["q"], dq["specs"][0], dq["specs"][1]))
    standalone_texts.extend(NORMAL_CN_CHAT)

    uniq_standalone = list(dict.fromkeys(standalone_texts))
    st_ids = [reader.tk.encode(t, add_special_tokens=False) for t in uniq_standalone]
    st_caps = capture_token_ids_cfg_layers(reader, st_ids)
    st_raw = {}
    for ix_chunk in old.chunks(list(range(len(uniq_standalone))), 64):
        xh, mh = pack_cfg_tuples([st_caps[i] for i in ix_chunk], device)
        raw, _ = op.causal_raw_key_full(xh, mh)
        for j, i in enumerate(ix_chunk):
            st_raw[uniq_standalone[i]] = raw[j].cpu()
    del st_caps
    gc.collect()

    # Capture normal_cn_chat as full chat-template prompts too (for fair A2/A3/A4 prompt-mode comparison!)
    chat_prompt_ids = [reader.prompt(t) for t in NORMAL_CN_CHAT]
    chat_prompt_caps = capture_token_ids_cfg_layers(reader, chat_prompt_ids)

    # Capture all full raw prompts ONCE for A2/A3/A4
    full_prompt_ids = []
    full_prompt_ranges = []
    full_prompt_qranges = []
    for _, _, _, q_str, sp_a, sp_b in prompt_specs:
        ids, rngs = locate_span_bounds(reader, q_str, (sp_a, sp_b), include_quotes=False)
        _, qrngs = locate_span_bounds(reader, q_str, (sp_a, sp_b), include_quotes=True)
        full_prompt_ids.append(ids)
        full_prompt_ranges.append(rngs)
        full_prompt_qranges.append(qrngs)
    prompt_caps = capture_token_ids_cfg_layers(reader, full_prompt_ids)

    # 3) Compute A2 & A2_quote raw keys from contextualized prompt_caps (blocking cross-boundary pairs!)
    a2_raw = {}
    a2q_raw = {}
    for idx_p, (tag, wi, qi, _, _, _) in enumerate(prompt_specs):
        xh, mh = pack_cfg_tuples([prompt_caps[idx_p]], device)
        T = mh.shape[1]
        for target_dict, rpair in ((a2_raw, full_prompt_ranges[idx_p]), (a2q_raw, full_prompt_qranges[idx_p])):
            pair_r = []
            for s0, s1 in rpair:
                sm = torch.zeros(1, T, dtype=torch.bool, device=device)
                sm[0, s0:s1] = True
                rk, _ = op.causal_span_raw_key(xh, sm)
                pair_r.append(rk[0].cpu())
            target_dict[(tag, wi, qi)] = pair_r

    # Helper to evaluate any static pair-key arm (A0, A1, A1_quoted, A2, A2_quote)
    rng_cw = random.Random(SEED + 1111)
    world_scenes = [
        next(sc for sc in B.WORDS["dev_ood"]["scenes"] if sc in w["history"][0]["text"])
        for w in dev_worlds
    ]

    def cross_world_partner(wi):
        cands = [j for j in range(len(dev_worlds)) if j != wi and world_scenes[j] != world_scenes[wi]]
        return rng_cw.choice(cands)

    cw_partners = [cross_world_partner(wi) for wi in range(len(dev_worlds))]

    def eval_pair_arm(name, get_ind_pair, get_hard_pair, chat_raws, ref_a0_decisions=None, cal_override=None):
        hits_all, hits_wire = [], []
        by_bk = defaultdict(list)
        preds_all, targs_all = [], []
        agree_a0 = []
        decisions = {}
        ind_tau, ind_cos = [], []
        cw_tau, cw_cos = [], []
        hd_tau, hd_cos = [], []

        for wi, w in enumerate(dev_worlds):
            st_both = states_by_world[wi].to(device)  # (2, 4, 8, 69, 64)
            st_cw = states_by_world[cw_partners[wi]][0:1].to(device)
            b_tag = "drift" if w["drift"] else f"d{w['dim']}"

            # Batch all queries of this world
            ra_list, rb_list, targs, modes = [], [], [], []
            for qi, q in enumerate(w["queries"]):
                ra, rb = get_ind_pair(wi, qi, q)
                ra_list.append(ra); rb_list.append(rb)
                targs.append(q["target"]); modes.append(q["mode"])
            ra_t = torch.stack(ra_list, dim=0).to(device)  # (Q, 4, 8, 64)
            rb_t = torch.stack(rb_list, dim=0).to(device)
            Q = len(ra_list)
            q_both = torch.cat((ra_t, rb_t), dim=0)  # (2Q, 4, 8, 64)

            for side in range(2):
                _, sc, ts, cs, _, _, _ = op.read_seq_from_single_state(
                    st_both[side:side + 1], q_both.unsqueeze(0), routing_mode="no_discount", prior_beta=0.15
                )
                sc_a = sc[0, :Q].cpu().tolist()
                sc_b = sc[0, Q:].cpu().tolist()
                if side == 0:
                    ind_tau.extend(ts[0].cpu().tolist())
                    ind_cos.extend(cs[0].cpu().tolist())
                sign = 1.0 if side == 0 else -1.0
                for qi in range(Q):
                    ta = sign * targs[qi][0] / RATING_SCALE
                    tb = sign * targs[qi][1] / RATING_SCALE
                    pred_win = int(sc_b[qi] > sc_a[qi])
                    true_win = int(tb > ta)
                    hit = int(pred_win == true_win)
                    key = (wi, side, qi)
                    decisions[key] = pred_win
                    hits_all.append(hit)
                    if wi in wire_set:
                        hits_wire.append(hit)
                    by_bk[b_tag].append(hit)
                    by_bk[modes[qi]].append(hit)
                    preds_all.extend([sc_a[qi], sc_b[qi]])
                    targs_all.extend([ta, tb])
                    if ref_a0_decisions is not None:
                        agree_a0.append(int(pred_win == ref_a0_decisions[key]))

            # Cross-world decoy (same queries against different-scene state)
            _, _, ts_cw, cs_cw, _, _, _ = op.read_seq_from_single_state(
                st_cw, q_both.unsqueeze(0), routing_mode="no_discount", prior_beta=0.15
            )
            cw_tau.extend(ts_cw[0].cpu().tolist())
            cw_cos.extend(cs_cw[0].cpu().tolist())

            # Same-scene hard decoy (disjoint features/levels in EXACT same scene against world wi state)
            hra, hrb = [], []
            for qi, dq in enumerate(hard_decoys[wi]):
                a_r, b_r = get_hard_pair(wi, qi, dq)
                hra.append(a_r); hrb.append(b_r)
            hq = torch.stack(hra + hrb, dim=0).to(device)
            _, _, ts_hd, cs_hd, _, _, _ = op.read_seq_from_single_state(
                st_both[0:1], hq.unsqueeze(0), routing_mode="no_discount", prior_beta=0.15
            )
            hd_tau.extend(ts_hd[0].cpu().tolist())
            hd_cos.extend(cs_hd[0].cpu().tolist())

        # Normal CN chat against first 8 dev_ood states
        chat_tau, chat_cos = [], []
        chat_t = torch.stack(chat_raws, dim=0).to(device)  # (24, 4, 8, 64)
        for wi in range(8):
            _, _, ts_ch, cs_ch, _, _, _ = op.read_seq_from_single_state(
                states_by_world[wi][0:1].to(device), chat_t.unsqueeze(0), routing_mode="no_discount", prior_beta=0.15
            )
            chat_tau.extend(ts_ch[0].cpu().tolist())
            chat_cos.extend(cs_ch[0].cpu().tolist())

        # Calibrate arm-specific or shared familiarity threshold
        it50, ct50 = float(np.median(ind_tau)), float(np.median(cw_tau))
        ic50, cc50 = float(np.median(ind_cos)), float(np.median(cw_cos))
        cal = cal_override if cal_override is not None else dict(
            tau_init=0.5 * (it50 + ct50),
            cos_init=0.5 * (ic50 + cc50),
            fam_w_tau=(4.0 / max(ct50 - it50, 0.25)) if ct50 > it50 + 0.05 else 0.5,
            fam_w_cos=(4.0 / max(cc50 - ic50, 0.05)) if cc50 > ic50 + 0.02 else 0.5,
            fam_bias=0.0,
        )
        f_ind = fam_score(np.array(ind_tau), np.array(ind_cos), cal)
        f_cw = fam_score(np.array(cw_tau), np.array(cw_cos), cal)
        f_hd = fam_score(np.array(hd_tau), np.array(hd_cos), cal)
        f_ch = fam_score(np.array(chat_tau), np.array(chat_cos), cal)

        res = dict(
            arm=name,
            n_queries=len(hits_all),
            accuracy=float(np.mean(hits_all)),
            wire_dev16_accuracy=float(np.mean(hits_wire)),
            teacher_agree_vs_A0=float(np.mean(agree_a0)) if agree_a0 else 1.0,
            r2=r2_score(preds_all, targs_all),
            by_bucket={k: dict(n=len(v), accuracy=float(np.mean(v))) for k, v in sorted(by_bk.items())},
            familiarity=dict(
                cal_used=cal,
                in_domain_tau=qsummary(ind_tau),
                in_domain_cos=qsummary(ind_cos),
                in_domain_f_proto=qsummary(f_ind),
                cross_world_decoy=dict(
                    tau=qsummary(cw_tau), cos=qsummary(cw_cos), f_proto=qsummary(f_cw),
                    auroc_tau=auroc_exact(cw_tau, ind_tau),
                    auroc_cos=auroc_exact(cw_cos, ind_cos),
                    auroc_f_proto=auroc_exact(-f_cw, -f_ind),
                    false_trigger_rate=float((f_cw > 0.5).mean()),
                ),
                same_scene_hard_decoy=dict(
                    tau=qsummary(hd_tau), cos=qsummary(hd_cos), f_proto=qsummary(f_hd),
                    auroc_tau=auroc_exact(hd_tau, ind_tau),
                    auroc_cos=auroc_exact(hd_cos, ind_cos),
                    auroc_f_proto=auroc_exact(-f_hd, -f_ind),
                    false_trigger_rate=float((f_hd > 0.5).mean()),
                ),
                normal_cn_chat=dict(
                    tau=qsummary(chat_tau), cos=qsummary(chat_cos), f_proto=qsummary(f_ch),
                    auroc_tau=auroc_exact(chat_tau, ind_tau),
                    auroc_cos=auroc_exact(chat_cos, ind_cos),
                    auroc_f_proto=auroc_exact(-f_ch, -f_ind),
                    false_trigger_rate=float((f_ch > 0.5).mean()),
                ),
            ),
        )
        return res, decisions, cal

    chat_standalone_raws = [st_raw[t] for t in NORMAL_CN_CHAT]
    # For A2 chat comparison, compute raw key over user text inside full chat-template prompt
    chat_prompt_user_raws = []
    for ci, t in enumerate(NORMAL_CN_CHAT):
        ids_c, rngs_c = locate_span_bounds(reader, t, (t,), include_quotes=False)
        xh, mh = pack_cfg_tuples([chat_prompt_caps[ci]], device)
        sm = torch.zeros(1, mh.shape[1], dtype=torch.bool, device=device)
        sm[0, rngs_c[0][0]:rngs_c[0][1]] = True
        rk, _ = op.causal_span_raw_key(xh, sm)
        chat_prompt_user_raws.append(rk[0].cpu())

    a0_res, a0_dec, a0_cal = eval_pair_arm(
        "A0_wrapped_config",
        lambda wi, qi, q: (st_raw[q["texts"][0]], st_raw[q["texts"][1]]),
        lambda wi, qi, dq: (st_raw[dq["texts"][0]], st_raw[dq["texts"][1]]),
        chat_standalone_raws,
    )
    a1_res, _, _ = eval_pair_arm(
        "A1_bare_spec",
        lambda wi, qi, q: (st_raw[q["specs"][0]], st_raw[q["specs"][1]]),
        lambda wi, qi, dq: (st_raw[dq["specs"][0]], st_raw[dq["specs"][1]]),
        chat_standalone_raws,
        ref_a0_decisions=a0_dec,
    )
    a1q_res, _, _ = eval_pair_arm(
        "A1_quoted_spec",
        lambda wi, qi, q: (st_raw[f"「{q['specs'][0]}」"], st_raw[f"「{q['specs'][1]}」"]),
        lambda wi, qi, dq: (st_raw[f"「{dq['specs'][0]}」"], st_raw[f"「{dq['specs'][1]}」"]),
        chat_standalone_raws,
        ref_a0_decisions=a0_dec,
    )
    a2_res, a2_dec, a2_cal = eval_pair_arm(
        "A2_prompt_span_bounded",
        lambda wi, qi, q: tuple(a2_raw[("ind", wi, qi)]),
        lambda wi, qi, dq: tuple(a2_raw[("hard", wi, qi)]),
        chat_prompt_user_raws,
        ref_a0_decisions=a0_dec,
    )
    a2q_res, _, _ = eval_pair_arm(
        "A2_prompt_quoted_span",
        lambda wi, qi, q: tuple(a2q_raw[("ind", wi, qi)]),
        lambda wi, qi, dq: tuple(a2q_raw[("hard", wi, qi)]),
        chat_prompt_user_raws,
        ref_a0_decisions=a0_dec,
    )

    # 4) Sequence-level Span-Free arms: A3 (fixed sliding windows W=32,64,96) and A4 (barrier soft-reset gamma=0..2)
    # Precompute base (b_inc, m_inc, beta) per prompt once to keep runtime ultra-fast!
    ind_prompt_idx = {(wi, qi): idx_p for idx_p, (tag, wi, qi, _, _, _) in enumerate(prompt_specs) if tag == "ind"}
    hard_prompt_idx = {(wi, qi): idx_p for idx_p, (tag, wi, qi, _, _, _) in enumerate(prompt_specs) if tag == "hard"}

    # Also measure L14 beta_t across the 7 regions on all in-domain prompts!
    beta_regions = defaultdict(list)

    def region_slices(T, r_a, r_b):
        s0a, s1a = r_a
        s0b, s1b = r_b
        return dict(
            sys_framing_prefix=(0, s0a),
            opt_a_interior=(s0a, max(s0a, s1a - 3)),
            opt_a_end=(max(s0a, s1a - 3), s1a),
            between_ab=(s1a, s0b),
            opt_b_interior=(s0b, max(s0b, s1b - 3)),
            opt_b_end=(max(s0b, s1b - 3), s1b),
            instruction_suffix=(s1b, T),
        )

    def eval_span_free_arm(arm_name, mode_kind, param_val, collect_regions=False):
        hits_end, hits_end_wire, agree_end = [], [], []
        hits_self, hits_self_wire, agree_self, loc_both = [], [], [], []
        by_bk_end = defaultdict(list)
        preds_end, targs_end = [], []
        sc_a_all, sc_b_all, tg_a_all, tg_b_all, ab_cos_dists = [], [], [], [], []
        ind_tau, ind_cos, cw_tau, cw_cos, hd_tau, hd_cos, ch_tau, ch_cos = [], [], [], [], [], [], [], []
        ind_peak_f, ch_peak_f = [], []
        reg_tau = defaultdict(list)
        reg_cos = defaultdict(list)
        reg_f = defaultdict(list)
        reg_abs_sc = defaultdict(list)
        # First pass collects raw seq features at endpoints & trajectories
        # Use a2_cal for consistent familiarity evaluation + also compute arm-specific AUROCs
        cal = a2_cal

        def seq_raw_for_cap(cap_tup):
            xh, mh = pack_cfg_tuples([cap_tup], device)
            if mode_kind == "window":
                b_i, m_i, beta, _ = op.causal_increments(xh, mh)
                r_seq, _ = op.causal_sliding_window(b_i, m_i, int(param_val))
            else:
                g = float(param_val)
                if g == 0.0:
                    b_i, m_i, beta, _ = op.causal_increments(xh, mh)
                    r_seq, _ = op.causal_scan_reset(b_i, m_i, retain=None)
                else:
                    _, _, beta, _ = op.causal_increments(xh, mh)
                    b_i, m_i, beta, _ = op.causal_increments(xh, mh, reset_log_decay=g * beta)
                    r_seq, _ = op.causal_scan_reset(b_i, m_i, retain=torch.exp(-g * beta))
            return r_seq, beta[0].cpu().numpy()

        # Evaluate normal_cn_chat full prompts against first 8 dev_ood states
        chat_r_seqs = [seq_raw_for_cap(chat_prompt_caps[ci])[0] for ci in range(len(NORMAL_CN_CHAT))]
        for wi in range(8):
            st0 = states_by_world[wi][0:1].to(device)
            for ci, r_seq in enumerate(chat_r_seqs):
                _, _, ts, cs, _, _, _ = op.read_seq_from_single_state(
                    st0, r_seq, routing_mode="no_discount", prior_beta=0.15
                )
                # Evaluate at last user token (before assistant header) AND track peak over user tokens
                ids_c, rngs_c = locate_span_bounds(reader, NORMAL_CN_CHAT[ci], (NORMAL_CN_CHAT[ci],))
                u0, u1 = rngs_c[0]
                ch_tau.append(float(ts[0, u1 - 1]))
                ch_cos.append(float(cs[0, u1 - 1]))
                f_traj = fam_score(ts[0, u0:u1].cpu().numpy(), cs[0, u0:u1].cpu().numpy(), cal)
                if len(f_traj):
                    ch_peak_f.append(float(f_traj.max()))

        for wi, w in enumerate(dev_worlds):
            st_both = states_by_world[wi].to(device)
            st_cw = states_by_world[cw_partners[wi]][0:1].to(device)
            b_tag = "drift" if w["drift"] else f"d{w['dim']}"

            for qi, q in enumerate(w["queries"]):
                idx_p = ind_prompt_idx[(wi, qi)]
                r_seq, beta_np = seq_raw_for_cap(prompt_caps[idx_p])
                r_a, r_b = full_prompt_ranges[idx_p]
                site_a, site_b = r_a[1] - 1, r_b[1] - 1
                T = r_seq.shape[1]
                if collect_regions and arm_name == "A4_gamma0.0":
                    for rname, (lo, hi) in region_slices(T, r_a, r_b).items():
                        if hi > lo:
                            beta_regions[rname].extend(beta_np[lo:hi].tolist())

                # Trajectory separation between site_a and site_b
                ab_cos = 1.0 - float(
                    F.cosine_similarity(r_seq[0, site_a].flatten()[None], r_seq[0, site_b].flatten()[None], dim=-1)
                )
                ab_cos_dists.append(ab_cos)

                for side in range(2):
                    _, sc, ts, cs, _, _, _ = op.read_seq_from_single_state(
                        st_both[side:side + 1], r_seq, routing_mode="no_discount", prior_beta=0.15
                    )
                    sc_np = sc[0].cpu().numpy()
                    ts_np = ts[0].cpu().numpy()
                    cs_np = cs[0].cpu().numpy()
                    f_np = fam_score(ts_np, cs_np, cal)

                    sign = 1.0 if side == 0 else -1.0
                    ta = sign * q["target"][0] / RATING_SCALE
                    tb = sign * q["target"][1] / RATING_SCALE
                    true_win = int(tb > ta)
                    key = (wi, side, qi)

                    # (a) Post-hoc span-end diagnostic
                    sa_val, sb_val = float(sc_np[site_a]), float(sc_np[site_b])
                    pred_end = int(sb_val > sa_val)
                    hit_e = int(pred_end == true_win)
                    hits_end.append(hit_e)
                    if wi in wire_set:
                        hits_end_wire.append(hit_e)
                    agree_end.append(int(pred_end == a0_dec[key]))
                    by_bk_end[b_tag].append(hit_e)
                    by_bk_end[q["mode"]].append(hit_e)
                    preds_end.extend([sa_val, sb_val])
                    targs_end.extend([ta, tb])
                    sc_a_all.append(sa_val); sc_b_all.append(sb_val)
                    tg_a_all.append(ta); tg_b_all.append(tb)

                    # (b) Purely self-detected top-2 separated F_proto peaks (zero external span boundaries!)
                    p1, p2 = detect_top2_separated_peaks(f_np, min_idx=16, min_sep=24)
                    pred_s = int(float(sc_np[p2]) > float(sc_np[p1]))
                    hit_s = int(pred_s == true_win)
                    hits_self.append(hit_s)
                    if wi in wire_set:
                        hits_self_wire.append(hit_s)
                    agree_self.append(int(pred_s == a0_dec[key]))
                    loc_ok = int((r_a[0] <= p1 <= r_a[1] + 1) and (r_b[0] <= p2 <= r_b[1] + 1))
                    loc_both.append(loc_ok)

                    if side == 0:
                        ind_tau.extend([float(ts_np[site_a]), float(ts_np[site_b])])
                        ind_cos.extend([float(cs_np[site_a]), float(cs_np[site_b])])
                        ind_peak_f.append(float(f_np[16:].max()))
                        if collect_regions:
                            for rname, (lo, hi) in region_slices(T, r_a, r_b).items():
                                if hi > lo:
                                    reg_tau[rname].extend(ts_np[lo:hi].tolist())
                                    reg_cos[rname].extend(cs_np[lo:hi].tolist())
                                    reg_f[rname].extend(f_np[lo:hi].tolist())
                                    reg_abs_sc[rname].extend(np.abs(sc_np[lo:hi]).tolist())

                # Cross-world decoy at (site_a, site_b)
                _, _, ts_cw, cs_cw, _, _, _ = op.read_seq_from_single_state(
                    st_cw, r_seq[:, [site_a, site_b]], routing_mode="no_discount", prior_beta=0.15
                )
                cw_tau.extend(ts_cw[0].cpu().tolist())
                cw_cos.extend(cs_cw[0].cpu().tolist())

            # Same-scene hard decoy at (site_a, site_b)
            for qi in range(len(hard_decoys[wi])):
                idx_h = hard_prompt_idx[(wi, qi)]
                r_seq_h, _ = seq_raw_for_cap(prompt_caps[idx_h])
                ha, hb = full_prompt_ranges[idx_h]
                _, _, ts_hd, cs_hd, _, _, _ = op.read_seq_from_single_state(
                    st_both[0:1], r_seq_h[:, [ha[1] - 1, hb[1] - 1]], routing_mode="no_discount", prior_beta=0.15
                )
                hd_tau.extend(ts_hd[0].cpu().tolist())
                hd_cos.extend(cs_hd[0].cpu().tolist())

        # Arm-calibrated familiarity too
        it50, ct50 = float(np.median(ind_tau)), float(np.median(cw_tau))
        ic50, cc50 = float(np.median(ind_cos)), float(np.median(cw_cos))
        arm_cal = dict(
            tau_init=0.5 * (it50 + ct50),
            cos_init=0.5 * (ic50 + cc50),
            fam_w_tau=(4.0 / max(ct50 - it50, 0.25)) if ct50 > it50 + 0.05 else 0.5,
            fam_w_cos=(4.0 / max(cc50 - ic50, 0.05)) if cc50 > ic50 + 0.02 else 0.5,
            fam_bias=0.0,
        )
        f_ind = fam_score(np.array(ind_tau), np.array(ind_cos), arm_cal)
        f_cw = fam_score(np.array(cw_tau), np.array(cw_cos), arm_cal)
        f_hd = fam_score(np.array(hd_tau), np.array(hd_cos), arm_cal)
        f_ch = fam_score(np.array(ch_tau), np.array(ch_cos), arm_cal)

        out = dict(
            arm=arm_name,
            mode=mode_kind,
            param=param_val,
            n_queries=len(hits_end),
            posthoc_span_end=dict(
                accuracy=float(np.mean(hits_end)),
                wire_dev16_accuracy=float(np.mean(hits_end_wire)),
                teacher_agree_vs_A0=float(np.mean(agree_end)),
                r2=r2_score(preds_end, targs_end),
                by_bucket={k: dict(n=len(v), accuracy=float(np.mean(v))) for k, v in sorted(by_bk_end.items())},
            ),
            self_detected_no_boundary=dict(
                accuracy=float(np.mean(hits_self)),
                wire_dev16_accuracy=float(np.mean(hits_self_wire)),
                teacher_agree_vs_A0=float(np.mean(agree_self)),
                both_peaks_localized_rate=float(np.mean(loc_both)),
                ind_peak_f_p50=float(np.median(ind_peak_f)) if ind_peak_f else None,
                chat_peak_f_p50=float(np.median(ch_peak_f)) if ch_peak_f else None,
                chat_peak_auroc=auroc_exact(-np.array(ch_peak_f), -np.array(ind_peak_f)) if ch_peak_f else None,
            ),
            ab_separation=dict(
                cos_dist_R_a_vs_R_b_p50=float(np.median(ab_cos_dists)),
                r_score_a_vs_target_a=pearson_r(sc_a_all, tg_a_all),
                r_score_b_vs_target_b=pearson_r(sc_b_all, tg_b_all),
                r_score_b_vs_target_a_leakage=pearson_r(sc_b_all, tg_a_all),
            ),
            familiarity=dict(
                in_domain_tau=qsummary(ind_tau),
                in_domain_cos=qsummary(ind_cos),
                in_domain_f_proto=qsummary(f_ind),
                cross_world_decoy=dict(
                    auroc_tau=auroc_exact(cw_tau, ind_tau),
                    auroc_cos=auroc_exact(cw_cos, ind_cos),
                    auroc_f_proto=auroc_exact(-f_cw, -f_ind),
                    false_trigger_rate=float((f_cw > 0.5).mean()),
                ),
                same_scene_hard_decoy=dict(
                    auroc_tau=auroc_exact(hd_tau, ind_tau),
                    auroc_cos=auroc_exact(hd_cos, ind_cos),
                    auroc_f_proto=auroc_exact(-f_hd, -f_ind),
                    false_trigger_rate=float((f_hd > 0.5).mean()),
                ),
                normal_cn_chat=dict(
                    auroc_tau=auroc_exact(ch_tau, ind_tau),
                    auroc_cos=auroc_exact(ch_cos, ind_cos),
                    auroc_f_proto=auroc_exact(-f_ch, -f_ind),
                    false_trigger_rate=float((f_ch > 0.5).mean()),
                ),
            ),
        )
        if collect_regions:
            out["region_profile"] = {
                rname: dict(
                    n_tokens=len(reg_tau[rname]),
                    tau_p50=float(np.median(reg_tau[rname])),
                    cos_p50=float(np.median(reg_cos[rname])),
                    f_proto_mean=float(np.mean(reg_f[rname])),
                    f_proto_p50=float(np.median(reg_f[rname])),
                    abs_score_p50=float(np.median(reg_abs_sc[rname])),
                )
                for rname in (
                    "sys_framing_prefix", "opt_a_interior", "opt_a_end",
                    "between_ab", "opt_b_interior", "opt_b_end", "instruction_suffix",
                )
                if reg_tau[rname]
            }
        return out

    a3_results = {}
    for w_sz in (32, 64, 96):
        a3_results[f"W{w_sz}"] = eval_span_free_arm(f"A3_W{w_sz}", "window", w_sz, collect_regions=(w_sz == 64))
        print(
            f"[Mod1] A3_W{w_sz}: end_acc={a3_results[f'W{w_sz}']['posthoc_span_end']['accuracy']:.4f} "
            f"agreeA0={a3_results[f'W{w_sz}']['posthoc_span_end']['teacher_agree_vs_A0']:.4f} "
            f"self_acc={a3_results[f'W{w_sz}']['self_detected_no_boundary']['accuracy']:.4f} "
            f"loc={a3_results[f'W{w_sz}']['self_detected_no_boundary']['both_peaks_localized_rate']:.4f}",
            flush=True,
        )

    a4_results = {}
    for gamma in (0.0, 0.25, 0.5, 1.0, 2.0):
        key = f"gamma_{gamma}"
        a4_results[key] = eval_span_free_arm(f"A4_gamma{gamma}", "reset", gamma, collect_regions=(gamma in (0.0, 0.5, 1.0)))
        print(
            f"[Mod1] A4_g{gamma}: end_acc={a4_results[key]['posthoc_span_end']['accuracy']:.4f} "
            f"agreeA0={a4_results[key]['posthoc_span_end']['teacher_agree_vs_A0']:.4f} "
            f"rB={a4_results[key]['ab_separation']['r_score_b_vs_target_b']:.3f} "
            f"leakBA={a4_results[key]['ab_separation']['r_score_b_vs_target_a_leakage']:.3f}",
            flush=True,
        )

    # Also compute A2's own A/B separation reference
    a2_cos_ab = []
    for wi, w in enumerate(dev_worlds):
        for qi in range(len(w["queries"])):
            ra, rb = a2_raw[("ind", wi, qi)]
            a2_cos_ab.append(1.0 - float(F.cosine_similarity(ra.flatten()[None], rb.flatten()[None], dim=-1)))

    a2_vs_a0_gap = a2_res["accuracy"] - a0_res["accuracy"]
    a2_vs_a0_wire_gap = a2_res["wire_dev16_accuracy"] - a0_res["wire_dev16_accuracy"]
    del prompt_caps, chat_prompt_caps
    gc.collect()

    return dict(
        worlds_total=len(dev_worlds),
        streams_total=2 * len(dev_worlds),
        wire_dev16_worlds=len(wire_dev_idx),
        A0=a0_res,
        A1=a1_res,
        A1_quoted=a1q_res,
        A2=a2_res | {"ab_cos_dist_p50": float(np.median(a2_cos_ab))},
        A2_quote=a2q_res,
        A3_sliding_window=a3_results,
        A4_barrier_soft_reset=a4_results,
        L14_beta_by_region={k: qsummary(v) for k, v in beta_regions.items()},
        astra_compatibility_verdict=dict(
            A0_acc=a0_res["accuracy"],
            A1_acc=a1_res["accuracy"],
            A2_acc=a2_res["accuracy"],
            A2_minus_A0=a2_vs_a0_gap,
            A2_within_5pp_of_A0=bool(a2_vs_a0_gap >= -0.05),
            wire_dev16_A0_acc=a0_res["wire_dev16_accuracy"],
            wire_dev16_A2_acc=a2_res["wire_dev16_accuracy"],
            wire_dev16_A2_minus_A0=a2_vs_a0_wire_gap,
            wire_dev16_A2_within_5pp=bool(a2_vs_a0_wire_gap >= -0.05),
        ),
    ), a0_cal


# ---------------- Module 2: 4-Way Read-Routing Ablation ----------------
@torch.no_grad()
def run_module2(op, dev_worlds, states_by_world, encoded_worlds):
    device = op.train_mean.device
    variants = (
        ("R0_ge2", "ge2", 0.15),
        ("R1_gate0_bug", "gate0_bug", 0.15),
        ("R2_no_discount_b0.10", "no_discount", 0.10),
        ("R2_no_discount_b0.15", "no_discount", 0.15),
        ("R2_no_discount_b0.25", "no_discount", 0.25),
        ("R3_log_var", "log_var", 0.15),
    )

    # Report natural prototype count patterns on all 24 dev_ood worlds
    nat_counts = [
        states_by_world[wi][0, 0, 0, O.WIDTH + O.N_PROTOS, :O.N_PROTOS].float().tolist()
        for wi in range(len(dev_worlds))
    ]
    nat_has_n1 = sum(any(c == 1.0 for c in cnt) for cnt in nat_counts)

    # Build (b) 1-shot [8, 1, 0, 0] states, (c1) cross-world outlier [1, 6, 1, 0], (c2) near-boundary T1-like [1, 6, 1, 0]
    d8_idx = [wi for wi, w in enumerate(dev_worlds) if (not w["drift"]) and w["dim"] == 8]
    oneshot_cases = []
    cw_outlier_cases = []
    near_outlier_cases = []

    for pos, wi in enumerate(d8_idx):
        wj = d8_idx[(pos + 1) % len(d8_idx)]
        wk = d8_idx[(pos + 2) % len(d8_idx)]
        enc_i = encoded_worlds[wi]
        enc_j = encoded_worlds[wj]
        enc_k = encoded_worlds[wk]

        # (b) [8, 1, 0, 0]: 8 turns of wi -> +1 turn of wj
        st_i = states_by_world[wi].to(device)  # (2, ...)
        raw_j0 = enc_j["history_raw"][0:1].to(device).expand(2, -1, -1, -1)
        p_j0 = enc_j["pooled"][:, 0].to(device)
        v_j0 = enc_j["value"][:, 0].to(device)
        slot_claim, _, _ = op._match_proto(st_i, raw_j0, allow_claim=True)
        st_1shot = op.update_raw(st_i, raw_j0, p_j0, v_j0)
        c_1shot = st_1shot[0, 0, 0, O.WIDTH + O.N_PROTOS, :O.N_PROTOS].float().cpu().tolist()
        sid_j = int(slot_claim[0].item())
        if c_1shot[sid_j] == 1.0:
            oneshot_cases.append((wi, wj, sid_j, st_1shot.cpu(), c_1shot))

        # (c1) Cross-world outlier [1, 6, 1, 0]: turn j[0], then 6 turns of i[0:6], then turn k[0]
        st_c1 = op.initial(2, device, torch.bfloat16)
        st_c1 = op.update_raw(st_c1, raw_j0, p_j0, v_j0)
        main_slots_seen = []
        for t in range(6):
            rt = enc_i["history_raw"][t:t + 1].to(device).expand(2, -1, -1, -1)
            sl_t, _, _ = op._match_proto(st_c1, rt, allow_claim=True)
            main_slots_seen.append(int(sl_t[0].item()))
            st_c1 = op.update_raw(st_c1, rt, enc_i["pooled"][:, t].to(device), enc_i["value"][:, t].to(device))
        raw_k0 = enc_k["history_raw"][0:1].to(device).expand(2, -1, -1, -1)
        st_c1 = op.update_raw(st_c1, raw_k0, enc_k["pooled"][:, 0].to(device), enc_k["value"][:, 0].to(device))
        c_c1 = st_c1[0, 0, 0, O.WIDTH + O.N_PROTOS, :O.N_PROTOS].float().cpu().tolist()
        main_slot_c1 = int(np.argmax(c_c1))
        if c_c1[main_slot_c1] >= 4.0 and any(c == 1.0 for c in c_c1):
            cw_outlier_cases.append((wi, main_slot_c1, st_c1.cpu(), c_c1))

        # (c2) Near-boundary T1-like [1, 6, 1, 0]: 6 turns of wi -> main cluster, + 2 interpolated outliers at d2_adj ~ 1.50 * run_sig2
        st_m = op.initial(2, device, torch.bfloat16)
        for t in range(6):
            rt = enc_i["history_raw"][t:t + 1].to(device).expand(2, -1, -1, -1)
            st_m = op.update_raw(st_m, rt, enc_i["pooled"][:, t].to(device), enc_i["value"][:, t].to(device))
        c_m = st_m[0, 0, 0, O.WIDTH + O.N_PROTOS, :O.N_PROTOS].float().cpu().tolist()
        ms_c2 = int(np.argmax(c_m))
        mu_m = st_m[0, :, :, O.WIDTH + ms_c2, :].float()  # (4, 8, 64)
        # Build 2 real-feature interpolated outliers shifted just above SPLIT_RATIO * running_sigma2
        run_s2 = float(op.running_sigma2)
        target_d2 = 1.55 * run_s2 * (1.0 + 1.0 / max(1.0, c_m[ms_c2]))
        st_c2 = st_m.clone()
        for base_other, fb_enc in ((enc_j["history_raw"][0].to(device), enc_j), (enc_k["history_raw"][0].to(device), enc_k)):
            vec_dir = base_other.float() - mu_m
            cur_d2 = float(vec_dir.square().sum())
            scale = math.sqrt(target_d2 / max(cur_d2, 1e-6))
            raw_out = (mu_m + scale * vec_dir).unsqueeze(0).expand(2, -1, -1, -1)
            st_c2 = op.update_raw(st_c2, raw_out, fb_enc["pooled"][:, 0].to(device), fb_enc["value"][:, 0].to(device))
        c_c2 = st_c2[0, 0, 0, O.WIDTH + O.N_PROTOS, :O.N_PROTOS].float().cpu().tolist()
        if c_c2[ms_c2] >= 4.0 and sum(c == 1.0 for c in c_c2) >= 2:
            near_outlier_cases.append((wi, ms_c2, st_c2.cpu(), c_c2))

    # Also check unified tau_sel vs tau_min mismatch on the multi-proto states (logged for Module 4 too!)
    tau_sel_vs_min_mismatches = []

    results = {}
    for vname, rmode, beta in variants:
        # (a) Natural dev_ood
        nat_hits, nat_preds, nat_targs = [], [], []
        for wi, w in enumerate(dev_worlds):
            st = states_by_world[wi].to(device)
            qr = encoded_worlds[wi]["questions_raw"].to(device)  # (2Q, 4, 8, 64)
            Q = len(w["queries"])
            for side in range(2):
                _, sc, _, _, _, _, _ = op.read_seq_from_single_state(
                    st[side:side + 1], qr.unsqueeze(0), routing_mode=rmode, prior_beta=beta
                )
                sc_p = sc[0].view(Q, 2).cpu().tolist()
                sign = 1.0 if side == 0 else -1.0
                for qi, q in enumerate(w["queries"]):
                    ta, tb = sign * q["target"][0] / RATING_SCALE, sign * q["target"][1] / RATING_SCALE
                    nat_hits.append(int((sc_p[qi][1] > sc_p[qi][0]) == (tb > ta)))
                    nat_preds.extend(sc_p[qi]); nat_targs.extend([ta, tb])

        # (b) 1-shot [8, 1, 0, 0]
        os_new_hit, os_old_kept = [], []
        for wi, wj, sid_j, st_cpu, _ in oneshot_cases:
            st = st_cpu.to(device)
            qr_j = encoded_worlds[wj]["questions_raw"].to(device)
            qr_i = encoded_worlds[wi]["questions_raw"].to(device)
            _, _, ts_j, _, tm_j, sl_j, _ = op.read_seq_from_single_state(
                st[0:1], qr_j.unsqueeze(0), routing_mode=rmode, prior_beta=beta
            )
            _, _, ts_i, _, tm_i, sl_i, _ = op.read_seq_from_single_state(
                st[0:1], qr_i.unsqueeze(0), routing_mode=rmode, prior_beta=beta
            )
            os_new_hit.extend((sl_j[0] == sid_j).cpu().tolist())
            os_old_kept.extend((sl_i[0] != sid_j).cpu().tolist())
            if vname == "R2_no_discount_b0.15":
                diff_tm = (ts_i[0] - tm_i[0]).abs().cpu().tolist() + (ts_j[0] - tm_j[0]).abs().cpu().tolist()
                tau_sel_vs_min_mismatches.extend(diff_tm)

        # Helper for outlier testbeds (c1 & c2)
        def eval_outliers(case_list):
            prot, hits, preds, targs = [], [], [], []
            for wi, ms, st_cpu, _ in case_list:
                st = st_cpu.to(device)
                qr = encoded_worlds[wi]["questions_raw"].to(device)
                Q = len(dev_worlds[wi]["queries"])
                for side in range(2):
                    _, sc, ts, _, tm, sl, _ = op.read_seq_from_single_state(
                        st[side:side + 1], qr.unsqueeze(0), routing_mode=rmode, prior_beta=beta
                    )
                    prot.extend((sl[0] == ms).cpu().tolist())
                    sc_p = sc[0].view(Q, 2).cpu().tolist()
                    sign = 1.0 if side == 0 else -1.0
                    for qi, q in enumerate(dev_worlds[wi]["queries"]):
                        ta, tb = sign * q["target"][0] / RATING_SCALE, sign * q["target"][1] / RATING_SCALE
                        hits.append(int((sc_p[qi][1] > sc_p[qi][0]) == (tb > ta)))
                        preds.extend(sc_p[qi]); targs.extend([ta, tb])
                    if side == 0 and vname == "R2_no_discount_b0.15":
                        tau_sel_vs_min_mismatches.extend((ts[0] - tm[0]).abs().cpu().tolist())
            return dict(
                n_worlds=len(case_list),
                n_queries=len(hits),
                main_cluster_protected_rate=float(np.mean(prot)) if prot else None,
                accuracy=float(np.mean(hits)) if hits else None,
                r2=r2_score(preds, targs) if preds else None,
            )

        results[vname] = dict(
            routing_mode=rmode,
            prior_beta=beta,
            natural_dev_ood=dict(n=len(nat_hits), accuracy=float(np.mean(nat_hits)), r2=r2_score(nat_preds, nat_targs)),
            oneshot_8_1=dict(
                n_worlds=len(oneshot_cases),
                n_queries=len(os_new_hit),
                new_topic_slot1_hit_rate=float(np.mean(os_new_hit)) if os_new_hit else None,
                old_topic_slot0_kept_rate=float(np.mean(os_old_kept)) if os_old_kept else None,
            ),
            cross_world_outlier_1_6_1=eval_outliers(cw_outlier_cases),
            near_boundary_T1_like_1_6_1=eval_outliers(near_outlier_cases),
        )
        print(
            f"[Mod2] {vname:22s}: dev={results[vname]['natural_dev_ood']['accuracy']:.4f} "
            f"1shot={results[vname]['oneshot_8_1']['new_topic_slot1_hit_rate']:.4f} "
            f"cw_out_prot={results[vname]['cross_world_outlier_1_6_1']['main_cluster_protected_rate']:.4f} "
            f"near_out_prot={results[vname]['near_boundary_T1_like_1_6_1']['main_cluster_protected_rate']:.4f} "
            f"near_out_acc={results[vname]['near_boundary_T1_like_1_6_1']['accuracy']:.4f}",
            flush=True,
        )

    mismatch_arr = np.asarray(tau_sel_vs_min_mismatches, dtype=np.float64)
    tau_consistency = dict(
        n_obs=int(len(mismatch_arr)),
        frac_tau_sel_ne_tau_min=float((mismatch_arr > 1e-6).mean()) if len(mismatch_arr) else 0.0,
        max_abs_tau_sel_minus_tau_min=float(mismatch_arr.max()) if len(mismatch_arr) else 0.0,
    )
    return dict(
        natural_dev_ood_counts_with_n1=nat_has_n1,
        natural_dev_ood_worlds=len(dev_worlds),
        oneshot_worlds_constructed=len(oneshot_cases),
        cw_outlier_worlds_constructed=len(cw_outlier_cases),
        near_boundary_outlier_worlds_constructed=len(near_outlier_cases),
        variants=results,
        tau_sel_vs_tau_min_diagnostic=tau_consistency,
    )


# ---------------- Module 3: True 1-Shot Memory Content Recall Test (n_p == 1: mu_p vs mu_run) ----------------
@torch.no_grad()
def run_module3(reader, op, dev_worlds, states_by_world, encoded_worlds):
    device = reader.device
    # Pick 16 Topic A worlds (12 d8 static + 4 d8 drift) and pair each with a distinct Topic B d8 static world
    topic_a_ids = [wi for wi, w in enumerate(dev_worlds) if w["dim"] == 8][:16]
    d8_static = [wi for wi, w in enumerate(dev_worlds) if (not w["drift"]) and w["dim"] == 8]
    world_scenes = [
        next(sc for sc in B.WORDS["dev_ood"]["scenes"] if sc in w["history"][0]["text"])
        for w in dev_worlds
    ]

    # Prepare feedback embeddings for +4 and -4
    fb_pos_str = C65.DEV_FB_FORMS[0].format(y=+4)
    fb_neg_str = C65.DEV_FB_FORMS[0].format(y=-4)
    fb_cache = C65.FastLayerCache(reader, feedback_texts=[fb_pos_str, fb_neg_str])
    y_fb, my_fb = fb_cache.pack_feedback([fb_pos_str, fb_neg_str])
    p_fb, v_fb = op.feedback_features(y_fb, my_fb)
    p_pos, v_pos = p_fb[0:1], v_fb[0:1]
    p_neg, v_neg = p_fb[1:2], v_fb[1:2]
    del fb_cache

    # Build 16 paired [8, 1, 0, 0] trajectories + paraphrase & opposite queries for each 1-shot Topic B turn
    rng = random.Random(SEED + 3001)
    pair_specs = []
    extra_cfg_texts = []
    for k, wi in enumerate(topic_a_ids):
        cands_b = [j for j in d8_static if j != wi and world_scenes[j] != world_scenes[wi]]
        wj = cands_b[k % len(cands_b)]
        wb = dev_worlds[wj]
        turn0 = wb["history"][0]
        # Extract exact feature names, levels, and scene of world wj to render clean paraphrase & opposite configs
        vb_text = turn0["text"]
        scene_b = world_scenes[wj]
        # Parse (feature, value) pairs from turn0["text"]
        spec_body = vb_text.split("「", 1)[1].split("」", 1)[0] if "「" in vb_text else vb_text.split("：", 1)[1].rstrip("。")
        rel_b = turn0["relation"]
        sep_tok = rel_b.replace("{f}", "").replace("{v}", "")
        clauses = spec_body.split("、")
        fv_pairs = [c.split(sep_tok, 1) for c in clauses]
        check(len(fv_pairs) == 8, f"failed to parse 8 clauses from {spec_body}")

        # Paraphrase: reversed/shuffled clause order + unseen DEV_REV_REL / DEV_SWAP_REL template!
        alt_rel = C65.DEV_REV_REL[k % len(C65.DEV_REV_REL)]
        alt_wrap = C65.DEV_WRAPPERS[(k + 1) % len(C65.DEV_WRAPPERS)]
        perm = list(range(8))
        rng.shuffle(perm)
        if perm == list(range(8)):
            perm = perm[::-1]
        para_spec = "、".join(alt_rel.format(f=fv_pairs[idx][0], v=fv_pairs[idx][1]) for idx in perm)
        para_text = alt_wrap.format(scene=scene_b, spec=para_spec)

        # Opposite config: flip all 8 attribute values to the complementary value in WORDS["dev_ood"]["levels"]!
        val_flip = {}
        for lv0, lv1 in B.WORDS["dev_ood"]["levels"]:
            val_flip[lv0] = lv1
            val_flip[lv1] = lv0
        opp_spec = "、".join(alt_rel.format(f=fv_pairs[idx][0], v=val_flip[fv_pairs[idx][1]]) for idx in perm)
        opp_text = alt_wrap.format(scene=scene_b, spec=opp_spec)

        extra_cfg_texts.extend([vb_text, para_text, opp_text])
        pair_specs.append((wi, wj, vb_text, para_text, opp_text))

    # Encode all unique Topic B query texts once
    uniq_b = list(dict.fromkeys(extra_cfg_texts))
    b_ids = [reader.tk.encode(t, add_special_tokens=False) for t in uniq_b]
    b_caps = capture_token_ids_cfg_layers(reader, b_ids)
    b_raw = {}
    for ix_c in old.chunks(list(range(len(uniq_b))), 64):
        xh, mh = pack_cfg_tuples([b_caps[i] for i in ix_c], device)
        rk, _ = op.causal_raw_key_full(xh, mh)
        for j, i in enumerate(ix_c):
            b_raw[uniq_b[i]] = rk[j].cpu()
    del b_caps

    # Roll out the 16 paired (pos, neg) [8, 1, 0, 0] states
    built_pairs = []
    for wi, wj, exact_t, para_t, opp_t in pair_specs:
        # Ensure base Topic A state has exactly 8 turns (for drift worlds use phase-1 8 turns!)
        enc_a = encoded_worlds[wi]
        st_a = op.initial(1, device, torch.bfloat16)
        for t in range(8):
            st_a = op.update_raw(
                st_a,
                enc_a["history_raw"][t:t + 1].to(device),
                enc_a["pooled"][0:1, t].to(device),
                enc_a["value"][0:1, t].to(device),
            )
        raw_b1 = b_raw[exact_t].unsqueeze(0).to(device)
        sl_b, _, _ = op._match_proto(st_a, raw_b1, allow_claim=True)
        st_pos = op.update_raw(st_a, raw_b1, p_pos, v_pos)
        st_neg = op.update_raw(st_a, raw_b1, p_neg, v_neg)
        cnts = st_pos[0, 0, 0, O.WIDTH + O.N_PROTOS, :O.N_PROTOS].float().cpu().tolist()
        sid_b = int(sl_b.item())
        check(cnts[sid_b] == 1.0, f"expected n=1 claim for 1-shot Topic B, got {cnts}")
        built_pairs.append((wi, wj, sid_b, st_pos.cpu(), st_neg.cpu(), exact_t, para_t, opp_t))

    regimes = (
        ("R0_ge2", "ge2", 0.15, False),
        ("gate0_mu_p", "no_discount", 0.15, False),
        ("fixed_mu_run", "no_discount", 0.15, True),
    )

    out = {}
    for rname, rmode, beta, n1_align in regimes:
        exact_sign, exact_margin, exact_flip, exact_zero = [], [], [], []
        para_sign, para_margin, para_flip, para_zero = [], [], [], []
        pair_vs_opp_acc = []
        old_a_acc, old_a_base_acc = [], []
        slot_hit_exact, slot_hit_para = [], []

        for wi, wj, sid_b, st_pos_c, st_neg_c, exact_t, para_t, opp_t in built_pairs:
            st_pos = st_pos_c.to(device)
            st_neg = st_neg_c.to(device)
            q3 = torch.stack([b_raw[exact_t], b_raw[para_t], b_raw[opp_t]], dim=0).unsqueeze(0).to(device)
            _, sc_p, _, _, _, sl_p, _ = op.read_seq_from_single_state(
                st_pos, q3, routing_mode=rmode, prior_beta=beta, n1_align_running_mu=n1_align
            )
            _, sc_n, _, _, _, sl_n, _ = op.read_seq_from_single_state(
                st_neg, q3, routing_mode=rmode, prior_beta=beta, n1_align_running_mu=n1_align
            )
            sp_ex, sp_pa, sp_op = sc_p[0].cpu().tolist()
            sn_ex, sn_pa, sn_op = sc_n[0].cpu().tolist()

            slot_hit_exact.append(int(int(sl_p[0, 0]) == sid_b))
            slot_hit_para.append(int(int(sl_p[0, 1]) == sid_b))

            exact_sign.extend([int(sp_ex > 0.0), int(sn_ex < 0.0)])
            exact_margin.append(sp_ex - sn_ex)
            exact_flip.append(int(sp_ex > sn_ex))
            exact_zero.extend([int(abs(sp_ex) < 1e-6), int(abs(sn_ex) < 1e-6)])

            para_sign.extend([int(sp_pa > 0.0), int(sn_pa < 0.0)])
            para_margin.append(sp_pa - sn_pa)
            para_flip.append(int(sp_pa > sn_pa))
            para_zero.extend([int(abs(sp_pa) < 1e-6), int(abs(sn_pa) < 1e-6)])

            # Pairwise: on pos stream para should beat opp; on neg stream opp should beat para!
            pair_vs_opp_acc.extend([int(sp_pa > sp_op), int(sn_op > sn_pa)])

            # Old Topic A retention (check Topic A queries on st_pos vs before 1-shot!)
            if not dev_worlds[wi]["drift"]:
                qr_a = encoded_worlds[wi]["questions_raw"].to(device)
                Q = len(dev_worlds[wi]["queries"])
                _, sc_oa, _, _, _, _, _ = op.read_seq_from_single_state(
                    st_pos, qr_a.unsqueeze(0), routing_mode=rmode, prior_beta=beta, n1_align_running_mu=n1_align
                )
                _, sc_base, _, _, _, _, _ = op.read_seq_from_single_state(
                    states_by_world[wi][0:1].to(device), qr_a.unsqueeze(0),
                    routing_mode=rmode, prior_beta=beta, n1_align_running_mu=n1_align
                )
                sc_oa_p = sc_oa[0].view(Q, 2).cpu().tolist()
                sc_ba_p = sc_base[0].view(Q, 2).cpu().tolist()
                for qi, q in enumerate(dev_worlds[wi]["queries"]):
                    tw = int(q["target"][1] > q["target"][0])
                    old_a_acc.append(int((sc_oa_p[qi][1] > sc_oa_p[qi][0]) == tw))
                    old_a_base_acc.append(int((sc_ba_p[qi][1] > sc_ba_p[qi][0]) == tw))

        out[rname] = dict(
            n_pairs=len(built_pairs),
            slot1_hit_exact=float(np.mean(slot_hit_exact)),
            slot1_hit_paraphrase=float(np.mean(slot_hit_para)),
            exact_repeat=dict(
                sign_acc=float(np.mean(exact_sign)),
                pos_minus_neg_margin_mean=float(np.mean(exact_margin)),
                pos_minus_neg_margin_median=float(np.median(exact_margin)),
                donor_flip_rate=float(np.mean(exact_flip)),
                exact_zero_rate=float(np.mean(exact_zero)),
            ),
            paraphrase_novel=dict(
                sign_acc=float(np.mean(para_sign)),
                pos_minus_neg_margin_mean=float(np.mean(para_margin)),
                pos_minus_neg_margin_median=float(np.median(para_margin)),
                donor_flip_rate=float(np.mean(para_flip)),
                exact_zero_rate=float(np.mean(para_zero)),
                pairwise_vs_opposite_acc=float(np.mean(pair_vs_opp_acc)),
            ),
            old_topic_a_retention=dict(
                n_queries=len(old_a_acc),
                acc_after_1shot=float(np.mean(old_a_acc)) if old_a_acc else None,
                acc_before_1shot=float(np.mean(old_a_base_acc)) if old_a_base_acc else None,
            ),
        )
        print(
            f"[Mod3] {rname:14s}: exact_sign={out[rname]['exact_repeat']['sign_acc']:.3f} "
            f"exact_zero={out[rname]['exact_repeat']['exact_zero_rate']:.3f} "
            f"exact_margin={out[rname]['exact_repeat']['pos_minus_neg_margin_mean']:+.3f} "
            f"para_flip={out[rname]['paraphrase_novel']['donor_flip_rate']:.3f} "
            f"pair_opp={out[rname]['paraphrase_novel']['pairwise_vs_opposite_acc']:.3f} "
            f"oldA={out[rname]['old_topic_a_retention']['acc_after_1shot']:.3f}",
            flush=True,
        )
    return out


# ---------------- Module 4: Short-Phrase D_MIN=3 Boundary & BF16 Age Saturation ----------------
@torch.no_grad()
def run_module4(reader, op, states_by_world, a0_cal, tau_consistency):
    device = reader.device
    phrase_ids = [reader.tk.encode(p, add_special_tokens=False) for p in SHORT_PHRASES]
    phrase_caps = capture_token_ids_cfg_layers(reader, phrase_ids)
    # Test against all 48 non-empty dev_ood BF16 states
    all_st = torch.cat(states_by_world, dim=0).to(device)  # (48, 4, 8, 69, 64)

    phrase_rows = []
    for p_str, pids, cap in zip(SHORT_PHRASES, phrase_ids, phrase_caps, strict=True):
        xh, mh = pack_cfg_tuples([cap], device)
        raw, z_tot = op.causal_raw_key_full(xh, mh)
        a_sum = float(2.0 * z_tot.mean().cpu())  # 2*Z matches dense A.sum()
        r_norm = float(raw.flatten().norm().cpu())
        raw_exp = raw.expand(len(all_st), -1, -1, -1)
        _, _, ts, cs, _, _, _ = op.read_raw_mode(all_st, raw_exp, routing_mode="no_discount", prior_beta=0.15)
        ts_np = ts.cpu().numpy()
        cs_np = cs.cpu().numpy()
        f_np = fam_score(ts_np, cs_np, a0_cal)
        phrase_rows.append(dict(
            phrase=p_str,
            n_tokens=len(pids),
            tokens=[reader.tk.decode([t]) for t in pids],
            A_sum_mean_bank=a_sum,
            raw_norm=r_norm,
            zero_key=bool(r_norm == 0.0),
            tau_sel_p50=float(np.median(ts_np)),
            cos_sel_p50=float(np.median(cs_np)),
            f_proto_p50=float(np.median(f_np)),
            false_trigger_rate=float((f_np > 0.5).mean()),
        ))
        print(
            f"[Mod4] '{p_str}' n_tok={len(pids)} A_sum={a_sum:.4f} ||R||={r_norm:.4f} "
            f"tau={float(np.median(ts_np)):.3f} cos={float(np.median(cs_np)):.4f} F={float(np.median(f_np)):.4f}",
            flush=True,
        )

    # Exact BF16 age + 1 saturation verification
    age = torch.tensor(0.0, dtype=torch.bfloat16)
    first_stall = None
    for step in range(1, 1025):
        nxt = (age.float() + 1.0).clamp_max(O.AGE_CAP).to(torch.bfloat16)
        if first_stall is None and float(nxt) == float(age):
            first_stall = step
        age = nxt
    bf16_age_check = dict(
        age_cap=O.AGE_CAP,
        turns_simulated=1024,
        first_stall_turn=first_stall,
        final_bf16_age=float(age),
        saturates_at_256=bool(float(age) == 256.0 and first_stall == 257),
    )
    return dict(
        short_phrases=phrase_rows,
        bf16_age_saturation=bf16_age_check,
        unified_tau_sel_vs_tau_min=tau_consistency,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir = args.run_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    blocked = install_blind_guard(out_dir)
    print(f"[gate0b-stepa] blind guard active: {blocked} probes blocked", flush=True)

    check(torch.cuda.is_available(), "local GPU required")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()

    reader = C65.make_reader()
    before = reader.base_before
    check(before == BASE, "frozen base weight mismatch before run")
    op = load_pinned_causal_op(reader)

    # Generate dev_ood worlds deterministically (ZERO sealed exam/label access!)
    plan = D65.training_plan_65d(False)
    dev_worlds = [D65.writer_world_65d("dev_ood", dim, seed, drift=drift, extra_1diff=0) for dim, drift, seed in plan["dev_ood"]]
    wire_dev_idx = plan["wire_dev_idx"]

    # Roll out BF16 states ONCE on all 24 dev_ood worlds (48 streams) using pinned 65d D-bind + ExperienceOperator66Causal
    t_ro = time.perf_counter()
    cfg_texts = [t for w in dev_worlds for t in ([r["text"] for r in w["history"]] + [x for q in w["queries"] for x in q["texts"]])]
    fb_texts = [t for w in dev_worlds for stream in w["feedback"] for t in stream]
    cache = C65.FastLayerCache(reader, config_texts=cfg_texts, feedback_texts=fb_texts)
    states_by_world = []
    encoded_worlds = []
    with torch.no_grad():
        for w in dev_worlds:
            enc = C65.encode_world_raw(op, cache, w)
            st = op.initial(2, reader.device, torch.bfloat16)
            for t in range(len(enc["history_raw"])):
                rt = enc["history_raw"][t].expand(2, -1, -1, -1)
                st = op.update_raw(st, rt, enc["pooled"][:, t], enc["value"][:, t])
            states_by_world.append(st.cpu().contiguous())
            encoded_worlds.append(dict(
                history_raw=enc["history_raw"].cpu(),
                questions_raw=enc["questions_raw"].cpu(),
                pooled=enc["pooled"].cpu(),
                value=enc["value"].cpu(),
            ))
    del cache
    gc.collect()
    print(f"[gate0b-stepa] rolled out {len(dev_worlds)} dev_ood worlds ({2*len(dev_worlds)} streams) in {time.perf_counter()-t_ro:.1f}s", flush=True)

    # Run all 5 diagnostic modules
    t0 = time.perf_counter()
    mod0 = run_module0(reader, op, dev_worlds, states_by_world[0][0])
    print(f"[Mod0] fp64_err={mod0['equivalence_max_abs_fp64']:.2e} fp32_err={mod0['equivalence_max_abs_fp32']:.2e} op_prefix_zero={mod0['operator_prefix_invariance_exact_zero']} static_nodes={mod0['static_nodes_66_causal']} ({time.perf_counter()-t0:.1f}s)", flush=True)

    t1 = time.perf_counter()
    mod1, a0_cal = run_module1(reader, op, dev_worlds, wire_dev_idx, states_by_world, encoded_worlds)
    print(f"[Mod1] A0={mod1['A0']['accuracy']:.4f} A1={mod1['A1']['accuracy']:.4f} A1q={mod1['A1_quoted']['accuracy']:.4f} A2={mod1['A2']['accuracy']:.4f} A2q={mod1['A2_quote']['accuracy']:.4f} A2-A0={mod1['astra_compatibility_verdict']['A2_minus_A0']:+.4f} ({time.perf_counter()-t1:.1f}s)", flush=True)

    t2 = time.perf_counter()
    mod2 = run_module2(op, dev_worlds, states_by_world, encoded_worlds)
    print(f"[Mod2] routing ablation finished in {time.perf_counter()-t2:.1f}s", flush=True)

    t3 = time.perf_counter()
    mod3 = run_module3(reader, op, dev_worlds, states_by_world, encoded_worlds)
    print(f"[Mod3] 1-shot content recall finished in {time.perf_counter()-t3:.1f}s", flush=True)

    t4 = time.perf_counter()
    mod4 = run_module4(reader, op, states_by_world, a0_cal, mod2["tau_sel_vs_tau_min_diagnostic"])
    print(f"[Mod4] short-phrase & BF16 age checks finished in {time.perf_counter()-t4:.1f}s", flush=True)

    torch.cuda.synchronize()
    after = reader.verify()
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    check(before == after == BASE, "frozen base weight changed")
    check(peak_gib <= 11.5, f"peak VRAM {peak_gib:.3f} GiB > 11.5 GiB")
    spent = time.perf_counter() - started

    scripts = {
        "exp_operator_66_causal": sha(ROOT / "exp_operator_66_causal.py"),
        "stage2_route2_66_gate0b_stepa": sha(ROOT / "stage2_route2_66_gate0b_stepa.py"),
        "exp_operator_66_gate0": sha(ROOT / "exp_operator_66_gate0.py"),
        "exp_operator_65c": sha(ROOT / "exp_operator_65c.py"),
    }
    result = dict(
        experiment="4B-66-gate0b-stepa",
        split_scope="dev_ood_only_zero_training",
        base=BASE,
        pinned_selected_op_sha256=PIN_OP65D_WEIGHTS,
        scripts=scripts,
        blocked_probes=blocked,
        seconds=spent,
        peak_gib=peak_gib,
        oom=0,
        colab_cu=0,
        module0_causal_equivalence=mod0,
        module1_span_free_probe=mod1,
        module2_routing_ablation=mod2,
        module3_oneshot_recall=mod3,
        module4_boundaries_and_bf16=mod4,
    )
    res_path = out_dir / "result.json"
    if res_path.exists():
        res_path.unlink()
    save(res_path, result)

    man_path = out_dir / "stepa.manifest.json"
    if man_path.exists():
        man_path.unlink()
    save(
        man_path,
        dict(
            phase="gate0b_stepa",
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
    print(
        f"STEP_A_OK 4B-66-gate0b-stepa static_nodes={mod0['static_nodes_66_causal']} "
        f"fp64_err={mod0['equivalence_max_abs_fp64']:.2e} op_prefix_zero=True "
        f"A0={mod1['A0']['accuracy']:.4f} A1={mod1['A1']['accuracy']:.4f} A2={mod1['A2']['accuracy']:.4f} "
        f"A2_compat_5pp={mod1['astra_compatibility_verdict']['A2_within_5pp_of_A0']} "
        f"blocked={blocked} peak_gib={peak_gib:.3f} seconds={spent:.2f} oom=0 colab_cu=0",
        flush=True,
    )


if __name__ == "__main__":
    main()
