"""4B-65c-gate-v3: Step 1B write-side verification with damped causal world mean & 120 train worlds."""

from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import time

import torch
from torch.nn import functional as F
from safetensors.torch import save_file

import exp_operator_65c as O
import stage2_route2_65b as B


SEED = 653401
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments" / "runs" / "4B-65b-full"
RUN = ROOT / "experiments" / "runs" / "4B-65c-gate-v3"

TRAIN_HIST_FORMS = ("{f}为{v}", "{f}配以{v}", "{f}选用{v}", "{v}用于{f}")
TRAIN_SWAP_FORMS = ("{f}为{v}", "{f}配以{v}", "{f}选用{v}", "{f}采用{v}")
TRAIN_REV_FORMS = ("{v}用于{f}", "用{v}作{f}", "{v}配给{f}")
TRAIN_FB_FORMS = (
    "评审人给这轮的整体评价为{y:+d}分。",
    "用户对本次配置的整体评价为{y:+d}分。",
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

DEV_HIST_FORMS = ("{f}列作{v}", "{f}配备{v}")
DEV_SWAP_FORMS = ("{f}设置为{v}", "{f}取{v}")
DEV_REV_FORMS = ("以{v}作{f}", "{v}归于{f}")
DEV_FB_FORM = "体验官对该组合打分：{y:+d}分。"


def check(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def writer_world_v3(split, dim, seed, *, drift=False):
    rng = random.Random(seed)
    v = B.WORDS[split]
    names = rng.sample(v["features"], dim)
    scene = rng.choice(v["scenes"])
    levels, pref_before, pref_after, histories, queries = [], [], [], [], []
    order_check = []
    flips_set = {0, 1, 4, 5} if drift else set()

    for g in range(dim // 8):
        distinct = rng.sample(v["levels"], 6)
        levels.append([distinct[0]] * 2 + [distinct[1]] * 2 + distinct[2:])
        a, b = rng.choice((-1, 1)), rng.choice((-1, 1))
        w0 = [a, -a, b, -b, *(rng.choice((-1, 1)) for _ in range(4))]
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

        def render(sign, order, form):
            parts = [form.format(f=names[8 * g + i], v=levels[g][i][int(sign[i] > 0)]) for i in order]
            if split == "train":
                return f"{scene}的核样清单载明：" + "、".join(parts) + "。"
            return f"在{scene}试样中观察到：" + "、".join(parts) + "。"

        h_forms = TRAIN_HIST_FORMS if split == "train" else DEV_HIST_FORMS
        phases = (0, 1) if drift else (0,)
        for ph in phases:
            h8 = B.balanced_h8(rng)
            for values in h8:
                text = render(values, new_order(), rng.choice(h_forms))
                fingerprints.add(tuple(values))
                histories.append(dict(text=text, vector=values, group=g, phase=ph))

        swap_forms = TRAIN_SWAP_FORMS if split == "train" else DEV_SWAP_FORMS
        rev_forms = TRAIN_REV_FORMS if split == "train" else DEV_REV_FORMS

        if drift:
            # 2 flipped queries (roles 0/1 colliding pair + single flipped role 4) and 2 kept queries (roles 2/3 colliding pair + single kept role 6)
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
                texts = [render(vec, order, form) for vec in (va, vb)]
                targets = [sum(t * w for t, w in zip(vec, w1, strict=True)) for vec in (va, vb)]
                check(targets[0] != targets[1], "tied drift query")
                queries.append(dict(texts=texts, vectors=[va, vb], target=targets,
                                    group=g, mode="drift_flipped" if is_flipped else "drift_kept",
                                    subtag=tag, order=order, same_bag=is_swap, relation=form))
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
                texts = [render(vec, order, form) for vec in (va, vb)]
                targets = [sum(t * w for t, w in zip(vec, w1, strict=True)) for vec in (va, vb)]
                check(targets[0] != targets[1], "tied static query")
                if i != 3:
                    bag = lambda x: Counter(levels[g][j][int(q > 0)] for j, q in enumerate(x))
                    check(bag(va) == bag(vb), "role swap changed bag")
                queries.append(dict(texts=texts, vectors=[va, vb], target=targets,
                                    group=g, mode="role_swap" if i < 2 else "para_rev",
                                    order=order, same_bag=i != 3, relation=form))
        order_check.append(orders)

    if not drift:
        rng.shuffle(histories)
    ratings = []
    for r in histories:
        w_vec = pref_before[r["group"]] if (drift and r["phase"] == 0) else pref_after[r["group"]]
        ratings.append(sum(a * b for a, b in zip(r["vector"], w_vec, strict=True)))

    if split == "train":
        fb_forms = [rng.choice(TRAIN_FB_FORMS) for _ in ratings]
    else:
        fb_forms = [DEV_FB_FORM for _ in ratings]
    feedback = [[f.format(y=sign * y) for f, y in zip(fb_forms, ratings, strict=True)] for sign in (1, -1)]
    return dict(dim=dim, seed=seed, drift=drift, history=histories, ratings=ratings,
                feedback=feedback, queries=queries, order_check=order_check)


class FastLayerCache:
    """Capture only UNIQUE_LAYERS = (4,5,12,14,18), halting early at layer 18."""

    def __init__(self, reader, texts):
        self.reader = reader
        self.bank = {}
        unique = list(dict.fromkeys(texts))
        device = reader.device
        max_layer = max(O.UNIQUE_LAYERS)
        captured = {}

        class StopEarly(Exception):
            pass

        handles = []
        for idx in O.UNIQUE_LAYERS:
            def make_hook(layer_idx):
                def hook(_mod, _args, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[layer_idx] = h.detach()
                    if layer_idx == max_layer:
                        raise StopEarly()
                return hook
            handles.append(reader.layers[idx].register_forward_hook(make_hook(idx)))

        try:
            with torch.no_grad():
                order = sorted(unique, key=len)
                for batch_texts in B.old.chunks(order, 32):
                    encoded = [reader.tk.encode(t, add_special_tokens=False) for t in batch_texts]
                    ids, mask, pos = reader.pad(encoded)
                    captured.clear()
                    try:
                        reader.model.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
                    except StopEarly:
                        pass
                    for bi, (t, seq) in enumerate(zip(batch_texts, encoded, strict=True)):
                        L = len(seq)
                        self.bank[t] = tuple(captured[idx][bi, :L].to(torch.bfloat16).cpu() for idx in O.UNIQUE_LAYERS)
        finally:
            for h in handles:
                h.remove()

    def pack(self, texts):
        items = [self.bank[t] for t in texts]
        lengths = [x[0].shape[0] for x in items]
        max_len = max(lengths)
        device = self.reader.device
        mask = torch.zeros(len(items), max_len, dtype=torch.bool, device=device)
        for i, L in enumerate(lengths):
            mask[i, :L] = True
        layers = []
        for li in range(len(O.UNIQUE_LAYERS)):
            buf = torch.zeros(len(items), max_len, items[0][li].shape[-1], dtype=torch.bfloat16, device=device)
            for i, x in enumerate(items):
                buf[i, :x[li].shape[0]] = x[li].to(device, non_blocking=True)
            layers.append(buf)
        return tuple(layers), mask

    def train_mean(self, worlds):
        stories = list(dict.fromkeys(r["text"] for w in worlds for r in w["history"]))
        totals = None
        count = 0
        for group in B.old.chunks(stories, 32):
            h, mask = self.pack(group)
            subtotal = torch.stack([(O.unit(x) * mask[..., None]).sum((0, 1), dtype=torch.float64) for x in h])
            totals = subtotal if totals is None else totals + subtotal
            count += int(mask.sum())
        return (totals / count).float(), count


def encode_world_raw(op, cache, world):
    history = [r["text"] for r in world["history"]]
    options = [x for record in world["queries"] for x in record["texts"]]
    x, mx = cache.pack(history + options)
    raw, null = op.raw_key_features(x, mx)
    turns = [t for stream in world["feedback"] for t in stream]
    unique = list(dict.fromkeys(turns))
    pos = {t: i for i, t in enumerate(unique)}
    y, my = cache.pack(unique)
    pooled, value = op.feedback_features(y, my)
    ix = torch.tensor([pos[t] for t in turns], device=raw.device)
    pooled, value = pooled[ix], value[ix]
    t = len(history)
    return dict(
        history_raw=raw[:t],
        questions_raw=raw[t:],
        null=null[:t],
        pooled=pooled.reshape(2, t, *pooled.shape[1:]),
        value=value.reshape(2, t, *value.shape[1:]),
    )


def rollout_damped(op, enc, dtype=torch.bfloat16):
    device = enc["history_raw"].device
    state = op.initial(2, device, dtype)
    keys_hist, etas, deltas = [], [], []
    state_p1 = None
    for t in range(len(enc["history_raw"])):
        raw_t = enc["history_raw"][t].expand(2, -1, -1, -1)
        fresh, key_t, eta_t, _ = op.update_raw(state, raw_t, enc["pooled"][:, t], enc["value"][:, t], return_details=True)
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


def compute_loss(op, cache, world):
    enc = encode_world_raw(op, cache, world)
    ro = rollout_damped(op, enc)
    e = ro["readout"]
    device = e.device
    y = torch.tensor([r["target"] for r in world["queries"]], dtype=torch.float32, device=device)
    target = torch.stack((y, -y)).flatten() / B.RATING_SCALE
    pred = op.predict(e).float()
    values = torch.tensor(world["ratings"], dtype=torch.float32, device=device) / B.RATING_SCALE
    feedback = torch.stack((values, -values))
    errors = (pred.view(-1, 2).diff(dim=1) * target.view(-1, 2).diff(dim=1).sign()).squeeze(-1)
    main = F.mse_loss(pred, target) + 0.25 * F.softplus(-errors).mean()
    main = main + 0.20 * F.mse_loss(op.reconstruct(enc["value"]).float(), feedback)
    main = main + 0.15 * F.mse_loss(op.reconstruct_per_bank(enc["value"]).float(),
                                    feedback[..., None].expand(-1, -1, len(O.BANKS)))
    bank = F.mse_loss(op.predict_per_bank(e).float(), target[:, None].expand(-1, len(O.BANKS)))

    # Key orthogonality on centered keys within each 8-turn block
    kh = ro["keys_hist"]
    if world["drift"]:
        blocks = kh.reshape(2, 8, len(O.BANKS), O.HEADS, O.WIDTH).permute(0, 2, 3, 1, 4).float()
    else:
        groups = torch.tensor([r["group"] for r in world["history"]], device=device)
        blocks = kh[groups.argsort()].reshape(-1, 8, len(O.BANKS), O.HEADS, O.WIDTH).permute(0, 2, 3, 1, 4).float()
    with torch.autocast(device.type, enabled=False):
        dev_eye = blocks @ blocks.transpose(-1, -2) - torch.eye(8, device=device)
        ortho = dev_eye.square().sum((-1, -2)).mean() / 8
    return main, bank, ortho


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
def evaluate_worlds(op, cache, worlds):
    by_bucket = defaultdict(list)
    drift_cos = []
    for world in worlds:
        enc = encode_world_raw(op, cache, world)
        ro = rollout_damped(op, enc)
        readout = ro["readout"]
        pred = op.predict(readout).view(2, -1, 2)
        per_bank = op.predict_per_bank(readout)
        target = torch.tensor([r["target"] for r in world["queries"]], device=pred.device)
        truth = torch.stack((target, -target)) / B.RATING_SCALE
        # Also verify zero state produces exact 0.0
        z_state = op.initial(1, readout.device)
        z_out = op.read_raw(z_state, enc["questions_raw"][:1])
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
            # Use post-rollout centered keys of history turns with final prototypes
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
        main_r2 = float(1 - (pm - y).square().sum() / denom)
        bank_r2 = (1 - (pb - y[:, None]).square().sum(0) / denom).tolist()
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
    out = dict(
        static_all=agg(static_items, ("role_swap", "para_rev")),
        d8=agg(by_bucket["d8"], ("role_swap", "para_rev")),
        d32=agg(by_bucket["d32"], ("role_swap", "para_rev")),
    )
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
    bounded = float(max_read.max()) <= 1520 and max_state <= 1520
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
        passed=finite and bounded and zero == 0 and bytes_per_state == O.STATE_BYTES and final_count == O.COUNT_CAP,
    )


def main():
    t0 = time.perf_counter()
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()

    # 120 training worlds: 78 d=8 static + 18 d=8 drift + 24 d=32 static
    train = (
        [writer_world_v3("train", 8, SEED + 1000 + i, drift=False) for i in range(78)]
        + [writer_world_v3("train", 8, SEED + 1500 + i, drift=True) for i in range(18)]
        + [writer_world_v3("train", 32, SEED + 1800 + i, drift=False) for i in range(24)]
    )
    # 24 dev_ood worlds: 12 d=8 static + 4 d=32 static + 8 d=8 drift
    dev = (
        [writer_world_v3("dev_ood", 8, SEED + 2000 + i, drift=False) for i in range(12)]
        + [writer_world_v3("dev_ood", 32, SEED + 2500 + i, drift=False) for i in range(4)]
        + [writer_world_v3("dev_ood", 8, SEED + 2800 + i, drift=True) for i in range(8)]
    )

    # Zero-leakage check against train, dev, and sealed 65b exam
    canon = B.E.canonical
    def surfaces(worlds):
        return {canon(x) for w in worlds for x in
                [q["text"] for q in w["history"]] + [x for q in w["queries"] for x in q["texts"]]}
    train_s, dev_s = surfaces(train), surfaces(dev)
    exam = json.loads((SOURCE / B.PUBLIC).read_text(encoding="utf-8"))
    sealed = {canon(x) for r in exam["cases"] for x in (r["q"], *r["configs"])}
    sealed.update(canon(x) for w in exam["worlds"].values() for x, _ in w)
    words = B.lexical_terms()
    check(words["train"].isdisjoint(words["dev_ood"]) and (train_s | dev_s).isdisjoint(sealed)
          and train_s.isdisjoint(dev_s), "surface/vocab leakage")
    train_rel = {r["relation"] for w in train for r in w["queries"]}
    dev_rel = {r["relation"] for w in dev for r in w["queries"]}
    check(train_rel.isdisjoint(dev_rel), "relation template overlap")
    check(all(len(v) == len(set(map(tuple, v))) for w in train + dev for v in w["order_check"]), "order collision")

    reader = B.Reader()
    reader.memory_layers = O.UNIQUE_LAYERS
    all_texts = [
        x for w in train + dev
        for x in ([r["text"] for r in w["history"]]
                  + [t for q in w["queries"] for t in q["texts"]]
                  + [t for fl in w["feedback"] for t in fl])
    ]
    t_cap = time.perf_counter()
    cache = FastLayerCache(reader, all_texts)
    cap_sec = time.perf_counter() - t_cap
    print(f"Captured {len(cache.bank)} unique texts across {O.UNIQUE_LAYERS} in {cap_sec:.1f}s", flush=True)

    mu, tokens = cache.train_mean(train)
    torch.manual_seed(SEED + 3000)
    op = O.ExperienceOperator65c(mu.cpu()).to(reader.device)
    mu_sha = hashlib.sha256(op.train_mean.detach().cpu().numpy().tobytes()).hexdigest()

    steps = 480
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
    optimizer = torch.optim.AdamW([
        {"params": gate_w, "lr": 3.0e-3, "weight_decay": 0.12},
        {"params": dist_p, "lr": 5.0e-3, "weight_decay": 0.0},
        {"params": fb_w, "lr": 6.0e-4, "weight_decay": 0.10},
        {"params": other_p, "lr": 6.0e-4, "weight_decay": 0.01},
    ])
    rng = random.Random(SEED + 77)
    seq = list(range(len(train)))
    curve, dev_checkpoints = [], []
    best_score, best_state, best_step = -1.0, None, 0

    t_tr = time.perf_counter()
    for step in range(steps):
        if step % len(seq) == 0:
            rng.shuffle(seq)
        sc = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / max(1, steps - 1)))
        optimizer.param_groups[0]["lr"] = 3.0e-3 * sc
        optimizer.param_groups[1]["lr"] = 5.0e-3 * sc
        optimizer.param_groups[2]["lr"] = 6.0e-4 * sc
        optimizer.param_groups[3]["lr"] = 6.0e-4 * sc
        lr = optimizer.param_groups[3]["lr"]
        i = seq[step % len(seq)]
        op.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            main_l, bank_l, ortho_l = compute_loss(op, cache, train[i])
        (main_l + 0.40 * bank_l + 0.003 * ortho_l).backward()
        gnorm = B.gradient_step(op, optimizer)
        if (step + 1) % 60 == 0:
            curve.append(dict(step=step + 1, main=float(main_l.detach()), bank=float(bank_l.detach()),
                              ortho=float(ortho_l.detach()), grad_norm=gnorm, lr=lr))
        if (step + 1) in (180, 300, 360, 480):
            op.eval()
            ev = evaluate_worlds(op, cache, dev)
            rs = ev["static_all"]["modes"]["role_swap"]["accuracy"]
            pr = ev["static_all"]["modes"]["para_rev"]["accuracy"]
            r2 = ev["static_all"]["health"]["main_novel_R2"]
            dfl = ev["drift"]["modes"]["drift_flipped"]["accuracy"]
            dkp = ev["drift"]["modes"]["drift_kept"]["accuracy"]
            score = 0.5 * (rs + pr) + 0.2 * max(-0.5, r2)
            print(f"Step {step+1}/{steps} | dev role_swap={rs:.3f} (d8={ev['d8']['modes']['role_swap']['accuracy']:.3f}, d32={ev['d32']['modes']['role_swap']['accuracy']:.3f}) "
                  f"| para_rev={pr:.3f} (d8={ev['d8']['modes']['para_rev']['accuracy']:.3f}, d32={ev['d32']['modes']['para_rev']['accuracy']:.3f}) "
                  f"| R2={r2:+.3f} | drift={dfl:.3f}/{dkp:.3f}", flush=True)
            dev_checkpoints.append(dict(step=step + 1, role_swap=rs, para_rev=pr, main_r2=r2,
                                        d8_swap=ev["d8"]["modes"]["role_swap"]["accuracy"],
                                        d32_swap=ev["d32"]["modes"]["role_swap"]["accuracy"],
                                        d8_rev=ev["d8"]["modes"]["para_rev"]["accuracy"],
                                        d32_rev=ev["d32"]["modes"]["para_rev"]["accuracy"],
                                        drift_flipped=dfl, drift_kept=dkp))
            if score > best_score:
                best_score = score
                best_step = step + 1
                best_state = {k: v.detach().cpu().clone() for k, v in op.state_dict().items()}
    tr_sec = time.perf_counter() - t_tr

    op.load_state_dict({k: v.to(reader.device) for k, v in best_state.items()}, strict=True)
    op.eval().requires_grad_(False)
    check(hashlib.sha256(op.train_mean.detach().cpu().numpy().tobytes()).hexdigest() == mu_sha, "train_mean drift")

    fit_sample = evaluate_worlds(op, cache, train[:20] + train[78:86] + train[96:104])
    dev_final = evaluate_worlds(op, cache, dev)
    stable = stability_audit(op, cache, train[0])

    # Evaluate unseen feedback phrasings (DEV_FB, SEALED_63_FB, EN_FB)
    fb_eval = {}
    ys = [-8, -6, -4, -2, 0, 2, 4, 6, 8]
    y_t = torch.tensor(ys, dtype=torch.float32) / B.RATING_SCALE
    for fname, form in (
        ("DEV_FB", DEV_FB_FORM),
        ("SEALED_63_FB", "最终满意度评分是{y:+d}分。"),
        ("EN_FB", "Overall user evaluation score: {y:+d}."),
    ):
        ftexts = [form.format(y=y) for y in ys]
        fcache = FastLayerCache(reader, ftexts)
        with torch.no_grad():
            fh, fm = fcache.pack(ftexts)
            _, fv = op.feedback_features(fh, fm)
            fp = op.reconstruct(fv).float().cpu()
        fb_eval[fname] = float(1.0 - (fp - y_t).square().sum() / (y_t - y_t.mean()).square().sum())

    # Verify safetensors save + reload exactness
    RUN.mkdir(parents=True, exist_ok=True)
    ckpt_path = RUN / "operator_best.safetensors"
    save_file({k: v.contiguous() for k, v in best_state.items()}, ckpt_path)
    from safetensors.torch import load_file
    reloaded = load_file(str(ckpt_path))
    op_check = O.ExperienceOperator65c(mu.cpu()).to(reader.device)
    op_check.load_state_dict({k: v.to(reader.device) for k, v in reloaded.items()}, strict=True)
    op_check.eval()
    with torch.no_grad():
        ro_a = rollout_damped(op, encode_world_raw(op, cache, dev[0]))["readout"]
        ro_b = rollout_damped(op_check, encode_world_raw(op_check, cache, dev[0]))["readout"]
        reload_max_abs = float((ro_a - ro_b).abs().max())
    check(reload_max_abs == 0.0, f"safetensors reload mismatch {reload_max_abs}")

    # Check base model integrity & memory
    torch.cuda.synchronize()
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    base_after = reader.verify()
    check(base_after == reader.base_before == B.BASE, "base changed")
    check(peak_gib <= 11.5, f"peak VRAM {peak_gib:.3f} GiB")

    # Gate checks
    sa = dev_final["static_all"]
    d8m = dev_final["d8"]["modes"]
    d32m = dev_final["d32"]["modes"]
    gates = dict(
        dev_role_swap_all=sa["modes"]["role_swap"]["accuracy"] >= 0.75,
        dev_role_swap_d8=d8m["role_swap"]["accuracy"] >= 0.75,
        dev_role_swap_d32=d32m["role_swap"]["accuracy"] >= 0.70,
        dev_para_rev_all=sa["modes"]["para_rev"]["accuracy"] >= 0.75,
        dev_para_rev_d8=d8m["para_rev"]["accuracy"] >= 0.75,
        dev_para_rev_d32=d32m["para_rev"]["accuracy"] >= 0.70,
        dev_main_r2=sa["health"]["main_novel_R2"] >= 0.20,
        stability=stable["passed"],
    )
    step1b_pass = all(gates.values())
    elapsed = time.perf_counter() - t0
    summary = dict(
        experiment="4B-65c-gate-v3",
        operator_arch="NeuralBarrierSymmetricBilinear_L0245_G14_FB12141618_L2Proto4",
        decision="GO" if step1b_pass else "NO-GO",
        step1b_pass=step1b_pass,
        best_step=best_step,
        key_gate_params=int(op.barrier.weight.numel() + op.barrier.bias.numel() + op.salience.weight.numel() + op.salience.bias.numel() + sum(b.dist_logit.numel() for b in op.banks)),
        total_params=int(sum(p.numel() for p in op.parameters())),
        reload_max_abs=reload_max_abs,
        fb_ood_r2=fb_eval,
        elapsed_seconds=elapsed,
        capture_seconds=cap_sec,
        train_seconds=tr_sec,
        peak_alloc_gib=peak_gib,
        oom=0,
        colab_cu=0,
        pid=os.getpid(),
        base_sha=base_after,
        state_shape=list(O.STATE_SHAPE),
        state_bytes=O.STATE_BYTES,
        train_counts=dict(d8_static=78, d8_drift=18, d32_static=24, total=120),
        dev_counts=dict(d8_static=12, d32_static=4, d8_drift=8, total=24),
        train_mean_tokens=tokens,
        train_mean_sha256=mu_sha,
        leakage=dict(violations=0, train_surfaces=len(train_s), dev_surfaces=len(dev_s),
                     sealed_surfaces=len(sealed), train_rel=sorted(train_rel), dev_rel=sorted(dev_rel)),
        gates=gates,
        dev_checkpoints=dev_checkpoints,
        fit_sample=fit_sample,
        dev_ood=dev_final,
        stability=stable,
        curve=curve,
    )
    save_json(RUN / "gate_v3_summary.json", summary)
    print(
        f"65C_GATE_V3_RESULT {summary['decision']} best_step={best_step} "
        f"swap={sa['modes']['role_swap']['accuracy']:.3f} (d8={d8m['role_swap']['accuracy']:.3f}, d32={d32m['role_swap']['accuracy']:.3f}) "
        f"rev={sa['modes']['para_rev']['accuracy']:.3f} (d8={d8m['para_rev']['accuracy']:.3f}, d32={d32m['para_rev']['accuracy']:.3f}) "
        f"R2={sa['health']['main_novel_R2']:+.3f} "
        f"drift={dev_final['drift']['modes']['drift_flipped']['accuracy']:.3f}/{dev_final['drift']['modes']['drift_kept']['accuracy']:.3f} "
        f"fb={{DEV:{fb_eval['DEV_FB']:.3f},S63:{fb_eval['SEALED_63_FB']:.3f},EN:{fb_eval['EN_FB']:.3f}}} "
        f"mu_cos={dev_final['drift']['ema_mu7_vs_mu15_cos']['mean']:.4f} "
        f"gram={dev_final['d32']['geometry']['intragroup_abs_gram_overall']:.3f} "
        f"stable={stable['passed']} elapsed={elapsed:.1f}s peak={peak_gib:.3f}GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
