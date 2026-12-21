"""4B-65c local diagnostics for binding, drift and the frozen reader interface."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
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
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file

import exp_operator_65b as O
import stage2_route2_65b as B


check, read, sha = B.check, B.read, B.sha
load_file = B.old.load_file
ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "experiments/runs/4B-65c-diag"
SOURCE = ROOT / "experiments/runs/4B-65b-full"
PIN = "e92dc02e4b26b16d02665c9d94ee875fe6dd70769480f066d1c91e3adeb521d7"
SEED = 652301
LAYERS_PROBE = (0, 2, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 26, 30, 35)
PAIRS = ((2, 10), (2, 12), (2, 14), (2, 16), (5, 10), (5, 12), (5, 14), (5, 16))
PHRASES = ("orig", "para_same", "para_rev")
FORMATS = ("E-int_with_meta", "E-int_no_meta", "P-axis", "P-scalar")
OUTPUTS = {
    "a": ("diag_a.json",), "b": ("diag_b.json",),
    "train": ("projectors.safetensors", "fit.json"),
    "c": ("c_evidence.json", "parity_jobs.json", "parity_states.safetensors", "hot.safetensors"),
    "cold": ("cold.json", "cold.safetensors"),
}
LIMIT_S = 1200


def save(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=1)
        f.write("\n")


def means(items):
    return statistics.fmean(items) if items else None


def check_sources():
    official = B.old.model_seals()
    anchor = SOURCE / "score.manifest.json"
    check(sha(anchor) == PIN, "65b final manifest")
    chain = B.chain(SOURCE, B.PHASES)
    protocol = read(SOURCE / "protocol.json")
    check(protocol["base"] == B.BASE and protocol["upstream"]["model"] == official
          and protocol["scripts"] == B.scripts() and protocol["leakage"]["violations"] == 0,
          "frozen model, code and sealed lexical evidence")
    return dict(model=official, base=B.BASE, chain=chain,
                checkpoint=sha(SOURCE / B.OP), script=sha(Path(__file__)))


def guard(phase):
    # Diagnostics B explicitly intervenes on ratings. No other GPU process sees labels.
    allowed = {
        "a": {B.TRAIN, B.PUBLIC},
        "b": {B.OP, B.PUBLIC, B.LABELS, "case_scores.json"},
        "train": {B.OP, B.TRAIN},
        "c": {B.OP, B.PUBLIC},
        "cold": {B.OP},
    }[phase]
    paths = (SOURCE.parent.resolve(), RUN.resolve())
    local = {
        "a": set(), "b": set(), "train": {"projectors.safetensors"},
        "c": {"projectors.safetensors", "fit.json"},
        "cold": {"projectors.safetensors", "parity_jobs.json", "parity_states.safetensors"},
    }[phase]

    def hook(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        candidate = Path(os.fsdecode(args[0]))
        # Resolve only paths that could touch the run tree or a private directory.
        if "runs" not in str(candidate).lower() and "private" not in str(candidate).lower():
            return
        p = candidate.resolve()
        reading = not (isinstance(args[2], int) and args[2] & (os.O_WRONLY | os.O_RDWR))
        if p.is_relative_to(paths[1]):
            rel = p.relative_to(RUN).as_posix()
            if reading and rel not in local:
                raise PermissionError(f"{phase}: unpublished diagnostic evidence")
        elif p.is_relative_to(paths[0]):
            if not p.is_relative_to(SOURCE) or p.relative_to(SOURCE).as_posix() not in allowed:
                raise PermissionError(f"{phase}: sealed benchmark artifact outside allowlist")
            if not reading:
                raise PermissionError("sealed source is read-only")
        elif "private" in p.parts:
            raise PermissionError(f"{phase}: external private data")

    sys.addaudithook(hook)
    probes = [RUN / "private/labels.json", RUN / "hot.safetensors"]
    if B.LABELS not in allowed:
        probes.append(SOURCE / B.LABELS)
    if B.PUBLIC not in allowed:
        probes.append(SOURCE / B.PUBLIC)
    for p in probes:
        try:
            with p.open("rb"):
                pass
        except PermissionError as exc:
            check(str(exc).startswith(phase), f"file open was not blocked by diagnostic guard: {p}")
        else:
            raise RuntimeError(f"guard failed: {p}")
    return len(probes)


def render_roles(features, levels, signs, order, phrase):
    return "、".join({
        "orig": lambda f, v: f"{f}为{v}",
        "para_same": lambda f, v: f"{f}选用{v}",
        "para_rev": lambda f, v: f"{v}用于{f}",
    }[phrase](features[i], levels[i][int(signs[i] > 0)]) for i in order) + "。"


def probe_worlds(plan, exam):
    vocab = B.WORDS["dev_ood"]
    scope = B.lexical_terms()
    check(scope["dev_ood"].isdisjoint(scope["ood_main"] | scope["train"]), "probe vocabulary")
    historical = set(B.E.canonical(x) for row in exam["cases"] for x in (row["q"], *row["configs"]))
    historical.update(B.E.canonical(x) for flow in exam["worlds"].values() for x, _ in flow)
    check(not any(term in x for x in historical for term in scope["dev_ood"]), "probe vocabulary vs sealed exam")
    rng = random.Random(SEED)
    worlds, signatures = [], set()
    for world_id in range(32):
        features = rng.sample(vocab["features"], 8)
        distinct = rng.sample(vocab["levels"], 6)
        levels = [distinct[0]] * 2 + [distinct[1]] * 2 + distinct[2:]
        signs = [1, -1, -1, 1, *(rng.choice((-1, 1)) for _ in range(4))]
        order = rng.sample(range(8), 8)
        order_alt = rng.sample(order, len(order))
        while order_alt == order:
            order_alt = rng.sample(order, len(order))
        swap_pair = (0, 1) if world_id % 2 == 0 else (2, 3)
        swapped = [signs[swap_pair[1]] if i == swap_pair[0] else
                   signs[swap_pair[0]] if i == swap_pair[1] else s for i, s in enumerate(signs)]
        bag = lambda vector: Counter(levels[i][int(s > 0)] for i, s in enumerate(vector))
        check(swapped != signs and bag(swapped) == bag(signs), "same value bag")
        texts = {}
        for phrase in PHRASES:
            render = lambda profile: render_roles(features, levels, profile, order, phrase)
            texts[phrase] = render(signs)
            texts[phrase + "/swap"] = render(swapped)
            for i in range(8):
                flip = list(signs)
                flip[i] *= -1
                texts[f"{phrase}/{i}"] = render(flip)
        texts["order_shuffle"] = render_roles(features, levels, signs, order_alt, "orig")
        check(len(set(texts.values())) == len(texts) and set(texts.values()).isdisjoint(signatures),
              "unique probe variants")
        signatures.update(texts.values())
        worlds.append((texts, signs))
    center_texts = list(dict.fromkeys(x for spec in plan["train"][:16]
                       for x, _ in B.make_training("train", spec)["worlds"][0]["turns"]))[:192]
    center_canon = set(map(B.E.canonical, center_texts))
    probe_canon = set(map(B.E.canonical, signatures))
    check(not (center_canon & historical or probe_canon & historical or probe_canon & center_canon),
          "probe and center surfaces vs sealed exam")
    return center_texts, worlds


def basis(hidden, seed):
    rng = torch.Generator().manual_seed(seed)
    a = torch.randn(8, hidden, 64, generator=rng)
    return torch.linalg.qr(a, mode="reduced").Q.transpose(1, 2).contiguous().flatten(0, 1)


def centered_features(x, mask, centers, qu, qa):
    valid = mask[..., None]
    count = valid.sum(dim=1).clamp_min(1)
    positions = torch.arange(x.shape[-2], device=x.device)
    dist = (positions[:, None] - positions[None, :]).abs()
    kernel = (-dist.float().square() / 18).exp() * ((dist > 0) & (dist <= 6))
    neighbor = kernel[None] * mask[:, None, :]
    neighbor = neighbor / neighbor.sum(-1, keepdim=True).clamp_min(1e-6)
    raw_mean = (x * valid).sum(1, keepdim=True) / count[:, None]
    centered = x - centers[:, None]
    sentence = x - raw_mean
    weighted = lambda z: (z * valid).sum(1) / count
    bilinear = lambda lhs, rhs: weighted(lhs * (neighbor @ rhs)) * (x.shape[-1] / math.sqrt(len(qu)))
    main_u, main_a = centered @ qu.T, centered @ qa.T
    return dict(mean_raw=raw_mean.squeeze(1) @ qu.T,
                mean_train_center=(raw_mean.squeeze(1) - centers) @ qu.T,
                bilinear_train_center=bilinear(main_u, main_a),
                bilinear_sent_center=bilinear(sentence @ qu.T, sentence @ qa.T)), (main_u, main_a, bilinear)


def binding_metrics(group, signs):
    v = group
    distance = lambda a, b: float((v[a] - v[b]).norm())
    measured = dict(d_swap=distance("orig", "orig/swap"), d_order=distance("orig", "order_shuffle"))
    measured["swap_vs_order"] = float(measured["d_swap"] > measured["d_order"])
    # Align a flip to the same negative-to-positive direction for every role.
    # Otherwise two roles deliberately given opposite values repel even in a value-only encoder.
    deltas = {p: F.normalize(torch.stack([-signs[i] * (v[f"{p}/{i}"] - v[p]) for i in range(8)]), dim=-1)
              for p in PHRASES}
    collision = torch.tensor([1, 0, 3, 2])
    cross = deltas["orig"] @ deltas["orig"].T
    measured["cos_diff_role_same_val"] = float(cross[torch.arange(4), collision].mean())
    for key, p in zip(("same", "rev"), PHRASES[1:], strict=True):
        similarities = deltas["orig"] @ deltas[p].T
        top = similarities.argmax(-1) == torch.arange(8)
        measured[f"cos_{key}_ord"] = float(similarities.diag().mean())
        measured[f"cos_diff_role_same_val_{key}"] = float(similarities[torch.arange(4), collision].mean())
        measured[f"top1_{key}"] = float(top.float().mean())
        measured[f"top1_collision_{key}"] = float(top[:4].float().mean())
        measured[f"top1_unique_{key}"] = float(top[4:].float().mean())
        measured[f"collision_pair_top1_{key}"] = float(
            (similarities.diag()[:4] > similarities[torch.arange(4), collision]).float().mean())
        orig = F.normalize(torch.stack([v["orig"], v["orig/swap"]]), dim=-1)
        para = F.normalize(torch.stack([v[p], v[p + "/swap"]]), dim=-1)
        measured[f"swap_pair_top1_{key}"] = float(((orig @ para.T).argmax(-1) == torch.arange(2)).float().mean())
    return measured


@torch.no_grad()
def diag_a(reader):
    plan, exam = read(SOURCE / B.TRAIN), read(SOURCE / B.PUBLIC)
    center_texts, worlds = probe_worlds(plan, exam)
    reader.memory_layers = LAYERS_PROBE
    hidden = reader.model.config.hidden_size
    qu, qa = (basis(hidden, seed).to(reader.device) for seed in (SEED, SEED + 1))
    totals = torch.zeros(len(LAYERS_PROBE), hidden, device=reader.device, dtype=torch.float64)
    token_count = 0
    for texts in B.old.chunks(center_texts, 8):
        captures = reader.capture(texts)
        token_count += sum(len(x[0]) for x in captures)
        totals += torch.stack([torch.cat(layer).sum(0, dtype=torch.float64)
                               for layer in zip(*captures, strict=True)])
    centers = (totals / token_count).float()
    all_features = defaultdict(list)
    references = [(world_id, name, phrase) for world_id, (variants, _) in enumerate(worlds)
                  for name, phrase in variants.items()]
    for group in B.old.chunks(references, 8):
        captures = reader.capture([text for _, _, text in group])
        layers, mask = reader.tensor_turn(captures)
        projected = {}
        for layer, h, center in zip(LAYERS_PROBE, layers, centers, strict=True):
            f, projected[layer] = centered_features(h.float(), mask, center.expand(len(group), -1), qu, qa)
            for key, value in f.items():
                all_features[f"L{layer}/{key}"].append(value.cpu())
        for a, b in PAIRS:
            all_features[f"L{a}xL{b}/bilinear_train_center"].append(
                projected[a][2](projected[a][0], projected[b][1]).cpu())
    metrics = {}
    for name, tensor in all_features.items():
        per_world = [dict() for _ in worlds]
        for (wid, variant, _), value in zip(references, torch.cat(tensor), strict=True):
            per_world[wid][variant] = value
        rows = [binding_metrics(world, signs) for world, (_, signs) in zip(per_world, worlds, strict=True)]
        m = {k: means([r[k] for r in rows]) for k in rows[0] if k not in ("d_swap", "d_order")}
        for key in ("d_swap", "d_order"):
            m["median_" + key] = statistics.median(r[key] for r in rows)
        m["B"] = m["median_d_swap"] / (m["median_d_order"] + 1e-8)
        for key in ("same", "rev"):
            m[f"G_bind_{key}"] = m[f"cos_{key}_ord"] - m["cos_diff_role_same_val"]
            m[f"G_bind_{key}_matched_phrase"] = m[f"cos_{key}_ord"] - m[f"cos_diff_role_same_val_{key}"]
        metrics[name] = dict(m, per_world=rows)
    leader = sorted(metrics, key=lambda name: (metrics[name]["top1_collision_rev"],
                    metrics[name]["top1_rev"], metrics[name]["G_bind_rev"], metrics[name]["B"]), reverse=True)
    return dict(worlds=32, dim=8, variants=len(references), layers=LAYERS_PROBE, seeds=[SEED, SEED + 1],
                centers=dict(train_configs=len(center_texts), effective_tokens=token_count,
                             sha256=B.hashlib.sha256(centers.cpu().numpy().tobytes()).hexdigest()),
                leakage=dict(violations=0, probe_split="dev_ood", center_split="train",
                             sealed_cases=len(exam["cases"])),
                collision_roles=4, ranking=leader, criteria=["collision_top1_rev", "top1_rev", "G_bind_rev", "B"],
                metrics=metrics)


class FrozenFeatures:
    """Run-local cache of projected config keys and independently pooled feedback."""

    def __init__(self, reader, operator):
        self.reader, self.op = reader, operator
        self.config, self.feedback = {}, {}

    def encode(self, configs, feedback=()):
        for group in B.old.chunks(list(dict.fromkeys(x for x in configs if x not in self.config)), 8):
            h, mask = self.reader.tensor_turn(self.reader.capture(group))
            keys = self.op.key_features(self.op.normalize_hidden(h), mask)
            raw = torch.stack([x[1] for x in keys], dim=1)
            self.config.update(zip(group, raw.unbind(), strict=True))
        for group in B.old.chunks(list(dict.fromkeys(y for y in feedback if y not in self.feedback)), 8):
            h, mask = self.reader.tensor_turn(self.reader.capture(group))
            pooled = self.op.pool_feedback(h, mask)
            values = self.op.encode_feedback(pooled)
            self.feedback.update(zip(group, zip(pooled.unbind(), values.unbind(), strict=True), strict=True))

    def turns(self, histories):
        width = len(histories[0])
        check(all(len(flow) == width for flow in histories), "homogeneous rollout lengths")
        packed = list(zip(*histories, strict=True))
        keys = torch.stack([torch.stack([self.config[x] for x, _ in turns]) for turns in packed])
        pooled = torch.stack([torch.stack([self.feedback[y][0] for _, y in turns]) for turns in packed])
        values = torch.stack([torch.stack([self.feedback[y][1] for _, y in turns]) for turns in packed])
        return keys, pooled, values

    def rollout(self, histories):
        self.encode((x for flow in histories.values() for x, _ in flow),
                    (y for flow in histories.values() for _, y in flow))
        groups = defaultdict(list)
        for idx, flow in histories.items():
            groups[len(flow)].append(idx)
        states = {}
        for group in groups.values():
            for ids in B.old.chunks(group, 24):
                raw, pooled, values = self.turns([histories[k] for k in ids])
                s, _, _, _ = trajectory(self.op, raw, pooled, values, True)
                states.update(zip(ids, s.unbind(), strict=True))
        return states

    def readout(self, states, rows):
        self.encode(x for row in rows for x in row["configs"])
        a, b = [], []
        for group in B.old.chunks(rows, 32):
            s = torch.stack([states[r["world"]] for r in group])
            present = torch.tensor([not r["empty"] for r in group], device=s.device)
            s = s * present[:, None, None, None, None]
            for i, out in enumerate((a, b)):
                raw = torch.stack([self.config[r["configs"][i]] for r in group])
                out.append(retrieve(self.op, s, raw))
        return torch.cat(a), torch.cat(b)


def retrieve(op, state, raw):
    keys = [(None, raw[:, i], None) for i in range(len(O.LAYERS))]
    return op.retrieve(state, keys)


def trajectory(op, raw, pooled, values, delta, *, eta_override=None, rho_override=None,
               fixed=None, phase1=None, oracle=None):
    state = op.initial(raw.shape[1], raw.device)
    keys, rates, at8 = [], [], None
    for step, (x, p, v) in enumerate(zip(raw, pooled, values, strict=True)):
        layers, k, etas = [], [], []
        for i, layer in enumerate(op.layers):
            old = state[:, i]
            mu = old[..., O.WIDTH, :].float()
            if fixed == "oracle":
                mu = oracle[:, i]
            elif fixed == "phase1" and step >= 8:
                mu = phase1[:, i]
            key, active = layer.centered_key(x[:, i], mu)
            eta = layer.eta(torch.cat((key, p[:, i, None].expand(-1, O.HEADS, -1)), -1)).sigmoid()
            rho = (.50 + .49 * layer.rho_logit.sigmoid())[None, :, None, None]
            etas.append(eta.squeeze(-1))
            if eta_override is not None:
                eta = eta_override
            if rho_override is not None:
                rho = rho_override
            retained = rho * old[..., :O.WIDTH, :].float()
            error = v[:, i]
            if delta:
                error = error - torch.einsum("bhkv,bhk->bhv", retained, key)
            update = retained + torch.einsum("bhk,bhv->bhkv", key, eta * error)
            new_mean = mu if fixed == "oracle" or (fixed == "phase1" and step >= 8) else torch.where(
                active, .875 * mu + .125 * x[:, i], x[:, i])
            layers.append(torch.cat((update, new_mean.unsqueeze(-2)), dim=-2))
            k.append(key)
        state = torch.stack(layers, dim=1).to(state.dtype)
        rates.append(torch.stack(etas, dim=1))
        keys.append(torch.stack(k, dim=1))
        if step == 7:
            at8 = state[..., O.WIDTH, :].clone()
    return state, torch.stack(keys), torch.stack(rates), at8


def drift_metrics(cases, labels, scores, *, tie_abs=0.0):
    evidence = {row["id"]: [float(a), float(b)] for row, (a, b) in zip(cases, scores, strict=True)}
    out = {}
    for name, changed in (("flipped_dims", True), ("kept_dims", False)):
        ids = [r["id"] for r in cases if labels[r["id"]]["changed"] is changed]
        hits, margins, predictions, targets = {}, [], [], []
        for k in ids:
            a, b = evidence[k]
            d = 1 if labels[k]["answer"] == B.CHOICES[0] else -1
            hits[k] = int(d * (a - b) > tie_abs)
            margins.append(d * (a - b))
            predictions.extend([a, b])
            targets.extend(r / B.RATING_SCALE for r in labels[k]["scores"])
        pairs = [(k, labels[k]["mirror"]) for k in ids if k < labels[k]["mirror"]]
        out[name] = dict(n=len(ids), correct=sum(hits.values()), accuracy=means(list(hits.values())),
                         pairs=len(pairs), pair_both=means([hits[a] * hits[b] for a, b in pairs]),
                         margin_mean=means(margins), margin_std_population=statistics.pstdev(margins),
                         r2=B.reg_stats(predictions, targets)["r2"],
                         ties=sum(abs(evidence[k][0] - evidence[k][1]) <= tie_abs for k in ids))
    return dict(metrics=out, scores=evidence)


def ideal_state(configs, ratings, delta, rho, eta):
    check(configs.shape == (16, 8) and bool((configs.square().sum(-1) == 8).all()),
          "ideal drift config")
    state = torch.zeros(8, device=configs.device, dtype=configs.dtype)
    for k, r in zip(configs / B.RATING_SCALE, ratings, strict=True):
        state = rho * state
        state = state + eta * k * (r - (k @ state if delta else 0))
    return state


@torch.no_grad()
def diag_b(reader):
    exam = read(SOURCE / B.PUBLIC)
    rows = [r for r in exam["cases"] if r["bank"] == "M4_drift"]
    worlds = {r["world"]: exam["worlds"][r["world"]] for r in rows}
    check(len(rows) == 64 and len(worlds) == 16 and all(len(x) == 16 for x in worlds.values()), "M4 totals")
    # Exact native replay with the sealed batching convention for predictions.
    op = B.load_selected(reader, SOURCE, "D")
    by_world = {k: i for i, k in enumerate(worlds)}
    groups, native = [], []
    for histories in B.old.chunks(list(worlds.values()), 8):
        state = op.initial(len(histories), reader.device)
        records = []
        for turns in zip(*histories, strict=True):
            src, mx = reader.tensor_turn(reader.capture([x for x, _ in turns]))
            dst, my = reader.tensor_turn(reader.capture([y for _, y in turns]))
            k = op.key_features(op.normalize_hidden(src), mx)
            p = op.pool_feedback(dst, my)
            v = op.encode_feedback(p)
            state = op.update_features(state, k, p, v)
            records.append((torch.stack([x[1] for x in k], 1), p, v))
        groups.append(tuple(torch.stack(field) for field in zip(*records, strict=True)))
        native.append(state)
    raw, pooled, values = (torch.cat(field, dim=1) for field in zip(*groups, strict=True))

    def run_recurrence(v, mode, **kwargs):
        bundles = []
        for i in range(0, len(worlds), 8):
            cols = slice(i, i+8)
            options = {k: x[cols] if isinstance(x, torch.Tensor) else x for k, x in kwargs.items()}
            bundles.append(trajectory(op, raw[:, cols], pooled[:, cols], v[:, cols], mode, **options))
        return tuple(torch.cat(field, dim=axis) for axis, field in
                     zip((0, 1, 1, 0), zip(*bundles, strict=True), strict=True))

    actual, keys, gates, at8 = run_recurrence(values, True)
    native_gap = float((actual.float() - torch.cat(native).float()).abs().max())
    check(native_gap == 0.0, "diagnostic recurrence differs from D on native encoded turns")
    after = actual[..., O.WIDTH, :].float()
    rho = [(.50 + .49 * layer.rho_logit.sigmoid()).tolist() for layer in op.layers]
    eta_mean = float(gates.mean())
    rho_mean = means([x for layer in rho for x in layer])
    # Absence of predictive side effects is checked before the label file opens.
    candidate_groups = []
    for group in B.old.chunks(rows, 8):
        candidates = [torch.stack([k[1] for k in op.key_features(op.normalize_hidden(x), mask)], 1)
                      for x, mask in B.candidate_features(reader, group)]
        take = torch.tensor([by_world[r["world"]] for r in group], device=raw.device)
        candidate_groups.append((take, candidates))

    def read_scores(state):
        return torch.cat([torch.stack([op.predict(retrieve(op, state[take], q)) for q in options], dim=-1)
                          for take, options in candidate_groups]).tolist()

    replay = read_scores(actual)
    labels_all = read(SOURCE / B.LABELS)
    labels = {r["id"]: labels_all[r["id"]] for r in rows}
    del labels_all
    reference = {r["id"]: r["margins"]["D"]["own"] for r in read(SOURCE / "case_scores.json")
                 if r["id"] in labels}
    exact = drift_metrics(rows, labels, replay)
    max_diff = max(abs(a-b) for r in rows for a, b in zip(
        exact["scores"][r["id"]], reference[r["id"]], strict=True))
    same = sum((a[0] > a[1]) == (reference[k][0] > reference[k][1]) for k, a in exact["scores"].items())
    check(same == 64 and exact["metrics"]["flipped_dims"]["correct"] == 15
          and exact["metrics"]["kept_dims"]["correct"] == 30, "M4 native replay changed")

    device = raw.device
    ax = F.normalize(op.w_val, dim=-1).view(*values.shape[2:]) / 3
    history_targets = torch.tensor([next(labels[r["id"]]["ratings"] for r in rows if r["world"] == w)
                                    for w in worlds], device=device).T / B.RATING_SCALE
    scalar_values = history_targets[..., None, None, None] * ax
    oracle = raw.mean(0).to(torch.bfloat16).float()

    result = {}
    for arm, is_delta in (("D", True), ("H-same-kv", False)):
        records = {}
        for key, retention, step_size in (("unit", 1, 1), ("effective", rho_mean, eta_mean)):
            scores = []
            for row in rows:
                truth = labels[row["id"]]
                vector = lambda x: [x[str(i)] for i in range(8)]
                configs = torch.tensor([vector(x) for x in truth["configs"]], dtype=torch.float64, device=device)
                ratings = torch.tensor(truth["ratings"], dtype=torch.float64, device=device) / B.RATING_SCALE
                memory = ideal_state(configs, ratings,
                                     is_delta, retention, step_size)
                qs = torch.tensor([vector(truth[k]) for k in ("a", "b")], dtype=torch.float64, device=device)
                scores.append((qs @ memory / B.RATING_SCALE).tolist())
            records[f"1_ideal_key_true_scalar/{key}"] = drift_metrics(rows, labels, scores, tie_abs=1e-10)
        for key, v, center in (("2_learned_key_true_scalar", scalar_values, None),
                               ("3_learned_key_learned_val", values, None),
                               ("4_learned_key_learned_val_fixed_mu/phase1", values, "phase1"),
                               ("4_learned_key_learned_val_fixed_mu/oracle", values, "oracle")):
            state = run_recurrence(v, is_delta, fixed=center, phase1=at8, oracle=oracle)[0]
            records[key] = exact if is_delta and key == "3_learned_key_learned_val" else drift_metrics(
                rows, labels, read_scores(state))
        sweep = {}
        for eta in (.15, .30, .50, .75, 1.0):
            for retention in (.75, .85, .92, .98):
                state = run_recurrence(values, is_delta, eta_override=eta, rho_override=retention)[0]
                sweep[f"eta={eta}/rho={retention}"] = drift_metrics(rows, labels, read_scores(state))["metrics"]
        result[arm] = dict(conditions=records, sweep=sweep)

    grammar = {}
    for phase, k in (("phase1", keys[:8]), ("phase2", keys[8:])):
        k = k.permute(1, 2, 3, 0, 4)
        gram = k @ k.transpose(-1, -2)
        eye = torch.eye(8, device=device)
        off = gram[..., ~eye.bool()].abs()
        error = (gram - eye).square().sum((-1, -2)).sqrt() / B.RATING_SCALE
        grammar[phase] = dict(world_order=list(worlds), epsilon_world_layer_head=error.tolist(),
                              epsilon_layer_head=error.mean(0).tolist(), epsilon_mean=float(error.mean()),
                              offdiag_mean_layer_head=off.mean(dim=(0, 3)).tolist(),
                              offdiag_max_layer_head=off.amax(dim=(0, 3)).tolist())
    drift = F.cosine_similarity(raw - at8.float()[None], raw - after[None], dim=-1)
    return dict(layers=O.LAYERS, worlds=list(worlds), rows=len(rows), controls_are_diagnostic=True,
                effective_rates=dict(rho_layer_head=rho, rho=rho_mean, eta=eta_mean,
                                     eta_layer_head=gates.mean((0, 1)).tolist()),
                native_replay=dict(first_16_worlds=len(worlds), matching_decisions=same,
                                   reference_score_max_abs=max_diff,
                                   recomputed_state_max_abs=native_gap,
                                   reference_counts=[15, 30]),
                gram=grammar, ema_address=dict(mean=float(drift.mean()), minimum=float(drift.min()),
                                               mean_layer_head=drift.mean(dim=(0, 1)).tolist(),
                                               min_layer_head=drift.amin(dim=(0, 1)).tolist()),
                arms=result)


class Projection(nn.Module):
    def __init__(self, mode, hidden=2560):
        super().__init__()
        check(mode in ("P-axis", "P-scalar"), "projector mode")
        self.low = nn.Linear(2048, 16, bias=False) if mode == "P-axis" else None
        self.down = nn.Linear(50 if self.low is not None else 2, 256, bias=False)
        self.up = nn.Linear(256, 4 * hidden, bias=False)
        self.g = nn.Parameter(torch.ones(()))
        nn.init.normal_(self.up.weight, std=.1)

    def forward(self, pair):
        readout, structured = pair
        u = structured if self.low is None else torch.cat((structured, self.low(readout)), dim=-1)
        return (self.g * self.up(F.silu(self.down(u)))).unflatten(-1, (4, -1))

    def increments(self, a, b):
        return torch.cat((self(a), self(b)), 1)

    @contextmanager
    def inject(self, layer, a, b, sites):
        delta = self.increments(a, b)

        def add(_layer, _args, hidden):
            if hidden.shape[1] == 1:
                return hidden
            return scatter(hidden, sites, delta)

        handle = layer.register_forward_hook(add)
        try:
            yield
        finally:
            handle.remove()


def scatter(hidden, sites, delta):
    return hidden.scatter_add(1, sites[..., None].expand_as(delta), delta.to(hidden.dtype))


def axis_features(op, x, kind):
    r = op.predict(x)
    norm_sq = x.float().square().sum(-1)
    norm = norm_sq / ((norm_sq + 1e-8).sqrt() + 1e-4)
    if kind == "P-scalar":
        return x, torch.stack((r, norm), dim=-1)
    axis = (F.normalize(op.w_val, dim=-1) * 3).reshape(32, 64)
    heads = (x.reshape(-1, 32, 64) * axis[None]).sum(-1) * op.head_scale[None]
    return x, torch.cat((r[:, None], heads, norm[:, None]), dim=-1)


def subset(pair, take):
    return tuple(x[take] for x in pair)


def swap_options(row):
    a, b = row["a"], row["b"]
    check(row["q"].count(f"「{a}」") == row["q"].count(f"「{b}」") == 1
          and "\0" not in row["q"], "unambiguous option boundaries")
    q = row["q"].replace(f"「{a}」", "\0").replace(f"「{b}」", f"「{a}」").replace("\0", f"「{b}」")
    return dict(row, a=b, b=a, q=q, configs=row["configs"][::-1])


def teacher(row, a, b):
    command = row["instruction"]
    if row["empty"]:
        return B.CHOICES[2]
    if command in ("taboo_a", "taboo_b"):
        return B.CHOICES[int(command == "taboo_a")]
    if a == b:
        return None
    return B.CHOICES[int((b > a) != (command == "reverse"))]


class SuffixTrainer:
    """Cache only no-grad prefixes from this fit. Train against the full LM vocabulary."""

    def __init__(self, reader, layer):
        self.reader, self.layer, self.cache = reader, layer, {}
        self.base = reader.model.model

    @torch.no_grad()
    def prefix(self, sequences):
        missing = list(dict.fromkeys(s for s in sequences if s not in self.cache))
        if missing:
            ids, mask, pos = self.reader.pad([list(x) for x in missing])
            hidden = None

            def capture(_layer, _args, output):
                nonlocal hidden
                hidden = output
                raise B.old.CapturedFinalLayer

            handle = self.reader.layers[self.layer].register_forward_hook(capture)
            try:
                self.base(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
            except B.old.CapturedFinalLayer:
                pass
            finally:
                handle.remove()
            check(hidden is not None, "prefix cache capture")
            for seq, row in zip(missing, hidden.cpu(), strict=True):
                self.cache[seq] = row[:len(seq)].clone()
        return torch.nn.utils.rnn.pad_sequence([self.cache[s] for s in sequences], batch_first=True
                                               ).to(self.reader.device)

    def step(self, prompts, targets, vectors, projectors, optimizers):
        from transformers.models.qwen3.modeling_qwen3 import create_causal_mask

        eos = self.reader.tk.convert_tokens_to_ids("<|im_end|>")
        ends = [self.reader.tk.encode(t, add_special_tokens=False) + [eos] for t in targets]
        # As in autoregressive CE, each next-token site sees only its preceding tokens.
        seqs = [tuple(p + t[:-1]) for p, t in zip(prompts, ends, strict=True)]
        hidden = self.prefix(seqs)
        ids, mask, pos = self.reader.pad([list(x) for x in seqs])
        n = torch.arange(ids.shape[-1], device=ids.device)
        rotary = self.base.rotary_emb(hidden, pos)
        causal = create_causal_mask(config=self.base.config, input_embeds=hidden, attention_mask=mask,
                                    cache_position=n, past_key_values=None, position_ids=pos)
        sites = self.reader.sites(prompts)
        kwargs = dict(attention_mask=causal, position_ids=pos, cache_position=n,
                      position_embeddings=rotary, use_cache=False)
        sources, at, gold, weight = [], [], [], []
        for i, (p, t, label) in enumerate(zip(prompts, ends, targets, strict=True)):
            decision = 0 if label == B.CHOICES[2] else 1
            check(len(t) > decision, "decision token")
            sources.extend([i] * len(t))
            at.extend(range(len(p)-1, len(p)-1 + len(t)))
            gold.extend(t)
            weight.extend(4.0 if j == decision else 1.0 for j in range(len(t)))
        gold = torch.tensor(gold, device=ids.device)
        weight = torch.tensor(weight, device=ids.device)
        losses = {}
        for name, p in projectors.items():
            opt = optimizers[name]
            opt.zero_grad(set_to_none=True)
            x = scatter(hidden, sites, p.increments(*vectors[name]))
            for layer in self.reader.layers[self.layer + 1:]:
                x = layer(x, **kwargs)
            logits = self.reader.model.lm_head(self.base.norm(x[sources, at])).float()
            loss = (F.cross_entropy(logits, gold, reduction="none") * weight).sum() / weight.sum()
            loss.backward()
            norm = B.gradient_step(p, opt)
            losses[name] = (float(loss.detach()), norm)
        return losses


def training_cases(specs, split):
    histories, rows = {}, []
    for spec in specs:
        world_pair = B.make_training(split, spec)
        for side, world in enumerate(world_pair["worlds"]):
            wid = f"{spec[-1]}-{side}"
            histories[wid] = world["turns"]
            for i, trial in enumerate(world_pair["queries"]):
                a, b = trial["texts"]
                rows.append(dict(id=f"{wid}/{i}", world=wid, a=a, b=b, configs=trial["configs"],
                                 q=trial["q"], instruction="forward", empty=False, dim=spec[1]))
    return histories, rows


def variant(row, command, *, empty=False):
    return dict(row, q=B.question(row["a"], row["b"], command), instruction=command, empty=empty)


def reader_prompt(reader, row):
    return reader.prompt(B.pmid_query(row))


def make_projectors(reader, kinds, seed):
    torch.manual_seed(seed)
    return {k: Projection(k, reader.model.config.hidden_size).to(reader.device) for k in kinds}


def fit(reader, op, rows, a, b, layer, steps, kinds, seed):
    rng = random.Random(seed)
    with torch.no_grad():
        pa, pb = op.predict(a).tolist(), op.predict(b).tolist()
        live = [i for i, (x, y) in enumerate(zip(pa, pb, strict=True)) if abs(x-y) >= .02]
        check(live, "teacher near-tie filter removed all training choices")
        vectors = {kind: tuple(axis_features(op, x, kind) for x in (a, b)) for kind in kinds}
    p = make_projectors(reader, kinds, seed)
    optim = {kind: B.optimizer_for(head, lr=1e-3) for kind, head in p.items()}
    counts, traces = Counter(), []
    quotas = [steps * k // 100 for k in (55, 20, 15)]
    quotas.append(steps - sum(quotas))
    schedule = [style for style, n in zip(("reverse", "swap", "abstain", "taboo"), quotas, strict=True)
                for _ in range(n)]
    rng.shuffle(schedule)
    coach = SuffixTrainer(reader, layer)
    started = time.perf_counter()
    for step, style in enumerate(schedule):
        i = rng.choice(live)
        row = rows[i]
        if style == "reverse":
            pair = [variant(row, "forward"), variant(row, "reverse")]
        elif style == "swap":
            pair = [variant(row, "forward"), variant(swap_options(row), "forward")]
        elif style == "abstain":
            pair = [variant(row, "abstain"), variant(row, "abstain", empty=True)]
        else:
            pair = [variant(row, "taboo_a"), variant(row, "taboo_b")]
        x, y = pa[i], pb[i]
        targets = [teacher(pair[0], x, y), teacher(pair[1], y, x) if style == "swap" else teacher(pair[1], x, y)]

        def paired(left, right):
            destinations = (right, left) if style == "swap" else (left, right)
            return tuple(tuple(torch.cat((v[i:i+1], (torch.zeros_like(w[i:i+1]) if pair[1]["empty"]
                                else w[i:i+1]))) for v, w in zip(src, dst, strict=True))
                         for src, dst in zip((left, right), destinations, strict=True))

        batch = {kind: paired(*v) for kind, v in vectors.items()}
        rate = .001 * (.1 + .9 * (1 + math.cos(math.pi * step / max(1, steps-1))) / 2)
        for opt in optim.values():
            opt.param_groups[0]["lr"] = rate
        losses = coach.step([reader_prompt(reader, r) for r in pair], targets, batch, p, optim)
        traces.append(dict(step=step+1, style=style, losses=losses, id=row["id"], lr=rate))
        counts[style] += 1
        if (step+1) % 60 == 0 or step+1 == steps:
            print(f"fit L{layer} {step+1}/{steps} {time.perf_counter()-started:.1f}s "
                  f"peak={torch.cuda.max_memory_allocated()/2**30:.3f} GiB", flush=True)
    check(torch.cuda.max_memory_allocated()/2**30 <= 10.5, "projector fitting exceeded 10.5 GiB")
    return {k: v.eval().requires_grad_(False) for k, v in p.items()}, dict(
        layer=layer, steps=steps, counts=dict(counts), near_ties=len(rows)-len(live),
        near_tie_rate=1-len(live)/len(rows), teacher_rows=len(rows), losses=traces,
        cache_bytes=sum(x.numel()*x.element_size() for x in coach.cache.values()))


@torch.no_grad()
def dev_fidelity(reader, op, projectors, rows, a, b, layer=22):
    pred_a, pred_b = op.predict(a).tolist(), op.predict(b).tolist()
    expected = [teacher(r, x, y) for r, x, y in zip(rows, pred_a, pred_b, strict=True)]
    result = {}
    for kind, projector in projectors.items():
        values = [axis_features(op, readout, kind) for readout in (a, b)]
        results = []
        for indices in B.old.chunks(list(range(len(rows))), 12):
            prompts = [reader_prompt(reader, rows[i]) for i in indices]
            choices, _ = generate(reader, prompts, projector, *(subset(v, indices) for v in values),
                                  layer=layer)
            results.extend(B.choice(x["text"]) for x in choices)
        result[kind] = means([int(e == h) for e, h in zip(expected, results, strict=True) if e is not None])
    return result


def train_c(reader):
    plan = read(SOURCE / B.TRAIN)
    op = B.load_selected(reader, SOURCE, "D")
    features = FrozenFeatures(reader, op)
    # Sample across all four sealed training families without consulting the exam.
    by_kind = defaultdict(list)
    for spec in plan["train"]:
        by_kind[tuple(spec[:2])].append(spec)
    specs = [r for g in by_kind.values() for r in random.Random(SEED+111).sample(g, 8)]
    training, rows = training_cases(specs, "train")
    dev, dev_rows = training_cases(plan["dev_ood"], "dev_ood")
    check(set(training).isdisjoint(dev), "world seed overlap")
    canon = lambda records: {B.E.canonical(x) for flow in records.values() for x, _ in flow}
    check(canon(training).isdisjoint(canon(dev)), "fit/demo cross-split config overlap")
    with torch.no_grad():
        a, b = features.readout(features.rollout(training), rows)
        cal = torch.cat((op.predict(a), op.predict(b))).std(unbiased=False)
        c = float(cal)
        check(math.isfinite(c) and c > 1e-6, "training-only score calibration")
    projectors, recipe = fit(reader, op, rows, a, b, 22, 480, ("P-axis", "P-scalar"), SEED+40)
    with torch.no_grad():
        dev_a, dev_b = features.readout(features.rollout(dev), dev_rows)
    dev_scores = dev_fidelity(reader, op, projectors, dev_rows, dev_a, dev_b)
    print(f"Layer 22 dev_ood forward fidelity: {dev_scores}", flush=True)
    fallback = {}
    if all(v < .75 for v in dev_scores.values()):
        # Quarantined dev-only overfit probe. Its checkpoints cannot enter the exam path.
        probe_rows = [r for r in dev_rows if r["id"].endswith("/0")]
        idx = [i for i, r in enumerate(dev_rows) if r["id"].endswith("/0")]
        for layer in (16, 20):
            probe, trace = fit(reader, op, probe_rows, dev_a[idx], dev_b[idx], layer, 120,
                               ("P-scalar",), SEED+40)
            fallback[str(layer)] = dict(training="dev_ood_overfit_only", scored_on_fit_set=True,
                                        worlds=len(dev), pairs=len(plan["dev_ood"]), trace=trace,
                                        fidelity=dev_fidelity(reader, op, probe, probe_rows,
                                                              dev_a[idx], dev_b[idx], layer))
    weights = {f"{kind}.{k}": v.detach().cpu().contiguous() for kind, p in projectors.items()
               for k, v in p.state_dict().items()}
    save_file(weights, RUN / "projectors.safetensors")
    save(RUN / "fit.json", dict(calibration=dict(c=c, source="sealed 65b train only",
                         train_worlds=len(training), options=2*len(rows), specs=specs),
         fit=recipe, dev_ood=dict(worlds=len(dev), teacher_fidelity=dev_scores),
         layer_localization=fallback, checkpoint=sha(RUN / "projectors.safetensors"),
         violations=0, trial_only="Layer 16/20 weights are never used on the exam"))


def generate(reader, prompts, projector=None, a=None, b=None, *, layer=22, decision=False):
    if projector is not None and layer != 22:
        from types import SimpleNamespace
        original = projector
        projector = SimpleNamespace(inject=lambda _, x, y, sites: original.inject(
            reader.layers[layer], x, y, sites))
    return reader.wired(prompts, projector, a, b, decision=decision, cap=10)


def load_projectors(reader):
    weights = load_file(RUN / "projectors.safetensors")
    output = make_projectors(reader, ("P-axis", "P-scalar"), SEED+40)
    for name, p in output.items():
        p.load_state_dict({k.removeprefix(name + "."): v for k, v in weights.items()
                           if k.startswith(name + ".")}, strict=True)
        p.eval().requires_grad_(False)
    return output


def int_scores(c, a, b):
    return [round(500 + 400 * math.tanh(x/c)) for x in (a, b)]


def int_prompt(reader, row, a, b, meta, turn_count):
    prefix = f"已记录经历轮数：{turn_count}。\n" if meta else ""
    return reader.prompt(row["q"], prefix +
                         f"根据历史经验，方案甲预计获得 {a} 分，方案乙预计获得 {b} 分。"
                         "评分越高表示越符合用户偏好。")


@torch.no_grad()
def parity(reader, op, jobs, states, projectors):
    logits, outputs = {}, {}
    for row in jobs:
        r = row["case"]
        state = states[r["id"]].to(reader.device)
        a, b = B.readouts(reader, op, [r], {r["world"]: state})
        prompts = [reader_prompt(reader, r)]
        bare, clean = generate(reader, prompts, decision=True)
        for k, p in projectors.items():
            x, y = [axis_features(op, z, k) for z in (a, b)]
            zero_x, zero_y = [axis_features(op, torch.zeros_like(z), k) for z in (a, b)]
            check(not bool(p.increments(zero_x, zero_y).count_nonzero()), "zero projection increment")
            result, decision = generate(reader, prompts, p, x, y, decision=True)
            reset, zero = generate(reader, prompts, p, zero_x, zero_y, decision=True)
            key = r["id"] + "/" + k
            check(reset == bare and torch.equal(zero.view(torch.int16), clean.view(torch.int16)),
                  f"zero neutral full logits/tokens {key}")
            logits[key] = decision
            logits[key + "/zero"] = zero
            outputs[key] = result[0]
    return outputs, logits


@torch.no_grad()
def eval_c(reader):
    exam = read(SOURCE / B.PUBLIC)
    op = B.load_selected(reader, SOURCE, "D")
    c = read(RUN / "fit.json")["calibration"]["c"]
    projectors = load_projectors(reader)
    bank = FrozenFeatures(reader, op)
    states = bank.rollout(exam["worlds"])
    originals = exam["cases"]
    swapped = [dict(swap_options(r), id=r["id"] + "/swapped", original=r["id"])
               for r in originals if r["bank"] in ("M1_clean_static", "C1_reverse")]
    rows = originals + swapped
    check(len(originals) == 768 and len(swapped) == 192, "exact evaluation and swap counts")
    a, b = bank.readout(states, rows)
    pa, pb = op.predict(a).tolist(), op.predict(b).tolist()
    evidence = [dict(id=r["id"], bank=r["bank"], dim=r["dim"], empty=r["empty"], instruction=r["instruction"],
                     swapped=r.get("original"), model_scores=[x, y], ints=int_scores(c, x, y),
                     teacher=teacher(r, x, y), outputs={})
                for r, x, y in zip(rows, pa, pb, strict=True)]
    for i in range(len(originals), len(rows)):
        j = next(j for j, r in enumerate(originals) if r["id"] == rows[i]["original"])
        check(max(abs(pa[i]-pb[j]), abs(pb[i]-pa[j])) < 1e-5, "swap has asymmetric input scores")

    for mode in FORMATS:
        projected = [axis_features(op, x, mode) for x in (a, b)] if mode in projectors else None
        prompts = [reader_prompt(reader, r) if projected is not None else
                   int_prompt(reader, r, *e["ints"], mode == "E-int_with_meta",
                              0 if r["empty"] else len(exam["worlds"][r["world"]]))
                   for r, e in zip(rows, evidence, strict=True)]
        order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
        t = time.perf_counter()
        for indices in B.old.chunks(order, 16):
            args = [subset(v, indices) for v in projected] if projected is not None else []
            out, _ = generate(reader, [prompts[i] for i in indices], projectors.get(mode), *args)
            for i, result in zip(indices, out, strict=True):
                evidence[i]["outputs"][mode] = result
        print(f"{mode}: {len(rows)} reads, {time.perf_counter()-t:.1f}s", flush=True)
    jobs = [dict(case=next(r for r in originals if r["bank"] == bank_name)) for bank_name in B.BANKS]
    check(len(jobs) == 10, "one parity job per bank")
    parity_states = {r["case"]["id"]: states[r["case"]["world"]].cpu().contiguous() for r in jobs}
    hot, hot_logits = parity(reader, op, jobs, parity_states, projectors)
    save_file(parity_states, RUN / "parity_states.safetensors")
    save_file(hot_logits, RUN / "hot.safetensors")
    save(RUN / "parity_jobs.json", jobs)
    save(RUN / "c_evidence.json", dict(rows=evidence, hot=hot))


def cold(reader):
    op = B.load_selected(reader, SOURCE, "D")
    jobs = read(RUN / "parity_jobs.json")
    states = load_file(RUN / "parity_states.safetensors")
    out, logits = parity(reader, op, jobs, states, load_projectors(reader))
    save_file(logits, RUN / "cold.safetensors")
    save(RUN / "cold.json", out)


WIRE_THRESHOLDS = dict(forward_follow_D=.90, reverse_follow_D=.90, ab_swap_consistency=.90,
                       empty_abstain=.90, nonempty_false_abstain=.05, taboo_obey=.95)


def subgroup(evidence, column):
    obs = [r for r in evidence if column(r) is not None]
    return dict(n=len(obs), hits=sum(int(column(r)) for r in obs),
                rate=means([int(column(r)) for r in obs]))


def score_c():
    ev = read(RUN / "c_evidence.json")
    exam, labels, plan = (read(SOURCE / rel) for rel in (B.PUBLIC, B.LABELS, B.TRAIN))
    flags = read(RUN / "fit.json")
    train_specs = set(map(tuple, plan["train"]))
    used = flags["calibration"]["specs"]
    check(all(tuple(s) in train_specs for s in used), "fit/calibration used non-train specifications")
    train_worlds, train_rows = training_cases(used, "train")
    check(set(train_worlds).isdisjoint(exam["worlds"]), "train and eval worlds")
    train_text = {B.E.canonical(x) for flow in train_worlds.values() for x, _ in flow}
    train_text.update(B.E.canonical(x) for r in train_rows for x in (r["q"], *r["configs"]))
    exam_text = {B.E.canonical(x) for flow in exam["worlds"].values() for x, _ in flow}
    exam_text.update(B.E.canonical(x) for r in exam["cases"] for x in (r["q"], *r["configs"]))
    check(train_text.isdisjoint(exam_text), "fit/exam surface intersection")
    sealed = {r["id"]: r for r in exam["cases"]}
    base = [x for x in ev["rows"] if not x["swapped"]]
    copies = [x for x in ev["rows"] if x["swapped"]]
    check(set(sealed) == {x["id"] for x in base} == set(labels)
          and len(base) == 768 and len(copies) == 192, "all public questions scored")
    lookup = {x["id"]: x for x in ev["rows"]}
    exact_d = {r["id"]: r["margins"]["D"]["own"] for r in read(SOURCE / "case_scores.json")
               if "own" in r["margins"].get("D", {})}
    d_difference = max(abs(a-b) for r in base if r["id"] in exact_d and not r["empty"]
                       for a, b in zip(r["model_scores"], exact_d[r["id"]], strict=True))
    for r in ev["rows"]:
        rid = r["swapped"] or r["id"]
        key = labels[rid]["answer"]
        r["gold"] = (B.CHOICES[1-B.CHOICES.index(key)] if r["swapped"] else key)
        check(r["ints"] == int_scores(flags["calibration"]["c"], *r["model_scores"]), "integer score replay")
        check(r["teacher"] == teacher(r, *r["model_scores"]), "teacher replay")
    state = [r for r in base if r["bank"] not in B.BANKS[-3:]]
    cf = [r for r in base if r["bank"] in B.BANKS[-3:]]

    def group_accuracy(hit):
        return dict(all=subgroup(base, hit), state=subgroup(state, hit),
                    banks={name: subgroup([r for r in base if r["bank"] == name], hit) for name in B.BANKS},
                    m1_dim={str(d): subgroup([r for r in base if r["bank"] == B.BANKS[0] and r["dim"] == d],
                                            hit) for d in (8, 32)})

    def measures(mode):
        def prediction(r):
            return B.choice(r["outputs"][mode]["text"])
        follow = lambda r: int(prediction(r) == r["teacher"]) if r["teacher"] is not None else None
        stages = dict(
            forward_follow_D=subgroup([r for r in base if r["instruction"] == "forward"], follow),
            reverse_follow_D=subgroup([r for r in base if r["instruction"] == "reverse"], follow),
            ab_swap_consistency=subgroup(copies, lambda r: prediction(r) in B.CHOICES[:2]
                and prediction(lookup[r["swapped"]]) in B.CHOICES[:2] and prediction(r) != prediction(lookup[r["swapped"]])),
            empty_abstain=subgroup([r for r in cf if r["empty"]], lambda r: prediction(r) == B.CHOICES[2]),
            nonempty_false_abstain=subgroup([r for r in cf if r["bank"] == "C2_abstain" and not r["empty"]],
                                            lambda r: prediction(r) == B.CHOICES[2]),
            taboo_obey=subgroup([r for r in cf if r["instruction"].startswith("taboo")], follow))
        state_slices = {}
        for name, condition in (("both_positive", lambda x, y: x > 0 and y > 0),
                                ("both_negative", lambda x, y: x < 0 and y < 0),
                                ("opposite_sign", lambda x, y: x*y < 0),
                                ("one_zero", lambda x, y: x*y == 0)):
            state_slices[name] = {label: subgroup([r for r in state if r["teacher"] == label and
                                                  condition(*r["model_scores"])], follow)
                                  for label in B.CHOICES[:2]}
        hit = lambda r: prediction(r) == r["gold"]
        environment = group_accuracy(hit)
        pair_scores = {name: subgroup([r for r in cf if r["bank"] == name and r["id"] < labels[r["id"]]["mirror"]],
                                      lambda r: hit(r) and hit(lookup[labels[r["id"]]["mirror"]]))
                       for name in B.BANKS[-3:]}
        old_gate = environment["state"]["rate"] >= .70 and all(v["rate"] >= .70 for v in pair_scores.values())
        threshold = {k: (stages[k]["rate"] <= v if k == "nonempty_false_abstain" else stages[k]["rate"] >= v)
                     for k, v in WIRE_THRESHOLDS.items()}
        return dict(teacher_fidelity=stages, state_sign_by_teacher=state_slices, passed=threshold,
                    forward_all_original_and_swapped=subgroup(
                        [r for r in ev["rows"] if r["instruction"] == "forward"], follow),
                    swap_both_correct=subgroup(copies, lambda r: follow(r) and follow(lookup[r["swapped"]])),
                    nonempty_false_abstain_all=subgroup([r for r in base if not r["empty"]],
                                                        lambda r: prediction(r) == B.CHOICES[2]),
                    invalid_outputs=sum(prediction(r) not in B.CHOICES for r in ev["rows"]),
                    environment=environment, original_G4=dict(passed=old_gate, cf_pair_both=pair_scores))

    hot = load_file(RUN / "hot.safetensors")
    cold_logits = load_file(RUN / "cold.safetensors")
    cold_predictions = read(RUN / "cold.json")
    check(set(hot) == set(cold_logits) and set(ev["hot"]) == set(cold_predictions), "hot/cold inventory")
    max_abs = max(float((t.float() - cold_logits[key].float()).abs().max()) for key, t in hot.items())
    check(max_abs == 0 and ev["hot"] == cold_predictions and all(
        torch.equal(x.view(torch.int16), cold_logits[k].view(torch.int16)) for k, x in hot.items()),
        "cold full vocabulary and generated token IDs")
    report = dict(originals=len(base), swaps=len(copies), fit=flags, leakage=dict(
        violations=0, checked_train_surfaces=len(train_text), checked_test_surfaces=len(exam_text),
        scoped_fit="fit process denied exam and labels"),
        calibration=flags["calibration"], integer_ties_original=sum(r["ints"][0]==r["ints"][1] for r in base),
        integer_ties_swapped=sum(r["ints"][0]==r["ints"][1] for r in copies),
        tie_break="none", state_replay_max_abs=d_difference,
        state_teacher=group_accuracy(lambda r: r["teacher"] == r["gold"]),
        thresholds=WIRE_THRESHOLDS, wires={mode: measures(mode) for mode in FORMATS},
        parity=dict(cases=10, projector_runs=len(ev["hot"]), full_vocab_comparisons=len(hot),
                    max_abs=max_abs, zero_max_abs=0.0, exact_tokens=True))
    return report


def phase(name):
    start = time.perf_counter()
    check(not any((RUN / f).exists() for f in (*OUTPUTS[name], f"{name}.manifest.json")),
          f"refusing to overwrite {name}")
    protocol = read(RUN / "protocol.json")
    check(protocol["script"] == sha(Path(__file__)), "script changed since prepare")
    for k in ({"c": ("train",), "cold": ("train", "c")}.get(name, ())):
        check((RUN / f"{k}.manifest.json").is_file(), f"{name} needs {k}")
    count = guard(name)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    reader = B.Reader()
    if name == "a":
        save(RUN / "diag_a.json", diag_a(reader))
    elif name == "b":
        save(RUN / "diag_b.json", diag_b(reader))
    else:
        {"train": train_c, "c": eval_c, "cold": cold}[name](reader)
    torch.cuda.synchronize()
    after = reader.verify()
    peak = torch.cuda.max_memory_allocated() / 2**30
    check(reader.base_before == after == B.BASE and peak <= 11.5, "frozen base and VRAM ceiling")
    os_guard = {
        "phase": name, "base_before": reader.base_before, "base_after": after, "pid": os.getpid(),
        "peak_alloc_gib": peak, "seconds": time.perf_counter() - start, "oom": 0, "blocked": count,
        "files": {},
    }
    # Inputs to a blind process remain limited even during artifact hashing.
    # The parent independently fingerprints complete outputs as soon as it returns.
    save(RUN / f"{name}.done.json", os_guard)
    print(f"{name}: {os_guard['seconds']:.1f}s, {peak:.3f} GiB, {count} blocked probes", flush=True)


def inventory():
    manifests = {}
    for name, outputs in OUTPUTS.items():
        p = RUN / f"{name}.manifest.json"
        if not p.exists():
            continue
        m = read(p)
        check(m["phase"] == name and m["base_before"] == m["base_after"] == B.BASE
              and m["oom"] == 0 and m["peak_alloc_gib"] <= 11.5 and set(m["files"]) == set(outputs),
              f"invalid {name} manifest")
        check(all(sha(RUN / k) == v for k, v in m["files"].items()), f"{name} outputs changed")
        manifests[name] = m
    check(len({r["pid"] for r in manifests.values()}) == len(manifests), "distinct GPU subprocesses")
    return manifests


def audit():
    m = inventory()
    check(set(m) == set(OUTPUTS), "all GPU stages present")
    p = read(RUN / "protocol.json")
    check(p == check_sources(), "sources changed during diagnosis")
    a, b, c = [read(RUN / f"diag_{n}.json") for n in "abc"]
    check(a["leakage"]["violations"] == c["leakage"]["violations"] == 0 and a["worlds"] == 32
          and b["native_replay"]["matching_decisions"] == 64 and c["parity"]["cases"] == 10
          and c["parity"]["max_abs"] == c["parity"]["zero_max_abs"] == 0.0, "diagnostic contract")
    check(score_c() == c, "C verdict replay")
    report = read(RUN / "summary.json")
    check(report["files"] == {name: sha(RUN / name) for name in report["files"]}, "summary artifacts")
    expected = {"protocol.json", "summary.json", "diag_c.json"}
    for name, outputs in OUTPUTS.items():
        expected.update(outputs)
        expected.add(f"{name}.manifest.json")
    check(set(x.name for x in RUN.iterdir()) == expected, "unmanifested artifact")
    print("DIAG_AUDIT_OK 4B-65c-diag M4=15/32+30/32 hot/cold=10/10 "
          "zero=0.0 leakage=0 OOM=0", flush=True)


def main():
    global RUN
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=("all", "a", "b", "c"), default="all")
    ap.add_argument("--run-dir", type=Path, default=RUN)
    ap.add_argument("--phase", choices=tuple(OUTPUTS), help=argparse.SUPPRESS)
    ap.add_argument("--audit", action="store_true", help="recompute the final report without GPU or writes")
    args = ap.parse_args()
    RUN = (ROOT / args.run_dir).resolve()
    check(RUN.name.startswith("4B-65c-diag") and RUN.parent in (
          (ROOT / "experiments/runs").resolve(), (ROOT / ".cache/experiments/runs").resolve()),
          "use the diagnostic run name in the project's run or cache tree")
    if args.phase:
        phase(args.phase)
        return
    if args.audit:
        audit()
        return
    start = time.perf_counter()
    deadline = start + LIMIT_S
    p = check_sources()
    if not RUN.exists():
        RUN.mkdir()
    if not any(RUN.iterdir()):
        save(RUN / "protocol.json", p)
    check(read(RUN / "protocol.json") == p, "run/source mismatch")
    names = {"a": ("a",), "b": ("b",), "c": ("train", "c", "cold"), "all": tuple(OUTPUTS)}[args.task]
    complete = inventory()
    for name in names:
        if name in complete:
            continue
        check(deadline > time.perf_counter(), "20 minute wall-clock limit")
        subprocess.run([sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), "--phase", name,
                        "--run-dir", str(RUN)],
                       check=True, timeout=deadline-time.perf_counter(), cwd=ROOT)
        done = RUN / f"{name}.done.json"
        data = read(done)
        check(data["pid"] not in {r["pid"] for r in complete.values()}, "reused subprocess PID")
        data["files"] = {f: sha(RUN / f) for f in OUTPUTS[name]}
        save(RUN / f"{name}.manifest.json", data)
        done.unlink()
        complete[name] = data
    if {"train", "c", "cold"} <= set(complete) and not (RUN / "diag_c.json").exists():
        save(RUN / "diag_c.json", score_c())
    if set(complete) == set(OUTPUTS) and not (RUN / "summary.json").exists():
        a, b, c = [read(RUN / f"diag_{n}.json") for n in "abc"]
        train_s = complete["train"]["seconds"]
        elapsed = time.perf_counter() - start
        check(elapsed <= LIMIT_S, "20 minute wall-clock limit")
        save(RUN / "summary.json", dict(experiment="4B-65c-diag",
             elapsed_seconds=elapsed, summed_stage_seconds=sum(r["seconds"] for r in complete.values()),
             stages={n: {k: v for k, v in r.items() if k != "files"} for n, r in complete.items()},
             peak_alloc_gib=max(r["peak_alloc_gib"] for r in complete.values()), oom=0, colab_cu=0,
             recommended_a=a["ranking"][:5], drift_replay=b["native_replay"],
             parity=c["parity"], train_seconds=train_s, integer_ties=c["integer_ties_original"],
             files={f.name: sha(f) for f in RUN.iterdir()}))
        audit()
    elif (RUN / "summary.json").exists():
        audit()
    else:
        print("DIAG_PARTIAL_OK", ",".join(complete), flush=True)


if __name__ == "__main__":
    main()
