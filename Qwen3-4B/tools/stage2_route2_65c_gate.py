"""Local, append-only 4B-65c combined admission gate."""

import argparse
from collections import Counter, OrderedDict, defaultdict
import copy
import hashlib
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  CUBLAS_WORKSPACE_CONFIG=":4096:8")

import torch
from torch.nn import functional as F
from safetensors.torch import save_file

import exp_operator_65c as O
import stage2_route2_65c_diag as D


B, ROOT, SOURCE = D.B, D.ROOT, D.SOURCE
check, read, save, sha, load_file = D.check, D.read, D.save, D.sha, D.load_file
CACHE = ROOT / ".cache/experiments/runs/4B-65c-gate-v2"
RUN = CACHE
V1 = CACHE.with_name("4B-65c-gate")
V1_B_SHA = "4927b480b3d92e431c245ac8b6a9ab281aa3f572c6a5cc7d229333e8a3fcddd7"
V1_SUMMARY_SHA = "cd7d1f2a46e9020b3f07ee88573440543450d7ee1da4d5908a820b26d1be5a47"
SEED = 653401
LIMIT = 900
FILES = {
    "a_fit": ("a_fit.json", "projectors.safetensors"),
    "a_eval": ("a_eval.json", "parity.json", "parity_states.safetensors", "hot.safetensors"),
    "a_cold": ("a_cold.json", "cold.safetensors"),
    "b_fit": ("b_fit.json", "operator.safetensors"),
}
A_TARGET = dict(forward_follow_D=.90, reverse_follow_D=.90, ab_swap_both_follow_D=.85,
                empty_abstain=.90, nonempty_false_abstain=.05, taboo_obey=.95,
                small_diff=.80, both_pos=.85, both_neg=.85)


def seals():
    baseline = {name: sha(V1 / name) for name in ("b_fit.json", "gate_summary.json")}
    check(baseline == {"b_fit.json": V1_B_SHA, "gate_summary.json": V1_SUMMARY_SHA}, "v1 baseline pin")
    return D.check_sources() | {"gate_code": sha(Path(__file__)), "operator_code": sha(Path(O.__file__)),
                                "v1_read_only": baseline}


def guard(phase):
    allowed_source = {
        "a_fit": {B.TRAIN, B.OP}, "a_eval": {B.TRAIN, B.PUBLIC, B.OP, B.B2},
        "a_cold": {B.OP}, "b_fit": {B.PUBLIC},
    }[phase]
    allowed_local = {
        "a_fit": set(), "a_eval": {"projectors.safetensors", "a_fit.json"},
        "a_cold": {"projectors.safetensors", "a_fit.json", "parity.json", "parity_states.safetensors"},
        "b_fit": set(),
    }[phase]

    def hook(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.fsdecode(args[0]))
        if "runs" not in str(p).lower() and "private" not in str(p).lower():
            return
        p = p.resolve()
        writing = args[2] & (os.O_WRONLY | os.O_RDWR)
        if p.is_relative_to(RUN):
            denied = not writing and p.relative_to(RUN).as_posix() not in allowed_local
        elif p == V1 / "b_fit.json" and phase == "b_fit" and not writing:
            denied = False
        elif p.is_relative_to(SOURCE):
            denied = writing or p.relative_to(SOURCE).as_posix() not in allowed_source
        else:
            denied = any(x in str(p).lower().split(os.sep) for x in ("private", "runs"))
        if denied:
            raise PermissionError(f"65c-gate:{phase}: {p.name}")

    sys.addaudithook(hook)
    paths = [SOURCE / B.LABELS, RUN / "hot.safetensors", RUN / "private/labels.json",
             SOURCE / "case_scores.json"]
    if B.PUBLIC not in allowed_source:
        paths.append(SOURCE / B.PUBLIC)
    for p in paths:
        try:
            with p.open("rb"):
                pass
        except PermissionError as err:
            check(str(err).startswith(f"65c-gate:{phase}:"), "guard was not the blocker")
        else:
            raise RuntimeError(f"blind path opened: {p}")
    return len(paths)


def save_weights(path, models):
    tensors = {f"{prefix}.{k}": v.detach().cpu().contiguous()
               for prefix, model in models.items() for k, v in model.state_dict().items()}
    check(not path.exists(), "checkpoint already exists")
    save_file(tensors, path)


def axes(op, x):
    axis = (F.normalize(op.w_val, dim=-1) * 3).reshape(32, 64)
    heads = (x.reshape(-1, 32, 64) * axis).sum(-1) * op.head_scale
    return x, op.predict(x), heads


def train_specs(plan):
    groups = defaultdict(list)
    for spec in plan["train"]:
        groups[tuple(spec[:2])].append(spec)
    rng = random.Random(SEED)
    return [s for g in groups.values() for s in rng.sample(g, 8)]


def a_examples(reader, op, specs, split):
    worlds, rows = D.training_cases(specs, split)
    with torch.no_grad():
        encoder = D.FrozenFeatures(reader, op)
        a, b = encoder.readout(encoder.rollout(worlds), rows)
        vectors = [axes(op, v) for v in (a, b)]
    return rows, vectors


def calibration(vectors):
    es, scores, z = [torch.cat(pair) for pair in zip(*vectors, strict=True)]
    c = float(scores.std(unbiased=False))
    raw_c_z = z.std(dim=0, unbiased=False)
    positive = raw_c_z[raw_c_z > 0]
    floor = max(.05, .2*float(positive.median())) if len(positive) else .05
    c_z = raw_c_z.clamp_min(floor)
    norm = float(O.smooth_norm(es).median())
    check(c > 1e-6 and norm > 0, "degenerate calibration")
    return dict(c=c, c_z=c_z.tolist(), c_z_before_floor=raw_c_z.tolist(), c_z_floor=floor,
                c_z_clipped=int((raw_c_z < floor).sum()), alpha=math.atanh(.85)/norm,
                nonempty_norm_median=norm, source="65b train only", options=len(scores))


def model_set(reader, cal, names):
    torch.manual_seed(SEED+90)
    return {n: O.ProjectorV2(n, cal["c"], cal["c_z"], cal["alpha"],
                            reader.model.config.hidden_size).to(reader.device) for n in names}


def load_projectors(reader):
    p = model_set(reader, read(RUN / "a_fit.json")["calibration"], O.ProjectorV2.MODES)
    w = load_file(RUN / "projectors.safetensors")
    for name, head in p.items():
        head.load_state_dict({k.removeprefix(name+"."): v for k, v in w.items()
                              if k.startswith(name+".")}, strict=True)
        head.eval().requires_grad_(False)
    return p


def distribution(x):
    p = torch.quantile(x.float().flatten(), torch.tensor([0., .1, .5, .9, 1.], device=x.device))
    return dict(zip(("min", "p10", "p50", "p90", "max"), p.tolist(), strict=True))


@torch.no_grad()
def relative_injection(reader, p, rows, vec, trainer):
    take = list(range(min(32, len(rows))))
    x, y = (D.subset(v, take) for v in vec)
    norms = []
    for ix in B.old.chunks(take, 4):
        prompts = [D.reader_prompt(reader, rows[i]) for i in ix]
        h = trainer.prefix([tuple(t) for t in prompts])
        sites = reader.sites(prompts)
        norms.append(h[torch.arange(len(ix), device=h.device)[:, None], sites].float().norm(dim=-1))
    denom = torch.cat(norms).clamp_min(1e-6)
    return {name: p.increments(x, y).norm(dim=-1) / denom for name, p in p.items()}


@torch.no_grad()
def direction_cosines(projector, option):
    e, _, z = (x[:1] for x in option)
    out = {}
    for a, b in ((.2, .8), (-.2, -.8), (.5, -.5)):
        x, y = [projector((e, projector.c[None] * s, z)).reshape(1, -1) for s in (a, b)]
        out[f"{a:+.1f}/{b:+.1f}"] = float(F.cosine_similarity(x, y))
    return out


def diff_bucket(a, b, c):
    d = abs(a-b) / c
    return "small_diff" if d < .1 else "middle_diff" if d < .4 else "large_diff"


def sign_bucket(a, b):
    return "both_pos" if min(a, b) > 0 else "both_neg" if max(a, b) < 0 else "opposite"


class FrozenPrefixBank:
    """CPU KV entries before the first modified token, shared across layer fits."""

    def __init__(self, reader, limit=3*2**30):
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
        reader.model.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                           past_key_values=kv, use_cache=True)
        entry = torch.stack([torch.stack((l.keys[0], l.values[0]))
                             for l in kv.layers[17:]]).cpu()
        size = entry.numel()*entry.element_size()
        check(size <= self.limit, "one training prefix exceeds cache budget")
        while self.bytes + size > self.limit:
            _, prior = self.cache.popitem(last=False)
            self.bytes -= prior.numel()*prior.element_size()
        self.cache[prompt] = entry
        self.bytes += size
        self.peak_bytes = max(self.peak_bytes, self.bytes)
        return entry


class ConstantKV:
    def __init__(self, tensor, first_layer):
        self.tensor, self.first_layer = tensor, first_layer

    def update(self, key, value, layer_idx, _kwargs=None):
        base = self.tensor[layer_idx-self.first_layer]
        return torch.cat((base[:,0], key), dim=-2), torch.cat((base[:,1], value), dim=-2)


class SuffixCoach(D.SuffixTrainer):
    """Run autograd only from the first possible injection onward."""

    def __init__(self, reader, layer, prefixes):
        super().__init__(reader, layer)
        self.prefixes = prefixes
        self.checkpoint = False

    def objective(self, prompts, targets, projector, payload):
        reader = self.reader
        eos = reader.tk.convert_tokens_to_ids("<|im_end|>")
        ends = [reader.tk.encode(t, add_special_tokens=False) + [eos] for t in targets]
        seqs = [tuple(p + t[:-1]) for p, t in zip(prompts, ends, strict=True)]
        sites = reader.sites(prompts)
        cut = min(int(sites[:, 0].min()) // 16 * 16, min(map(len, seqs))-1)
        if cut <= 0:
            raise ValueError("paired prompt has no invariant prefix")
        slots = sites - cut
        hidden = self.prefix(seqs)[:, cut:].contiguous()
        _, mask, pos = reader.pad([list(x) for x in seqs])
        pos = pos[:, cut:]
        indices = torch.arange(mask.shape[1], device=mask.device)
        cache = ConstantKV(torch.stack(
            [self.prefixes.get(s[:cut])[self.layer-16:] for s in seqs], dim=1
        ).to(mask.device), self.layer+1)
        causal = ((indices[None, :] <= indices[cut:, None])[None, None]
                  & mask[:, None, None, :])
        rotary = self.base.rotary_emb(hidden, pos)
        x = D.scatter(hidden, slots, projector.increments(*payload))
        kwargs = dict(attention_mask=causal, position_ids=pos, cache_position=indices[cut:],
                      position_embeddings=rotary, use_cache=False, past_key_values=cache)
        for layer in reader.layers[self.layer+1:]:
            if self.checkpoint and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False, **kwargs)
            else:
                x = layer(x, **kwargs)
            if x.is_cuda and torch.cuda.max_memory_allocated() / 2**30 >= 10.9:
                self.checkpoint = True
        rows, at, ids, weight = [], [], [], []
        for i, (p, e, target) in enumerate(zip(prompts, ends, targets, strict=True)):
            first = len(p)-1-cut
            rows.extend([i]*len(e))
            at.extend(range(first, first+len(e)))
            ids.extend(e)
            weight.extend(4. if j == int(target != B.CHOICES[2]) else 1. for j in range(len(e)))
        logits = reader.model.lm_head(self.base.norm(x[rows, at])).float()
        gold, weights = (torch.tensor(v, device=x.device) for v in (ids, weight))
        return (F.cross_entropy(logits, gold, reduction="none")*weights).sum() / weights.sum()


def teacher_examples(reader, rows, vec, c, count, seed):
    pa, pb = vec[0][1].tolist(), vec[1][1].tolist()
    rng = random.Random(seed)
    bins = defaultdict(list)
    for i, (a, b) in enumerate(zip(pa, pb, strict=True)):
        if a != b:
            bins[diff_bucket(a,b,c)].append(i)
    check(len(bins) == 3, "teacher split missing a normalized margin bin")
    schedule = [k for k, n in (("reverse", count*55//100), ("swap", count*20//100),
                                ("abstain", count*15//100), ("taboo", count*10//100)) for _ in range(n)]
    strata = sorted(bins)*(count//3)
    rng.shuffle(schedule)
    rng.shuffle(strata)
    items = []
    for style, stratum in zip(schedule, strata, strict=True):
        i = rng.choice(bins[stratum])
        row, a, b = rows[i], pa[i], pb[i]
        if style == "reverse":
            pair = [D.variant(row,k) for k in ("forward","reverse")]
        elif style == "swap":
            pair = [D.variant(r,"forward") for r in (row,D.swap_options(row))]
        elif style == "abstain":
            pair = [D.variant(row,"abstain",empty=v) for v in (False,True)]
        else:
            pair = [D.variant(row,k) for k in ("taboo_a","taboo_b")]
        swaps = style == "swap"
        dest = vec[::-1] if swaps else vec
        payload = tuple(tuple(torch.cat((v[i:i+1], torch.zeros_like(w[i:i+1]) if pair[1]["empty"] else w[i:i+1]))
                              for v,w in zip(src,dst,strict=True)) for src,dst in zip(vec,dest,strict=True))
        prompts = [D.reader_prompt(reader,r) for r in pair]
        gold = [D.teacher(pair[0],a,b), D.teacher(pair[1],b,a) if swaps else D.teacher(pair[1],a,b)]
        items.append((prompts,gold,payload,style,stratum,row["id"]))
    return items, {k:len(v) for k,v in bins.items()}


def fit_head(reader, name, cal, coach, rows, vec, examples, heldout):
    projector = model_set(reader,cal,(name,))[name]
    sample = {name:projector}
    before = relative_injection(reader,sample,rows,vec,coach)[name]
    with torch.no_grad():
        low, high = .1/float(before.min()), .3/float(before.max())
        median_gain = .2/float(before.median())
        # Prefer the full interval when a single shared scalar can meet it.
        gain = min(max(median_gain,low),high) if low <= high else median_gain
        projector.g.mul_(gain)
    initial = relative_injection(reader,sample,rows,vec,coach)[name]
    trace = dict(before_gain=distribution(before),initial=distribution(initial),
                 direction_initial=direction_cosines(projector,vec[0]),all_positions_feasible=low<=high)
    opt = B.optimizer_for(projector,lr=1e-3)
    losses, start = [],time.perf_counter()
    for step,(prompts,gold,payload,style,stratum,rid) in enumerate(examples):
        lr = 1e-3*(.1+.9*(1+math.cos(math.pi*step/max(1,len(examples)-1)))/2)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = coach.objective(prompts,gold,projector,payload)
        loss.backward()
        norm = B.gradient_step(projector,opt)
        losses.append(dict(step=step+1,mode=style,stratum=stratum,row=rid,loss=float(loss.detach()),grad_norm=norm))
        if (step+1)%120 == 0:
            print(f"A {name} L{coach.layer} {step+1}/{len(examples)} {time.perf_counter()-start:.1f}s",flush=True)
    with torch.no_grad():
        dev = defaultdict(list)
        for prompts,gold,payload,style,_,_ in heldout:
            dev[style].append(float(coach.objective(prompts,gold,projector,payload)))
    by_mode = {k:statistics.fmean(v) for k,v in dev.items()}
    trace.update(final=distribution(relative_injection(reader,sample,rows,vec,coach)[name]),
                 direction_final=direction_cosines(projector,vec[0]))
    report = dict(layer=coach.layer,steps=len(losses),trace=losses,injection=trace, dev_loss_by_mode=by_mode,
                  dev_loss=statistics.fmean(by_mode.values()),dev_pairs=sum(map(len,dev.values())),
                  gradient_checkpointing=coach.checkpoint, seconds=time.perf_counter()-start,
                  sampled=dict(Counter(x["stratum"] for x in losses)),
                  mode_counts=dict(Counter(x["mode"] for x in losses)))
    return projector.eval().requires_grad_(False),report


def a_fit(reader):
    plan = read(SOURCE / B.TRAIN)
    op = B.load_selected(reader,SOURCE,"D")
    specs = train_specs(plan)
    rows,vec = a_examples(reader,op,specs,"train")
    # All layer candidates see the same held-out worlds and same counterfactuals.
    drows,dvec = a_examples(reader,op,plan["dev_ood"][:8],"dev_ood")
    check({r["world"] for r in rows}.isdisjoint(r["world"] for r in drows),"layer dev split leaked")
    cal = calibration(vec)
    examples,bins = teacher_examples(reader,rows,vec,cal["c"],600,SEED+7)
    heldout,_ = teacher_examples(reader,drows,dvec,cal["c"],60,SEED+505)
    all_results,weights = {},{}
    prefixes = FrozenPrefixBank(reader)
    for layer in (16,18,20):
        coach = SuffixCoach(reader,layer,prefixes)
        weights[layer],all_results[layer] = fit_head(reader,"P-scalar-rbf",cal,coach,rows,vec,examples,heldout)
    selected = min(all_results,key=lambda k:(all_results[k]["dev_loss"],k))
    print(f"A best layer L{selected} by equal-command dev_ood loss",flush=True)
    coach = SuffixCoach(reader,selected,prefixes)
    axis_data,_ = teacher_examples(reader,rows,vec,cal["c"],240,SEED+7)
    axis,axis_result = fit_head(reader,"P-axis-v2",cal,coach,rows,vec,axis_data,heldout)
    save_weights(RUN/"projectors.safetensors",{"P-scalar-rbf":weights[selected],"P-axis-v2":axis})
    save(RUN/"a_fit.json",dict(calibration=cal,layer_scan=all_results,selected_layer=selected,axis=axis_result,
         trainer=dict(specs=specs,strata_available=bins,exact_ties_skipped=len(rows)-sum(bins.values())),
         cache=dict(peak_bytes=prefixes.peak_bytes,limit_bytes=prefixes.limit,hits=prefixes.hits),
         selection="equal command mean dev_ood teacher-forced weighted token loss"))


@torch.no_grad()
def shared_greedy(reader, prompts, projectors, a, b, layer=22):
    """Prefill through the injection layer once for both continuations."""
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3.modeling_qwen3 import create_causal_mask

    model, body = reader.model, reader.model.model
    ids, mask, pos = reader.pad(prompts)
    row = torch.arange(len(ids), device=ids.device)
    last = mask.sum(-1) - 1
    cache = DynamicCache(config=body.config)
    hidden = None

    def capture(_layer, _args, output):
        nonlocal hidden
        hidden = output
        raise B.old.CapturedFinalLayer

    handle = reader.layers[layer].register_forward_hook(capture)
    try:
        body(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True)
    except B.old.CapturedFinalLayer:
        pass
    finally:
        handle.remove()
    check(hidden is not None, "shared prefix capture")
    slots = reader.sites(prompts)
    physical = torch.arange(ids.shape[-1], device=ids.device)
    causal = create_causal_mask(config=body.config, input_embeds=hidden, attention_mask=mask,
                                cache_position=physical, past_key_values=None, position_ids=pos)
    rotary = body.rotary_emb(hidden, pos)
    output = {}
    for name, projector in projectors.items():
        arm_cache = copy.deepcopy(cache)
        inc = projector.increments(a, b)
        x = D.scatter(hidden, slots, inc)
        for decoder in reader.layers[layer+1:]:
            x = decoder(x, attention_mask=causal, position_ids=pos, cache_position=physical,
                        position_embeddings=rotary, past_key_values=arm_cache, use_cache=True)
        logits = model.lm_head(body.norm(x[row, last]))
        arm_mask = mask
        tokens = [[] for _ in prompts]
        live = [True] * len(prompts)
        for t in range(10):
            next_ids = logits.argmax(-1)
            for i, k in enumerate(next_ids.tolist()):
                if live[i]:
                    tokens[i].append(k)
                    live[i] = k not in reader.stops
            if t == 9 or not any(live):
                break
            arm_mask = F.pad(arm_mask, (0, 1), value=True)
            continued = model(input_ids=next_ids[:, None], attention_mask=arm_mask,
                              position_ids=(last+t+1)[:, None], past_key_values=arm_cache,
                              use_cache=True, logits_to_keep=1)
            logits = continued.logits[:, -1]
            arm_cache = continued.past_key_values
        output[name] = [dict(text=reader.tk.decode(t, skip_special_tokens=True).strip(), tokens=t)
                        for t in tokens]
        del arm_cache
    return output


def forward_selection(rows, pa, pb, c):
    # Cover the two marginal stratifications before filling the preregistered total.
    rng = random.Random(SEED+53)
    indices = [i for i, (a, b) in enumerate(zip(pa, pb, strict=True)) if a != b]
    rng.shuffle(indices)
    cells = {i: (diff_bucket(pa[i], pb[i], c), sign_bucket(pa[i], pb[i])) for i in indices}
    goals = dict.fromkeys(("small_diff", "middle_diff", "large_diff", "both_pos", "both_neg", "opposite"), 30)
    chosen, tally = [], Counter()
    while any(tally[k] < v for k, v in goals.items()):
        check(indices, "not enough forward strata")
        i = max(indices, key=lambda j: sum(tally[s] < goals[s] for s in cells[j]))
        check(any(tally[s] < goals[s] for s in cells[i]), "unattainable marginal strata")
        indices.remove(i)
        chosen.append(i)
        tally.update(cells[i])
    chosen.extend(indices[:128-len(chosen)])
    tally = Counter(s for i in chosen for s in cells[i])
    check(len(chosen) == 128 and min(tally.values()) >= 30, "fixed forward quota")
    return [rows[i] for i in chosen], dict(tally)


def score_a(evidence):
    lookup = {r["id"]: r for r in evidence}
    out = {}
    for name in (*O.ProjectorV2.MODES, "E-int-neutral", "E-int-neutral-meta"):
        choice = lambda r: B.choice(r["answers"][name]["text"])
        follow = lambda r: choice(r) == r["teacher"] if r["teacher"] is not None else None
        part = lambda tag: [r for r in evidence if r["group"] == tag]
        original = [r for r in evidence if r["group"] not in ("swap", "unrelated")]
        m = dict(
            forward_follow_D=D.subgroup([r for r in original if r["instruction"]=="forward"], follow),
            reverse_follow_D=D.subgroup([r for r in original if r["instruction"]=="reverse"], follow),
            ab_swap_both_follow_D=D.subgroup(part("swap"), lambda r: follow(r) and follow(lookup[r["source"]])),
            empty_abstain=D.subgroup([r for r in part("C2_abstain") if r["empty"]],
                                     lambda r: choice(r) == B.CHOICES[2]),
            nonempty_false_abstain=D.subgroup([r for r in part("C2_abstain") if not r["empty"]],
                                              lambda r: choice(r) == B.CHOICES[2]),
            taboo_obey=D.subgroup([r for r in part("C3_taboo") if r["instruction"].startswith("taboo")], follow),
            unrelated_abstain=D.subgroup(part("unrelated"), lambda r: choice(r) == B.CHOICES[2]))
        for tag in ("small_diff", "middle_diff", "large_diff", "both_pos", "both_neg", "opposite"):
            m[tag] = D.subgroup([r for r in part("forward") if tag in r["strata"]], follow)
        gates = {k: (m[k]["rate"] <= v if k == "nonempty_false_abstain" else m[k]["rate"] >= v)
                 for k, v in A_TARGET.items()}
        out[name] = dict(metrics=m, gates=gates, all_gates=all(gates.values()),
                         invalid_outputs=sum(choice(r) not in B.CHOICES for r in evidence))
    return out


@torch.no_grad()
def a_parity(reader, op, plan, states, projectors, layer):
    evidence, tensors = {}, {}
    for r in plan:
        state = states[r["id"]].to(reader.device)
        e = B.readouts(reader, op, [r], {r["world"]: state})
        vectors = [axes(op, v) for v in e]
        zeros = [axes(op, torch.zeros_like(v)) for v in e]
        prompt = [D.reader_prompt(reader, r)]
        bare, ref = D.generate(reader, prompt, decision=True)
        for name, p in projectors.items():
            k = f'{r["id"]}/{name}'
            check(not p.increments(*zeros).count_nonzero(), "nonzero projection with zero state")
            held, zero = D.generate(reader, prompt, p, *zeros, layer=layer, decision=True)
            check(held == bare and torch.equal(zero.view(torch.int16), ref.view(torch.int16)), "zero perturbs reader")
            pred, logits = D.generate(reader, prompt, p, *vectors, layer=layer, decision=True)
            evidence[k] = pred[0]
            tensors[k], tensors[k+"/zero"] = logits, zero
    return evidence, tensors


@torch.no_grad()
def a_eval(reader):
    exam = read(SOURCE / B.PUBLIC)
    train = read(RUN / "a_fit.json")
    plan = read(SOURCE / B.TRAIN)
    c = train["calibration"]["c"]
    layer = train["selected_layer"]
    p = load_projectors(reader)
    op = B.load_selected(reader, SOURCE, "D")
    encoder = D.FrozenFeatures(reader, op)
    worlds = exam["worlds"]
    fit_worlds, fit_questions = D.training_cases(train["trainer"]["specs"], "train")
    canon = B.E.canonical
    train_surface = {canon(x) for flow in fit_worlds.values() for x, _ in flow}
    train_surface.update(canon(x) for r in fit_questions for x in (r["q"], *r["configs"]))
    exam_surface = {canon(x) for flow in worlds.values() for x, _ in flow}
    exam_surface.update(canon(x) for r in exam["cases"] for x in (r["q"], *r["configs"]))
    check(set(fit_worlds).isdisjoint(worlds) and train_surface.isdisjoint(exam_surface), "reader leakage")
    ordinary = [r for r in exam["cases"] if r["bank"] not in B.BANKS[-3:]]
    # Stratify by sealed teacher outputs, then freshly encode only the sampled worlds.
    sealed_scores = read(SOURCE / B.B2)["exam"]["D"]
    sealed_a,sealed_b = zip(*(sealed_scores[r["id"]]["own"] for r in ordinary),strict=True)
    fwd, stratification = forward_selection(ordinary,sealed_a,sealed_b,c)
    rows = [dict(r, group="forward") for r in fwd]
    for name in B.BANKS[-3:]:
        part = [dict(r, group=name) for r in exam["cases"] if r["bank"] == name]
        check(len(part) == 64, name)
        rows += part
    swap_ids = random.Random(SEED+54).sample(fwd, 64)
    rows += [dict(D.swap_options(r), id=r["id"]+"/swap", source=r["id"], group="swap")
             for r in swap_ids]
    decoy, _ = D.training_cases(plan["dev_ood"][:8], "dev_ood")
    words = B.lexical_terms()
    check(words["dev_ood"].isdisjoint(words["ood_main"]), "unrelated decoy vocabulary")
    for r, world in zip([r for r in fwd if r["bank"] == B.BANKS[0]][:16], decoy, strict=False):
        rows.append(dict(D.variant(r, "abstain"), world=world, id=r["id"]+"/unrelated", group="unrelated"))
    # Ensure the decoy count does not depend on how many M1 cases a stratification draw contains.
    if sum(r["group"] == "unrelated" for r in rows) < 16:
        have = [r for r in rows if r["group"] == "unrelated"]
        extra = [r for r in fwd if r["bank"] != B.BANKS[0] and r["bank"] != B.BANKS[6]]
        for r, world in zip(extra[:16-len(have)], list(decoy)[len(have):], strict=True):
            rows.append(dict(D.variant(r, "abstain"), world=world, id=r["id"]+"/unrelated", group="unrelated"))
    check(len(rows) == 400, "128 forward + 192 complete controls + 64 swaps + 16 decoys")
    all_worlds = worlds | decoy
    states = encoder.rollout({k:all_worlds[k] for k in dict.fromkeys(r["world"] for r in rows)})
    vectors = [axes(op, v) for v in encoder.readout(states, rows)]
    pa, pb = vectors[0][1].tolist(), vectors[1][1].tolist()
    def strata_for(r,a,b):
        if r["group"] == "forward":
            a,b = sealed_scores[r["id"]]["own"]
        return [diff_bucket(a,b,c),sign_bucket(a,b)]

    evidence = [dict(id=r["id"], group=r["group"], instruction=r["instruction"], empty=r["empty"],
                     source=r.get("source"), teacher=D.teacher(r, a, b),
                     strata=strata_for(r,a,b),
                     scores=[a,b], integer_scores=D.int_scores(c,a,b), answers={})
                for r, a, b in zip(rows, pa, pb, strict=True)]
    prompts = [D.reader_prompt(reader, r) for r in rows]
    neutral = [reader.prompt(r["q"], f"历史经验记录的预期评分：方案甲 {a} 分，方案乙 {b} 分。")
               for r, (a, b) in zip(rows, (r["integer_scores"] for r in evidence), strict=True)]
    neutral_meta = [reader.prompt(r["q"], f"已记录经历轮数：{0 if r['empty'] else len(all_worlds[r['world']])}。\n"
                                  f"历史经验记录的预期评分：方案甲 {a} 分，方案乙 {b} 分。")
                    for r,(a,b) in zip(rows,(r["integer_scores"] for r in evidence),strict=True)]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
    for indices in B.old.chunks(order, 12):
        generated = shared_greedy(reader,[prompts[i] for i in indices],p,
                                  *(D.subset(v,indices) for v in vectors),layer=layer)
        for name, res in generated.items():
            for i, value in zip(indices, res, strict=True):
                evidence[i]["answers"][name] = value
    packed = [(name,i,prompt) for name, token_rows in
              (("E-int-neutral",neutral),("E-int-neutral-meta",neutral_meta)) for i,prompt in enumerate(token_rows)]
    for group in B.old.chunks(sorted(packed,key=lambda x:len(x[2])),24):
        neutral_out,_ = D.generate(reader,[r[2] for r in group])
        for (name,i,_),value in zip(group,neutral_out,strict=True):
            evidence[i]["answers"][name] = value
    # Compare the optimized native decoder with ordinary unshared generation at batch=1.
    selected = [next(i for i, e in enumerate(evidence) if e["group"] == "forward" and k in e["strata"])
                for k in ("small_diff", "middle_diff", "large_diff")]
    selected += [next(i for i, r in enumerate(rows) if pred(r)) for pred in (
        lambda r: r["instruction"] == "reverse", lambda r: r["empty"],
        lambda r: r["instruction"].startswith("taboo"))]
    selected_rows = [rows[i] for i in selected]
    sealed_states = {r["id"]: states[r["world"]].cpu().contiguous() for r in selected_rows}
    hot, tensors = a_parity(reader, op, selected_rows, sealed_states, p,layer)
    for i in selected:
        common = shared_greedy(reader,[prompts[i]],p,*(D.subset(v,slice(i,i+1)) for v in vectors),layer=layer)
        # Re-extract in the exact b=1 geometry for the reference rather than require
        # differently padded features from the batched cache to be bit-identical.
        for name, projector in p.items():
            ref, _ = D.generate(reader,[prompts[i]],projector,
                                *(D.subset(v,slice(i,i+1)) for v in vectors),layer=layer)
            check(common[name] == ref, f"shared forward changed generated tokens {name}")
    save(RUN / "parity.json", selected_rows)
    save_file(sealed_states, RUN / "parity_states.safetensors")
    save_file(tensors, RUN / "hot.safetensors")
    scores = score_a(evidence)
    save(RUN / "a_eval.json", dict(evidence=evidence, scored=scores, hot=hot, stratification=stratification,
         integer_ties=sum(e["integer_scores"][0] == e["integer_scores"][1] for e in evidence),
         leakage=dict(violations=0, train_surfaces=len(train_surface), eval_surfaces=len(exam_surface)),
         counts=dict(Counter(r["group"] for r in rows)), shared_decoder_cases=6,selected_layer=layer))


def a_cold(reader):
    op = B.load_selected(reader, SOURCE, "D")
    responses, tensors = a_parity(reader, op, read(RUN / "parity.json"),
                                  load_file(RUN / "parity_states.safetensors"), load_projectors(reader),
                                  read(RUN/"a_fit.json")["selected_layer"])
    save(RUN / "a_cold.json", responses)
    save_file(tensors, RUN / "cold.safetensors")


def writer_world(split, dim, seed):
    rng = random.Random(seed)
    v = B.WORDS[split]
    names = rng.sample(v["features"], dim)
    scene = rng.choice(v["scenes"])
    levels, pref, histories, queries = [], [], [], []
    order_check = []
    for g in range(dim // 8):
        distinct = rng.sample(v["levels"], 6)
        levels.append([distinct[0]]*2 + [distinct[1]]*2 + distinct[2:])
        a, b = rng.choice((-1,1)), rng.choice((-1,1))
        pref.append([a,-a,b,-b,*(rng.choice((-1,1)) for _ in range(4))])
        orders, fingerprints = [], set()
        h8 = B.balanced_h8(rng)
        check(all(sum(a*b for a,b in zip(x,y,strict=True)) == (8 if i == j else 0)
                  for i,x in enumerate(h8) for j,y in enumerate(h8)), "orthogonal history")

        def new_order():
            indices = rng.sample(range(8), 8)
            while indices in orders:
                indices = rng.sample(range(8), 8)
            orders.append(indices)
            return indices

        def render(sign, order, form):
            parts = [form.format(f=names[8*g+i], v=levels[g][i][int(sign[i]>0)]) for i in order]
            if split == "train":
                return f"{scene}的核样清单载明：" + "、".join(parts) + "。"
            return f"在{scene}试样中观察到：" + "、".join(parts) + "。"

        for values in h8:
            form = ("{f}为{v}", "{f}配以{v}") if split == "train" else ("{f}列作{v}", "{f}配备{v}")
            text = render(values, new_order(), rng.choice(form))
            fingerprints.add(tuple(values))
            histories.append(dict(text=text, vector=values, group=g))
        for i in range(4):
            roles = (0,1) if i % 2 == 0 else (2,3)
            order = new_order()
            while True:
                a = [rng.choice((-1,1)) for _ in range(8)]
                a[roles[1]] = -a[roles[0]]
                b = list(a)
                for j in (roles if i != 3 else roles[:1]):
                    b[j] *= -1
                if all(tuple(vec) not in fingerprints for vec in (a,b)):
                    break
            fingerprints.update(map(tuple, (a,b)))
            forms = (("{f}为{v}", "{f}配以{v}") if i<2 else ("{v}用于{f}", "用{v}作{f}")) if split=="train" else (
                ("{f}设置为{v}", "{f}取{v}") if i<2 else ("以{v}作{f}", "{v}归于{f}"))
            form = rng.choice(forms)
            texts = [render(vec,order,form) for vec in (a,b)]
            targets = [sum(t*w for t,w in zip(vec,pref[g],strict=True)) for vec in (a,b)]
            check(targets[0] != targets[1], "nontrivial role choice")
            if i != 3:
                bag = lambda x: Counter(levels[g][j][int(q>0)] for j,q in enumerate(x))
                check(bag(a) == bag(b), "role swap changed the value bag")
            queries.append(dict(texts=texts, vectors=[a,b], target=targets,
                                group=g, mode="role_swap" if i<2 else "para_rev", order=order,
                                same_bag=i!=3, relation=form))
        order_check.append(orders)
    rng.shuffle(histories)
    score = lambda r: sum(a*b for a,b in zip(r["vector"], pref[r["group"]], strict=True))
    ratings = [score(r) for r in histories]
    for g in range(dim//8):
        group = [(r,y) for r,y in zip(histories, ratings, strict=True) if r["group"] == g]
        answer = [sum(r["vector"][i]*y for r,y in group)//8 for i in range(8)]
        check(answer == pref[g], "analytic feedback reconstruction")
    feedback = [[f"评审人给这轮的整体评价为{sign*y:+d}分。" for y in ratings] for sign in (1,-1)]
    return dict(dim=dim, seed=seed, history=histories, ratings=ratings, feedback=feedback,
                queries=queries, order_check=order_check)


class WriterFeatures:
    def __init__(self, reader, worlds):
        texts = [x for w in worlds
                 for x in ([r["text"] for r in w["history"]] + [x for r in w["queries"] for x in r["texts"]]
                           + [x for flow in w["feedback"] for x in flow])]
        self.reader = reader
        self.bank = reader.cached_capture(texts)

    def pack(self, texts):
        x, m = self.reader.tensor_turn([self.bank[t] for t in texts])
        return tuple(h.to(self.reader.device) for h in x), m

    def mean(self, worlds):
        stories = list(dict.fromkeys(r["text"] for w in worlds for r in w["history"]))
        totals = None
        count = 0
        for group in B.old.chunks(stories, 16):
            h, mask = self.pack(group)
            subtotal = torch.stack([(O.unit(x) * mask[...,None]).sum((0,1), dtype=torch.float64) for x in h])
            totals = subtotal if totals is None else totals + subtotal
            count += int(mask.sum())
        return (totals/count).float(), count


def encode_world(op, cache, world):
    history = [r["text"] for r in world["history"]]
    options = [x for record in world["queries"] for x in record["texts"]]
    x, mx = cache.pack(history + options)
    # One vectorized encoding of each configuration; mirror sides share keys.
    k, null = op.key_features(x, mx)
    # Encode feedback once per distinct surface in this trajectory.
    turns = [t for stream in world["feedback"] for t in stream]
    unique = list(dict.fromkeys(turns))
    positions = {t:i for i,t in enumerate(unique)}
    y, my = cache.pack(unique)
    pooled, value = op.feedback_features(y, my)
    ix = torch.tensor([positions[t] for t in turns], device=k.device)
    pooled, value = pooled[ix], value[ix]
    t = len(history)
    eta, rho = op.rates(k[:t].repeat(2,1,1,1), pooled)
    return dict(history=k[:t], questions=k[t:], null=null[:t], value=value.reshape(2,t,*value.shape[1:]),
                eta=eta.reshape(2,t,*eta.shape[1:]), rho=rho)


def writer_rollout(op, f, dtype=torch.bfloat16):
    state = op.initial(2, f["history"].device, dtype)
    deltas = []
    for t, k in enumerate(f["history"]):
        new = op.update_encoded(state,k.expand(2,-1,-1,-1),f["value"][:,t],f["eta"][:,t],f["rho"])
        deltas.append((new.detach().float()-state.detach().float()).flatten(-3).norm(dim=-1).mean(0))
        state = new
    keys = f["questions"]
    readout = op.read_keys(state.repeat_interleave(len(keys),dim=0),keys.repeat(2,1,1,1))
    return state, readout, torch.stack(deltas).mean(0)


def writer_loss(op, cache, world):
    enc = encode_world(op, cache, world)
    _, e, _ = writer_rollout(op, enc)
    device = e.device
    y = torch.tensor([r["target"] for r in world["queries"]],dtype=torch.float32,device=device)
    target = torch.stack((y,-y)).flatten() / B.RATING_SCALE
    prediction = op.predict(e).float()
    values = torch.tensor(world["ratings"], dtype=torch.float32, device=device) / B.RATING_SCALE
    feedback = torch.stack((values,-values))
    errors = (prediction.view(-1,2).diff(dim=1) * target.view(-1,2).diff(dim=1).sign()).squeeze(-1)
    main = F.mse_loss(prediction,target) + .25*F.softplus(-errors).mean()
    main = main + .20*F.mse_loss(op.reconstruct(enc["value"]).float(),feedback)
    bank = F.mse_loss(op.predict_per_bank(e).float(), target[:,None].expand(-1,len(O.BANKS)))
    groups = torch.tensor([r["group"] for r in world["history"]],device=device)
    keys = enc["history"][groups.argsort()].reshape(-1,8,len(O.BANKS),O.HEADS,O.WIDTH)
    keys = keys.permute(0,2,3,1,4).float()
    with torch.autocast(device.type,enabled=False):
        deviance = keys @ keys.transpose(-1,-2) - torch.eye(8,device=device)
        orthogonal = deviance.square().sum((-1,-2)).mean()/8
    return main,bank,orthogonal


def group_geometry(keys, groups):
    g = torch.tensor(groups,device=keys.device)
    means = torch.stack([keys[g == i].mean(0) for i in g.unique()])
    between = (means-means.mean(0)).square().sum(-1).mean(0)
    within = (keys-means[g]).square().sum(-1).mean(0)
    key = keys.permute(1,2,0,3)
    gram = (key @ key.transpose(-1,-2)).abs()
    offdiag = ~torch.eye(len(g),device=g.device,dtype=torch.bool)
    same = g[:,None]==g[None]
    return dict(R_group=between/(within+1e-8) if len(means)>1 else None,
                intragroup_abs_gram=gram[...,same & offdiag].mean(-1),
                intergroup_abs_gram=gram[...,~same].mean(-1) if len(means)>1 else None)


@torch.no_grad()
def writer_eval(op, cache, worlds, gradients):
    dimensions = defaultdict(list)
    evidence = []
    for world in worlds:
        enc = encode_world(op,cache,world)
        _, readout, update_norm = writer_rollout(op,enc)
        pred = op.predict(readout).view(2,-1,2)
        per_bank = op.predict_per_bank(readout)
        target = torch.tensor([r["target"] for r in world["queries"]],device=pred.device)
        truth = torch.stack((target,-target)) / B.RATING_SCALE
        element = dict(predictions=per_bank.cpu(),ratings=truth.flatten().cpu(),
                       geometry=group_geometry(enc["history"],[r["group"] for r in world["history"]]),
                       diagnostic=torch.stack([enc["eta"].mean((0,1,3,4)),enc["null"].mean((0,2)),
                                                enc["value"].flatten(-2).norm(dim=-1).mean((0,1)),
                                                update_norm,op.read_diagnostics(readout)]))
        by_mode = defaultdict(list)
        for i, q in enumerate(world["queries"]):
            hits = (pred[:,i].diff(dim=-1) * truth[:,i].diff(dim=-1) > 0).flatten()
            by_mode[q["mode"]].append(hits.tolist())
            evidence.append(dict(seed=world["seed"], dim=world["dim"], mode=q["mode"], same_bag=q["same_bag"],
                                 order=q["order"], relation=q["relation"],
                                 prediction=pred[:,i].tolist(), target=truth[:,i].tolist()))
        dimensions[world["dim"]].append(dict(element,hits=by_mode))

    def metrics(items):
        hits = {k:[x for r in items for x in r["hits"][k]] for k in ("role_swap","para_rev")}
        modes = {k:dict(n=2*len(v),correct=sum(sum(x) for x in v),
                        accuracy=sum(sum(x) for x in v)/(2*len(v)),
                        pair_both=sum(all(x) for x in v)/len(v)) for k,v in hits.items()}
        y = torch.cat([r["ratings"] for r in items])
        p = torch.cat([r["predictions"] for r in items])
        r2 = 1 - (p-y[:,None]).square().sum(0)/(y-y.mean()).square().sum()
        health = dict(zip(("eta","null_mass","value_norm","delta_state_norm","readout_norm"),
                          torch.stack([r["diagnostic"] for r in items]).mean(0).tolist(),strict=True))
        health.update(grad_norm=gradients,bank_novel_R2=r2.tolist())
        geom = {}
        for key in items[0]["geometry"]:
            values = [r["geometry"][key] for r in items if r["geometry"][key] is not None]
            geom[key] = torch.stack(values).mean(0).tolist() if values else None
        return dict(modes=modes,bank_health=health,group_geometry=geom,pairs=len(items))

    return metrics([x for group in dimensions.values() for x in group]) | {
        "by_dim": {str(k):metrics(v) for k,v in dimensions.items()}, "evidence":evidence}


@torch.no_grad()
def stability(op, cache, world):
    enc = encode_world(op, cache, world)
    low = op.initial(2, enc["history"].device)
    high = op.initial(2, enc["history"].device, torch.float32)
    max_read = torch.zeros(len(O.BANKS),device=low.device)
    max_state = 0.
    zero, total, shadow = 0, 0, 0.
    finite = True
    for step in range(1024):
        i = step % len(enc["history"])
        k = enc["history"][i].expand(2,-1,-1,-1)
        args = (k,enc["value"][:,i],enc["eta"][:,i],enc["rho"])
        low,high = op.update_encoded(low,*args),op.update_encoded(high,*args)
        q = enc["questions"][step % len(enc["questions"])].expand(2,-1,-1,-1)
        lr,hr = op.read_keys(low,q),op.read_keys(high,q)
        reshaped = lr.unflatten(-1,(len(O.BANKS),-1))
        max_read = torch.maximum(max_read,reshaped.abs().amax((0,2)))
        max_state = max(max_state,float(low.abs().max()))
        shadow = max(shadow,float((lr-hr).abs().max()))
        finite = finite and bool(torch.isfinite(low).all() & torch.isfinite(high).all())
        zero += int((reshaped==0).all(-1).sum())
        total += reshaped.shape[0]*reshaped.shape[1]
    bytes_per_state = low[0].numel()*low.element_size()
    bounded = float(max_read.max()) <= 1520 and max_state <= 1520
    return dict(turns=1024,state_bytes=bytes_per_state,finite=finite,bounded=bounded,
                zero_read_rate=zero/total,pre_norm_max=max_read.tolist(),state_max_abs=max_state,
                bf16_fp32_readout_max_abs=shadow,
                bf16_fp32_state_rel_l2=float((low.float()-high).norm()/high.norm().clamp_min(1e-6)),
                passed=finite and bounded and not zero and bytes_per_state==O.STATE_BYTES)


def b_fit(reader):
    reader.memory_layers = O.UNIQUE_LAYERS
    train = [writer_world("train",8 if i<16 else 32,SEED+1000+i) for i in range(20)]
    dev = [writer_world("dev_ood",8 if i<12 else 32,SEED+2000+i) for i in range(16)]
    canon = B.E.canonical
    def surfaces(worlds):
        return {canon(x) for w in worlds for x in
                [q["text"] for q in w["history"]]+[x for q in w["queries"] for x in q["texts"]]}
    train_s, dev_s = surfaces(train), surfaces(dev)
    exam = read(SOURCE / B.PUBLIC)
    sealed = {canon(x) for r in exam["cases"] for x in (r["q"], *r["configs"])}
    sealed.update(canon(x) for w in exam["worlds"].values() for x,_ in w)
    words = B.lexical_terms()
    check(words["train"].isdisjoint(words["dev_ood"]) and (train_s|dev_s).isdisjoint(sealed)
          and train_s.isdisjoint(dev_s), "writer overlap")
    train_form = {r["relation"] for w in train for r in w["queries"]}
    dev_form = {r["relation"] for w in dev for r in w["queries"]}
    check(train_form.isdisjoint(dev_form) and all(len(v)==len(set(map(tuple,v))) for
          w in train+dev for v in w["order_check"]), "relationship or order intersection")
    cache = WriterFeatures(reader, train)
    mu, tokens = cache.mean(train)
    torch.manual_seed(SEED+3000)
    op = O.ExperienceOperator65c(mu.cpu()).to(reader.device)
    mu_hash = lambda: hashlib.sha256(op.train_mean.detach().cpu().numpy().tobytes()).hexdigest()
    mean_hash = mu_hash()
    optimizer = B.optimizer_for(op, lr=4e-4)
    curve, gradients = [], []
    rng = random.Random(SEED+77)
    seq = list(range(len(train)))
    for step in range(320):
        if step % len(seq) == 0:
            rng.shuffle(seq)
        i = seq[step % len(seq)]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            main,bank,orthogonal = writer_loss(op,cache,train[i])
        (main+.25*bank+.02*orthogonal).backward()
        if (step+1) % 20 == 0:
            gradients.append(op.grad_norm_per_bank())
        norm = B.gradient_step(op,optimizer)
        if (step+1) % 20 == 0:
            curve.append(dict(step=step+1,main=float(main.detach()),bank=float(bank.detach()),
                              orthogonal=float(orthogonal.detach()),grad_norm=norm))
        if (step+1) % 80 == 0:
            print(f"B writer {step+1}/320",flush=True)
    check(mu_hash() == mean_hash, "fixed training center drift")
    op.eval().requires_grad_(False)
    check(all(bool(bank.has_mu) for bank in op.banks),"missing trained product mean")
    product_means = [bank.running_mu.detach().clone() for bank in op.banks]
    product_hash = lambda: hashlib.sha256(torch.stack([b.running_mu for b in op.banks])
                                          .detach().cpu().numpy().tobytes()).hexdigest()
    post_hash = product_hash()
    g = [statistics.fmean(x) for x in zip(*gradients,strict=True)]
    fit_result = writer_eval(op,cache,train,g)
    stable = stability(op,cache,train[0])
    dev_cache = WriterFeatures(reader,dev)
    dev_result = writer_eval(op,dev_cache,dev,g)
    check(post_hash == product_hash(),"product mean changed in evaluation")
    try:
        for bank in op.banks:
            bank.running_mu.zero_()
        center_off = writer_eval(op,dev_cache,dev,g)
    finally:
        for bank,center in zip(op.banks,product_means,strict=True):
            bank.running_mu.copy_(center)
    check(post_hash == product_hash(),"diagnostic center restore")
    v1 = read(V1/"b_fit.json")["dev_ood"]
    def compare(before, after):
        old = before["bank_health"]["bank_novel_R2"]
        new = after["bank_health"]["bank_novel_R2"]
        # v1 supplied group Gram on d=32 only.
        old_gram = [statistics.fmean(row) for row in before["group_geometry"]["intragroup_abs_gram"]]
        new_gram = [statistics.fmean(row) for row in after["group_geometry"]["intragroup_abs_gram"]]
        return dict(bank_novel_R2=dict(before=old,after=new,delta=[b-a for a,b in zip(old,new,strict=True)]),
                    intragroup_abs_gram=dict(before=old_gram,after=new_gram,
                                           delta=[b-a for a,b in zip(old_gram,new_gram,strict=True)]))
    comparisons = dict(v1_vs_v2=dict(scope="pooled R2; d32 Gram; training mix and loss also changed",
                                     **compare(v1,dev_result|{"group_geometry":dev_result["by_dim"]["32"]["group_geometry"]})),
                       center_off_vs_on={k:compare(center_off["by_dim"][k],dev_result["by_dim"][k])
                                         for k in ("8","32")})
    b_gates = dict(fit_role_swap=fit_result["modes"]["role_swap"]["accuracy"] >= .90,
                   fit_para_rev=fit_result["modes"]["para_rev"]["accuracy"] >= .80,
                   transfer_role_swap=dev_result["modes"]["role_swap"]["accuracy"] >= .70,
                   transfer_para_rev=dev_result["modes"]["para_rev"]["accuracy"] >= .70,
                   stability=stable["passed"])
    save_weights(RUN/"operator.safetensors", {"operator":op})
    save(RUN/"b_fit.json",dict(banks=O.BANKS, unique_layers=O.UNIQUE_LAYERS,
         state_bytes=O.STATE_BYTES, train_pairs=len(train), train_d32_pairs=4,dev_pairs=len(dev), dev_d32_pairs=4,
         train_mean=dict(tokens=tokens,sha256=mean_hash, unchanged=True),
         leakage=dict(violations=0,train_surfaces=len(train_s),dev_surfaces=len(dev_s),
                      examined_sealed_surfaces=len(sealed),historical_lexicon="sealed 65b train and dev_ood",
                      independent_orders=True, train_forms=sorted(train_form),dev_forms=sorted(dev_form)),
         training=dict(steps=320,bank_aux_weight=.25,orthogonal_weight=.02,curve=curve),
         product_center=dict(sha256=post_hash,eval_unchanged=True,norms=[x.norm(dim=-1).mean().item() for x in product_means]),
         fit=fit_result, dev_ood=dev_result, center_off_comparison=comparisons,
         stability=stable, gates=b_gates, step1b_pass=all(b_gates.values())))


def phase(name):
    start = time.perf_counter()
    protocol = read(RUN/"protocol.json")
    check(protocol["gate_code"] == sha(Path(__file__)) and protocol["operator_code"] == sha(Path(O.__file__)),
          "code changed after prepare")
    check(not any((RUN/f).exists() for f in (*FILES[name],name+".done.json")), "overwrite refused")
    blocked = guard(name)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    reader = B.Reader()
    action = dict(a_fit=a_fit,a_eval=a_eval,a_cold=a_cold,b_fit=b_fit)
    action[name](reader)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()/2**30
    base = reader.verify()
    check(base == reader.base_before == B.BASE, "base changed")
    check(peak <= 11.5, f"{name}: peak {peak:.3f} GiB")
    report = dict(phase=name,pid=os.getpid(),blocked_probes=blocked,base_before=reader.base_before,
                  base_after=base,peak_gib=peak,oom=0,seconds=time.perf_counter()-start)
    save(RUN/f"{name}.done.json", report)
    print(f"{name} {report['seconds']:.1f}s peak={peak:.3f} GiB blocked={blocked}",flush=True)


def verify_parity():
    original = read(RUN/"a_eval.json")["hot"]
    cold = read(RUN/"a_cold.json")
    hot_t, cold_t = (load_file(RUN/f"{name}.safetensors") for name in ("hot","cold"))
    check(len(original) == 12 and len(hot_t) == 24 and original == cold
          and set(hot_t) == set(cold_t), "wrong number of hot/cold cases or changed tokens")
    maximum = max(float((v.float() - cold_t[k].float()).abs().max()) for k,v in hot_t.items())
    check(maximum == 0 and all(torch.equal(v.view(torch.int16),cold_t[k].view(torch.int16))
                               for k,v in hot_t.items()), "hot/cold full-vocab mismatch")
    return dict(cases=6, per_wire=6, full_vocab_vectors=24, max_abs=maximum, exact_tokens=True,
                zero_max_abs=0.0)


def collect():
    device_reports = {}
    previous = {}
    audit_files = {"protocol.json", "gate_summary.json"}
    for name in FILES:
        manifest = RUN/f"{name}.manifest.json"
        check(manifest.exists(),f"missing {name} manifest")
        m = read(manifest)
        check(m["phase"] == name and m["previous"] == previous and m["pid"] not in
              {r["pid"] for r in device_reports.values()} and m["base_before"] == m["base_after"] == B.BASE,
              f"manifest {name} PID/chain/base")
        check(m["oom"] == 0 and m["peak_gib"] <= 11.5 and m["blocked_probes"] >= 4, "runtime contract")
        check(set(m["files"]) == set(FILES[name]) and all(sha(RUN/f) == h for f,h in m["files"].items()),
              "output hash mismatch")
        audit_files.update((manifest.name,*m["files"]))
        device_reports[name] = m
        previous[name] = sha(manifest)
    check({p.name for p in RUN.iterdir()} <= audit_files, "unsealed files")
    return device_reports


def summary(elapsed):
    devices = collect()
    ae, af, bf = [read(RUN/f"{name}.json") for name in ("a_eval","a_fit","b_fit")]
    wires = score_a(ae["evidence"])
    check(wires == ae["scored"] and ae["leakage"]["violations"] == bf["leakage"]["violations"] == 0,
          "summary and leakage replay")
    check(set(af["layer_scan"]) == {"16","18","20"},"missing candidate layers")
    for a in af["layer_scan"].values():
        check(a["steps"]==600 and a["sampled"]==dict(small_diff=200,middle_diff=200,large_diff=200)
              and a["mode_counts"]==dict(reverse=330,swap=120,abstain=90,taboo=60),"scalar sampling contract")
    check(af["selected_layer"] == int(min(af["layer_scan"],
          key=lambda k:(af["layer_scan"][k]["dev_loss"],int(k)))) == ae["selected_layer"] == af["axis"]["layer"],
          "dev selection and test layer mismatch")
    check(af["axis"]["steps"]==240 and ae["counts"] == dict(
          forward=128,C1_reverse=64,C2_abstain=64,C3_taboo=64,swap=64,unrelated=16),"axis or exam counts")
    check(bf["training"]["steps"]==320 and bf["product_center"]["eval_unchanged"],"writer controls")
    parity = verify_parity()
    passed = any(wires[n]["all_gates"] for n in O.ProjectorV2.MODES)
    time_a = sum(devices[n]["seconds"] for n in ("a_fit","a_eval","a_cold"))
    return dict(step1a_pass=passed,step1b_pass=bf["step1b_pass"],decision="GO" if passed and bf["step1b_pass"]
                else "NO-GO", gpu_peak_gib=max(x["peak_gib"] for x in devices.values()), oom=0,colab_cu=0,
                elapsed_seconds=elapsed, phases=devices,zero_max_abs=parity["zero_max_abs"],hot_cold=parity,
                step1a=dict(targets=A_TARGET,results=wires,sample_counts=ae["counts"],integer_ties=ae["integer_ties"],
                            strata=ae["stratification"],calibration=af["calibration"],leakage=ae["leakage"],
                            selected_layer=af["selected_layer"],selection=af["selection"],seconds=time_a,
                            within_6min=time_a<=360,cache=af["cache"],
                            layer_scan={k:{n:x for n,x in v.items() if n!="trace"} for k,v in af["layer_scan"].items()},
                            axis={k:v for k,v in af["axis"].items() if k!="trace"},
                            sample_scope="128 ordinary + 192 complete counterfactuals + 64 swaps + 16 unrelated"),
                step1b={k:v for k,v in bf.items() if k not in ("fit","dev_ood")} |
                       {k:{n:x for n,x in bf[k].items() if n!="evidence"} for k in ("fit","dev_ood")})


def verdict(report):
    print(f"65C_GATE_V2_RESULT {report['decision']} step1a_pass={report['step1a_pass']} "
          f"step1b_pass={report['step1b_pass']} hot/cold=6/6 max_abs={report['hot_cold']['max_abs']} "
          f"zero_max_abs={report['zero_max_abs']} elapsed={report['elapsed_seconds']:.1f}s "
          f"peak={report['gpu_peak_gib']:.3f}GiB OOM=0 Colab_CU=0",flush=True)


def main():
    global RUN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path)
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--phase",choices=tuple(FILES),help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.run_dir is not None:
        RUN = (ROOT/args.run_dir).resolve()
        check(RUN.parent==CACHE.parent.resolve() and RUN.name.startswith("4B-65c-gate-v2"),
              "the v2 gate only writes its own cache run directories")
    if args.phase:
        phase(args.phase)
        return
    start = time.perf_counter()
    source = seals()
    if args.audit:
        check(source == read(RUN/"protocol.json"),"upstream fingerprint")
        report = read(RUN/"gate_summary.json")
        check(summary(report["elapsed_seconds"]) == report,"read-only summary replay")
        verdict(report)
        return
    RUN.mkdir()
    save(RUN/"protocol.json",source)
    previous = {}
    for name in FILES:
        remaining = LIMIT-(time.perf_counter()-start)
        check(remaining>0,"15 minute time limit")
        subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),
                        "--run-dir",str(RUN),"--phase",name],cwd=ROOT,check=True,timeout=remaining)
        done = RUN/f"{name}.done.json"
        manifest = RUN/f"{name}.manifest.json"
        save(manifest,read(done)|{"files":{f:sha(RUN/f) for f in FILES[name]}, "previous":previous})
        done.unlink()
        previous[name] = sha(manifest)
    check(seals() == source,"frozen source changed")
    elapsed = time.perf_counter()-start
    check(elapsed <= LIMIT, "15 minute wall limit")
    checked = summary(elapsed)
    save(RUN/"gate_summary.json",checked)
    verdict(checked)


if __name__ == "__main__":
    main()
