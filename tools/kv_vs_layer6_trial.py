"""Experiment 58: zero-training residual and extra-attention recall."""

import argparse
from contextlib import contextmanager, nullcontext
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "Qwen3-4B"
RUN = ROOT / "experiments" / "runs" / "kv-vs-layer6-01"
SEED, BOOT_SEED, BOOT_DRAWS = 580643, 580644, 10000
WIDTH, GENERATE, BATCH = 56, 14, 12
MARK = "\n交接资料结束。"
PLACEHOLDER = "<MEMTEXT>"
SYSTEM = "你会读到一份交接资料。随后根据资料回答具体问题，只写原文中的所问名称。资料不足就写未知。"
QUESTIONS = {
    "road": ("哪条支路已经确认能通行？", "约定在哪个亭子会合？"),
    "stock": ("交接的展品存在哪个柜位？", "这次交接的经手人叫什么？"),
    "preference": ("订户确定使用的版式叫什么？", "收件时采用哪个昵称？"),
}
FORMS = {
    "road": ("今早确认能走的是{a}，集合地点是{b}。", "集合亭名称为{b}；准许通行的支路名为{a}。", "你从{a}走过来就行。我们在{b}碰面。"),
    "stock": ("这件展品已入柜，柜位名是{a}。经手人叫{b}。", "经手人{b}登记完毕，展品已存入{a}。", "核对展品交接：存放柜为{a}，办理交接的是{b}。"),
    "preference": ("订户确认将{a}作为固定版式，收件昵称是{b}。", "寄送请写{b}这个昵称，版面长期用{a}。", "两项都已确认：收件叫{b}，订阅版式用{a}。"),
}
SUFFIX = {"road": ("径", "亭"), "stock": ("柜", "生"), "preference": ("版", "客")}
ALL_LAYERS = list(range(1, 37))
ARMS = {
    "l6_full": ("residual", "full", 56, [6]),
    "l6_last16": ("residual", "last", 16, [6]),
    "l6_int8": ("residual", "int8", 56, [6]),
    **{f"l6_seg{k}": ("residual", "segmean", k, [6]) for k in (16, 8, 4)},
    "kv_all_full": ("kv", "full", 56, ALL_LAYERS),
    **{f"kv_all_seg{k}": ("kv", "segmean", k, ALL_LAYERS) for k in (16, 8, 4, 2)},
    "kv_5l_seg14": ("kv", "segmean", 14, [6, 12, 18, 24, 30]),
    "kv_l6_seg10": ("kv", "segmean", 10, [6]),
}
COMPARISONS = {
    "full": ("kv_all_full", "l6_full"),
    **{f"same_slots_{k}": (f"kv_all_seg{k}", f"l6_seg{k}") for k in (16, 8, 4)},
    "near_280kb_sparse": ("kv_5l_seg14", "l6_full"),
    "near_280kb_dense": ("kv_all_seg2", "l6_full"),
    "dense_vs_sparse": ("kv_all_seg2", "kv_5l_seg14"),
    "near_40kb": ("kv_l6_seg10", "l6_seg8"),
}
REFERENCES = ("full_text", "full_text_donor", "blank", "blank_l6", "blank_kv")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def emit(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def material():
    rng = random.Random(SEED)
    stems = [a + b for a in "砚棱遥鹤镜昼泉梧拓汀微峤" for b in "澜羽洛沙岚弦潮桥烛屿川原"]
    rng.shuffle(stems)
    records, questions = [], []
    for domain, forms in FORMS.items():
        for pair in range(12):
            for _ in range(2):
                row = len(records)
                names = [stems.pop() + end for end in SUFFIX[domain]]
                records.append(dict(domain=domain, pair=pair, names=names,
                                    body=forms[pair % 3].format(a=names[0], b=names[1])))
                questions.extend(dict(row=row, donor=row ^ 1, field=field, question=q)
                                 for field, q in enumerate(QUESTIONS[domain]))
    return records, questions


def prepare(root):
    from record_activation_trial import material as old38
    from record_layer_transfer import material as old39

    records, jobs = material()
    prior = {name for r in old38() + old39() for name in r["values"]}
    new = {name for r in records for name in r["names"]}
    assert len(records) == 72 and len(jobs) == len(new) == 144 and not new & prior
    assert all(name not in j["question"] for name in new for j in jobs)
    hashes = {}
    manifest = MODEL / "SHA256SUMS.txt"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, filename = line.split("  ", 1)
        if digest(MODEL / filename) != expected:
            raise ValueError(f"Model integrity failure: {filename}")
        hashes[filename] = expected
    config = read(MODEL / "config.json")
    assert [config[key] for key in ("num_hidden_layers", "num_key_value_heads", "head_dim", "hidden_size")] == [36, 8, 128, 2560]
    assert not config["use_sliding_window"] and config["rope_scaling"] is None
    versions = {name: version(name) for name in ("transformers", "torch", "safetensors", "accelerate", "tokenizers")}
    assert versions["transformers"] == "4.57.6"
    root.mkdir(parents=True, exist_ok=False)
    private, public = root / "private", root / "cold_input"
    private.mkdir()
    public.mkdir()
    protocol = dict(
        experiment=58, revision="1cfa9a7208912126459214e8b04321603b3df60c",
        checkpoint="Qwen/Qwen3-4B", license="Apache-2.0",
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        model_manifest_sha256=digest(manifest), model_files=hashes, model_config=config,
        script_sha256={name: digest(ROOT / "tools" / name) for name in
                       ("kv_vs_layer6_trial.py", "audit_kv_vs_layer6.py", "record_activation_trial.py", "record_layer_transfer.py")},
        python=sys.version, os=platform.platform(), versions=versions,
        seed=SEED, bootstrap_seed=BOOT_SEED, bootstrap_draws=BOOT_DRAWS, arms=ARMS,
        comparisons=COMPARISONS, references=REFERENCES, records=72, queries=144, pairs_per_domain=12,
        domains=list(FORMS), batch=BATCH, greedy_max_new_tokens=GENERATE, thinking=False,
        prefill_slots=WIDTH, parameter_updates=0, dtype="BF16", attention="SDPA",
        prompt=dict(system=SYSTEM, mark=MARK, questions=QUESTIONS, left_fill="·"),
        layout="Every read uses a new native DynamicCache. Residual replaces selected outputs of the sixth decoder block at prefill. KV appends only to attention inputs, in addition to ordinary blank-token KV, visible from the first token after the 56-slot record. Capture K after k_norm and before RoPE; V after projection. For selected absolute positions, apply RoPE exactly once after loading. Retain existing native mask, equivalently construct its causal part when SDPA elides it. Full state contains record-only unrotated K and V, not a serialized live prompt cache.",
        compression="Only body tokens and closing marker enter segmean. Boundaries floor(j*valid/K); each nonempty segment averages in FP32 then rounds to BF16. Placement uses floor((start+stop-1)/2) absolute record offsets. Full/last positions implicit. Residual int8 uses symmetric per-token quantization and FP16 scale over all 56 positions. No future questions used.",
        cold_boundary="write reads private/write_records.json only. cold gets only cold_input/queries.json plus one arm's safetensors at a time; Python open guard excludes other run paths except its own explicit outputs. Separate reference process re-encodes a fixed hot subset in memory before seeing questions, and separately produces full-text own/donor. Score joins private truth after generation.",
        hot="For each domain test first batch (12 records, field 0) on all memory arms own/donor. Compare continuation token IDs up to and including EOS, or all tokens at cap.",
        exact="Strip surrounding whitespace, quotes, and terminal punctuation; exact requires the entire remaining string to equal the indexed name. Both fields must pass per record. Literal substring only diagnostic.",
        gates=dict(per_domain_both_min=18, require_full_text_both_min=18, require_donor_both_min=18,
                   bootstrap_lower_vs_matching_blank_strictly_above=0, blank_exact_max=0,
                   require_blank_token_parity=True, hot_token_parity=1.0,
                   compression_preservation_max_lost_both_per_domain=2),
        intervals="Stratified by domain for pooled estimates. Resample 12 fixed wording donor pairs within each domain; pair means keep both records together. 2.5/97.5 percentile rank with floor over 10,000 draws.",
        size="Payload counts tensors including indexes/scale. Actual disk bytes include safetensors header divided across 72 rows; source uses per-record raw UTF-8 bytes.",
        timing="CUDA synchronization and reset peaks per span. Per-arm cold read includes load_file and both own/donor calls; model load separate. Shared write capture and per-arm encoding/save measured separately. Allocated and reserved VRAM reported.",
    )
    emit(root / "protocol.json", protocol)
    emit(private / "write_records.json", [r["body"] for r in records])
    emit(private / "truth.json", records)
    emit(public / "queries.json", jobs)
    emit(root / "inputs.json", {str(p.relative_to(root)): digest(p) for p in
                                (root / "protocol.json", private / "write_records.json", private / "truth.json", public / "queries.json")})
    print("Protocol and input fingerprints locked", flush=True)


def gpu_libraries():
    global torch, DynamicCache, apply_rotary_pos_emb, load_file, save_file, AutoModelForCausalLM, AutoTokenizer
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", CUDA_CACHE_DISABLE="1")
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    torch.set_num_threads(2)
    assert torch.cuda.is_bf16_supported(including_emulation=False)


def start_span():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return perf_counter()


def span(start):
    torch.cuda.synchronize()
    return dict(seconds=perf_counter() - start, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def init():
    started = start_span()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa",
        use_safetensors=True, local_files_only=True,
    ).eval().requires_grad_(False)
    assert all(p.device == torch.device("cuda:0") and p.dtype == torch.bfloat16 and not p.requires_grad
               for p in model.parameters())
    assert len(model.model.layers) == 36
    info = span(started)
    info.update(parameters=sum(p.numel() for p in model.parameters()), device=torch.cuda.get_device_name(),
                cuda=torch.version.cuda, bf16=True)
    return model, tokenizer, info


def envelope(tokenizer, question):
    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": PLACEHOLDER + MARK + "\n" + question}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    head, tail = text.split(PLACEHOLDER)
    assert tail.startswith(MARK)
    encode = tokenizer.encode
    return encode(head, add_special_tokens=False), encode(tail[len(MARK):], add_special_tokens=False)


def block(tokenizer, body):
    fill = tokenizer.encode("·", add_special_tokens=False)
    valid = tokenizer.encode(body, add_special_tokens=False) + tokenizer.encode(MARK, add_special_tokens=False)
    assert len(fill) == 1 and len(valid) <= WIDTH
    return fill * (WIDTH - len(valid)) + valid, len(valid)


@contextmanager
def capture_hooks(model, context, start):
    hooks = []

    def capture(name, transform):
        def hook(_module, _args, out):
            context[name] = transform(out[:, start:]).contiguous().cpu()
        return hook

    hooks.append(model.model.layers[5].register_forward_hook(capture("residual", lambda t: t)))
    for level, layer in enumerate(model.model.layers, 1):
        hooks.append(layer.self_attn.k_norm.register_forward_hook(capture((level, "key"), lambda t: t.transpose(1, 2))))
        hooks.append(layer.self_attn.v_proj.register_forward_hook(
            capture((level, "value"), lambda t: t.unflatten(-1, (8, 128)).transpose(1, 2))))
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


def rotate(model, key, positions):
    cos, sin = model.model.rotary_emb(key, positions)
    return apply_rotary_pos_emb(key, key, cos, sin)[1]


def capture(model, tokenizer, bodies):
    head, _ = envelope(tokenizer, "")
    tokens, lengths = zip(*(block(tokenizer, body) for body in bodies), strict=True)
    hidden, all_keys, all_values = [], [], []
    context = {}
    started = start_span()
    with torch.inference_mode(), capture_hooks(model, context, len(head)):
        for begin in range(0, len(tokens), BATCH):
            subset = tokens[begin:begin + BATCH]
            encoded = torch.tensor([head + tok for tok in subset], device="cuda")
            native = model.model(input_ids=encoded, use_cache=begin == 0)
            if begin == 0:
                pos = torch.arange(len(head), len(head) + WIDTH, device="cuda").unsqueeze(0)
                for level in ALL_LAYERS:
                    cached = native.past_key_values.layers[level - 1]
                    assert torch.equal(rotate(model, context[level, "key"].cuda(), pos), cached.keys[:, :, -WIDTH:])
                    assert torch.equal(context[level, "value"].cuda(), cached.values[:, :, -WIDTH:])
            hidden.append(context["residual"])
            all_keys.append(torch.stack([context[level, "key"] for level in ALL_LAYERS], dim=1))
            all_values.append(torch.stack([context[level, "value"] for level in ALL_LAYERS], dim=1))
            context.clear()
            del native
    return dict(residual=torch.cat(hidden), key=torch.cat(all_keys), value=torch.cat(all_values)), lengths, span(started)


def segments(length, k):
    assert length >= k, (length, k)
    boundaries = [WIDTH - length + j * length // k for j in range(k + 1)]
    return list(zip(boundaries[:-1], boundaries[1:], strict=True))


def encode_state(bank, lengths, arm):
    kind, codec, count, layers = ARMS[arm]
    data = {"residual": bank["residual"]} if kind == "residual" else {
        field: bank[field][:, [level - 1 for level in layers]] for field in ("key", "value")}
    if codec == "int8":
        residual = data["residual"].float()
        scale = (residual.abs().amax(dim=-1, keepdim=True) / 127).clamp_min(2**-24).half()
        return dict(codes=(residual / scale).round().clamp(-127, 127).to(torch.int8), scale=scale)
    if codec == "segmean":
        windows = [segments(length, count) for length in lengths]
        compressed = {
            field: torch.stack([torch.stack([row[..., a:b, :].float().mean(dim=-2).bfloat16()
                                           for a, b in partition], dim=-2)
                                for row, partition in zip(values, windows, strict=True)])
            for field, values in data.items()
        }
        compressed["positions"] = torch.tensor([[(a + b - 1) // 2 for a, b in partition]
                                                for partition in windows], dtype=torch.int16)
        return compressed
    return {field: values[..., -count:, :].contiguous() for field, values in data.items()}


def write(root):
    public = root / "cold_input"
    bodies = read(root / "private" / "write_records.json")
    wall = perf_counter()
    model, tokenizer, load = init()
    bank, lengths, capture_runtime = capture(model, tokenizer, bodies)
    runtime = {}
    for arm in ARMS:
        started = start_span()
        tensors = encode_state(bank, lengths, arm)
        path = public / (arm + ".safetensors")
        assert not path.exists()
        save_file(tensors, path)
        runtime[arm] = dict(**span(started), sha256=digest(path), file_bytes=path.stat().st_size,
                            payload_bytes=sum(t.numel() * t.element_size() for t in tensors.values()))
        print("wrote", arm, flush=True)
    emit(root / "write_runtime.json", dict(pid=os.getpid(), wall_seconds=perf_counter() - wall,
                                         model_load=load, capture=capture_runtime, arms=runtime,
                                         valid_token_lengths=lengths, full_rope_native_exact_layers=36))


@contextmanager
def residual_hook(model, start, positions=None, memory=None):
    used = False

    def patch(_module, _args, out):
        nonlocal used
        if used or memory is None:
            return out
        used = True
        updated = out.clone()
        updated[torch.arange(out.shape[0], device=out.device)[:, None], positions + start] = memory
        return updated

    handle = model.model.layers[5].register_forward_hook(patch)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def extra_cache(model, end, extras):
    class ExtraCache(DynamicCache):
        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            keys, vals = super().update(key_states, value_states, layer_idx, cache_kwargs)
            if layer_idx in extras:
                memory_key, memory_value = extras[layer_idx]
                return torch.cat((keys, memory_key), dim=-2), torch.cat((vals, memory_value), dim=-2)
            return keys, vals

    cache = ExtraCache(config=model.config)

    def extend_mask(module, args, kwargs):
        if module.layer_idx not in extras:
            return args, kwargs
        pos = kwargs["cache_position"]
        ordinary = cache.get_seq_length(module.layer_idx) + pos.numel()
        mask = kwargs["attention_mask"]
        if mask is None:
            mask = (torch.arange(ordinary, device=pos.device) <= pos[:, None])[None, None]
        assert mask.dtype == torch.bool and mask.shape[-1] == ordinary
        n_slots = extras[module.layer_idx][0].shape[-2]
        visible = (pos >= end)[None, None, :, None].expand(*mask.shape[:-1], n_slots)
        kwargs["attention_mask"] = torch.cat((mask, visible), dim=-1)
        return args, kwargs

    levels = extras.keys() if extras else (5,)
    handles = [model.model.layers[i].self_attn.register_forward_pre_hook(extend_mask, with_kwargs=True)
               for i in levels]
    try:
        yield cache
    finally:
        for handle in handles:
            handle.remove()


def bind_memory(model, start, rows, arm, state):
    if arm == "blank_l6":
        return residual_hook(model, start)
    if arm == "blank_kv":
        return extra_cache(model, start + WIDTH, {})
    if state is None:
        return nullcontext()
    kind, codec, count, layers = ARMS[arm]
    positions = (state["positions"][rows].cuda().long() if "positions" in state else
                 torch.arange(WIDTH - count, WIDTH, device="cuda").expand(len(rows), count))
    if kind == "residual":
        if codec == "int8":
            memory = (state["codes"][rows].cuda().float() * state["scale"][rows].cuda()).bfloat16()
        else:
            memory = state["residual"][rows].cuda()
        return residual_hook(model, start, positions, memory)
    keys, values = state["key"][rows].cuda(), state["value"][rows].cuda()
    return extra_cache(model, start + WIDTH, {
        level - 1: (rotate(model, keys[:, j], positions + start), values[:, j])
        for j, level in enumerate(layers)})


def batches(jobs, hot=False):
    groups = {}
    for i, job in enumerate(jobs):
        groups.setdefault(job["question"], []).append((i, job))
    assert len(groups) == 6 and all(len(g) == 24 for g in groups.values())
    for group in groups.values():
        if hot and group[0][1]["field"] != 0:
            continue
        limit = BATCH if hot else len(group)
        for i in range(0, limit, BATCH):
            yield group[i:i + BATCH]


def answer(model, tokenizer, jobs, arm, state=None, donor=False, bodies=None, hot=False):
    answers = {}
    eos = model.generation_config.eos_token_id
    eos = torch.tensor(eos, device="cuda")
    with torch.inference_mode():
        for batch in batches(jobs, hot):
            head, tail = envelope(tokenizer, batch[0][1]["question"])
            rows = [job["donor" if donor else "row"] for _, job in batch]
            seqs = [head + block(tokenizer, "" if bodies is None else bodies[row])[0] + tail for row in rows]
            current = torch.tensor(seqs, device="cuda")
            tokens = []
            done = torch.zeros(len(rows), dtype=torch.bool, device="cuda")
            with bind_memory(model, len(head), rows, arm, state) as cache:
                for _ in range(GENERATE):
                    out = model(input_ids=current, past_key_values=cache, use_cache=True, logits_to_keep=1)
                    cache = out.past_key_values
                    current = out.logits[:, -1].argmax(dim=-1, keepdim=True)
                    tokens.append(current)
                    done |= torch.isin(current[:, 0], eos)
                    if bool(done.all()):
                        break
            for (index, _), ids in zip(batch, torch.cat(tokens, dim=1).tolist(), strict=True):
                eos_list = model.generation_config.eos_token_id
                end = next((i + 1 for i, tok in enumerate(ids) if tok in eos_list), len(ids))
                ids = ids[:end]
                answers[str(index)] = {"ids": ids, "text": tokenizer.decode(ids, skip_special_tokens=True).strip()}
    return answers


def cold_guard(root):
    paths = {root / "protocol.json", root / "cold_input" / "queries.json", root / "cold_runtime.json"}
    paths.update(root / "cold_input" / (arm + ".safetensors") for arm in ARMS)
    paths.update(root / "cold_outputs" / (arm + ".json") for arm in (*ARMS, *REFERENCES[2:]))
    anchor = os.path.normcase(str(root)) + os.sep
    permit = {os.path.normcase(str(path)) for path in paths}

    def guard(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
            if path.startswith(anchor) and path not in permit:
                raise PermissionError(f"Cold run disallowed path: {path}")
    sys.addaudithook(guard)


def cold(root):
    cold_guard(root)
    jobs = read(root / "cold_input" / "queries.json")
    assert all(set(j) == {"row", "donor", "field", "question"} for j in jobs)
    wall = perf_counter()
    model, tokenizer, load = init()
    output = root / "cold_outputs"
    output.mkdir(exist_ok=False)
    runtime = {}
    for arm in (*REFERENCES[2:], *ARMS):
        start = start_span()
        disk_started = perf_counter()
        state = load_file(root / "cold_input" / (arm + ".safetensors")) if arm in ARMS else None
        disk = perf_counter() - disk_started
        own = answer(model, tokenizer, jobs, arm, state)
        swapped = answer(model, tokenizer, jobs, arm, state, donor=True) if state is not None else None
        runtime[arm] = dict(**span(start), load_seconds=disk, queries=len(own) + len(swapped or {}))
        emit(output / (arm + ".json"), dict(own=own, donor=swapped))
        print("cold", arm, round(runtime[arm]["seconds"], 2), flush=True)
    emit(root / "cold_runtime.json", dict(pid=os.getpid(), wall_seconds=perf_counter() - wall,
                                        model_load=load, arms=runtime))


def reference(root):
    wall = perf_counter()
    model, tokenizer, load = init()
    bodies = read(root / "private" / "write_records.json")
    bank, lengths, _ = capture(model, tokenizer, bodies)
    jobs = read(root / "cold_input" / "queries.json")
    start = start_span()
    own = answer(model, tokenizer, jobs, "full_text", bodies=bodies)
    donor = answer(model, tokenizer, jobs, "full_text", donor=True, bodies=bodies)
    full_runtime = dict(**span(start), queries=len(own) + len(donor))
    emit(root / "full_text.json", dict(own=own, donor=donor))
    hot = {}
    for arm in ARMS:
        state = encode_state(bank, lengths, arm)
        hot[arm] = dict(own=answer(model, tokenizer, jobs, arm, state, hot=True),
                        donor=answer(model, tokenizer, jobs, arm, state, donor=True, hot=True))
        print("hot", arm, flush=True)
    emit(root / "hot.json", hot)
    emit(root / "reference_runtime.json", dict(pid=os.getpid(), full_text=full_runtime,
                                             model_load=load, wall_seconds=perf_counter() - wall))


def norm(raw):
    return raw.strip().strip("。.!！“”「」\"' ").strip()


def score(root):
    from audit_kv_vs_layer6 import summarize
    jobs = read(root / "cold_input" / "queries.json")
    truth = read(root / "private" / "truth.json")
    outputs = {arm: read(root / "cold_outputs" / (arm + ".json")) for arm in (*ARMS, *REFERENCES[2:])}
    outputs["full_text"] = read(root / "full_text.json")
    decisions = {}
    for arm, modes in outputs.items():
        for mode, rows in modes.items():
            if rows is None:
                continue
            key = arm if mode == "own" else arm + "_donor"
            decisions[key] = []
            for i, job in enumerate(jobs):
                text = norm(rows[str(i)]["text"])
                field = job["field"]
                target = truth[job["row" if mode == "own" else "donor"]]["names"][field]
                original = truth[job["row"]]["names"][field]
                decisions[key].append([text == target, text == original, target in text])
    emit(root / "case_scores.json", decisions)
    emit(root / "result.json", summarize(root))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "write", "cold", "reference", "score"))
    parser.add_argument("root", type=Path, nargs="?", default=RUN)
    args = parser.parse_args()
    root = args.root.resolve()
    assert root.parent == RUN.parent
    if args.phase != "prepare":
        protocol = read(root / "protocol.json")
        for name, expected in protocol["script_sha256"].items():
            if digest(ROOT / "tools" / name) != expected:
                raise ValueError(f"Post-registration source change: {name}")
    if args.phase in ("write", "cold", "reference"):
        gpu_libraries()
    globals()[args.phase](root)


if __name__ == "__main__":
    main()
