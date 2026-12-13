"""Pinned single-state Multi-State RWKV reproduction with sealed cold generation."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "write_clear_read"
MODEL = ROOT / "model"
REFERENCE = "upstream_qwen1p7b_k8_single_qread_ai_result.json"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
COMMIT = "fdfbf2164068df0ff34f8c1b5a431cbc10105628"
SETS = ("synthetic_k4", "synthetic_k8", "synthetic_k16")
COLD = ("memory_correct_fp32", "memory_correct_bf16", "memory_donor_fp32", "memory_zero")
BASE = "base_in_context"
CONTRASTS = {
    "correct_fp32 - donor_fp32": (COLD[0], COLD[2]),
    "correct_fp32 - zero": (COLD[0], COLD[3]),
    "correct_bf16 - correct_fp32": (COLD[1], COLD[0]),
    "in_context - correct_fp32": (BASE, COLD[0]),
}
DEFAULTS = dict(steps=3000, eval_every=500, eval_rows=256, train_pool=50000, batch_size=16,
                eval_batch_size=16, seed=1, device="cuda", dtype="bfloat16", skip_initial_eval=False,
                tiny=False, mem_dim=128, max_new_tokens=12)
FIXED = dict(dataset="synthetic", facts=8, entities=4, eval_facts="4,16", layers="auto",
             n_states=1, slots_per_state=1, routing="single", read_mode="query", memory="delta",
             write_source="attn_input", route_temperature=0.1, decay_bias=4.0, beta_bias=0.0,
             slot_bias=-6.0, chunk_size=16, lr=1e-3, warmup=100, weight_decay=0.01,
             grad_clip=1.0, max_passage_tokens=512, enable_thinking=False)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def emit(path, obj):
    contents = (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with path.open("xb") as handle:
        handle.write(contents)
    return sha256(contents).hexdigest()


def hashes(root, paths):
    return {p.relative_to(root).as_posix(): digest(p) for p in paths}


def verify(root, manifest):
    for name, expected in manifest.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path) != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")


def model_manifest(path):
    manifest = path / "SHA256SUMS.txt"
    result = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        fingerprint, name = line.split(maxsplit=1)
        result[name.strip().lstrip("*")] = fingerprint
    if not result or "config.json" not in result:
        raise ValueError(f"Incomplete model manifest: {manifest}")
    verify(path, result)
    return result


def libraries():
    global torch, D, M, U, np, AutoModelForCausalLM, AutoTokenizer, GenerationConfig, safe_open, save_file, load_file
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", CUDA_CACHE_DISABLE="1",
                      TOKENIZERS_PARALLELISM="false")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(UPSTREAM))
    import numpy as np
    import torch
    import data as D
    import memkv as M
    import train as U
    from safetensors import safe_open
    from safetensors.torch import save_file, load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    torch.set_num_threads(2)
    for module, filename in ((D, "data.py"), (M, "memkv.py"), (U, "train.py")):
        if Path(module.__file__).resolve() != UPSTREAM / filename:
            raise ImportError(f"Unexpected module: {module.__file__}")
    if version("transformers") != "4.57.6":
        raise RuntimeError("This reproduction targets Transformers 4.57.6")


def fixture(path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config

    specials = ["[UNK]", "[PAD]", "[EOS]", "[USER]", "[ASSISTANT]"]
    words = "Here are some facts to remember What is Answer with only the value nothing else Question s".split()
    words += [".", "'", "?", ":", ","] + [word for attr in D.ATTRIBUTES for word in attr.split()]
    words += [value for values in D.ATTRIBUTES.values() for value in values] + D.FIRST_NAMES_TRAIN + D.FIRST_NAMES_EVAL
    vocab = {word: i for i, word in enumerate(dict.fromkeys(specials + words))}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
    tokenizer.chat_template = (
        "{% for m in messages %}{% if m.role == 'user' %}[USER] {{ m.content }} "
        "{% else %}[ASSISTANT] {{ m.content }} [EOS]{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}[ASSISTANT] {% endif %}"
    )
    tokenizer.save_pretrained(path)
    torch.manual_seed(8059)
    config = Qwen3Config(vocab_size=len(vocab), num_hidden_layers=8, hidden_size=32, intermediate_size=48,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                         eos_token_id=2, pad_token_id=1, tie_word_embeddings=True)
    AutoModelForCausalLM.from_config(config).save_pretrained(path)
    artifact = hashes(path, sorted(path.glob("*")))
    (path / "SHA256SUMS.txt").write_text("".join(f"{sha}  {name}\n" for name, sha in artifact.items()), encoding="utf-8")


def prepare(root, args):
    source = read(UPSTREAM.parent / "UPSTREAM_SOURCE.json")
    if source["commit"] != COMMIT:
        raise ValueError("Upstream commit differs from pinned reproduction")
    upstream_files = {entry["file"]: entry["sha256"] for entry in source["files"]
                      if entry["file"] in {"memkv.py", "train.py", "data.py", REFERENCE}}
    if len(upstream_files) != 4:
        raise ValueError("Incomplete upstream file manifest")
    verify(UPSTREAM, upstream_files)
    cfg = {key: getattr(args, key) for key in DEFAULTS}
    cfg.update(FIXED)
    if min(cfg[key] for key in ("steps", "eval_every", "train_pool", "batch_size", "eval_batch_size",
                                "max_new_tokens", "mem_dim")) < 1 or cfg["eval_rows"] < 2:
        raise ValueError("Counts must be positive and the donor control needs at least two rows")
    if args.tiny and args.device != "cpu":
        raise ValueError("The tiny fixture is CPU-only")
    root.mkdir(parents=True, exist_ok=False)
    (root / "private").mkdir()
    (root / "cold_input").mkdir()
    model_path = root / "fixture_model" if args.tiny else MODEL
    if args.tiny:
        fixture(model_path)
    manifest = model_manifest(model_path)
    model_config = read(model_path / "config.json")
    geometry = [model_config[k] for k in ("num_hidden_layers", "hidden_size", "num_attention_heads",
                                           "num_key_value_heads", "head_dim")]
    if model_config["model_type"] != "qwen3" or not args.tiny and geometry != [28, 2048, 16, 8, 128]:
        raise ValueError(f"Unexpected model geometry: {geometry}")
    protocol = dict(
        config=cfg, model_dir=str(model_path), revision="tiny-fixture" if args.tiny else REVISION,
        upstream_commit=COMMIT, upstream_files=upstream_files,
        upstream_source_sha256=digest(UPSTREAM.parent / "UPSTREAM_SOURCE.json"),
        model_files=manifest, model_manifest_sha256=digest(model_path / "SHA256SUMS.txt"), model_geometry=geometry,
        scripts=hashes(ROOT, [Path(__file__).resolve(), ROOT / "tools" / "audit_memkv_repro.py"]),
        software={name: version(name) for name in ("torch", "transformers", "safetensors", "numpy")},
        python=sys.version, sets=list(SETS), upstream_reference=read(UPSTREAM / REFERENCE)["final"],
        upstream_reported_eval_batch=32, bootstrap_seed=19357, bootstrap_draws=10000,
        comparisons=CONTRASTS, hot_rows=min(cfg["eval_rows"], 32),
        donor=dict(learning_curve="upstream roll_states(shift=1) within each evaluation batch",
                   cold="whole-set roll(1): row i receives row (i-1) % eval_rows"),
        ce="Gold teacher-forced per-answer-token CE. Cold generation writes ce=null and never opens labels. "
           "Score independently teacher-forces against private truth after sealing cold outputs; "
           "case_scores.json contains the joined cold rows and per-token NLL evidence. "
           "Reference computes its own CE on unmodified eager while it can read truth.",
        acceptance=dict(no_slot_logit_max_abs=0.0, frozen_fingerprint_equal=True, hot_token_parity=1.0,
                        full_run_k8_em_max_gap_from_upstream=0.10, full_run_k8_in_context_em_min=0.90,
                        useful_memory_k8_paired_em_lower_ci_strictly_above=0.0,
                        bf16_preservation_paired_em_lower_ci_min=-0.02, ce_abs_tolerance=2e-6),
        generation="Stock generate with clean greedy GenerationConfig; EOS and pad match checkpoint. "
                   "Token IDs retain first EOS, exclude its right padding.",
    )
    cases = {name: D.synthetic_examples(cfg["eval_rows"], seed=cfg["seed"] + 1, facts=facts,
                                        entities=min(cfg["entities"], facts), split="eval")
             for name, facts in zip(SETS, (4, 8, 16), strict=True)}
    files = {
        "protocol.json": protocol,
        "private/eval_passages.json": {s: [e.passage for e in rows] for s, rows in cases.items()},
        "private/truth.json": {s: [asdict(e) for e in rows] for s, rows in cases.items()},
        "cold_input/queries.json": [dict(set=s, row=i, question=e.question)
                                    for s, rows in cases.items() for i, e in enumerate(rows)],
    }
    for name, obj in files.items():
        emit(root / name, obj)
    emit(root / "inputs.json", hashes(root, [root / name for name in files]))
    print(f"Prepared {root}: {cfg['eval_rows']} rows per set", flush=True)


def load_model(p, with_memory):
    c = p["config"]
    device, dtype = torch.device(c["device"]), getattr(torch, c["dtype"])
    if device.type == "cuda" and (not torch.cuda.is_available() or
                                  dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError("Requested CUDA/dtype is unavailable")
    path = p["model_dir"]
    if with_memory:
        M.register_attention()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, local_files_only=True, use_safetensors=True,
                                                 attn_implementation="memkv" if with_memory else "eager").to(device)
    model.eval().requires_grad_(False)
    tok = U.Tok(tokenizer, device)
    if not with_memory:
        return model, tok, None
    levels = M.default_layer_ids(model, c["layers"])
    if len(set(levels)) != 6 or not c["tiny"] and levels != [4, 8, 12, 15, 19, 23]:
        raise ValueError(f"Unexpected memory layers: {levels}")
    settings = {key: c[key] for key in ("mem_dim", "n_states", "slots_per_state", "routing", "route_temperature",
                                       "decay_bias", "beta_bias", "slot_bias", "chunk_size", "read_mode", "write_source")}
    return model, tok, M.MemoryModel(model, levels, memory_kind=c["memory"], **settings)


def frozen_digest(model):
    result = sha256()
    for name, tensor in sorted(model.named_parameters()):
        if tensor.requires_grad:
            raise ValueError(f"Base parameter is trainable: {name}")
        result.update(f"{name}:{tuple(tensor.shape)}:{tensor.dtype}\n".encode())
        data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        result.update(memoryview(data))
    return result.hexdigest()


@contextmanager
def timing(device, result):
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    yield
    if cuda:
        torch.cuda.synchronize(device)
    result.update(seconds=perf_counter() - start,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else None)


def batches(rows, size):
    for i in range(0, len(rows), size):
        yield i, rows[i:i + size]


def prompt_batch(tok, rows, in_context):
    prompts = [D.read_prompt(e, in_context=in_context, dataset="synthetic") for e in rows]
    ids = [tok.tk(tok.render([{"role": "user", "content": q}], True), add_special_tokens=False)["input_ids"]
           for q in prompts]
    return tok.pad(ids, "left")


def generate(model, tok, rows, c, in_context=False):
    ids, mask = prompt_batch(tok, rows, in_context)
    settings = GenerationConfig(do_sample=False, max_new_tokens=c["max_new_tokens"],
                                bos_token_id=model.generation_config.bos_token_id,
                                eos_token_id=model.generation_config.eos_token_id, pad_token_id=tok.pad_id)
    out = model.generate(input_ids=ids, attention_mask=mask, generation_config=settings, use_model_defaults=False)
    eos = settings.eos_token_id
    stop = {eos} if isinstance(eos, int) else set(eos or [])
    flat = out[:, ids.shape[1]:].tolist()
    text = tok.tk.batch_decode(flat, skip_special_tokens=True)
    return [dict(ids=tokens[:next((i + 1 for i, t in enumerate(tokens) if t in stop), len(tokens))],
                 text=answer.strip(), ce=None)
            for tokens, answer in zip(flat, text, strict=True)]


def labeled_batch(model, tok, rows, in_context=False):
    ids, mask, labels, max_answer = tok.read_batch(rows, in_context=in_context, dataset="synthetic")
    out = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=max_answer + 1)
    target = labels[:, -max_answer:]
    nll = torch.nn.functional.cross_entropy(out.logits[:, :-1].float().transpose(1, 2), target,
                                            ignore_index=-100, reduction="none")
    return [dict(target_ids=gold[valid].tolist(), nll=cost[valid].tolist(),
                 ce=float(cost[valid].mean()))
            for gold, cost in zip(target, nll, strict=True) for valid in (gold.ne(-100),)]


def examples(root):
    return {name: [D.Example(**r) for r in rows] for name, rows in read(root / "private" / "truth.json").items()}


def write_states(mm, tok, rows, c):
    ids, mask = tok.write_batch(rows, c["max_passage_tokens"])
    return mm.write(ids, mask)


def curve(mm, tok, rows, c):
    conditions = ("memory_correct", "memory_zero", "memory_donor")
    agg = {cond: defaultdict(float) for cond in conditions}
    masses = {cond: defaultdict(float) for cond in conditions}
    with torch.no_grad():
        for _, batch in batches(rows, c["eval_batch_size"]):
            states = write_states(mm, tok, batch, c)
            for condition, state in zip(conditions, (states, None, M.roll_states(states, 1)), strict=True):
                mm.set_slots(state)
                ids, mask, labels, width = tok.read_batch(batch, in_context=False, dataset="synthetic")
                _, ce = U.answer_loss(mm.model, ids, mask, labels, width)
                mass = mm.mem_mass() if state is not None else dict.fromkeys(mm.layer_ids, 0.0)
                for layer, value in mass.items():
                    masses[condition][layer] += value * len(batch)
                preds = generate(mm.model, tok, batch, c)
                for e, pred, loss in zip(batch, preds, ce.tolist(), strict=True):
                    agg[condition]["ce"] += loss
                    agg[condition]["em"] += D.exact_match(pred["text"], e)
                    agg[condition]["f1"] += D.f1_score(pred["text"], e)
    mm.set_slots(None)
    return {cond: dict(n=len(rows), **{k: v / len(rows) for k, v in agg[cond].items()},
                       mem_mass={str(k): v / len(rows) for k, v in masses[cond].items()}) for cond in conditions}


def train(root, p):
    c = p["config"]
    random.seed(c["seed"])
    torch.manual_seed(c["seed"])
    device = torch.device(c["device"])
    info = dict(pid=os.getpid(), model_load={}, spans=[], eval=[])
    with timing(device, info["model_load"]):
        model, tok, mm = load_model(p, True)
    info.update(layers=mm.layer_ids, adapter_params=mm.num_parameters(), base_before=frozen_digest(model))
    pool = D.synthetic_examples(c["train_pool"], seed=c["seed"], facts=c["facts"], entities=c["entities"], split="train")
    holdout = examples(root)
    info["equivalence_check"] = U.equivalence_check(mm, tok, pool[:4], c["dataset"])
    if info["equivalence_check"] != 0.0:
        raise RuntimeError(f"No-slot logit equivalence failed: {info['equivalence_check']}")
    params = list(mm.parameters())
    opt = torch.optim.AdamW(params, lr=c["lr"], betas=(0.9, 0.98), weight_decay=c["weight_decay"])
    rng = random.Random(c["seed"] + 7)
    log_path = root / "train_log.jsonl"
    with log_path.open("x", encoding="utf-8") as log:
        def record(item):
            log.write(json.dumps(item, allow_nan=False) + "\n")
            log.flush()

        def evaluate(step):
            for name in (SETS[1], SETS[0], SETS[2]):
                measured = dict(event="eval", step=step, set=name)
                with timing(device, measured):
                    measured.update(curve(mm, tok, holdout[name], c))
                record(measured)
                info["eval"].append(measured)
                print(f"eval step={step} {name}: EM={measured['memory_correct']['em']:.4f}", flush=True)

        record(dict(event="equivalence", max_abs_logit_diff=info["equivalence_check"]))
        if not c["skip_initial_eval"]:
            evaluate(0)
        for first in range(1, c["steps"] + 1, c["eval_every"]):
            last = min(first + c["eval_every"] - 1, c["steps"])
            measured = dict(event="span", first=first, last=last)
            with timing(device, measured):
                for step in range(first, last + 1):
                    batch = [pool[rng.randrange(len(pool))] for _ in range(c["batch_size"])]
                    lr = U.lr_at(step - 1, c["steps"], c["warmup"], c["lr"])
                    for group in opt.param_groups:
                        group["lr"] = lr
                    opt.zero_grad(set_to_none=True)
                    mm.set_slots(write_states(mm, tok, batch, c))
                    ids, mask, labels, width = tok.read_batch(batch, in_context=False, dataset=c["dataset"])
                    loss, _ = U.answer_loss(model, ids, mask, labels, width)
                    loss.backward()
                    grad = torch.nn.utils.clip_grad_norm_(params, c["grad_clip"])
                    opt.step()
                    mm.set_slots(None)
                    if step == 1 or step % 10 == 0 or step == last:
                        record(dict(event="train", step=step, lr=lr, loss=float(loss.detach()), grad_norm=float(grad)))
            measured["seconds_per_step"] = measured["seconds"] / (last - first + 1)
            record(measured)
            info["spans"].append(measured)
            evaluate(last)
    info["base_after"] = frozen_digest(model)
    if info["base_after"] != info["base_before"]:
        raise RuntimeError("Frozen weights changed")
    path = root / "cold_input" / "adapter.safetensors"
    if path.exists():
        raise FileExistsError(path)
    save_file({k: v.detach().cpu().contiguous() for k, v in mm.state_dict().items()}, path)
    hot = []
    with torch.no_grad():
        for i, rows in batches(holdout[SETS[1]], c["eval_batch_size"]):
            if i >= p["hot_rows"]:
                break
            mm.set_slots(write_states(mm, tok, rows, c))
            hot.extend(generate(model, tok, rows, c))
    mm.set_slots(None)
    emit(root / "hot_ref.json", hot[:p["hot_rows"]])
    info["sha256"] = hashes(root, [path, log_path, root / "hot_ref.json"])
    emit(root / "train_summary.json", info)


def load_adapter(root, mm):
    path = root / "cold_input" / "adapter.safetensors"
    if path.resolve() != path:
        raise ValueError(f"Adapter path is not a regular run path: {path}")
    mm.load_state_dict(load_file(path))


def state_path(root, name, dtype):
    return root / "cold_input" / f"states_{dtype}_{name}.safetensors"


def cold_write(root, p):
    c = p["config"]
    device = torch.device(c["device"])
    info = dict(pid=os.getpid(), model_load={}, sets={}, sha256={})
    with timing(device, info["model_load"]):
        _, tok, mm = load_model(p, True)
        load_adapter(root, mm)
    passages = read(root / "private" / "eval_passages.json")
    for name in SETS:
        rows = [D.Example(passage, "", "") for passage in passages[name]]
        entry = dict(write={}, files={}, mean_utf8_bytes=sum(len(e.passage.encode("utf-8")) for e in rows) / len(rows))
        banks = {}
        with torch.no_grad(), timing(device, entry["write"]):
            for i, batch in batches(rows, c["eval_batch_size"]):
                state = write_states(mm, tok, batch, c)
                for layer, tensor in state.items():
                    if tensor.dtype != torch.float32:
                        raise ValueError("Expected FP32 delta state")
                    if layer not in banks:
                        banks[layer] = torch.empty((len(rows), *tensor.shape[1:]), dtype=torch.float32)
                    banks[layer][i:i + len(batch)] = tensor.cpu()
        for dtype in ("fp32", "bf16"):
            path = state_path(root, name, dtype)
            if path.exists():
                raise FileExistsError(path)
            with timing(device, measured := {}):
                tensors = {str(k): v if dtype == "fp32" else v.bfloat16() for k, v in banks.items()}
                save_file(tensors, path)
                payload = sum(v.numel() * v.element_size() for v in tensors.values())
                del tensors
            size = path.stat().st_size
            entry["files"][dtype] = dict(payload_bytes=payload, file_bytes=size, bytes_per_row=size / len(rows),
                                         file_to_utf8=size / (len(rows) * entry["mean_utf8_bytes"]), save=measured)
            info["sha256"].update(hashes(root, [path]))
        info["sets"][name] = entry
        print(f"cold-write {name}", flush=True)
    emit(root / "cold_write_runtime.json", info)


def cold_guard(root, p):
    readable = {root / "protocol.json", root / "cold_input" / "queries.json", root / "cold_input" / "adapter.safetensors"}
    readable.update(state_path(root, name, dtype) for name in SETS for dtype in ("fp32", "bf16"))
    writable = {root / "cold_read_runtime.json"}
    writable.update(root / "cold_outputs" / f"{s}_{cond}.json" for s in SETS for cond in COLD)
    model_dir = Path(p["model_dir"]).resolve()
    readable.update(model_dir / key for key in p["model_files"])
    readable, writable = ({os.path.normcase(str(x.resolve())) for x in paths} for paths in (readable, writable))
    prefix = os.path.normcase(str(root)) + os.sep

    def guard(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            target = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
            if target.startswith(prefix):
                writing = args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
                allowed = writable if writing else readable
                if target not in allowed or target != os.path.normcase(os.path.realpath(target)):
                    raise PermissionError(f"Cold reader forbidden path: {target}")

    sys.addaudithook(guard)
    try:
        read(root / "private" / "truth.json")
    except PermissionError:
        return
    raise RuntimeError("Cold read guard failed to block private truth")


def take_state(handle, mm, start, size, total, donor):
    if handle is None:
        return None
    result = {}
    for level in mm.layer_ids:
        source = handle.get_slice(str(level))
        if not donor:
            tensor = source[start:start + size]
        elif start:
            tensor = source[start - 1:start + size - 1]
        else:
            tensor = torch.cat((source[total - 1:total], source[:size - 1]), dim=0)
        result[level] = tensor.to(device=next(mm.model.parameters()).device, dtype=torch.float32)
    return result


@contextmanager
def open_state(root, name, cond):
    if cond == COLD[3] or cond == BASE:
        yield None
        return
    path = state_path(root, name, "bf16" if cond == COLD[1] else "fp32")
    if path.resolve() != path:
        raise ValueError(f"State path is not a regular run path: {path}")
    with safe_open(path, framework="pt") as handle:
        yield handle


def cold_read(root, p):
    cold_guard(root, p)
    c = p["config"]
    device = torch.device(c["device"])
    info = dict(pid=os.getpid(), private_truth_open_blocked=True, model_load={}, sets={}, sha256={},
                donor_rows=[(i - 1) % c["eval_rows"] for i in range(c["eval_rows"])])
    with timing(device, info["model_load"]):
        model, tok, mm = load_model(p, True)
        load_adapter(root, mm)
    jobs = read(root / "cold_input" / "queries.json")
    if any(set(j) != {"set", "row", "question"} for j in jobs):
        raise ValueError("Cold inputs must contain only set, row, question")
    (root / "cold_outputs").mkdir(exist_ok=False)
    for name in SETS:
        queue = [j for j in jobs if j["set"] == name]
        if [j["row"] for j in queue] != list(range(c["eval_rows"])):
            raise ValueError(f"Malformed public row ordering: {name}")
        rows = [D.Example("", j["question"], "") for j in queue]
        info["sets"][name] = {}
        for cond in COLD:
            predictions = []
            with torch.no_grad(), timing(device, measured := {}), open_state(root, name, cond) as handle:
                for i, batch in batches(rows, c["eval_batch_size"]):
                    mm.set_slots(take_state(handle, mm, i, len(batch), len(rows), cond == COLD[2]))
                    predictions.extend(generate(model, tok, batch, c))
            mm.set_slots(None)
            path = root / "cold_outputs" / f"{name}_{cond}.json"
            info["sha256"][path.relative_to(root).as_posix()] = emit(path, predictions)
            info["sets"][name][cond] = measured
        print(f"cold-read {name}", flush=True)
    emit(root / "cold_read_runtime.json", info)


def reference(root, p):
    c = p["config"]
    device = torch.device(c["device"])
    info = dict(pid=os.getpid(), model_load={}, sets={}, sha256={})
    with timing(device, info["model_load"]):
        model, tok, _ = load_model(p, False)
    (root / "reference_outputs").mkdir(exist_ok=False)
    for name, rows in examples(root).items():
        result = []
        with torch.no_grad(), timing(device, measured := {}):
            for _, batch in batches(rows, c["eval_batch_size"]):
                predicted = generate(model, tok, batch, c, in_context=True)
                teacher = labeled_batch(model, tok, batch, in_context=True)
                result.extend({**a, **b} for a, b in zip(predicted, teacher, strict=True))
        path = root / "reference_outputs" / f"{name}_{BASE}.json"
        emit(path, result)
        info["sets"][name] = measured
        info["sha256"].update(hashes(root, [path]))
    emit(root / "reference_runtime.json", info)


def measure_delta(a, b, draws):
    scores = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    distribution = np.sort(scores[draws].mean(axis=1))
    n = len(distribution) - 1
    return dict(delta=float(scores.mean()), ci=[float(distribution[int(n * q)]) for q in (0.025, 0.975)])


def aggregate(p, cases, hot, cold):
    columns = ("em", "f1", "ce")
    result = dict(upstream_reference=p["upstream_reference"], sets={})
    n = p["config"]["eval_rows"]
    draws = np.random.default_rng(p["bootstrap_seed"]).integers(0, n, (p["bootstrap_draws"], n), dtype=np.int32)
    for name, conditions in cases.items():
        series = {cond: {k: [r[k] for r in rows] for k in columns} for cond, rows in conditions.items()}
        summary = {cond: dict(n=n, **{k: math.fsum(v) / n for k, v in metrics.items()})
                   for cond, metrics in series.items()}
        paired = {label: {k: measure_delta(series[a][k], series[b][k], draws) for k in columns}
                  for label, (a, b) in p["comparisons"].items()}
        prior = p["upstream_reference"][name]
        maps = {COLD[0]: "memory_correct", COLD[1]: "memory_correct", COLD[2]: "memory_donor",
                COLD[3]: "memory_zero", BASE: BASE}
        delta = {cond: {k: summary[cond][k] - prior[up][k] for k in columns} for cond, up in maps.items()}
        result["sets"][name] = dict(metrics=summary, paired=paired, delta_from_upstream=delta)
    mismatch = [i for i, (a, b) in enumerate(zip(hot, cold[:len(hot)], strict=True))
                if a["ids"] != b["ids"] or a["text"] != b["text"]]
    result["hot_cold"] = dict(n=len(hot), matches=len(hot) - len(mismatch), mismatched_rows=mismatch)
    c, gate = p["config"], p["acceptance"]
    k8 = result["sets"][SETS[1]]
    comparison = k8["paired"]
    comparable = all(c[key] == DEFAULTS[key] for key in
                     ("steps", "eval_rows", "train_pool", "batch_size", "seed", "dtype", "tiny", "mem_dim", "max_new_tokens"))
    result["acceptance"] = dict(
        full_run_comparable=comparable,
        full_run_k8_em_close=(abs(k8["delta_from_upstream"][COLD[0]]["em"])
                              <= gate["full_run_k8_em_max_gap_from_upstream"]) if comparable else None,
        full_run_k8_in_context=(k8["metrics"][BASE]["em"] >= gate["full_run_k8_in_context_em_min"]) if comparable else None,
        k8_useful_memory=all(comparison[label]["em"]["ci"][0] > gate["useful_memory_k8_paired_em_lower_ci_strictly_above"]
                             for label in ("correct_fp32 - donor_fp32", "correct_fp32 - zero")),
        k8_bf16_preservation=comparison["correct_bf16 - correct_fp32"]["em"]["ci"][0]
        >= gate["bf16_preservation_paired_em_lower_ci_min"],
    )
    return result


def score(root, p):
    c = p["config"]
    train_evidence = read(root / "train_summary.json")
    writer = read(root / "cold_write_runtime.json")
    cold = read(root / "cold_read_runtime.json")
    ref = read(root / "reference_runtime.json")
    for evidence in (train_evidence, writer, cold, ref):
        verify(root, evidence["sha256"])
    if len({r["pid"] for r in (train_evidence, writer, cold, ref)}) != 4:
        raise RuntimeError("Expected four separate upstream producer processes")
    model, tok, mm = load_model(p, True)
    load_adapter(root, mm)
    cases = {}
    for name, rows in examples(root).items():
        local = {}
        for cond in (*COLD, BASE):
            if cond == BASE:
                predictions = read(root / "reference_outputs" / f"{name}_{BASE}.json")
            else:
                predictions = read(root / "cold_outputs" / f"{name}_{cond}.json")
                costs = []
                with torch.no_grad(), open_state(root, name, cond) as handle:
                    for i, batch in batches(rows, c["eval_batch_size"]):
                        mm.set_slots(take_state(handle, mm, i, len(batch), len(rows), cond == COLD[2]))
                        costs.extend(labeled_batch(model, tok, batch))
                mm.set_slots(None)
                predictions = [{**a, **b} for a, b in zip(predictions, costs, strict=True)]
            local[cond] = [{**pred, "em": D.exact_match(pred["text"], gold), "f1": D.f1_score(pred["text"], gold)}
                           for pred, gold in zip(predictions, rows, strict=True)]
        cases[name] = local
        print(f"score {name}", flush=True)
    result = aggregate(p, cases, read(root / "hot_ref.json"), cases[SETS[1]][COLD[0]])
    emit(root / "case_scores.json", cases)
    emit(root / "result.json", result)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    for phase in ("prepare", "train", "cold-write", "cold-read", "reference", "score"):
        sub = commands.add_parser(phase)
        sub.add_argument("--run-dir", type=Path, required=True)
        if phase == "prepare":
            for key, default in DEFAULTS.items():
                flag = "--" + key.replace("_", "-")
                if isinstance(default, bool):
                    sub.add_argument(flag, action="store_true")
                else:
                    sub.add_argument(flag, type=type(default), default=default)
    return parser.parse_args()


def main():
    args = arguments()
    root = args.run_dir.resolve()
    if not root.is_relative_to(ROOT) or root == ROOT or root.relative_to(ROOT).parts[0] in {
        "tools", "model", "upstream", ".cache", ".git", ".codex",
    }:
        raise ValueError("Choose a fresh run directory inside the 1.7B workspace")
    libraries()
    if args.phase == "prepare":
        prepare(root, args)
        return
    p = read(root / "protocol.json")
    verify(ROOT, p["scripts"])
    verify(UPSTREAM, {name: sha for name, sha in p["upstream_files"].items() if name != REFERENCE})
    if args.phase != "cold-read":
        inputs = read(root / "inputs.json")
        if args.phase == "cold-write":
            inputs = {name: inputs[name] for name in ("protocol.json", "private/eval_passages.json")}
        elif args.phase == "reference":
            inputs = {name: inputs[name] for name in ("protocol.json", "private/truth.json")}
        verify(root, inputs)
    globals()[args.phase.replace("-", "_")](root, p)


if __name__ == "__main__":
    main()
