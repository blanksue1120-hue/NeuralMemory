"""Run the pinned Qwen3-1.7B checkpoint locally on Windows."""
import argparse
import json
import os
import sys
from time import perf_counter

from download import MODEL, REPO, REVISION, ROOT


DEFAULT_PROMPTS = {
    "chat": "请只写数字：7 加 5 等于多少？",
    "completion": "中国的首都是",
}
GIB = 1024**3


def configure_local_paths():
    cache = ROOT / ".cache"
    paths = {
        "TEMP": cache / "tmp",
        "TMP": cache / "tmp",
        "HF_HOME": cache / "huggingface",
        "HF_HUB_CACHE": cache / "huggingface" / "hub",
        "HF_XET_CACHE": cache / "huggingface" / "xet",
        "TORCH_HOME": cache / "torch",
        "CUDA_CACHE_PATH": cache / "nvidia",
    }
    for variable, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def encode(tokenizer, prompt, mode):
    if mode == "chat":
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=True, return_tensors="pt",
        )
    return tokenizer(prompt, add_special_tokens=True, return_tensors="pt")


def read_shapes(model, inputs, torch):
    output = model(**inputs, use_cache=False, output_hidden_states=True, logits_to_keep=1)
    hidden = output.hidden_states[18]
    logits = output.logits
    input_tokens = inputs["input_ids"].shape[-1]
    if (
        len(output.hidden_states) != 29
        or hidden.shape != (1, input_tokens, 2048)
        or logits.shape != (1, 1, 151936)
        or hidden.device != model.device
        or logits.device != model.device
        or hidden.dtype != model.dtype
        or not torch.isfinite(hidden).all().item()
        or not torch.isfinite(logits).all().item()
    ):
        raise RuntimeError(f"Unexpected hidden state or logits: {hidden.shape}, {logits.shape}")
    return {
        "hidden_state_count_including_embedding": len(output.hidden_states),
        "hidden_layer_1_indexed": 18,
        "hidden_shape": list(hidden.shape),
        "hidden_dtype": str(hidden.dtype),
        "logits_shape": list(logits.shape),
    }


def infer(model, tokenizer, generation_config, prompt, mode, check, torch):
    inputs = encode(tokenizer, prompt, mode).to(model.device)
    input_tokens = inputs["input_ids"].shape[-1]
    if not input_tokens:
        raise ValueError("The prompt produced no input tokens.")
    with torch.inference_mode():
        shapes = read_shapes(model, inputs, torch) if check else {}
        started = perf_counter()
        sequence = model.generate(**inputs, generation_config=generation_config, use_model_defaults=False)
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        generation_seconds = perf_counter() - started
    new_tokens = sequence[0, input_tokens:].tolist()
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
    if check and (not new_tokens or not answer.strip()):
        raise RuntimeError(f"{mode}: no visible continuation.")
    return {
        **shapes,
        "prompt": prompt,
        "input_token_ids": inputs["input_ids"][0].tolist(),
        "input_tokens": input_tokens,
        "generated_token_ids": new_tokens,
        "generated_tokens": len(new_tokens),
        "generation_seconds": round(generation_seconds, 3),
        "text": answer,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", help="Prompt or text prefix. Uses a short Chinese example when omitted.")
    parser.add_argument("--mode", choices=tuple(DEFAULT_PROMPTS), default="chat")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--check", action="store_true", help="Run both prompt modes and print tensor checks in JSON.")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive.")
    if args.check and args.prompt is not None:
        parser.error("--check uses the two fixed prompts. Omit --prompt.")
    if not (MODEL / "SHA256SUMS.txt").is_file():
        parser.exit(1, f"Verified snapshot missing: {MODEL}\nRun download.py first.\n")
    configure_local_paths()

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    use_cuda = args.device == "cuda"
    if use_cuda and not torch.cuda.is_available():
        parser.exit(1, "CUDA unavailable. To run on the CPU, pass --device cpu.\n")
    if use_cuda and not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.exit(1, "The selected GPU does not support native BF16.\n")
    device = torch.device("cuda:0" if use_cuda else "cpu")
    dtype = torch.bfloat16 if use_cuda else torch.float32
    if args.check:
        torch.manual_seed(0)
        if use_cuda:
            torch.cuda.reset_peak_memory_stats(device)

    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=dtype, device_map={"": str(device)}, attn_implementation="sdpa",
        use_safetensors=True, local_files_only=True,
    )
    model.eval().requires_grad_(False)
    if use_cuda:
        torch.cuda.synchronize(device)
    load_seconds = perf_counter() - started
    generation_config = GenerationConfig(
        do_sample=False, max_new_tokens=args.max_new_tokens,
        bos_token_id=model.generation_config.bos_token_id,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    if not args.check:
        prompt = args.prompt if args.prompt is not None else DEFAULT_PROMPTS[args.mode]
        print(infer(model, tokenizer, generation_config, prompt, args.mode, False, torch)["text"])
        return

    frozen = all(not parameter.requires_grad for parameter in model.parameters())
    placement_ok = all(parameter.device == device and parameter.dtype == dtype for parameter in model.parameters())
    if not frozen or not placement_ok:
        raise RuntimeError("Model parameter freeze, device, or dtype mismatch.")
    info = {
        "repo": REPO,
        "revision": REVISION,
        "model_path": str(MODEL),
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "device": str(device),
        "dtype": str(dtype),
        "attention": "sdpa",
        "seed": 0,
        "do_sample": False,
        "max_new_tokens": args.max_new_tokens,
        "load_seconds": round(load_seconds, 3),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "hidden_layers": model.config.num_hidden_layers,
        "hidden_size": model.config.hidden_size,
        "attention_heads": model.config.num_attention_heads,
        "kv_heads": model.config.num_key_value_heads,
        "head_dim": model.config.head_dim,
        "all_parameters_frozen": frozen,
        "all_parameters_on_device_with_dtype": placement_ok,
        "results": {
            mode: infer(model, tokenizer, generation_config, prompt, mode, True, torch)
            for mode, prompt in DEFAULT_PROMPTS.items()
        },
    }
    if use_cuda:
        info.update(
            cuda_build=torch.version.cuda,
            gpu=torch.cuda.get_device_name(device),
            vram_peak_allocated_gib=round(torch.cuda.max_memory_allocated(device) / GIB, 3),
            vram_peak_reserved_gib=round(torch.cuda.max_memory_reserved(device) / GIB, 3),
        )
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
