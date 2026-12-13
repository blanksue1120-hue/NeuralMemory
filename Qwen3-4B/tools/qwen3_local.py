"""Run the project checkpoint locally on the Windows NVIDIA GPU."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "Qwen3-4B"
GIB = 1024**3
DEFAULT_PROMPT = "请只回答结果：7 加 5 等于多少？"


def configure_local_paths():
    cache = ROOT / ".cache"
    directories = {
        "TEMP": cache / "tmp",
        "TMP": cache / "tmp",
        "HF_HOME": cache / "huggingface",
        "HF_HUB_CACHE": cache / "huggingface" / "hub",
        "HF_XET_CACHE": cache / "huggingface" / "xet",
        "TORCH_HOME": cache / "torch",
        "CUDA_CACHE_PATH": cache / "nvidia",
    }
    for variable, path in directories.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=32_768, help="Maximum generated tokens (default: %(default)s).")
    parser.add_argument("--check", action="store_true", help="Also check CUDA and a selected hidden layer.")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if not (MODEL / "SHA256SUMS.txt").is_file():
        parser.exit(1, f"The verified model snapshot is missing at {MODEL}\n")
    configure_local_paths()

    import psutil
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        parser.exit(1, f"CUDA is unavailable in PyTorch {torch.__version__} ({torch.version.cuda}).\n")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.exit(1, "This CUDA device does not support native BF16.\n")

    info = {}
    if args.check:
        info.update(
            python=sys.version.split()[0],
            torch=str(torch.__version__),
            cuda_build=torch.version.cuda,
            gpu=torch.cuda.get_device_name(device),
            compute_capability=list(torch.cuda.get_device_capability(device)),
            transformers=transformers.__version__,
            host_ram_visible_gib=round(psutil.virtual_memory().total / GIB, 3),
        )
        x = torch.ones((16, 16), device=device, dtype=torch.bfloat16)
        info["cuda_bf16_matmul"] = (x @ x)[0, 0].item()
        if info["cuda_bf16_matmul"] != 16.0:
            raise RuntimeError("Unexpected BF16 matrix multiplication result")
        del x
        torch.cuda.reset_peak_memory_stats(device)

    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", use_safetensors=True, local_files_only=True,
    )
    model.eval().requires_grad_(False)
    if args.check:
        torch.cuda.synchronize(device)
        info["load_seconds"] = round(perf_counter() - started, 3)
        info["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())
        info["base_frozen"] = all(not parameter.requires_grad for parameter in model.parameters())
        info["all_parameters_on_gpu"] = all(parameter.device == device for parameter in model.parameters())
        if not info["base_frozen"] or not info["all_parameters_on_gpu"]:
            raise RuntimeError("The model must stay frozen and fully resident on cuda:0")

    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_dict=True, return_tensors="pt",
    ).to(device)
    input_tokens = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        if args.check:
            output = model(**inputs, use_cache=False, output_hidden_states=True, logits_to_keep=1)
            hidden = output.hidden_states[18]
            expected_shape = (1, input_tokens, model.config.hidden_size)
            if hidden.shape != expected_shape or hidden.device != device or not torch.isfinite(hidden).all().item():
                raise RuntimeError(f"Invalid layer 18 hidden state: {hidden.shape}, {hidden.device}")
            info["hidden_layer_1_indexed"] = 18
            info["hidden_shape"] = list(hidden.shape)
            info["hidden_dtype"] = str(hidden.dtype)
            del hidden, output

        started = perf_counter()
        sequence = model.generate(
            **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
            temperature=1.0, top_k=50, top_p=1.0,
        )
        torch.cuda.synchronize(device)
        generation_seconds = perf_counter() - started

    new_tokens = sequence[0, input_tokens:]
    answer = tokenizer.decode(new_tokens.tolist(), skip_special_tokens=True).strip()
    if not answer:
        raise RuntimeError("The model returned no visible text. Try a larger max-new-tokens value.")
    if args.check:
        info.update(
            input_tokens=input_tokens,
            generated_tokens=new_tokens.numel(),
            generation_seconds=round(generation_seconds, 3),
            vram_peak_allocated_gib=round(torch.cuda.max_memory_allocated(device) / GIB, 3),
            vram_peak_reserved_gib=round(torch.cuda.max_memory_reserved(device) / GIB, 3),
            process_peak_working_set_gib=round(psutil.Process().memory_info().peak_wset / GIB, 3),
            answer=answer,
        )
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        print(answer)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

