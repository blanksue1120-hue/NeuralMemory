"""Two-round, paired memory experiment with a frozen Qwen3-4B."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

from qwen3_local import MODEL, ROOT, configure_local_paths

configure_local_paths()
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

SEEDS = (11, 23, 37)
PAIRS = 32
WIDTH = 32
LAYER = 18
RUNS = ROOT / "experiments" / "runs"


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def question(cue):
    return f"Which route was reported for beacon {cue}? Reply with exactly A or B."


def history(events):
    return "\n".join(f"Beacon {cue}: route {'AB'[label]}." for cue, label in events)


class FrozenQwen:
    def __init__(self):
        if not (MODEL / "SHA256SUMS.txt").exists():
            raise RuntimeError("Verified Qwen3-4B snapshot required")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True,
            use_safetensors=True, attn_implementation="sdpa",
        ).eval().requires_grad_(False)
        assert all(not p.requires_grad and p.device.type == "cuda" for p in self.model.parameters())
        choices = [self.tokenizer.encode(label, add_special_tokens=False) for label in "AB"]
        if any(len(ids) != 1 for ids in choices):
            raise ValueError("Expected one token per answer")
        self.choices = [ids[0] for ids in choices]

    @lru_cache(maxsize=512)
    @torch.no_grad()
    def feature(self, cue, role):
        # Read the last token of the cue, in distinct write/read contexts.
        prefix = {"write": "Observed beacon ", "read": "Query about beacon "}[role]
        inputs = self.tokenizer(prefix + cue, return_tensors="pt").to("cuda")
        output = self.model.model(**inputs, use_cache=False, output_hidden_states=True)
        return F.normalize(output.hidden_states[LAYER][0, -1].float().cpu(), dim=0)

    @lru_cache(maxsize=256)
    @torch.no_grad()
    def choice(self, cue, prior=""):
        messages = []
        if prior:
            messages.extend([{"role": "user", "content": prior},
                             {"role": "assistant", "content": "Recorded."}])
        messages.append({"role": "user", "content": question(cue)})
        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, enable_thinking=False, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to("cuda")
        scores = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1, self.choices]
        return (scores[1].float() - scores[0].float()).item(), inputs.input_ids.shape[1]


class ReaderWriter(nn.Module):
    """One row of fast weights predicts the signed observation for a lookup key."""
    def __init__(self, hidden_size):
        super().__init__()
        self.key = nn.Linear(hidden_size, WIDTH, bias=False)
        self.query = nn.Linear(hidden_size, WIDTH, bias=False)
        self.log_gain = nn.Parameter(torch.tensor(1.0))

    def write(self, state, feature, value):
        key = F.normalize(self.key(feature), dim=-1)
        error = value - (state * key).sum(-1)
        return state + error.unsqueeze(-1) * key

    def read(self, state, feature, base):
        query = F.normalize(self.query(feature), dim=-1)
        return base + self.log_gain.exp() * (state * query).sum(-1)


def fit(model, memory):
    # Offline synthetic training worlds. No test cues or outcomes enter this step.
    cues = [f"T{i:03d}" for i in range(48)]
    keys = torch.stack([model.feature(c, "write") for c in cues])
    queries = torch.stack([model.feature(c, "read") for c in cues])
    priors = torch.tensor([model.choice(c)[0] for c in cues])
    optimizer = torch.optim.AdamW(memory.parameters(), lr=0.003)
    rng = torch.Generator().manual_seed(101)
    losses = []
    for _ in range(240):
        indices = torch.rand(64, len(cues), generator=rng).argsort(dim=1)[:, :3]
        labels = torch.randint(2, (64, 3), generator=rng).float()
        state = torch.zeros(64, WIDTH)
        for slot in range(3):
            state = memory.write(state, keys[indices[:, slot]], 2 * labels[:, slot] - 1)
        target = torch.randint(3, (64, 1), generator=rng)
        cue = indices.gather(1, target).flatten()
        logits = memory.read(state, queries[cue], priors[cue])
        loss = F.binary_cross_entropy_with_logits(logits, labels.gather(1, target).flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    memory.eval().requires_grad_(False)
    return losses


@torch.no_grad()
def build_cases(model, memory, root):
    states, queries, records, dictionaries = {}, [], [], {}
    for seed in SEEDS:
        rng = random.Random(seed)
        for pair in range(PAIRS):
            cue, *distractors = [f"H{i:04d}" for i in rng.sample(range(10000), 3)]
            parent = torch.zeros(WIDTH)
            # Both branches start from the same state, receive opposite feedback,
            # then receive the same distractors in the same order.
            noise = [(d, rng.randrange(2)) for d in distractors]
            ids = [uuid4().hex, uuid4().hex]
            first_label = rng.randrange(2)
            for branch, case_id in enumerate(ids):
                label = first_label ^ branch
                events = [(cue, label), *noise]
                state = parent.clone()
                reference = {}
                for observed, outcome in events:
                    state = memory.write(state, model.feature(observed, "write"), 2 * outcome - 1)
                    reference[observed] = outcome
                prior, short_len = model.choice(cue)
                full, full_len = model.choice(cue, history(events))
                score = float(memory.read(state, model.feature(cue, "read"), prior))
                states[case_id] = state.contiguous()
                dictionaries[case_id] = reference
                queries.append(dict(case=case_id, donor=ids[1-branch], cue=cue))
                records.append(dict(case=case_id, seed=seed, pair=pair, cue=cue, truth=label,
                                    events=events, continuous=score, prior=prior, full=full,
                                    current_input_tokens=short_len, full_input_tokens=full_len))
            assert not parent.any()
    random.Random(507).shuffle(queries)
    save_file(states, root / "states.safetensors")
    dump(root / "queries.json", queries)
    dump(root / "scorer.json", records)
    dump(root / "reference.json", dictionaries)


def prepare(root):
    torch.manual_seed(101)
    torch.set_num_threads(2)
    model = FrozenQwen()
    memory = ReaderWriter(model.model.config.hidden_size)
    losses = fit(model, memory)
    save_file(memory.state_dict(), root / "interface.safetensors")
    dump(root / "training_loss.json", losses)
    build_cases(model, memory, root)
    dump(root / "manifest.json", {n: digest(root / n) for n in (
        "interface.safetensors", "states.safetensors", "queries.json",
        "reference.json", "scorer.json", "training_loss.json")})


@torch.no_grad()
def restore(root):
    # Fresh process. Neural reader never opens the scorer's histories/labels
    # or the symbolic reference state.
    torch.set_num_threads(2)
    model = FrozenQwen()
    memory = ReaderWriter(model.model.config.hidden_size)
    memory.load_state_dict(load_file(root / "interface.safetensors"))
    memory.eval().requires_grad_(False)
    states = load_file(root / "states.safetensors")
    output = {}
    for item in read(root / "queries.json"):
        case_id, donor, cue = item["case"], item["donor"], item["cue"]
        prior, _ = model.choice(cue)
        feature = model.feature(cue, "read")
        output[case_id] = {
            name: float(memory.read(state, feature, prior))
            for name, state in (("restored", states[case_id]), ("zero", torch.zeros(WIDTH)),
                                ("swapped", states[donor]))
        }
    dump(root / "predictions.json", output)


def score(root):
    predictions = read(root / "predictions.json")
    refs = read(root / "reference.json")
    queries = {q["case"]: q for q in read(root / "queries.json")}
    counts = Counter()
    per_seed = {}
    max_error = 0
    donor_error = 0
    for row in read(root / "scorer.json"):
        case = row["case"]
        pred = predictions[case]
        cue, donor = row["cue"], queries[case]["donor"]
        max_error = max(max_error, abs(row["continuous"] - pred["restored"]))
        donor_error = max(donor_error, abs(pred["swapped"] - predictions[donor]["restored"]))
        assert abs(pred["zero"] - row["prior"]) < 1e-5
        choices = {name: int(value > 0) for name, value in {
            **pred, "full": row["full"], "prior": row["prior"], "continuous": row["continuous"]
        }.items()}
        choices.update(dict_reference=refs[case][cue], dict_swapped=refs[donor][cue], dict_zero=0)
        seed_counts = per_seed.setdefault(str(row["seed"]), Counter())
        for name, answer in choices.items():
            correct = int(answer == row["truth"])
            counts[name] += correct
            seed_counts[name] += correct
    total = len(predictions)
    assert counts["dict_reference"] == total and counts["dict_swapped"] == 0
    assert counts["dict_zero"] * 2 == total and counts["zero"] * 2 == total
    assert max_error <= 1e-4 and donor_error <= 1e-4
    return dict(n=total, correct=dict(counts), per_seed=per_seed, max_restore_error=max_error,
                max_donor_error=donor_error, state_bytes=WIDTH * 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--phase", choices=("prepare", "restore"))
    args = parser.parse_args()
    root = args.run_dir or RUNS / uuid4().hex
    if args.phase:
        {"prepare": prepare, "restore": restore}[args.phase](root)
        return
    root.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    for phase in ("prepare", "restore"):
        subprocess.run([sys.executable, "-B", __file__, "--phase", phase, "--run-dir", str(root)], check=True)
    for name, expected in read(root / "manifest.json").items():
        if digest(root / name) != expected:
            raise RuntimeError(f"Checkpoint integrity failure: {name}")
    result = score(root)
    result["seconds"] = round(perf_counter() - started, 2)
    result["source_sha256"] = digest(Path(__file__))
    result["device"] = torch.cuda.get_device_name()
    result["torch"] = str(torch.__version__)
    dump(root / "result.json", result)
    print(root, json.dumps(result), sep="\n")


if __name__ == "__main__":
    main()
