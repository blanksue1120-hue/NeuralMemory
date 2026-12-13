"""Measure how fixed 128-byte writers retain one observation across longer identical prefixes."""
import argparse
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import platform
import random
from time import perf_counter

import numpy as np

from retention_writer_trial import TRAIN_SEEDS, decisions, generate, free_prompt, review, route
from write_replay import FrozenQwen, RUNS, F, torch, load_file, digest, dump, read, WIDTH, load_readers
from qwen3_local import MODEL
import transformers

LOADS = (0, 1, 2, 4, 8, 16)
SEEDS = (20407, 20443, 20477, 20507)
DIRECTIONS = RUNS / "correspondence-02/directions_15011.safetensors"
WRITERS = RUNS / "retention-writer-02"


def worlds(prefix, seeds, per_seed, noise_count):
    ids = [f"{prefix}{n:04d}" for n in range(10000)]
    random.Random(seeds[0] + 731).shuffle(ids)
    rows = []
    for seed in seeds:
        rng = random.Random(seed)
        for _ in range(per_seed):
            cue = ids.pop()
            distractors = [(ids.pop(), rng.randrange(2)) for _ in range(noise_count)]
            first = rng.randrange(2)
            for y in (first, 1 - first):
                rows.append(dict(seed=seed, cue=cue, truth="AB"[y], events=[(cue, y), *distractors]))
    return rows


def machine():
    torch.set_num_threads(2)
    torch.manual_seed(20407)
    qwen = FrozenQwen()
    qwen.tokenizer.padding_side = "left"
    qwen.feature = lru_cache(maxsize=None)(qwen.feature)
    return qwen, load_readers(qwen), load_file(DIRECTIONS)["shared"].to("cuda")


def writer_for(reader, name):
    writer = deepcopy(reader.writer)
    writer.key.load_state_dict({"weight": load_file(WRITERS / f"{name}.safetensors")["key.weight"]})
    return writer.eval().requires_grad_(False)


def metadata():
    sources = sorted(Path(__file__).parent.glob("*.py"))
    files = [DIRECTIONS, RUNS / "initial-01/interface.safetensors",
             RUNS / "correspondence-02/read_heads.safetensors", MODEL / "SHA256SUMS.txt",
             *(WRITERS / f"{s}_{a}.safetensors" for s in TRAIN_SEEDS for a in ("protected", "control"))]
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                transformers=transformers.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), revision="1cfa9a7208912126459214e8b04321603b3df60c",
                sha256={str(p.relative_to(RUNS.parents[1])): digest(p) for p in [*sources, *files]})


def isolated_rows(cues, strengths):
    return [dict(cue=c, r=[r, r]) for c, r in zip(cues, strengths, strict=True)]


def predict(qwen, directions, rows, prompt=free_prompt, mode="own"):
    results = generate(qwen, rows, directions, "shared", prompt, mode)
    for result in results:
        result["semantic"] = review(result["text"], route(result["text"], result["route"]))
    return results


def paired_interval(pair_differences):
    values = np.asarray(pair_differences, dtype=float)
    rng = np.random.default_rng(20477)
    draws = rng.choice(values, size=(10000, len(values))).mean(1)
    return dict(mean=float(values.mean()), ci=np.quantile(draws, [.025, .975]).tolist())


def pair_values(hits, both):
    v = np.array(hits).reshape(-1, 2)
    return (v.all(1) if both else v.mean(1)).astype(float)


def run(root):
    root.mkdir(exist_ok=False, parents=True)
    started = perf_counter()
    rows = worlds("L", SEEDS, 16, max(LOADS))
    cues = [w["cue"] for w in rows]
    dump(root / "protocol.json", dict(seeds=SEEDS, frozen_fits=TRAIN_SEEDS, loads=LOADS,
         primary="paired protected minus matched control sign accuracy at 8 unrelated writes",
         secondary="all loads, original free-text both-right; exploratory pointwise intervals",
         working_range="descriptive >=75% of signs and >=50% both-right generations, each fit",
         grouping="paired worlds after averaging fits, 10000 paired bootstrap samples",
         decoder="greedy, 48 tokens, prefill and decoding, shared L18 to L18/L30",
         metadata=metadata()))
    dump(root / "worlds.json", rows)
    qwen, reader, directions = machine()
    zero = isolated_rows(cues, [0.] * len(cues))
    bare = predict(qwen, None, zero)
    dump(root / "bare.json", bare)
    scores, hits = {}, {}
    for seed in TRAIN_SEEDS:
        for condition in ("control", "protected"):
            name = f"{seed}_{condition}"
            writer = writer_for(reader, name)
            strengths = {n: [] for n in LOADS}
            for w in rows:
                q = F.normalize(reader.heads[0](reader.query(w["cue"])[0]), dim=0)
                state = torch.zeros(WIDTH)
                for n, (c, y) in enumerate(w["events"]):
                    state = writer.write(state, qwen.feature(c, "write"), 2*y - 1)
                    if n in strengths:
                        strengths[n].append(float(state @ q))
            dump(root / f"{name}_readouts.json", strengths)
            scores[name] = {}
            for n in LOADS:
                isolated = isolated_rows(cues, strengths[n])
                gen = predict(qwen, directions, isolated)
                dump(root / f"{name}_{n}_text.json", gen)
                sign_ok = [(r > 0) == (w["truth"] == "B") for r, w in zip(strengths[n], rows, strict=True)]
                text_ok = [g["semantic"] == w["truth"] for g, w in zip(gen, rows, strict=True)]
                hits[seed, condition, n] = (pair_values(sign_ok, False), pair_values(text_ok, True))
                scores[name][n] = dict(sign=sum(sign_ok), **decisions(gen, rows))
                if n in (0, 16) and seed == TRAIN_SEEDS[0] and condition == "protected":
                    z = predict(qwen, directions, isolated[:16], mode="zero")
                    swap = predict(qwen, directions, isolated[:16], mode="donor")
                    dump(root / f"checks_{n}.json", dict(zero=z, donor=swap))
                    assert z == bare[:16] and all(v == gen[i ^ 1] for i, v in enumerate(swap))
            print(name, scores[name], flush=True)
    effects = {}
    for n in LOADS:
        effects[n] = {metric: paired_interval(np.mean([
            hits[s, "protected", n][i] - hits[s, "control", n][i] for s in TRAIN_SEEDS], axis=0))
            for i, metric in enumerate(("sign", "text_pairs"))}
    dump(root / "result.json", dict(scores=scores, effects=effects, bare=decisions(bare, rows),
         seconds=perf_counter()-started, peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
