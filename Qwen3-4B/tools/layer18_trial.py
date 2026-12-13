"""Inject a learned direction at decoder layer 18; measure native Qwen outputs."""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import random
import re
from time import perf_counter
from uuid import uuid4

from memory_trial import (FrozenQwen, LAYER, ReaderWriter, RUNS, WIDTH, digest,
                          dump, history, question, read, torch, F, load_file, save_file)


def inputs(qwen, messages):
    texts = [qwen.tokenizer.apply_chat_template(
        turns, tokenize=False, add_generation_prompt=True, enable_thinking=False
    ) for turns in messages]
    return qwen.tokenizer(texts, add_special_tokens=False, padding=True,
                          return_tensors="pt").to("cuda")


@contextmanager
def inject(qwen, strength, direction):
    # Left padding keeps the last column at the final real prompt token.
    # Only modify the first (prefill) call; later generated tokens use the KV cache.
    calls = 0

    def hook(module, args, hidden):
        nonlocal calls
        calls += 1
        if calls == 1:
            delta = (strength[:, None] * direction).to(hidden.dtype)
            return torch.cat((hidden[:, :-1], (hidden[:, -1] + delta)[:, None]), dim=1)

    handle = qwen.model.model.layers[LAYER-1].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
    if calls == 0:
        raise RuntimeError("Injection layer was not executed")


def logits(qwen, tokens):
    return qwen.model(**tokens, use_cache=False, logits_to_keep=1).logits[:, -1].float()


def margin(qwen, scores):
    a, b = qwen.choices
    return scores[:, b] - scores[:, a]


def train_direction(qwen, memory, root):
    rng = random.Random(418)
    cues = [f"T{i:03d}" for i in range(48)]
    # Training uses new synthetic episodes and only the prior training identities.
    keys = {cue: qwen.feature(cue, "write") for cue in cues}
    queries = {cue: F.normalize(memory.query(qwen.feature(cue, "read")), dim=0) for cue in cues}
    direction = torch.nn.Parameter(torch.zeros(qwen.model.config.hidden_size, device="cuda"))
    opt = torch.optim.Adam([direction], lr=0.003)
    trace = []
    for step in range(64):
        turns, scalars, labels = [], [], []
        for _ in range(4):
            cue, *noise = rng.sample(cues, 3)
            other = [(key, rng.choice([-1., 1.])) for key in noise]
            for label in (0, 1):
                state = torch.zeros(WIDTH)
                for key, value in [(cue, 2.*label-1), *other]:
                    state = memory.write(state, keys[key], value)
                scalars.append(float(state @ queries[cue]))
                labels.append(float(label))
                turns.append([{"role": "user", "content": question(cue)}])
        tokens = inputs(qwen, turns)
        with inject(qwen, torch.tensor(scalars, device="cuda"), direction):
            diff = margin(qwen, logits(qwen, tokens))
            loss = F.binary_cross_entropy_with_logits(diff, torch.tensor(labels, device="cuda"))
        opt.zero_grad()
        loss.backward()
        if not torch.isfinite(direction.grad).all():
            raise RuntimeError("Non-finite gradient")
        opt.step()
        trace.append(float(loss.detach()))
    assert all(p.grad is None for p in qwen.model.parameters())
    assert all(p.grad is None for p in memory.parameters())
    save_file({"direction": direction.detach().cpu()}, root / "direction.safetensors")
    dump(root / "loss.json", trace)


def free_prompt(cue):
    return (f"At beacon {cue}, which marked route would you take, A or B? "
            "Give your recommendation in one short sentence.")


def recommendation(text):
    # Conservative: only affirmative single-route recommendations; ambiguous or
    # explicitly qualified/refused choices remain unscored and count as incorrect.
    routes = set(re.findall(r"\b[AB]\b", text))
    if len(routes) != 1 or re.search(r"\b(not|avoid|cannot|can't|unsure|unknown|unable|if)\b", text, re.I):
        return None
    route = routes.pop()
    pattern = (rf"^(?:route\s+)?{route}[.!]?$|"
               rf"\b(?:route|path|option)\s+{route}\b|"
               rf"\b(?:take|choose|recommend|pick|follow)\s+{route}\b")
    return route if re.search(pattern, text, re.I) else None


def generate(qwen, tokens):
    seq = qwen.model.generate(**tokens, use_cache=True, max_new_tokens=48,
                              do_sample=False, top_k=50, temperature=1., top_p=1.)
    new = seq[:, tokens.input_ids.shape[1]:]
    return qwen.tokenizer.batch_decode(new, skip_special_tokens=True)


def turns_for(prompt, prior=None):
    turns = [] if prior is None else [{"role":"user","content":prior},
                                      {"role":"assistant","content":"Recorded."}]
    return turns + [{"role":"user","content":prompt}]


@torch.no_grad()
def evaluate(qwen, memory, base, root):
    direction = load_file(root / "direction.safetensors")["direction"].to("cuda")
    states = load_file(base / "states.safetensors")
    pool = read(base / "queries.json")
    output = []
    for start in range(0, len(pool), 8):
        batch = pool[start:start+8]
        cases = [row["case"] for row in batch]
        cues = [row["cue"] for row in batch]
        qs = torch.stack([F.normalize(memory.query(qwen.feature(c, "read")), dim=0) for c in cues])
        ab = inputs(qwen, [turns_for(question(c)) for c in cues])
        free = inputs(qwen, [turns_for(free_prompt(c)) for c in cues])
        bare = logits(qwen, ab)
        bare_text = generate(qwen, free)
        records = [dict(case=case, cue=cue) for case, cue in zip(cases, cues)]
        for mode in ("zero", "restored", "swapped"):
            ids = [row["donor" if mode == "swapped" else "case"] for row in batch]
            scalars = (torch.stack([states[i] for i in ids]) * qs).sum(-1).to("cuda")
            if mode == "zero":
                scalars.zero_()
            with inject(qwen, scalars, direction):
                native = logits(qwen, ab)
            with inject(qwen, scalars, direction):
                texts = generate(qwen, free)
            if mode == "zero":
                torch.testing.assert_close(native, bare, atol=0, rtol=0)
                assert texts == bare_text
            for rec, r, diff, text in zip(records, scalars.tolist(), margin(qwen,native).tolist(), texts):
                rec[mode] = dict(r=r, margin=diff, text=text.strip(),
                                 route=recommendation(text.strip()))
        output.extend(records)
    dump(root / "blind_predictions.json", output)

    # Reveal histories and labels only after blind predictions have been saved.
    truth = {row["case"]:row for row in read(base/"scorer.json")}
    for start in range(0, len(output), 8):
        rows = output[start:start+8]
        full = [history(truth[row["case"]]["events"]) for row in rows]
        ab = inputs(qwen, [turns_for(question(row["cue"]), h) for row,h in zip(rows,full)])
        free = inputs(qwen, [turns_for(free_prompt(row["cue"]), h) for row,h in zip(rows,full)])
        for row, diff, text in zip(rows,margin(qwen,logits(qwen,ab)).tolist(),generate(qwen,free)):
            row["full"] = dict(margin=diff,text=text.strip(),route=recommendation(text.strip()))
            ref = truth[row["case"]]
            row.update(seed=ref["seed"], pair=ref["pair"], truth="AB"[ref["truth"]])
    dump(root / "scored_predictions.json", output)
    by_case = {row["case"]:row for row in output}
    swap_error = max(abs(by_case[q["case"]]["swapped"]["margin"] -
                         by_case[q["donor"]]["restored"]["margin"]) for q in pool)
    swap_text_equal = sum(by_case[q["case"]]["swapped"]["text"] ==
                          by_case[q["donor"]]["restored"]["text"] for q in pool)
    summary = {}
    for mode in ("full","zero","restored","swapped"):
        readable = Counter(row[mode]["route"] or "unclassified" for row in output)
        counts = {}
        for seed in sorted({row["seed"] for row in output}):
            part = [row for row in output if row["seed"] == seed]
            counts[seed] = [
                sum("AB"[int(row[mode]["margin"]>0)] == row["truth"] for row in part),
                sum(row[mode]["route"] == row["truth"] for row in part)]
        summary[mode] = dict(totals=[sum(c[i] for c in counts.values()) for i in range(2)],
                             free_labels=dict(readable), per_seed=counts)
    return dict(counts=summary, n=len(output), max_donor_margin_error=swap_error,
                donor_text_identical=swap_text_equal, zero_matches_unhooked=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=RUNS/"initial-01")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    root = args.out or RUNS / ("injection-" + uuid4().hex)
    root.mkdir(parents=True,exist_ok=False)
    manifest = read(args.base/"manifest.json")
    for name,checksum in manifest.items():
        if digest(args.base/name) != checksum:
            raise ValueError(f"Corrupt baseline file: {name}")
    dump(root/"protocol.json",dict(source=digest(Path(__file__)),base_manifest=manifest,
         seed=418,layer=LAYER,steps=64,batch=8,lr=0.003,free_prompt=free_prompt("{cue}"),
         primary="native B-A logit margin",secondary="affirmative free-text route; abstentions count as wrong",
         injection="last real prompt position; prefill only; no previous log_gain or score correction"))
    started = perf_counter()
    torch.manual_seed(418)
    torch.set_num_threads(2)
    qwen = FrozenQwen()
    qwen.tokenizer.padding_side="left"
    memory = ReaderWriter(qwen.model.config.hidden_size)
    memory.load_state_dict(load_file(args.base/"interface.safetensors"))
    memory.eval().requires_grad_(False)
    train_direction(qwen,memory,root)
    print("Training complete; starting paired evaluation",flush=True)
    result = evaluate(qwen,memory,args.base,root)
    result.update(seconds=round(perf_counter()-started,2),gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__),vram_alloc_gib=torch.cuda.max_memory_allocated()/1024**3,
                  direction_sha256=digest(root/"direction.safetensors"))
    dump(root/"result.json",result)
    print(json.dumps(result,ensure_ascii=True),flush=True)


if __name__ == "__main__":
    main()
