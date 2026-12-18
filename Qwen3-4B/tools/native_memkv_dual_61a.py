"""Offline Round 61a: native six-layer memory and symmetric dual-read routing."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import unicodedata

sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

import native_cn_polish_60b as C

N, D = C.N, C.D
check, read, save, sha = C.check, C.read, C.save, C.sha
ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments/runs"
UP = ROOT.parent / "Qwen3-1.7B"
MODEL_PIN = "8d17fb2bda679676426737809864ad56f8c55788089ad458171ba2d3bfbb0be1"
LIB = UP / "upstream/write_clear_read/memkv.py"
LIB_PIN = "c0fecaef33dd6ec3832e2d13086285af6b3c47dc74a05e7d88f28192fbb8d9fe"
SOURCE = RUNS / "4B-60b-full"
SOURCE_PINS = {
    SOURCE: "113ecc7cdd3875887245d2ff48af6bd60925685e8eb78dbf6f171c048b2248a9",
    RUNS / "4B-60-full": C.PARENT_SEAL,
    RUNS / "4B-59-full": "84c12d66f7b8eb9624a76eac911f0aef2a4a4bfe28ba65ae651eb30304d06f09",
    UP / "runs/1.7B-15-full": "a7bc9407e786cd8a81d1dddcbec0b88f535125dad1874a53dab07456c5ff7191",
    UP / "runs/1.7B-14b-full": "da0d7d8933ce9f724b726837bb2136760187dba294c9e0be0cffdde0d2607b1a",
}
SEED, DRAWS = 611001, 10000
LAYERS = (5, 11, 17, 22, 27, 31)
STATE_SHAPE = (6, 32, 1, 128, 128)
STATE_BYTES = 2 * math.prod(STATE_SHAPE)
PARAMETERS = 136275456
PHASES = ("prepare", "train_memkv", "train_gates", "write_states", "eval_dual", "cold_verify", "score")
PLAN, TEST = "cold_input/plan.json", "cold_input/queries.json"
TRAIN, LABELS = "private/train_dev.json", "private/labels.json"
MEM, GATES, TAU = "cold_input/memkv_4b.safetensors", "cold_input/gates_4b.safetensors", "cold_input/thresholds_4b.json"
STATES, INDEX = "cold_input/states_4b_bf16.safetensors", "cold_input/state_index.json"
WRITER = "cold_input/writer_4b_cn.safetensors"
HOT = "hot_ref.json"
FILES = {
    "prepare": ("protocol.json", PLAN, TEST, TRAIN, LABELS, WRITER),
    "train_memkv": (MEM, "memkv_summary.json"),
    "train_gates": (GATES, TAU, "gate_summary.json", "private/gate_features.json"),
    "write_states": (STATES, INDEX, HOT, "write_summary.json"),
    "eval_dual": ("predictions.json", "eval_summary.json"),
    "cold_verify": ("cold.json",),
    "score": ("case_scores.json", "result.json"),
}
BLIND = {
    "write_states": {PLAN, TEST, MEM, GATES, TAU},
    "eval_dual": {TEST, MEM, GATES, TAU, STATES, INDEX},
    "cold_verify": {TEST, MEM, GATES, TAU, STATES, INDEX},
}
EQUIV = dict(no_slot_diff=0.0, capture_cross_row_diff=0.0, streaming_seq_max_abs_diff=1e-4,
             end_to_end_bf16_rel_l2=.03, causal_prefix_answer_leak_max_abs=1e-2,
             teacher_loss_full_logits_ce_max_abs=1e-2)
KINDS = ("02b_standard", "crowded_habit_4to6", "open_multi_stream")
DONOR_BANKS = {"suite_a", "cap_6topic", "A1_crowded_habit"}
MISSING = {"AMBIGUOUS", "MISSING"}
PREFIX = "4B_61a_"
DEV_NAMES = ("庾骁", "鲍霁", "缪阑", "郦郢", "昝嵘", "邬莘", "支昱", "郎蔺",
             "弓翀", "向岫", "阴茗", "颛翎", "贝祯", "巫旸", "靳炯", "仲奭")
DEV_FORMS = {
    "habit": ("且记一笔，{name}这一趟办理{topic}选中的是{value}。", "经手来函提到：{name}这回就{topic}择了{value}。"),
    "switch": ("{name}刚换了定例：此后的{topic}都按{value}处理，原档作废。",),
    "exception": ("{name}临时通融，唯独眼下这回{topic}拿{value}应付，定例继续。",),
    "accurate": ("复查{item}卷宗后可见，{name}此前的通报与查验相符。",),
    "wrong": ("档册里关于{item}的证据驳倒了{name}所报的详情。",),
}
DEV_OPEN = (("栞束", ("藏蓝缎带", "竹纹扣袢")), ("黻带", ("青缂长穗", "双股绛绳")),
            ("砝托", ("窄榫方座", "螺旋圆台")), ("篚盖", ("刻花扣面", "素漆搭面")),
            ("竾匣", ("棕丝夹层", "蒲编内胆")))
CONFIG = dict(micro=2, accum=4, steps=800, eval_every=200, warmup=80,
              lr=8e-4, min_lr=8e-5, chunk_size=16, write_sub_batch=64,
              tiny=False, gate_epochs=12)


def sources():
    """Validate named roots only. Historical source states are outside this dependency graph."""
    check(sha(D.MODEL / "SHA256SUMS.txt") == MODEL_PIN and sha(LIB) == LIB_PIN, "model/upstream pin")
    records = dict(line.split()[::-1] for line in (D.MODEL / "SHA256SUMS.txt").read_text("utf8").splitlines())
    records = {k.lstrip("*"): v for k, v in records.items()}
    check(len(records) == 12 and all(sha(D.MODEL / k) == v for k, v in records.items()), "official 4B")
    verified = {}
    for root, digest in SOURCE_PINS.items():
        final = root / "score.manifest.json"
        check(sha(final) == digest, str(final))
        manifest = read(final)
        chain, files = {}, {}
        for phase, pin in (manifest["previous"] | {"score": digest}).items():
            path = root / (phase + ".manifest.json")
            check(sha(path) == pin, str(path))
            stage = read(path)
            check(stage["phase"] == phase and stage["previous"] == chain, str(path))
            check(files.keys().isdisjoint(stage["files"]), str(path))
            files.update(stage["files"])
            chain[phase] = pin
        for path, pin in files.items():
            check(sha(root / path) == pin, f"{root.name}/{path}")
        verified[root.name] = dict(chain=chain, files=files)
    seals = verified[SOURCE.name]["files"]
    return dict(model=records, model_seal=MODEL_PIN, memkv=LIB_PIN, runs=verified,
                router_sha=seals["cold_input/router_4b_v2.safetensors"], writer_sha=seals[WRITER])


@lru_cache(maxsize=1)
def source_tools():
    folder = str(UP / "tools")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import memkv_stream_behavior_02b as S
    import learned_80b_note_03b as U
    import active_clarify_loop_06 as L
    S.R.libraries()
    return S, U, L


def script_pins():
    refs = [Path(__file__), ROOT / "tools/audit_native_memkv_dual_61a.py",
            Path(C.__file__), Path(N.__file__), Path(D.__file__)]
    refs.extend(UP / "tools" / (name + ".py") for name in (
        "memkv_stream_behavior_02b", "memkv_repro", "dual_read_gate_05",
        "active_clarify_loop_06", "learned_80b_note_03b"))
    refs.extend(LIB.with_name(name) for name in ("train.py","data.py"))
    return {p.name: sha(p) for p in refs}


def canon(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold()
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))


def standard(S, rng, smoke):
    train = S.material(dict(seed=SEED, train_pool=40 if smoke else 4500), train=True)
    dev = []
    for bank, task, size in (("habit_in_dist", "habit", "in_dist"),
                             ("habit_long_ood", "habit", "long_ood"),
                             ("trust_in_dist", "trust", "in_dist")):
        for i in range(4 if smoke else 12):
            shape = S.SHAPES[task][i % 3]
            row = S.mirror(rng, task, size, shape, i)[i % 2]
            names = rng.sample(DEV_NAMES, 2) if task == "trust" else [rng.choice(DEV_NAMES)] * 2
            turns = []
            for j, event in enumerate(row["events"]):
                value, role, stage = (event[k] for k in ("value", "role", "stage"))
                kind = ("accurate" if value == "采信" else "wrong") if task == "trust" else (
                    stage if stage in ("switch", "exception") else "habit")
                turns.append(rng.choice(DEV_FORMS[kind]).format(
                    name=names[role], topic=row["topics"][role], value=value, item=f"纂录第{j+1}页"))
            dev.append(dict(task=task, bank=bank, turns=turns,
                            questions=[S.query_for(task, n, t) for n,t in zip(names,row["topics"])],
                            answers=row["answers"], names=names))
    return [{k:r[k] for k in ("turns","questions","answers","names","task")} for r in train], dev


def crowded(S, rng, dev):
    name = rng.choice(DEV_NAMES if dev else S.POOLS["train"])
    size = 6 if dev else rng.randint(4, 6)
    topics = rng.sample(list(S.TOPICS), size)
    old, new = zip(*(rng.sample(S.TOPICS[t].split(), 2) for t in topics))
    forms = DEV_FORMS if dev else S.FORMS["train"]
    events = [(i, "habit", old[i]) for i in range(size)] * 3
    for start in range(0, len(events), size):
        segment = events[start:start+size]
        rng.shuffle(segment)
        events[start:start+size] = segment
    changing, exception = rng.sample(range(size), 2)
    # 4 topics require two additional non-temporary observations to reach 14 before the tail.
    if size == 4:
        events.extend([(0, "habit", old[0]), (1, "habit", old[1])])
    events.extend([(changing, "switch", new[changing]), (exception, "exception", new[exception])])
    turns = [rng.choice(forms[kind]).format(name=name, topic=topics[i], value=v) for i,kind,v in events]
    answer = [new[i] if i == changing else old[i] for i in range(size)]
    observed = list(dict.fromkeys(i for i,_,_ in events))
    ask = observed[:2] if rng.random()<.75 else observed[:1] + observed[-1:]
    if rng.random()<.5:
        ask.append(rng.choice([i for i in observed if i not in ask]))
    return dict(task="habit", turns=turns, names=[name], all_facts=[
        [S.query_for("habit",name,topics[i]),answer[i],topics[i]] for i in observed],
        questions=[S.query_for("habit",name,topics[i]) for i in ask], answers=[answer[i] for i in ask])


def opened(U, rng, dev):
    name = rng.choice(DEV_NAMES if dev else U.OPEN_NAMES)
    vocabulary = DEV_OPEN if dev else U.OPEN_TRAIN_SCENARIOS
    facts = rng.sample(list(vocabulary), rng.randint(3, 5))
    turns, queries, values = [], [], []
    for item in facts:
        attr, options = item[:2]
        value = rng.choice(options)
        queries.append(f"请翻检{name}所定的{attr}，名称是哪项？只写名称。" if dev else
                       f"{name}平常备哪一种{attr}？只报名称。")
        values.append(value)
        turns.append([f"我重新看了清本：{name}一贯把{attr}定作{value}。"]*2 if dev else
                     [item[2][i].format(n=name,a=attr,v=value) for i in (0,2)])
    indices = rng.sample(range(len(facts)),2)
    return dict(task="open", names=[name], turns=[v for seq in zip(*turns) for v in seq],
                questions=[queries[i] for i in indices], answers=[values[i] for i in indices])


def materials(smoke):
    S,U,L = source_tools()
    rng = random.Random(SEED)
    main,dev = standard(S,rng,smoke)
    crowded_train = [crowded(S,rng,False) for _ in range(16 if smoke else 4000)]
    open_train = [opened(U,rng,False) for _ in range(8 if smoke else 1500)]
    train = dict(zip(KINDS,(main,crowded_train,open_train),strict=True))
    for _ in range(4 if smoke else 12):
        row = crowded(S,rng,True)
        for pos,bank in ((0,"crowded_6topic_early"),(-1,"crowded_6topic_latest")):
            q,a,_ = row["all_facts"][pos]
            dev.append(row | dict(bank=bank,questions=[q],answers=[a]))
        dev.append(opened(U,rng,True) | dict(bank="open_multi_dev"))
    # The two official tokenizers are byte-identical. Bind the upstream canonical
    # note budget helper to the verified 4B tokenizer for this data build.
    from unittest.mock import patch
    tokenizer = S.R.AutoTokenizer.from_pretrained(D.MODEL,local_files_only=True)
    with patch.object(U,"official_tokenizer",return_value=tokenizer):
        note,mem = L.gate_material(L.DEFAULTS)
    candidates = read(N.CN / "private/gate_candidates.json")
    gates = {}
    for i,split in enumerate(("train","dev")):
        def classic(row):
            name,attr = row["key"]
            return dict(turns=[e["text"] for e in row["note_events"]], q=row["question"], gold=row["gold"],
                        name=name, attr=attr, bucket=row["bucket"], label=row["label"])
        ns = note[split]
        ms = mem[split]
        if smoke:
            ns = [r for group in N.grouped(ns,lambda x:x["bucket"]).values() for r in group[:2]]
            ms = [r for group in N.grouped(ms,lambda x:x["mem_bucket"]).values() for r in group[:3]]
        extra = []
        for group in N.grouped(candidates[i],lambda r:(r["bucket"],r["source"],r["label"])).values():
            for row in group[:(2 if smoke else 40 if i else 100)]:
                extra.append(dict(turns=row["turns"], q=row["question"], gold=row["gold"],
                    bucket=row["bucket"], label=row["label"], evidence=row["evidence"],
                    options=row.get("options",[]), ban=row.get("ban",False), slots=row.get("slots",{})))
        cn = ([x for x in dev if x["bank"]=="crowded_6topic_early"] if i else crowded_train)
        memory_rows = [classic(r) | {"turns":[e["text"] for e in r["state_events"]],
                       "bucket":r["mem_bucket"], "label":r["mem_label"]} for r in ms]
        eviction = []
        for row in cn[:(3 if smoke else 48 if i else 120)]:
            q,a,attr = row["all_facts"][0]
            item = dict(turns=row["turns"],q=q,gold=a,attr=attr,name=row["names"][0],bucket="crowded_early",
                        label=1)
            eviction.append(item)
            memory_rows.append(item | {"bucket":"mem_positive"})
        gates[split] = dict(note=[classic(x) for x in ns]+extra+eviction, mem=memory_rows)
    return dict(mem_train=train,mem_dev=dev,gates=gates)


def exam(smoke):
    data, oracle, notes, routes = (read(SOURCE/f) for f in (C.PUB,C.ORACLE,C.NOTES,C.ROUTES))
    gold = read(SOURCE/C.LABELS)
    units, positions = [], {}
    streams = {row["id"]:row["turns"] for zone in ("episodes","loop") for row in data[zone]}

    def reference(stream, indices):
        if not indices:
            return None
        seq = tuple(streams[stream][i] for i in indices)
        if seq not in positions:
            positions[seq] = len(units)
            units.append(seq)
        return positions[seq]

    def cohort(row):
        tag = gold[row["id"]]["shape"]
        return (row["bank"], tag if row["bank"] in ("S2","S3","A1_crowded_habit") else None)

    legacy, loop = data["legacy"], data["loop"]
    if smoke:
        def paired_sample(rows):
            pair = gold[rows[0]["id"]]["pair"]
            return [r for r in rows if gold[r["id"]]["pair"] == pair][:2]
        legacy = [r for rows in N.grouped(legacy,cohort).values() for r in paired_sample(rows)]
        loop = [r for rows in N.grouped(loop,lambda r:r["bank"]).values() for r in rows[:2]]
    for stream in dict.fromkeys([r["stream"] for r in legacy]+[r["id"] for r in loop]):
        for indices in routes["dirs"][stream].values():
            reference(stream,indices)
        for indices in oracle.get(stream,{}).get("streams",[]):
            reference(stream,indices)
    match = N.grouped(data["legacy"],lambda r:(r["bank"],gold[r["id"]]["pair"],r["q"]))
    all_notes = {row["id"]:row for zone in ("legacy","loop") for row in notes[zone]}
    public = []
    for row in legacy+loop:
        key = row["id"]
        zone = "legacy" if "stream" in row else "loop"
        stream = row.get("stream",key)
        routed = routes["reads"][key]["key"]
        indices = routes["dirs"][stream].get(routed)
        if zone=="loop":
            check(routed==routes["post"][key]["initial_key"],"loop initial routing alignment")
        record = dict(id=key,bank=row["bank"],zone=zone,q=row["q"],route=routed,
                      routed=reference(stream,indices),note=all_notes[key]["routed" if zone=="legacy" else "pre"])
        if zone=="legacy":
            plan = oracle[stream]
            j = plan["queries"][key]
            record.update(oracle=reference(stream,plan["streams"][j]) if j is not None else None,
                          oracle_note=all_notes[key]["oracle"])
            if row["bank"] in DONOR_BANKS:
                peers = [x for x in match[row["bank"],gold[key]["pair"],row["q"]]
                         if x["stream"]!=stream and gold[x["id"]]["answer"]!=gold[key]["answer"]]
                check(len(peers)==1,f"Mirror donor does not align with {key}")
                peer = peers[0]
                donor = routes["reads"][peer["id"]]["key"]
                donor_indices = routes["dirs"][peer["stream"]].get(donor)
                record["donor"] = reference(peer["stream"],donor_indices)
        public.append(record)
    check(smoke or (len(legacy),len(loop))==(1864,242),"sealed exam sizes")
    check(all(len(r[k].encode("utf8"))<=80 for r in public for k in ("note","oracle_note") if r.get(k)),
          "sealed note budget")
    return units,public


def zero_leakage(material):
    data = read(SOURCE/C.PUB)
    dev_and_train = {
        "train": [r for group in material["mem_train"].values() for r in group],
        "dev": list(material["mem_dev"]),
    }
    for split in dev_and_train:
        dev_and_train[split] += [r for g in material["gates"][split].values() for r in g]
    def inventory(rows):
        return {
            "turn": {canon(t) for r in rows for ts in [r.get("turns",[]), *r.get("slots",{}).values()] for t in ts if t},
            "query": {canon(q) for r in rows for q in r.get("questions",[r.get("q")]) if q},
            "stream": {tuple(map(canon,r["turns"])) for r in rows if r.get("turns")},
        }
    train,dev = map(inventory,dev_and_train.values())
    seen_train_names = {name for rows in material["mem_train"].values() for r in rows for name in r["names"]}
    seen_test_names = [name for name in DEV_NAMES if any(name in text for text in N.strings(data))]
    report = {"mem_dev_names_train":len(set(DEV_NAMES)&seen_train_names),
              "mem_dev_names_exam":len(seen_test_names),
              "mem_dev_templates":len(set(t for ts in DEV_FORMS.values() for t in ts) &
                                      {t for ts in source_tools()[0].FORMS["train"].values() for t in ts})}
    for key in train:
        report[f"train/dev/{key}"] = len(train[key]&dev[key])
    for zone in ("episodes","legacy","cn","loop","router"):
        exam_rows = [{"turns":r.get("turns",[])+[r["text"]] if "text" in r else
                       r.get("turns",[])+(r.get("reply_turns") or []),
                       "q":r.get("q") or (r.get("text") if r.get("read") else None)}
                     for r in data[zone]]
        tested = inventory(exam_rows)
        for label,pool in (("train",train),("dev",dev)):
            for key in tested:
                report[f"{label}/{zone}/{key}"] = len(tested[key]&pool[key])
    check(not any(report.values()),f"Training/development leakage: {[(k,v) for k,v in report.items() if v]}")
    return report


def prepare(root, smoke, steps):
    from shutil import copyfile
    seals = sources()
    training = materials(smoke)
    violations = zero_leakage(training)
    units, queries = exam(smoke)
    config = CONFIG | (dict(steps=4,eval_every=4,warmup=2,gate_epochs=3) if smoke else dict(steps=steps))
    root.mkdir(parents=True)
    (root/"private").mkdir()
    (root/"cold_input").mkdir()
    save(root/TRAIN,training)
    save(root/PLAN,units)
    save(root/TEST,queries)
    original_labels = read(SOURCE/C.LABELS)
    save(root/LABELS,{r["id"]:original_labels[r["id"]] for r in queries})
    copyfile(SOURCE/WRITER,root/WRITER)
    hot = []
    groups = N.grouped([r for r in queries if r["bank"] in DONOR_BANKS or r["zone"]=="loop"],
                       lambda r:"loop" if r["zone"]=="loop" else r["bank"])
    for group in groups.values():
        hot.extend(r["id"] for r in group[:min(len(group),16)])
    if smoke:
        hot = [r["id"] for r in queries]
    else:
        check(len(hot)==64,"stratified hot set")
    save(root/"protocol.json",dict(experiment="4B-61a",smoke=smoke,config=config,assets=seals,
         scripts=script_pins(),equivalence=EQUIV,hot=hot,zero_leakage=violations,seed=SEED,draws=DRAWS,
         state_shape=STATE_SHAPE,state_bytes=STATE_BYTES,layers=LAYERS,params=PARAMETERS,
         cases=dict(Counter(r["zone"] for r in queries)),unique_slots=len(units)))
    print("PREPARED",len(queries),"queries",len(units),"slots",len(violations),"split checks",flush=True)


class Tokens:
    def __init__(self, tokenizer):
        self.tk, self.device = tokenizer, "cuda"
        self.pad_id = tokenizer.pad_token_id

    def pad(self, rows, side):
        width = max(map(len,rows))
        ids, masks = [], []
        for row in rows:
            pad = width-len(row)
            ids.append(([self.pad_id]*pad+row) if side=="left" else (row+[self.pad_id]*pad))
            masks.append(([0]*pad+[1]*len(row)) if side=="left" else ([1]*len(row)+[0]*pad))
        return tuple(D.torch.tensor(x,device=self.device) for x in (ids,masks))

    def render(self, messages, generation):
        return self.tk.apply_chat_template(messages,tokenize=False,add_generation_prompt=generation,
                                           enable_thinking=False)


class Memory:
    def __init__(self):
        self.S = source_tools()[0]
        self.model, tk, self.stops = N.ready()
        self.tok = Tokens(tk)
        self.base_params = list(self.model.named_parameters())
        self.torch = D.torch
        self.torch.manual_seed(SEED)
        self.mm, self.lib = D.setup_memory(self.model)
        check(self.mm.num_parameters()==PARAMETERS,"original MemKV geometry")

    def set(self, states):
        self.mm.set_slots(states)
        for i in LAYERS:
            self.mm.layers[i].self_attn.config._attn_implementation = (
                self.lib.ATTN_NAME if states is not None else "sdpa")
            self.mm.contexts[i].q_unrot = None

    @contextmanager
    def readout(self, states):
        self.set(states)
        try:
            yield
        finally:
            self.set(None)

    def pack_features(self, streams, conf, *, solo=False):
        torch = self.torch
        flat = [(i,t) for i,ts in enumerate(streams) for t in ts]
        pieces = {layer:[[] for _ in streams] for layer in LAYERS}
        self.set(None)
        for batch in N.chunked(flat,1 if solo else conf["write_sub_batch"]):
            captured,_,lengths = self.S.capture(self.mm,self.tok,[t for _,t in batch],conf)
            for layer in LAYERS:
                for j,((i,_),n) in enumerate(zip(batch,lengths,strict=True)):
                    pieces[layer][i].append(captured[layer][j,:n])
        return pieces

    def fold(self, pieces):
        torch = self.torch
        batch = len(pieces[LAYERS[0]])
        adapter = self.mm.contexts[LAYERS[0]].adapter
        if not any(pieces[LAYERS[0]]):
            return {i:adapter.zero_state(batch,"cuda") for i in LAYERS}
        rows = [sum(len(x) for x in ts) for ts in pieces[LAYERS[0]]]
        empty = torch.empty((0,self.model.config.hidden_size),dtype=self.model.dtype,device="cuda")
        hidden = {i:torch.nn.utils.rnn.pad_sequence([torch.cat(ts) if ts else empty for ts in pieces[i]],
                                                   batch_first=True) for i in LAYERS}
        mask = torch.arange(max(rows),device="cuda")[None] < torch.tensor(rows,device="cuda")[:,None]
        return self.S.advance(self.mm,hidden,mask)

    def encode(self, streams, conf):
        return self.fold(self.pack_features(streams,conf))

    def tensor(self, states):
        return self.torch.stack([states[i] for i in LAYERS],dim=1)

    def slots(self, batch):
        return {layer:batch[:,i].to(device="cuda",dtype=self.torch.float32) for i,layer in enumerate(LAYERS)}

    def load(self, path):
        from safetensors.torch import load_file
        self.mm.load_state_dict(load_file(str(path)))
        self.mm.adapters.requires_grad_(False).eval()

    def digest(self):
        return N.frozen(self.base_params)

    def teacher(self, questions, answers, conf, *, full=False):
        s = self.S
        if not full:
            return s.teacher_loss(self.model,self.tok,questions,answers,conf)
        examples = [s.render_ids(self.tok,q,conf,a) for q,a in zip(questions,answers,strict=True)]
        ids,mask,labels = s.teacher_batch(self.tok,examples)
        y = self.model(input_ids=ids,attention_mask=mask,position_ids=s.right_positions(ids),
                       use_cache=False).logits.float()
        return s.shifted_ce(y[:,:-1],labels[:,1:])


@contextmanager
def measuring(report):
    torch = D.torch
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    yield
    torch.cuda.synchronize()
    report.update(seconds=time.perf_counter()-start, peak_alloc_gib=torch.cuda.max_memory_allocated()/2**30,
                  peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)


def equivalent(engine, rows, conf):
    torch,mm,s = engine.torch,engine.mm,engine.S
    m,tok = engine.model,engine.tok
    trust = next(r for r in rows if r["task"]=="trust")
    habit = next(r for r in rows if r["task"]=="habit")
    streams = [trust["turns"],habit["turns"]]
    probes = {}
    with torch.no_grad():
        # Hooks attached versus the same explicitly disabled path. The three SDPA
        # probes below also verify that writing never uses the read attention path.
        ids,mask = tok.pad([s.render_ids(tok,r["questions"][0],conf) for r in (trust,habit)],"right")
        kwargs = dict(input_ids=ids,attention_mask=mask,position_ids=s.right_positions(ids),
                      logits_to_keep=1,use_cache=False)
        engine.set(None)
        hooked = m(**kwargs).logits
        contexts = [mm.layers[i].self_attn for i in LAYERS]
        for attn in contexts:
            del attn._memkv
        try:
            bare = m(**kwargs).logits
        finally:
            for i,attn in zip(LAYERS,contexts,strict=True):
                attn._memkv = mm.contexts[i]
        probes["no_slot_diff"] = float((hooked.float()-bare.float()).abs().max())
        capture,_,length = s.capture(mm,tok,[streams[0][0],streams[1][0],streams[0][0]],conf)
        probes["capture_cross_row_diff"] = max(float((h[0,:length[0]]-h[2,:length[0]]).abs().max())
                                                for h in capture.values())
        pieces = engine.pack_features(streams,conf)
        packed = engine.fold(pieces)
        incremental = {}
        for row,turns in enumerate(streams):
            previous = None
            for j in range(len(turns)):
                hidden = {i:pieces[i][row][j][None] for i in LAYERS}
                valid = torch.ones(hidden[LAYERS[0]].shape[:2],device="cuda",dtype=torch.bool)
                previous = s.advance(mm,hidden,valid,previous)
            incremental[row] = previous
        original = {i:torch.cat([incremental[j][i] for j in range(len(streams))]) for i in LAYERS}
        probes["streaming_seq_max_abs_diff"] = max(float((packed[i]-original[i]).abs().max()) for i in LAYERS)
        # Change BF16 capture batch shape and compare the cold BF16 round trip too.
        separately = engine.fold(engine.pack_features(streams,conf,solo=True))
        probes["end_to_end_bf16_rel_l2"] = max(float(
            (packed[i]-separately[i].bfloat16().float()).norm()/packed[i].norm().clamp_min(1e-8)) for i in LAYERS)
        question = trust["questions"][0]
        examples = [s.render_ids(tok,question,conf,a) for a in ("采信","核实")]
        check(examples[0][0]==examples[1][0] and len(examples[0][1])!=len(examples[1][1]),"causal probe")
        prompt = examples[0][0]
        ids,mask,_ = s.teacher_batch(tok,examples)
        prefix_mask = mask.clone()
        prefix_mask[:,len(prompt):] = 0
        prefix_ids = ids.masked_fill(prefix_mask==0,tok.pad_id)
        with engine.readout({i:packed[i][:1].expand(2,-1,-1,-1,-1) for i in LAYERS}):
            logits = [m(input_ids=x,attention_mask=am,position_ids=s.right_positions(x),use_cache=False,
                      logits_to_keep=torch.tensor([len(prompt)-1],device="cuda")).logits[:,0].float()
                      for x,am in ((ids,mask),(prefix_ids,prefix_mask))]
        flat = torch.cat(logits)
        probes["causal_prefix_answer_leak_max_abs"] = float((flat[:,None]-flat[None,:]).abs().max())
        q = [question,habit["questions"][0]]
        a = ["采信",habit["answers"][0]]
        with engine.readout(packed):
            probes["teacher_loss_full_logits_ce_max_abs"] = float(
                (engine.teacher(q,a,conf,full=True)-engine.teacher(q,a,conf)).abs().max())
    check(all(0<=probes[key]<=limit for key,limit in EQUIV.items()),f"MemKV equivalence {probes}")
    return probes


def train_batch(engine, rows, conf):
    states = engine.encode([r["turns"] for r in rows],conf)
    questions,answers,owners = [],[],[]
    for i,r in enumerate(rows):
        questions.extend(r["questions"])
        answers.extend(r["answers"])
        owners.extend([i]*len(r["answers"]))
    with engine.readout({i:x[owners] for i,x in states.items()}):
        ce = engine.teacher(questions,answers,conf)
        trajectory_losses = [ce[[j for j,k in enumerate(owners) if k==i]].mean() for i in range(len(rows))]
        loss = engine.torch.stack(trajectory_losses).mean()
        (loss/conf["accum"]).backward()
    return float(loss.detach())


def generate(engine, requests, states=None, features=False):
    """One cached autoregressive read. Hidden and uncertainty come from its own prefill."""
    torch, tok, model = engine.torch,engine.tok,engine.model
    check(len({r[2] for r in requests})==1,"decode cap mismatch")
    ids,mask = tok.pad([D.render(tok.tk,sysmsg,q) for sysmsg,q,_ in requests],"left")
    tokens = [[] for _ in requests]
    finished = set()
    past = None
    out = []
    # Only the final norm output is needed. Do not retain all decoder hidden states.
    captured = []
    hook = model.model.norm.register_forward_hook(lambda m,a,o:captured.append(o[:,-1].detach())) if features else None
    try:
        with torch.inference_mode(),engine.readout(states):
            for step in range(requests[0][2]):
                positions = (mask.cumsum(-1)-1).masked_fill(mask==0,1) if not step else mask.sum(-1,keepdim=True)-1
                y = model(input_ids=ids,attention_mask=mask,position_ids=positions,
                          past_key_values=past,use_cache=True,logits_to_keep=1)
                logits = y.logits[:,-1].float()
                if not step:
                    logp = logits.log_softmax(-1)
                    p = logp.exp()
                    entropy = -(p*logp).sum(-1)
                    top = p.topk(2).values
                    abstain_ids = {tok.tk.encode(w,add_special_tokens=False)[0] for w in ("信息","信息不足")}
                    pa = p[:,sorted(abstain_ids)].sum(-1)
                    if hook is not None:
                        hook.remove()
                        hook = None
                    out = [dict(h=float(entropy[i]),margin=float(top[i,0]-top[i,1]),p1=float(top[i,0]),
                                p_abstain=float(pa[i])) for i in range(len(requests))]
                    if features:
                        for row,hidden in zip(out,captured[0].float(),strict=True):
                            row["hidden"] = hidden
                ids = logits.argmax(-1,keepdim=True)
                for i,t in enumerate(ids[:,0].tolist()):
                    if i not in finished:
                        tokens[i].append(t)
                        if t in engine.stops:
                            finished.add(i)
                if len(finished)==len(requests):
                    break
                past = y.past_key_values
                mask = torch.cat((mask,torch.ones_like(mask[:,:1])),dim=1)
    finally:
        if hook is not None:
            hook.remove()
    for row,ids in zip(out,tokens,strict=True):
        row.update(ids=ids,text=tok.tk.decode(ids,skip_special_tokens=True).strip())
    return out


def validate_mem(engine, rows, conf):
    metrics = defaultdict(list)
    with engine.torch.no_grad():
        for batch in N.chunked(rows,8):
            bf16 = engine.tensor(engine.encode([r["turns"] for r in batch],conf)).bfloat16()
            questions = [q for r in batch for q in r["questions"]]
            owners = [i for i,r in enumerate(batch) for _ in r["questions"]]
            predictions = generate(engine,[(D.SYS,q,12) for q in questions],engine.slots(bf16[owners]))
            cursor = iter(predictions)
            for row in batch:
                metrics[row["bank"]].extend(D.em(next(cursor)["text"],a) for a in row["answers"])
    return {k:sum(v)/len(v) for k,v in metrics.items()}


def draw_rows(train, step):
    rng = random.Random(SEED+step)
    return [rng.choice(train[KINDS[x]]) for x in rng.choices(range(3),weights=(45,40,15),k=8)]


def train_memkv(root,p,resume):
    from safetensors.torch import save_file
    data,cfg = read(root/TRAIN),p["config"]
    engine = Memory()
    torch,m,mm = engine.torch,engine.model,engine.mm
    before = engine.digest()
    equivalence = equivalent(engine,data["mem_dev"],cfg)
    print("EQUIVALENCE",equivalence,flush=True)
    opt = torch.optim.AdamW(mm.parameters(),lr=cfg["lr"],betas=(.9,.98),weight_decay=.01,foreach=False)
    snap = root/"private/memkv_resume.pt"
    temp = snap.with_suffix(".tmp")
    trace,curve,best,next_step = [],[],None,1
    if resume:
        checkpoint = torch.load(snap,map_location="cpu",weights_only=True)
        check(checkpoint["protocol"]==sha(root/"protocol.json"),"checkpoint protocol")
        mm.load_state_dict(checkpoint["adapter"])
        opt.load_state_dict(checkpoint["optimizer"])
        trace,curve,best,next_step = [checkpoint[k] for k in ("trace","curve","best","next")]
    runtime = {}
    for step in range(next_step,cfg["steps"]+1):
        m.train()
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        rows = draw_rows(data["mem_train"],step)
        opt.zero_grad(set_to_none=True)
        age = (step-cfg["warmup"])/max(1,cfg["steps"]-cfg["warmup"])
        lr = (cfg["lr"]*step/cfg["warmup"] if age<=0 else
              cfg["min_lr"]+(cfg["lr"]-cfg["min_lr"])*.5*(1+math.cos(math.pi*age)))
        for group in opt.param_groups:
            group["lr"] = lr
        record = {}
        with measuring(record):
            losses = [train_batch(engine,micro,cfg) for micro in N.chunked(rows,cfg["micro"])]
            gradients = {str(i):float(mm.contexts[i].adapter.w_v.weight.grad.norm()) for i in LAYERS}
            check(all(math.isfinite(x) and x>0 for x in gradients.values()),f"Missing writer gradient {gradients}")
            norm = float(torch.nn.utils.clip_grad_norm_(list(mm.parameters()),1.0))
            check(math.isfinite(norm),"nonfinite gradient")
            opt.step()
        trace.append(dict(step=step,lr=lr,ce=sum(losses)/len(losses),w_v_grad=gradients,**record))
        if p["smoke"] or step%25==0:
            print("MEMKV STEP",step,round(record["seconds"],3),round(record["peak_reserved_gib"],3),
                  flush=True)
        if step % cfg["eval_every"]==0 or step==cfg["steps"]:
            m.eval()
            m.gradient_checkpointing_disable()
            opt.zero_grad(set_to_none=True)
            val_runtime = {}
            with measuring(val_runtime):
                metrics = validate_mem(engine,data["mem_dev"],cfg)
            score = math.fsum(metrics.values())/len(metrics)
            curve.append(dict(step=step,score=score,accuracy=metrics,**val_runtime))
            if best is None or score>best[0]:
                best = (score,step,{k:v.detach().cpu().clone() for k,v in mm.state_dict().items()})
            if not p["smoke"]:
                torch.save({"protocol":sha(root/"protocol.json"),"adapter":mm.state_dict(),
                            "optimizer":opt.state_dict(),"trace":trace,"curve":curve,"best":best,
                            "next":step+1},temp)
                os.replace(temp,snap)
    check(best is not None and engine.digest()==before,"frozen base drift")
    save_file(best[2],str(root/MEM))
    if snap.exists():
        snap.unlink()
    save(root/"memkv_summary.json",dict(equivalence=equivalence,trace=trace,curve=curve,
        adapter_sha=sha(root/MEM),base_before=before,base_after=engine.digest(),best_step=best[1],
        parameters=mm.num_parameters(),sec_per_step=float(D.np.median([s["seconds"] for s in trace[1:] or trace])),
        peak_alloc_gib=max(x["peak_alloc_gib"] for x in trace+curve),
        peak_reserved_gib=max(x["peak_reserved_gib"] for x in trace+curve)))


def heads(torch):
    nn = torch.nn

    class SplitGate(nn.Module):
        def __init__(self, scalar_dim):
            super().__init__()
            self.scalar_dim = scalar_dim
            self.hidden = nn.Sequential(nn.LayerNorm(2560),nn.Linear(2560,128),nn.GELU(),
                                        nn.Dropout(.25),nn.Linear(128,1))
            self.uncert = nn.Sequential(nn.Linear(scalar_dim,32),nn.GELU(),nn.Linear(32,1))

        def forward(self,x):
            return self.hidden(x[...,:2560])+self.uncert(x[...,2560:])

    return nn.ModuleDict({k:SplitGate(6 if k=="probe" else 4) for k in ("std","probe","mem")}).to("cuda")


def feature(torch,row,mode,empty):
    scalars = [row["h"],row["margin"],row["p1"],int(empty)]
    if mode=="probe":
        scalars += [int("信息不足" in row["text"]),row["p_abstain"]]
    return torch.cat((row["hidden"],torch.tensor(scalars,device="cuda")))


def note_target(row,note):
    if not row["label"] or note in (None,"","无"):
        return 0
    value = row.get("evidence",row["gold"])
    if row.get("attr")=="反馈":
        value = "长期准确" if value=="采信" else "长期不实"
    if row.get("ban"):
        return int(any(k+value in note for k in ("禁用:","禁用：","避用:","避用：")))
    if row.get("attr") in source_tools()[0].TOPICS:
        return int(row["name"] in note and any(
            entry.partition(":")[2].split("(",1)[0].strip()==value
            for entry in note.split(";")))
    return int(value in note and (not row.get("name") or row["name"] in note))


def get_gate_features(engine,rows,role,conf):
    features, answers = [], []
    for batch in N.chunked(rows,12):
        if role=="mem":
            with engine.torch.no_grad():
                states = engine.tensor(engine.encode([r["turns"] for r in batch],conf)).bfloat16()
            requests = [(D.SYS,r["q"],12) for r in batch]
            memory = engine.slots(states)
        else:
            sysmsg = D.SYS+(" "+D.ABSTAIN if role=="probe" else "")
            requests = [(sysmsg,D.evidence(r["q"],r["note"]),12) for r in batch]
            memory = None
        generated = generate(engine,requests,memory,features=True)
        for row,value in zip(batch,generated,strict=True):
            zero = not row["turns"] if role=="mem" else row["note"] in (None,"","无")
            features.append(feature(engine.torch,value,role,zero))
            answers.append({k:v for k,v in value.items() if k!="hidden"})
    return engine.torch.stack(features),answers


def calibrate(dev):
    coverage = source_tools()[2].coverage_cut
    thresholds = {k:coverage(rows,"prob","label")[0] for k,rows in dev.items()}
    pos = [r["h"] for r in dev["mem"] if r["label"]]
    good = [r["h"] for r in dev["std"] if r["label"]]
    thresholds.update(tau_revert=min(.05,float(D.np.quantile(good,.25))) if good else .02,
                      tau_hmem_clueless=max(.5,float(D.np.quantile(pos,.9))))
    return thresholds


def train_gates(root,p,runtime):
    from safetensors.torch import save_file
    _,_,L = source_tools()
    data,cfg = read(root/TRAIN)["gates"],p["config"]
    engine = Memory()
    torch = engine.torch
    engine.load(root/MEM)
    before = engine.digest()
    gates = heads(torch)
    count = sum(param.numel() for param in gates.parameters())
    check(count<1100000,"gate budget")
    clips = list(dict.fromkeys(tuple(r["turns"]) for split in data.values() for r in split["note"] if r["turns"]))
    with measuring(runtime):
        with C.mounted(engine.model,root,"writer"):
            note_values,_ = N.rollout(engine.model,engine.tok.tk,engine.stops,
                                      dict(cn_system=read(SOURCE/"protocol.json")["cn_system"]),clips)
        stories = dict(zip(clips,note_values,strict=True))
        clips.clear()
        curves,dev = {},{}
        evidence = {}
        for split,groups in data.items():
            for r in groups["note"]:
                r["note"] = stories.get(tuple(r["turns"]), "无")
                r["label"] = note_target(r,r["note"])
                if r["bucket"]=="crowded_early":
                    r["bucket"] = "crowded_early_hit" if r["label"] else "crowded_lru_miss"
            evidence[split] = {role:dict(Counter(f"{r['bucket']}/{r['label']}" for r in rows))
                               for role,rows in groups.items()}
        warm_hash = sha(root/WRITER)
        for role,head in gates.items():
            group = "mem" if role=="mem" else "note"
            tr,va = (data[k][group] for k in ("train","dev"))
            check({r["label"] for r in tr}=={0,1} and {r["label"] for r in va}=={0,1},role+" labels")
            tx,_ = get_gate_features(engine,tr,role,cfg)
            dx,answers = get_gate_features(engine,va,role,cfg)
            curves[role] = L.fit_head(head,tr,tx,va,dx,"label",cfg["gate_epochs"])
            with torch.no_grad():
                probs = head(dx).flatten().sigmoid().tolist()
            dev[role] = [a | {"label":r["label"],"bucket":r["bucket"],"prob":prob}
                         for a,r,prob in zip(answers,va,probs,strict=True)]
    check(engine.digest()==before and warm_hash==p["assets"]["writer_sha"],"gate training freeze")
    save_file({k:v.detach().cpu() for k,v in gates.state_dict().items()},str(root/GATES))
    save(root/TAU,calibrate(dev))
    save(root/"private/gate_features.json",dev)
    save(root/"gate_summary.json",dict(base_before=before,base_after=engine.digest(),
         writer_sha=warm_hash,memkv_sha=sha(root/MEM),curves=curves,counts=evidence,parameters=count))


class Reader:
    def __init__(self, root):
        from safetensors.torch import load_file
        self.engine = Memory()
        self.engine.load(root/MEM)
        self.gates = heads(self.engine.torch).eval().requires_grad_(False)
        self.gates.load_state_dict(load_file(str(root/GATES)))
        self.tau = read(root/TAU)
        self.calls = Counter()
        self.seconds = Counter()

    def read(self, rows, mode, memory=None):
        if not rows:
            return []
        start = time.perf_counter()
        req = [(D.SYS+(" "+D.ABSTAIN if mode=="probe" else ""),
                D.evidence(r["q"],r["note"] if mode!="mem" else None),12) for r in rows]
        states = None if memory is None else self.engine.slots(memory)
        responses = generate(self.engine,req,states,features=True)
        with self.engine.torch.no_grad():
            scores = self.gates[mode](self.engine.torch.stack([
                feature(self.engine.torch,y,mode,r["slot"] is None if mode=="mem" else not r["note"] or r["note"]=="无")
                for y,r in zip(responses,rows,strict=True)])).flatten().sigmoid().tolist()
        self.calls[mode] += len(rows)
        self.seconds[mode] += time.perf_counter()-start
        for r,score in zip(responses,scores,strict=True):
            del r["hidden"]
            r["prob"] = score
            r["explicit"] = int("信息不足" in r["text"])
        return responses


def note_accept(mode,row,pred,tau):
    return row["note"] not in (None,"","无") and pred["prob"]>=tau[mode] and not (
        mode=="probe" and pred["explicit"])


def outcome(mode,row,note,mem,fallback,tau):
    if row["path"] in MISSING:
        return "ASK_CLARIFY",None
    if note_accept(mode,row,note,tau):
        return "ANSWER_NOTE",note
    if mem["prob"]>=tau["mem"]:
        return "ANSWER_MEMKV",mem
    if row["zone"]=="legacy":
        if mode=="probe":
            if row["note"] not in (None,"","无") and (fallback["h"]<mem["h"] or mem["h"]>=tau["tau_hmem_clueless"]):
                return "REVERT_NOTE",fallback
            return "ANSWER_MEMKV",mem
        if (row["note"] not in (None,"","无") and note["h"]<mem["h"] and
                (note["prob"]>=.15 or mem["h"]>=tau["tau_hmem_clueless"])):
            return "REVERT_NOTE",note
        return "ANSWER_MEMKV",mem
    if mode=="probe" and note["explicit"]:
        return "ASK_CLARIFY",None
    if row["note"] not in (None,"","无") and note["h"]<=tau["tau_revert"] and mem["h"]>=tau["tau_hmem_clueless"]:
        return "REVERT_NOTE",note
    return "ASK_CLARIFY",None


def evaluate(reader,queries,bank):
    """Batch conditional reads and reuse a diagnostic mem-only read for both policies."""
    plans = []
    for q in queries:
        plans.append(q | dict(view="routed",path=q["route"],slot=q["routed"]))
        if q["zone"]=="legacy":
            plans.append(q | dict(view="oracle",path="ORACLE" if q["oracle"] is not None else "MISSING",
                                  note=q["oracle_note"],slot=q["oracle"]))
    active = [i for i,r in enumerate(plans) if r["path"] not in MISSING]
    memories = {}
    def mem_read(indices):
        needed = [i for i in indices if i not in memories]
        memories.update(zip(needed,reader.read([plans[i] for i in needed],"mem",
            bank([plans[i]["slot"] for i in needed]) if needed else None),strict=True))
    # Take the probe path first. A successful note incurs just this generation.
    # Run baselines afterwards and share any already decoded memory read.
    probed = dict(zip(active,reader.read([plans[i] for i in active],"probe"),strict=True))
    probe_miss = [i for i in active if not note_accept("probe",plans[i],probed[i],reader.tau)]
    mem_read(probe_miss)
    revert = [i for i in probe_miss if plans[i]["zone"]=="legacy" and memories[i]["prob"]<reader.tau["mem"]]
    std = dict(zip(revert,reader.read([plans[i] for i in revert],"std"),strict=True))
    other = [i for i in active if i not in std]
    std.update(zip(other,reader.read([plans[i] for i in other],"std"),strict=True))
    mem_read([i for i in active if not note_accept("std",plans[i],std[i],reader.tau)])
    mem_read([i for i in active if plans[i]["zone"]=="legacy"])
    # Probe router misses only for the two uncertainty diagnostics.
    blocked = [i for i in range(len(plans)) if i not in probed]
    probed.update(zip(blocked,reader.read([plans[i] for i in blocked],"probe"),strict=True))
    results = defaultdict(dict)
    for i,r in enumerate(plans):
        mem = memories.get(i)
        for role,head in (("std",std),("probe",probed)):
            note = head.get(i)
            action,prediction = outcome(role,r,note,mem,std.get(i),reader.tau)
            accepted = (note_accept(role,r,note,reader.tau) if i in active else False)
            consulted = i in active and not accepted
            results[r["id"]][f"{role}_{r['view']}"] = dict(action=action,pred=prediction,note=note,
                mem=mem if consulted else None,consulted_mem=consulted,
                route_missing=r["path"] in MISSING)
        if r["zone"]=="legacy":
            results[r["id"]]["mem_"+r["view"]] = mem
    donors = [r | {"slot":r["donor"]} for r in queries if "donor" in r and r["donor"] is not None]
    for r,pred in zip(donors,reader.read(donors,"mem",bank([r["slot"] for r in donors]) if donors else None),strict=True):
        results[r["id"]]["mem_donor"] = pred
    return results


def hot_batch(reader,queries,bank,protocol):
    return {key:evaluate(reader,[queries[key]],bank)[key] for key in protocol["hot"]}


def write_states(root,p,runtime):
    kept = {}
    streams = read(root/PLAN)
    reader = Reader(root)
    engine,torch = reader.engine,reader.engine.torch
    index = {str(i):str(i) for i in range(len(streams))}
    queries = {r["id"]:r for r in read(root/TEST)}
    hot_slots = {queries[k].get(key) for k in p["hot"] for key in ("routed","oracle","donor")}
    hot_slots.discard(None)
    # In safetensors, offsets are relative to the byte after the padded JSON
    # header. Fixed-shape BF16 tensors can be appended directly in slot order.
    # This bounds host RAM by a write batch instead of the complete state file.
    header = {k:dict(dtype="BF16",shape=STATE_SHAPE,data_offsets=[i*STATE_BYTES,(i+1)*STATE_BYTES])
              for i,k in enumerate(index)}
    metadata = json.dumps(header,separators=(",",":")).encode("ascii")
    metadata += b" "*(-len(metadata)%8)
    with measuring(runtime),torch.no_grad():
        started = time.perf_counter()
        with (root/STATES).open("xb") as handle:
            handle.write(len(metadata).to_bytes(8,"little"))
            handle.write(metadata)
            for start,batch in engine.S.R.batches(streams,12):
                tensor = engine.tensor(engine.encode(batch,p["config"])).to(device="cpu",dtype=torch.bfloat16)
                handle.write(memoryview(tensor.view(torch.int16).numpy()).cast("B"))
                for i in hot_slots.intersection(range(start,start+len(batch))):
                    kept[i] = tensor[i-start].clone()
        encoding = time.perf_counter()-started
        save(root/INDEX,index)
        def hot_bank(ids):
            return torch.stack([kept[i] if i is not None else torch.zeros(STATE_SHAPE,dtype=torch.bfloat16)
                                for i in ids])
        save(root/HOT,hot_batch(reader,queries,hot_bank,p))
    save(root/"write_summary.json",dict(slots=len(index),payload_bytes=len(index)*STATE_BYTES,
         disk_bytes=(root/STATES).stat().st_size,state_dtype="BF16",per_slot=STATE_BYTES,
         timings=runtime,encode_seconds=encoding,hot_read_seconds=dict(reader.seconds)))


def slot_batch(torch, store, index, ids):
    return torch.stack([torch.zeros(STATE_SHAPE,dtype=torch.bfloat16) if i is None else
                        store.get_tensor(index[str(i)]) for i in ids])


def infer(root,p,runtime,cold):
    from safetensors import safe_open
    reader = Reader(root)
    torch = reader.engine.torch
    queries = {r["id"]:r for r in read(root/TEST)}
    index = read(root/INDEX)
    with measuring(runtime),safe_open(str(root/STATES),framework="pt",device="cpu") as store:
        def bank(ids):
            return slot_batch(torch,store,index,ids)
        singleton = hot_batch(reader,queries,bank,p)
        if cold:
            save(root/"cold.json",singleton)
            return
        output = {}
        start_batch = time.perf_counter()
        batched = [r for i,r in queries.items() if p["smoke"] or i not in singleton]
        for groups in N.grouped(batched,lambda r:r["zone"]).values():
            for batch in N.chunked(groups,8):
                output.update(evaluate(reader,batch,bank))
        batch_seconds = time.perf_counter()-start_batch
        check(output.keys()=={r["id"] for r in batched},"batched evaluation coverage")
        output.update(singleton)
        save(root/"predictions.json",output)
    save(root/"eval_summary.json",dict(reads=dict(reader.calls),seconds=dict(reader.seconds),
         batch_seconds=batch_seconds,batch_queries=len(batched),
         timing_scope="shared diagnostic batches, excludes rerunning the same prefills for individual policies"))


def case_table(root):
    gold,preds,queries = (read(root/f) for f in (LABELS,"predictions.json",TEST))
    baseline = {x["id"]:x for x in read(SOURCE/"case_scores.json")}
    cases = []
    for row in queries:
        key = row["id"]
        standard = baseline[key]
        truth = gold[key]
        values = dict(standard["values"])
        groups = list(standard["groups"])
        shape = truth.get("shape")
        if row["bank"] in ("S2","S3"):
            groups.append(shape)
        if row["bank"]=="A1_crowded_habit":
            groups.append("A1_crowded_habit_"+shape)
        scores = {}
        for mode,prediction in preds[key].items():
            action = "ANSWER_MEMKV"
            view = "oracle" if mode.endswith("oracle") else "routed"
            is_gate = mode.startswith(("std_","probe_"))
            if is_gate:
                action,answer = prediction["action"],prediction["pred"]
                name = PREFIX+"sym_"+mode
            else:
                answer = prediction
                name = PREFIX+mode
            em = 0
            if row["zone"]=="legacy" and truth["answer"] is None:
                em = int(mode!="mem_donor" and (view=="oracle" or row["route"]==truth["target"]))
            elif answer is not None:
                em = D.em(answer["text"],truth["answer"])
            values[name] = dict(em=em)
            if is_gate:
                values[name].update(asked=int(action=="ASK_CLARIFY"),consulted=int(prediction["consulted_mem"]),
                                    selective_em=em if action!="ASK_CLARIFY" else None)
                note,mem = prediction["note"],prediction["mem"]
                if note is not None:
                    p = 0.0 if note["explicit"] and mode.startswith("probe") else note["prob"]
                    scores[mode] = {"h":note["h"],"dual_risk":1-max(p,mem["prob"] if mem else 0.0),
                                    "probe_score":100*note["explicit"]+note["h"]}
                if prediction["route_missing"]:
                    scores.setdefault(mode,{})["dual_risk"] = 2.0
        cases.append(dict(id=key,bank=row["bank"],zone=row["zone"],groups=groups,cluster=standard["cluster"],
                          values=values,scores=scores))
    return cases


def compare(rows,left,right):
    pairs = defaultdict(list)
    for r in rows:
        a,b = (r["values"].get(k) for k in (left,right))
        if a is not None and b is not None:
            pairs[tuple(r["cluster"])].append(a["em"]-b["em"])
    if not pairs:
        return None
    n = D.np.array([len(x) for x in pairs.values()])
    sums = D.np.array([math.fsum(x) for x in pairs.values()])
    rng = D.np.random.default_rng(SEED)
    samples = []
    for _ in range(DRAWS//250):
        idx = rng.integers(len(n),size=(250,len(n)))
        samples.extend(sums[idx].sum(1)/n[idx].sum(1))
    return dict(n=int(n.sum()),clusters=len(n),delta=float(sums.sum()/n.sum()),
                ci95=D.np.quantile(samples,[.025,.975]).tolist())


def groups(cases):
    contrasts = []
    for branch in ("mem","sym_std","sym_probe"):
        routed = PREFIX+branch+"_routed"
        contrasts.extend((routed,b) for b in (C.MAIN[0],C.PRE,D.FULL,"17_sym",D.X,
                                        PREFIX+branch+"_oracle",PREFIX+"mem_routed") if b!=routed)
    contrasts.append((PREFIX+"mem_routed",PREFIX+"mem_donor"))
    out = {}
    for zone,rows in N.grouped(cases,lambda x:x["zone"]).items():
        out[zone] = {}
        for name,form in N.grouped([(k,r) for r in rows for k in r["groups"]],lambda x:x[0]).items():
            cohort = [r for _,r in form]
            values = defaultdict(lambda:defaultdict(list))
            for r in cohort:
                for method,m in r["values"].items():
                    for k,v in m.items():
                        if v is not None:
                            values[method][k].append(v)
            means = {method:{k:math.fsum(v)/len(v) for k,v in metrics.items()} | {"n":len(metrics["em"])}
                     for method,metrics in values.items() if metrics["em"]}
            for method,m in means.items():
                if "consulted" in m:
                    m["mem_skip_rate"] = 1-m["consulted"]
            cis = {f"{a} - {b}":ci for a,b in contrasts if (ci:=compare(cohort,a,b)) is not None}
            out[zone][name] = dict(n=len(cohort),methods=means,paired=cis)
    return out


def missing_detection(cases):
    loop = [r for r in cases if r["zone"]=="loop"]
    controls = [r for r in loop if "control" in r["groups"]]
    missing = [r for r in loop if "missing" in r["groups"]]
    report = {}
    def rate(rows,field):
        return math.fsum(r["values"][method][field] for r in rows)/len(rows) if rows else None

    for mode in ("std_routed","probe_routed"):
        by_bank = {}
        method = PREFIX+"sym_"+mode
        for bank,rows in N.grouped(loop,lambda r:r["bank"]).items():
            n = [r for r in rows if "missing" in r["groups"]]
            c = [r for r in rows if "control" in r["groups"]]
            by_bank[bank] = {"n":len(rows),
                "TAR":rate(n,"asked"),"FAR":rate(c,"asked"),"control_em":rate(c,"em")}
        auc = {}
        for name,rows in (("missing",missing),("D1_premise",[r for r in missing if r["bank"]=="D1_premise"])):
            def scores(cohort,key):
                return [r["scores"][mode][key] for r in cohort if key in r["scores"].get(mode,{})]
            auc[name+" vs control"] = {k:D.auc(a,b) if a and b else None
                for k in ("h","probe_score","dual_risk")
                for a,b in [(scores(rows,k),scores(controls,k))]}
        report[mode] = dict(TAR=rate(missing,"asked"),FAR=rate(controls,"asked"),
                            control_em=rate(controls,"em"),by_bank=by_bank,auc=auc)
    return report


def parity(hot,cold):
    check(hot.keys()==cold.keys(),"hot/cold case alignment")
    diffs = {"h":0.0,"prob":0.0}
    exact = 0
    for key,expected in hot.items():
        found = cold[key]
        check(found.keys()==expected.keys(),"hot/cold methods")
        for tag,rec in expected.items():
            known = found[tag]
            if rec is None:
                check(known is None,"hot/cold absence")
                continue
            if "action" in rec:
                check(all(known[k]==rec[k] for k in ("action","consulted_mem","route_missing")),"hot/cold actions")
                pairs = [(rec[k],known[k]) for k in ("note","mem","pred")]
            else:
                pairs = [(rec,known)]
            for a,b in pairs:
                check((a is None)==(b is None),"hot/cold evidence")
                if a is not None:
                    check((a["ids"],a["text"])==(b["ids"],b["text"]),"hot/cold token or text mismatch")
                    for field in diffs:
                        diffs[field] = max(diffs[field],abs(a[field]-b[field]))
            check(rec==known,"hot/cold read statistics")
        exact += 1
    return dict(n=len(hot),exact=exact,max_abs_h_diff=diffs["h"],max_abs_p_diff=diffs["prob"])


def score(root,p):
    cases = case_table(root)
    exact = parity(read(root/HOT),read(root/"cold.json"))
    result = dict(groups=groups(cases),missing_detection=missing_detection(cases),hot_cold=exact,
                  runtime=read(root/"eval_summary.json"),scope=p["cases"],draws=DRAWS)
    save(root/"case_scores.json",cases)
    save(root/"result.json",result)


def guard(root,phase):
    allowed = BLIND[phase] | {"protocol.json"}
    manifests = {name+".manifest.json" for name in PHASES}
    own_outputs = set(FILES[phase]) | {phase+".manifest.json"}
    def hook(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if any(x.casefold()=="private" for x in path.parts) or path.is_relative_to(UP/"runs") or any(
            path.is_relative_to(base) for base in SOURCE_PINS):
            raise PermissionError("private or sealed upstream path")
        if path.is_relative_to(root):
            relative = path.relative_to(root).as_posix()
            writing = args[2] & (os.O_WRONLY | os.O_RDWR)
            if relative not in (own_outputs if writing else allowed | manifests):
                raise PermissionError("phase read/write allowlist")
    sys.addaudithook(hook)
    blocked = (root/LABELS,root/TRAIN,SOURCE/"case_scores.json",N.CN/"private/episodes.json",
               N.EN/"private/longmemeval_gold.json",RUNS/"4B-59-full"/"case_scores.json")
    if phase!="write_states":
        blocked += (root/PLAN,root/HOT)
    for path in blocked:
        try:
            path.open("rb").close()
        except PermissionError:
            continue
        raise RuntimeError(f"Blind read succeeded: {path}")
    return allowed,len(blocked)


def chain(root,phases,allow=None,resume=False):
    previous,seen,pids = {},set(),set()
    for phase in phases:
        name = phase+".manifest.json"
        row = read(root/name)
        check(row["phase"]==phase and row["previous"]==previous and row["pid"] not in pids
              and set(row["files"])==set(FILES[phase]) and not (seen & row["files"].keys()),name)
        check(row["blind_checks"]==({"write_states":6,"eval_dual":8,"cold_verify":8}.get(phase,0)),name)
        for f,digest in row["files"].items():
            if allow is None or f in allow:
                check(sha(root/f)==digest,f)
        previous[phase] = sha(root/name)
        pids.add(row["pid"])
        seen.update((name,*row["files"]))
    extra = D.inventory(root)-seen
    resumable = {"private/memkv_resume.pt","private/memkv_resume.tmp"} if resume else set()
    check(extra<=resumable and seen<=D.inventory(root),f"Unsealed files: {sorted(extra)}")
    return previous,pids


def stage(root,phase,smoke,steps,resume):
    start = time.perf_counter()
    runtime = {}
    if phase=="prepare":
        check(not root.exists(),"run directory already exists")
        prepare(root,smoke,steps)
        previous,blocked = {},0
    else:
        allow,blocked = guard(root,phase) if phase in BLIND else (None,0)
        previous,pids = chain(root,PHASES[:PHASES.index(phase)],allow,resume)
        p = read(root/"protocol.json")
        check(os.getpid() not in pids and p["experiment"]=="4B-61a" and p["smoke"]==smoke and
              p["scripts"]==script_pins() and sha(D.MODEL/"SHA256SUMS.txt")==MODEL_PIN and sha(LIB)==LIB_PIN,
              "protocol mismatch")
        if phase=="train_memkv":
            train_memkv(root,p,resume)
            tr = read(root/"memkv_summary.json")
            runtime.update({k:tr[k] for k in ("peak_alloc_gib","peak_reserved_gib")})
        elif phase=="train_gates":
            train_gates(root,p,runtime)
        elif phase=="write_states":
            write_states(root,p,runtime)
        elif phase in ("eval_dual","cold_verify"):
            infer(root,p,runtime,phase=="cold_verify")
        else:
            score(root,p)
        if allow is not None:
            allow.update(FILES[phase])
    seconds = time.perf_counter()-start
    save(root/(phase+".manifest.json"),dict(phase=phase,pid=os.getpid(),previous=previous,
         blind_checks=blocked,seconds=seconds,runtime=runtime,files={f:sha(root/f) for f in FILES[phase]}))
    print(phase,"PID",os.getpid(),round(seconds,2),"s",runtime,flush=True)


def arguments(parser):
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--full",action="store_true")
    directory = parser.add_mutually_exclusive_group()
    directory.add_argument("--run-name")
    directory.add_argument("--run-dir",type=Path)


def run_path(args):
    root = (args.run_dir or RUNS/(args.run_name or ("4B-61a-smoke" if args.smoke else "4B-61a-full"))).resolve()
    parents = {RUNS}
    if args.smoke:
        parents.add(ROOT/".cache/experiments/runs")
    check(root.parent in parents and root.name.startswith("4B-61a-"),"run path must be under experiments/runs")
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--steps",type=int,default=CONFIG["steps"])
    parser.add_argument("--phase",choices=(*PHASES,"all"),default="all")
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    root = run_path(args)
    check(args.steps>=81 and (not args.resume or args.phase=="train_memkv"),"invalid training/resume options")
    if args.phase!="all":
        stage(root,args.phase,args.smoke,args.steps,args.resume)
        return
    for phase in PHASES:
        subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),
                        "--smoke" if args.smoke else "--full","--run-dir",str(root),
                        "--steps",str(args.steps),"--phase",phase],check=True)


if __name__=="__main__":
    main()
