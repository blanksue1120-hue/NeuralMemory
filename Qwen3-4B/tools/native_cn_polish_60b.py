"""Round 60b: offline CN-only warm-start continuation on a frozen Qwen3-4B."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from itertools import islice
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

sys.dont_write_bytecode = True
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import native_explicit_60 as N

D = N.D
ROOT = Path(__file__).resolve().parents[1]
PARENT = N.RUNS / "4B-60-full"
PARENT_SEAL = "de9935f693c0b276840c7c0fe9c114addba08730dfd9a3645ccbf2f08fc58e16"
WARM = {
    "router": "2a251ef9bb5887eea98d20eca97f6c080a8df11a5dad1d0d0b11802829641236",
    "writer": "cc8a057491abb565b1edd9d2c484af89894b72bc83e27c412d5102a5b233ad75",
}
SEED, DRAWS = 602001, 10000
check, read, save, sha = N.check, N.read, N.save, N.sha
PUB, ORACLE, NOTES, ROUTES = N.PUB, N.ORACLE, N.NOTES, N.ROUTES
PRIVATE = "private/train_dev.json"
LABELS = "private/labels.json"
ADAPTER = {"router": "cold_input/router_4b_v2.safetensors", "writer": "cold_input/writer_4b_cn.safetensors"}
PHASES = ("prepare", "train_router", "train_writer", "write", "eval_cn", "cold_verify", "score")
FILES = {
    "prepare": ("protocol.json", PUB, ORACLE, LABELS, PRIVATE),
    "train_router": (ADAPTER["router"], "router_summary.json", "router_dev.json"),
    "train_writer": (ADAPTER["writer"], "writer_summary.json", "writer_dev.json"),
    "write": (NOTES, ROUTES, "write_summary.json"),
    "eval_cn": ("cn.json", "hot_ref.json"),
    "cold_verify": ("cold.json",),
    "score": ("case_scores.json", "result.json"),
}
BLIND = {"write": {PUB, ORACLE, *ADAPTER.values()}, "eval_cn": {NOTES}, "cold_verify": {NOTES}}
CN_ALLOC_60B = {
    "habit": 2, "trust": 2, "open_compact": 2, "kdconv_roll": 3, "open_single": 1,
    "open_multi": 1, "open_robust": 1, "patch_ban": 1, "ban_alt_4b": 1,
    "overflow_latest_fix": 1, "real_chatter_keep": 1,
}
HYPER = {
    "router": {"rank": 8, "effective": 8, "lr": 5e-5, "min_lr": 5e-6},
    "writer": {"rank": 16, "effective": 16, "lr": 6e-5, "min_lr": 6e-6},
}
COMMON = {"micro": 2, "steps": 1200, "warmup": 60, "eval_every": 200,
          "weight_decay": .05, "dropout": .05, "grad_clip": 1.0}
MAIN = ("4B_60b_routed", "4B_60b_oracle")
OPEN, PRE, PROBE, POST = ("4B_60b_80b", "4B_60b_pre", "4B_60b_probe", "4B_60b_post")
ROUTER = "4B_60b_router"
REMETHOD = dict(zip((*N.MAIN, N.OPEN, N.PRE, N.PROBE, N.POST),
                    (*MAIN, OPEN, PRE, PROBE, POST), strict=True))
HABIT = ("坯署色调", "扪轴表饰", "珐钥系扣", "珂缶纹路")
HABIT_VALUES = (("浅赭棱线", "絮灰环线"), ("乌漆缀点", "芥墨嵌边"),
                ("霜锡蟠扣", "缃铜蚕扣"), ("雨珀云脉", "浮黛曲脉"))
STATE_NAMES = ("邰朔", "桑芃", "费杳", "靳珩", "傅颢", "商畋", "屈夔", "仇澹")
TRUST_LOCATIONS = ("芦砾坡道", "芥石岔桥", "斛岚小堤", "棠鹊转角")
COMPACT_NAMES = ("郯溦", "甄倬", "厍暄", "褚垣", "尉湛", "谯婳", "都郁", "庾琢")
COMPACT = (
    ("琯套边沿", ("赭漆缘", "雁灰边")),
    ("簴帷织法", ("阔斜绫", "凸棱绨")),
    ("鐎盖旋钮", ("赭釉窄钮", "黛纹圆钮")),
    ("螺箧垫面", ("黍蜡浅绒", "栎蜡褐毡")),
)


def assets():
    locked = N.assets()
    final = PARENT / "score.manifest.json"
    check(sha(final) == PARENT_SEAL, "Round 60 final manifest pin")
    chain, _ = N.chain(PARENT, N.PHASES)
    check(chain["score"] == PARENT_SEAL
          and all(sha(PARENT / N.ADAPTER[k]) == digest for k, digest in WARM.items()),
          "Round 60 warm-start pins")
    return locked | {"round60": chain, "warm": WARM}


def script_pins():
    files = [Path(__file__), Path(__file__).with_name("audit_native_cn_polish_60b.py"),
             Path(N.__file__), Path(D.__file__), Path(N.J.__file__),
             Path(N.__file__).with_name("audit_native_explicit_60.py")]
    return {p.name: sha(p) for p in files}


def config(role, smoke):
    cfg = COMMON | HYPER[role]
    return cfg | {"steps": 4, "warmup": 2, "eval_every": 4} if smoke else cfg


def parent_indices():
    log = read(PARENT / "router_summary.json")
    trace = log["trace"]
    seen = [i for row in trace for i in row["router_indices"]]
    check(len(trace) == log["best_step"] == 800 and len(seen) == len(set(seen)) == 6400
          and all(type(i) is int and 0 <= i < 15850 for i in seen), "Round 60 epoch trace")
    check(log["adapter_sha"] == WARM["router"], "Round 60 router checkpoint provenance")
    return seen


def router_indices(seen, n, seed):
    excluded = set(seen)
    rng = random.Random(seed)
    first = [i for i in range(n) if i not in excluded]
    rng.shuffle(first)
    yield from first
    yield from N.shuffled_epochs(n, rng)


def dev_additions():
    state, compact = [], []
    habits = ("cand-1", "cand-2", "promote-3", "switch-overwrite", "exception-ignore")
    trusts = ("cand-1", "cand-2", "promote-3", "steady-keep")
    for i in range(12):
        name, topic = STATE_NAMES[i % 4], HABIT[i // 3]
        a, b = HABIT_VALUES[i // 3][::(-1 if i % 2 else 1)]
        subtype = habits[i % len(habits)]
        stem = f"{name} {topic}:"
        prior = {"cand-2": 1, "promote-3": 2}.get(subtype, 0)
        old = stem + a + (f"(近{b}{prior})" if prior else "")
        if subtype == "switch-overwrite":
            turn = f"名册这一栏重新订了，{name}的{topic}以后统一写{b}，原定的作废。"
        elif subtype == "exception-ignore":
            turn = f"只应付眼下这一次，{name}的{topic}暂借{b}顶上，过后原样。"
        else:
            turn = f"这回先记录选样，{name}在{topic}这一栏填的是{b}。"
        gold = b if subtype in ("promote-3", "switch-overwrite") else a
        # Validation compares the persisted note, including after an "=" response.
        target = {"cand-1": stem+a+f"(近{b}1)", "cand-2": stem+a+f"(近{b}2)",
                  "exception-ignore": old}.get(subtype, stem+gold)
        state.append(dict(old=old, turns=[turn], target=target, gold=gold, kind="habit/"+subtype,
                          question=f"按惯例，{name}的{topic}要采用什么？只写名称。"))
    for i in range(12):
        name, place = STATE_NAMES[4+i%4], TRUST_LOCATIONS[i//3]
        subtype = trusts[i % len(trusts)]
        a, b = ("不实", "准确") if i//4 % 2 else ("准确", "不实")
        observed = a if subtype == "steady-keep" else b
        prior = {"cand-2": 1, "promote-3": 2}.get(subtype, 0)
        stem = f"{name} 反馈:长期"
        old = stem+a+(f"(近{b}{prior})" if prior else "")
        detail = "与清点所得一致" if observed == "准确" else "与清点所得不符"
        turn = f"对照底册后确定，{name}提交的{place}巡查简报{detail}。"
        current = b if subtype == "promote-3" else a
        target = {"cand-1": stem+a+f"(近{b}1)", "cand-2": stem+a+f"(近{b}2)",
                  "steady-keep": old}.get(subtype, stem+current)
        state.append(dict(old=old, turns=[turn], target=target, gold="采信" if current=="准确" else "核实",
                          kind="trust/"+subtype,
                          question=f"下一份同类消息发自{name}，按其长期核查结果应当采信还是核实？只写二字。"))
    for i in range(24):
        name = COMPACT_NAMES[i % len(COMPACT_NAMES)]
        topics = [(attr, pair[(i//4+i//8+(1+i//16)*j) % 2]) for j,(attr,pair) in enumerate(COMPACT)]
        topics = topics[i%4:] + topics[:i%4]
        # End with a new attribute and preserve the three already written entries.
        old = name+" "+";".join(f"{key}:{value}" for key,value in topics[:3])
        if len(old.encode())>80:
            old = old.replace(topics[0][0],topics[0][0][:2],1)
        target = name+" "+";".join(f"{key[:2]}:{value}" for key,value in topics)
        key, value = topics[-1]
        turn = f"附上最后一格定稿，{name}已把{key}正式定为{value}。"
        compact.append(dict(old=old, turns=[turn], target=target, gold=value, kind="compact",
                            question=f"最后敲定的是哪种{key}？只写{name}采用的名称。"))
    return {"state_dev": state, "compact_dev": compact}


def materials(smoke):
    full = read(PARENT/PUB)
    labels, oracle = read(PARENT/LABELS), read(PARENT/ORACLE)
    data = {zone: full[zone] for zone in ("legacy", "episodes", "router", "cn", "loop")}
    if smoke:
        for zone in ("legacy", "cn", "loop", "router"):
            bins = N.grouped(data[zone], lambda row: row["bank"])
            keep = {row.get("id", row.get("case_id")) for rows in bins.values() for row in rows[:2]}
            data[zone] = [row for row in data[zone] if row.get("id", row.get("case_id")) in keep]
    selected = defaultdict(set)
    for row in data["legacy"]:
        selected[row["stream"]].add(row["id"])
    data["episodes"] = [x for x in data["episodes"] if x["id"] in selected]
    oracle = {k: {"streams": oracle[k]["streams"],
                  "queries": {q: slot for q, slot in oracle[k]["queries"].items() if q in queries}}
              for k, queries in selected.items()}
    ids = [x.get("id", x.get("case_id")) for zone, rows in data.items() if zone != "episodes" for x in rows]
    return data, {k: labels[k] for k in ids}, oracle


def training_material():
    old = read(PARENT/PRIVATE)
    router_train, router_dev = read(N.CN/"private/train_dev.json")
    check(router_train == old["router_train"] and router_dev == old["router_dev"], "sealed router split")
    return dict(router_train=router_train, router_dev=router_dev, seen=parent_indices(),
                cn=old["cn"], dev=old["dev_cn"] | dev_additions())


def dev_vocabulary():
    return {
        "state_dev": {*STATE_NAMES, *HABIT, *TRUST_LOCATIONS, *N.strings(HABIT_VALUES)},
        "compact_dev": {*COMPACT_NAMES, *(term for k,vs in COMPACT for term in (k,k[:2],*vs))},
    }


def split_report(pool):
    old = read(PARENT/"protocol.json")["split"]
    checks = dict(old["checks"])
    vocab = dev_vocabulary()
    train_values = {N.canonical(s) for s in N.strings(pool["cn"])}
    train_values.update(N.canonical(s) for s in N.strings(pool["router_train"]))
    exams = {
        "legacy": read(N.CN/"private/episodes.json"),
        "router": read(N.CN/"cold_input/open_stress.json"),
        "open": [read(N.CN/"cold_input/c_open.json"), read(N.CN/"private/c_open_gold.json")],
        "loop": [read(N.CN/"private/cases.json"),
                 [row.get("sim",{}).get("clarify",{}).get("own") for row in
                  read(N.CN/"interact_trace.json")["rows"]]],
        "prior_dev": [pool["router_dev"], {k:v for k,v in pool["dev"].items() if k not in vocab}],
    }
    surfaces = {k: {N.canonical(s) for s in N.strings(v)} for k,v in exams.items()} | {"train": train_values}
    for bucket, lex in vocab.items():
        rows = pool["dev"][bucket]
        forms = {N.canonical(s) for row in rows for s in (*row["turns"], row["question"])}
        lex = set(map(N.canonical, lex))
        for zone, values in surfaces.items():
            checks[f"{bucket}/{zone}"] = [len(forms & values),
                                         sum(sum(word in s for s in values) for word in lex)]
    left, right = pool["dev"]["state_dev"], pool["dev"]["compact_dev"]
    checks["state_dev/compact_dev"] = [
        len(vocab["state_dev"] & vocab["compact_dev"]),
        len({s for x in left for s in (*x["turns"],x["question"])}
            & {s for x in right for s in (*x["turns"],x["question"])}),
    ]
    check(not any(sum(x) for x in checks.values()), {k:v for k,v in checks.items() if any(v)})
    counts = {k: {sub:len(v) for sub,v in bins.items()} for k,bins in pool["cn"].items()}
    check(counts == old["cn_sub_counts"] and sum(CN_ALLOC_60B.values()) == 16
          and counts.keys() == CN_ALLOC_60B.keys(), "CN strata")
    check(len(pool["router_train"]) == 15850 and len(pool["router_dev"]) == 504, "router splits")
    sizes = []
    for old_note, turns, target in (x for bins in pool["cn"].values() for v in bins.values() for x in v):
        check(len(turns) == 1 and not any(w in s for w in N.BIYONG_KEYS for s in (old_note,target)), "CN train row")
        sizes.extend((len(old_note.encode()), len(target.encode())))
    sizes.extend(len(x[key].encode()) for rows in pool["dev"].values() for x in rows
                 for key in ("old","target") if key in x)
    dev_sizes = {k:len(v) for k,v in pool["dev"].items()}
    check(dev_sizes == old["cn_dev"] | {"state_dev":24,"compact_dev":24}
          and max(sizes) <= 80 and all(76 <= len(x["target"].encode()) <= 80 for x in right), "CN dev coverage/budget")
    return dict(checks=checks, violations=0, overflow=0, max_bytes=max(sizes), cn_sub_counts=counts,
                cn_dev=dev_sizes, cn_rows=sum(sum(x.values()) for x in counts.values()))


def prepare(root, smoke):
    locked = assets()
    data, labels, oracle = materials(smoke)
    pool = training_material()
    split = split_report(pool)
    old = read(PARENT/"protocol.json")
    p = dict(experiment="4B-60b", smoke=smoke, seed=SEED, draws=DRAWS, assets=locked,
             scripts=script_pins(), warm=WARM, router_system=old["router_system"],
             cn_system=old["cn_system"], closed_thinking=True, dtype="bfloat16",
             hyper={role:config(role,smoke) for role in HYPER}, cn_alloc=CN_ALLOC_60B,
             hot=[6,3,4,3] if smoke else [24,12,14,14], split=split,
             counts={k:len(v) for k,v in data.items()})
    root.mkdir(parents=True)
    (root/"cold_input").mkdir()
    (root/"private").mkdir()
    for name, payload in (("protocol.json",p), (PUB,data), (ORACLE,oracle), (LABELS,labels), (PRIVATE,pool)):
        save(root/name,payload)
    print("PREPARED", p["counts"], "leakage checks",len(split["checks"]),"violations=0 overflow=0",flush=True)

def dev_data(pool, role, smoke):
    if role == "router":
        return N.validation_data(pool, role, smoke)
    if not smoke:
        return pool["dev"]
    sliced = {kind:rows[:2] for kind,rows in pool["dev"].items()}
    state = pool["dev"]["state_dev"]
    sliced["state_dev"] = [next(x for x in state if x["kind"]==kind) for kind in
                           ("habit/cand-1","habit/exception-ignore","trust/cand-1","trust/steady-keep")]
    return sliced


def cn_validation(model, tok, stops, p, dev, handles):
    evidence = {}
    for kind, rows in dev.items():
        notes, trace = N.rollout(model,tok,stops,p,[x["turns"] for x in rows],[x["old"] for x in rows])
        final = {x["unit"]:x for x in trace}
        evidence[kind] = [dict(note=note, noop=final[i]["noop"], response=None)
                          for i,note in enumerate(notes)]
    with N.unmounted(handles):
        jobs = [(D.SYS,D.evidence(x["question"], y["note"]),12)
                for kind,rows in dev.items() if kind!="chatter_keep"
                for x,y in zip(rows,evidence[kind],strict=True)]
        responses = iter(N.generate(model,tok,jobs))
        for kind,rows in evidence.items():
            if kind != "chatter_keep":
                for y in rows:
                    y["response"] = next(responses)["text"]
    return evidence


def cn_metrics(dev, predictions):
    scores, diagnostics = {}, {}
    for kind,rows in dev.items():
        hits, ems = [], []
        for x,y in zip(rows,predictions[kind],strict=True):
            note, pred = y["note"], y["response"]
            if kind == "chatter_keep":
                hits.append(int(y["noop"] and note==x["old"]))
                continue
            em = D.em(pred,x["gold"])
            ems.append(em)
            if kind == "kdconv_dev":
                gold = D.norm(x["gold"])
                hit = int(bool(gold) and gold in D.norm(pred))
            elif kind == "d1_ban_dev":
                clause = "禁用:" + x["target"].split("禁用:")[-1]
                hit = (int(note==x["target"]) + int(clause in note and len(note.encode())<=80
                        and not any(key in note for key in N.BIYONG_KEYS))) / 2
            elif kind == "ban_alt_dev":
                hit = em * int("禁用:"+x["banned"] in note and "可用:"+x["gold"] in note)
            elif kind == "overflow_latest":
                hit = em * int(x["gold"] in note and len(note.split(";"))>=min(len(x["target"].split(";")),4))
            elif kind == "compact_dev":
                hit = (em + int(len(note.encode())<=80 and len(note.split(";"))>=4 and x["gold"] in note)) / 2
            else:
                hit = (int(note==x["target"]) + em) / 2
            hits.append(hit)
        scores[kind] = N.validated_loss(hits)
        diagnostics[kind] = N.validated_loss(ems) if ems else None
    return dict(cn_select=N.validated_loss(list(scores.values())), buckets=scores, reader_em=diagnostics)


def load_adapter(params, path, pin=None):
    from safetensors.torch import load_file
    if pin is not None:
        check(sha(path)==pin, "warm-start SHA-256: "+path.name)
    weights = load_file(str(path))
    check(weights.keys()==params.keys(), "LoRA keys")
    with D.torch.no_grad():
        for key,t in params.items():
            check(t.shape==weights[key].shape and t.dtype==weights[key].dtype==D.torch.float32, key)
            t.copy_(weights[key])


@contextmanager
def mounted(model, root, role):
    handles = D.attach(model,HYPER[role]["rank"])
    try:
        load_adapter(N.adapter_tensors(model),root/ADAPTER[role])
        model.eval()
        yield
    finally:
        for parent,name,base in handles:
            setattr(parent,name,base)


def learning_rate(step, cfg):
    if step <= cfg["warmup"]:
        return cfg["lr"] * step/cfg["warmup"]
    t = (step-cfg["warmup"])/(cfg["steps"]-cfg["warmup"])
    return cfg["min_lr"] + .5*(cfg["lr"]-cfg["min_lr"])*(1+math.cos(math.pi*t))


def train(root, p, role):
    from safetensors.torch import save_file
    pool, cfg = read(root/PRIVATE), p["hyper"][role]
    seed = SEED + (1 if role=="router" else 2)
    rng = random.Random(seed)
    model, tok, stops = N.ready()
    torch = D.torch
    torch.manual_seed(seed)
    base = list(model.named_parameters())
    before = N.frozen(base)
    original = read(PARENT/f"{role}_summary.json")
    check(before==original["base_after"] and original["adapter_sha"]==WARM[role], "parent base/adapter")
    dev = dev_data(pool,role,p["smoke"])
    if role=="router":
        rows = pool["router_train"]
        schedule = router_indices(pool["seen"],len(rows),seed)
        def example(x):
            return N.model_targets(tok,(p["router_system"],N.router_input(x,challenge=True)),x["gold"])
        probes = [example(x) for x in rows[:2]]
    else:
        rows = pool["cn"]
        sub_keys = {k:sorted(bins) for k,bins in rows.items()}
        sub_counts = {k:dict.fromkeys(ks,0) for k,ks in sub_keys.items()}
        counts = Counter()
        probe_rows = [next(x for x in rows["real_chatter_keep"]["all"] if x[-1]=="="),
                      rows["ban_alt_4b"]["all"][0]]
        def example(x):
            return N.model_targets(tok,(p["cn_system"],N.cn_input(x[0],x[1][0])),x[2])
        probes = [example(x) for x in probe_rows]
    sample = torch.tensor([probes[0][0]],device="cuda")
    with torch.no_grad():
        ref = model(sample,use_cache=False,logits_to_keep=1).logits
    handles = D.attach(model,cfg["rank"])
    params = N.adapter_tensors(model)
    trainable = list(params.values())
    n_params = sum(v.numel() for v in trainable)
    check(len(handles)==252 and n_params==N.RANKS[role][1] and
          {id(v) for v in trainable}=={id(v) for v in model.parameters() if v.requires_grad}, "LoRA trainable mask")
    model.eval()
    with torch.no_grad():
        zero = (ref-model(sample,use_cache=False,logits_to_keep=1).logits).abs().max().item()
    check(zero==0, "zero-initialized adapter changes the base")
    load_adapter(params,PARENT/N.ADAPTER[role],p["warm"][role])
    with torch.no_grad():
        ce = (N.teacher(model,tok,probes)-N.teacher(model,tok,probes,full=True)).abs().max().item()
    check(ce<=.01, "warm-start teacher CE parity")
    optimizer = torch.optim.AdamW(trainable,lr=cfg["lr"],weight_decay=cfg["weight_decay"],foreach=False)
    trace, curve, dev_log = [], [], []
    def validate(step):
        start = time.perf_counter()
        model.eval()
        with torch.no_grad():
            if role=="router":
                evidence = N.dev_predictions(model,tok,stops,p,role,dev,handles)
                stats = N.validate_router(dev,evidence)
                value = stats["macro"],stats["total"]
            else:
                evidence = cn_validation(model,tok,stops,p,dev,handles)
                stats = cn_metrics(dev,evidence)
                value = (stats["cn_select"],)
        weights = N.snapshot(params)
        dev_log.append(evidence)
        curve.append(dict(step=step,**stats,weight_digest=N.tensor_digest(weights),
                          seconds=time.perf_counter()-start))
        return value,weights

    best_step = 0
    best, selected = validate(0)
    print(role,"step=0 dev",best,flush=True)
    for step in range(1,cfg["steps"]+1):
        rate = learning_rate(step,cfg)
        optimizer.param_groups[0]["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        if role=="router":
            indices = list(islice(schedule,cfg["effective"]))
            examples = [example(rows[i]) for i in indices]
            sampling = {"router_indices":indices}
        else:
            examples, sampling = [], {"cn_sub_bins":{}}
            for bucket, quota in p["cn_alloc"].items():
                chosen = []
                for _ in range(quota):
                    keys = sub_keys[bucket]
                    sub = keys[counts[bucket]%len(keys)]
                    counts[bucket] += 1
                    sub_counts[bucket][sub] += 1
                    chosen.append(sub)
                    examples.append(example(rng.choice(rows[bucket][sub])))
                sampling["cn_sub_bins"][bucket] = chosen
            rng.shuffle(examples)
        check(len(examples)==cfg["effective"], "effective batch mismatch")
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        model.enable_input_require_grads()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        loss, lengths = 0., []
        for micro in N.chunked(examples,cfg["micro"]):
            lengths.append(max(len(q)+len(a) for q,a in micro))
            part = N.teacher(model,tok,micro).sum()/cfg["effective"]
            part.backward()
            loss += part.detach().item()
        torch.nn.utils.clip_grad_norm_(trainable,cfg["grad_clip"],error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        trace.append(dict(step=step,lr=rate,loss=loss,lengths=lengths,seconds=time.perf_counter()-start,
                          peak_alloc_gib=torch.cuda.max_memory_allocated()/2**30,
                          peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,**sampling))
        model.gradient_checkpointing_disable()
        model.disable_input_require_grads()
        if step%cfg["eval_every"]==0:
            value, candidate = validate(step)
            if value>best:
                best,selected,best_step = value,candidate,step
            print(role,"step",step,"dev",value,"selected",best_step,flush=True)
    save_file(selected,str(root/ADAPTER[role]))
    detail = {}
    if role=="router":
        picks = [i for row in trace for i in row["router_indices"]]
        epoch1_n = len(rows)-len(pool["seen"])
        first, repeated = picks[:epoch1_n],picks[epoch1_n:]
        coverage = len(set(pool["seen"]+first))
        check(len(first)==len(set(first)) and not set(first)&set(pool["seen"])
              and (p["smoke"] or (coverage,len(repeated))==(15850,150)), "epoch coverage")
        detail.update(coverage=coverage,epoch1_new=len(first),epoch2=len(repeated))
    else:
        load_adapter(params,root/ADAPTER[role])
        detail.update(cn_counts=counts,cn_sub_counts=sub_counts,
                      fast_decode=N.decode_probe(model.eval(),tok,p,probe_rows,stops))
    after = N.frozen(base)
    check(before==after and sha(PARENT/N.ADAPTER[role])==WARM[role], "weight drift")
    save(root/f"{role}_dev.json",dev_log)
    save(root/f"{role}_summary.json",dict(trace=trace,curve=curve,best_step=best_step,params=n_params,
         adapter_sha=sha(root/ADAPTER[role]),warm_sha=WARM[role],base_before=before,base_after=after,
         no_lora_diff=zero,teacher_loss_diff=ce,**detail))


def writer_stats(trace, seconds):
    stats = N.note_stats(trace,elapsed=seconds)
    stats["stored_biyong_count"] = stats.pop("forbidden_biyong_count")
    return stats


def write(root,p):
    data, oracle = read(root/PUB),read(root/ORACLE)
    model,tok,stops = N.ready()
    start = time.perf_counter()
    with mounted(model,root,"router"):
        dirs,turns,reads,stress = N.chronological_routes(model,tok,p,data)
        post = N.resolve_writeback(model,tok,p,data["loop"],dirs,reads)
    routes = dict(dirs=dirs,turns=turns,reads=reads,router=stress,post=post)
    route_seconds = time.perf_counter()-start
    units,refs,plan = N.unit_plan(data,oracle,routes)
    post_refs, suffixes = N.update_plan(plan)
    with mounted(model,root,"writer"):
        start = time.perf_counter()
        initial,cn_trace = N.rollout(model,tok,stops,p,units)
        cn_seconds = time.perf_counter()-start
        start = time.perf_counter()
        final,post_trace = N.rollout(model,tok,stops,p,[x["turns"] for x in suffixes],
                         [initial[x["base"]] if x["base"] is not None else N.NONE for x in suffixes])
        post_seconds = time.perf_counter()-start
    updated = {k:final[i] for k,i in post_refs.items()}
    notes = N.notes_payload(data|{"en":[]},refs,plan,initial,updated,{})
    del notes["en"]
    stats = {"cn":writer_stats(cn_trace,cn_seconds),"post":writer_stats(post_trace,post_seconds)}
    check(all(x["overflow_count"]==0 and x["max_bytes"]<=80 for x in stats.values()), "80 byte cap")
    save(root/NOTES,notes)
    save(root/ROUTES,routes)
    save(root/"write_summary.json",dict(stats=stats,route_seconds=route_seconds,cn_trace=cn_trace,
         post_trace=post_trace,unique_streams=len(units),unique_updates=len(suffixes)))
    print("WRITE", {k:(x["n"],x["raw_biyong_count"],x["stored_biyong_count"]) for k,x in stats.items()},
          flush=True)


def jobs_for(notes):
    return {(k, REMETHOD[tag]):req for (k,tag),req in N.cn_jobs(notes).items()}


def hot_keys(notes,p):
    keys = []
    for (zone,method),n in zip((("legacy",MAIN[0]),("cn",OPEN),("loop",PROBE),("loop",POST)),p["hot"],strict=True):
        bins = N.grouped([x for x in notes[zone] if method!=POST or "post" in x],lambda x:x["bank"])
        order = [rows[i]["id"] for i in range(max(map(len,bins.values()))) for rows in bins.values() if i<len(rows)]
        check(len(order)>=n, "stratified hot/cold sample")
        keys.extend((key,method) for key in order[:n])
    return keys


def infer(root,p,cold):
    notes = read(root/NOTES)
    jobs, keys = jobs_for(notes),hot_keys(notes,p)
    model,tok,_ = N.ready()
    requests = list(dict.fromkeys(jobs[k] for k in keys))
    cache = dict(zip(requests,D.generate(model,tok,requests,1),strict=True))
    hot = [dict(id=k,method=m,**cache[jobs[k,m]]) for k,m in keys]
    if cold:
        save(root/"cold.json",hot)
        return
    pending = list(dict.fromkeys(req for req in jobs.values() if req not in cache))
    cache.update(zip(pending,D.generate(model,tok,pending,24),strict=True))
    output = defaultdict(dict)
    for (key,method),req in jobs.items():
        output[key][method] = cache[req]
    save(root/"cn.json",output)
    save(root/"hot_ref.json",hot)

PAIRS = {
    "legacy": [(a,b) for a,original in zip(MAIN,N.MAIN,strict=True)
               for b in (original,D.X,D.ORACLE,D.FULL,"17_note","17_sym")]
              + [(MAIN[0],MAIN[1]),(ROUTER,"4B_native_router"),(ROUTER,"17_router_v31")],
    "router": [(ROUTER,"4B_native_router"),(ROUTER,"17_router_v31")],
    "cn": [(OPEN,b) for b in (N.OPEN,D.OPEN,D.ZERO_CN,D.INSTRUCT,"4B_full","17_note")],
    "loop": [(PRE,b) for b in (N.PRE,D.OPEN,D.FULL,"17_note","17_sym")]
            + [(PROBE,b) for b in (N.PROBE,D.PROBE,PRE)]
            + [(POST,b) for b in (N.POST,D.POST,D.POST_FULL,"17_post_note","17_post_sym",PRE)],
}


def case_scores(root):
    data, labels, preds, routes = (read(root/f) for f in (PUB,LABELS,"cn.json",ROUTES))
    base = {x["id"]:x for x in read(PARENT/"case_scores.json") if x["zone"]!="en"}
    diag = {x["id"]:x for x in read(N.ROUND59/"case_scores.json") if x["zone"]!="en"}
    output = []
    for zone in PAIRS:
        for row in data[zone]:
            key = row["case_id"] if zone=="router" else row["id"]
            prior = base[key]
            truth = labels[key]
            check(zone==prior["zone"] and row["bank"] in prior["groups"], "case alignment")
            if zone in ("legacy","loop","cn"):
                check(diag[key]["cluster"]==prior["cluster"], "Round 59 cluster alignment")
            values = (diag[key]["values"] if key in diag else {}) | prior["values"]
            entropy = dict(prior["entropy"])
            answer = truth["answer"]
            for method,result in preds.get(key,{}).items():
                text = result["text"]
                entropy[method] = result["h_note"]
                if zone=="legacy":
                    target = truth["target"]
                    prediction = routes["reads"][key]["key"] if method==MAIN[0] else target
                    values[method] = dict(em=D.em(text,answer) if answer is not None else int(prediction==target))
                elif zone=="cn":
                    text,gold = D.norm(text),D.norm(answer)
                    values[method] = dict(em=int(text==gold),contain=int(bool(gold) and gold in text),
                                          token_f1=D.f1(text,gold))
                else:
                    values[method] = dict(em=D.em(text,answer),abstain=D.em(text,"信息不足"))
            if zone in ("legacy","router"):
                routed = routes["reads" if zone=="legacy" else "router"][key]
                target = truth["target"] if zone=="legacy" else answer
                values[ROUTER] = dict(raw=int(routed["text"]==target),normalized=int(routed["key"]==target))
            scored = prior | {"values":values,"entropy":entropy}
            if zone=="loop":
                scored["probe_score"] = values[PROBE]["abstain"]*100.0+entropy[PROBE]
            output.append(scored)
    return output


def paired(group, left, right, metric):
    pairs = defaultdict(list)
    for row in group:
        a,b = row["values"].get(left,{}),row["values"].get(right,{})
        if metric in a and metric in b:
            pairs[tuple(row["cluster"])].append(a[metric]-b[metric])
    if not pairs:
        return None
    count = D.np.asarray([len(x) for x in pairs.values()])
    sums = D.np.asarray([math.fsum(x) for x in pairs.values()])
    rng = D.np.random.default_rng(SEED)
    samples = []
    for _ in range(DRAWS//250):
        index = rng.integers(len(count),size=(250,len(count)))
        samples.extend(sums[index].sum(axis=1)/count[index].sum(axis=1))
    return dict(delta=float(sums.sum()/count.sum()),ci95=D.np.quantile(samples,[.025,.975]).tolist(),
                clusters=len(pairs),n=int(count.sum()))


def groups_summary(group, contrasts):
    out = {}
    for tag,rows in N.grouped([(g,x) for x in group for g in x["groups"]],lambda x:x[0]).items():
        cohort = [row for _,row in rows]
        metrics, entropy = defaultdict(lambda:defaultdict(list)),defaultdict(list)
        for row in cohort:
            for name,stats in row["values"].items():
                for key,value in stats.items():
                    metrics[name][key].append(value)
            for key,value in row["entropy"].items():
                entropy[key].append(value)
        means = {name:dict(n=len(next(iter(vals.values()))),
                           **{k:N.validated_loss(v) for k,v in vals.items()}) for name,vals in metrics.items()}
        intervals = {}
        for left,right in contrasts:
            for metric in metrics.get(left,{}).keys() & metrics.get(right,{}).keys():
                ci = paired(cohort,left,right,metric)
                if ci is not None:
                    intervals[f"{left} - {right}/{metric}"] = ci
        out[tag] = dict(n=len(cohort),methods=means,paired=intervals,
                        h_q10_median_q90={k:D.np.quantile(v,[.1,.5,.9]).tolist() for k,v in entropy.items()})
    return out


def online_detection(root, rows):
    output = N.route_metrics(root)
    routes, labels = read(root/ROUTES),read(root/LABELS)
    keys = [x["id"] for x in rows if x["zone"]=="legacy"]
    output["detection"] = {}
    for signal in (N.MISS,N.AMB):
        yes = {k for k in keys if labels[k]["target"]==signal}
        no = set(keys)-yes
        selected = {k for k in keys if routes["reads"][k]["text"]==signal}
        tp,fp = len(yes&selected),len(no&selected)
        output["detection"][signal] = dict(positive_n=len(yes),other_n=len(no),TP=tp,FP=fp,
                                          TAR=tp/len(yes) if yes else None,FAR=fp/len(no) if no else None)
    return output


def loop_detection(rows):
    def auc(pos,neg,key):
        a,b = ([key(x) for x in rows if g in x["groups"]] for g in (pos,neg))
        return D.auc(a,b) if a and b else None
    aucs = {f"{pos} vs {neg}": {
        "h_note":auc(pos,neg,lambda x:x["entropy"][PROBE]),
        "probe_score":auc(pos,neg,lambda x:x["probe_score"])}
        for pos,neg in ((D.D1,"control"),("missing","control"))}
    missing, control = ([x["values"][PROBE] for x in rows if g in x["groups"]]
                        for g in ("missing","control"))
    rates = dict(TAR=N.validated_loss([x["abstain"] for x in missing]),
                 FAR=N.validated_loss([x["abstain"] for x in control]),
                 control_accuracy=N.validated_loss([x["em"] for x in control]))
    return aucs,rates


def english_reference():
    english = read(PARENT/"result.json")["results"]["en"]
    return dict(adapter_sha=WARM["writer"],source_score_manifest=PARENT_SEAL,
                tracks={track:{g:{m:values["methods"][m] for m in N.EN_NATIVE if m in values["methods"]}
                               for g,values in groups.items()} for track,groups in english.items()})


def score(root,p):
    hot,cold = read(root/"hot_ref.json"),read(root/"cold.json")
    check(hot==cold and len(hot)==sum(p["hot"]), "hot/cold BF16 mismatch")
    rows = case_scores(root)
    by_zone = N.grouped(rows,lambda x:x["zone"])
    groups = {z:groups_summary(by_zone[z],pairs) for z,pairs in PAIRS.items()}
    aucs,rates = loop_detection(by_zone["loop"])
    save(root/"case_scores.json",rows)
    save(root/"result.json",dict(results=groups,routing=online_detection(root,rows),
         loop_auc=aucs,probe_detection=rates,english_frozen=english_reference(),
         hot_cold=len(hot),max_abs_h_note_diff=0.,draws=DRAWS))
    print("SCORED",len(rows),"hot/cold",len(hot),flush=True)


def guard(root,phase):
    allow = BLIND[phase] | {"protocol.json"}
    manifests = {f"{name}.manifest.json" for name in PHASES}
    upstream = (N.UP/"runs",*N.PINS,PARENT)
    def hook(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if any(part.casefold()=="private" for part in path.parts) or any(path.is_relative_to(x) for x in upstream):
            raise PermissionError("private or sealed upstream path")
        if path.is_relative_to(root):
            relative = path.relative_to(root).as_posix()
            writing = args[2] & (os.O_RDWR | os.O_WRONLY)
            permitted = {*FILES[phase],f"{phase}.manifest.json"} if writing else allow | manifests
            if relative not in permitted:
                raise PermissionError("path outside phase allowlist")
    sys.addaudithook(hook)
    blocked = (root/LABELS,root/"hot_ref.json",N.CN/"case_scores.json",
               N.EN/"cold_input/longmemeval.json",N.ROUND59/"case_scores.json",PARENT/"case_scores.json")
    for path in blocked:
        try:
            path.open("rb").close()
        except PermissionError:
            continue
        raise ValueError(f"blind access succeeded: {path}")
    return allow,len(blocked)


def chain(root,phases,allow=None):
    previous,seen,pids = {},set(),[]
    for stage in phases:
        manifest = f"{stage}.manifest.json"
        row = read(root/manifest)
        check(row["phase"]==stage and row["previous"]==previous and row["pid"] not in pids
              and row["blind_checks"]==(6 if stage in BLIND else 0)
              and row["files"].keys()==set(FILES[stage]) and seen.isdisjoint(row["files"]),
              "manifest: "+stage)
        for name,digest in row["files"].items():
            if allow is None or name in allow:
                check(sha(root/name)==digest,name)
        previous[stage] = sha(root/manifest)
        pids.append(row["pid"])
        seen.update([manifest,*row["files"]])
    check(D.inventory(root)==seen,"unexpected or missing run file")
    return previous,pids


def stage(root,smoke,phase):
    start = time.perf_counter()
    i = PHASES.index(phase)
    if phase=="prepare":
        check(not root.exists(),"run directory exists")
        prepare(root,smoke)
        previous,blocked = {},0
    else:
        allow,blocked = guard(root,phase) if phase in BLIND else (None,0)
        previous,pids = chain(root,PHASES[:i],allow)
        p = read(root/"protocol.json")
        check(os.getpid() not in pids and p["experiment"]=="4B-60b" and p["smoke"]==smoke
              and p["scripts"]==script_pins() and p["assets"]["model_seal"]==sha(N.MODEL/"SHA256SUMS.txt"),
              "phase identity/source mismatch")
        if phase in ("train_router","train_writer"):
            train(root,p,phase.removeprefix("train_"))
        elif phase=="write":
            write(root,p)
        elif phase in ("eval_cn","cold_verify"):
            infer(root,p,phase=="cold_verify")
        else:
            score(root,p)
        if allow is not None:
            allow.update(FILES[phase])
    seconds = time.perf_counter()-start
    save(root/f"{phase}.manifest.json",dict(phase=phase,pid=os.getpid(),previous=previous,
         blind_checks=blocked,seconds=seconds,files={f:sha(root/f) for f in FILES[phase]}))
    print(phase,"PID",os.getpid(),round(seconds,2),"s",flush=True)


def arguments(parser):
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--full",action="store_true")
    parser.add_argument("--run-name")


def run_root(args):
    base = ROOT/".cache/experiments/runs" if args.smoke else N.RUNS
    name = args.run_name or ("4B-60b-smoke" if args.smoke else "4B-60b-full")
    root = (base/name).resolve()
    check(root.parent==base and root.name==name and name.startswith("4B-60b-"),"invalid run name")
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--phase",choices=(*PHASES,"all"),default="all")
    args = parser.parse_args()
    root = run_root(args)
    if args.phase!="all":
        stage(root,args.smoke,args.phase)
        return
    start = time.perf_counter()
    for name in PHASES:
        subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),
                        "--smoke" if args.smoke else "--full","--run-name",root.name,"--phase",name],
                       check=True)
    print("TOTAL",time.perf_counter()-start,flush=True)


if __name__=="__main__":
    main()
