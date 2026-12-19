"""4B-63 frozen case interventions. Run --smoke or --full in a fresh directory."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re
import statistics as stats
import subprocess
import sys
import time

sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")

import endgame_thinking_boss_62 as E
import finalize_endgame_62 as F

D, N, M, L = E.D, E.N, E.M, E.L
check, read, save, sha = E.check, E.read, E.save, E.sha
RUNS, BASE = E.RUNS, E.BASE
PHASES = ("prepare", "eval_63ab", "eval_63cd", "cold_verify", "score")
PUB, GOLD = "cold_input/exam.json", "private/labels.json"
AB, CD, COLD = "ab.json", "cd.json", "cold.json"
B_NOTES, D_NOTES = "cold_input/economy_notes.json", "cold_input/experience_notes.json"
D_STATE = "cold_input/experience_states.safetensors"
FULL, FINAL = F.SRC, F.DST
FINAL_PIN = "827f44aee49abae9c1d7f8d7cfc20337c7ebd5f0bc2327a65bd8a9949fd14931"
DRAWS, SEED = 10000, 630001
FILES = { "prepare": ("protocol.json", PUB, GOLD),
          "eval_63ab": (AB, B_NOTES), "eval_63cd": (CD, D_NOTES, D_STATE),
          "cold_verify": (COLD,), "score": ("case_scores.json", "result.json") }
BLIND = {"eval_63ab": {PUB}, "eval_63cd": {PUB, D_STATE}, "cold_verify": {PUB, B_NOTES, D_NOTES, D_STATE}}
STATE_PATHS = { "62": FULL / E.STATES, "61a": E.SIXTYA / M.STATES }
A_ARMS = ("note_only", "mem_only", "empty_mem", "donor_mem", "orig_stack", "oracle_evidence")
B_ARMS = ("H0", "H1", "E0", "E1_320B", "E3_snap", "E4_bm25", "full_nothink")
C_ARMS = ("B0_off", "B0_on", "B1_off", "B2_on", "B3_off", "B4_on")
D_ARMS = ("oracle_state_reader", "zero_mem", "note_80b", "note_320b", "zs_note_320b",
          "memkv_frozen", "memkv_donor", "full_off", "full_on_sample")
CHOICES = ("方案甲", "方案乙")
WRITE_CLASSES = ("skip", "ordinary", "crowded", "conflict")
GIB_LIMIT = 11.5

# Unique settings for the synthetic drafting environment. No benchmark entity names.
PREFIX = ("钿脊", "绀铆", "缃驳", "黛璧", "缇榫", "赭栓", "绛舌", "霁楔")
SUFFIX = ("衬幅", "扣距", "卷沿", "栅隙", "托角", "悬弧", "格纹", "插深")
LEVELS = (("展翼式", "抱环式"), ("疏鳞式", "密棘式"), ("仰瓦式", "覆穹式"),
          ("抱箍式", "挑棱式"), ("燕脊式", "鱼脊式"), ("半镫式", "双耳式"),
          ("截簇式", "绞束式"), ("纵楞式", "横桁式"))
FEATURES = tuple(a+b for a in PREFIX for b in SUFFIX)
SCENARIOS = ("砾汀设样", "鹭港拟构", "苔原打样", "潋波工案", "青螺选样", "鹇峡拟样", "萤径评样", "棠汀试构")
DESIGN_SYS = D.SYS
ZS_SYS = ("请把已给出的设计评审经历压缩成最多320个UTF-8字节的一行中文摘要。保留有助于判断新方案的"
          "综合评分及从记录可推断的偏好，只写摘要，不回答问题。")


def script_hashes():
    return E.scripts() | {name: sha(Path(__file__).with_name(name+".py")) for name in
        ("stage2_fork_diag_63", "audit_stage2_fork_diag_63", "finalize_endgame_62")}


def seals():
    sources = E.assets()
    first, first_pid = F.verify_source()
    last, last_pid = F.chain_final(FINAL, F.PHASES)
    check(last["score"] == FINAL_PIN and first_pid.isdisjoint(last_pid), "62-final pin/PIDs")
    proto = read(FINAL / "protocol.json")
    check(proto["source_chain"] == first and proto["base"] == BASE, "62-final linkage")
    for phase, file in (("eval_legacy_think", E.LEGACY), ("eval_long_noise", E.LONG),
                        ("eval_diag_en", E.DIAG)):
        frozen = read(FULL/file)["frozen"]
        check(frozen["base_before"] == frozen["base_after"] == BASE, phase+" upstream base")
    return sources | {"62-full": first, "62-final": last}


def measure(call):
    result, timing = E.timed(call)
    check(timing["peak_alloc_gib"] <= GIB_LIMIT, f"VRAM limit: {timing}")
    return result, timing


def graft_pairs(rows, labels, expected):
    """Exact mirrors use the inherited trajectory cluster and identical question."""
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(labels[r["id"]]["cluster"]), r["q"]].append(r)
    out = []
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda r:r["id"])
        check(len(group) == 2 and len({labels[r["id"]]["answer"] for r in group}) == 2,
              "incomplete mirror " + str(key))
        out.append(group)
    check(len(out) >= expected, "insufficient complete mirrors")
    return out


def noisy_donors(rows, labels):
    """KD_REAL has no mirror world. Match distinct answers within the same sealed cohort."""
    if rows[0]["bank"] != "C_OPEN_KD_REAL":
        return {a["id"]: b["id"] for pair in graft_pairs(rows, labels, len(rows)//2)
                for a,b in (pair, pair[::-1])}
    remaining, donors = list(rows), {}
    while remaining:
        a = remaining.pop(0)
        k = a["id"]
        def cost(b):
            x, y = labels[k]["answer"], labels[b["id"]]["answer"]
            ascii_a, ascii_b = [bool(re.search(r"[0-9]", s)) for s in (x,y)]
            return (ascii_a != ascii_b, abs(len(x)-len(y)), b["id"])
        b = min((x for x in remaining if D.norm(labels[x["id"]]["answer"]) !=
                 D.norm(labels[k]["answer"])), key=cost)
        remaining.remove(b)
        donors[k] = b["id"]
        donors[b["id"]] = k
    return donors


def history_files():
    files, _, _ = E.historic_files()
    names = ("train", "train_pool", "train_dev", "dev", "dev_en", "gate_candidates", "additions",
             "cases", "dataset", "episodes", "router_samples", "inventory", "loop", "labels", "tickets",
             "truth", "eval_streams", "open_stress_gold", "c_open_gold")
    roots = list((E.UP/"runs").glob("1.7B-*")) + list(E.SEALS) + [FULL, FINAL]
    for root in roots:
        files.extend(p for p in (root/"private").glob("*.json")
                     if any(p.stem == n or p.stem.startswith(n+"_") for n in names))
        files.extend(p for p in (root/"cold_input").glob("*.json")
                     if p.stem in ("manifest","exam","queries","open_stress","c_open","public_cases"))
    return sorted(set(files) | {FULL/E.PUB, FULL/E.GOLD})


def h8():
    return [[(-1 if (i & j).bit_count() % 2 else 1) for j in range(8)] for i in range(8)]


def experience(smoke):
    worlds, inputs, labels = {}, [], {}
    h = h8()
    check(all(sum(h[i][j]*h[i][k] for i in range(8)) == 8*(j == k)
              for j in range(8) for k in range(8)), "Hadamard design")
    for d in ((8,32) if smoke else (8,32,64)):
        for pair in range(2 if smoke else 8):
            rng = random.Random(SEED + d*100 + pair)
            theta = [rng.choice((-1,1)) for _ in range(d)]
            offsets = [rng.randrange(8) for _ in range(d)]
            js = rng.sample(range(d),4)
            trial = []
            for j in js:
                # Avoid observed Hadamard rows, and avoid their one-bit counterparts.
                g = j//8
                while True:
                    sign = [rng.choice((-1,1)) for _ in range(8)]
                    alt = [(-x if i == j%8 else x) for i,x in enumerate(sign)]
                    if sign not in h and alt not in h:
                        break
                trial.append((g,j,sign,alt))
            for side in (-1,1):
                wid = f"d{d}p{pair}{'a' if side == 1 else 'b'}"
                twin = wid[:-1]+("b" if side == 1 else "a")
                scene = SCENARIOS[pair]
                def specs(g, signs):
                    return "、".join(f"{FEATURES[j]}为{LEVELS[offsets[j]][s == 1]}"
                                    for j,s in enumerate(signs, g*8))
                scores = [side*sum(h[i][k]*theta[g*8+k] for k in range(8))
                          for g in range(d//8) for i in range(8)]
                turns = [f"{scene}评审记录：该方案采用「{specs(g,profile)}」，用户综合评分{scores[g*8+i]:+d}。"
                         for g in range(d//8) for i,profile in enumerate(h)]
                worlds[wid] = turns
                for qi,(g,j,sign,alt) in enumerate(trial):
                    key = f"{wid}q{qi}"
                    favored = LEVELS[offsets[j]][theta[j]*side == 1]
                    question = (f"沿用{scene}过去评审的同一套偏好，其他各组完全相同。"
                                f"方案甲采用「{specs(g,sign)}」。方案乙采用「{specs(g,alt)}」。"
                                "哪个方案更符合该用户的设计偏好？只答「方案甲」或「方案乙」。")
                    gold = CHOICES[int(sign[j%8] != theta[j]*side)]
                    inputs.append(dict(id=key, world=wid, twin=twin, q=question, bank=f"d{d}",
                                       oracle_fact=f"该用户在{scene}明确偏好{FEATURES[j]}为{favored}。",
                                       think=(qi == pair % 4 and (smoke or pair < 4))))
                    labels[key] = dict(answer=gold, cluster=[f"d{d}", pair], mirror=f"{twin}q{qi}",
                                       j=j, sign=sign[j%8], dim=d)
    return dict(rows=inputs, worlds=worlds), labels


def leakage(exp):
    words = set(FEATURES+SCENARIOS+tuple(v for pair in LEVELS for v in pair))
    phrases = set(exp["worlds"][k][i] for k in exp["worlds"] for i in range(len(exp["worlds"][k])))
    phrases.update(r["q"] for r in exp["rows"])
    pattern = re.compile("|".join(map(re.escape,sorted(map(E.canonical,words)))))
    exact = set(map(E.canonical,phrases))
    violations, scanned, sources = [], 0, {}
    for path in history_files():
        sources[str(path.relative_to(E.ROOT.parent))] = sha(path)
        for s in E.variants(read(path)):
            scanned += 1
            m = pattern.search(s)
            if m or s in exact:
                violations.append((path.name, m.group() if m else s[:70]))
                if len(violations) == 12:
                    raise ValueError(f"historical overlap {violations}")
    check(not violations, f"historical overlap {violations}")
    return dict(violations=len(violations), files=sources, strings=scanned, lexemes=len(words))


def benchmark_turns(smoke):
    # An evaluation-only single-user suite. Each class has its own evolving directory.
    things = (("夹梁饰面","漆绒","雾缎"),("罩边织纹","绀缣","枣绫"),("衔杆接头","硅扣","楠楔"),
              ("垫梁外裹","榛布","纹纸"),("格架横撑","鹿桦","杉骨"),("饰筒盖沿","黛绢","赭毡"))
    streams = {k: [] for k in WRITE_CLASSES}
    for i in range(4+(4 if smoke else 32)):
        topic, v, w = things[i%len(things)]
        values = (v,w)
        streams["skip"].append(("嗯，明白啦。","你好，再见！","好的，多谢。","有空再聊吧。")[i%4])
        streams["ordinary"].append(f"请记下，邢茉平常的{topic}用的是{values[i//6%2]}。")
        streams["crowded"].append(f"【枢舵工坊】邢茉的{topic}一项固定记作{values[i//6%2]}。")
        streams["conflict"].append(f"【纹盖研棚】更正一下，邢茉的{topic}之前用{values[i%2]}，今后固定改用{values[1-i%2]}，旧记录作废。")
    return streams


def material(smoke, *, scan=True):
    upstream, truth = (read(FULL / f) for f in (E.PUB,E.GOLD))
    directories = read(FULL/E.NOISY)["directories"]
    old = read(FULL/E.LONG)
    routed = {r["id"]:r for r in read(E.SIXTYA/M.TEST)}
    routes = read(E.SIXTYB/"cold_input/routes_4b.json")
    legacy = {r["id"]:r for r in upstream["legacy"]+upstream["cn"]}
    leg_source = {r["id"]:r for r in read(E.SIXTYB/"cold_input/manifest.json")["legacy"]}
    source_exam = read(E.SIXTYB/"cold_input/manifest.json")
    units,_,_ = N.unit_plan(source_exam,read(E.SIXTYB/"cold_input/oracle_plan.json"),routes)
    unit_of = {tuple(turns):i for i,turns in enumerate(units)}
    mem_of = {tuple(turns):i for i,turns in enumerate(read(E.SIXTYA/M.PLAN))}
    legacy_snap = defaultdict(list)
    for row in read(E.SIXTYB/"write_summary.json")["cn_trace"]:
        legacy_snap[row["unit"]].append(row["text"])
    snapshot_log = defaultdict(list)
    for row in old["extra"]["raw"]:
        snapshot_log[row["unit"]].append(row["text"])
    selected, groups = {}, defaultdict(list)
    for r in upstream["long"]:
        if r["goal"] in (4096,8192):
            groups[r["bank"],r["goal"]].append(r)
    rng = random.Random(SEED)
    inputs = dict(a=[],b=[],c=[],d={},bench=benchmark_turns(smoke))
    labels = {}
    for (bank,goal), rows in groups.items():
        if bank in ("S2","A1_crowded_habit") and goal != 8192:
            continue
        check(len(rows)==12, "62 cohort size")
        donors = noisy_donors(rows,truth)
        pool = {x["id"]: x for x in rows}
        picks = rows if not smoke else [pool[k] for k in (rows[0]["id"],donors[rows[0]["id"]])]
        for r in picks:
            k = r["id"]
            row = old["nm"][k]
            slot = row["route"]["key"]
            note, idx = directories[k][slot]
            turn_routes = old["extra"]["routes"][k]
            turns = [t for t,w in zip(r["turns"],turn_routes,strict=True) if w["key"]==slot]
            check(len(turns)==len(snapshot_log[idx]) and snapshot_log[idx][-1]==note,"sealed slot replay identity")
            slot_data = {key: dict(turns=[t for t,w in zip(r["turns"],turn_routes,strict=True) if w["key"]==key],
                                   history=snapshot_log[pos]) for key,(_,pos) in directories[k].items()}
            selected[k] = dict(id=k,q=r["q"],bank=bank,goal=goal,turns=r["turns"],
                clean=legacy[r["source"]]["turns"], stream=turns, route=slot, dir=directories[k],
                state=["62",idx], note=note, snapshots=snapshot_log[idx], slot_data=slot_data, route_keys=[w["key"] for w in turn_routes])
            texts = [truth[k]["answer"],truth[donors[k]]["answer"]]
            rng.shuffle(texts)
            inputs["a"].append(dict(selected[k], candidates=texts, donor=donors[k],
                                   donor_kind="matched_foreign" if bank=="C_OPEN_KD_REAL" else "mirror"))
            labels[k] = dict(truth[k], sealed_action=row["action"], own_index=texts.index(truth[k]["answer"]))
            if bank=="S2":
                # Upstream note-field subject syntax gives concrete, independently recountable
                # witnesses. The heuristic is not an entity recognizer.
                named = set(re.findall(r"【([^】]+)】",r["q"])) | {key for key in directories[k] if key in r["q"]}
                labels[k]["named"] = sorted(named - {"默认"})
                labels[k]["signal_mask"] = [n is None for n in r["noise"]]
            if goal==4096:
                inputs["b"].append(selected[k])
    episodes = {r["id"]:r["turns"] for r in upstream["legacy"]}
    for bank, shapes in (("cap_6topic",("cap_6topic",)),("A1_crowded_habit",("early","latest"))):
        for shape in shapes:
            pool = [r for r in upstream["legacy"] if r["bank"]==bank and truth[r["id"]]["shape"]==shape]
            pairs = graft_pairs(pool, truth, 24 if bank=="cap_6topic" else 12)
            rng.shuffle(pairs)
            count = 1 if smoke else 24 if bank=="cap_6topic" else 12
            for r in (r for pair in pairs[:count] for r in pair):
                k = r["id"]
                info = routed[k]
                offsets = routes["dirs"][leg_source[k]["stream"]][info["route"]]
                target = [episodes[k][i] for i in offsets]
                source = leg_source[k]["stream"]
                directory,slot_data = {},{}
                for slot, ids in routes["dirs"][source].items():
                    seq = tuple(episodes[k][i] for i in ids)
                    hist = legacy_snap[unit_of[seq]]
                    directory[slot] = [hist[-1],mem_of[seq]]
                    slot_data[slot] = dict(turns=list(seq),history=hist)
                hist = legacy_snap[unit_of[tuple(target)]]
                check(directory[info["route"]]==[info["note"],info["routed"]], "legacy state lineage")
                inputs["b"].append(dict(r,stream=target,clean=r["turns"],route=info["route"],
                                        dir=directory,state=["61a",info["routed"]],note=info["note"],
                                        snapshots=hist,slot_data=slot_data,route_keys=[w["key"] for w in routes["turns"][source]]))
                labels[k] = truth[k]
    cross = [r for r in upstream["cross"] if not smoke or r["id"][:3] in ("x00","x08")]
    for r in cross:
        k = r["id"]
        inputs["c"].append(dict(r,dir=directories[k], oracle_slots=re.findall(r"【([^】]+)】","".join(r["turns"]))))
        check(len(inputs["c"][-1]["oracle_slots"])==2,"cross evidence shape")
        labels[k] = dict(truth[k], cluster=[r["bank"],truth[k]["pair"]])
    inputs["d"], exp_truth = experience(smoke)
    labels.update(exp_truth)
    audit = leakage(inputs["d"]) if scan else None
    counts = [len(inputs[a]) for a in "abc"]+[len(inputs["d"]["rows"])]
    check(counts == ([12,10,4,32] if smoke else [72,120,32,192]), str(counts))
    return inputs, labels, audit


def workload(exam):
    streams = {tuple(slot["turns"]) for r in exam["b"] for slot in r["slot_data"].values()}
    return dict(a=len(exam["a"]),b_write=sum(map(len,streams)),b_read=len(exam["b"]),
                bench=sum(len(v)-4 for v in exam["bench"].values()),c=len(exam["c"]),
                d_write=sum(map(len,exam["d"]["worlds"].values())),d_read=len(exam["d"]["rows"]),
                d_think=sum(r["think"] for r in exam["d"]["rows"]))


def prepare(root, smoke):
    check(not root.exists(), "run directory already exists")
    upstream = seals()
    exam, gold, audit = material(smoke)
    forecast = workload(material(False,scan=False)[0]) if smoke else workload(exam)
    root.mkdir(parents=True,exist_ok=False)
    (root/"cold_input").mkdir()
    (root/"private").mkdir()
    source_protocol = read(FULL/"protocol.json")
    save(root/PUB,exam)
    save(root/GOLD,gold)
    save(root/"protocol.json",dict(experiment="4B-63", smoke=smoke, seed=SEED, draws=DRAWS,
        base=BASE, router_system=source_protocol["router_system"], cn_system=source_protocol["cn_system"],
        scripts=script_hashes(), upstream=upstream, leakage=audit, peak_alloc_limit_gib=GIB_LIMIT,
        workload=workload(exam),full_workload=forecast,
        counts={**{k:len(exam[k]) for k in "abc"},"d":len(exam["d"]["rows"])},
        cpu_base_verification="official 12-file SHA-256 seal, tied to pinned GPU fingerprint; no weights loaded in CPU stages"))


def request(q, context=None, think=False, cap=12, system=D.SYS):
    return system,D.evidence(q,context),1024 if think else cap,think


def answer_one(stack, req):
    ids = E.render(stack.tk, req)
    (out,), timing = measure(lambda:E.decode_batch(stack.model,stack.tk,[req],[ids],prefill_chunk=1024))
    return out | {"timing":timing}


def safe_batches(jobs, tk, singles):
    encoded = {k: E.render(tk, req) for k, req in jobs.items()}
    order = sorted(jobs, key=lambda k: (jobs[k][2:], -len(encoded[k]), k))
    while order:
        k = order[0]
        n = len(encoded[k])
        limit = 8 if n <= 600 else 6 if n <= 1200 else 4 if n <= 2000 else 2 if n <= 4000 else 1
        width = min(limit, max(1, 14000 // (n + jobs[k][2])))
        if k in singles:
            group = [k]
            order = order[1:]
        else:
            group = [i for i in order[:width] if jobs[k][2:] == jobs[i][2:] and i not in singles]
            removed = set(group)
            order = [i for i in order if i not in removed]
        yield group, [encoded[i] for i in group]


def timed_jobs(stack, jobs, singles=()):
    # Keep representative singleton work fixed across the hot and cold processes.
    aliases, primary, unique = defaultdict(list), {}, {}
    for k,q in jobs.items():
        key = k if k in singles else primary.setdefault(q,k)
        aliases[key].append(k)
        unique[key] = q
    out,profile = {},[]
    for keys,prompts in safe_batches(unique,stack.tk,set(singles)):
        chunk = max(128, min(1024, 2048 // len(keys)))
        rows,timing = measure(lambda:E.decode_batch(stack.model,stack.tk,[jobs[k] for k in keys],prompts,
                                                  prefill_chunk=chunk))
        profile.append(dict(n=len(keys),ms=timing["ms"],max_prompt=max(map(len,prompts)),
                            longest_answer=max(len(r["ids"]) for r in rows),think=jobs[keys[0]][3]))
        per_query = timing | {"ms":timing["ms"]/len(keys),"batch":len(keys)}
        for key,row in zip(keys,rows,strict=True):
            for alias in aliases[key]:
                out[alias] = row | {"timing":per_query}
    return out,profile


@contextmanager
def bank_files(root, experience_states=False):
    from safetensors import safe_open
    with ExitStack() as context:
        paths = {"D":root/D_STATE} if experience_states else STATE_PATHS
        views = {tag:context.enter_context(safe_open(path,framework="pt",device="cpu"))
                 for tag,path in paths.items()}
        def load(ref):
            if ref is None:
                return D.torch.zeros((1,*M.STATE_SHAPE),dtype=D.torch.bfloat16)
            tag, index = ref
            tensor = views[tag].get_tensor(str(index))
            check(tensor.dtype == D.torch.bfloat16 and tuple(tensor.shape)==tuple(M.STATE_SHAPE),
                  "native BF16 sealed state")
            return tensor[None]
        yield load


def bytestext(text):
    return len(text.encode("utf8")) if text is not None else 0


def feature_read(stack,r,arm,state,load):
    inp = dict(q=r["q"],note=r.get("note"),slot=state,path=r.get("route","默认"))
    (out,), timing = measure(lambda:stack.read([inp],arm,load(state) if arm=="mem" else None))
    return out | {"timing":timing}


def likelihood(stack,q,candidates,state,load):
    """Teacher force each complete continuation. No candidate is part of the prompt."""
    torch = D.torch
    prompt = E.render(stack.tk,request(q))
    toks = [stack.tk.encode(c,add_special_tokens=False) for c in candidates]
    check(all(toks), "candidate tokenization")
    width = len(prompt)+max(map(len,toks))
    ids = torch.tensor([prompt+t+[stack.tk.pad_token_id]*(width-len(prompt)-len(t)) for t in toks],device="cuda")
    mask = torch.tensor([[1]*(len(prompt)+len(t))+[0]*(width-len(prompt)-len(t)) for t in toks],device="cuda")
    pos = torch.arange(width,device="cuda")[None].expand(len(toks),-1)
    with torch.inference_mode(), stack.engine.readout(stack.engine.slots(load(state).expand(len(toks),-1,-1,-1,-1,-1))):
        logits = stack.model(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False,
                     logits_to_keep=width-(len(prompt)-1)).logits[:,:-1].float().log_softmax(-1)
        out = []
        for i,t in enumerate(toks):
            values = logits[i,:len(t)].gather(1,torch.tensor(t,device="cuda")[:,None])[:,0].tolist()
            total = math.fsum(values)
            out.append(dict(ids=t,token_logp=values,total=total,normalized=total/len(t)))
        return out


def route_read(stack,p,q,keys):
    with stack.routing():
        return N.ask_routes(stack.model,stack.tk,p,[dict(keys=list(keys),text=q,read=True)])[0]


def original(stack,p,r,load):
    namespace = r["state"][0]
    out, elapsed = measure(lambda:stack.query(p,r,r["dir"],lambda i:load([namespace,i])))
    check(out["route"]["key"] == r["route"], "sealed live read-route disagreement: "+r["id"])
    return out | {"timing":elapsed}


def a_case(stack,p,r,bank,load):
    states = dict(own=r["state"],empty=None,donor=bank[r["donor"]]["state"])
    preds = {arm:feature_read(stack,r,mode,states[tag],load) for arm,mode,tag in (
        ("note_only","std","own"),("mem_only","mem","own"),("empty_mem","mem","empty"),
        ("donor_mem","mem","donor"),("probe","probe","own"))}
    preds["orig_stack"] = original(stack,p,r,load)
    preds["oracle_evidence"] = answer_one(stack,request(r["q"],E.numbered(r["clean"])))
    # This is capped at one generated token to measure cold full-context prefill.
    # Cached content from a previous request is never carried into this timing.
    prefill = answer_one(stack,request(r["q"],E.numbered(r["turns"]),cap=1))
    probs, likelihood_time = measure(lambda:{key:likelihood(stack,r["q"],r["candidates"],state,load)
                                             for key,state in states.items()})
    return dict(predictions=preds, likelihood=probs, prefill=prefill,likelihood_time=likelihood_time)


def trim320(old,y,stops):
    clean = D.one_line(y["text"])
    if y["ids"][:1] == [28]:
        return old
    fields = clean.split(";")
    if len(y["ids"])==192 and y["ids"][-1] not in stops:
        fields.pop()
    while fields:
        tail = fields[-1].strip()
        copy = ";".join(fields).strip()
        if (tail and not tail.endswith((":", "：", "�")) and tail.count("(")==tail.count(")")
                and tail.count("[")==tail.count("]") and bytestext(copy)<=320):
            return copy
        fields.pop()
    return old


def rollout320(stack,p,streams):
    notes = ["无"]*len(streams)
    trace = []
    for step in range(max(map(len,streams),default=0)):
        which = [i for i,s in enumerate(streams) if step<len(s)]
        requests = [(p["cn_system"],N.cn_input(notes[i],streams[i][step]),192) for i in which]
        for i,y in zip(which,N.generate(stack.model,stack.tk,requests,batch=16,keep=True),strict=True):
            note = trim320(notes[i],y,stack.engine.stops)
            notes[i] = note
            trace.append(dict(unit=i,step=step,raw=y["text"],text=note,ids=y["ids"]))
    return notes,trace


def snapshots(history,last):
    # Store the active bounded note plus the latest K distinct earlier notes.
    previous = list(dict.fromkeys(x for x in reversed(history) if x not in ("","无",last)))[:4]
    return list(reversed(previous))


def economy_notes(stack,p,rows):
    streams = list(dict.fromkeys(tuple(slot["turns"]) for r in rows for slot in r["slot_data"].values()))
    offset = {s:i for i,s in enumerate(streams)}
    with E.adapter(stack.model,E.WRITER,16):
        (notes,trace), timing = measure(lambda:rollout320(stack,p,streams))
    result = {}
    for r in rows:
        slots = {}
        for key,slot in r["slot_data"].items():
            i = offset[tuple(slot["turns"])]
            slots[key] = dict(note320=notes[i],snapshots=snapshots(slot["history"],r["dir"][key][0]),unit=i)
        result[r["id"]] = slots[r["route"]] | {"slots":slots}
    return result, dict(timing320=timing,trace320=trace,unique_turns=sum(map(len,streams)),
                        unique_streams=len(streams),lengths=list(map(len,streams)))


def shingles(s):
    text = E.canonical(s)
    return Counter(text)+Counter(a+b for a,b in zip(text,text[1:]))


def bm25(q,turns):
    query = set(shingles(q))
    documents = [shingles(t) for t in turns]
    lengths = [d.total() for d in documents]
    avg = max(stats.mean(lengths),1.0)
    df = Counter(k for doc in documents for k in doc.keys() & query)
    weights = {k:math.log1p((len(turns)-n+.5)/(n+.5)) for k,n in df.items()}
    scores = [math.fsum(weights[k]*doc[k]*2.2/(doc[k]+1.2*(.25+.75*n/avg))
                        for k in sorted(doc.keys() & query)) for doc,n in zip(documents,lengths,strict=True)]
    return sorted(sorted(range(len(turns)),key=lambda i:(scores[i],i),reverse=True)[:3])


def b_case(stack,p,r,notes,load):
    orig = original(stack,p,r,load)
    # E arms include the common actual routing cost. H1 uses the same router
    # result and forces the neural read without gating or a note prompt.
    _, route_time = measure(lambda:route_read(stack,p,r["q"],r.get("keys",r["dir"])))
    t = time.perf_counter()
    retrieval = bm25(r["q"],r["turns"])
    retrieve_ms = 1000*(time.perf_counter()-t)
    snapshot = notes["snapshots"]+[r["note"]]
    evidence = {"E1_320B":notes["note320"],"E3_snap":"\n".join(snapshot),
                "E4_bm25":E.numbered([r["turns"][i] for i in retrieval]),
                "full_nothink":E.numbered(r["turns"])}
    out = {key:answer_one(stack,request(r["q"],v)) for key,v in evidence.items()}
    prefill = answer_one(stack,request(r["q"],E.numbered(r["turns"]),cap=1))
    out.update(H0=orig,H1=feature_read(stack,r,"mem",r["state"],load),
               E0=feature_read(stack,r,"std",r["state"],load))
    read_ms = {k:v["timing"]["ms"] + (route_time["ms"] if k in ("H1","E0","E1_320B","E3_snap") else
                                     retrieve_ms if k=="E4_bm25" else 0) for k,v in out.items()}
    return dict(predictions=out, read_ms=read_ms, retrieved=retrieval, retrieval_ms=retrieve_ms,
                route_ms=route_time["ms"],prefill=prefill)


def record_persist(f,tensor):
    f.write(memoryview(tensor.view(D.torch.int16).numpy()).cast("B"))


def advance_one(stack,turn,previous):
    torch = D.torch
    eng = stack.engine
    pieces = eng.pack_features([[turn]],M.CONFIG,solo=True)
    hidden = {layer:pieces[layer][0][0][None] for layer in D.LAYERS}
    mask = torch.ones((1,hidden[D.LAYERS[0]].shape[1]),dtype=torch.bool,device="cuda")
    return eng.S.advance(eng.mm,hidden,mask,previous=previous)


def write_benchmark(stack,p,streams):
    log = []
    # Keep two sets of LoRA handles resident without ever composing them.
    with E.adapter(stack.model,E.WRITER,16) as handles:
        resident = [(parent,name,base,getattr(parent,name)) for parent,name,base in handles]
    @contextmanager
    def writing():
        for parent,name,_,module in resident:
            setattr(parent,name,module)
        try:
            yield
        finally:
            for parent,name,base,_ in resident:
                setattr(parent,name,base)
    with D.torch.inference_mode():
        for kind,turns in streams.items():
            notes,large,states,snaps = {},{},{},{}
            for i,t in enumerate(turns):
                with stack.routing():
                    (route,),rt = measure(lambda:N.ask_routes(stack.model,stack.tk,p,[
                        dict(keys=list(notes),text=t,read=False)]))
                key = route["key"]
                write_ms = mem_ms = extra_ms = snap_ms = 0.
                raw, stored, raw320, stored320 = "",None,"",None
                noop = False
                if key!="=":
                    with writing():
                        (curr,trace), nt = measure(lambda:N.rollout(stack.model,stack.tk,stack.engine.stops,p,
                            [[t]],[notes.get(key,"无")],batch=1))
                        (y,), et = measure(lambda:N.generate(stack.model,stack.tk,[
                            (p["cn_system"],N.cn_input(large.get(key,"无"),t),192)],batch=1,keep=True))
                    start = time.perf_counter()
                    history = snaps.setdefault(key,[])
                    if key in notes:
                        history[:] = snapshots(history+[notes[key]],curr[0])
                    snap_ms = (time.perf_counter()-start)*1000
                    notes[key] = curr[0]
                    large[key] = trim320(large.get(key,"无"),y,stack.engine.stops)
                    states[key],mt = measure(lambda:advance_one(stack,t,states.get(key)))
                    write_ms,mem_ms,extra_ms = nt["ms"],mt["ms"],et["ms"]
                    raw,stored,raw320,stored320 = trace[0]["raw"],curr[0],y["text"],large[key]
                    noop = trace[0]["noop"]
                log.append(dict(kind=kind,i=i,warmup=i<4,route=key,noop=noop,raw=raw,stored=stored,
                    raw320=raw320,stored320=stored320,
                    router_ms=rt["ms"],note_ms=write_ms,memkv_ms=mem_ms,note320_ms=extra_ms,
                    snapshot_ms=snap_ms,total_write_ms=rt["ms"]+write_ms+mem_ms))
    return log


def eval_ab(root,p,data):
    stack = E.FrozenStack()
    a_bank = {r["id"]:r for r in data["a"]}
    with bank_files(root) as load:
        start = time.perf_counter()
        a = {k:a_case(stack,p,r,a_bank,load) for k,r in a_bank.items()}
        a_sec = time.perf_counter()-start
        start = time.perf_counter()
        notes,roll = economy_notes(stack,p,data["b"])
        b_write = time.perf_counter()-start
        save(root/B_NOTES,notes)
        start = time.perf_counter()
        b = {r["id"]:b_case(stack,p,r,notes[r["id"]],load) for r in data["b"]}
        b_read = time.perf_counter()-start
        start = time.perf_counter()
        bench = write_benchmark(stack,p,data["bench"])
        bench_sec = time.perf_counter()-start
    frozen = verify_base(stack)
    save(root/AB,dict(a=a,b=b,rollout=roll,bench=bench,frozen=frozen,
                     seconds=dict(a=a_sec,b_write=b_write,b_read=b_read,bench=bench_sec)))


def cross_view(directory,keys):
    return "\n".join(f"【{key}】{directory[key][0]}" for key in keys if key in directory)


def cold_plan(data):
    def first(rows,key):
        return set(x["id"] for x in {key(x):x for x in reversed(rows)}.values())
    return dict(a=sorted(first(data["a"],lambda r:(r["bank"],r["goal"]))),
                b=sorted(first(data["b"],lambda r:r["bank"])),
                c=sorted(first(data["c"],lambda r:r["bank"])),
                d=sorted(first([r for r in data["d"]["rows"] if r["think"]],lambda r:r["bank"])))


def cross_eval(stack,p,rows,single):
    jobs, routes = {}, {}
    explicit_keys, first, second = {},{},{}
    for r in rows:
        k, directory = r["id"],r["dir"]
        names = [key for key in directory if key!="默认" and key in r["q"]]
        explicit_keys[k] = sorted(names,key=r["q"].index)
        # Step 1 and step 2 use the literal same query. No scope rewrite or fallback.
        first[k] = route_read(stack,p,r["q"],directory)
        key = first[k]["key"]
        second[k] = route_read(stack,p,r["q"],[x for x in directory if x!=key]) if key in directory else None
        keys = [key] if key in directory else []
        if second[k] is not None and second[k]["key"] in directory and second[k]["key"]!=key:
            keys.append(second[k]["key"])
        routes[k] = dict(explicit=explicit_keys[k],first=first[k],second=second[k],masked=keys,
                         oracle=r["oracle_slots"],
                         oracle_missing=[name for name in r["oracle_slots"] if name not in directory])
        for pair,slots in zip((C_ARMS[:2],C_ARMS[2:4],C_ARMS[4:]),(explicit_keys[k],keys,r["oracle_slots"]),strict=True):
            for method,thinking in zip(pair,(False,True),strict=True):
                jobs[k+"/"+method] = request(r["q"],cross_view(directory,slots) or None,thinking)
    out,profile = timed_jobs(stack,jobs,{k for k in jobs if k.split("/")[0] in single})
    grouped = {k:dict(routes=v,predictions={method:out[k+"/"+method] for method in C_ARMS})
               for k,v in routes.items()}
    return grouped,profile


def experience_write(root,stack,p,data):
    torch = D.torch
    worlds = data["worlds"]
    ids, sequences = list(worlds),list(worlds.values())
    with E.adapter(stack.model,E.WRITER,16):
        (notes80,t80),m80 = measure(lambda:N.rollout(stack.model,stack.tk,stack.engine.stops,p,sequences,batch=36))
        (notes320,t320),m320 = measure(lambda:rollout320(stack,p,sequences))
    jobs = {k:(ZS_SYS,E.numbered(turns),192,False) for k,turns in worlds.items()}
    summary,z_prof = timed_jobs(stack,jobs)
    def persist():
        conf = dict(M.CONFIG, write_sub_batch=8)
        enc = stack.engine
        with (root/D_STATE).open("xb") as f,torch.inference_mode():
            header = L.state_sink(root/D_STATE,len(ids))
            f.write(len(header).to_bytes(8,"little"))
            f.write(header)
            for group in N.chunked(sequences,4):
                state = None
                for i in range(0,max(map(len,group)),8):
                    blocks = [s[i:i+8] for s in group]
                    features = enc.pack_features(blocks,conf)
                    if state is None:
                        state = enc.fold(features)
                        continue
                    lengths = [sum(map(len,ts)) for ts in features[D.LAYERS[0]]]
                    empty = torch.empty((0,stack.model.config.hidden_size),dtype=stack.model.dtype,device="cuda")
                    padded = {layer:torch.nn.utils.rnn.pad_sequence(
                        [torch.cat(ts) if ts else empty for ts in features[layer]],batch_first=True)
                        for layer in D.LAYERS}
                    mask = torch.arange(max(lengths),device="cuda")[None,:] < torch.tensor(lengths,device="cuda")[:,None]
                    state = enc.S.advance(enc.mm,padded,mask,previous=state)
                record_persist(f,enc.tensor(state).to(device="cpu",dtype=torch.bfloat16).contiguous())
    _,mem_time = measure(persist)
    notes = {}
    for i,(k,n1,n2) in enumerate(zip(ids,notes80,notes320,strict=True)):
        zs = summary[k]["text"].encode("utf8")[:320].decode("utf8","ignore").rstrip()
        notes[k] = dict(note80=n1,note320=n2,zs320=zs,state=["D",i])
    save(root/D_NOTES,notes)
    return notes,dict(trace80=t80,trace320=t320,time80=m80,time320=m320,zs=summary,zs_profile=z_prof,
                      mem_seconds=mem_time["ms"]/1000,
                      state_payload_bytes=len(ids)*M.STATE_BYTES,state_disk_bytes=(root/D_STATE).stat().st_size)


def experience_eval(stack,data,notes,load,single):
    jobs,preds,mem_elapsed = {},{},0.
    for r in data["rows"]:
        k,w = r["id"],r["world"]
        n = notes[w]
        doc = E.numbered(data["worlds"][w])
        views = {"oracle_state_reader":r["oracle_fact"],"zero_mem":None,"note_80b":n["note80"],
                 "note_320b":n["note320"],"zs_note_320b":n["zs320"],"full_off":doc}
        for tag,view in views.items():
            jobs[k+"/"+tag] = request(r["q"],view)
        if r["think"]:
            jobs[k+"/full_on_sample"] = request(r["q"],doc,True)
        current = n["state"]
        foreign = notes[r["twin"]]["state"]
        started = time.perf_counter()
        preds[k] = dict(predictions=dict(
            memkv_frozen=feature_read(stack,r,"mem",current,load),
            memkv_donor=feature_read(stack,r,"mem",foreign,load)))
        probs, timing = measure(lambda:{
            name:likelihood(stack,r["q"],CHOICES,state,load)
            for name,state in (("own",current),("empty",None),("donor",foreign))})
        preds[k].update(likelihood=probs,likelihood_time=timing)
        mem_elapsed += time.perf_counter()-started
    out,profile = timed_jobs(stack,jobs,{k for k in jobs if k.split("/")[0] in single})
    for k,result in out.items():
        case,method = k.split("/")
        preds[case]["predictions"][method] = result
    return preds,dict(profile=profile,mem_seconds=mem_elapsed)


def verify_base(stack):
    return dict(base_before=stack.before,base_after=E.check_base(stack.engine.base_params),oom=0)


def eval_cd(root,p,data):
    stack = E.FrozenStack()
    plan = cold_plan(data)
    start = time.perf_counter()
    c, c_prof = cross_eval(stack,p,data["c"],plan["c"])
    c_sec = time.perf_counter()-start
    start = time.perf_counter()
    notes,write = experience_write(root,stack,p,data["d"])
    d_write = time.perf_counter()-start
    start = time.perf_counter()
    with bank_files(root,True) as load:
        d, d_prof = experience_eval(stack,data["d"],notes,load,plan["d"])
    d_read = time.perf_counter()-start
    save(root/CD,dict(c=c,d=d,write=write,c_profile=c_prof,d_profile=d_prof,
        frozen=verify_base(stack),seconds=dict(c=c_sec,d_write=d_write,d_read=d_read)))


def cold_verify(root,p,data):
    stack = E.FrozenStack()
    plan = cold_plan(data)
    a_bank = {r["id"]:r for r in data["a"]}
    notes = read(root/B_NOTES)
    with bank_files(root) as load:
        a = {k:a_case(stack,p,a_bank[k],a_bank,load) for k in plan["a"]}
        b = {r["id"]:b_case(stack,p,r,notes[r["id"]],load) for r in data["b"] if r["id"] in plan["b"]}
    c,_ = cross_eval(stack,p,[r for r in data["c"] if r["id"] in plan["c"]],plan["c"])
    with bank_files(root,True) as load:
        d,_ = experience_eval(stack,data["d"]|{"rows":[r for r in data["d"]["rows"] if r["id"] in plan["d"]]},
                               read(root/D_NOTES),load,plan["d"])
    save(root/COLD,dict(a=a,b=b,c=c,d=d,frozen=verify_base(stack)))


def comparable(block):
    if isinstance(block,dict):
        return {k:comparable(v) for k,v in block.items()
                if k not in ("timing","read_ms","retrieve_ms","retrieval_ms","route_ms","likelihood_time")}
    if isinstance(block,list):
        return [comparable(x) for x in block]
    return block


def parity(root,data,ab,cd):
    plan = cold_plan(data)
    cold = read(root/COLD)
    check(cold["frozen"]==dict(base_before=BASE,base_after=BASE,oom=0),"cold base")
    n = tokens = 0
    for section,source in (("a",ab),("b",ab),("c",cd),("d",cd)):
        check(set(cold[section])==set(plan[section]),"cold plan "+section)
        for k,v in cold[section].items():
            check(comparable(source[section][k])==comparable(v),f"hot/cold mismatch {section}/{k}")
            n += 1
            tokens += sum(len(y["ids"]) for y in v["predictions"].values())
    return dict(n=n,exact=n,tokens=tokens,max_abs=0.0)


def analytic_answer(r,world,lab):
    # Reconstruct the linear system from the ratings which the reader actually saw.
    ratings = [int(re.search(r"综合评分([+-]\d+)。$",s)[1]) for s in world]
    g,k = divmod(lab["j"],8)
    terms = ratings[8*g:8*g+8]
    numer = sum(x*line[k] for x,line in zip(terms,h8(),strict=True))
    check(numer in (-8,8) and len(ratings)==lab["dim"],"malformed synthetic feedback")
    return CHOICES[int(numer*lab["sign"]<0)]


def p_delta(values,index):
    return {f"delta_{tag}{suffix}":values["own"][index][metric]-values[tag][index][metric]
            for tag in ("donor","empty") for metric,suffix in (("total",""),("normalized","_per_token"))}


def measured(row):
    return row.get("timing",{}).get("ms")


def runtime_metrics(pred):
    return {key:dict(ms=measured(v),timing_batch=v.get("timing",{}).get("batch",1),
                     truncated=int(v.get("closed_think") is False),
                     tokens=len(v["ids"])) for key,v in pred.items()}


def as_hit(p,gold):
    return int(D.norm(p["text"])==D.norm(gold))


def parse_cases(data,gold,ab,cd):
    refs = {r["id"]:r for r in read(FINAL/"case_scores.json")}
    out = {k:[] for k in "abcd"}
    for area,raw,rows in (("a",ab,data["a"]),("b",ab,data["b"]),("c",cd,data["c"]),
                          ("d",cd,data["d"]["rows"])):
        for r in rows:
            k = r["id"]
            g = gold[k]
            case = raw[area][k]
            preds = case["predictions"]
            methods = {s:as_hit(y,g["answer"]) for s,y in preds.items() if s!="probe"}
            meta = dict(id=k,bank=r["bank"],group=r["bank"],cluster=g["cluster"],hits=methods,
                        runtime=runtime_metrics(preds))
            if area=="a":
                methods["oracle_best"] = max(methods["note_only"],methods["mem_only"])
                meta.update(p_delta(case["likelihood"],g["own_index"]),
                    group=r["bank"]+"_"+str(r["goal"]), orig_action=preds["orig_stack"]["action"],
                    sealed_action=g["sealed_action"], donor_kind=r["donor_kind"],
                    donor_follow=as_hit(preds["donor_mem"],gold[r["donor"]]["answer"]),
                    prefill_ms=measured(case["prefill"]),
                    mem_rescue=int(methods["mem_only"] and not methods["orig_stack"]))
                if "signal_mask" in g:
                    all_keys = set(r["dir"])-{"默认"}
                    noisy = [(i,t,key) for i,(t,key,signal) in enumerate(zip(r["turns"],r["route_keys"],g["signal_mask"],strict=True))
                             if not signal and key in all_keys]
                    clean_canon = E.canonical("".join(r["clean"]))
                    subjects = []
                    for key in all_keys:
                        note = r["dir"][key][0]
                        for clause in note.split(";"):
                            subject = clause.split()[0] if clause and " " in clause else ""
                            if subject and E.canonical(subject) not in clean_canon and any(
                                    same==key and subject in t for _,t,same in noisy):
                                subjects.append((key,subject))
                    meta["contamination"] = dict(named_noise=len(noisy),target_noise=sum(key==r["route"] for _,_,key in noisy),
                          outside_subjects=sorted(set(subjects)),liuxin=int(any(subject=="刘昕" for _,subject in subjects)))
            elif area=="b":
                meta.update(read_ms=case["read_ms"],prefill_ms=measured(case["prefill"]),retrieved=case["retrieved"],group=(r["bank"]+"_"+g["shape"]
                   if r["bank"]=="A1_crowded_habit" else r["bank"]))
            elif area=="c":
                for tag,v in refs[k]["values"].items():
                    if tag in (E.NM,E.OFF,E.ON):
                        methods[tag] = v["em"]
                meta.update(mirror=g["pair"],route_first=case["routes"]["first"]["key"],
                            masked_count=len(case["routes"]["masked"]),explicit_count=len(case["routes"]["explicit"]),
                            oracle_missing=len(case["routes"]["oracle_missing"]))
            else:
                methods["analytic_hadamard"] = int(analytic_answer(r,data["d"]["worlds"][r["world"]],g)==g["answer"])
                own,foreign = (D.norm(preds[x]["text"]) for x in ("memkv_frozen","memkv_donor"))
                meta.update(p_delta(case["likelihood"],CHOICES.index(g["answer"])),
                    mirror=g["mirror"], donor_follow=as_hit(preds["memkv_donor"],gold[g["mirror"]]["answer"]),
                    flipped=int(own!=foreign and own in list(map(D.norm,CHOICES)) and foreign in list(map(D.norm,CHOICES))),
                    causal_pair=int(methods["memkv_frozen"] and as_hit(preds["memkv_donor"],gold[g["mirror"]]["answer"])))
            out[area].append(meta)
    check(all(r["hits"]["analytic_hadamard"]==1 for r in out["d"]),"analytic solvability")
    return out


def mean(values):
    values = list(values)
    return math.fsum(values)/len(values) if values else None


def paired(rows, left, right):
    grouped = defaultdict(list)
    for r in rows:
        if left in r["hits"] and right in r["hits"]:
            grouped[tuple(r["cluster"])].append(r["hits"][left]-r["hits"][right])
    if not grouped:
        return None
    n = D.np.array([len(v) for v in grouped.values()])
    sums = D.np.array([sum(v) for v in grouped.values()])
    rng = D.np.random.default_rng(SEED)
    draws = []
    for _ in range(DRAWS//250):
        idx = rng.integers(len(n),size=(250,len(n)))
        draws.extend(sums[idx].sum(1)/n[idx].sum(1))
    return dict(n=int(n.sum()),clusters=len(n),delta=float(sums.sum()/n.sum()),
                ci95=D.np.quantile(draws,[.025,.975]).tolist())


def accuracy_group(rows,area,compare=paired):
    arms = sorted({k for r in rows for k in r["hits"]})
    arms_stats = {}
    for arm in arms:
        active = [r for r in rows if arm in r["hits"]]
        lat = [r["runtime"][arm]["ms"] for r in active if arm in r["runtime"] and r["runtime"][arm]["ms"] is not None]
        runtime = [r["runtime"][arm] for r in active if arm in r["runtime"]]
        arm_row = dict(n=len(active),single_latency_n=sum(v["ms"] is not None and v["timing_batch"]==1 for v in runtime),
                       correct=sum(r["hits"][arm] for r in active),
                       acc=mean(r["hits"][arm] for r in active), latency_ms=mean(lat), latency_n=len(lat),
                       generated_tokens=mean(v["tokens"] for v in runtime),
                       think_truncated_rate=mean(v["truncated"] for v in runtime))
        if area in ("c","d"):
            if area=="c":
                groups = defaultdict(list)
                for r in active:
                    groups[tuple(r["cluster"])].append(r["hits"][arm])
                both = [int(all(v)) for v in groups.values() if len(v)==2]
            else:
                found = {r["id"]:r for r in active}
                both = [r["hits"][arm]*found[r["mirror"]]["hits"][arm] for r in active
                        if r["mirror"] in found and r["id"]<r["mirror"]]
            arm_row["both_correct"] = dict(n=len(both),correct=sum(both),rate=mean(both))
        arms_stats[arm] = arm_row
    pairs = []
    for i,a in enumerate(arms):
        for b in arms[:i]:
            value = compare(rows,a,b)
            if value is not None:
                pairs.append(dict(left=a,right=b,**value))
    answer = dict(n=len(rows),arms=arms_stats,pairs=pairs)
    if area in ("a","d"):
        for k in ("delta_donor","delta_empty","delta_donor_per_token","delta_empty_per_token","donor_follow"):
            answer[k] = mean(r[k] for r in rows)
        answer["positive_delta_donor"] = mean(r["delta_donor"]>0 for r in rows)
    if area=="a":
        answer.update(replay_actions=dict(Counter(r["orig_action"] for r in rows)),
                      sealed_actions=dict(Counter(r["sealed_action"] for r in rows)),
                      mem_rescue=sum(r["mem_rescue"] for r in rows),
                      donor_kind=dict(Counter(r["donor_kind"] for r in rows)))
    if area=="c":
        answer.update(first_routes=dict(Counter("AMBIGUOUS" if r["route_first"]=="AMBIGUOUS" else
              "MISSING" if r["route_first"] in M.MISSING else "single" for r in rows)),
              automatic_two=sum(r["masked_count"]==2 for r in rows), oracle_missing=sum(r["oracle_missing"] for r in rows))
    if area=="d":
        answer.update(donor_flip_rate=mean(r["flipped"] for r in rows),causal_pair_rate=mean(r["causal_pair"] for r in rows))
    return answer


def quantiles(values):
    return dict(mean=mean(values),p50=float(D.np.quantile(values,.50)),p95=float(D.np.quantile(values,.95)))


def occupancy(data):
    # Natural mixture comes from the sealed benchmark routes, not the balanced timer.
    used,counts = set(),Counter()
    for r in data["b"]:
        sig = tuple(r["turns"])
        if sig in used:
            continue
        used.add(sig)
        crowded = r["bank"] in ("A1_crowded_habit","cap_6topic")
        for key,turn in zip(r["route_keys"],r["turns"],strict=True):
            kind = ("skip" if key=="=" else "conflict" if re.search("改用|改为|改成|作废|更正|不再|停用|纠正",turn)
                    else "crowded" if crowded else "ordinary")
            counts[kind] += 1
    return counts


def economics(data,cases,ab,notes):
    bench = [r for r in ab["bench"] if not r["warmup"]]
    fields = ("router_ms","note_ms","memkv_ms","total_write_ms","note320_ms","snapshot_ms")
    by_class = {k:{field:quantiles([r[field] for r in bench if r["kind"]==k]) for field in fields}
                for k in WRITE_CLASSES}
    weights = occupancy(data)
    n = sum(weights.values())
    deploy = {field:math.fsum(weights[k]/n * by_class[k][field]["mean"] for k in WRITE_CLASSES)
              for field in fields}
    pred = {r["id"]:r for r in cases["b"]}
    natural = {r["id"]:r for r in data["b"]}
    slots = {method:[] for method in B_ARMS}
    for k,r in natural.items():
        per_arm_read = pred[k]["read_ms"]
        for arm in B_ARMS:
            keyed = arm not in ("E4_bm25","full_nothink")
            # Persistent payload including UTF-8 slot-key bytes. Database and
            # filesystem metadata are out of scope for all arms.
            current = sum(bytestext(key)+bytestext(n) for key,(n,_) in r["dir"].items())
            bytes_ = (current if arm in ("H0","H1","E0","E3_snap") else
                sum(bytestext(key)+bytestext(s["note320"]) for key,s in notes[k]["slots"].items()) if arm=="E1_320B"
                else bytestext("\n".join(r["turns"])))
            if arm in ("H0","H1"):
                bytes_ += len(r["dir"])*M.STATE_BYTES
            if arm=="E3_snap":
                bytes_ += sum(sum(map(bytestext,s["snapshots"]))+len(s["snapshots"])
                              for s in notes[k]["slots"].values())
            write = ((deploy["router_ms"]+deploy["note320_ms"] if arm=="E1_320B" else
                      deploy["router_ms"]+deploy["note_ms"]+
                      (deploy["memkv_ms"] if arm in ("H0","H1") else 0.)) if keyed else 0.)
            maint = deploy["snapshot_ms"]*len(r["turns"]) if arm=="E3_snap" else 0.
            write *= len(r["turns"])
            delta = pred[k]["prefill_ms"]-per_arm_read[arm]
            x = dict(bytes=bytes_,write_ms=write,maint_ms=maint,read_ms=per_arm_read[arm],
                     break_even=math.ceil((write+maint)/delta) if delta>0 and keyed else None)
            x.update({f"life_ms_q{q}":write+maint+q*x["read_ms"] for q in (1,10,100)})
            slots[arm].append(x)
    table = {}
    for arm,rows in slots.items():
        table[arm] = {k:mean(r[k] for r in rows if r[k] is not None) for k in rows[0]}
        table[arm].update(acc=mean(r["hits"][arm] for r in cases["b"]),
                          break_even_n=sum(r["break_even"] is not None for r in rows),
                          growth="O(T) transcript" if arm in ("E4_bm25","full_nothink") else
                                 "O(1) per retained slot; total depends on slot count")
    return dict(write_b1=dict(n=len(bench),warmup=sum(r["warmup"] for r in ab["bench"]),
               by_class=by_class, mixture_counts=weights, deployment_ms=deploy,
               measurement="single CUDA stream; synchronization included; 320B branch timed separately; no disk writes"),
                arms=table,native80B_training_for_320B=True,
                cost_model="write+maintenance+Q*read; empirical mixture from sealed routes; common payload excludes filesystem metadata",
                break_even_baseline="paired fresh full-context forward through first generated token, including prompt preparation")


def budgets(root,data,ab,cd):
    notes,exper = read(root/B_NOTES),read(root/D_NOTES)
    raw80 = cd["write"]["trace80"]
    raw320 = cd["write"]["trace320"]+ab["rollout"]["trace320"]
    src_bench = ab["bench"]
    samples80 = [note for r in data["a"]+data["b"]+data["c"] for note,_ in r["dir"].values()]
    samples80 += [x["text"] for x in raw80]+[r["stored"] for r in src_bench if r["stored"] is not None]
    samples80 += [n for r in notes.values() for s in r["slots"].values() for n in s["snapshots"]]
    samples320 = [x["text"] for x in raw320]+[r["stored320"] for r in src_bench if r["stored320"] is not None]
    samples320 += [j["zs320"] for j in exper.values()]
    raw_note = [r["raw"] for r in raw80+raw320]+[r[k] for r in src_bench for k in ("raw","raw320")]
    result = dict(max80=max(map(bytestext,samples80)),max320=max(map(bytestext,samples320)),
        overflow=sum(bytestext(n)>80 for n in samples80)+sum(bytestext(n)>320 for n in samples320),
        raw_biyong=sum("避用:" in n or "避用：" in n for n in raw_note))
    check(result["overflow"]==0,"note byte cap violated")
    return result


def estimate(root,ab,cd,p):
    targets,taken = p["full_workload"],p["workload"]
    observed = ab["seconds"] | cd["seconds"]
    measured_phases = {phase:read(root/(phase+".manifest.json"))["seconds"] for phase in PHASES[:-1]}
    overhead = max(0.,sum(measured_phases.values())-sum(observed.values()))
    forecasts = {k:observed[k]*targets[k]/taken[k] for k in observed}
    think_seconds = math.fsum(r["ms"]/1000 for r in cd["d_profile"]["profile"] if r["think"])
    forecasts["d_read"] = ((observed["d_read"]-think_seconds)*targets["d_read"]/taken["d_read"]+
                           think_seconds*targets["d_think"]/taken["d_think"])
    return dict(full_seconds=sum(forecasts.values())+overhead,full_by_task_seconds=forecasts,
                observed_seconds=observed,overhead_seconds=overhead,measured_phases=measured_phases,
                method="observed wall rate per case, unique streamed turn, or think query, including cold overhead; d64 changes prompt lengths; batching and EOS make this a forecast")


def summarize(root,p,data,cases,ab,cd,compare=paired):
    sections = {}
    for area,rows in cases.items():
        groups = {"ALL":rows}
        for tag in sorted({r["bank"] for r in rows}|{r["group"] for r in rows}):
            groups[tag] = [r for r in rows if tag in (r["bank"],r["group"])]
        sections[area] = {tag:accuracy_group(v,area,compare) for tag,v in groups.items()}
    contamination = [r for r in cases["a"] if "contamination" in r]
    witnesses = {r["id"]:r["contamination"] for r in contamination}
    return dict(groups=sections, hot_cold=parity(root,data,ab,cd),bootstraps=DRAWS,
        pollution=dict(n=len(witnesses),any_named_noise=sum(x["named_noise"]>0 for x in witnesses.values()),
                       target_noise=sum(x["target_noise"]>0 for x in witnesses.values()),
                       outside_subject=sum(bool(x["outside_subjects"]) for x in witnesses.values()),
                       liuxin=sum(x["liuxin"] for x in witnesses.values()),witnesses=witnesses),
        a_states=dict(reused=len({tuple(r["state"]) for r in data["a"]}),reencoded_bytes=0,reencode_seconds=0.,
                      referenced_bytes=len({tuple(r["state"]) for r in data["a"]})*M.STATE_BYTES),
        economy=economics(data,cases,ab,read(root/B_NOTES)),budgets=budgets(root,data,ab,cd),
        runtime=estimate(root,ab,cd,p))


def score(root,p,data):
    ab, cd, gold = (read(root/f) for f in (AB,CD,GOLD))
    cases = parse_cases(data,gold,ab,cd)
    result = summarize(root,p,data,cases,ab,cd)
    save(root/"case_scores.json",cases)
    save(root/"result.json",result)
    print("FULL FORECAST (minutes)",round(result["runtime"]["full_seconds"]/60,2),
          {k:round(v/60,2) for k,v in result["runtime"]["full_by_task_seconds"].items()},flush=True)


def blind(root,phase):
    allowed = set(BLIND[phase])|{"protocol.json"}|{s+".manifest.json" for s in PHASES}
    outputs = set(FILES[phase])|{phase+".manifest.json"}
    upstream = (E.UP_PUBLIC - {E.SIXTYA/M.STATES}) | set(STATE_PATHS.values())
    def hook(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        writing = args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
        if any(part.casefold()=="private" for part in path.parts):
            raise PermissionError("blind private boundary")
        if path.is_relative_to(root):
            if path.relative_to(root).as_posix() not in (outputs if writing else allowed):
                raise PermissionError("blind local allowlist")
        elif path.is_relative_to(RUNS) or path.is_relative_to(E.UP/"runs"):
            if writing or path not in upstream:
                raise PermissionError("blind upstream allowlist")
    sys.addaudithook(hook)
    probes = (root/GOLD,root/AB,root/CD,root/COLD,FULL/E.GOLD,FULL/E.LONG,FINAL/"case_scores.json",
              E.SIXTYFIRST/"private/cases.json")
    for path in probes:
        try:
            with path.open("rb"):
                pass
        except PermissionError:
            continue
        raise ValueError("blind guard opened "+str(path))
    return allowed, len(probes)


def chain(root, phases, visible=None):
    hashes,pids,inventory = {},set(),set()
    for phase in phases:
        file = phase+".manifest.json"
        row = read(root/file)
        check(row["phase"]==phase and row["previous"]==hashes and row["pid"] not in pids,file+" ancestry")
        check(row["blocked"]==(8 if phase in BLIND else 0) and row["oom"]==0,file+" runtime")
        check(row["base_before"]==row["base_after"]==BASE,file+" base")
        check(set(row["files"])==set(FILES[phase]) and inventory.isdisjoint(row["files"]),file+" payload")
        for k,v in row["files"].items():
            if visible is None or k in visible:
                check(sha(root/k)==v,"changed "+k)
        hashes[phase] = sha(root/file)
        pids.add(row["pid"])
        inventory.update((file,*row["files"]))
    check(D.inventory(root)==inventory,"unexpected run files")
    return hashes,pids


def verify_disk_model(upstream):
    check(sha(D.MODEL/"SHA256SUMS.txt")==D.MODEL_SEAL and all(
        sha(D.MODEL/f)==h for f,h in upstream["model"].items()),"official frozen disk base")


def stage(root, phase, smoke):
    start = time.perf_counter()
    runtime = {}
    if phase=="prepare":
        prepare(root,smoke)
        p = read(root/"protocol.json")
        verify_disk_model(p["upstream"])
        previous, blocked = {},0
        frozen = dict(base_before=BASE,base_after=BASE,oom=0)
    else:
        visible,blocked = blind(root,phase) if phase in BLIND else (None,0)
        previous,pids = chain(root,PHASES[:PHASES.index(phase)],visible)
        p = read(root/"protocol.json")
        check(p["smoke"]==smoke and p["experiment"]=="4B-63" and p["scripts"]==script_hashes()
              and os.getpid() not in pids and sha(D.MODEL/"SHA256SUMS.txt")==D.MODEL_SEAL
              and sha(M.LIB)==M.LIB_PIN,"phase identity")
        data = read(root/PUB)
        if phase=="score":
            verify_disk_model(p["upstream"])
            score(root,p,data)
            verify_disk_model(p["upstream"])
            frozen = dict(base_before=BASE,base_after=BASE,oom=0)
        else:
            for asset in (E.ROUTER,E.WRITER,E.SIXTYA/M.MEM,E.SIXTYA/M.GATES,E.SIXTYA/M.TAU,E.SIXTYFIRST/L.TAU):
                check(sha(asset)==p["upstream"]["adapters"][str(asset.relative_to(RUNS))],str(asset))
            { "eval_63ab":eval_ab, "eval_63cd":eval_cd,"cold_verify":cold_verify }[phase](root,p,data)
            file = {"eval_63ab":AB,"eval_63cd":CD,"cold_verify":COLD}[phase]
            # Temporarily authorize this phase's own committed result only.
            visible.add(file)
            frozen = read(root/file)["frozen"]
            peak = E.PEAKS["peak_alloc_gib"]
            check(0.<peak<=GIB_LIMIT, f"peak CUDA GiB {peak}")
            runtime = dict(peak_alloc_gib=peak,peak_reserved_gib=E.PEAKS["peak_reserved_gib"],
                           base_verification="sampled original tensor bytes and every original tensor version")
    if phase not in BLIND:
        runtime["base_verification"] = "official 12-file disk SHA-256 (CPU stage)"
    if phase in BLIND:
        visible.update(FILES[phase])
    elapsed = time.perf_counter()-start
    save(root/(phase+".manifest.json"),dict(phase=phase,pid=os.getpid(),previous=previous,
         blocked=blocked,seconds=elapsed,runtime=runtime,files={k:sha(root/k) for k in FILES[phase]},**frozen))
    print(phase, f"pid={os.getpid()} seconds={elapsed:.2f}",runtime,flush=True)


def run_path(path,smoke):
    default = "4B-63-smoke" if smoke else "4B-63-full"
    root = (E.ROOT/path).resolve() if path is not None else RUNS/default
    check(root.parent==RUNS and root.name==default,"use the designated 4B-63 run directory")
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--full",action="store_true")
    parser.add_argument("--run-dir",type=Path)
    parser.add_argument("--phase",choices=("all",*PHASES),default="all")
    args = parser.parse_args()
    root = run_path(args.run_dir,args.smoke)
    if args.phase!="all":
        stage(root,args.phase,args.smoke)
    else:
        check(not root.exists(),"run directory already exists")
        flag = "--smoke" if args.smoke else "--full"
        for name in PHASES:
            subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),flag,
                            "--run-dir",str(root),"--phase",name],check=True)


if __name__=="__main__":
    main()

