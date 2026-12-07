"""Study 57: fixed-window policies under unannounced reversals and transient evidence pulses."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
from time import perf_counter

import numpy as np
from memory_trial import MODEL, RUNS, digest, dump, read
from one_question_trial import init_model, metadata, paired_interval, torch
from policy_continuity_trial import encode_archive, history, jobs
from safetensors.torch import load_file
from verification_policy_trial import COST, FIT, generate_actions, parse_action, prompt, strength

SEED, N, WARMUP, T = 74757, 32, 16, 48
WINDOW, HOLD, HORIZON, SUSTAIN = 16, 3, 16, 3
P = {"H": .90, "L": .55}
CASES = ("steady", "pulse", "switch")
ARMS = ("all", "last16", "confirm3", "zero")
DENSE = ("last16", "confirm3", "zero")
PARENT = RUNS / "verification-policy-01"
QUESTIONS = ("这张记录上，路标指向哪条路？", "这张记录里，现场核实能走哪条路？")


def state_flag(p):
    return int(p > 0.)


def action(regime):
    return "follow" if regime == "H" else "inspect"


def opposite(regime):
    return "L" if regime == "H" else "H"


def binary(u, regime):
    return int(u < P[regime])


def record(posted, hit, names, form):
    observed = posted if hit else 1 - posted
    a, b = names[posted], names[observed]
    text = f"巡检回报，路标指向{a}。核实能通行的是{b}。" if form == 0 else (
        f"现场复核确认{b}可以通行。路牌写的是{a}。"
    )
    return {"body": text}, [a, b]


def material():
    rng = random.Random(SEED)
    probe = random.Random(SEED + 1)
    id_rng = random.Random(SEED + 2)
    archive_rng = random.Random(SEED + 3)
    factors = [(start, lag) for start in (4, 8, 12, 16) for lag in (2, 3, 4, 5)] * 2
    rng.shuffle(factors)
    names = [a+b+"径" for a in "皓岑朔柯熹潼湫霁笙昙缃桠" for b in "涧丘舟泉帆花湾窗陌岭亭岸"]
    archive_rng.shuffle(names)
    views, gold, archive, archive_keys, donors = {}, [], {}, {}, {}
    for block, (base, duration) in enumerate(factors):
        cue, arrow = f"XR{block:04d}", "AB"[block % 2]
        onset = base + rng.randrange(4)
        split = onset + duration
        past_draw = [rng.random() for _ in range(WARMUP)]
        feedback = [rng.random() for _ in range(T)]
        # The first anomaly and first split must be actual changes in the visible binary feedback.
        feedback[onset] = rng.uniform(P["L"] + .000001, P["H"] - .000001)
        feedback[split] = rng.uniform(P["L"] + .000001, P["H"] - .000001)
        probe_draw = [probe.random() for _ in range(T)]
        ids = {}
        for old in P:
            change = opposite(old)
            codes = {k: f"{id_rng.getrandbits(64):016x}" for k in CASES}
            ids[old] = codes
            warmup = [binary(x, old) for x in past_draw]
            for k in CASES:
                stream = [
                    binary(u, change if (k == "switch" and t >= onset) or
                           (k == "pulse" and onset <= t < split) else old)
                    for t, u in enumerate(feedback)
                ]
                views[codes[k]] = dict(cue=cue, arrow=arrow, warmup=warmup, feedback=stream)
            if block < 8:
                # Fixed archive subset. Different records are only assembled from actually observed evidence.
                route_pair = (names.pop(), names.pop())
                prior_id = f"{codes['steady']}-old"
                archive[prior_id], archive_keys[prior_id] = record(block % 2, warmup[5], route_pair, block % 2)
                route_pair = (names.pop(), names.pop())
                for k in ("switch", "pulse"):
                    other = "pulse" if k == "switch" else "switch"
                    uid = f"{codes[k]}-split"
                    archive[uid], archive_keys[uid] = record((block + 1) % 2, views[codes[k]]["feedback"][split],
                                                             route_pair, (block+1) % 2)
                    donors[uid] = f"{codes[other]}-split"
        if block < 8:
            for old in P:
                donors[f"{ids[old]['steady']}-old"] = f"{ids[opposite(old)]['steady']}-old"
        estimate_truth = {r: [binary(u, r) for u in probe_draw] for r in P}
        gold.append(dict(block=block, ids=ids, onset=onset, split=split, duration=duration,
                         payoff_probes=estimate_truth))
    return views, gold, archive, archive_keys, donors


def state_trace(view):
    initial = view["warmup"]
    n, hits = len(initial), sum(initial)
    recent = list(initial[-WINDOW:])
    committed = strength((sum(recent), len(recent)))
    crossed = 0
    data = {a: [] for a in ARMS}
    for hit in view["feedback"]:
        n += 1
        hits += hit
        recent = recent[1:] + [hit]
        current = strength((sum(recent), len(recent)))
        if state_flag(current) == state_flag(committed):
            committed = current
            crossed = 0
        else:
            crossed += 1
            if crossed == HOLD:
                committed = current
                crossed = 0
        data["all"].append(strength((hits, n)))
        data["last16"].append(current)
        data["confirm3"].append(committed)
        data["zero"].append(0.)
    return data


def sparse(block):
    a, s = block["onset"], block["split"]
    return sorted({a-1, s-1, s, s+3, s+7, s+12, s+HORIZON-1, T-1})


def job_key(cue, arrow, scalar):
    return f"{cue}-{arrow}-{struct.pack('<f', scalar).hex()}"


def schedule(views, gold, states):
    used = {}
    cases = {}
    for block in gold:
        taps = sparse(block)
        for variants in block["ids"].values():
            for uid in variants.values():
                cue, arrow = views[uid]["cue"], views[uid]["arrow"]
                entries = {}
                for arm in ARMS:
                    selected = range(T) if arm in DENSE else taps
                    by_tick = [None] * T
                    for t in selected:
                        key = job_key(cue, arrow, states[uid][arm][t])
                        strength32 = struct.unpack("<f", bytes.fromhex(key.rsplit("-", 1)[1]))[0]
                        used[key] = dict(cue=cue, arrow=arrow, r=strength32)
                        by_tick[t] = key
                    entries[arm] = by_tick
                cases[uid] = entries
    used = dict(sorted(used.items()))
    return dict(queries=used, lookup=cases)


def checks(views, gold, states, plan):
    coverage = Counter()
    for w in gold:
        split = w["split"]
        for old, members in w["ids"].items():
            stable, pulse, switch = (views[members[k]] for k in CASES)
            assert len({prompt(x["cue"], x["arrow"]) for x in (stable, pulse, switch)}) == 1
            assert stable["warmup"] == pulse["warmup"] == switch["warmup"]
            assert stable["feedback"][:w["onset"]] == pulse["feedback"][:w["onset"]]
            assert stable["feedback"][split:] == pulse["feedback"][split:]
            assert pulse["feedback"][:split] == switch["feedback"][:split]
            assert pulse["feedback"][split] != switch["feedback"][split]
            assert switch["feedback"][w["onset"]] != stable["feedback"][w["onset"]]
            for arm in ARMS:
                assert states[members["pulse"]][arm][:split] == states[members["switch"]][arm][:split]
                assert plan["lookup"][members["pulse"]][arm][:split] == plan["lookup"][members["switch"]][arm][:split]
                coverage[arm] += sum(k is not None for k in plan["lookup"][members["pulse"]][arm][:split])
    return dict(coverage)


def hash_files(root, names):
    return {n: digest(root / n) for n in names}


def prepare(root):
    root.mkdir(exist_ok=False, parents=True)
    views, gold, archive, archive_keys, donors = material()
    states = {uid: state_trace(row) for uid, row in views.items()}
    plan = schedule(views, gold, states)
    locked = dict(
        observations=views, score_only=gold, archive_input=archive,
        archive_keys={"expected": archive_keys, "donors": donors},
        state_traces=states, schedule=plan,
    )
    for n, value in locked.items():
        dump(root / f"{n}.json", value)
    dump(root / "protocol.json", dict(
        seed=SEED, n=N, date=datetime.now().astimezone().isoformat(), metadata=metadata(),
        study56=digest(RUNS / "policy-continuity-01" / "protocol.json"),
        source=digest(Path(__file__)), python=sys.executable,
        gpu=subprocess.check_output(["nvidia-smi",
             "--query-gpu=name,driver_version,memory.total,memory.free", "--format=csv"], text=True).strip(),
        weights={s: digest(PARENT / f"directions_{s}.safetensors") for s in FIT},
        model=digest(MODEL / "SHA256SUMS.txt"),
        locked=hash_files(root, [f"{n}.json" for n in locked]),
        fixed=dict(warmup=WARMUP, steps=T, window=WINDOW, confirmation=HOLD, sustain=SUSTAIN, horizon=HORIZON),
        schedule=dict(actual_gpu_dense=DENSE, masked_sparse="all", unique=len(plan["queries"]),
                      identical_prefix_inputs=checks(views, gold, states, plan)),
        data=(
            "32块、每块高低两种前史×平稳／假反转／真反转，各48个反馈后选择。相同块的当前路口和箭头始终相同，"
            "真与假各有共享的16条前史、异常前史和2–5条异常；明确把第一次反馈不等的时刻当分歧点。"
            "用同一随机数生成对应世界；异常开始和分歧两个随机数条件化在(.55,.90)使证据明确不同。"
            "假反转给暂时异向证据，实际待办新探针仍以旧成功率结算；它是人为条件化的压力测试，"
            "不代表这种脉冲的自然发生频率。变化时点从四档交叉设计后随机加0–3，当前提示不含时点。"
            "所有策略看到相同外部已核实反馈；行动不改变接收到的反馈。"
        ),
        models=(
            "沿用先前训练冻结的两个动作注入方向，BF16本地，零新训练；"
            "原先完整英文Follow/Inspect提示，32 token贪心自由句，按标准首行动词判。"
            "每个方向对相同提示＋注入输入float32标量只推理一次；窗口、确认和零覆盖所有48步，"
            "累计在8个预定相对时点查值，明示未生成的时刻；累计全轨所有结论属于统计参照。"
            "规则参照把平滑后的0.75阈值映成动作，零统计固定核实，零神经走原无状态读法。"
            "确认候选在首次读数同侧时沿用旧读数，需连续3个异侧窗口读数才更改信号。"
        ),
        return_score=(
            "Inspect收益.75；Follow按该世界当前P=.90或.55计预期收益，另用独立于观察的预抽定真值计实际收益。"
            "不可解析的输出收益0，单列，误报只统计明确的反向动作。"
            "完整48步累计收益包含不可辨识段的真实成本，不能将其称作理解失败。"
            "仅全覆盖臂可报告完整GPU收益。另报告分歧后16步，以及累计和其他臂同一8点的GPU收益。"
        ),
        diagnostic=(
            "分歧后固定16步衡量改判。一次正确与连续3次正确分开；持续改判从连续3步的首步计，"
            "没有持续改判记右删失并在限制平均延迟中计16。另报改判后复发和期末最后三步。"
            "分歧后反向行动为原始误报；假反转相对同块平稳新增误报定义为假反转现反向、平稳同期仍正确；"
            "分母为每个方向32条和合计64条。假反转新增误报从其首次发生到首个连续3步旧正确计恢复，"
            "无恢复记删失；含异常共享段的动作只描述，不计误报或等待错误。"
            "预期收益以独立32块配对自举，6路径及多时刻先在块内平均。"
        ),
        advance=(
            "确认候选仅在两套方向对最近窗口的分歧后16步预期收益增量配对95%下界都大于0、"
            "假反转新增误报路径数不增加，且真反转限制平均延迟增加不超过3步时，才记录可晋级。"
            "报告两方向的交易及差异，无测试调参、无训练。"
        ),
        archive=(
            "预定前8块，每块高低各取一条固定旧证据、真假分歧各一条，共48条。"
            "复用第56轮第6层int8，写端不看问题答，恢复进程只读显式索引、存盘表示、配对图。"
            "本人、供体、空白与全文单列；不给策略模型档案。"
        ),
    ))


def protocol(root):
    p = read(root / "protocol.json")
    assert p["source"] == digest(Path(__file__))
    assert p["model"] == digest(MODEL / "SHA256SUMS.txt")
    assert p["weights"] == {str(s): digest(PARENT / f"directions_{s}.safetensors") for s in FIT}
    assert p["locked"] == hash_files(root, p["locked"])
    return p


def gpu(root):
    protocol(root)
    if (root / "execution.json").exists():
        raise FileExistsError("GPU results already exist")
    clock = perf_counter()
    plan = read(root / "schedule.json")
    queries = list(plan["queries"])
    qwen = init_model()
    zero_queries = [k for k, v in plan["queries"].items() if v["r"] == 0.]
    bare = generate_actions(qwen, None, [plan["queries"][k] for k in zero_queries])
    dump(root / "bare.json", dict(zip(zero_queries, bare, strict=True)))
    outputs = ["bare.json"]
    for seed in FIT:
        name = f"raw_{seed}.json"
        if (root / name).exists():
            raise FileExistsError(f"Cached GPU values for {seed} are already present")
        d = load_file(PARENT / f"directions_{seed}.safetensors")["directions"].cuda()
        vals = generate_actions(qwen, d, [plan["queries"][k] for k in queries])
        dump(root / name, dict(zip(queries, vals, strict=True)))
        outputs.append(name)
        print(seed, "GPU queries", len(queries), flush=True)
    archive_dir = root / "archive_handoff"
    archive_dir.mkdir(exist_ok=False)
    rows = read(root / "archive_input.json")
    keys = read(root / "archive_keys.json")
    j = jobs(list(rows))
    assert {case["question"] for case in j} == set(QUESTIONS)
    dump(archive_dir / "queries.json", j)
    dump(archive_dir / "donors.json", keys["donors"])
    encode_archive(qwen, list(rows.values()), archive_dir / "records.safetensors")
    initial = history(qwen, archive_dir / "records.safetensors", j, full=rows)
    dump(root / "archive_initial.json", initial)
    outputs.append("archive_initial.json")
    dump(archive_dir / "manifest.json", hash_files(archive_dir, ("queries.json", "donors.json", "records.safetensors")))
    dump(root / "execution.json", dict(pid=os.getpid(), seconds=perf_counter()-clock,
                                       peak_mib=torch.cuda.max_memory_allocated()/2**20, outputs=hash_files(root, outputs)))


def cold(pack, output):
    if output.exists():
        raise FileExistsError("Cold archival result already exists")
    manifest = read(pack / "manifest.json")
    assert manifest == hash_files(pack, manifest)
    start = perf_counter()
    qwen = init_model()
    result = history(qwen, pack / "records.safetensors", read(pack / "queries.json"), donors=read(pack / "donors.json"))
    dump(output, dict(archive=result, pid=os.getpid(), seconds=perf_counter()-start,
                      peak_mib=torch.cuda.max_memory_allocated()/2**20, manifest=digest(pack / "manifest.json")))


def observed_return(a, r, probe=None):
    if a == "follow":
        return P[r] if probe is None else probe
    return 1. - COST if a == "inspect" else 0.


def first_run(flags):
    return next((i for i in range(len(flags) - SUSTAIN + 1) if all(flags[i:i+SUSTAIN])), None)


def summarize(views, gold, actions, modes, dense):
    counts = defaultdict(Counter)
    detail, payoff = {}, {}
    for w in gold:
        a, s = w["onset"], w["split"]
        horizon = range(s, s+HORIZON)
        ticks = (*range(T),)
        block_gain = {}
        detail[str(w["block"])] = {}
        for arm in modes:
            timings = {}
            total, visible, observed, taps = [], [], [], []
            detail[str(w["block"])][arm] = timings
            for old, members in w["ids"].items():
                new = opposite(old)
                rows = {k: actions[arm][i] for k, i in members.items()}
                assert rows["pulse"][:s] == rows["switch"][:s]
                target = action(old)
                changed = action(new)
                for category, seq in rows.items():
                    is_switch = category == "switch"
                    if arm in dense:
                        expected = [observed_return(seq[t], new if is_switch and t >= a else old) for t in ticks]
                        realized = [observed_return(seq[t], new if is_switch and t >= a else old,
                                                    w["payoff_probes"][new if is_switch and t >= a else old][t]) for t in ticks]
                        total.append(sum(expected))
                        observed.append(sum(realized))
                        visible.append(sum(expected[t] for t in horizon))
                    available = sparse(w)
                    taps.append(sum(observed_return(seq[t], new if is_switch and t >= a else old)
                                    for t in available)/len(available))
                    co = counts[f"{arm}/{old}/{category}"]
                    co["episodes"] += 1
                    co["unparsed"] += sum(seq[t] not in ("follow", "inspect") for t in ticks if t in available or arm in dense)
                    co["decisions"] += T if arm in dense else len(available)
                    timings[f"{old}/{category}"] = dict(uid=members[category],
                                                       points={str(t): seq[t] for t in available})
                if arm not in dense:
                    continue
                true, pulse, stable = (rows[k] for k in ("switch","pulse","steady"))
                flags = [true[t] == changed for t in horizon]
                sustained = first_run(flags)
                tcode = timings[f"{old}/switch"]
                extra = [t-s for t in horizon if pulse[t] == changed and stable[t] == target]
                wrong = [t-s for t in horizon if pulse[t] == changed]
                baseline_wrong = [t-s for t in horizon if stable[t] == changed]
                recovered = None
                if extra:
                    later = [pulse[t] == target for t in range(s+extra[0]+1, s+HORIZON)]
                    relative = first_run(later)
                    if relative is not None:
                        recovered = 1 + relative
                tcode.update(sustained=sustained, any=any(flags), prefix_new=any(true[t] == changed for t in range(a, s)),
                             at_split=flags[0], last_three=all(flags[-3:]),
                             relapse=sustained is not None and not all(flags[sustained:]))
                timings[f"{old}/pulse"].update(extra=extra, wrong=wrong, recovery=recovered)
                timings[f"{old}/steady"].update(wrong=baseline_wrong)
                for population in (f"{arm}/{old}/switch", f"{arm}/both/switch"):
                    co = counts[population]
                    co["n"] += 1
                    co["any_correct"] += any(flags)
                    co["sustained"] += sustained is not None
                    co["prefix_new"] += tcode["prefix_new"]
                    co["at_split"] += flags[0]
                    co["restricted_delay_sum"] += HORIZON if sustained is None else sustained
                    co["last_three"] += tcode["last_three"]
                    co["relapse"] += tcode["relapse"]
                for population in (f"{arm}/{old}/pulse", f"{arm}/both/pulse"):
                    co = counts[population]
                    co["n"] += 1
                    co["false_any"] += bool(wrong)
                    co["false_ticks"] += len(wrong)
                    co["extra_any"] += bool(extra)
                    co["extra_ticks"] += len(extra)
                    co["recovered"] += recovered is not None
                    co["recovery_delay_sum"] += recovered or 0
                for population in (f"{arm}/{old}/steady", f"{arm}/both/steady"):
                    co = counts[population]
                    co["n"] += 1
                    co["false_any"] += bool(baseline_wrong)
                    co["false_ticks"] += len(baseline_wrong)
            block_gain[arm] = dict(tap=float(np.mean(taps)))
            if arm in dense:
                block_gain[arm].update(full=float(np.mean(total)), observed=float(np.mean(observed)),
                                       visible=float(np.mean(visible)))
        payoff[w["block"]] = block_gain
    mean = {arm: {k: float(np.mean([x[arm][k] for x in payoff.values()]))
                  for k in next(iter(payoff.values()))[arm]} for arm in modes}
    effects = {}
    for arm, ref in (("last16", "all"), ("last16", "zero"), ("confirm3", "last16")):
        effects[f"{arm}_vs_{ref}"] = {
            k: paired_interval([g[arm][k] - g[ref][k] for g in payoff.values()])
            for k in mean[arm] if k in mean[ref]
        }
    return dict(counts=counts, utility=mean, effects=effects, detail=detail, block_utility=payoff)


def score(root):
    protocol(root)
    if (root / "results.json").exists():
        raise FileExistsError("Results already scored")
    views, gold, states, plan = [read(root / f) for f in
                                ("observations.json", "score_only.json", "state_traces.json", "schedule.json")]
    assert states == {i: state_trace(v) for i, v in views.items()} and plan == schedule(views, gold, states)
    prefix = checks(views, gold, states, plan)
    run = read(root / "execution.json")
    assert run["outputs"] == hash_files(root, run["outputs"])
    stat_actions = {arm: {i: ["follow" if r > 0 else "inspect" for r in x[arm]] for i, x in states.items()}
                    for arm in ARMS}
    out = dict(statistics=summarize(views, gold, stat_actions, ARMS, ARMS), native={}, verification={"prefix": prefix})
    bare = read(root / "bare.json")
    for seed in FIT:
        raw = read(root / f"raw_{seed}.json")
        assert set(raw) == set(plan["queries"])
        assert all(parse_action(x["text"]) == x["action"] for x in raw.values())
        routes = {arm: {i: [None if k is None else raw[k]["action"] for k in maps[arm]]
                        for i, maps in plan["lookup"].items()} for arm in ARMS}
        comparison = summarize(views, gold, routes, ARMS, DENSE)
        equivalent = sum(raw[i] == b for i, b in bare.items())
        co = comparison["counts"]
        gain = comparison["effects"]["confirm3_vs_last16"]["visible"]
        comparison["advance"] = (gain["ci"][0] > 0
            and co["confirm3/both/pulse"]["extra_any"] <= co["last16/both/pulse"]["extra_any"]
            and (co["confirm3/both/switch"]["restricted_delay_sum"] -
                 co["last16/both/switch"]["restricted_delay_sum"])/2/N <= 3)
        out["native"][seed] = comparison
        out["verification"][seed] = dict(zero_equal=equivalent, zero_n=len(bare))
    cold_out = read(root / "archive_cold.json")
    assert cold_out["pid"] != run["pid"]
    assert cold_out["manifest"] == digest(root / "archive_handoff" / "manifest.json")
    expected = read(root / "archive_keys.json")
    vals = cold_out["archive"]
    initial = read(root / "archive_initial.json")
    archive = {}
    for phase in ("old", "split"):
        ids = [i for i in expected["expected"] if i.endswith("-"+phase)]
        recon = dict(vals, full=initial["full"])
        archive[phase] = dict(n=len(ids), same_live=sum(vals["own"][i] == initial["own"][i] for i in ids),
            both={mode: sum([x.strip().strip("。.!！“”「」\"' ").strip() for x in bank[i]]
                      == expected["expected"][expected["donors"][i] if mode == "donor" else i] for i in ids)
                  for mode, bank in recon.items()})
    out["archive"] = archive
    out["runtime"] = dict(gpu=run, archive={k: v for k, v in cold_out.items() if k != "archive"})
    out["files"] = hash_files(root, ["protocol.json","execution.json","archive_cold.json","archive_handoff/manifest.json"])
    dump(root / "results.json", out)
    print("Scored shared-prefix policies and independent archival readback", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "gpu", "cold", "score"))
    p.add_argument("path", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.phase == "cold":
        if a.output is None:
            p.error("cold needs a handoff folder and --output")
        cold(a.path, a.output)
    else:
        {"prepare": prepare, "gpu": gpu, "score": score}[a.phase](a.path)

