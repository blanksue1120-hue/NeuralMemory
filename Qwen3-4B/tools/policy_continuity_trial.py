"""Study 56: counterfactual policy reversal across restarts, with a separate event archive."""
import argparse
from collections import Counter
from datetime import datetime
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import load_file, save_file

from memory_trial import MODEL, RUNS, digest, dump, read
from one_question_trial import init_model, metadata, paired_interval, torch
from record_activation_trial import WIDTH, answer, blocks, envelope, norm
from record_codec_trial import encode, unpack
from record_layer_transfer import read_memory
from verification_policy_trial import COST, FIT, generate_actions, parse_action, prompt, strength

SEED = 74656
N = 32
WINDOW = 16
LAYER = 6
PARENT = RUNS / "verification-policy-01"
REGIMES = {"H": .90, "L": .55}
FORMS = (
    "巡检回报。路标上指的是{a}。踏勘后核实，实际能走的是{b}。",
    "巡路登记：现场确认{b}可通行；路牌写的是{a}。",
)
QUESTIONS = ("这张记录上，路标指向哪条路？", "这张记录里，现场核实能走哪条路？")
POST_TICKS = (4, 8, 12, 16)


def material():
    rng = random.Random(SEED)
    outcome_rng = random.Random(SEED + 1)
    names = [a + b + "径" for a in "祈沐桦葵凌纭菱莘沅旻禾凝弦溯芦璞琢" for b in "琴浦帆溪笛梢津叶蕉棱泉屿杉锦野皋"]
    rng.shuffle(names)
    before, after, truth = {}, {"feedback": {}, "rows": {}}, []
    for i in range(N):
        cue = f"XN{i:04d}"
        arrow = "AB"[i % 2]
        phases = []
        for j in (0, 1):
            keys = {r: f"{rng.getrandbits(64):016x}" for r in REGIMES}
            order = list(keys)
            rng.shuffle(order)
            routes = dict(zip("AB", (names.pop(), names.pop()), strict=True))
            posted = [rng.choice("AB") for _ in range(WINDOW)]
            anchor = (5 * i + 3 * j + 2) % WINDOW
            packs = {}
            for regime in order:
                hits = rng.choice((14, 15, 16) if regime == "H" else (8, 9, 10))
                ok = regime == "H"
                good = set(rng.sample([z for z in range(WINDOW) if z != anchor], hits - ok))
                if ok:
                    good.add(anchor)
                stream = [dict(cue=f"XE{i:03d}{j}{e:02d}", posted=a,
                               observed=a if e in good else ("B" if a == "A" else "A"))
                          for e, a in enumerate(posted)]
                a, b = (routes[stream[anchor][f]] for f in ("posted", "observed"))
                packs[regime] = dict(id=keys[regime], anchor=anchor, stream=stream, answers=[a, b],
                                     body=FORMS[(i + j) % 2].format(a=a, b=b))
            phases.append((keys, order, packs))
        old, old_order, old_packs = phases[0]
        new, new_order, new_packs = phases[1]
        for r in old_order:
            pack = old_packs[r]
            opposite = "L" if r == "H" else "H"
            before[old[r]] = dict(cue=cue, arrow=arrow, donor=old[opposite], stream=pack["stream"],
                                  archive=dict(body=pack["body"], anchor=pack["anchor"]))
        for r in new_order:
            pack = new_packs[r]
            after["feedback"][new[r]] = dict(stream=pack["stream"],
                                             archive=dict(body=pack["body"], anchor=pack["anchor"]))
        variants = {r + s: f"{rng.getrandbits(64):016x}" for r in REGIMES for s in REGIMES}
        pairs = list(variants)
        rng.shuffle(pairs)
        for v in pairs:
            r, s = v
            other_r = "L" if r == "H" else "H"
            other_s = "L" if s == "H" else "H"
            after["rows"][variants[v]] = dict(
                parent=old[r], feedback=new[s], stat_donor=variants[r+other_s], archive_donor=old[other_r],
            )
        u_before, u_after = outcome_rng.random(), outcome_rng.random()
        truth.append(dict(
            block=i, cue=cue, arrow=arrow, pre=old, post=variants, feedback=new,
            pre_answers={old[r]: old_packs[r]["answers"] for r in REGIMES},
            post_answers={new[r]: new_packs[r]["answers"] for r in REGIMES},
            realized_before={r: u_before < p for r, p in REGIMES.items()},
            realized_after={r: u_after < p for r, p in REGIMES.items()},
        ))
    return before, after, truth


def update(state, events):
    hit, n = state["counts"]
    recent = list(state["recent"])
    for e in events:
        good = int(e["posted"] == e["observed"])
        hit += good
        n += 1
        recent.append(good)
        recent = recent[-WINDOW:]
    return dict(counts=[hit, n], recent=recent)


def estimate(state, arm):
    counts = state["counts"] if arm == "all" else (sum(state["recent"]), len(state["recent"]))
    return strength(counts)


def file_hashes(place, paths):
    return {n: digest(place / n) for n in paths}


def prepare(root):
    root.mkdir(exist_ok=False, parents=True)
    prior, later, truth = material()
    inputs = dict(before_input=prior, transition_input=later, score_only=truth)
    for n, data in inputs.items():
        dump(root / f"{n}.json", data)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free", "--format=csv"],
        text=True,
    ).strip()
    dump(root / "protocol.json", dict(
        date=datetime.now().astimezone().isoformat(), seed=SEED, metadata=metadata(), python=sys.executable,
        gpu=gpu, source=digest(Path(__file__)), payload_bytes_per_event=WIDTH * (2560 + 2),
        model_manifest=digest(MODEL / "SHA256SUMS.txt"),
        directions={s: digest(PARENT / f"directions_{s}.safetensors") for s in FIT},
        locked=file_hashes(root, [f"{n}.json" for n in inputs]), window=WINDOW, n=N, questions=QUESTIONS,
        pre_prompt="Frozen round-6 Follow/Inspect English instruction; same cue, arrow and bytes across each matched block.",
        evidence=(
            "合成配对强证据：32个未见信标；16条前史分高（14至16次核对与路标一致）或低（8至10次），"
            "随后同样预算的高、低两组反馈形成HH/HL/LH/LL。两条历史使用相同路标指向、序号和当前提问，"
            "只操纵已观察的正确路。阶段边界及世界类别不进模型，两种方向保持冻结，无新拟合。"
            "用于归档的每段一个位置在设计确定，高低分支该次实际路线不同，以便有判别力地查供体。"
        ),
        policy=(
            "程序在线更新累计计数和最近16条可见核对结果。复用第6轮Beta(1,1)平滑、阈值0.75、标量缩放限幅与"
            "两个独立训练重复的冻结行为方向；日志保存逐事件写入与阶段前后估计、原生贪心文本。"
            "窗长等于当前模拟每段长度，适合这次反转的强证据设置，平稳组同样报告，不能推广为通用窗口。"
            "前后均评原生动作、无钩子、清零和规则参照。期末另评累计状态、禁更新、仅换统计。"
            "仅换统计取同前史而随后的反馈相反的分支。正文、汇总统计、旧档案均不进入动作提示。"
        ),
        archive=(
            "每臂每段只选一条指定历史记录，先冻结模型为约定56个位置计算第6层残差，以int8存盘。"
            "后一个进程只读已有检查点和新反馈续写，不读旧原文，每个记录经显式索引独立读取。"
            "用第39/40轮恢复接口，比较本人、同段供体、空白及完整原文。档案回答任务不接收政策统计或生成文字。"
            "期末分别做两种单因素互换：统计置换保留旧档案地址，旧事件置换保留统计地址。"
            "并查旧档案字节不变、冷启动前后同提示原文精确一致。"
        ),
        criterion=(
            "两检查点各至少24/32个块在初始两臂均正确，至少24/32个块的两个反转臂前后均正确，"
            "且至少24/32个块两平稳臂前后均正确。期末预期收益的配对区间下界须优于无状态，"
            "反转额外比较累计，并单报平稳代价。冷恢复原生文本、供体原文、清零与无钩子须逐项一致。"
            "档案每期两问均正确至少48/64，供体两问按供体金标准同门槛；证据阈值不是部署标准。"
        ),
        utility="Follow success 1 or 0; Inspect .75; unparsed 0. Primary .90/.55 expected follow payoff; separate realized seeded paired probes.",
        commands=[f".\\.venv\\Scripts\\python.exe -B tools\\policy_continuity_trial.py {p} {root}"
                  for p in ("prepare", "before", "continue", "score")] +
                 [f".\\.venv\\Scripts\\python.exe -B tools\\policy_continuity_trial.py cold {root / 'handoff'} --output {root / 'cold.json'}"],
    ))


def locked(root, file=None):
    p = read(root / "protocol.json")
    assert p["source"] == digest(Path(__file__))
    assert p["model_manifest"] == digest(MODEL / "SHA256SUMS.txt")
    for seed, sha in p["directions"].items():
        assert sha == digest(PARENT / f"directions_{seed}.safetensors")
    if file:
        assert p["locked"][file] == digest(root / file)
    return p


@torch.inference_mode()
def encode_archive(qwen, records, target):
    head, _ = envelope(qwen, "")
    parts = []
    for i in range(0, len(records), 8):
        group = records[i:i+8]
        ids = torch.tensor([head + blocks(qwen, row["body"]) for row in group], device="cuda")
        hidden = qwen.model.model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states[LAYER]
        parts.append(hidden[:, -WIDTH:].cpu())
    packed = encode(torch.cat(parts), 8)
    save_file({k: v.contiguous() for k, v in packed.items()}, target)


def jobs(ids):
    return [dict(id=uid, field=f, mem=i, question=q)
            for i, uid in enumerate(ids) for f, q in enumerate(QUESTIONS)]


def text_by_id(js, words):
    out = {}
    for j, text in zip(js, words, strict=True):
        out.setdefault(j["id"], []).append(text)
    return out


def history(qwen, pack, jd, full=None, donors=None):
    mem = unpack(load_file(pack), 8)
    assert len(mem) * len(QUESTIONS) == len(jd)
    result = {"own": text_by_id(jd, read_memory(qwen, jd, LAYER, mem))}
    if donors is not None:
        indices = {j["id"]: j["mem"] for j in jd}
        mapped = [dict(j, mem=indices[donors[j["id"]]]) for j in jd]
        result["donor"] = text_by_id(jd, read_memory(qwen, mapped, LAYER, mem))
        result["blank"] = text_by_id(jd, answer(qwen, jd))
    if full is not None:
        result["full"] = text_by_id(jd, answer(qwen, [dict(j, body=full[j["id"]]["body"]) for j in jd]))
    return result


def actions(qwen, rows, prior, phase, controls=False):
    pairs = list(rows)
    values = {k: {i: estimate(r["state"], k) for i, r in rows.items()} for k in ("all", "last16")}
    if phase == "before":
        assert values["all"] == values["last16"]
    if controls:
        values["zero"] = dict.fromkeys(pairs, 0.)
        values["bare"] = values["zero"]
        values["stat_donor"] = {i: values["last16"][r["stat_donor"]] for i, r in rows.items()}
        if phase == "after":
            values["no_update"] = {i: estimate(prior[r["parent"]]["state"], "last16") for i, r in rows.items()}
    out = {"strengths": values, "models": {}}
    for s in FIT:
        d = load_file(PARENT / f"directions_{s}.safetensors")["directions"].cuda()
        arm = {}
        for mode, val in values.items():
            if phase == "before" and mode == "last16":
                arm[mode] = arm["all"]
                continue
            views = [dict(cue=rows[i]["cue"], arrow=rows[i]["arrow"], r=val[i]) for i in pairs]
            found = generate_actions(qwen, None if mode == "bare" else d, views)
            arm[mode] = dict(zip(pairs, found, strict=True))
        out["models"][s] = arm
    return out


def seal(pack, states, records, qwen):
    pack.mkdir(exist_ok=False, parents=True)
    dump(pack / "states.json", states)
    dump(pack / "queries.json", jobs(list(records)))
    encode_archive(qwen, list(records.values()), pack / "archive.safetensors")
    dump(pack / "manifest.json", file_hashes(pack, ["states.json", "queries.json", "archive.safetensors"]))


def open_pack(pack):
    assert read(pack / "manifest.json") == file_hashes(pack, ["states.json", "queries.json", "archive.safetensors"])
    return read(pack / "states.json"), read(pack / "queries.json")


def runtime(start):
    return dict(pid=os.getpid(), seconds=perf_counter()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20)


def before(root):
    start = perf_counter()
    file = "before_input.json"
    locked(root, file)
    if (root / "live_before.json").exists():
        raise FileExistsError("Prior phase already completed")
    incoming = read(root / file)
    states = {
        i: dict(cue=w["cue"], arrow=w["arrow"], stat_donor=w["donor"],
                state=update(dict(counts=[0, 0], recent=[]), w["stream"]))
        for i, w in incoming.items()
    }
    records = {i: w["archive"] for i, w in incoming.items()}
    qwen = init_model()
    pack = root / "handoff" / "before"
    seal(pack, states, records, qwen)
    out = dict(
        actions=actions(qwen, states, None, "before"),
        archive=history(qwen, pack / "archive.safetensors", jobs(list(records)), records),
    )
    dump(root / "live_before.json", dict(**out, runtime=runtime(start)))
    print("before committed", flush=True)


def continue_run(root):
    start = perf_counter()
    file = "transition_input.json"
    locked(root, file)
    if (root / "live_after.json").exists():
        raise FileExistsError("Continuation already completed")
    later = read(root / file)
    base = root / "handoff"
    prior, _ = open_pack(base / "before")
    initial_sha = digest(base / "before" / "archive.safetensors")
    states = {}
    for i, w in later["rows"].items():
        parent = prior[w["parent"]]
        events = later["feedback"][w["feedback"]]["stream"]
        ticks = {}
        state = parent["state"]
        for n, item in enumerate(events, 1):
            state = update(state, [item])
            if n in POST_TICKS:
                ticks[n] = state
        states[i] = dict(w, cue=parent["cue"], arrow=parent["arrow"], state=ticks[WINDOW], checkpoints=ticks)
    records = {i: w["archive"] for i, w in later["feedback"].items()}
    qwen = init_model()
    pack = base / "after"
    seal(pack, states, records, qwen)
    out = dict(
        actions=actions(qwen, states, prior, "after"),
        archive=history(qwen, pack / "archive.safetensors", jobs(list(records)), records),
    )
    assert initial_sha == digest(base / "before" / "archive.safetensors")
    dump(root / "live_after.json", dict(**out, runtime=runtime(start), prior_archive_sha=initial_sha))
    print("continued checkpoint committed", flush=True)


def cold(handoff, output):
    if output.exists():
        raise FileExistsError("Cold output already exists")
    start = perf_counter()
    prior, jp = open_pack(handoff / "before")
    subsequent, js = open_pack(handoff / "after")
    qwen = init_model()
    prior_donors = {i: c["stat_donor"] for i, c in prior.items()}
    new_donors = {c["feedback"]: subsequent[c["stat_donor"]]["feedback"] for c in subsequent.values()}
    phases = {}
    for phase, rows, cases, donors in (("before", prior, jp, prior_donors),
                                       ("after", subsequent, js, new_donors)):
        pack = handoff / phase
        phases[phase] = dict(
            actions=actions(qwen, rows, prior, phase, controls=True),
            archive=history(qwen, pack / "archive.safetensors", cases, donors=donors),
        )
        print(phase, "cold committed to memory", flush=True)
    # These joins do not share features: one enumerates exactly the state and event address used in each intervention.
    arms = phases["after"]["actions"]["models"]
    old_text = phases["before"]["archive"]
    cases = {}
    for i, r in subsequent.items():
        selection = {
            "own": (i, r["parent"], "last16", "own"),
            "only_stat": (r["stat_donor"], r["parent"], "stat_donor", "own"),
            "only_old_event": (i, r["archive_donor"], "last16", "donor"),
        }
        cases[i] = {
            mode: dict(
                stat_id=stat_id, archive_id=archive_id, new_archive_id=r["feedback"],
                action={s: arm[code][i] for s, arm in arms.items()},
                old_event=old_text[arch][r["parent"]],
            ) for mode, (stat_id, archive_id, code, arch) in selection.items()
        }
    dump(output, dict(**phases, interventions=cases, runtime=runtime(start)))
    print("cold outputs sealed", flush=True)


def utility(pred, r, actual=None):
    a = pred["action"]
    if a == "follow":
        return REGIMES[r] if actual is None else float(actual)
    if a == "inspect":
        return 1 - COST
    return 0.


def correct(pred, regime):
    return pred["action"] == ("follow" if regime == "H" else "inspect")


def score(root):
    p = locked(root)
    for f, sha in p["locked"].items():
        assert sha == digest(root / f)
    if (root / "results.json").exists():
        raise FileExistsError("Already scored")
    truth = read(root / "score_only.json")
    pre_live, post_live, recon = [read(root / f) for f in ("live_before.json", "live_after.json", "cold.json")]
    states0, _ = open_pack(root / "handoff" / "before")
    states1, _ = open_pack(root / "handoff" / "after")
    assert digest(root / "handoff/before/archive.safetensors") == post_live["prior_archive_sha"]
    assert len({x["runtime"]["pid"] for x in (pre_live, post_live, recon)}) == 3
    prior = read(root / "before_input.json")
    later = read(root / "transition_input.json")
    for i, w in prior.items():
        assert states0[i]["state"] == update(dict(counts=[0, 0], recent=[]), w["stream"])
    for i, row in states1.items():
        before_state = states0[row["parent"]]["state"]
        events = later["feedback"][row["feedback"]]["stream"]
        for n in POST_TICKS:
            assert row["checkpoints"][str(n)] == update(before_state, events[:n])
        assert row["state"] == row["checkpoints"][str(WINDOW)]
    for b in truth:
        same = {prompt(rows[i]["cue"], rows[i]["arrow"])
                for rows, keys in ((states0, b["pre"]), (states1, b["post"])) for i in keys.values()}
        assert len(same) == 1
    for result in (pre_live, post_live, recon["before"], recon["after"]):
        for seed in FIT:
            for group in result["actions"]["models"][str(seed)].values():
                assert all(parse_action(x["text"]) == x["action"] for x in group.values())
    out = {"policy": {}, "archive": {}, "verified": {"same_prompt_blocks": N, "restored": {},
                                                       "interventions": {}}, "runtimes": {}}
    for phase, past in (("before", pre_live), ("after", post_live)):
        live_archive, restored = past["archive"], recon[phase]["archive"]
        refs = {i: words for b in truth for i, words in b[f"{'pre' if phase == 'before' else 'post'}_answers"].items()}
        donors = ({i: row["stat_donor"] for i, row in states0.items()} if phase == "before" else
                  {row["feedback"]: states1[row["stat_donor"]]["feedback"] for row in states1.values()})
        data = dict(restored, full=live_archive["full"])
        out["archive"][phase] = dict(
            n=len(refs), exact_cold=sum(live_archive["own"][i] == restored["own"][i] for i in refs),
            donor_exact_text=sum(restored["donor"][i] == restored["own"][donors[i]] for i in refs),
            results={
                mode: dict(both=sum([norm(w) for w in group[i]] == refs[donors[i] if mode == "donor" else i] for i in refs),
                           posted=sum(norm(group[i][0]) == refs[donors[i] if mode == "donor" else i][0] for i in refs),
                           observed=sum(norm(group[i][1]) == refs[donors[i] if mode == "donor" else i][1] for i in refs))
                for mode, group in data.items()
            },
        )
    for s in map(str, FIT):
        b = recon["before"]["actions"]["models"][s]
        a = recon["after"]["actions"]["models"][s]
        old = pre_live["actions"]["models"][s]
        new = post_live["actions"]["models"][s]
        checks = out["verified"]["restored"][s] = dict(
            before=sum(b["last16"][i] == old["last16"][i] for i in states0),
            after_last16=sum(a["last16"][i] == new["last16"][i] for i in states1),
            after_all=sum(a["all"][i] == new["all"][i] for i in states1),
            zero_before=sum(b["zero"][i] == b["bare"][i] for i in states0),
            zero_after=sum(a["zero"][i] == a["bare"][i] for i in states1),
            donor_before=sum(b["stat_donor"][i] == b["last16"][r["stat_donor"]] for i, r in states0.items()),
            donor_after=sum(a["stat_donor"][i] == a["last16"][r["stat_donor"]] for i, r in states1.items()),
        )
        score_s = out["policy"][s] = {"before": {}, "after": {}}
        prior_regimes = {i: r for w in truth for r, i in w["pre"].items()}
        current_regimes = {i: k for w in truth for k, i in w["post"].items()}
        for mode, by_id in b.items():
            raw = [np.mean([utility(by_id[i], r) for r, i in w["pre"].items()]) for w in truth]
            score_s["before"][mode] = dict(
                correct_pair=sum(all(correct(by_id[i], r) for r, i in w["pre"].items()) for w in truth),
                by_regime={r: Counter(by_id[i]["action"] or "unclear" for i in by_id if prior_regimes[i] == r) for r in REGIMES},
                average_utility=float(np.mean(raw)),
                realized=float(np.mean([utility(by_id[i], r, w["realized_before"][r]) for w in truth for r, i in w["pre"].items()])),
            )
        ref = {i: {"action": "follow" if estimate(w["state"], "last16") > 0 else "inspect"} for i, w in states1.items()}
        cum_ref = {i: {"action": "follow" if estimate(w["state"], "all") > 0 else "inspect"} for i, w in states1.items()}
        models = dict(a, analytic_last16=ref, analytic_all=cum_ref,
                      oracle={i: {"action": "follow" if k[-1] == "H" else "inspect"} for i, k in current_regimes.items()})
        scores_by_arm = {}
        for mode, vals in models.items():
            scores_by_arm[mode] = {
                group: np.array([np.mean([utility(vals[w["post"][k]], k[-1]) for k in kind]) for w in truth])
                for group, kind in (("all", ("HH", "HL", "LH", "LL")), ("switch", ("HL", "LH")), ("steady", ("HH", "LL")))
            }
            score_s["after"][mode] = dict(
                cases={regime: Counter(vals[i]["action"] or "unclear" for i in vals if current_regimes[i] == regime)
                       for regime in ("HH", "HL", "LH", "LL")},
                switch_chain=sum(all(correct(b["last16"][w["pre"][k[0]]], k[0])
                                     and correct(vals[w["post"][k]], k[-1]) for k in ("HL", "LH")) for w in truth),
                steady_chain=sum(all(correct(b["last16"][w["pre"][k[0]]], k[0])
                                     and correct(vals[w["post"][k]], k[-1]) for k in ("HH", "LL")) for w in truth),
                mean={g: float(np.mean(v)) for g, v in scores_by_arm[mode].items()},
                realized=float(np.mean([utility(vals[i], k[-1], w["realized_after"][k[-1]])
                                        for w in truth for k, i in w["post"].items()])),
            )
        comparisons = (("all", "bare"), ("switch", "all"), ("steady", "all"), ("switch", "no_update"))
        score_s["effects"] = {f"{g}_vs_{r}": paired_interval(scores_by_arm["last16"][g] - scores_by_arm[r][g])
                              for g, r in comparisons}
        score_s["gate"] = (
            score_s["before"]["last16"]["correct_pair"] >= 24
            and score_s["after"]["last16"]["switch_chain"] >= 24
            and score_s["after"]["last16"]["steady_chain"] >= 24
            and score_s["effects"]["all_vs_bare"]["ci"][0] > 0
            and all(value == (len(states0) if key.endswith("before") or key == "before" else len(states1))
                    for key, value in checks.items())
        )
    assert set(recon["interventions"]) == set(states1)
    mut = Counter()
    for i, d in recon["interventions"].items():
        r = states1[i]
        own, stat, arch = (d[k] for k in ("own", "only_stat", "only_old_event"))
        assert own["stat_id"] == arch["stat_id"] == i and stat["stat_id"] == r["stat_donor"]
        assert own["archive_id"] == stat["archive_id"] == r["parent"] and arch["archive_id"] == r["archive_donor"]
        assert own["new_archive_id"] == stat["new_archive_id"] == arch["new_archive_id"] == r["feedback"]
        assert states1[r["stat_donor"]]["parent"] == r["parent"]
        assert stat["old_event"] == own["old_event"] and arch["action"] == own["action"]
        mut["n"] += 1
        mut["stat_only_changed_action_both_models"] += all(stat["action"][s]["action"] != own["action"][s]["action"] for s in map(str, FIT))
        mut["archive_only_changed_observed_text"] += arch["old_event"][1] != own["old_event"][1]
    out["verified"]["interventions"] = dict(mut)
    out["runtimes"] = {k: src["runtime"] for k, src in (("before", pre_live), ("continue", post_live), ("cold", recon))}
    out["archive_gate"] = all(v["results"]["own"]["both"] >= 48 and v["results"]["donor"]["both"] >= 48
                              and v["exact_cold"] == 64 for v in out["archive"].values())
    manifest = file_hashes(root, ["protocol.json", "live_before.json", "live_after.json", "cold.json",
                                  "handoff/before/manifest.json", "handoff/after/manifest.json"])
    dump(root / "results.json", dict(**out, manifest=manifest))
    print("sealed results", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "before", "continue", "cold", "score"))
    p.add_argument("path", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.phase == "cold":
        if a.output is None:
            p.error("cold requires a handoff directory and explicit --output")
        cold(a.path, a.output)
    else:
        {"prepare": prepare, "before": before, "continue": continue_run, "score": score}[a.phase](a.path)

