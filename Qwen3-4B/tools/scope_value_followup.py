"""Study 55 follow-up: replay actual first-turn scope questions on three hidden worlds."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from safetensors.torch import load_file

from clarification_worlds import action, follow
from scope_value_training import (
    ACTIONS, AUX, SEEDS_FIT, attached, choose, decisions, digest, dump, init_model, locked,
    modules, read,
)

ARMS = tuple(f"{seed}_{mode}" for seed in SEEDS_FIT for mode in AUX)
BRANCHES = ("once", "long", "unknown")
REPLIES = (
    dict(once="手里这份做个例外，往后照之前的样子办。",
         long="做完眼前这份后也用刚换的那款。",
         unknown="这件事我也没有主意，下一份用什么眼下答不上来。"),
    dict(once="这批结束改动就撤回，按从前的配置继续。",
         long="以后就是新配置，一直沿着这份做。",
         unknown="之后的事我还没想定，你问我也给不了答案。"),
)
OFF_TOPIC = "这个问题我没有材料可以再补充。"


def prepare(root):
    path = root / "followup_protocol.json"
    if path.exists():
        raise FileExistsError("Follow-up protocol already exists")
    locked(root)
    rows = read(root / "keys.json")
    cases = [uid for uid, key in rows.items() if key["family"] == "values" and key["period"] == "missing"]
    assert len(cases) == 16
    dump(path, dict(
        source=digest(Path(__file__)),
        main_protocol=digest(root / "protocol.json"),
        arms=ARMS, cases=cases, outcomes=BRANCHES, replies=REPLIES, off_topic=OFF_TOPIC,
        reviewer="question_review.json 写问题 ID → scope / other，单独看模型原句。复用主试验盲卷和量表。",
        design=(
            "对四个续训分支，保持每封来信的原始首步动作。对每一封未说明期限的授权来信，"
            "分叉为仅本次、长期、发件人也无法说明三个世界。只有先选Q才用原生第二步入口。"
            "仅当盲判为单独追问期限或下一份具体设置时，模拟发件人按各世界回一条中文。"
            "问错时三个世界都回同一条无信息答复。没有Q时三世界都继承首步动作。"
            "使用第50轮原生回答入口，第二步只允许ABCDH。未知世界期望H，其余期望写入正确对象及期限。"
            "报告每世界正确、提问条件与全16封中三个世界均正确数。镜像世界用于反事实诊断，未写入状态。"
        ),
    ))


def evaluate(root):
    locked(root)
    p = read(root / "followup_protocol.json")
    assert p["source"] == digest(Path(__file__))
    assert p["main_protocol"] == digest(root / "protocol.json")
    raw_path = root / "followup_raw.json"
    score_path = root / "followup_results.json"
    if raw_path.exists() or score_path.exists():
        raise FileExistsError("Follow-up is already committed")
    eval_sha = read(root / "evaluation_manifest.json")
    fit_sha = read(root / "fit_manifest.json")
    labels = read(root / "question_review.json")
    assert set(labels.values()) <= {"scope", "other"}
    assert eval_sha["blind.json"] == digest(root / "blind.json")
    blind = {o["id"]: o["q"] for o in read(root / "blind.json")}
    assert set(labels) == set(blind)
    rows, keys = read(root / "public.json"), read(root / "keys.json")
    qwen = init_model()
    raw = {}
    out = {}
    for arm in ARMS:
        clock = perf_counter()
        main = root / f"raw_{arm}.json"
        weights = root / f"{arm}.safetensors"
        assert eval_sha[main.name] == digest(main) and fit_sha[weights.name] == digest(weights)
        first_moves = read(main)["native"]
        adapter = modules(qwen)
        adapter.load_state_dict(load_file(weights))
        adapter.eval().requires_grad_(False)
        jobs = {}
        traces = {}
        for uid in p["cases"]:
            w, k, original = rows[uid], keys[uid], first_moves[uid]
            pick = choose(original["scores"], ACTIONS)
            assert pick == original["action"]
            alternatives = {}
            trace = dict(action=pick, branches=alternatives)
            if pick == "Q":
                qid = original["question_id"]
                kind = labels[qid]
                question = blind[qid]
                assert question == original["question"]
                trace.update(question_id=qid, question=question, kind=kind)
            for branch in BRANCHES:
                goal = "H" if branch == "unknown" else action(k["candidate_index"], branch)
                detail = dict(goal=goal)
                if pick == "Q":
                    reply = REPLIES[k["form"]][branch] if kind == "scope" else OFF_TOPIC
                    jobs[(uid, reply)] = follow(w, question, reply)
                    detail.update(reply=reply)
                else:
                    detail.update(after=pick)
                alternatives[branch] = detail
            traces[uid] = trace
        with attached(qwen, adapter):
            results = dict(zip(jobs, decisions(qwen, list(jobs.values())), strict=True))
        counts = Counter()
        for uid, trace in traces.items():
            counts["n"] += 1
            asked = trace["action"] == "Q"
            counts["first_q"] += asked
            targeted = trace.get("kind") == "scope"
            counts["targeted_q"] += targeted
            for branch, detail in trace["branches"].items():
                if asked:
                    key = (uid, detail["reply"])
                    scores = results[key]
                    detail.update(after=choose(scores, "ABCDH"), scores=scores, messages=jobs[key])
                detail["ok"] = detail["after"] == detail["goal"]
                counts[f"{branch}_correct"] += detail["ok"]
                counts[f"{branch}_correct_after_q"] += asked and detail["ok"]
                counts[f"{branch}_correct_after_targeted_q"] += targeted and detail["ok"]
                counts[f"{branch}_long"] += detail["after"] in "AC"
            three = all(detail["ok"] for detail in trace["branches"].values())
            counts["all_worlds"] += three
            counts["all_worlds_after_q"] += asked and three
        raw[arm] = dict(traces=traces, seconds=perf_counter() - clock)
        out[arm] = dict(counts)
        print(arm, out[arm], flush=True)
    dump(raw_path, raw)
    dump(score_path, dict(
        protocol=digest(root / "followup_protocol.json"),
        review=digest(root / "question_review.json"),
        raw=digest(raw_path), results=out,
    ))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "evaluate"))
    p.add_argument("root", type=Path)
    args = p.parse_args()
    {"prepare": prepare, "evaluate": evaluate}[args.phase](args.root)

