"""1.7B-12: Open-domain extractive QA joint training for MemKV (waking Layer-15 fine-grained binding).

Five physically isolated phases (distinct OS PIDs):
  1. prepare   : Load & clean 4 public Simplified Chinese extractive QA corpora (CMRC2018, DRCD-Simplified,
                 DuReader-robust, SQuAD-zh), deduplicate eval vs ALL train contexts (0 overlap), seal 256
                 unique-passage held-out MRC items (both short-window 1-2 sents & full-passage), seal OPEN_ALL_5
                 (328 unseen open QA) + suite_a_anchor (120) verbatim from 1.7B-09b, and seal 64 held-out open
                 articles verbatim from 1.7B-11.
  2. train     : Initialize MemKV from audited 1.7B-11 Stage-1 open-prose checkpoint (adapter_stage1.safetensors)
                 and run joint training: 70% balanced real Chinese extractive QA (50% turn-by-turn sentence
                 streaming / 50% whole passage; 40% short / 35% medium / 25% full window) + 20% narrow 02b
                 6-topic streaming behavior + 10% 1.7B-11 open-prose continuation replay. Supports atomic
                 checkpoints, --resume, and SIGTERM clean save.
  3. cold-write: Write FP32/BF16 states for baseline_02b, stage1_pt_11, and open_qa_12 across held-out MRC
                 (short + full), sealed OPEN_ALL_5 + suite_a_anchor, and 64 held-out open articles; emit hot_ref.
  4. cold-read : Independent blind process with sys.addaudithook hard-blocking private/. Runs blind greedy QA
                 generation (ce=null) on MRC-short, MRC-full, OPEN_ALL_5, suite_a_anchor and NLL on held-out
                 articles across Correct FP32, Correct BF16, Donor FP32, and Zero conditions.
  5. score     : Joins sealed blind predictions with private truths, computes EM, Chinese char-F1, Zero-Wrong
                 pure episodic recovery, teacher-forced gold CE, and 10,000-draw paired Bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import sys
from time import perf_counter

sys.dont_write_bytecode = True
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import memkv_repro as R
import memkv_stream_behavior_02b as B
import memkv_open_pretrain_11 as P11

ROOT = R.ROOT
QA_CACHE = ROOT / ".cache" / "open_qa"
CMRC_TRAIN = QA_CACHE / "hfl__cmrc2018" / "data" / "train-00000-of-00001.parquet"
CMRC_DEV = QA_CACHE / "hfl__cmrc2018" / "data" / "validation-00000-of-00001.parquet"
DRCD_TRAIN = QA_CACHE / "ihainan__DRCD-Simplified-Chinese" / "DRCD_train_simplified_chinese.json"
DRCD_DEV = QA_CACHE / "ihainan__DRCD-Simplified-Chinese" / "DRCD_dev_simplified_chinese.json"
DUR_TRAIN = QA_CACHE / "dirtycomputer__dureader_robust-data" / "train.json"
SQUAD_TRAIN = QA_CACHE / "lijingxin__squad_zh_1" / "train-v1.1-zh.json"
SQUAD_DEV = QA_CACHE / "lijingxin__squad_zh_1" / "dev-v1.1-zh.json"

STAGE1_11_DIR = ROOT / "runs" / "1.7B-11-pilot"
STAGE1_11_ADAPTER = STAGE1_11_DIR / "cold_input" / "adapter_stage1.safetensors"
STAGE1_11_ADAPTER_SHA256 = "2d6367e6d7343db75cea96640130900b81c310e24b863af76de119ea991354ce"
STAGE1_11_TRAIN_DOCS = STAGE1_11_DIR / "private" / "train_open_docs.jsonl"
STAGE1_11_STOP_IDS = STAGE1_11_DIR / "private" / "stop_token_ids.json"
STAGE1_11_ART_WRITE = STAGE1_11_DIR / "private" / "article_eval_write.json"
STAGE1_11_ART_SPEC = STAGE1_11_DIR / "cold_input" / "article_eval_spec.json"

ADAPTER_KEYS = ("baseline_02b", "stage1_pt_11", "open_qa_12")
CONDITIONS = ("memory_correct_fp32", "memory_correct_bf16", "memory_donor_fp32", "memory_zero")
MRC_MODES = ("mrc_short", "mrc_full")

QUESTION_SUFFIXES = (
    "",
    "\n只输出答案，严禁解释：",
    "\n只写核心答案。",
    "\n请直接输出最终答案本身。",
    "\n仅答最简结果。",
)

DEFAULTS = dict(
    steps=2600,
    batch_size=16,
    micro_batch_size=8,
    eval_every=400,
    ckpt_every=650,
    eval_batch_size=16,
    art_eval_batch_size=8,
    mrc_eval_cmrc=96,
    mrc_eval_drcd=96,
    mrc_eval_squad=64,
    mrc_dev_n=32,
    art_eval_n=64,
    suite_a_pairs_per_shape=6,
    lr=6e-4,
    warmup=100,
    max_write_tokens=288,
    max_new_tokens=16,
    qa_max_new_tokens=12,
    mem_dim=128,
    chunk_size=16,
    slot_bias=-3.5,
    seed=1712,
    device="cuda",
)

FIXED = dict(
    dtype="bfloat16",
    layers="auto",
    n_states=1,
    slots_per_state=1,
    routing="single",
    read_mode="query",
    memory="delta",
    write_source="attn_input",
    route_temperature=0.1,
    decay_bias=4.0,
    beta_bias=0.0,
    weight_decay=0.01,
    grad_clip=1.0,
    p_open_qa=0.70,
    p_narrow_02b=0.20,
    p_open_prose=0.10,
    source_weights=dict(cmrc=0.25, drcd=0.30, dureader=0.30, squad_zh=0.15),
    write_len=192,
    read_len=192,
    stream_chunk_len=192,
    retro_cue_len=24,
    retro_tgt_len=24,
    eval_retro_tgt_len=16,
    reoccur_weight=6.0,
    boundary_len=16,
    boundary_weight=2.0,
    p_forward_2chunk=0.50,
    p_retro_2chunk=0.35,
    p_stream_3chunk=0.15,
    bootstrap_draws=10000,
    bootstrap_seed=171209,
    tiny=False,
)


def clean_ans(s: str) -> str:
    return s.strip().strip("。，、；：！？\"'「」『』()（） \t\r\n").strip()


def norm_char_text(s: str) -> str:
    s = B.normalize(s).lower()
    return re.sub(r"[\s，。、；：！？\"'「」『』（）()【】\[\]《》<>·,.!?;:\-—_]+", "", s)


def char_f1(pred: str, gold: str) -> float:
    p = norm_char_text(pred)
    g = norm_char_text(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    if p == g:
        return 1.0
    cp, cg = Counter(p), Counter(g)
    common = sum((cp & cg).values())
    if common == 0:
        return 0.0
    prec = common / len(p)
    rec = common / len(g)
    return 2.0 * prec * rec / (prec + rec)


def mrc_em(pred: str, golds: list[str]) -> int:
    pn = norm_char_text(pred)
    return int(any(pn == norm_char_text(g) for g in golds))


def mrc_best_f1(pred: str, golds: list[str]) -> float:
    return max(char_f1(pred, g) for g in golds)


def split_sentences(context: str) -> list[tuple[int, int, str]]:
    """Split context into non-empty (start, end, sentence) tuples preserving exact char offsets."""
    sents = []
    pos = 0
    for m in re.finditer(r"[^。！？；\n]+[。！？；\n]*", context):
        seg = m.group(0)
        st, ed = m.start(), m.end()
        if seg.strip():
            sents.append((st, ed, seg.strip()))
        pos = ed
    if not sents and context.strip():
        sents.append((0, len(context), context.strip()))
    return sents


def extract_window_sentences(context: str, answer: str, answer_start: int, n_sents: int, rng: random.Random) -> list[str]:
    """Return a contiguous list of <= n_sents sentences containing the answer."""
    sents = split_sentences(context)
    if not sents:
        return [context.strip()]
    # Locate target sentence containing answer_start (fallback: substring match)
    tgt_idx = None
    if 0 <= answer_start < len(context):
        for i, (st, ed, _) in enumerate(sents):
            if st <= answer_start < ed:
                tgt_idx = i
                break
    if tgt_idx is None:
        for i, (_, _, seg) in enumerate(sents):
            if answer in seg:
                tgt_idx = i
                break
    if tgt_idx is None:
        tgt_idx = 0
    if len(sents) <= n_sents:
        return [seg for _, _, seg in sents]
    lo_min = max(0, tgt_idx - n_sents + 1)
    lo_max = min(tgt_idx, len(sents) - n_sents)
    lo = rng.randint(lo_min, lo_max) if lo_max > lo_min else lo_min
    return [seg for _, _, seg in sents[lo : lo + n_sents]]


def _load_cmrc_rows(path: Path, source: str) -> list[dict]:
    import pyarrow.parquet as pq

    tbl = pq.read_table(path)
    out = []
    for qid, ctx, q, ans in zip(
        tbl["id"].to_pylist(),
        tbl["context"].to_pylist(),
        tbl["question"].to_pylist(),
        tbl["answers"].to_pylist(),
        strict=True,
    ):
        texts = ans["text"] if isinstance(ans, dict) else []
        starts = ans["answer_start"] if isinstance(ans, dict) else []
        cleaned = [clean_ans(t) for t in texts if clean_ans(t)]
        if not cleaned:
            continue
        a0 = cleaned[0]
        if not (1 <= len(a0) <= 18) or not ctx or not q:
            continue
        ctx_s = ctx.strip()
        if a0 not in ctx_s or len(ctx_s) < 20:
            continue
        st = int(starts[0]) if starts else ctx_s.find(a0)
        out.append(
            dict(
                raw_id=str(qid),
                source=source,
                context=ctx_s,
                question=q.strip(),
                answer=a0,
                all_answers=list(dict.fromkeys(cleaned)),
                answer_start=st,
            )
        )
    return out


def _load_squad_rows(path: Path, source: str) -> list[dict]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for art in obj["data"]:
        for par in art["paragraphs"]:
            ctx_s = par["context"].strip()
            if len(ctx_s) < 20:
                continue
            for qa in par["qas"]:
                ans_list = qa.get("answers") or []
                cleaned = [clean_ans(a["text"]) for a in ans_list if clean_ans(a.get("text", ""))]
                if not cleaned:
                    continue
                a0 = cleaned[0]
                if not (1 <= len(a0) <= 18) or a0 not in ctx_s or not qa.get("question"):
                    continue
                st = int(ans_list[0].get("answer_start", -1))
                out.append(
                    dict(
                        raw_id=str(qa.get("id", len(out))),
                        source=source,
                        context=ctx_s,
                        question=qa["question"].strip(),
                        answer=a0,
                        all_answers=list(dict.fromkeys(cleaned)),
                        answer_start=st if st >= 0 else ctx_s.find(a0),
                    )
                )
    return out


def _ctx_key(ctx: str) -> str:
    return re.sub(r"\s+", "", ctx)[:64]


def prepare(root: Path, args) -> None:
    R.libraries()
    c = {k: getattr(args, k) for k in DEFAULTS} | FIXED
    if c["batch_size"] % c["micro_batch_size"] != 0:
        raise ValueError("batch_size must be divisible by micro_batch_size")

    # Verify all pinned upstream / model / 02b / 09b / 11-stage1 artifacts
    source = R.read(R.UPSTREAM.parent / "UPSTREAM_SOURCE.json")
    upstream = {
        e["file"]: e["sha256"] for e in source["files"] if e["file"] in ("memkv.py", "train.py", "data.py")
    }
    if source["commit"] != R.COMMIT or len(upstream) != 3:
        raise ValueError("Unexpected upstream source")
    R.verify(R.UPSTREAM, upstream)

    model_manifest = R.model_manifest(R.MODEL)
    model_cfg = R.read(R.MODEL / "config.json")
    geometry = [
        model_cfg[k]
        for k in ("num_hidden_layers", "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim")
    ]
    if model_cfg["model_type"] != "qwen3" or geometry != [28, 2048, 16, 8, 128]:
        raise ValueError(f"Unexpected model geometry: {geometry}")

    ep_sha = R.digest(P11.SEALED_09B_EPISODES)
    if ep_sha != P11.SEALED_09B_EPISODES_SHA256:
        raise ValueError(f"Sealed 09b episodes SHA mismatch: {ep_sha}")
    base02b_sha = R.digest(P11.BASELINE_02B_ADAPTER)
    if base02b_sha != P11.BASELINE_02B_SHA256:
        raise ValueError(f"Baseline 02b SHA mismatch: {base02b_sha}")
    s1_11_sha = R.digest(STAGE1_11_ADAPTER)
    if s1_11_sha != STAGE1_11_ADAPTER_SHA256:
        raise ValueError(f"1.7B-11 Stage-1 adapter SHA mismatch: {s1_11_sha}")

    for pth in (
        CMRC_TRAIN,
        CMRC_DEV,
        DRCD_TRAIN,
        DRCD_DEV,
        DUR_TRAIN,
        SQUAD_TRAIN,
        SQUAD_DEV,
        STAGE1_11_TRAIN_DOCS,
        STAGE1_11_STOP_IDS,
        STAGE1_11_ART_WRITE,
        STAGE1_11_ART_SPEC,
    ):
        if not pth.exists():
            raise FileNotFoundError(f"Missing required cached input: {pth}")

    root.mkdir(parents=True, exist_ok=False)
    (root / "private").mkdir()
    (root / "cold_input").mkdir()
    (root / "checkpoints").mkdir()

    rng = random.Random(c["seed"])
    print("[prepare] Loading 4 public Chinese extractive QA corpora...", flush=True)
    tr_by_src = {
        "cmrc": _load_cmrc_rows(CMRC_TRAIN, "cmrc"),
        "drcd": _load_squad_rows(DRCD_TRAIN, "drcd"),
        "dureader": _load_squad_rows(DUR_TRAIN, "dureader"),
        "squad_zh": _load_squad_rows(SQUAD_TRAIN, "squad_zh"),
    }
    ev_by_src = {
        "cmrc": _load_cmrc_rows(CMRC_DEV, "cmrc"),
        "drcd": _load_squad_rows(DRCD_DEV, "drcd"),
        "squad_zh": _load_squad_rows(SQUAD_DEV, "squad_zh"),
    }

    # Build strict train context key set across ALL 4 train sources to guarantee zero train/eval context leak
    train_ctx_keys = {_ctx_key(r["context"]) for rows in tr_by_src.values() for r in rows}

    def pick_unique_eval(rows: list[dict], target_n: int, used_keys: set[str], rng_ev: random.Random) -> list[dict]:
        shuffled = list(rows)
        rng_ev.shuffle(shuffled)
        picked = []
        for r in shuffled:
            ck = _ctx_key(r["context"])
            if ck in train_ctx_keys or ck in used_keys:
                continue
            used_keys.add(ck)
            picked.append(r)
            if len(picked) >= target_n:
                break
        if len(picked) < target_n:
            raise RuntimeError(f"Not enough unique eval rows: got {len(picked)} < {target_n}")
        return picked

    used_eval_keys: set[str] = set()
    ev_cmrc = pick_unique_eval(ev_by_src["cmrc"], c["mrc_eval_cmrc"], used_eval_keys, rng)
    ev_drcd = pick_unique_eval(ev_by_src["drcd"], c["mrc_eval_drcd"], used_eval_keys, rng)
    ev_squad = pick_unique_eval(ev_by_src["squad_zh"], c["mrc_eval_squad"], used_eval_keys, rng)
    mrc_eval_raw = ev_cmrc + ev_drcd + ev_squad
    rng.shuffle(mrc_eval_raw)

    # Disjoint inline dev set (strictly distinct contexts from both train & mrc_eval!)
    dev_n_each = c["mrc_dev_n"] // 2
    dev_cmrc = pick_unique_eval(ev_by_src["cmrc"], dev_n_each, used_eval_keys, rng)
    dev_drcd = pick_unique_eval(ev_by_src["drcd"], c["mrc_dev_n"] - len(dev_cmrc), used_eval_keys, rng)
    mrc_dev_raw = dev_cmrc + dev_drcd

    # Verify zero overlap
    ev_keys_check = {_ctx_key(r["context"]) for r in mrc_eval_raw + mrc_dev_raw}
    mrc_overlap = len(ev_keys_check & train_ctx_keys)
    if mrc_overlap != 0:
        raise RuntimeError(f"MRC train/eval overlap: {mrc_overlap}")

    # Build MRC eval write vs cold_input query vs private truth (both short 1-2 sents & full passage!)
    ev_win_rng = random.Random(c["seed"] + 404)
    mrc_write = []
    mrc_queries_cold = []
    mrc_truth = []
    for idx, r in enumerate(mrc_eval_raw):
        short_sents = extract_window_sentences(r["context"], r["answer"], r["answer_start"], 2, ev_win_rng)
        short_text = "".join(short_sents)
        full_sents = extract_window_sentences(r["context"], r["answer"], r["answer_start"], 12, ev_win_rng)
        full_text = "".join(full_sents)
        q_prompt = f"{r['question']}\n只输出答案，严禁解释："
        mrc_write.append(
            dict(
                mid=idx,
                source=r["source"],
                short_text=short_text,
                short_sents=short_sents,
                full_text=full_text,
            )
        )
        mrc_queries_cold.append(dict(mid=idx, source=r["source"], question=q_prompt))
        mrc_truth.append(
            dict(
                mid=idx,
                source=r["source"],
                gold=r["answer"],
                all_answers=r["all_answers"],
            )
        )

    mrc_dev = []
    for idx, r in enumerate(mrc_dev_raw):
        short_sents = extract_window_sentences(r["context"], r["answer"], r["answer_start"], 2, ev_win_rng)
        mrc_dev.append(
            dict(
                mid=idx,
                source=r["source"],
                short_text="".join(short_sents),
                full_text=r["context"],
                question=f"{r['question']}\n只输出答案，严禁解释：",
                gold=r["answer"],
                all_answers=r["all_answers"],
            )
        )

    # Extract sealed OPEN_ALL_5 + suite_a_anchor verbatim from 1.7B-09b episodes.json (exact same logic as 1.7B-11)
    raw_eps = R.read(P11.SEALED_09B_EPISODES)
    qa_streams, qa_queries_cold, qa_truth = [], [], []

    def add_bank(bank_name: str, eps_list: list[dict], out_label: str):
        by_pair = defaultdict(dict)
        for ep in eps_list:
            by_pair[ep["pair"]][ep["side"]] = ep
        for pair_id in sorted(by_pair.keys()):
            ep0, ep1 = by_pair[pair_id][0], by_pair[pair_id][1]
            keys = list(dict.fromkeys(q["key"] for q in ep0["questions"]))
            for slot_key in keys:
                sid0, sid1 = len(qa_streams), len(qa_streams) + 1
                for side_i, ep, sid, dsid in ((0, ep0, sid0, sid1), (1, ep1, sid1, sid0)):
                    turns = (
                        list(ep["turns"])
                        if (len(keys) == 1 and slot_key == "默认")
                        else [t for t, w in zip(ep["turns"], ep["writes"], strict=True) if w == slot_key]
                    )
                    qa_streams.append(
                        dict(sid=sid, donor_sid=dsid, bank=out_label, pair=pair_id, side=side_i, key=slot_key, turns=turns)
                    )
                qs0 = [q for q in ep0["questions"] if q["key"] == slot_key]
                qs1 = [q for q in ep1["questions"] if q["key"] == slot_key]
                for q0, q1 in zip(qs0, qs1, strict=True):
                    for side_i, qs_, qo_, sid, dsid in ((0, q0, q1, sid0, sid1), (1, q1, q0, sid1, sid0)):
                        qid = len(qa_queries_cold)
                        qa_queries_cold.append(
                            dict(
                                qid=qid,
                                sid=sid,
                                donor_sid=dsid,
                                bank=out_label,
                                pair=pair_id,
                                side=side_i,
                                key=slot_key,
                                shape=qs_.get("shape", "steady"),
                                question=qs_["question"],
                            )
                        )
                        qa_truth.append(
                            dict(
                                qid=qid,
                                sid=sid,
                                donor_sid=dsid,
                                bank=out_label,
                                pair=pair_id,
                                side=side_i,
                                key=slot_key,
                                shape=qs_.get("shape", "steady"),
                                gold=qs_["gold"],
                                donor_gold=qo_["gold"],
                            )
                        )

    for bname in P11.OPEN_QA_BANKS:
        add_bank(bname, [e for e in raw_eps if e["bank"] == bname], bname)

    suite_a_eps = [e for e in raw_eps if e["bank"] == "suite_a"]
    by_bucket = defaultdict(list)
    for e in suite_a_eps:
        q0 = e["questions"][0]
        by_bucket[("trust" if "采信" in q0["question"] else "habit", q0.get("shape", "steady"))].append(e)
    anchor_eps = []
    for bk in sorted(by_bucket.keys()):
        pids = sorted({e["pair"] for e in by_bucket[bk]})[: c["suite_a_pairs_per_shape"]]
        anchor_eps.extend([e for e in by_bucket[bk] if e["pair"] in set(pids)])
    add_bank("suite_a", anchor_eps, P11.ANCHOR_QA_BANK)

    # Zero-leakage check between sealed OPEN_ALL_5 questions/turns and all 4 public QA train pools
    sealed_qs = {q["question"].strip() for q in qa_queries_cold}
    sealed_turns = {t.strip() for s in qa_streams for t in s["turns"] if len(t.strip()) >= 12}
    qa_leak_hits = 0
    for rows in tr_by_src.values():
        for r in rows:
            if r["question"] in sealed_qs:
                qa_leak_hits += 1
            if r["context"] in sealed_turns:
                qa_leak_hits += 1
    if qa_leak_hits != 0:
        raise RuntimeError(f"Leakage between public QA train and sealed banks: {qa_leak_hits}")

    # Copy subset of 1.7B-11 held-out articles (first art_eval_n = 64: 32 wiki + 32 fw) for retention check
    art_w = R.read(STAGE1_11_ART_WRITE)[: c["art_eval_n"]]
    art_s = R.read(STAGE1_11_ART_SPEC)[: c["art_eval_n"]]
    # Strip stream3 to keep compact
    art_w = [dict(aid=x["aid"], source=x["source"], write2=x["write2"]) for x in art_w]
    art_s = [
        dict(
            aid=x["aid"],
            source=x["source"],
            read2=x["read2"],
            reoccur_mask2=x["reoccur_mask2"],
            reoccur_count2=x["reoccur_count2"],
            retro_cue=x["retro_cue"],
            retro_tgt=x["retro_tgt"],
        )
        for x in art_s
    ]

    # Save cleaned train QA pools compactly in private/train_open_qa.jsonl
    train_qa_path = root / "private" / "train_open_qa.jsonl"
    with train_qa_path.open("x", encoding="utf-8") as f:
        for src_name, rows in tr_by_src.items():
            for r in rows:
                f.write(
                    json.dumps(
                        dict(
                            source=src_name,
                            context=r["context"],
                            question=r["question"],
                            answer=r["answer"],
                            answer_start=r["answer_start"],
                        ),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )

    bank_counts = Counter(q["bank"] for q in qa_queries_cold)
    protocol = dict(
        experiment="1.7B-12",
        config=c,
        model_dir=str(R.MODEL),
        model_geometry=geometry,
        revision=R.REVISION,
        upstream_commit=R.COMMIT,
        upstream_files=upstream,
        upstream_source_sha256=R.digest(R.UPSTREAM.parent / "UPSTREAM_SOURCE.json"),
        model_files=model_manifest,
        model_manifest_sha256=R.digest(R.MODEL / "SHA256SUMS.txt"),
        sealed_09b_episodes_sha256=ep_sha,
        baseline_02b_adapter=str(P11.BASELINE_02B_ADAPTER),
        baseline_02b_sha256=base02b_sha,
        stage1_11_adapter=str(STAGE1_11_ADAPTER),
        stage1_11_sha256=s1_11_sha,
        stage1_11_train_docs=str(STAGE1_11_TRAIN_DOCS),
        stage1_11_stop_ids=str(STAGE1_11_STOP_IDS),
        scripts=R.hashes(
            ROOT,
            [
                Path(__file__).resolve(),
                ROOT / "tools" / "audit_memkv_open_qa_12.py",
                ROOT / "tools" / "memkv_open_pretrain_11.py",
                ROOT / "tools" / "memkv_repro.py",
                ROOT / "tools" / "memkv_stream_behavior_02b.py",
            ],
        ),
        software={k: version(k) for k in ("torch", "transformers", "safetensors", "numpy", "pyarrow")},
        corpora=dict(
            train_qa_counts={k: len(v) for k, v in tr_by_src.items()},
            train_qa_total=sum(len(v) for v in tr_by_src.values()),
            mrc_eval_n=len(mrc_eval_raw),
            mrc_eval_by_source=dict(Counter(r["source"] for r in mrc_eval_raw)),
            mrc_dev_n=len(mrc_dev),
            art_eval_n=len(art_s),
            mrc_train_eval_ctx_overlap=mrc_overlap,
            public_vs_sealed_qa_leak_hits=qa_leak_hits,
        ),
        qa_counts=dict(streams=len(qa_streams), queries=len(qa_queries_cold), by_bank=dict(sorted(bank_counts.items()))),
        adapters=list(ADAPTER_KEYS),
        conditions=list(CONDITIONS),
        gates=dict(
            no_slot_diff=0.0,
            hot_cold_mrc_token_parity=1.0,
            hot_cold_qa_token_parity=1.0,
            hot_cold_article_nll_max_abs=1e-4,
            private_open_blocked=True,
        ),
    )

    files_to_emit = {
        "protocol.json": protocol,
        "private/mrc_eval_write.json": mrc_write,
        "cold_input/mrc_queries.json": mrc_queries_cold,
        "private/mrc_truth.json": mrc_truth,
        "private/mrc_dev.json": mrc_dev,
        "private/qa_streams.json": qa_streams,
        "cold_input/qa_queries.json": qa_queries_cold,
        "private/qa_truth.json": qa_truth,
        "private/article_eval_write.json": art_w,
        "cold_input/article_eval_spec.json": art_s,
    }
    for rel, obj in files_to_emit.items():
        R.emit(root / rel, obj)
    manifest_paths = [root / rel for rel in files_to_emit] + [train_qa_path]
    R.emit(root / "inputs.json", R.hashes(root, manifest_paths))
    R.emit(root / "prepare.manifest.json", dict(phase="prepare", pid=os.getpid()))
    print(
        f"[prepare] Done: train_qa={protocol['corpora']['train_qa_total']} ({protocol['corpora']['train_qa_counts']}), "
        f"mrc_eval={len(mrc_eval_raw)} (short+full), sealed_qa={len(qa_queries_cold)}, art_eval={len(art_s)}, leaks=0",
        flush=True,
    )


def _encode_truncated(tok, text: str, max_tokens: int) -> list[int]:
    ids = tok.tk(text, add_special_tokens=False)["input_ids"]
    return ids[:max_tokens] if len(ids) > max_tokens else ids


def _write_text_batch(mm, tok, texts: list[str], max_tokens: int):
    torch = R.torch
    seqs = [_encode_truncated(tok, t, max_tokens) for t in texts]
    ids, mask = tok.pad(seqs, "right")
    mm.model.eval()
    return mm.write(ids, mask)


def _eval_mrc_dev_inline(mm, tok, dev_items: list[dict], c: dict, b_cfg: dict, device) -> dict:
    """Quick inline dev check on 32 held-out MRC items (short & full, Correct vs Donor vs Zero + Layer 15 mass)."""
    torch = R.torch
    mm.model.eval()
    out_summary = {}
    masses = defaultdict(list)
    with torch.no_grad():
        for mode_key, text_field in (("short", "short_text"), ("full", "full_text")):
            agg = {k: dict(em=0.0, f1=0.0, ce=0.0, zero_wrong_n=0, zw_em=0.0, zw_f1=0.0) for k in ("correct", "donor", "zero")}
            z_ems = []
            for _, batch in R.batches(dev_items, c["eval_batch_size"]):
                states = _write_text_batch(mm, tok, [x[text_field] for x in batch], c["max_write_tokens"])
                qs = [x["question"] for x in batch]
                golds = [x["gold"] for x in batch]
                all_golds = [x["all_answers"] for x in batch]
                # Run zero first so we know which items are pure-episodic (zero EM == 0)
                batch_preds = {}
                batch_ces = {}
                for cond, st in (("zero", None), ("correct", states), ("donor", R.M.roll_states(states, 1))):
                    mm.set_slots(st)
                    ces = B.teacher_loss(mm.model, tok, qs, golds, b_cfg).cpu().tolist()
                    if cond == "correct" and mode_key == "short":
                        for lyr, val in mm.mem_mass().items():
                            masses[str(lyr)].append(val)
                    preds = B.generate(mm.model, tok, qs, b_cfg, cap=c["max_new_tokens"])
                    batch_preds[cond] = preds
                    batch_ces[cond] = ces
                for i, ag in enumerate(all_golds):
                    z_em = mrc_em(batch_preds["zero"][i]["text"], ag)
                    for cond in ("correct", "donor", "zero"):
                        em_v = mrc_em(batch_preds[cond][i]["text"], ag)
                        f1_v = mrc_best_f1(batch_preds[cond][i]["text"], ag)
                        agg[cond]["em"] += em_v
                        agg[cond]["f1"] += f1_v
                        agg[cond]["ce"] += batch_ces[cond][i]
                        if z_em == 0:
                            agg[cond]["zero_wrong_n"] += 1
                            agg[cond]["zw_em"] += em_v
                            agg[cond]["zw_f1"] += f1_v
            n = len(dev_items)
            m_res = {}
            for cond in ("correct", "donor", "zero"):
                zwn = max(1, agg[cond]["zero_wrong_n"])
                m_res[cond] = dict(
                    em=round(agg[cond]["em"] / n, 4),
                    f1=round(agg[cond]["f1"] / n, 4),
                    ce=round(agg[cond]["ce"] / n, 4),
                    zw_em=round(agg[cond]["zw_em"] / zwn, 4),
                    zw_f1=round(agg[cond]["zw_f1"] / zwn, 4),
                    zw_n=agg[cond]["zero_wrong_n"],
                )
            out_summary[mode_key] = m_res
    B.release(mm)
    out_summary["mem_mass"] = {k: round(sum(v) / max(1, len(v)), 4) for k, v in masses.items()}
    return out_summary


def train(root: Path, resume: bool = False) -> None:
    R.libraries()
    torch = R.torch
    p = R.read(root / "protocol.json")
    c = p["config"]
    device = torch.device(c["device"])
    random.seed(c["seed"])
    torch.manual_seed(c["seed"])

    info = dict(
        phase="train",
        pid=os.getpid(),
        init_adapter=p["stage1_11_adapter"],
        init_adapter_sha256=p["stage1_11_sha256"],
        model_load={},
        eval=[],
        spans=[],
    )
    with R.timing(device, info["model_load"]):
        model, tok, mm = P11._load_model_with_memkv(p, enable_grad_ckpt=True)
    mm.load_state_dict(R.load_file(p["stage1_11_adapter"], device=str(device)))
    info.update(layers=mm.layer_ids, adapter_params=mm.num_parameters(), base_before=R.frozen_digest(model))

    # Load open QA pools grouped by source
    qa_by_src = defaultdict(list)
    with (root / "private" / "train_open_qa.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            qa_by_src[row["source"]].append(row)
    src_names = list(c["source_weights"].keys())
    src_probs = [c["source_weights"][k] for k in src_names]

    # Narrow 02b streaming pool (strictly original 6 topics + trust, ZERO unseen OPEN_ALL_5 topics!)
    b_cfg = dict(B.DEFAULTS) | dict(B.FIXED)
    b_cfg["train_pool"] = 16000
    narrow_pool = B.material(b_cfg, train=True)
    narrow_topics = {t for ep in narrow_pool for t in ep["topics"] if t is not None}
    assert narrow_topics <= set(B.TOPICS.keys()), f"Unexpected narrow topic: {narrow_topics}"
    info["narrow_topics"] = sorted(narrow_topics)

    # Open prose replay docs & stop_ids from 1.7B-11
    prose_docs = []
    with Path(p["stage1_11_train_docs"]).open("r", encoding="utf-8") as f:
        for line in f:
            prose_docs.append(json.loads(line))
    stop_set = set(R.read(Path(p["stage1_11_stop_ids"])))
    mrc_dev = R.read(root / "private" / "mrc_dev.json")

    # Verify no_slot_diff == 0.0
    model.eval()
    probe_ids = torch.tensor([prose_docs[0]["ids"][:64]], dtype=torch.long, device=device)
    probe_mask = torch.ones_like(probe_ids)
    with torch.no_grad():
        mm.set_slots(None)
        hooked = model(input_ids=probe_ids, attention_mask=probe_mask, use_cache=False).logits
        old = model.config._attn_implementation
        model.config._attn_implementation = "eager"
        try:
            bare = model(input_ids=probe_ids, attention_mask=probe_mask, use_cache=False).logits
        finally:
            model.config._attn_implementation = old
        no_slot_diff = float((hooked.float() - bare.float()).abs().max())
    info["no_slot_diff"] = no_slot_diff
    if no_slot_diff > p["gates"]["no_slot_diff"]:
        raise RuntimeError(f"no_slot_diff failed: {no_slot_diff}")
    print(f"[train] no_slot_diff={no_slot_diff} PASS | initialized from 1.7B-11 Stage-1", flush=True)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = list(mm.parameters())
    opt = torch.optim.AdamW(params, lr=c["lr"], betas=(0.9, 0.98), weight_decay=c["weight_decay"])
    rng = random.Random(c["seed"] + 303)
    start_step = 0

    ckpt_dir = root / "checkpoints" / "main"
    latest_ptr = ckpt_dir / "latest.txt"
    if resume and latest_ptr.exists():
        sdir = ckpt_dir / latest_ptr.read_text(encoding="utf-8").strip()
        mm.load_state_dict(R.load_file(str(sdir / "adapter.safetensors"), device=str(device)))
        meta = R.read(sdir / "meta.json")
        opt.load_state_dict(torch.load(sdir / "opt.pt", map_location=device, weights_only=True))
        start_step = int(meta["step"])
        rng = random.Random(c["seed"] + 303 + start_step)
        print(f"[train] Resumed from step {start_step}", flush=True)

    stop_requested = False

    def _on_sigterm(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"[train] Received signal {signum}; checkpointing cleanly.", flush=True)

    signal.signal(signal.SIGTERM, _on_sigterm)

    def save_ckpt(step_idx: int):
        sdir = ckpt_dir / f"step_{step_idx:07d}"
        sdir.mkdir(parents=True, exist_ok=True)
        P11.save_safetensors_atomic({k: v.detach().cpu() for k, v in mm.state_dict().items()}, sdir / "adapter.safetensors")
        tmp_opt = sdir / f"opt.pt.tmp.{os.getpid()}"
        torch.save(opt.state_dict(), tmp_opt)
        os.replace(tmp_opt, sdir / "opt.pt")
        P11.emit_atomic(sdir / "meta.json", dict(step=step_idx))
        tmp_ptr = latest_ptr.with_suffix(f".tmp.{os.getpid()}")
        tmp_ptr.write_text(f"step_{step_idx:07d}\n", encoding="utf-8")
        os.replace(tmp_ptr, latest_ptr)

    accum = c["batch_size"] // c["micro_batch_size"]
    mode_counts = Counter()
    log_path = root / "train_log.jsonl"

    def eval_and_log(step_idx: int, log_f):
        ev = dict(event="eval", step=step_idx)
        with R.timing(device, ev):
            ev["dev"] = _eval_mrc_dev_inline(mm, tok, mrc_dev, c, b_cfg, device)
        sh = ev["dev"]["short"]
        fl = ev["dev"]["full"]
        mm_map = ev["dev"]["mem_mass"]
        log_f.write(json.dumps(ev, allow_nan=False) + "\n")
        log_f.flush()
        info["eval"].append(ev)
        print(
            f"[step={step_idx:4d}] dev_short EM={sh['correct']['em']*100:4.1f}% (d={sh['donor']['em']*100:4.1f}%, z={sh['zero']['em']*100:4.1f}%, "
            f"zw_F1={sh['correct']['zw_f1']*100:4.1f}% vs d={sh['donor']['zw_f1']*100:4.1f}%, CE d-c={sh['donor']['ce']-sh['correct']['ce']:+.3f}) | "
            f"dev_full CE d-c={fl['donor']['ce']-fl['correct']['ce']:+.3f} zw_F1={fl['correct']['zw_f1']*100:4.1f}% | "
            f"mass(L12/L15/L19)={mm_map.get('12',0):.3f}/{mm_map.get('15',0):.3f}/{mm_map.get('19',0):.3f}",
            flush=True,
        )

    def sample_open_qa_mb():
        mb = c["micro_batch_size"]
        chosen_srcs = rng.choices(src_names, weights=src_probs, k=mb)
        stream_mode = rng.random() < 0.5
        turns_or_texts = []
        prompts, answers = [], []
        for src in chosen_srcs:
            pool = qa_by_src[src]
            row = pool[rng.randrange(len(pool))]
            u = rng.random()
            n_sents = rng.choice((1, 2)) if u < 0.40 else (rng.choice((3, 4, 5)) if u < 0.75 else 12)
            sents = extract_window_sentences(row["context"], row["answer"], row["answer_start"], n_sents, rng)
            if stream_mode:
                # Cap individual turns length to keep memory bounded
                turns_or_texts.append([s[:180] for s in sents[:8]])
            else:
                turns_or_texts.append("".join(sents))
            suf = QUESTION_SUFFIXES[rng.randrange(len(QUESTION_SUFFIXES))]
            prompts.append(row["question"] + suf)
            answers.append(row["answer"])
        return stream_mode, turns_or_texts, prompts, answers

    with log_path.open("a" if resume else "x", encoding="utf-8") as log_f:
        if start_step == 0:
            eval_and_log(0, log_f)

        step = start_step
        span_start = start_step + 1
        span_t0 = perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        loss_buckets = defaultdict(list)

        while step < c["steps"]:
            step += 1
            lr = P11._lr_cosine(step, c["steps"], c["lr"], c["warmup"])
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)

            for _ in range(accum):
                u = rng.random()
                if u < c["p_open_qa"]:
                    stream_mode, payload, prompts, answers = sample_open_qa_mb()
                    mode_counts["open_qa_stream" if stream_mode else "open_qa_whole"] += 1
                    model.eval()
                    if stream_mode:
                        states = B.packed(mm, tok, payload, b_cfg)
                    else:
                        states = _write_text_batch(mm, tok, payload, c["max_write_tokens"])
                    mm.set_slots(states)
                    model.train()
                    loss = B.teacher_loss(model, tok, prompts, answers, b_cfg).mean() / accum
                    loss.backward()
                    loss_buckets["open_qa"].append(float(loss.detach()) * accum)
                    B.release(mm)
                elif u < c["p_open_qa"] + c["p_narrow_02b"]:
                    mode_counts["narrow_02b"] += 1
                    batch = [narrow_pool[rng.randrange(len(narrow_pool))] for _ in range(c["micro_batch_size"])]
                    model.eval()
                    states = B.packed(mm, tok, [e["turns"] for e in batch], b_cfg)
                    prompts = [e["questions"][r] for r in (0, 1) for e in batch]
                    answers = [e["answers"][r] for r in (0, 1) for e in batch]
                    mm.set_slots({k: torch.cat([v, v], dim=0) for k, v in states.items()})
                    model.train()
                    loss = B.teacher_loss(model, tok, prompts, answers, b_cfg).mean() / accum
                    loss.backward()
                    loss_buckets["narrow_02b"].append(float(loss.detach()) * accum)
                    B.release(mm)
                else:
                    pmode, w_chunks, r_ids, wt = P11._sample_open_microbatch(prose_docs, stop_set, c, rng, device)
                    mode_counts[f"prose_{pmode}"] += 1
                    states = P11._write_chunks_differentiable(mm, w_chunks)
                    mm.set_slots(states)
                    model.train()
                    out = model(input_ids=r_ids, attention_mask=torch.ones_like(r_ids), use_cache=False)
                    loss = P11._weighted_lm_loss(out.logits, r_ids, wt).mean() / accum
                    loss.backward()
                    loss_buckets["prose"].append(float(loss.detach()) * accum)
                    B.release(mm)

            torch.nn.utils.clip_grad_norm_(params, c["grad_clip"])
            opt.step()

            if stop_requested:
                save_ckpt(step)
                raise SystemExit(143)

            if step % c["ckpt_every"] == 0 or step == c["steps"]:
                save_ckpt(step)

            if step % c["eval_every"] == 0 or step == c["steps"]:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                span_sec = perf_counter() - span_t0
                span_rec = dict(
                    event="span",
                    first=span_start,
                    last=step,
                    seconds=round(span_sec, 3),
                    sec_per_step=round(span_sec / max(1, step - span_start + 1), 4),
                    losses={k: round(sum(v) / max(1, len(v)), 4) for k, v in loss_buckets.items()},
                    lr=lr,
                    peak_alloc_gib=round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
                    if device.type == "cuda"
                    else 0.0,
                    peak_resv_gib=round(torch.cuda.max_memory_reserved(device) / (1024**3), 3)
                    if device.type == "cuda"
                    else 0.0,
                )
                log_f.write(json.dumps(span_rec, allow_nan=False) + "\n")
                log_f.flush()
                info["spans"].append(span_rec)
                print(
                    f"[span {span_start}..{step}] {span_rec['sec_per_step']:.2f}s/step "
                    f"losses={span_rec['losses']} vram={span_rec['peak_alloc_gib']:.2f}/{span_rec['peak_resv_gib']:.2f}GiB",
                    flush=True,
                )
                eval_and_log(step, log_f)
                span_start = step + 1
                span_t0 = perf_counter()
                loss_buckets = defaultdict(list)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

    model.eval()
    info["base_after"] = R.frozen_digest(model)
    if info["base_after"] != info["base_before"]:
        raise RuntimeError("Frozen base model changed during 1.7B-12 training!")
    info["mode_counts"] = dict(mode_counts)
    out_adapter = root / "cold_input" / "adapter_open_qa_12.safetensors"
    info["adapter_sha256"] = P11.save_safetensors_atomic(
        {k: v.detach().cpu() for k, v in mm.state_dict().items()}, out_adapter
    )
    R.emit(root / "train_summary.json", info)
    R.emit(root / "train.manifest.json", dict(phase="train", pid=os.getpid(), adapter_sha256=info["adapter_sha256"]))
    print(f"[train] Saved {out_adapter.name} sha256={info['adapter_sha256'][:16]}", flush=True)


def _adapter_paths(root: Path, p: dict) -> dict[str, Path]:
    return {
        "baseline_02b": Path(p["baseline_02b_adapter"]),
        "stage1_pt_11": Path(p["stage1_11_adapter"]),
        "open_qa_12": root / "cold_input" / "adapter_open_qa_12.safetensors",
    }


def cold_write(root: Path) -> None:
    R.libraries()
    torch = R.torch
    p = R.read(root / "protocol.json")
    c = p["config"]
    device = torch.device(c["device"])
    b_cfg = dict(B.DEFAULTS) | dict(B.FIXED)
    b_cfg["max_new_tokens"] = c["qa_max_new_tokens"]

    mrc_write = R.read(root / "private" / "mrc_eval_write.json")
    mrc_queries = R.read(root / "cold_input" / "mrc_queries.json")
    qa_streams = R.read(root / "private" / "qa_streams.json")
    qa_queries = R.read(root / "cold_input" / "qa_queries.json")
    art_write = R.read(root / "private" / "article_eval_write.json")
    art_spec = R.read(root / "cold_input" / "article_eval_spec.json")

    info = dict(phase="cold-write", pid=os.getpid(), model_load={}, adapters={})
    with R.timing(device, info["model_load"]):
        model, tok, mm = P11._load_model_with_memkv(p, enable_grad_ckpt=False)
    info["base_digest"] = R.frozen_digest(model)

    # Intact batches for exact hot/cold parity
    mrc_hot_batch = mrc_queries[: c["eval_batch_size"]]
    qa_batches = [b for _, b in R.batches(qa_queries, c["eval_batch_size"])]
    hot_qa_batches = [qa_batches[0]] + ([qa_batches[len(qa_batches) // 2]] if len(qa_batches) > 1 else [])
    hot_ref = dict(mrc_short={}, qa={}, articles={})

    apaths = _adapter_paths(root, p)
    for name in ADAPTER_KEYS:
        apath = apaths[name]
        mm.load_state_dict(R.load_file(str(apath), device=str(device)))
        ad_info = dict(adapter_sha256=R.digest(apath), timing={})
        tensors_out = {}

        with R.timing(device, ad_info["timing"]), torch.no_grad():
            # 1. Held-out MRC short-window & full-passage states
            for mkey, field in (("mrc_short", "short_text"), ("mrc_full", "full_text")):
                lyrs = {lyr: [] for lyr in mm.layer_ids}
                for _, batch in R.batches(mrc_write, c["eval_batch_size"]):
                    st = _write_text_batch(mm, tok, [x[field] for x in batch], c["max_write_tokens"])
                    for lyr in mm.layer_ids:
                        lyrs[lyr].append(st[lyr].cpu())
                full_st = {lyr: torch.cat(lyrs[lyr], dim=0) for lyr in mm.layer_ids}
                tensors_out.update(P11._pack_layer_states(full_st, f"{mkey}_fp32", torch.float32))
                tensors_out.update(P11._pack_layer_states(full_st, f"{mkey}_bf16", torch.bfloat16))
                if mkey == "mrc_short":
                    mm.set_slots({lyr: full_st[lyr][: len(mrc_hot_batch)].to(device) for lyr in mm.layer_ids})
                    preds = B.generate(mm.model, tok, [q["question"] for q in mrc_hot_batch], b_cfg, cap=c["max_new_tokens"])
                    hot_ref["mrc_short"][name] = [
                        dict(mid=q["mid"], ids=pr["ids"], text=pr["text"])
                        for q, pr in zip(mrc_hot_batch, preds, strict=True)
                    ]
                    B.release(mm)

            # 2. Sealed OPEN_ALL_5 + suite_a_anchor streaming states (turn-by-turn physically isolated!)
            qa_lyrs = {lyr: [] for lyr in mm.layer_ids}
            for _, batch in R.batches(qa_streams, c["eval_batch_size"]):
                st = B.streaming(mm, tok, [x["turns"] for x in batch], b_cfg)
                for lyr in mm.layer_ids:
                    qa_lyrs[lyr].append(st[lyr].cpu())
            qa_full = {lyr: torch.cat(qa_lyrs[lyr], dim=0) for lyr in mm.layer_ids}
            tensors_out.update(P11._pack_layer_states(qa_full, "qa_fp32", torch.float32))
            tensors_out.update(P11._pack_layer_states(qa_full, "qa_bf16", torch.bfloat16))

            hot_qa_rows = []
            for hbatch in hot_qa_batches:
                sids = [q["sid"] for q in hbatch]
                mm.set_slots({lyr: qa_full[lyr][sids].to(device) for lyr in mm.layer_ids})
                preds = B.generate(mm.model, tok, [q["question"] for q in hbatch], b_cfg, cap=c["qa_max_new_tokens"])
                hot_qa_rows.extend(
                    dict(qid=q["qid"], ids=pr["ids"], text=pr["text"]) for q, pr in zip(hbatch, preds, strict=True)
                )
            hot_ref["qa"][name] = hot_qa_rows
            B.release(mm)

            # 3. Held-out open articles (64 docs from 1.7B-11 for open-prose retention check)
            art_lyrs = {lyr: [] for lyr in mm.layer_ids}
            for _, batch in R.batches(art_write, c["art_eval_batch_size"]):
                w_ids = torch.tensor([x["write2"] for x in batch], dtype=torch.long, device=device)
                st = mm.write(w_ids, torch.ones_like(w_ids))
                for lyr in mm.layer_ids:
                    art_lyrs[lyr].append(st[lyr].cpu())
            art_full = {lyr: torch.cat(art_lyrs[lyr], dim=0) for lyr in mm.layer_ids}
            tensors_out.update(P11._pack_layer_states(art_full, "art2_fp32", torch.float32))
            hot_st_art = {lyr: art_full[lyr][: c["art_eval_batch_size"]].to(device) for lyr in mm.layer_ids}
            hot_rows_art, _ = P11._eval_article_batch_nll(mm, hot_st_art, art_spec[: c["art_eval_batch_size"]], c, device)
            hot_ref["articles"][name] = hot_rows_art
            B.release(mm)

        st_path = root / "cold_input" / f"states_{name}.safetensors"
        ad_info["states_file"] = st_path.name
        ad_info["states_sha256"] = P11.save_safetensors_atomic(tensors_out, st_path)
        ad_info["states_bytes"] = st_path.stat().st_size
        info["adapters"][name] = ad_info
        print(
            f"[cold-write] {name}: {ad_info['timing']['seconds']:.1f}s, "
            f"states={ad_info['states_bytes'] / (1024**2):.1f} MiB",
            flush=True,
        )

    R.emit(root / "hot_ref.json", hot_ref)
    R.emit(root / "cold_write_summary.json", info)
    R.emit(root / "cold-write.manifest.json", dict(phase="cold-write", pid=os.getpid()))


def cold_read(root: Path) -> None:
    """Independent blind process with sys.addaudithook hard-blocking private/."""
    R.libraries()
    torch = R.torch
    p = R.read(root / "protocol.json")
    c = p["config"]
    device = torch.device(c["device"])
    b_cfg = dict(B.DEFAULTS) | dict(B.FIXED)

    private_dir = (root / "private").resolve()

    def _audit_hook(event, args):
        if event in ("open", "os.scandir", "os.listdir", "pathlib.Path.glob") and args:
            target = args[0]
            if isinstance(target, (str, os.PathLike)):
                try:
                    resolved = Path(target).resolve()
                    if resolved == private_dir or resolved.is_relative_to(private_dir):
                        raise PermissionError(f"Blind cold-read blocked access to private/: {resolved}")
                except PermissionError:
                    raise
                except Exception:
                    pass

    sys.addaudithook(_audit_hook)
    blocked = False
    try:
        (private_dir / "mrc_truth.json").open("r", encoding="utf-8")
    except PermissionError:
        blocked = True
    if not blocked:
        raise RuntimeError("Blind cold-read audit hook failed to block private/!")

    mrc_queries = R.read(root / "cold_input" / "mrc_queries.json")
    qa_queries = R.read(root / "cold_input" / "qa_queries.json")
    art_spec = R.read(root / "cold_input" / "article_eval_spec.json")

    info = dict(phase="cold-read", pid=os.getpid(), private_open_blocked=blocked, model_load={}, adapters={})
    with R.timing(device, info["model_load"]):
        model, tok, mm = P11._load_model_with_memkv(p, enable_grad_ckpt=False)
    info["base_digest"] = R.frozen_digest(model)

    apaths = _adapter_paths(root, p)
    mrc_preds = {}
    qa_preds = {}
    art_results = {}

    for name in ADAPTER_KEYS:
        mm.load_state_dict(R.load_file(str(apaths[name]), device=str(device)))
        st_tensors = R.load_file(str(root / "cold_input" / f"states_{name}.safetensors"), device="cpu")
        ad_time = {}
        mrc_preds[name] = {m: {cond: [] for cond in CONDITIONS} for m in MRC_MODES}
        qa_preds[name] = {cond: [] for cond in CONDITIONS}
        art_out = {cond: [] for cond in ("memory_correct_fp32", "memory_donor_fp32", "memory_zero")}
        qa_mass = defaultdict(list)

        with R.timing(device, ad_time), torch.no_grad():
            # 1. Held-out MRC short & full (roll(1) donor!)
            n_mrc = len(mrc_queries)
            for mkey in MRC_MODES:
                fp32 = {lyr: st_tensors[f"{mkey}_fp32.L{lyr}"] for lyr in mm.layer_ids}
                bf16 = {lyr: st_tensors[f"{mkey}_bf16.L{lyr}"].float() for lyr in mm.layer_ids}
                for start, batch in R.batches(mrc_queries, c["eval_batch_size"]):
                    idxs = list(range(start, start + len(batch)))
                    d_idxs = [(i - 1) % n_mrc for i in idxs]
                    qs = [q["question"] for q in batch]
                    cond_st = {
                        "memory_correct_fp32": {lyr: fp32[lyr][idxs].to(device) for lyr in mm.layer_ids},
                        "memory_correct_bf16": {lyr: bf16[lyr][idxs].to(device) for lyr in mm.layer_ids},
                        "memory_donor_fp32": {lyr: fp32[lyr][d_idxs].to(device) for lyr in mm.layer_ids},
                        "memory_zero": None,
                    }
                    for cond in CONDITIONS:
                        mm.set_slots(cond_st[cond])
                        preds = B.generate(mm.model, tok, qs, b_cfg, cap=c["max_new_tokens"])
                        for q, pr in zip(batch, preds, strict=True):
                            mrc_preds[name][mkey][cond].append(
                                dict(mid=q["mid"], ids=pr["ids"], text=pr["text"], ce=None)
                            )
                B.release(mm)

            # 2. Sealed OPEN_ALL_5 + suite_a_anchor (mirror donor via donor_sid!)
            qa_fp32 = {lyr: st_tensors[f"qa_fp32.L{lyr}"] for lyr in mm.layer_ids}
            qa_bf16 = {lyr: st_tensors[f"qa_bf16.L{lyr}"].float() for lyr in mm.layer_ids}
            for _, batch in R.batches(qa_queries, c["eval_batch_size"]):
                sids = [q["sid"] for q in batch]
                dsids = [q["donor_sid"] for q in batch]
                qs = [q["question"] for q in batch]
                cond_st = {
                    "memory_correct_fp32": {lyr: qa_fp32[lyr][sids].to(device) for lyr in mm.layer_ids},
                    "memory_correct_bf16": {lyr: qa_bf16[lyr][sids].to(device) for lyr in mm.layer_ids},
                    "memory_donor_fp32": {lyr: qa_fp32[lyr][dsids].to(device) for lyr in mm.layer_ids},
                    "memory_zero": None,
                }
                for cond in CONDITIONS:
                    mm.set_slots(cond_st[cond])
                    preds = B.generate(mm.model, tok, qs, b_cfg, cap=c["qa_max_new_tokens"])
                    if cond == "memory_correct_fp32":
                        for lyr, mv in mm.mem_mass().items():
                            qa_mass[str(lyr)].append(mv)
                    for q, pr in zip(batch, preds, strict=True):
                        qa_preds[name][cond].append(dict(qid=q["qid"], ids=pr["ids"], text=pr["text"], ce=None))
            B.release(mm)

            # 3. Held-out open articles retention check
            art_fp32 = {lyr: st_tensors[f"art2_fp32.L{lyr}"] for lyr in mm.layer_ids}
            n_art = len(art_spec)
            for start, batch in R.batches(art_spec, c["art_eval_batch_size"]):
                idxs = list(range(start, start + len(batch)))
                d_idxs = [(i - 1) % n_art for i in idxs]
                cond_st = {
                    "memory_correct_fp32": {lyr: art_fp32[lyr][idxs].to(device) for lyr in mm.layer_ids},
                    "memory_donor_fp32": {lyr: art_fp32[lyr][d_idxs].to(device) for lyr in mm.layer_ids},
                    "memory_zero": None,
                }
                for cond in ("memory_correct_fp32", "memory_donor_fp32", "memory_zero"):
                    rows, _ = P11._eval_article_batch_nll(mm, cond_st[cond], batch, c, device)
                    art_out[cond].extend(rows)
            B.release(mm)

        art_results[name] = dict(
            art2=art_out,
            qa_mem_mass={lyr: round(sum(vals) / max(1, len(vals)), 4) for lyr, vals in qa_mass.items()},
        )
        info["adapters"][name] = dict(timing=ad_time)
        print(f"[cold-read] {name} done in {ad_time['seconds']:.1f}s (private_open_blocked={blocked})", flush=True)

    R.emit(root / "cold_mrc_predictions.json", mrc_preds)
    R.emit(root / "cold_qa_predictions.json", qa_preds)
    R.emit(root / "cold_article_results.json", art_results)
    R.emit(root / "cold_read_summary.json", info)
    R.emit(root / "cold-read.manifest.json", dict(phase="cold-read", pid=os.getpid(), private_open_blocked=blocked))


def score(root: Path) -> None:
    R.libraries()
    torch = R.torch
    p = R.read(root / "protocol.json")
    c = p["config"]
    device = torch.device(c["device"])
    b_cfg = dict(B.DEFAULTS) | dict(B.FIXED)

    mrc_queries = R.read(root / "cold_input" / "mrc_queries.json")
    mrc_truth = {t["mid"]: t for t in R.read(root / "private" / "mrc_truth.json")}
    qa_queries = R.read(root / "cold_input" / "qa_queries.json")
    qa_truth = {t["qid"]: t for t in R.read(root / "private" / "qa_truth.json")}
    mrc_preds = R.read(root / "cold_mrc_predictions.json")
    qa_preds = R.read(root / "cold_qa_predictions.json")
    art_res = R.read(root / "cold_article_results.json")
    hot_ref = R.read(root / "hot_ref.json")

    # 1. Verify hot/cold parity
    hot_parity = dict(mrc_short={}, qa={}, articles={})
    for name in ADAPTER_KEYS:
        cm = {r["mid"]: r for r in mrc_preds[name]["mrc_short"]["memory_correct_fp32"]}
        ex_m = sum(1 for hr in hot_ref["mrc_short"][name] if hr["ids"] == cm[hr["mid"]]["ids"])
        hot_parity["mrc_short"][name] = dict(matched=ex_m, total=len(hot_ref["mrc_short"][name]), rate=ex_m / len(hot_ref["mrc_short"][name]))

        cq = {r["qid"]: r for r in qa_preds[name]["memory_correct_fp32"]}
        ex_q = sum(1 for hr in hot_ref["qa"][name] if hr["ids"] == cq[hr["qid"]]["ids"])
        hot_parity["qa"][name] = dict(matched=ex_q, total=len(hot_ref["qa"][name]), rate=ex_q / len(hot_ref["qa"][name]))

        ca = {r["aid"]: r for r in art_res[name]["art2"]["memory_correct_fp32"]}
        max_ad = 0.0
        for hr in hot_ref["articles"][name]:
            cr = ca[hr["aid"]]
            for k in ("overall_nll", "bound16_nll", "retro_nll"):
                max_ad = max(max_ad, abs(hr[k] - cr[k]))
            if hr["reoccur_nll"] is not None:
                max_ad = max(max_ad, abs(hr["reoccur_nll"] - cr["reoccur_nll"]))
        hot_parity["articles"][name] = max_ad

    # 2. Independently teacher-force gold CE for MRC & QA
    model, tok, mm = P11._load_model_with_memkv(p, enable_grad_ckpt=False)
    apaths = _adapter_paths(root, p)
    mrc_case_scores = {}
    qa_case_scores = {}
    n_mrc = len(mrc_queries)

    for name in ADAPTER_KEYS:
        mm.load_state_dict(R.load_file(str(apaths[name]), device=str(device)))
        st_tensors = R.load_file(str(root / "cold_input" / f"states_{name}.safetensors"), device="cpu")

        mrc_case_scores[name] = {}
        for mkey in MRC_MODES:
            fp32 = {lyr: st_tensors[f"{mkey}_fp32.L{lyr}"] for lyr in mm.layer_ids}
            bf16 = {lyr: st_tensors[f"{mkey}_bf16.L{lyr}"].float() for lyr in mm.layer_ids}
            mrc_case_scores[name][mkey] = {}
            for cond in CONDITIONS:
                pmap = {r["mid"]: r for r in mrc_preds[name][mkey][cond]}
                rows = []
                with torch.no_grad():
                    for start, batch in R.batches(mrc_queries, c["eval_batch_size"]):
                        idxs = list(range(start, start + len(batch)))
                        d_idxs = [(i - 1) % n_mrc for i in idxs]
                        if cond == "memory_correct_fp32":
                            st = {lyr: fp32[lyr][idxs].to(device) for lyr in mm.layer_ids}
                        elif cond == "memory_correct_bf16":
                            st = {lyr: bf16[lyr][idxs].to(device) for lyr in mm.layer_ids}
                        elif cond == "memory_donor_fp32":
                            st = {lyr: fp32[lyr][d_idxs].to(device) for lyr in mm.layer_ids}
                        else:
                            st = None
                        mm.set_slots(st)
                        qs = [q["question"] for q in batch]
                        golds = [mrc_truth[q["mid"]]["gold"] for q in batch]
                        ces = B.teacher_loss(model, tok, qs, golds, b_cfg).cpu().tolist()
                        for q, ce_val in zip(batch, ces, strict=True):
                            tr = mrc_truth[q["mid"]]
                            pr = pmap[q["mid"]]
                            if pr["ce"] is not None:
                                raise RuntimeError("Non-null ce in blind MRC predictions!")
                            rows.append(
                                dict(
                                    mid=q["mid"],
                                    source=q["source"],
                                    pred=pr["text"],
                                    gold=tr["gold"],
                                    em=mrc_em(pr["text"], tr["all_answers"]),
                                    f1=round(mrc_best_f1(pr["text"], tr["all_answers"]), 5),
                                    ce=float(ce_val),
                                )
                            )
                B.release(mm)
                mrc_case_scores[name][mkey][cond] = rows

        qa_fp32 = {lyr: st_tensors[f"qa_fp32.L{lyr}"] for lyr in mm.layer_ids}
        qa_bf16 = {lyr: st_tensors[f"qa_bf16.L{lyr}"].float() for lyr in mm.layer_ids}
        qa_case_scores[name] = {}
        for cond in CONDITIONS:
            pmap = {r["qid"]: r for r in qa_preds[name][cond]}
            rows = []
            with torch.no_grad():
                for _, batch in R.batches(qa_queries, c["eval_batch_size"]):
                    sids = [q["sid"] for q in batch]
                    dsids = [q["donor_sid"] for q in batch]
                    if cond == "memory_correct_fp32":
                        st = {lyr: qa_fp32[lyr][sids].to(device) for lyr in mm.layer_ids}
                    elif cond == "memory_correct_bf16":
                        st = {lyr: qa_bf16[lyr][sids].to(device) for lyr in mm.layer_ids}
                    elif cond == "memory_donor_fp32":
                        st = {lyr: qa_fp32[lyr][dsids].to(device) for lyr in mm.layer_ids}
                    else:
                        st = None
                    mm.set_slots(st)
                    qs = [q["question"] for q in batch]
                    golds = [qa_truth[q["qid"]]["gold"] for q in batch]
                    ces = B.teacher_loss(model, tok, qs, golds, b_cfg).cpu().tolist()
                    for q, ce_val in zip(batch, ces, strict=True):
                        tr = qa_truth[q["qid"]]
                        pr = pmap[q["qid"]]
                        if pr["ce"] is not None:
                            raise RuntimeError("Non-null ce in blind QA predictions!")
                        em = int(B.normalize(pr["text"]) == B.normalize(tr["gold"]))
                        rows.append(
                            dict(
                                qid=q["qid"],
                                bank=q["bank"],
                                pair=q["pair"],
                                side=q["side"],
                                key=q["key"],
                                shape=q["shape"],
                                pred=pr["text"],
                                gold=tr["gold"],
                                donor_gold=tr["donor_gold"],
                                em=em,
                                f1=round(char_f1(pr["text"], tr["gold"]), 5),
                                ce=float(ce_val),
                            )
                        )
            B.release(mm)
            qa_case_scores[name][cond] = rows
        print(f"[score] Scored MRC & QA for {name}", flush=True)

    draws, bseed = c["bootstrap_draws"], c["bootstrap_seed"]

    # 3. Aggregate Held-Out MRC Metrics (including Anti-Parametric Zero-Wrong Subset!)
    # Use shared zero-memory EM mask (identical frozen base across adapters!)
    zw_ids = {r["mid"] for r in mrc_case_scores["baseline_02b"]["mrc_short"]["memory_zero"] if r["em"] == 0}
    mrc_summary = {}
    for name in ADAPTER_KEYS:
        mrc_summary[name] = {}
        for mkey in MRC_MODES:
            by_c = mrc_case_scores[name][mkey]
            c_summary = {}
            for cond in CONDITIONS:
                rs = by_c[cond]
                zw = [r for r in rs if r["mid"] in zw_ids]
                c_summary[cond] = dict(
                    n=len(rs),
                    em=round(sum(r["em"] for r in rs) / len(rs), 5),
                    f1=round(sum(r["f1"] for r in rs) / len(rs), 5),
                    ce=round(sum(r["ce"] for r in rs) / len(rs), 5),
                    zw_n=len(zw),
                    zw_em=round(sum(r["em"] for r in zw) / max(1, len(zw)), 5),
                    zw_f1=round(sum(r["f1"] for r in zw) / max(1, len(zw)), 5),
                    zw_ce=round(sum(r["ce"] for r in zw) / max(1, len(zw)), 5),
                )
            contrasts = {}
            for field, sign in (("em", 1.0), ("f1", 1.0), ("ce", -1.0)):
                d_dc = [sign * (rc[field] - rd[field]) for rc, rd in zip(by_c["memory_correct_fp32"], by_c["memory_donor_fp32"], strict=True)]
                d_zc = [sign * (rc[field] - rz[field]) for rc, rz in zip(by_c["memory_correct_fp32"], by_c["memory_zero"], strict=True)]
                d_bf = [sign * (rb[field] - rc[field]) for rb, rc in zip(by_c["memory_correct_bf16"], by_c["memory_correct_fp32"], strict=True)]
                d_zw_dc = [
                    sign * (rc[field] - rd[field])
                    for rc, rd in zip(by_c["memory_correct_fp32"], by_c["memory_donor_fp32"], strict=True)
                    if rc["mid"] in zw_ids
                ]
                contrasts[field] = dict(
                    gain_over_donor=P11.paired_bootstrap_ci(d_dc, draws, bseed + 1),
                    gain_over_zero=P11.paired_bootstrap_ci(d_zc, draws, bseed + 2),
                    bf16_minus_fp32=P11.paired_bootstrap_ci(d_bf, draws, bseed + 3),
                    zw_gain_over_donor=P11.paired_bootstrap_ci(d_zw_dc, draws, bseed + 4),
                )
            mrc_summary[name][mkey] = dict(conditions=c_summary, contrasts=contrasts)

    # 4. Aggregate Sealed OPEN_ALL_5 + suite_a_anchor
    qa_summary = {}
    bank_groups = {"OPEN_ALL_5": list(P11.OPEN_QA_BANKS), **{b: [b] for b in P11.ALL_QA_BANKS}}
    for name in ADAPTER_KEYS:
        qa_summary[name] = {}
        for gname, blist in bank_groups.items():
            bset = set(blist)
            by_c = {cond: [r for r in qa_case_scores[name][cond] if r["bank"] in bset] for cond in CONDITIONS}
            cond_m = {}
            for cond in CONDITIONS:
                rs = by_c[cond]
                cond_m[cond] = dict(
                    n=len(rs),
                    em=round(sum(r["em"] for r in rs) / len(rs), 5),
                    f1=round(sum(r["f1"] for r in rs) / len(rs), 5),
                    ce=round(sum(r["ce"] for r in rs) / len(rs), 5),
                )
            ct = {}
            for cname, ca, cb, field, sign in (
                ("em_correct_minus_donor", "memory_correct_fp32", "memory_donor_fp32", "em", 1.0),
                ("em_correct_minus_zero", "memory_correct_fp32", "memory_zero", "em", 1.0),
                ("em_bf16_minus_fp32", "memory_correct_bf16", "memory_correct_fp32", "em", 1.0),
                ("f1_correct_minus_donor", "memory_correct_fp32", "memory_donor_fp32", "f1", 1.0),
                ("ce_gain_over_donor", "memory_correct_fp32", "memory_donor_fp32", "ce", -1.0),
                ("ce_gain_over_zero", "memory_correct_fp32", "memory_zero", "ce", -1.0),
            ):
                cl = defaultdict(list)
                for ra, rb in zip(by_c[ca], by_c[cb], strict=True):
                    cl[(ra["bank"], ra["pair"])].append(sign * (ra[field] - rb[field]))
                ct[cname] = P11.cluster_bootstrap_ci(cl, draws, bseed + 31)
            qa_summary[name][gname] = dict(conditions=cond_m, contrasts=ct)

    qa_vs_02b = {}
    for name in ("stage1_pt_11", "open_qa_12"):
        qa_vs_02b[name] = {}
        for gname, blist in bank_groups.items():
            bset = set(blist)
            ra_l = [r for r in qa_case_scores[name]["memory_correct_fp32"] if r["bank"] in bset]
            rb_l = [r for r in qa_case_scores["baseline_02b"]["memory_correct_fp32"] if r["bank"] in bset]
            cl_em, cl_ce = defaultdict(list), defaultdict(list)
            for ra, rb in zip(ra_l, rb_l, strict=True):
                cl_em[(ra["bank"], ra["pair"])].append(ra["em"] - rb["em"])
                cl_ce[(ra["bank"], ra["pair"])].append(rb["ce"] - ra["ce"])
            qa_vs_02b[name][gname] = dict(
                em_minus_02b=P11.cluster_bootstrap_ci(cl_em, draws, bseed + 41),
                ce_gain_over_02b=P11.cluster_bootstrap_ci(cl_ce, draws, bseed + 42),
            )

    # 5. Aggregate Held-Out Open Article Retention
    art_summary = {}
    for name in ADAPTER_KEYS:
        a2 = art_res[name]["art2"]
        d_re = [
            -(rc["reoccur_nll"] - rd["reoccur_nll"])
            for rc, rd in zip(a2["memory_correct_fp32"], a2["memory_donor_fp32"], strict=True)
            if rc["reoccur_nll"] is not None and rd["reoccur_nll"] is not None
        ]
        d_b16 = [-(rc["bound16_nll"] - rd["bound16_nll"]) for rc, rd in zip(a2["memory_correct_fp32"], a2["memory_donor_fp32"], strict=True)]
        d_rt = [-(rc["retro_nll"] - rd["retro_nll"]) for rc, rd in zip(a2["memory_correct_fp32"], a2["memory_donor_fp32"], strict=True)]
        art_summary[name] = dict(
            qa_mem_mass=art_res[name]["qa_mem_mass"],
            bound16_dc=P11.paired_bootstrap_ci(d_b16, draws, bseed + 51),
            reoccur_dc=P11.paired_bootstrap_ci(d_re, draws, bseed + 52),
            retro_dc=P11.paired_bootstrap_ci(d_rt, draws, bseed + 53),
        )

    result = dict(
        experiment="1.7B-12",
        hot_parity=hot_parity,
        mrc=mrc_summary,
        qa=qa_summary,
        qa_vs_02b=qa_vs_02b,
        articles=art_summary,
    )
    R.emit(root / "mrc_case_scores.json", mrc_case_scores)
    R.emit(root / "qa_case_scores.json", qa_case_scores)
    R.emit(root / "result.json", result)
    R.emit(root / "score.manifest.json", dict(phase="score", pid=os.getpid()))

    print("\n================ 1.7B-12 SUMMARY ================", flush=True)
    print(f"Hot/Cold parity: {hot_parity}", flush=True)
    print("\n--- Tier 1: Held-Out Real Chinese Extractive QA (CMRC+DRCD+SQuAD-zh) ---", flush=True)
    for mkey in MRC_MODES:
        print(f"  [{mkey}]", flush=True)
        for name in ADAPTER_KEYS:
            c0 = mrc_summary[name][mkey]["conditions"]["memory_correct_fp32"]
            cd = mrc_summary[name][mkey]["conditions"]["memory_donor_fp32"]
            cz = mrc_summary[name][mkey]["conditions"]["memory_zero"]
            ct = mrc_summary[name][mkey]["contrasts"]
            print(
                f"    {name:14s}: EM={c0['em']*100:5.1f}% (d={cd['em']*100:4.1f}%, z={cz['em']*100:4.1f}%, c-d={ct['em']['gain_over_donor']['mean']*100:+5.1f}pp) | "
                f"F1={c0['f1']*100:5.1f}% | zw_EM={c0['zw_em']*100:5.1f}% zw_F1={c0['zw_f1']*100:5.1f}% (zw_d={cd['zw_f1']*100:4.1f}%) | "
                f"CE={c0['ce']:.3f} (d-c={ct['ce']['gain_over_donor']['mean']:+.3f})",
                flush=True,
            )
    print("\n--- Tier 2: Strictly Unseen Sealed Open-Domain QA (OPEN_ALL_5, N=328) & Suite A Anchor ---", flush=True)
    for gname in ("OPEN_ALL_5", *P11.ALL_QA_BANKS):
        print(f"  [{gname}]", flush=True)
        for name in ADAPTER_KEYS:
            c0 = qa_summary[name][gname]["conditions"]["memory_correct_fp32"]
            cd = qa_summary[name][gname]["conditions"]["memory_donor_fp32"]
            ct = qa_summary[name][gname]["contrasts"]
            print(
                f"    {name:14s}: EM={c0['em']*100:5.1f}% (d={cd['em']*100:5.1f}%, c-d={ct['em_correct_minus_donor']['mean']*100:+5.1f}pp) | "
                f"F1={c0['f1']*100:5.1f}% | CE={c0['ce']:.3f} (d-c={ct['ce_gain_over_donor']['mean']:+.3f})",
                flush=True,
            )
    print("\n--- Tier 3: QA Layer mem_mass & Open-Prose Retention (N=64) ---", flush=True)
    for name in ADAPTER_KEYS:
        a = art_summary[name]
        print(
            f"  {name:14s}: qa_mass={a['qa_mem_mass']} | bound16 d-c={a['bound16_dc']['mean']:+.3f} | "
            f"reoccur d-c={a['reoccur_dc']['mean']:+.3f} | retro d-c={a['retro_dc']['mean']:+.3f}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description="1.7B-12 Open-domain extractive QA joint training for MemKV")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--run-dir", required=True)
    for k, v in DEFAULTS.items():
        p_prep.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--run-dir", required=True)
    p_tr.add_argument("--resume", action="store_true")

    for name in ("cold-write", "cold-read", "score"):
        sp = sub.add_parser(name)
        sp.add_argument("--run-dir", required=True)

    args = parser.parse_args()
    root = Path(args.run_dir).resolve()
    if args.cmd == "prepare":
        prepare(root, args)
    elif args.cmd == "train":
        train(root, resume=args.resume)
    elif args.cmd == "cold-write":
        cold_write(root)
    elif args.cmd == "cold-read":
        cold_read(root)
    elif args.cmd == "score":
        score(root)


if __name__ == "__main__":
    main()
