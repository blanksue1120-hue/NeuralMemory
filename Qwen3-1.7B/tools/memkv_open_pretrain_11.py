"""1.7B-11: Open-domain self-supervised chunked continuation pretraining pilot for MemKV.

Six physically isolated phases (distinct OS PIDs):
  1. prepare       : Build strictly disjoint Chinese open-domain train/eval corpora (Wiki zh + FineWeb-Edu-Chinese 4_5),
                     compute train-only stop-token table, seal held-out real-article benchmarks, and seal open-domain
                     QA transfer banks verbatim from 1.7B-09b episodes.json.
  2. train-pretrain: Stage-1 PURE self-supervised open-domain pretraining (zero QA labels) on frozen Qwen3-1.7B
                     with 65% cross-chunk first-reoccurrence weighted continuation + 20% retro-span recall +
                     15% 3-chunk streaming continuation/retention. Includes atomic checkpoints, resume & SIGTERM.
  3. train-stage2  : Stage-2 controlled narrow-SFT transfer proof: init from Stage-1 pretrained MemKV and train on
                     50% narrow 02b streaming behavior (ONLY original 6 topics + trust, ZERO unseen B1/B2/B4/S5 topics)
                     + 50% open-domain self-supervised replay.
  4. cold-write    : Write FP32/BF16 states for baseline_02b, stage1_pt_open, stage2_pt_sft across held-out real
                     articles & sealed QA banks; emit hot_ref.json for exact hot/cold parity verification.
  5. cold-read     : Independent blind process with sys.addaudithook blocking private/. Evaluates held-out article
                     NLLs (overall, boundary-16, cross-chunk first-reoccurrence, retro-recall) and blind greedy QA
                     generation (ce=null) across Correct FP32, Correct BF16, Donor FP32, and Zero conditions.
  6. score         : Joins sealed blind QA outputs with private/truth.json, independently computes teacher-forced
                     gold-answer CE across all adapters/conditions, and runs 10,000-draw paired Bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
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

ROOT = R.ROOT
CORPORA_ROOT = ROOT / ".cache" / "open_corpora"
WIKI_TRAIN_SHARD = CORPORA_ROOT / "wikimedia__wikipedia" / "20231101.zh" / "train-00000-of-00006.parquet"
WIKI_EVAL_SHARD = CORPORA_ROOT / "wikimedia__wikipedia" / "20231101.zh" / "train-00005-of-00006.parquet"
FW_TRAIN_SHARDS = [
    CORPORA_ROOT / "opencsg__Fineweb-Edu-Chinese-V2.1" / "4_5" / f"{i:06d}.parquet" for i in range(8)
]
FW_EVAL_SHARD = CORPORA_ROOT / "opencsg__Fineweb-Edu-Chinese-V2.1" / "4_5" / "000099.parquet"

SEALED_09B_EPISODES = ROOT / "runs" / "1.7B-09b-full" / "private" / "episodes.json"
SEALED_09B_EPISODES_SHA256 = "41280ad21e24f27f5dd50e84a0449b15bedfa29c66eb8b5ec5acc3c6323baaa9"
BASELINE_02B_ADAPTER = ROOT / "runs" / "1.7B-02b-full-1600" / "cold_input" / "adapter.safetensors"
BASELINE_02B_SHA256 = "f452bb74a2c63cfe0060126264f2d4cadda1ab9f0f8044dfceffb9d6570351be"

OPEN_QA_BANKS = ("unseen_topics", "casual_open", "open_unseen_world", "S5", "A1_open_multi")
ANCHOR_QA_BANK = "suite_a_anchor"
ALL_QA_BANKS = (*OPEN_QA_BANKS, ANCHOR_QA_BANK)
ADAPTER_KEYS = ("baseline_02b", "stage1_pt_open", "stage2_pt_sft")
CONDITIONS = ("memory_correct_fp32", "memory_correct_bf16", "memory_donor_fp32", "memory_zero")

DEFAULTS = dict(
    stage1_steps=1800,
    stage2_steps=800,
    batch_size=16,
    micro_batch_size=8,
    eval_every=200,
    ckpt_every=600,
    eval_batch_size=8,
    qa_eval_batch_size=16,
    train_wiki_docs=8000,
    train_fw_docs=8000,
    eval_wiki_docs=64,
    eval_fw_docs=64,
    stream3_eval_docs=64,
    dev_docs=32,
    suite_a_pairs_per_shape=6,
    stage1_lr=1e-3,
    stage1_warmup=100,
    stage2_lr=3e-4,
    stage2_warmup=50,
    write_len=192,
    read_len=192,
    stream_chunk_len=192,
    retro_cue_len=24,
    retro_tgt_len=24,
    eval_retro_tgt_len=16,
    reoccur_weight=6.0,
    boundary_len=16,
    boundary_weight=2.0,
    slot_bias=-3.5,
    stop_top_k=200,
    mem_dim=128,
    chunk_size=16,
    max_new_tokens=12,
    seed=1711,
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
    p_forward_2chunk=0.50,
    p_retro_2chunk=0.35,
    p_stream_3chunk=0.15,
    stage2_replay_prob=0.50,
    bootstrap_draws=10000,
    bootstrap_seed=171109,
    tiny=False,
)


def emit_atomic(path: Path, obj) -> str:
    data = (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return sha256(data).hexdigest()


def save_safetensors_atomic(tensors: dict, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    R.save_file(tensors, str(tmp))
    os.replace(tmp, path)
    return R.digest(path)


def norm_prefix(text: str, n: int = 128) -> str:
    return re.sub(r"\s+", "", text)[:n]


def is_punct_or_space_token(piece: str) -> bool:
    s = piece.strip()
    if not s:
        return True
    return all(not ch.isalnum() for ch in s)


def compute_reoccur_and_weights(
    write_ids: list[int],
    read_ids: list[int],
    stop_ids: set[int],
    reoccur_weight: float,
    boundary_len: int,
    boundary_weight: float,
) -> tuple[list[int], list[float]]:
    """Return per-target-token (len = len(read_ids)-1) reoccur flags and loss weights.

    Position k (0-indexed) corresponds to predicting read_ids[k + 1] from read_ids[:k + 1].
    A target token t = read_ids[k + 1] is a cross-chunk first-reoccurrence content token iff:
      1) t appeared in write_ids,
      2) t has NOT appeared in read_ids[:k + 1] (so local attention cannot copy it),
      3) t is NOT in train-only stop_ids (high-frequency function tokens & punctuation).
    """
    write_set = set(write_ids)
    seen_in_read = {read_ids[0]}
    reoccur = []
    weights = []
    for k in range(len(read_ids) - 1):
        tok = read_ids[k + 1]
        is_re = int((tok in write_set) and (tok not in seen_in_read) and (tok not in stop_ids))
        seen_in_read.add(tok)
        reoccur.append(is_re)
        w = 1.0
        if k < boundary_len:
            w = max(w, boundary_weight)
        if is_re:
            w = max(w, reoccur_weight)
        weights.append(w)
    return reoccur, weights


def pick_retro_span(
    write_ids: list[int],
    cue_len: int,
    tgt_len: int,
    stop_ids: set[int],
    rng: random.Random,
) -> tuple[int, list[int], list[int]]:
    """Sample a random (cue, target) span strictly inside write_ids, preferring content-rich targets."""
    max_start = len(write_ids) - cue_len - tgt_len
    min_start = min(16, max(0, max_start))
    if max_start <= min_start:
        s = 0
        return s, write_ids[s : s + cue_len], write_ids[s + cue_len : s + cue_len + tgt_len]
    best = None
    best_cnt = -1
    for _ in range(8):
        s = rng.randint(min_start, max_start)
        tgt = write_ids[s + cue_len : s + cue_len + tgt_len]
        cnt = sum(1 for t in tgt if t not in stop_ids)
        if cnt > best_cnt:
            best_cnt = cnt
            best = s
        if cnt >= max(4, tgt_len // 3):
            break
    s = best if best is not None else min_start
    return s, write_ids[s : s + cue_len], write_ids[s + cue_len : s + cue_len + tgt_len]


def _load_parquet_texts(path: Path, min_chars: int, limit_scan: int | None = None, is_wiki: bool = False):
    import pyarrow.parquet as pq

    cols = ["id", "title", "text"] if is_wiki else ["text"]
    tbl = pq.read_table(path, columns=cols)
    texts = tbl["text"].to_pylist()
    titles = tbl["title"].to_pylist() if is_wiki else [None] * len(texts)
    out = []
    for title, text in zip(titles, texts, strict=True):
        if not isinstance(text, str):
            continue
        t = text.strip()
        if len(t) < min_chars:
            continue
        if is_wiki and title:
            full = f"{title.strip()}\n{t}"
        else:
            full = t
        out.append((title.strip() if title else None, full))
        if limit_scan is not None and len(out) >= limit_scan:
            break
    return out


def prepare(root: Path, args) -> None:
    R.libraries()
    import pyarrow as pa  # noqa: F401

    c = {k: getattr(args, k) for k in DEFAULTS} | FIXED
    if c["batch_size"] % c["micro_batch_size"] != 0:
        raise ValueError("batch_size must be divisible by micro_batch_size")

    # Verify pinned upstream & base model & baseline 02b & sealed 09b episodes
    source = R.read(R.UPSTREAM.parent / "UPSTREAM_SOURCE.json")
    upstream = {
        entry["file"]: entry["sha256"]
        for entry in source["files"]
        if entry["file"] in ("memkv.py", "train.py", "data.py")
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
        raise ValueError(f"Unexpected Qwen3-1.7B geometry: {geometry}")
    if float(model_cfg.get("attention_dropout", 0.0)) != 0.0:
        raise ValueError("Expected attention_dropout == 0.0 on Qwen3-1.7B")

    ep_sha = R.digest(SEALED_09B_EPISODES)
    if ep_sha != SEALED_09B_EPISODES_SHA256:
        raise ValueError(f"Sealed 09b episodes SHA mismatch: {ep_sha}")
    base02b_sha = R.digest(BASELINE_02B_ADAPTER)
    if base02b_sha != BASELINE_02B_SHA256:
        raise ValueError(f"Baseline 02b adapter SHA mismatch: {base02b_sha}")

    for pth in [WIKI_TRAIN_SHARD, WIKI_EVAL_SHARD, FW_EVAL_SHARD, *FW_TRAIN_SHARDS]:
        if not pth.exists():
            raise FileNotFoundError(f"Missing cached open corpus shard: {pth}")

    root.mkdir(parents=True, exist_ok=False)
    (root / "private").mkdir()
    (root / "cold_input").mkdir()
    (root / "checkpoints").mkdir()

    tok = R.AutoTokenizer.from_pretrained(str(R.MODEL), local_files_only=True)
    rng = random.Random(c["seed"])
    min_need_tok = max(c["write_len"] + c["read_len"], c["stream_chunk_len"] * 3)

    # 1. Load & sample strictly disjoint open-domain train and eval articles
    print("[prepare] Loading cached Chinese Wikipedia & FineWeb-Edu-Chinese 4_5 shards...", flush=True)
    wiki_tr_raw = _load_parquet_texts(WIKI_TRAIN_SHARD, min_chars=850, is_wiki=True)
    wiki_ev_raw = _load_parquet_texts(WIKI_EVAL_SHARD, min_chars=850, is_wiki=True)
    fw_tr_raw = []
    for sh in FW_TRAIN_SHARDS:
        fw_tr_raw.extend(_load_parquet_texts(sh, min_chars=850, is_wiki=False))
    fw_ev_raw = _load_parquet_texts(FW_EVAL_SHARD, min_chars=850, is_wiki=False)

    rng.shuffle(wiki_tr_raw)
    rng.shuffle(wiki_ev_raw)
    rng.shuffle(fw_tr_raw)
    rng.shuffle(fw_ev_raw)

    # First reserve eval articles cleanly so zero prefix/title ever enters train
    eval_titles = set()
    eval_prefixes = set()
    eval_articles = []

    def collect_docs(raw_list, target_n, source_name, forbidden_titles, forbidden_prefixes, is_eval=False):
        collected = []
        for title, text in raw_list:
            if len(collected) >= target_n:
                break
            pref = norm_prefix(text, 128)
            if not pref or pref in forbidden_prefixes:
                continue
            if title and title in forbidden_titles:
                continue
            ids = tok(text, add_special_tokens=False)["input_ids"]
            if len(ids) < min_need_tok:
                continue
            # Require decent Chinese character ratio (>= 0.45) to avoid code/table dumps
            zh_chars = sum(1 for ch in text[:600] if "\u4e00" <= ch <= "\u9fff")
            if zh_chars / max(1, min(len(text), 600)) < 0.45:
                continue
            forbidden_prefixes.add(pref)
            if title:
                forbidden_titles.add(title)
            collected.append(
                dict(
                    source=source_name,
                    title=title or f"{source_name}_{len(collected)}",
                    prefix128=pref,
                    ids=ids[: min_need_tok + 128],
                    n_tokens=len(ids),
                )
            )
            if is_eval:
                eval_prefixes.add(pref)
                if title:
                    eval_titles.add(title)
        if len(collected) < target_n:
            raise RuntimeError(f"Insufficient docs for {source_name}: got {len(collected)} < {target_n}")
        return collected

    seen_titles = set()
    seen_prefixes = set()
    eval_wiki = collect_docs(wiki_ev_raw, c["eval_wiki_docs"], "wiki_zh_eval", seen_titles, seen_prefixes, is_eval=True)
    eval_fw = collect_docs(fw_ev_raw, c["eval_fw_docs"], "fw_zh_eval", seen_titles, seen_prefixes, is_eval=True)
    eval_articles = eval_wiki + eval_fw
    # Also collect a disjoint small dev set (from remaining eval shards, distinct from eval_articles & train!)
    dev_wiki = collect_docs(wiki_ev_raw, c["dev_docs"] // 2, "wiki_zh_dev", seen_titles, seen_prefixes, is_eval=True)
    dev_fw = collect_docs(fw_ev_raw, c["dev_docs"] - len(dev_wiki), "fw_zh_dev", seen_titles, seen_prefixes, is_eval=True)
    dev_articles = dev_wiki + dev_fw

    train_wiki = collect_docs(wiki_tr_raw, c["train_wiki_docs"], "wiki_zh_train", seen_titles, seen_prefixes)
    train_fw = collect_docs(fw_tr_raw, c["train_fw_docs"], "fw_zh_train", seen_titles, seen_prefixes)
    train_docs = train_wiki + train_fw
    rng.shuffle(train_docs)

    # Leakage sanity check between train & eval/dev
    tr_pref = {d["prefix128"] for d in train_docs}
    tr_titles = {d["title"] for d in train_docs if d["source"].startswith("wiki")}
    ev_pref = {d["prefix128"] for d in eval_articles + dev_articles}
    ev_titles = {d["title"] for d in eval_articles + dev_articles if d["source"].startswith("wiki")}
    overlap_pref = len(tr_pref & ev_pref)
    overlap_title = len(tr_titles & ev_titles)
    if overlap_pref != 0 or overlap_title != 0:
        raise RuntimeError(f"Train/Eval corpus overlap detected: pref={overlap_pref}, title={overlap_title}")

    # 2. Compute train-only stop_token_ids (top-K frequent tokens + punctuation/whitespace tokens)
    tok_counts = Counter()
    for d in train_docs:
        tok_counts.update(d["ids"][: c["write_len"] + c["read_len"]])
    stop_ids = {tid for tid, _ in tok_counts.most_common(c["stop_top_k"])}
    for tid, _ in tok_counts.items():
        piece = tok.decode([tid], skip_special_tokens=False)
        if is_punct_or_space_token(piece):
            stop_ids.add(tid)
    stop_ids_sorted = sorted(stop_ids)
    stop_set = set(stop_ids_sorted)

    # 3. Build deterministic held-out article eval specs & dev specs
    eval_rng = random.Random(c["seed"] + 901)

    def build_article_eval_items(articles, stream3_cap):
        items = []
        for idx, doc in enumerate(articles):
            ids = doc["ids"]
            w2 = ids[: c["write_len"]]
            r2 = ids[c["write_len"] : c["write_len"] + c["read_len"]]
            re_mask, _ = compute_reoccur_and_weights(
                w2, r2, stop_set, c["reoccur_weight"], c["boundary_len"], c["boundary_weight"]
            )
            _, cue, tgt = pick_retro_span(w2, c["retro_cue_len"], c["eval_retro_tgt_len"], stop_set, eval_rng)
            item = dict(
                aid=idx,
                source=doc["source"],
                title=doc["title"],
                write2=w2,
                read2=r2,
                reoccur_mask2=re_mask,
                reoccur_count2=int(sum(re_mask)),
                retro_cue=cue,
                retro_tgt=tgt,
            )
            if idx < stream3_cap and len(ids) >= c["stream_chunk_len"] * 3:
                sc = c["stream_chunk_len"]
                c1, c2, c3 = ids[:sc], ids[sc : 2 * sc], ids[2 * sc : 3 * sc]
                re3, _ = compute_reoccur_and_weights(
                    c1 + c2, c3, stop_set, c["reoccur_weight"], c["boundary_len"], c["boundary_weight"]
                )
                _, c1_cue, c1_tgt = pick_retro_span(c1, c["retro_cue_len"], c["eval_retro_tgt_len"], stop_set, eval_rng)
                item["stream3"] = dict(
                    chunk1=c1,
                    chunk2=c2,
                    chunk3=c3,
                    reoccur_mask3=re3,
                    reoccur_count3=int(sum(re3)),
                    c1_retro_cue=c1_cue,
                    c1_retro_tgt=c1_tgt,
                )
            items.append(item)
        return items

    # Interleave wiki and fw so stream3_eval_docs covers 50% wiki + 50% fw
    interleaved_eval = []
    for a, b in zip(eval_wiki, eval_fw, strict=True):
        interleaved_eval.extend([a, b])
    article_eval = build_article_eval_items(interleaved_eval, c["stream3_eval_docs"])
    article_dev = build_article_eval_items(dev_articles, 0)

    # 4. Extract sealed QA transfer banks verbatim from 1.7B-09b episodes.json
    raw_eps = R.read(SEALED_09B_EPISODES)
    qa_streams = []  # list of dict(sid, bank, pair, side, key, turns, donor_sid)
    qa_queries_cold = []  # list of dict(qid, sid, bank, pair, side, key, shape, question)
    qa_truth = []  # list of dict(qid, sid, donor_sid, bank, pair, side, key, shape, gold, donor_gold)

    def add_bank_episodes(bank_name: str, eps_list: list[dict], out_bank_label: str):
        # Group episodes by pair -> {0: ep0, 1: ep1}
        by_pair = defaultdict(dict)
        for ep in eps_list:
            by_pair[ep["pair"]][ep["side"]] = ep
        for pair_id in sorted(by_pair.keys()):
            sides = by_pair[pair_id]
            if 0 not in sides or 1 not in sides:
                raise ValueError(f"Incomplete mirror pair {pair_id} in {bank_name}")
            ep0, ep1 = sides[0], sides[1]
            # Identify unique slot keys queried in this pair (preserve order)
            keys = list(dict.fromkeys(q["key"] for q in ep0["questions"]))
            for slot_key in keys:
                sid0 = len(qa_streams)
                sid1 = sid0 + 1
                for side_i, ep, sid, dsid in ((0, ep0, sid0, sid1), (1, ep1, sid1, sid0)):
                    if len(keys) == 1 and slot_key == "默认":
                        turns = list(ep["turns"])
                    else:
                        turns = [t for t, w in zip(ep["turns"], ep["writes"], strict=True) if w == slot_key]
                    if not turns:
                        raise ValueError(f"Empty turns for {bank_name} pair={pair_id} key={slot_key}")
                    qa_streams.append(
                        dict(
                            sid=sid,
                            donor_sid=dsid,
                            bank=out_bank_label,
                            pair=pair_id,
                            side=side_i,
                            key=slot_key,
                            turns=turns,
                        )
                    )
                qs0 = [q for q in ep0["questions"] if q["key"] == slot_key]
                qs1 = [q for q in ep1["questions"] if q["key"] == slot_key]
                if len(qs0) != len(qs1):
                    raise ValueError(f"Mismatched question count in mirror pair {pair_id} {bank_name}")
                for q0, q1 in zip(qs0, qs1, strict=True):
                    for side_i, q_self, q_other, sid, dsid in (
                        (0, q0, q1, sid0, sid1),
                        (1, q1, q0, sid1, sid0),
                    ):
                        qid = len(qa_queries_cold)
                        qa_queries_cold.append(
                            dict(
                                qid=qid,
                                sid=sid,
                                donor_sid=dsid,
                                bank=out_bank_label,
                                pair=pair_id,
                                side=side_i,
                                key=slot_key,
                                shape=q_self.get("shape", "steady"),
                                question=q_self["question"],
                            )
                        )
                        qa_truth.append(
                            dict(
                                qid=qid,
                                sid=sid,
                                donor_sid=dsid,
                                bank=out_bank_label,
                                pair=pair_id,
                                side=side_i,
                                key=slot_key,
                                shape=q_self.get("shape", "steady"),
                                gold=q_self["gold"],
                                donor_gold=q_other["gold"],
                            )
                        )

    for bank_name in OPEN_QA_BANKS:
        eps_b = [e for e in raw_eps if e["bank"] == bank_name]
        add_bank_episodes(bank_name, eps_b, bank_name)

    # Balanced anchor slice of suite_a (6 mirror pairs per (task, shape) -> 72 eps = 120 Qs, all 6 shapes!)
    suite_a_eps = [e for e in raw_eps if e["bank"] == "suite_a"]
    by_bucket = defaultdict(list)
    for e in suite_a_eps:
        q0 = e["questions"][0]
        task_tag = "trust" if "采信" in q0["question"] else "habit"
        shape_tag = q0.get("shape", "steady")
        by_bucket[(task_tag, shape_tag)].append(e)
    anchor_eps = []
    for bucket_key in sorted(by_bucket.keys()):
        b_eps = by_bucket[bucket_key]
        pair_ids = sorted({e["pair"] for e in b_eps})[: c["suite_a_pairs_per_shape"]]
        anchor_eps.extend([e for e in b_eps if e["pair"] in set(pair_ids)])
    add_bank_episodes("suite_a", anchor_eps, ANCHOR_QA_BANK)

    # Zero-leakage check: confirm no QA turn sentence appears verbatim in train_docs
    qa_turn_snips = {t.strip() for s in qa_streams for t in s["turns"] if len(t.strip()) >= 12}
    # Check via prefix of decoded train sample (fast check on raw text pool)
    train_raw_hits = 0
    for _, text in wiki_tr_raw[:2000]:
        for snip in qa_turn_snips:
            if snip in text:
                train_raw_hits += 1
    if train_raw_hits != 0:
        raise RuntimeError(f"Unexpected QA text overlap in open corpus: {train_raw_hits}")

    # Save train tokenized docs in compact binary JSONL (token IDs only, super fast loading!)
    train_path = root / "private" / "train_open_docs.jsonl"
    with train_path.open("x", encoding="utf-8") as f:
        for doc in train_docs:
            f.write(json.dumps({"source": doc["source"], "ids": doc["ids"]}, separators=(",", ":")) + "\n")

    # Separate cold_input vs private cleanly:
    # - cold_input/article_eval_spec.json holds ONLY the read-side tokens/masks (and metadata), NOT chunk1 text!
    # - private/article_eval_write.json holds the chunk1/chunk2 write tokens (used ONLY by cold-write!).
    # - cold_input/qa_queries.json holds ONLY questions (no golds!), private/qa_streams.json holds write turns,
    #   private/qa_truth.json holds golds (blocked by sys.addaudithook in cold-read!).
    article_write = []
    article_read_spec = []
    for it in article_eval:
        w_rec = dict(aid=it["aid"], source=it["source"], write2=it["write2"])
        r_rec = dict(
            aid=it["aid"],
            source=it["source"],
            read2=it["read2"],
            reoccur_mask2=it["reoccur_mask2"],
            reoccur_count2=it["reoccur_count2"],
            retro_cue=it["retro_cue"],
            retro_tgt=it["retro_tgt"],
        )
        if "stream3" in it:
            w_rec["stream3_c1"] = it["stream3"]["chunk1"]
            w_rec["stream3_c2"] = it["stream3"]["chunk2"]
            r_rec["stream3"] = dict(
                chunk3=it["stream3"]["chunk3"],
                reoccur_mask3=it["stream3"]["reoccur_mask3"],
                reoccur_count3=it["stream3"]["reoccur_count3"],
                c1_retro_cue=it["stream3"]["c1_retro_cue"],
                c1_retro_tgt=it["stream3"]["c1_retro_tgt"],
            )
        article_write.append(w_rec)
        article_read_spec.append(r_rec)

    bank_counts = Counter(q["bank"] for q in qa_queries_cold)
    protocol = dict(
        experiment="1.7B-11",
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
        baseline_02b_adapter=str(BASELINE_02B_ADAPTER),
        baseline_02b_sha256=base02b_sha,
        scripts=R.hashes(
            ROOT,
            [
                Path(__file__).resolve(),
                ROOT / "tools" / "audit_memkv_open_pretrain_11.py",
                ROOT / "tools" / "memkv_repro.py",
                ROOT / "tools" / "memkv_stream_behavior_02b.py",
            ],
        ),
        software={k: version(k) for k in ("torch", "transformers", "safetensors", "numpy", "pyarrow")},
        corpora=dict(
            wiki_train_shard=WIKI_TRAIN_SHARD.name,
            wiki_eval_shard=WIKI_EVAL_SHARD.name,
            fw_train_shards=[p.name for p in FW_TRAIN_SHARDS],
            fw_eval_shard=FW_EVAL_SHARD.name,
            n_train_docs=len(train_docs),
            n_train_wiki=len(train_wiki),
            n_train_fw=len(train_fw),
            n_eval_articles=len(article_eval),
            n_stream3_eval=c["stream3_eval_docs"],
            n_dev_articles=len(article_dev),
            mean_reoccur_tokens_eval=round(sum(x["reoccur_count2"] for x in article_eval) / len(article_eval), 2),
            n_stop_token_ids=len(stop_ids_sorted),
            train_eval_prefix_overlap=overlap_pref,
            train_eval_title_overlap=overlap_title,
            train_qa_raw_hits=train_raw_hits,
        ),
        qa_counts=dict(streams=len(qa_streams), queries=len(qa_queries_cold), by_bank=dict(sorted(bank_counts.items()))),
        adapters=list(ADAPTER_KEYS),
        conditions=list(CONDITIONS),
        gates=dict(
            no_slot_diff=0.0,
            grad_ckpt_forward_max_abs=0.0,
            grad_ckpt_grad_max_abs=2e-3,
            hot_cold_article_nll_max_abs=1e-4,
            hot_cold_qa_token_parity=1.0,
            private_open_blocked=True,
        ),
    )

    files_to_emit = {
        "protocol.json": protocol,
        "private/stop_token_ids.json": stop_ids_sorted,
        "private/dev_articles.json": article_dev,
        "private/article_eval_write.json": article_write,
        "cold_input/article_eval_spec.json": article_read_spec,
        "private/qa_streams.json": qa_streams,
        "cold_input/qa_queries.json": qa_queries_cold,
        "private/qa_truth.json": qa_truth,
    }
    for rel, obj in files_to_emit.items():
        R.emit(root / rel, obj)
    manifest_paths = [root / rel for rel in files_to_emit] + [train_path]
    R.emit(root / "inputs.json", R.hashes(root, manifest_paths))
    R.emit(root / "prepare.manifest.json", dict(phase="prepare", pid=os.getpid()))
    print(
        f"[prepare] Done: train_docs={len(train_docs)} (wiki={len(train_wiki)}, fw={len(train_fw)}), "
        f"eval_articles={len(article_eval)} (mean reoccur={protocol['corpora']['mean_reoccur_tokens_eval']}/doc), "
        f"qa_queries={len(qa_queries_cold)} ({dict(sorted(bank_counts.items()))})",
        flush=True,
    )


def _load_model_with_memkv(p: dict, enable_grad_ckpt: bool = False):
    model, tok, mm = R.load_model(p, True)
    if enable_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, tok, mm


def _weighted_lm_loss(logits, ids, weights_tensor):
    """logits: [B, T, V], ids: [B, T], weights_tensor: [B, T-1] >= 0."""
    torch = R.torch
    shift_logits = logits[:, :-1, :].float()
    shift_labels = ids[:, 1:]
    per_tok = torch.nn.functional.cross_entropy(
        shift_logits.transpose(1, 2), shift_labels, reduction="none"
    )
    w = weights_tensor.float()
    denom = w.sum(dim=1).clamp(min=1.0)
    return (per_tok * w).sum(dim=1) / denom


def _eval_articles_inline(mm, dev_items, c, device):
    """Quick in-training dev check on 32 disjoint held-out articles (Correct vs Donor vs Zero)."""
    torch = R.torch
    mm.model.eval()
    bs = c["eval_batch_size"]
    agg = {k: defaultdict(list) for k in ("correct", "donor", "zero")}
    masses = defaultdict(list)
    with torch.no_grad():
        for _, batch in R.batches(dev_items, bs):
            w_ids = torch.tensor([x["write2"] for x in batch], dtype=torch.long, device=device)
            w_mask = torch.ones_like(w_ids)
            states = mm.write(w_ids, w_mask)
            r_ids = torch.tensor([x["read2"] for x in batch], dtype=torch.long, device=device)
            r_mask = torch.ones_like(r_ids)
            rc_ids = torch.tensor([x["retro_cue"] + x["retro_tgt"] for x in batch], dtype=torch.long, device=device)
            rc_mask = torch.ones_like(rc_ids)
            cue_len = c["retro_cue_len"]

            for cond, st in (("correct", states), ("donor", R.M.roll_states(states, 1)), ("zero", None)):
                mm.set_slots(st)
                out = mm.model(input_ids=r_ids, attention_mask=r_mask, use_cache=False)
                if cond == "correct":
                    for lyr, val in mm.mem_mass().items():
                        masses[str(lyr)].append(val)
                per_tok = torch.nn.functional.cross_entropy(
                    out.logits[:, :-1].float().transpose(1, 2), r_ids[:, 1:], reduction="none"
                ).cpu()
                for row_nll, item in zip(per_tok, batch, strict=True):
                    agg[cond]["overall"].append(float(row_nll.mean()))
                    agg[cond]["bound16"].append(float(row_nll[: c["boundary_len"]].mean()))
                    rm = [i for i, flag in enumerate(item["reoccur_mask2"]) if flag]
                    if rm:
                        agg[cond]["reoccur"].append(float(row_nll[rm].mean()))

                out_r = mm.model(input_ids=rc_ids, attention_mask=rc_mask, use_cache=False,
                                 logits_to_keep=c["eval_retro_tgt_len"] + 1)
                nll_r = torch.nn.functional.cross_entropy(
                    out_r.logits[:, :-1].float().transpose(1, 2), rc_ids[:, cue_len:], reduction="none"
                ).mean(dim=1).cpu()
                agg[cond]["retro"].extend(nll_r.tolist())
    B.release(mm)
    res = {}
    for cond in ("correct", "donor", "zero"):
        res[cond] = {k: round(sum(v) / max(1, len(v)), 5) for k, v in agg[cond].items()}
    res["mem_mass"] = {k: round(sum(v) / max(1, len(v)), 4) for k, v in masses.items()}
    return res


def _verify_parity_gates(model, mm, sample_docs, stop_set, c, device):
    """Check (1) no_slot_diff == 0.0 and (2) gradient_checkpointing forward & grad parity."""
    torch = R.torch
    w_ids = torch.tensor([d["ids"][:64] for d in sample_docs[:2]], dtype=torch.long, device=device)
    r_ids = torch.tensor([d["ids"][64:128] for d in sample_docs[:2]], dtype=torch.long, device=device)
    mask = torch.ones_like(w_ids)
    # 1. No-slot exact parity vs eager
    model.eval()
    with torch.no_grad():
        mm.set_slots(None)
        hooked = model(input_ids=r_ids, attention_mask=mask, use_cache=False).logits
        old = model.config._attn_implementation
        model.config._attn_implementation = "eager"
        try:
            bare = model(input_ids=r_ids, attention_mask=mask, use_cache=False).logits
        finally:
            model.config._attn_implementation = old
        no_slot_diff = float((hooked.float() - bare.float()).abs().max())

    # 2. Gradient checkpointing parity (forward & adapter grads)
    # Put non-zero w_k_out briefly? Keep actual init (w_v_out & w_q non-zero so gradients flow through everything!)
    def run_pass(use_ckpt: bool):
        for p_ in mm.parameters():
            p_.grad = None
        if use_ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.train()
        else:
            model.gradient_checkpointing_disable()
            model.eval()
        states = mm.write(w_ids, mask)
        mm.set_slots(states)
        out = model(input_ids=r_ids, attention_mask=mask, use_cache=False)
        w = torch.ones((2, r_ids.shape[1] - 1), device=device)
        loss = _weighted_lm_loss(out.logits, r_ids, w).mean()
        loss.backward()
        grads = {n: p_.grad.detach().float().clone() for n, p_ in mm.adapters.named_parameters() if p_.grad is not None}
        logits_out = out.logits.detach().float().clone()
        B.release(mm)
        return logits_out, grads

    l_no, g_no = run_pass(False)
    l_ck, g_ck = run_pass(True)
    fwd_diff = float((l_no - l_ck).abs().max())
    grad_diff = max(float((g_no[k] - g_ck[k]).abs().max()) for k in g_no)
    for p_ in mm.parameters():
        p_.grad = None
    model.eval()
    return dict(no_slot_diff=no_slot_diff, grad_ckpt_forward_max_abs=fwd_diff, grad_ckpt_grad_max_abs=grad_diff)


def _sample_open_microbatch(train_docs, stop_set, c, rng, device):
    """Sample one micro-batch of self-supervised open-domain task (forward_2chunk / retro_2chunk / stream_3chunk)."""
    torch = R.torch
    mb = c["micro_batch_size"]
    u = rng.random()
    if u < c["p_forward_2chunk"]:
        mode = "forward_2chunk"
        w_len, r_len = c["write_len"], c["read_len"]
        w_list, r_list, wt_list = [], [], []
        for _ in range(mb):
            ids = train_docs[rng.randrange(len(train_docs))]["ids"]
            max_off = max(0, len(ids) - (w_len + r_len))
            off = rng.randint(0, max_off) if max_off > 0 else 0
            w = ids[off : off + w_len]
            r = ids[off + w_len : off + w_len + r_len]
            _, wt = compute_reoccur_and_weights(
                w, r, stop_set, c["reoccur_weight"], c["boundary_len"], c["boundary_weight"]
            )
            w_list.append(w)
            r_list.append(r)
            wt_list.append(wt)
        return (
            mode,
            [torch.tensor(w_list, dtype=torch.long, device=device)],
            torch.tensor(r_list, dtype=torch.long, device=device),
            torch.tensor(wt_list, dtype=torch.float32, device=device),
        )

    if u < c["p_forward_2chunk"] + c["p_retro_2chunk"]:
        mode = "retro_2chunk"
        w_len = c["write_len"]
        cue_len, tgt_len = c["retro_cue_len"], c["retro_tgt_len"]
        w_list, r_list, wt_list = [], [], []
        for _ in range(mb):
            ids = train_docs[rng.randrange(len(train_docs))]["ids"]
            max_off = max(0, len(ids) - w_len)
            off = rng.randint(0, max_off) if max_off > 0 else 0
            w = ids[off : off + w_len]
            _, cue, tgt = pick_retro_span(w, cue_len, tgt_len, stop_set, rng)
            r = cue + tgt
            wt = [0.0] * (cue_len - 1) + [1.0] * tgt_len
            w_list.append(w)
            r_list.append(r)
            wt_list.append(wt)
        return (
            mode,
            [torch.tensor(w_list, dtype=torch.long, device=device)],
            torch.tensor(r_list, dtype=torch.long, device=device),
            torch.tensor(wt_list, dtype=torch.float32, device=device),
        )

    # 3-chunk streaming: write chunk1 -> advance chunk2 -> 50% forward chunk3 / 50% retro from chunk1
    sc = c["stream_chunk_len"]
    do_retro = rng.random() < 0.5
    mode = "stream3_retro" if do_retro else "stream3_fwd"
    c1_list, c2_list, r_list, wt_list = [], [], [], []
    cue_len, tgt_len = c["retro_cue_len"], c["retro_tgt_len"]
    for _ in range(mb):
        ids = train_docs[rng.randrange(len(train_docs))]["ids"]
        max_off = max(0, len(ids) - sc * 3)
        off = rng.randint(0, max_off) if max_off > 0 else 0
        c1 = ids[off : off + sc]
        c2 = ids[off + sc : off + 2 * sc]
        c1_list.append(c1)
        c2_list.append(c2)
        if do_retro:
            _, cue, tgt = pick_retro_span(c1, cue_len, tgt_len, stop_set, rng)
            r_list.append(cue + tgt)
            wt_list.append([0.0] * (cue_len - 1) + [1.0] * tgt_len)
        else:
            c3 = ids[off + 2 * sc : off + 3 * sc]
            _, wt = compute_reoccur_and_weights(
                c1 + c2, c3, stop_set, c["reoccur_weight"], c["boundary_len"], c["boundary_weight"]
            )
            r_list.append(c3)
            wt_list.append(wt)
    return (
        mode,
        [
            torch.tensor(c1_list, dtype=torch.long, device=device),
            torch.tensor(c2_list, dtype=torch.long, device=device),
        ],
        torch.tensor(r_list, dtype=torch.long, device=device),
        torch.tensor(wt_list, dtype=torch.float32, device=device),
    )


def _write_chunks_differentiable(mm, chunk_tensors: list):
    """Write 1 or 2 chunks sequentially with zero cross-chunk KV (exact streaming delta-rule)."""
    torch = R.torch
    mm.model.eval()
    states = None
    for ch_ids in chunk_tensors:
        mask = torch.ones_like(ch_ids)
        mm.set_slots(None)
        for ctx in mm.contexts.values():
            ctx.capture = True
            ctx.captured = None
        try:
            with torch.no_grad():
                mm.model.model(input_ids=ch_ids, attention_mask=mask, use_cache=False)
            hidden = {lyr: ctx.captured for lyr, ctx in mm.contexts.items()}
        finally:
            for ctx in mm.contexts.values():
                ctx.capture = False
                ctx.captured = None
                ctx.q_unrot = None
        states = B.advance(mm, hidden, mask.bool(), states)
    return states


def _lr_cosine(step: int, total_steps: int, base_lr: float, warmup: int, min_ratio: float = 0.1) -> float:
    if step <= warmup:
        return base_lr * step / max(1, warmup)
    prog = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def _load_train_docs(root: Path) -> list[dict]:
    docs = []
    with (root / "private" / "train_open_docs.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            docs.append(json.loads(line))
    return docs


def train_pretrain(root: Path, resume: bool = False) -> None:
    R.libraries()
    torch = R.torch
    p = R.read(root / "protocol.json")
    c = p["config"]
    device = torch.device(c["device"])
    random.seed(c["seed"])
    torch.manual_seed(c["seed"])

    info = dict(phase="train-pretrain", pid=os.getpid(), model_load={}, eval=[], spans=[])
    with R.timing(device, info["model_load"]):
        model, tok, mm = _load_model_with_memkv(p, enable_grad_ckpt=True)
    info.update(layers=mm.layer_ids, adapter_params=mm.num_parameters(), base_before=R.frozen_digest(model))

    train_docs = _load_train_docs(root)
    stop_set = set(R.read(root / "private" / "stop_token_ids.json"))
    dev_items = R.read(root / "private" / "dev_articles.json")

    gates = _verify_parity_gates(model, mm, train_docs[:2], stop_set, c, device)
    info["parity_gates"] = gates
    if gates["no_slot_diff"] > p["gates"]["no_slot_diff"]:
        raise RuntimeError(f"no_slot_diff gate failed: {gates}")
    if gates["grad_ckpt_forward_max_abs"] > p["gates"]["grad_ckpt_forward_max_abs"]:
        raise RuntimeError(f"grad_ckpt_forward gate failed: {gates}")
    if gates["grad_ckpt_grad_max_abs"] > p["gates"]["grad_ckpt_grad_max_abs"]:
        raise RuntimeError(f"grad_ckpt_grad gate failed: {gates}")
    print(f"[train-pretrain] Parity gates PASS: {gates}", flush=True)

    # Enable gradient checkpointing for training read passes
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    params = list(mm.parameters())
    opt = torch.optim.AdamW(params, lr=c["stage1_lr"], betas=(0.9, 0.98), weight_decay=c["weight_decay"])
    rng = random.Random(c["seed"] + 101)
    start_step = 0

    ckpt_dir = root / "checkpoints" / "stage1"
    latest_ptr = ckpt_dir / "latest.txt"
    if resume and latest_ptr.exists():
        step_dir = ckpt_dir / latest_ptr.read_text(encoding="utf-8").strip()
        mm.load_state_dict(R.load_file(str(step_dir / "adapter.safetensors"), device=str(device)))
        meta = R.read(step_dir / "meta.json")
        opt.load_state_dict(torch.load(step_dir / "opt.pt", map_location=device, weights_only=True))
        start_step = int(meta["step"])
        rng = random.Random(c["seed"] + 101 + start_step)
        print(f"[train-pretrain] Resumed from step {start_step}", flush=True)

    stop_requested = False

    def _on_sigterm(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"[train-pretrain] Received signal {signum}; will checkpoint and exit cleanly.", flush=True)

    signal.signal(signal.SIGTERM, _on_sigterm)

    def save_ckpt(step_idx: int):
        sdir = ckpt_dir / f"step_{step_idx:07d}"
        sdir.mkdir(parents=True, exist_ok=True)
        save_safetensors_atomic({k: v.detach().cpu() for k, v in mm.state_dict().items()}, sdir / "adapter.safetensors")
        tmp_opt = sdir / f"opt.pt.tmp.{os.getpid()}"
        torch.save(opt.state_dict(), tmp_opt)
        os.replace(tmp_opt, sdir / "opt.pt")
        emit_atomic(sdir / "meta.json", dict(step=step_idx))
        tmp_ptr = latest_ptr.with_suffix(f".tmp.{os.getpid()}")
        tmp_ptr.write_text(f"step_{step_idx:07d}\n", encoding="utf-8")
        os.replace(tmp_ptr, latest_ptr)

    accum = c["batch_size"] // c["micro_batch_size"]
    log_path = root / "stage1_train_log.jsonl"
    mode_counts = Counter()

    def eval_and_log(step_idx: int, log_f):
        ev = dict(event="eval", step=step_idx)
        with R.timing(device, ev):
            ev["dev"] = _eval_articles_inline(mm, dev_items, c, device)
        d_c = ev["dev"]["correct"]
        d_d = ev["dev"]["donor"]
        d_z = ev["dev"]["zero"]
        ev["deltas"] = {
            k: round(d_d[k] - d_c[k], 5) for k in ("overall", "bound16", "reoccur", "retro")
        }
        ev["deltas_vs_zero"] = {
            k: round(d_z[k] - d_c[k], 5) for k in ("overall", "bound16", "reoccur", "retro")
        }
        log_f.write(json.dumps(ev, allow_nan=False) + "\n")
        log_f.flush()
        info["eval"].append(ev)
        print(
            f"[stage1 step={step_idx:4d}] dev overall={d_c['overall']:.3f} (d-c={ev['deltas']['overall']:+.3f}) | "
            f"reoccur={d_c['reoccur']:.3f} (d-c={ev['deltas']['reoccur']:+.3f}, z-c={ev['deltas_vs_zero']['reoccur']:+.3f}) | "
            f"retro={d_c['retro']:.3f} (d-c={ev['deltas']['retro']:+.3f}) | mass15={ev['dev']['mem_mass'].get('15', 0):.3f}",
            flush=True,
        )

    with log_path.open("a" if resume else "x", encoding="utf-8") as log_f:
        if start_step == 0:
            eval_and_log(0, log_f)

        step = start_step
        span_start = start_step + 1
        span_t0 = perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        span_losses = []

        while step < c["stage1_steps"]:
            step += 1
            lr = _lr_cosine(step, c["stage1_steps"], c["stage1_lr"], c["stage1_warmup"])
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(accum):
                mode, w_chunks, r_ids, wt = _sample_open_microbatch(train_docs, stop_set, c, rng, device)
                mode_counts[mode] += 1
                states = _write_chunks_differentiable(mm, w_chunks)
                mm.set_slots(states)
                model.train()
                r_mask = torch.ones_like(r_ids)
                out = model(input_ids=r_ids, attention_mask=r_mask, use_cache=False)
                loss = _weighted_lm_loss(out.logits, r_ids, wt).mean() / accum
                loss.backward()
                step_loss += float(loss.detach())
                B.release(mm)
            torch.nn.utils.clip_grad_norm_(params, c["grad_clip"])
            opt.step()
            span_losses.append(step_loss)

            if stop_requested:
                save_ckpt(step)
                raise SystemExit(143)

            if step % c["ckpt_every"] == 0 or step == c["stage1_steps"]:
                save_ckpt(step)

            if step % c["eval_every"] == 0 or step == c["stage1_steps"]:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                span_sec = perf_counter() - span_t0
                span_rec = dict(
                    event="span",
                    first=span_start,
                    last=step,
                    seconds=round(span_sec, 3),
                    sec_per_step=round(span_sec / max(1, step - span_start + 1), 4),
                    mean_loss=round(sum(span_losses) / max(1, len(span_losses)), 5),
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
                    f"[stage1 span {span_start}..{step}] {span_rec['sec_per_step']:.2f}s/step "
                    f"loss={span_rec['mean_loss']:.4f} vram={span_rec['peak_alloc_gib']:.2f}/{span_rec['peak_resv_gib']:.2f}GiB",
                    flush=True,
                )
                eval_and_log(step, log_f)
                span_start = step + 1
                span_t0 = perf_counter()
                span_losses = []
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

    model.eval()
    info["base_after"] = R.frozen_digest(model)
    if info["base_after"] != info["base_before"]:
        raise RuntimeError("Frozen base model changed during Stage-1 pretraining!")
    info["mode_counts"] = dict(mode_counts)
    out_adapter = root / "cold_input" / "adapter_stage1.safetensors"
    info["adapter_sha256"] = save_safetensors_atomic(
        {k: v.detach().cpu() for k, v in mm.state_dict().items()}, out_adapter
    )
    R.emit(root / "stage1_summary.json", info)
    R.emit(root / "train-pretrain.manifest.json", dict(phase="train-pretrain", pid=os.getpid(), adapter_sha256=info["adapter_sha256"]))
    print(f"[train-pretrain] Saved {out_adapter.name} sha256={info['adapter_sha256'][:16]}", flush=True)


def train_stage2(root: Path) -> None:
    """Stage-2 controlled transfer: init from Stage-1 open-domain MemKV, train 50% narrow 02b + 50% open replay."""
    R.libraries()
    torch = R.torch
    p = R.read(root / "protocol.json")
    c = p["config"]
    device = torch.device(c["device"])
    random.seed(c["seed"] + 2)
    torch.manual_seed(c["seed"] + 2)

    s1_path = root / "cold_input" / "adapter_stage1.safetensors"
    if not s1_path.exists():
        raise FileNotFoundError(f"Missing Stage-1 adapter: {s1_path}")

    info = dict(phase="train-stage2", pid=os.getpid(), init_adapter_sha256=R.digest(s1_path), model_load={}, eval=[], spans=[])
    with R.timing(device, info["model_load"]):
        model, tok, mm = _load_model_with_memkv(p, enable_grad_ckpt=True)
    mm.load_state_dict(R.load_file(str(s1_path), device=str(device)))
    info.update(layers=mm.layer_ids, adapter_params=mm.num_parameters(), base_before=R.frozen_digest(model))

    # Narrow 02b training pool (strictly ONLY 02b's 6 original topics + trust, ZERO unseen B1/B2/B4/S5 topics!)
    b_cfg = dict(B.DEFAULTS) | dict(B.FIXED)
    b_cfg["train_pool"] = 12000
    narrow_pool = B.material(b_cfg, train=True)
    # Verify zero overlap with unseen open topics
    narrow_topics = {t for ep in narrow_pool for t in ep["topics"] if t is not None}
    assert narrow_topics <= set(B.TOPICS.keys()), f"Unexpected topic in narrow_pool: {narrow_topics}"
    info["narrow_pool_size"] = len(narrow_pool)
    info["narrow_topics"] = sorted(narrow_topics)

    train_docs = _load_train_docs(root)
    stop_set = set(R.read(root / "private" / "stop_token_ids.json"))
    dev_items = R.read(root / "private" / "dev_articles.json")

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = list(mm.parameters())
    opt = torch.optim.AdamW(params, lr=c["stage2_lr"], betas=(0.9, 0.98), weight_decay=c["weight_decay"])
    rng = random.Random(c["seed"] + 202)
    accum = c["batch_size"] // c["micro_batch_size"]
    mode_counts = Counter()

    log_path = root / "stage2_train_log.jsonl"
    with log_path.open("x", encoding="utf-8") as log_f:
        span_start = 1
        span_t0 = perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        span_narrow_losses, span_replay_losses = [], []

        for step in range(1, c["stage2_steps"] + 1):
            lr = _lr_cosine(step, c["stage2_steps"], c["stage2_lr"], c["stage2_warmup"])
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)

            # Half micro-batches narrow 02b streaming behavior, half open-domain self-supervised replay
            for m_idx in range(accum):
                if m_idx % 2 == 0:
                    mode_counts["narrow_02b"] += 1
                    batch = [narrow_pool[rng.randrange(len(narrow_pool))] for _ in range(c["micro_batch_size"])]
                    model.eval()
                    states = B.packed(mm, tok, [e["turns"] for e in batch], b_cfg)
                    # Equal weight target (role 0) and bystander (role 1) per episode
                    prompts = [e["questions"][r] for r in (0, 1) for e in batch]
                    answers = [e["answers"][r] for r in (0, 1) for e in batch]
                    mm.set_slots({k: torch.cat([v, v], dim=0) for k, v in states.items()})
                    model.train()
                    loss = B.teacher_loss(model, tok, prompts, answers, b_cfg).mean() / accum
                    loss.backward()
                    span_narrow_losses.append(float(loss.detach()) * accum)
                    B.release(mm)
                else:
                    mode, w_chunks, r_ids, wt = _sample_open_microbatch(train_docs, stop_set, c, rng, device)
                    mode_counts[f"replay_{mode}"] += 1
                    states = _write_chunks_differentiable(mm, w_chunks)
                    mm.set_slots(states)
                    model.train()
                    r_mask = torch.ones_like(r_ids)
                    out = model(input_ids=r_ids, attention_mask=r_mask, use_cache=False)
                    loss = _weighted_lm_loss(out.logits, r_ids, wt).mean() / accum
                    loss.backward()
                    span_replay_losses.append(float(loss.detach()) * accum)
                    B.release(mm)

            torch.nn.utils.clip_grad_norm_(params, c["grad_clip"])
            opt.step()

            if step % c["eval_every"] == 0 or step == c["stage2_steps"]:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                span_sec = perf_counter() - span_t0
                span_rec = dict(
                    event="span",
                    first=span_start,
                    last=step,
                    seconds=round(span_sec, 3),
                    sec_per_step=round(span_sec / max(1, step - span_start + 1), 4),
                    narrow_loss=round(sum(span_narrow_losses) / max(1, len(span_narrow_losses)), 5),
                    replay_loss=round(sum(span_replay_losses) / max(1, len(span_replay_losses)), 5),
                    lr=lr,
                )
                ev = dict(event="eval", step=step)
                with R.timing(device, ev):
                    ev["dev"] = _eval_articles_inline(mm, dev_items, c, device)
                ev["deltas"] = {
                    k: round(ev["dev"]["donor"][k] - ev["dev"]["correct"][k], 5)
                    for k in ("overall", "bound16", "reoccur", "retro")
                }
                log_f.write(json.dumps(span_rec, allow_nan=False) + "\n")
                log_f.write(json.dumps(ev, allow_nan=False) + "\n")
                log_f.flush()
                info["spans"].append(span_rec)
                info["eval"].append(ev)
                print(
                    f"[stage2 step={step:4d}] {span_rec['sec_per_step']:.2f}s/step "
                    f"narrow={span_rec['narrow_loss']:.3f} replay={span_rec['replay_loss']:.3f} | "
                    f"dev reoccur d-c={ev['deltas']['reoccur']:+.3f} retro d-c={ev['deltas']['retro']:+.3f}",
                    flush=True,
                )
                span_start = step + 1
                span_t0 = perf_counter()
                span_narrow_losses, span_replay_losses = [], []

    model.eval()
    info["base_after"] = R.frozen_digest(model)
    if info["base_after"] != info["base_before"]:
        raise RuntimeError("Frozen base model changed during Stage-2 training!")
    info["mode_counts"] = dict(mode_counts)
    out_adapter = root / "cold_input" / "adapter_stage2.safetensors"
    info["adapter_sha256"] = save_safetensors_atomic(
        {k: v.detach().cpu() for k, v in mm.state_dict().items()}, out_adapter
    )
    R.emit(root / "stage2_summary.json", info)
    R.emit(root / "train-stage2.manifest.json", dict(phase="train-stage2", pid=os.getpid(), adapter_sha256=info["adapter_sha256"]))
    print(f"[train-stage2] Saved {out_adapter.name} sha256={info['adapter_sha256'][:16]}", flush=True)


def _adapter_paths(root: Path, p: dict) -> dict[str, Path]:
    return {
        "baseline_02b": Path(p["baseline_02b_adapter"]),
        "stage1_pt_open": root / "cold_input" / "adapter_stage1.safetensors",
        "stage2_pt_sft": root / "cold_input" / "adapter_stage2.safetensors",
    }


def _pack_layer_states(states_by_layer: dict, prefix: str, dtype):
    return {f"{prefix}.L{lyr}": tensor.to(dtype=dtype).cpu().contiguous() for lyr, tensor in states_by_layer.items()}


def _eval_article_batch_nll(mm, states, batch_spec, c, device):
    """Evaluate chunk2 continuation + retro-recall per-article NLLs on a batch."""
    torch = R.torch
    r_ids = torch.tensor([x["read2"] for x in batch_spec], dtype=torch.long, device=device)
    r_mask = torch.ones_like(r_ids)
    rc_ids = torch.tensor([x["retro_cue"] + x["retro_tgt"] for x in batch_spec], dtype=torch.long, device=device)
    rc_mask = torch.ones_like(rc_ids)
    cue_len = c["retro_cue_len"]
    tgt_len = c["eval_retro_tgt_len"]

    mm.set_slots(states)
    out = mm.model(input_ids=r_ids, attention_mask=r_mask, use_cache=False)
    mass = mm.mem_mass() if states is not None else {lyr: 0.0 for lyr in mm.layer_ids}
    nll2 = torch.nn.functional.cross_entropy(
        out.logits[:, :-1].float().transpose(1, 2), r_ids[:, 1:], reduction="none"
    ).cpu()

    out_r = mm.model(input_ids=rc_ids, attention_mask=rc_mask, use_cache=False, logits_to_keep=tgt_len + 1)
    logits_r = out_r.logits[:, :-1].float()
    nll_r = torch.nn.functional.cross_entropy(
        logits_r.transpose(1, 2), rc_ids[:, cue_len:], reduction="none"
    ).cpu()
    acc_r = (logits_r.argmax(dim=-1) == rc_ids[:, cue_len:]).float().cpu()

    rows = []
    for i, spec in enumerate(batch_spec):
        row2 = nll2[i]
        rm = [idx for idx, f in enumerate(spec["reoccur_mask2"]) if f]
        rows.append(
            dict(
                aid=spec["aid"],
                source=spec["source"],
                overall_nll=float(row2.mean()),
                bound16_nll=float(row2[: c["boundary_len"]].mean()),
                reoccur_nll=float(row2[rm].mean()) if rm else None,
                reoccur_cnt=len(rm),
                retro_nll=float(nll_r[i].mean()),
                retro_tok_acc=float(acc_r[i].mean()),
            )
        )
    return rows, mass


def _eval_stream3_batch_nll(mm, states, batch_spec, c, device):
    torch = R.torch
    r3_ids = torch.tensor([x["stream3"]["chunk3"] for x in batch_spec], dtype=torch.long, device=device)
    r3_mask = torch.ones_like(r3_ids)
    rc_ids = torch.tensor(
        [x["stream3"]["c1_retro_cue"] + x["stream3"]["c1_retro_tgt"] for x in batch_spec],
        dtype=torch.long,
        device=device,
    )
    rc_mask = torch.ones_like(rc_ids)
    cue_len = c["retro_cue_len"]
    tgt_len = c["eval_retro_tgt_len"]

    mm.set_slots(states)
    out = mm.model(input_ids=r3_ids, attention_mask=r3_mask, use_cache=False)
    nll3 = torch.nn.functional.cross_entropy(
        out.logits[:, :-1].float().transpose(1, 2), r3_ids[:, 1:], reduction="none"
    ).cpu()
    out_r = mm.model(input_ids=rc_ids, attention_mask=rc_mask, use_cache=False, logits_to_keep=tgt_len + 1)
    logits_r = out_r.logits[:, :-1].float()
    nll_r = torch.nn.functional.cross_entropy(
        logits_r.transpose(1, 2), rc_ids[:, cue_len:], reduction="none"
    ).cpu()
    acc_r = (logits_r.argmax(dim=-1) == rc_ids[:, cue_len:]).float().cpu()

    rows = []
    for i, spec in enumerate(batch_spec):
        row3 = nll3[i]
        rm = [idx for idx, f in enumerate(spec["stream3"]["reoccur_mask3"]) if f]
        rows.append(
            dict(
                aid=spec["aid"],
                source=spec["source"],
                stream3_overall_nll=float(row3.mean()),
                stream3_reoccur_nll=float(row3[rm].mean()) if rm else None,
                stream3_c1_retro_nll=float(nll_r[i].mean()),
                stream3_c1_retro_acc=float(acc_r[i].mean()),
            )
        )
    return rows


def cold_write(root: Path) -> None:
    """Independent OS process: write all FP32/BF16 states for all 3 adapters & emit hot_ref.json."""
    R.libraries()
    torch = R.torch
    p = R.read(root / "protocol.json")
    c = p["config"]
    device = torch.device(c["device"])
    b_cfg = dict(B.DEFAULTS) | dict(B.FIXED)
    b_cfg["max_new_tokens"] = c["max_new_tokens"]

    article_write = R.read(root / "private" / "article_eval_write.json")
    article_spec = R.read(root / "cold_input" / "article_eval_spec.json")
    qa_streams = R.read(root / "private" / "qa_streams.json")
    qa_queries = R.read(root / "cold_input" / "qa_queries.json")

    info = dict(phase="cold-write", pid=os.getpid(), model_load={}, adapters={})
    with R.timing(device, info["model_load"]):
        model, tok, mm = _load_model_with_memkv(p, enable_grad_ckpt=False)
    info["base_digest"] = R.frozen_digest(model)

    hot_ref = dict(articles={}, qa={})
    stream3_write = [x for x in article_write if "stream3_c1" in x]
    # Pick 2 intact QA batches (identical batch composition & left-padding to cold-read!) for exact hot/cold parity
    qa_batches = [b for _, b in R.batches(qa_queries, c["qa_eval_batch_size"])]
    hot_qa_batches = [qa_batches[0]] + ([qa_batches[len(qa_batches) // 2]] if len(qa_batches) > 1 else [])

    apaths = _adapter_paths(root, p)
    for name in ADAPTER_KEYS:
        apath = apaths[name]
        if not apath.exists():
            raise FileNotFoundError(f"Missing adapter {name}: {apath}")
        mm.load_state_dict(R.load_file(str(apath), device=str(device)))
        ad_info = dict(adapter_sha256=R.digest(apath), timing={})
        tensors_out = {}

        with R.timing(device, ad_info["timing"]), torch.no_grad():
            # 1. Held-out 2-chunk article states (FP32)
            art2_layers = {lyr: [] for lyr in mm.layer_ids}
            for _, batch in R.batches(article_write, c["eval_batch_size"]):
                w_ids = torch.tensor([x["write2"] for x in batch], dtype=torch.long, device=device)
                st = mm.write(w_ids, torch.ones_like(w_ids))
                for lyr in mm.layer_ids:
                    art2_layers[lyr].append(st[lyr].cpu())
            art2_full = {lyr: torch.cat(art2_layers[lyr], dim=0) for lyr in mm.layer_ids}
            tensors_out.update(_pack_layer_states(art2_full, "art2_bf16", torch.bfloat16))
            tensors_out.update(_pack_layer_states(art2_full, "art2_fp32", torch.float32))

            # Hot reference on first eval_batch_size articles (exact FP32 hot state)
            hot_st_art = {lyr: art2_full[lyr][: c["eval_batch_size"]].to(device) for lyr in mm.layer_ids}
            hot_rows_art, _ = _eval_article_batch_nll(mm, hot_st_art, article_spec[: c["eval_batch_size"]], c, device)
            hot_ref["articles"][name] = hot_rows_art
            B.release(mm)

            # 2. Held-out 3-chunk streaming article states (FP32, sequential advance with zero cross-chunk KV)
            art3_layers = {lyr: [] for lyr in mm.layer_ids}
            for _, batch in R.batches(stream3_write, c["eval_batch_size"]):
                c1 = torch.tensor([x["stream3_c1"] for x in batch], dtype=torch.long, device=device)
                c2 = torch.tensor([x["stream3_c2"] for x in batch], dtype=torch.long, device=device)
                st = _write_chunks_differentiable(mm, [c1, c2])
                for lyr in mm.layer_ids:
                    art3_layers[lyr].append(st[lyr].cpu())
            art3_full = {lyr: torch.cat(art3_layers[lyr], dim=0) for lyr in mm.layer_ids}
            tensors_out.update(_pack_layer_states(art3_full, "art3_fp32", torch.float32))

            # 3. Sealed QA streaming states (turn-by-turn physically isolated via B.streaming!)
            qa_layers = {lyr: [] for lyr in mm.layer_ids}
            for _, batch in R.batches(qa_streams, c["qa_eval_batch_size"]):
                st = B.streaming(mm, tok, [x["turns"] for x in batch], b_cfg)
                for lyr in mm.layer_ids:
                    qa_layers[lyr].append(st[lyr].cpu())
            qa_full = {lyr: torch.cat(qa_layers[lyr], dim=0) for lyr in mm.layer_ids}
            tensors_out.update(_pack_layer_states(qa_full, "qa_bf16", torch.bfloat16))
            tensors_out.update(_pack_layer_states(qa_full, "qa_fp32", torch.float32))

            # Hot reference on intact QA batches (FP32 exact match vs cold-read)
            hot_qa_rows = []
            for hbatch in hot_qa_batches:
                hot_sids = [q["sid"] for q in hbatch]
                mm.set_slots({lyr: qa_full[lyr][hot_sids].to(device) for lyr in mm.layer_ids})
                hot_preds = B.generate(mm.model, tok, [q["question"] for q in hbatch], b_cfg)
                hot_qa_rows.extend(
                    dict(qid=q["qid"], ids=pr["ids"], text=pr["text"]) for q, pr in zip(hbatch, hot_preds, strict=True)
                )
            hot_ref["qa"][name] = hot_qa_rows
            B.release(mm)

        st_path = root / "cold_input" / f"states_{name}.safetensors"
        ad_info["states_file"] = st_path.name
        ad_info["states_sha256"] = save_safetensors_atomic(tensors_out, st_path)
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
    """Independent blind process with sys.addaudithook blocking ALL opens inside private/."""
    R.libraries()
    torch = R.torch
    p = R.read(root / "protocol.json")
    c = p["config"]
    device = torch.device(c["device"])
    b_cfg = dict(B.DEFAULTS) | dict(B.FIXED)
    b_cfg["max_new_tokens"] = c["max_new_tokens"]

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

    # Self-test the blind audit hook immediately!
    blocked = False
    try:
        (private_dir / "qa_truth.json").open("r", encoding="utf-8")
    except PermissionError:
        blocked = True
    if not blocked:
        raise RuntimeError("Blind cold-read audit hook failed to block private/qa_truth.json!")

    article_spec = R.read(root / "cold_input" / "article_eval_spec.json")
    stream3_spec = [x for x in article_spec if "stream3" in x]
    qa_queries = R.read(root / "cold_input" / "qa_queries.json")

    info = dict(
        phase="cold-read",
        pid=os.getpid(),
        private_open_blocked=blocked,
        model_load={},
        adapters={},
    )
    with R.timing(device, info["model_load"]):
        model, tok, mm = _load_model_with_memkv(p, enable_grad_ckpt=False)
    info["base_digest"] = R.frozen_digest(model)

    apaths = _adapter_paths(root, p)
    article_results = {}
    qa_predictions = {}

    for name in ADAPTER_KEYS:
        mm.load_state_dict(R.load_file(str(apaths[name]), device=str(device)))
        st_tensors = R.load_file(str(root / "cold_input" / f"states_{name}.safetensors"), device="cpu")
        art2_fp32 = {lyr: st_tensors[f"art2_fp32.L{lyr}"] for lyr in mm.layer_ids}
        art2_bf16 = {lyr: st_tensors[f"art2_bf16.L{lyr}"].float() for lyr in mm.layer_ids}
        art3_fp32 = {lyr: st_tensors[f"art3_fp32.L{lyr}"] for lyr in mm.layer_ids}
        qa_fp32 = {lyr: st_tensors[f"qa_fp32.L{lyr}"] for lyr in mm.layer_ids}
        qa_bf16 = {lyr: st_tensors[f"qa_bf16.L{lyr}"].float() for lyr in mm.layer_ids}

        ad_time = {}
        art_out = {cond: [] for cond in CONDITIONS}
        art_mass = {cond: defaultdict(list) for cond in CONDITIONS}
        st3_out = {cond: [] for cond in ("memory_correct_fp32", "memory_donor_fp32", "memory_zero")}
        qa_out = {cond: [] for cond in CONDITIONS}

        with R.timing(device, ad_time), torch.no_grad():
            # 1. Held-out 2-chunk articles (whole-set roll(1) donor!)
            n_art = len(article_spec)
            for start, batch in R.batches(article_spec, c["eval_batch_size"]):
                idxs = list(range(start, start + len(batch)))
                d_idxs = [(i - 1) % n_art for i in idxs]
                cond_states = {
                    "memory_correct_fp32": {lyr: art2_fp32[lyr][idxs].to(device) for lyr in mm.layer_ids},
                    "memory_correct_bf16": {lyr: art2_bf16[lyr][idxs].to(device) for lyr in mm.layer_ids},
                    "memory_donor_fp32": {lyr: art2_fp32[lyr][d_idxs].to(device) for lyr in mm.layer_ids},
                    "memory_zero": None,
                }
                for cond in CONDITIONS:
                    rows, mass = _eval_article_batch_nll(mm, cond_states[cond], batch, c, device)
                    art_out[cond].extend(rows)
                    for lyr, mv in mass.items():
                        art_mass[cond][str(lyr)].append(mv)
            B.release(mm)

            # 2. Held-out 3-chunk streaming articles
            n_s3 = len(stream3_spec)
            for start, batch in R.batches(stream3_spec, c["eval_batch_size"]):
                idxs = list(range(start, start + len(batch)))
                d_idxs = [(i - 1) % n_s3 for i in idxs]
                cond_states = {
                    "memory_correct_fp32": {lyr: art3_fp32[lyr][idxs].to(device) for lyr in mm.layer_ids},
                    "memory_donor_fp32": {lyr: art3_fp32[lyr][d_idxs].to(device) for lyr in mm.layer_ids},
                    "memory_zero": None,
                }
                for cond in ("memory_correct_fp32", "memory_donor_fp32", "memory_zero"):
                    st3_out[cond].extend(_eval_stream3_batch_nll(mm, cond_states[cond], batch, c, device))
            B.release(mm)

            # 3. Sealed QA banks: blind greedy generation (ce=null, mirror donor via donor_sid!)
            for _, batch in R.batches(qa_queries, c["qa_eval_batch_size"]):
                sids = [q["sid"] for q in batch]
                dsids = [q["donor_sid"] for q in batch]
                qs = [q["question"] for q in batch]
                cond_states = {
                    "memory_correct_fp32": {lyr: qa_fp32[lyr][sids].to(device) for lyr in mm.layer_ids},
                    "memory_correct_bf16": {lyr: qa_bf16[lyr][sids].to(device) for lyr in mm.layer_ids},
                    "memory_donor_fp32": {lyr: qa_fp32[lyr][dsids].to(device) for lyr in mm.layer_ids},
                    "memory_zero": None,
                }
                for cond in CONDITIONS:
                    mm.set_slots(cond_states[cond])
                    preds = B.generate(mm.model, tok, qs, b_cfg)
                    for q, pr in zip(batch, preds, strict=True):
                        qa_out[cond].append(dict(qid=q["qid"], ids=pr["ids"], text=pr["text"], ce=None))
            B.release(mm)

        article_results[name] = dict(
            art2=art_out,
            art2_mem_mass={
                cond: {lyr: round(sum(vals) / max(1, len(vals)), 4) for lyr, vals in d.items()}
                for cond, d in art_mass.items()
            },
            stream3=st3_out,
        )
        qa_predictions[name] = qa_out
        info["adapters"][name] = dict(timing=ad_time)
        print(f"[cold-read] {name} done in {ad_time['seconds']:.1f}s (private_open_blocked={blocked})", flush=True)

    R.emit(root / "cold_article_results.json", article_results)
    R.emit(root / "cold_qa_predictions.json", qa_predictions)
    R.emit(root / "cold_read_summary.json", info)
    R.emit(root / "cold-read.manifest.json", dict(phase="cold-read", pid=os.getpid(), private_open_blocked=blocked))


def paired_bootstrap_ci(diffs: list[float], draws: int, seed: int) -> dict:
    np = R.np
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return dict(n=0, mean=None, ci95=[None, None])
    mean = float(arr.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return dict(n=n, mean=round(mean, 5), ci95=[round(float(lo), 5), round(float(hi), 5)])


def cluster_bootstrap_ci(cluster_diffs: dict[tuple, list[float]], draws: int, seed: int) -> dict:
    """Paired cluster bootstrap (resampling mirror pairs with replacement)."""
    np = R.np
    keys = sorted(cluster_diffs.keys())
    if not keys:
        return dict(n_clusters=0, n_items=0, mean=None, ci95=[None, None])
    sums = np.array([sum(cluster_diffs[k]) for k in keys], dtype=np.float64)
    cnts = np.array([len(cluster_diffs[k]) for k in keys], dtype=np.float64)
    mean = float(sums.sum() / cnts.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(draws, len(keys)))
    boot = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        n_clusters=len(keys),
        n_items=int(cnts.sum()),
        mean=round(mean, 5),
        ci95=[round(float(lo), 5), round(float(hi), 5)],
    )


def score(root: Path) -> None:
    """Independent post-seal scoring: teacher-force gold QA CE + EM + 10,000-draw paired Bootstrap 95% CIs."""
    R.libraries()
    torch = R.torch
    p = R.read(root / "protocol.json")
    c = p["config"]
    device = torch.device(c["device"])
    b_cfg = dict(B.DEFAULTS) | dict(B.FIXED)

    qa_queries = R.read(root / "cold_input" / "qa_queries.json")
    qa_truth = R.read(root / "private" / "qa_truth.json")
    truth_by_qid = {t["qid"]: t for t in qa_truth}
    article_res = R.read(root / "cold_article_results.json")
    qa_preds = R.read(root / "cold_qa_predictions.json")
    hot_ref = R.read(root / "hot_ref.json")

    # 1. Verify hot/cold parity before scoring
    hot_parity = dict(articles={}, qa={})
    for name in ADAPTER_KEYS:
        cold_art_map = {r["aid"]: r for r in article_res[name]["art2"]["memory_correct_fp32"]}
        max_art_diff = 0.0
        for hr in hot_ref["articles"][name]:
            cr = cold_art_map[hr["aid"]]
            for k in ("overall_nll", "bound16_nll", "retro_nll"):
                max_art_diff = max(max_art_diff, abs(hr[k] - cr[k]))
            if hr["reoccur_nll"] is not None:
                max_art_diff = max(max_art_diff, abs(hr["reoccur_nll"] - cr["reoccur_nll"]))
        hot_parity["articles"][name] = max_art_diff

        cold_qa_map = {r["qid"]: r for r in qa_preds[name]["memory_correct_fp32"]}
        exact = sum(1 for hr in hot_ref["qa"][name] if hr["ids"] == cold_qa_map[hr["qid"]]["ids"])
        hot_parity["qa"][name] = dict(matched=exact, total=len(hot_ref["qa"][name]), rate=exact / len(hot_ref["qa"][name]))

    # 2. Independently compute teacher-forced gold answer CE across all 3 adapters x 4 conditions
    model, tok, mm = _load_model_with_memkv(p, enable_grad_ckpt=False)
    apaths = _adapter_paths(root, p)
    qa_case_scores = {}

    for name in ADAPTER_KEYS:
        mm.load_state_dict(R.load_file(str(apaths[name]), device=str(device)))
        st_tensors = R.load_file(str(root / "cold_input" / f"states_{name}.safetensors"), device="cpu")
        qa_fp32 = {lyr: st_tensors[f"qa_fp32.L{lyr}"] for lyr in mm.layer_ids}
        qa_bf16 = {lyr: st_tensors[f"qa_bf16.L{lyr}"].float() for lyr in mm.layer_ids}

        qa_case_scores[name] = {}
        for cond in CONDITIONS:
            pred_map = {r["qid"]: r for r in qa_preds[name][cond]}
            rows = []
            with torch.no_grad():
                for _, batch in R.batches(qa_queries, c["qa_eval_batch_size"]):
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
                    prompts = [q["question"] for q in batch]
                    golds = [truth_by_qid[q["qid"]]["gold"] for q in batch]
                    ces = B.teacher_loss(model, tok, prompts, golds, b_cfg).cpu().tolist()
                    for q, ce_val in zip(batch, ces, strict=True):
                        tr = truth_by_qid[q["qid"]]
                        pr = pred_map[q["qid"]]
                        if pr["ce"] is not None:
                            raise RuntimeError("Cold QA prediction had non-null ce!")
                        pred_norm = B.normalize(pr["text"])
                        gold_norm = B.normalize(tr["gold"])
                        em = int(pred_norm == gold_norm)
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
                                ce=float(ce_val),
                            )
                        )
            B.release(mm)
            qa_case_scores[name][cond] = rows
        print(f"[score] Computed gold CE & EM for {name}", flush=True)

    # 3. Aggregate Held-Out Real Article Metrics + Paired Bootstrap 95% CIs
    draws, bseed = c["bootstrap_draws"], c["bootstrap_seed"]
    article_summary = {}
    for name in ADAPTER_KEYS:
        a2 = article_res[name]["art2"]
        s3 = article_res[name]["stream3"]
        cond_means = {}
        for cond in CONDITIONS:
            rs = a2[cond]
            re_vals = [r["reoccur_nll"] for r in rs if r["reoccur_nll"] is not None]
            cond_means[cond] = dict(
                overall_nll=round(sum(r["overall_nll"] for r in rs) / len(rs), 5),
                bound16_nll=round(sum(r["bound16_nll"] for r in rs) / len(rs), 5),
                reoccur_nll=round(sum(re_vals) / len(re_vals), 5),
                retro_nll=round(sum(r["retro_nll"] for r in rs) / len(rs), 5),
                retro_tok_acc=round(sum(r["retro_tok_acc"] for r in rs) / len(rs), 5),
            )
        contrasts = {}
        for metric in ("overall_nll", "bound16_nll", "reoccur_nll", "retro_nll", "retro_tok_acc"):
            sign = 1.0 if metric == "retro_tok_acc" else -1.0  # positive = correct better!
            pairs_dc = [
                sign * (rc[metric] - rd[metric])
                for rc, rd in zip(a2["memory_correct_fp32"], a2["memory_donor_fp32"], strict=True)
                if rc[metric] is not None and rd[metric] is not None
            ]
            pairs_zc = [
                sign * (rc[metric] - rz[metric])
                for rc, rz in zip(a2["memory_correct_fp32"], a2["memory_zero"], strict=True)
                if rc[metric] is not None and rz[metric] is not None
            ]
            pairs_bf = [
                sign * (rb[metric] - rc[metric])
                for rb, rc in zip(a2["memory_correct_bf16"], a2["memory_correct_fp32"], strict=True)
                if rb[metric] is not None and rc[metric] is not None
            ]
            contrasts[metric] = dict(
                gain_over_donor=paired_bootstrap_ci(pairs_dc, draws, bseed + 1),
                gain_over_zero=paired_bootstrap_ci(pairs_zc, draws, bseed + 2),
                bf16_minus_fp32=paired_bootstrap_ci(pairs_bf, draws, bseed + 3),
            )

        s3_means = {}
        for cond in ("memory_correct_fp32", "memory_donor_fp32", "memory_zero"):
            rs = s3[cond]
            re3 = [r["stream3_reoccur_nll"] for r in rs if r["stream3_reoccur_nll"] is not None]
            s3_means[cond] = dict(
                stream3_overall_nll=round(sum(r["stream3_overall_nll"] for r in rs) / len(rs), 5),
                stream3_reoccur_nll=round(sum(re3) / len(re3), 5),
                stream3_c1_retro_nll=round(sum(r["stream3_c1_retro_nll"] for r in rs) / len(rs), 5),
                stream3_c1_retro_acc=round(sum(r["stream3_c1_retro_acc"] for r in rs) / len(rs), 5),
            )
        s3_contrasts = {}
        for metric in ("stream3_overall_nll", "stream3_reoccur_nll", "stream3_c1_retro_nll", "stream3_c1_retro_acc"):
            sign = 1.0 if metric.endswith("_acc") else -1.0
            pairs_dc = [
                sign * (rc[metric] - rd[metric])
                for rc, rd in zip(s3["memory_correct_fp32"], s3["memory_donor_fp32"], strict=True)
                if rc[metric] is not None and rd[metric] is not None
            ]
            s3_contrasts[metric] = dict(gain_over_donor=paired_bootstrap_ci(pairs_dc, draws, bseed + 11))

        article_summary[name] = dict(
            art2_means=cond_means,
            art2_contrasts=contrasts,
            art2_mem_mass=article_res[name]["art2_mem_mass"],
            stream3_means=s3_means,
            stream3_contrasts=s3_contrasts,
        )

    # Cross-adapter article contrasts vs baseline_02b
    article_vs_02b = {}
    for name in ("stage1_pt_open", "stage2_pt_sft"):
        article_vs_02b[name] = {}
        for metric in ("overall_nll", "bound16_nll", "reoccur_nll", "retro_nll", "retro_tok_acc"):
            sign = 1.0 if metric == "retro_tok_acc" else -1.0
            diffs = [
                sign * (ra[metric] - rb[metric])
                for ra, rb in zip(
                    article_res[name]["art2"]["memory_correct_fp32"],
                    article_res["baseline_02b"]["art2"]["memory_correct_fp32"],
                    strict=True,
                )
                if ra[metric] is not None and rb[metric] is not None
            ]
            article_vs_02b[name][metric] = paired_bootstrap_ci(diffs, draws, bseed + 21)

    # 4. Aggregate Sealed QA Transfer Metrics + Mirror-Pair Cluster Bootstrap 95% CIs
    qa_summary = {}
    bank_groups = {
        "OPEN_ALL_5": list(OPEN_QA_BANKS),
        **{b: [b] for b in ALL_QA_BANKS},
    }
    for name in ADAPTER_KEYS:
        qa_summary[name] = {}
        for gname, blist in bank_groups.items():
            bset = set(blist)
            g_res = dict(conditions={}, contrasts={})
            by_cond = {
                cond: [r for r in qa_case_scores[name][cond] if r["bank"] in bset] for cond in CONDITIONS
            }
            for cond in CONDITIONS:
                rs = by_cond[cond]
                g_res["conditions"][cond] = dict(
                    n=len(rs),
                    em=round(sum(r["em"] for r in rs) / len(rs), 5),
                    ce=round(sum(r["ce"] for r in rs) / len(rs), 5),
                )
            for cname, ca, cb, field, sign in (
                ("em_correct_minus_donor", "memory_correct_fp32", "memory_donor_fp32", "em", 1.0),
                ("em_correct_minus_zero", "memory_correct_fp32", "memory_zero", "em", 1.0),
                ("em_bf16_minus_fp32", "memory_correct_bf16", "memory_correct_fp32", "em", 1.0),
                ("ce_gain_over_donor", "memory_correct_fp32", "memory_donor_fp32", "ce", -1.0),
                ("ce_gain_over_zero", "memory_correct_fp32", "memory_zero", "ce", -1.0),
            ):
                cl = defaultdict(list)
                for ra, rb in zip(by_cond[ca], by_cond[cb], strict=True):
                    cl[(ra["bank"], ra["pair"])].append(sign * (ra[field] - rb[field]))
                g_res["contrasts"][cname] = cluster_bootstrap_ci(cl, draws, bseed + 31)
            qa_summary[name][gname] = g_res

    qa_vs_02b = {}
    for name in ("stage1_pt_open", "stage2_pt_sft"):
        qa_vs_02b[name] = {}
        for gname, blist in bank_groups.items():
            bset = set(blist)
            ra_list = [r for r in qa_case_scores[name]["memory_correct_fp32"] if r["bank"] in bset]
            rb_list = [r for r in qa_case_scores["baseline_02b"]["memory_correct_fp32"] if r["bank"] in bset]
            cl_em, cl_ce = defaultdict(list), defaultdict(list)
            for ra, rb in zip(ra_list, rb_list, strict=True):
                cl_em[(ra["bank"], ra["pair"])].append(ra["em"] - rb["em"])
                cl_ce[(ra["bank"], ra["pair"])].append(rb["ce"] - ra["ce"])  # positive = lower CE than 02b
            qa_vs_02b[name][gname] = dict(
                em_minus_02b=cluster_bootstrap_ci(cl_em, draws, bseed + 41),
                ce_gain_over_02b=cluster_bootstrap_ci(cl_ce, draws, bseed + 42),
            )

    result = dict(
        experiment="1.7B-11",
        hot_parity=hot_parity,
        articles=article_summary,
        articles_vs_02b=article_vs_02b,
        qa=qa_summary,
        qa_vs_02b=qa_vs_02b,
    )
    R.emit(root / "qa_case_scores.json", qa_case_scores)
    R.emit(root / "result.json", result)
    R.emit(root / "score.manifest.json", dict(phase="score", pid=os.getpid()))

    # Pretty console summary
    print("\n================ 1.7B-11 SUMMARY ================", flush=True)
    print(f"Hot/Cold parity: {hot_parity}", flush=True)
    print("\n--- Tier 1: Held-Out Real Articles (2-chunk, N=128) ---", flush=True)
    for name in ADAPTER_KEYS:
        m = article_summary[name]["art2_means"]["memory_correct_fp32"]
        dc = article_summary[name]["art2_contrasts"]
        print(
            f"  {name:16s} | overall={m['overall_nll']:.3f} (d-c {dc['overall_nll']['gain_over_donor']['mean']:+.3f}) | "
            f"reoccur={m['reoccur_nll']:.3f} (d-c {dc['reoccur_nll']['gain_over_donor']['mean']:+.3f}) | "
            f"retro_nll={m['retro_nll']:.3f} (d-c {dc['retro_nll']['gain_over_donor']['mean']:+.3f}) | "
            f"retro_acc={m['retro_tok_acc']*100:.1f}%",
            flush=True,
        )
    print("\n--- Tier 2/3: Sealed Open-Domain QA (OPEN_ALL_5, N=328) & Suite A Anchor ---", flush=True)
    for gname in ("OPEN_ALL_5", *ALL_QA_BANKS):
        print(f"  [{gname}]", flush=True)
        for name in ADAPTER_KEYS:
            c0 = qa_summary[name][gname]["conditions"]["memory_correct_fp32"]
            cd = qa_summary[name][gname]["conditions"]["memory_donor_fp32"]
            cz = qa_summary[name][gname]["conditions"]["memory_zero"]
            ct = qa_summary[name][gname]["contrasts"]
            print(
                f"    {name:16s}: EM={c0['em']*100:5.1f}% (donor={cd['em']*100:5.1f}%, zero={cz['em']*100:5.1f}%, "
                f"c-d={ct['em_correct_minus_donor']['mean']*100:+5.1f}pp) | "
                f"CE={c0['ce']:.3f} (d-c={ct['ce_gain_over_donor']['mean']:+.3f}, z-c={ct['ce_gain_over_zero']['mean']:+.3f})",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description="1.7B-11 Open-domain MemKV self-supervised pretraining pilot")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--run-dir", required=True)
    for k, v in DEFAULTS.items():
        flag = "--" + k.replace("_", "-")
        p_prep.add_argument(flag, type=type(v), default=v)

    p_s1 = sub.add_parser("train-pretrain")
    p_s1.add_argument("--run-dir", required=True)
    p_s1.add_argument("--resume", action="store_true")

    for name in ("train-stage2", "cold-write", "cold-read", "score"):
        sp = sub.add_parser(name)
        sp.add_argument("--run-dir", required=True)

    args = parser.parse_args()
    root = Path(args.run_dir).resolve()
    if args.cmd == "prepare":
        prepare(root, args)
    elif args.cmd == "train-pretrain":
        train_pretrain(root, resume=args.resume)
    elif args.cmd == "train-stage2":
        train_stage2(root)
    elif args.cmd == "cold-write":
        cold_write(root)
    elif args.cmd == "cold-read":
        cold_read(root)
    elif args.cmd == "score":
        score(root)


if __name__ == "__main__":
    main()
