"""Frozen Route I, Level 0. Six isolated producers; use the auditor after a run."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict
from functools import lru_cache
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

import memory_interface_64 as I
import stage2_fork_diag_63 as S

E, L, M, N, D = S.E, S.L, S.M, S.N, S.D
read, save, sha, check = S.read, S.save, S.sha, S.check
RUNS, BASE = E.RUNS, E.BASE
SRC63 = RUNS / "4B-63-full"
PIN63 = "1aacd43bab5445c4cebb2430fc123b94f398c593958b4ee1864e9603b2932aa5"
SRC10 = "0f5077eacdab4b109d4fe26638997ac8f6ccbc16112030c0b18ee98395c48233"
CLARIFIER = E.SIXTYFIRST / L.CL
PHASES = ("prepare", "eval_16bank", "eval_clarify", "eval_repairs_stress", "cold_verify", "score")
EVALS = PHASES[1:4]
PUB, GOLD, PROTO = "cold_input/exam.json", "private/labels.json", "protocol.json"
SEED, DRAWS = 640001, 10000
CONFIG = dict(M.CONFIG, write_sub_batch=8)
WEIGHTS = (E.UP_PUBLIC - {E.SIXTYA/M.STATES}) | {CLARIFIER}
LIMIT = 11.5


def proof(phase):
    return f"cold_input/{phase}_states.json"


def tensor_file(phase):
    return f"cold_input/{phase}_states.safetensors"


def hot_file(phase):
    return phase+"_hot.json"


def payload(phase):
    return "cold.json" if phase=="cold_verify" else phase+".json"


FILES = {s: (payload(s),proof(s),tensor_file(s),hot_file(s)) for s in EVALS}
FILES.update(prepare=(PUB,GOLD,PROTO),cold_verify=("cold.json",),score=("case_scores.json","result.json"))


def script_pins():
    return {p.name: sha(p) for name in (
        "stage2_route1_64", "memory_interface_64", "audit_stage2_route1_64",
        "stage2_fork_diag_63", "endgame_thinking_boss_62", "native_clarify_loop_61b", "native_memkv_dual_61a"
    ) for p in (Path(__file__).with_name(name+".py"),)}


def closure_count(rows):
    people = [r["values"] for r in rows if not r["control"]]
    root = "clarify_lora_4b"
    method = "dual_probe_guard"
    n = sum(v["ask_probe_guard"] * v[f"valid/{root}"] * v[f"{root}/own/{method}"] *
            v[f"{root}/donor/{method}"] * v[f"{root}/matched_causal/{method}"] for v in people)
    return n,len(people)


def seals():
    upstream = S.seals()
    chain63,_ = S.chain(SRC63,S.PHASES)
    check(chain63["score"] == PIN63, "63 score pin")
    p63 = read(SRC63/"protocol.json")
    check(p63["upstream"] == upstream and p63["base"] == BASE, "63 binding")
    check(sha(L.TEN/"score.manifest.json") == SRC10, "simulator manifest")
    sim_chain = {}
    for phase in L.upstream().PHASES:
        file = L.TEN/(phase+".manifest.json")
        row = read(file)
        check(row["phase"]==phase and row["previous"]==sim_chain,"simulator ancestry")
        for name,digest in row["files"].items():
            check(sha(L.TEN/name)==digest,"simulator seal: "+name)
        sim_chain[phase] = sha(file)
    check(sim_chain["score"] == SRC10, "simulator chain")
    check(closure_count(read(E.SIXTYFIRST/"case_scores.json")) == (136,174), "61b closure")
    return dict(upstream, round63=chain63, simulator=sim_chain,
                adapters={str(p):sha(p) for p in sorted(WEIGHTS)})


# All dataset identifiers and expected outputs are outside the runtime engine.
PEOPLE = ("甄绾宁","郦渟舟","晏苒初","雍晞桐","毋澄砚","鲍芊芃","戚檀舒","郗濛枝",
          "暨筱棠","宓栖岑","蔺簪仪","栾硯乔","翟翎岫","邴翊亭","巫蓁弦","奚澧宁")
TOPICS = ("绢胎衬规","漆钥归法","棉卯执法","刻轮封边","篾格收法","楮索围标",
          "榉环定位","云箔夹距","楸匣接序","熨芯配法","砂梭锁程","钿棱修序")
VALUES = ("赭罡托","缄瓷墩","霁缥套","樟窠尺","桑皱锚","瓯翎柱","松箬签","萤榭圈",
          "纬珀框","澄葳环","湄柏绦","缇淮夹","暄稜架","潮靛枕","栗绯盒","苍梧梳")
STEMS = ("筠岬","玳港","湘埠","轸坡","珞隰","缇坎","铟湾","灏砚","峤洲","桑濠",
         "岱棹","蒲峪","赭陵","薇棱","黛垄","桉坂","砾垣","蜃浦","汀羚","蕲滩",
         "垆崖","桐凫","缣苑","陂澜","檀陌","潋垭")
SCOPES = tuple(x+"工案" for x in STEMS)
FOREIGN = ("游蔓霏","颜垚骞")
SYNTH = (*PEOPLE,*TOPICS,*VALUES,*SCOPES,*FOREIGN)


def corpus_scan(rows):
    """Scan all available sealed histories and both real dialogue source corpora."""
    files = S.history_files()
    nc,kd = E.historic_files()[1:]
    files += [nc/"dialog_release.json", *kd.glob("*/*.json"), SRC63/S.PUB,SRC63/S.GOLD]
    files = sorted(set(p for p in files if p.is_file()))
    phrases = {E.canonical(r["q"]) for r in rows if r.get("fresh")}
    phrases.update(E.canonical(t) for r in rows if r.get("fresh") for t in r["turns"])
    terms = tuple(map(E.canonical,SYNTH))
    match = re.compile("|".join(map(re.escape,terms)))
    hits, strings = [],0

    def inspect(value, path):
        nonlocal strings
        if isinstance(value, str):
            strings += 1
            if len(value) < 3:
                return
            # NFKC is required for cross-corpus normalized matching.
            surface = E.canonical(value)
            if surface in phrases or match.search(surface):
                hits.append((path.name,value[:100]))
        elif isinstance(value,list):
            for v in value:
                inspect(v,path)
        elif isinstance(value,dict):
            for v in value.values():
                inspect(v,path)

    for path in files:
        inspect(read(path),path)
    check(not hits, "synthetic overlap: "+str(hits[:10]))
    return dict(violations=len(hits),files=len(files),strings=strings,terms=len(terms),surfaces=len(phrases))


def cohort(smoke, scan=True):
    source = read(S.FULL/E.PUB)
    gold62 = read(S.FULL/E.GOLD)
    refs = read(E.SIXTYFIRST/"static_scores.json")
    index = {r["id"]:r for r in refs}
    source_legacy = read(E.FIFTYNINE/"cold_input/manifest.json")["legacy"]
    s61a = read(E.SIXTYA/M.LABELS)
    oldloop = read(E.SIXTYFIRST/"case_scores.json")
    loopgold = {r["cid"]:r for r in read(E.SIXTYFIRST/L.GOLD)}
    exam = dict(legacy=[],loop=[],stress=[],speed=[])
    gold = {}
    for j,r in enumerate(source_legacy):
        k = r["id"]
        g = s61a[k]
        if smoke and j not in (0,6,480,1676,1688):
            continue
        exam["legacy"].append({f:r[f] for f in ("id","bank","q","turns")})
        gold[k] = dict(answer=g["answer"],route=g["target"],cluster=index[k]["cluster"],
                       groups=index[k]["groups"],refs=index[k]["values"])
    for r in read(E.SIXTYFIRST/L.PUB):
        j = r["cid"]
        if smoke and j not in (0,24,48,72,120,173,241):
            continue
        k = f"i{j}"
        exam["loop"].append(dict({k2:r[k2] for k2 in (
            "cid","bank","control","question","bystander","component","turns")},id=k))
        g = loopgold[j]
        gold[k] = dict(answer=g["gold"],donor=g["donor_gold"],bystander=g["bystander_gold"],
                       component=g["component_gold"],cluster=oldloop[j]["cluster"],refs=oldloop[j]["values"])

    long_refs = read(S.FULL/E.LONG)["nm"]
    cross_refs = {r["id"]:r["hits"] for r in read(SRC63/"case_scores.json")["c"]}
    clean_ref = {r["id"]:r["values"] for r in read(E.SIXTYB/"case_scores.json") if r["zone"]=="cn"}

    def sealed(r, *, key=None, modes=("W1_selective",)):
        k = key or r["id"]
        g = gold62.get(r["id"],gold62.get(r.get("source")))
        trace = long_refs.get(r["id"])
        ref = clean_ref.get(r["id"],{})
        prior = (trace or {}).get("text")
        turns,noise = r["turns"],r.get("noise")
        if smoke and noise is not None:
            distractors = [i for i,m in enumerate(noise) if m is not None]
            keep = set(distractors[:1]+distractors[len(distractors)//2:len(distractors)//2+1]+distractors[-1:])
            offsets = [i for i,m in enumerate(noise) if m is None or i in keep]
            turns = [turns[i] for i in offsets]
            noise = [noise[i] for i in offsets]
            prior = None
        private = dict(answer=g["answer"],cluster=g["cluster"],noise=noise,
                       cross_refs=cross_refs.get(r["id"],{}),
                       prior_text=prior,refs=ref, source=r.get("source",r["id"]))
        if r["bank"] == "S2" and trace:
            private["target_scope"] = trace["route"]["key"]
        gold[k] = private
        exam["stress"].append(dict(id=k,bank=r["bank"],turns=turns,q=r["q"],
                                   band=r.get("goal",0),modes=modes))

    long = [r for r in source["long"] if
            (r["bank"]=="S5" and r["goal"] in (4096,8192)) or
            (r["bank"] in ("S2","A1_crowded_habit") and r["goal"]==8192) or
            (r["bank"]=="C_OPEN_KD_REAL" and r["goal"] in (512,2048,4096))]
    groups = defaultdict(list)
    for r in long:
        groups[r["bank"],r["goal"]].append(r)
    for (bank,_),rs in groups.items():
        for r in rs[:1] if smoke else rs:
            sealed(r,modes=I.MODES if bank=="C_OPEN_KD_REAL" else ("W1_selective",))
    kd = [r for r in source["cn"] if r["bank"]=="C_OPEN_KD_REAL"]
    kd_sources = {r["source"] for r in long if r["bank"]=="C_OPEN_KD_REAL"}
    check(len(kd)==96 and len(kd_sources)==12, "KD cohort")
    if smoke:
        source_ids = {rs[0]["source"] for (bank,_),rs in groups.items() if bank=="C_OPEN_KD_REAL"}
        kd = [r for r in kd if r["id"] in source_ids]
    for r in kd:
        sealed(r,modes=I.MODES)
    for r in source["cross"][:4] if smoke else source["cross"]:
        sealed(r,key="mixed-"+r["id"])

    def add(bank,stem,side,turns,q,answer,**fields):
        k = f"{bank}/{stem}/{side}"
        exam["stress"].append(dict(id=k,bank=bank,turns=turns,q=q,fresh=True,band=0,
                                   modes=("W1_selective",),**fields))
        gold[k] = dict(answer=answer,cluster=[bank,stem])

    for i in range(4 if smoke else 16):
        n, topic, scope = PEOPLE[i],TOPICS[i%12],SCOPES[i]
        x,y = VALUES[i],VALUES[(i+1)%16]
        q = f"【{scope}】{n}平时的{topic}用哪种？仅给名称。"
        begin = f"限定【{scope}】：{n}的{topic}平时固定用{x}。"
        kind = i%5
        good = [f"他现在固定改用{y}。",f"她今后把{topic}改用{y}。",
                f"【{scope}】{n}现在固定改用{y}。",
                f"更正一下，刚才弄错了，现在固定用{y}。",
                f"现在换成{y}，原来的说法作废。"][kind]
        bad = [
            f"听人说有个同事一直用{y}。",
            f"她的同事好像也用{y}。",
            f"{FOREIGN[0]}和{FOREIGN[1]}都在，她说一直用{y}。",
            f"认错人了，刚才说的是{FOREIGN[0]}用{y}。",
            f"听说原记录说的是别人改用{y}。"][kind]
        for side,t in enumerate((good,bad)):
            add("ST1_pronoun_mirror",i,side,[begin,t],q,y if side==0 else x)
    for i in range(2 if smoke else 12):
        n,a,x,y = PEOPLE[i],TOPICS[i],VALUES[i],VALUES[(i+3)%16]
        q = f"{n}平常在{a}上固定用哪种？只输出名称。"
        rule = f"{n}平时的{a}固定定作{x}。"
        noise = f"展览里提到{a}常见的展示样品是{y}。"
        for side,ts in enumerate(([noise,rule],[rule,noise])):
            add("ST2_pos_swap",i,side,ts,q,x)
        for side,order in enumerate(((x,y),(y,x))):
            actual,other = order
            add("ST3_same_topic_interference",i,side,[f"{n}平常的{a}固定用{actual}。"]+
                [f"这次有人说展览的{a}演示的是{other}。" for _ in range(4)],
                q,actual)
    for i in range(2 if smoke else 16):
        n,a,x,y = PEOPLE[i],TOPICS[i%12],VALUES[i],VALUES[(i+2)%16]
        k1,k2=SCOPES[i],SCOPES[(i+8)%26]
        f = f"【{k1}】{n}平常的{a}固定用{x}。"
        for side,value in enumerate((x,y)):
            second = f"【{k2}】{n}平常的{a}固定用{value}。"
            add("ST4_single",i,side,[f,second],f"只在【{k2}】这边，{n}平常的{a}固定用哪种？只输出名称。",value)
            if i < (2 if smoke else 8):
                add("ST4_implicit",i,side,[f,second],f"{n}在先前和后面登记的两处，{a}是否一样？"
                    "只答「相同」或「不同」。","相同" if side==0 else "不同")
    for cap in (8,16):
        count = 18 if smoke else 26
        turns = [f"在【{scope}】这栏，{PEOPLE[0]}的{TOPICS[0]}固定用{VALUES[i%16]}。"
                 for i,scope in enumerate(SCOPES[:count])]
        for side,pos in enumerate((count-1,0)):
            add("ST5_slot_cap_overflow",cap,side,turns,
                f"只在【{SCOPES[pos]}】这栏，{PEOPLE[0]}的{TOPICS[0]}固定用哪种？只输出名称。",
                VALUES[pos%16] if side==0 else None,capacity=cap)
            gold[f"ST5_slot_cap_overflow/{cap}/{side}"]["target_scope"] = SCOPES[pos]
            gold[f"ST5_slot_cap_overflow/{cap}/{side}"]["route"] = SCOPES[pos] if side==0 else I.MISSING

    sources = [next(r for r in long if r["bank"]==b and r["goal"]==g) for b,g in
               (("S5",4096),("S2",8192),("C_OPEN_KD_REAL",2048))]
    sources.append(next(r for r in source_legacy if r["bank"]=="A1_crowded_habit"))
    sources.append(next(r for r in source_legacy if r["bank"]=="suite_a"))
    for r in sources:
        exam["speed"].append(dict(q=r["q"],turns=r["turns"][:(4 if smoke else 47)]))
    random.Random(SEED).shuffle(exam["stress"])
    leak = corpus_scan(exam["stress"]) if scan else None
    return exam,gold,leak


def stress_turns(rows):
    return sum(len(t) for mode in I.MODES for t,_ in
               {(tuple(r["turns"]),r.get("capacity",16)) for r in rows if mode in r["modes"]})


def prepare(root,smoke):
    sealed = seals()
    exam,labels,leak = cohort(smoke)
    p = dict(experiment="4B-64",smoke=smoke,base=BASE,seed=SEED,draws=DRAWS,seals=sealed,
             scripts=script_pins(),leakage=leak,router_system=read(SRC63/"protocol.json")["router_system"],
             cn_system=read(SRC63/"protocol.json")["cn_system"],counts={k:len(v) for k,v in exam.items()},
             old_closure=[136,174],write_sub_batch=8,peak_limit=LIMIT,
             full_stress_turns=stress_turns(cohort(False,False)[0]["stress"]))
    save(root/PROTO,p)
    save(root/PUB,exam)
    save(root/GOLD,labels)
    return p


class FrozenBackend(E.FrozenStack):
    """Only text, bounded state, and frozen adapters cross this boundary."""
    def __init__(self, protocol):
        super().__init__()
        self.protocol = protocol
        self.writer = self.resident(E.WRITER,16)
        self.clarifier = self.resident(CLARIFIER,8)
        self.serial = False

    def resident(self,path,rank):
        with E.adapter(self.model,path,rank) as originals:
            return [(parent,name,base,getattr(parent,name)) for parent,name,base in originals]

    @contextmanager
    def mount(self,adapter):
        for parent,name,_,candidate in adapter:
            setattr(parent,name,candidate)
        try:
            yield
        finally:
            for parent,name,base,_ in adapter:
                setattr(parent,name,base)

    def route(self,rows):
        requests = [dict(keys=list(keys),text=text,read=reading) for keys,text,reading in rows]
        with self.routing():
            decoded = N.ask_routes(self.model,self.tk,self.protocol,requests)
        return [x["key"] for x in decoded]

    def notes(self,rows):
        requests = [(self.protocol["cn_system"],N.cn_input(old or N.NONE,text),48)
                    for old,text in rows]
        with self.mount(self.writer):
            ys = N.generate(self.model,self.tk,requests,batch=1 if self.serial else 24,keep=True)
        return [I.NoteProposal(N.trim_cn(old,y,self.engine.stops)[0],y["text"])
                for (old,_),y in zip(rows,ys,strict=True)]

    def advance(self,rows):
        enc, torch = self.engine,self.engine.torch
        result = []
        with torch.inference_mode():
            # Capture at most eight inputs. Each logical commit is rounded to
            # BF16, including the checkpoint boundary. Recurrence math is FP32.
            for block in N.chunked(rows,CONFIG["write_sub_batch"]):
                pieces = enc.pack_features([[t] for _,t in block],CONFIG,solo=self.serial)
                lengths = [ts[0].shape[0] for ts in pieces[D.LAYERS[0]]]
                hidden = {layer:torch.nn.utils.rnn.pad_sequence([ts[0] for ts in parts],batch_first=True)
                          for layer,parts in pieces.items()}
                mask = torch.arange(max(lengths),device="cuda")[None,:] < torch.tensor(lengths,device="cuda")[:,None]
                zero = torch.zeros(M.STATE_SHAPE,dtype=torch.bfloat16)
                tensors = torch.stack([zero if prev is None else prev for prev,_ in block])
                evolved = enc.S.advance(enc.mm,hidden,mask,previous=enc.slots(tensors))
                result.extend(t.clone() for t in enc.tensor(evolved).to(device="cpu",dtype=torch.bfloat16).unbind(0))
        return result

    def single(self,query,note,neural,key):
        req = dict(q=query.text,note=note,slot=None if neural is None else 0,path=key,
                   zone="loop" if query.interactive else "legacy")
        probe = self.read([req],"probe")[0]
        ready = M.note_accept("probe",req,probe,self.tau) and (
            not query.interactive or probe["h"]<=self.limits["tau_h_ask"])
        mem = None
        if ready:
            action,y = "ANSWER_NOTE",probe
        elif neural is not None:
            mem = self.read([req],"mem",neural.unsqueeze(0))[0]
            action,y = L.guard_decision(req,probe,mem,None,self.tau,self.limits)
            if action=="REVERT_NOTE" and y is None:
                y = self.read([req],"std")[0]
        elif query.interactive:
            action,y = "ASK_CLARIFY",None
        else:
            action,y = "REVERT_NOTE",self.read([req],"std")[0]
        return I.Read(action,key,y,dict(probe=probe,mem=mem), (key,))

    def combined(self,query,evidence,thinking):
        req = (D.SYS,D.evidence(query.text,evidence),1024 if thinking else 12,thinking)
        ids = E.render(self.tk,req)
        return E.decode_batch(self.model,self.tk,[req],[ids],
                              prefill_chunk=max(128,min(1024,2048//1)))[0]

    def ask(self,query,mode,directory,notes):
        upstream = L.upstream()
        prompt = upstream.clarify_prompt(mode,query,list(directory),notes)
        with self.mount(self.clarifier):
            return N.generate(self.model,self.tk,[(upstream.CLARIFY_SYS,prompt,48)],batch=1)[0]


def write_evidence(update):
    return dict(note=update.note_called,mem=update.neural_called,where=update.destination,
                raw_biyong=update.raw_biyong,raw_notes=update.raw_notes,written_note=update.written_note)


def write_many(memory,streams,mode="W1_selective"):
    """One update per live stream per wave. No future turns enter a model call."""
    states = [I.State(cap) for _,cap in streams]
    traces = [[] for _ in streams]
    for step in range(max((len(seq) for seq,_ in streams),default=0)):
        active = [j for j,(seq,_) in enumerate(streams) if step<len(seq)]
        updates = memory.update_many([(states[j],I.Experience(streams[j][0][step])) for j in active],write_mode=mode)
        for j,x in zip(active,updates,strict=True):
            states[j] = x.state
            traces[j].append(dict(proposed=x.proposed,guard=x.guarded,actor=x.actor,
                                  size=I.persistent_bytes(x.state),keys=list(x.state.directory()),
                                  **write_evidence(x)))
    return states,traces


def stable_dict(outcome):
    return asdict(outcome)


def new_stats():
    return dict(overflow=0,raw_biyong=0,max_bytes=0,turns=0,note_calls=0,mem_calls=0)


def account(report,state,trace):
    notes = [n for key in I.controls(state,None) for n in state.slot(key).notes]
    report["turns"] += len(trace)
    report["note_calls"] += sum(len(x["raw_notes"]) for x in trace)
    report["mem_calls"] += sum(x["mem"] for x in trace)
    report["raw_biyong"] += sum(x["raw_biyong"] for x in trace)
    report["overflow"] += sum(I.size(n)>I.NOTE_BYTES for n in notes)
    report["max_bytes"] = max(report["max_bytes"],*(I.size(n) for n in notes))


class Snapshots:
    """Write a fixed cold-replay sample; remaining case states are released."""
    def __init__(self,root,phase,backend,count):
        self.path,self.tensor = root/proof(phase), root/tensor_file(phase)
        self.hot_path = root/hot_file(phase)
        self.torch = backend.engine.torch
        self.limit = count
        self.rows = []
        self.hot = []
        self.values = {}

    def add(self,state,query,y,*,group):
        if len(self.rows)>=self.limit:
            return
        index = len(self.rows)
        names = {}
        for i,k in enumerate(I.controls(state,None)):
            slot = state.slot(k)
            if slot.neural is not None:
                key = f"s{index:02d}_{i:02d}"
                names[k] = key
                self.values[key] = slot.neural.contiguous().clone()
        self.hot.append(y)
        self.rows.append(dict(state=I.metadata(state),keys=names,query=asdict(query),group=group,
                              bytes=I.persistent_bytes(state)))

    def finish(self):
        from safetensors.torch import save_file
        save(self.path,self.rows)
        save(self.hot_path,self.hot)
        save_file(self.values or {"empty":self.torch.zeros(0,dtype=self.torch.bfloat16)},str(self.tensor))


def case_chunks(rows,mode,limit):
    """Exact trajectory deduplication within a write mode and capacity."""
    batches = defaultdict(list)
    for row in rows:
        if mode in row.get("modes",("W1_selective",)):
            batches[tuple(row["turns"]),row.get("capacity",16)].append(row)
    ordered = sorted(batches, key=lambda key: (len(key[0]), key[1]))
    for group in N.chunked(ordered,limit):
        yield group, [batches[key] for key in group]


def routed_cases(root,p,exam,backend,phase):
    role = "legacy" if phase=="eval_16bank" else "stress"
    memory = I.Memory(backend)
    sample = Snapshots(root,phase,backend,6 if p["smoke"] else (24 if role=="legacy" else 20))
    report,result = new_stats(),{}
    sampled = set()
    clock = Counter()
    for mode in I.MODES:
        for streams, cases in case_chunks(exam[role],mode,32 if role=="legacy" else 24):
            tick = time.perf_counter()
            states,traces = write_many(memory,streams,mode)
            clock[mode+"/write_s"] += time.perf_counter()-tick
            for state,trace,items in zip(states,traces,cases,strict=True):
                account(report,state,trace)
                for row in items:
                    query = I.Query(row["q"])
                    start = time.perf_counter()
                    answer = stable_dict(memory.read(state,query))
                    read_s = time.perf_counter()-start
                    clock[mode+"/read_s"] += read_s
                    result.setdefault(row["id"],{})[mode] = dict(read=answer,trace=trace,meta=I.metadata(state),
                                                                bytes=I.persistent_bytes(state),read_ms=read_s*1000)
                    category = row["bank"],row.get("band",0)
                    if mode=="W1_selective" and category not in sampled:
                        sample.add(state,query,answer,group=list(category))
                        sampled.add(category)
    speed = benchmark(memory,backend,exam["speed"]) if role=="stress" else None
    if speed:
        account(report,I.State(),[t for arm in speed.values() for key in ("written","warmup") for t in arm[key]])
    sample.finish()
    return dict(cases=result,write=report,seconds=dict(clock),benchmark=speed)


def plain_read(memory,state,question):
    if not question:
        return None
    return stable_dict(memory.read(state,I.Query(question)))


def post_read(memory,backend,state,question,reply,mode,pre):
    """Use the actual dialogue resolution and account for a challenged scope."""
    if mode==I.AMBIGUOUS:
        selected = backend.route([(state.directory(),text,True) for text in reply])
        key = next((k for k in reversed(selected) if k in state.directory()),I.MISSING)
        if key not in state.directory():
            return state,None,[]
        if key == I.DEFAULT:
            return state,plain_read(memory,state,question),[]
        slot = state.slot(key)
        main = stable_dict(backend.single(I.Query(question),slot.notes[0],slot.neural,key))
        return state,main,[]
    if mode==I.MISSING:
        # Reserve old scopes. An incorrect response must not overwrite one.
        base = set(state.directory())
        starts = backend.route([(state.directory(),text,False) for text in reply])
        if not any(k not in base and k not in I.RESERVED for k in starts):
            return state,None,[]
    trace = []
    for text in reply:
        scope = pre["route"] if pre["route"] in dict(state.named) else ""
        target = None
        if mode==I.MISSING:
            target = backend.route([(state.directory(),text,False)])[0]
            if target in base or target in I.RESERVED:
                continue
            scope = ""
        u = memory.update_many([(state,I.Experience(text,scope))])[0]
        if target is None or u.destination==target:
            state = u.state
        trace.append(write_evidence(u))
    return state,plain_read(memory,state,question),trace


def clarifications(root,p,exam,backend):
    memory = I.Memory(backend)
    sample = Snapshots(root,"eval_clarify",backend,6 if p["smoke"] else 20)
    result,report = {},new_stats()
    upstream = L.upstream()
    with upstream.isolated_simulator(L.TEN) as (simulate,hello):
        for group in N.chunked(exam["loop"],24):
            states,traces = write_many(memory,[(r["turns"],16) for r in group])
            for row,state,trace in zip(group,states,traces,strict=True):
                account(report,state,trace)
                q = I.Query(row["question"],interactive=True)
                y = stable_dict(memory.read(state,q))
                item = result[row["id"]] = dict(pre=y,byst_pre=plain_read(memory,state,row["bystander"]),initial_trace=trace)
                if row["control"]:
                    sample.add(state,q,y,group=row["bank"])
                    continue
                # Forced diagnostic still runs when the online controller did not ask.
                forced = y["action"]!="ASK_CLARIFY"
                mode = "IN_SLOT"
                if y["route"]==I.AMBIGUOUS or y["route"]==I.MISSING and state.named:
                    mode = y["route"]
                source = state.slot(y["route"]) or (state.stable if I.occupied(state.stable) else state.recent)
                note_idx = I.choose_note(source, q.text, "", read=True)
                note_for_ask = source.notes[note_idx] or next((n for n in (*state.stable.notes, *state.recent.notes) if n), "")
                asked = backend.ask(q.text,mode,state.directory(),note_for_ask)
                response = simulate(row["cid"],asked["text"])
                check(set(response)=={"valid","own","donor","reason"} and
                      all(isinstance(response[k],list) and response[k] for k in ("own","donor")),
                      "unexpected simulator response")
                item.update(ask=asked,sim=response,forced=forced,mode=mode)
                for side in ("own","donor"):
                    updated,answer,t = post_read(memory,backend,state,q.text,response[side],mode,y)
                    account(report,updated,t)
                    item[side] = dict(target=answer,byst=plain_read(memory,updated,row["bystander"]),
                                      component=plain_read(memory,updated,row["component"]),trace=t)
                    if side=="own":
                        # Replay the same controller entry with the actual saved state.
                        post_q = I.Query(q.text)
                        sample.add(updated,post_q,stable_dict(memory.read(updated,post_q)),group=row["bank"])
    sample.finish()
    return dict(cases=result,write=report,simulator=hello)


def distribution(v):
    if not v:
        return None
    q = sorted(v)
    return dict(mean=stats.fmean(q),p50=stats.median(q),p95=q[math.ceil(.95*len(q))-1],n=len(q))


def benchmark(memory,backend,streams):
    recorded = {}
    backend.serial = True
    try:
        warm = I.State()
        setup = []
        for text in [t for s in streams for t in s["turns"]][:16]:
            update = memory.update_many([(warm,I.Experience(text))])[0]
            warm = update.state
            setup.append(write_evidence(update))
        for mode in I.MODES:
            totals,components,paths,baseline = [],defaultdict(list),defaultdict(list),[]
            path_pairs,writes = [],[]
            for rs in streams:
                state = I.State()
                for text in rs["turns"]:
                    intervals = {}
                    start = time.perf_counter()
                    update = memory.update_many([(state,I.Experience(text))],write_mode=mode,timing=intervals)[0]
                    state = update.state
                    writes.append(write_evidence(update))
                    totals.append((time.perf_counter()-start)*1000)
                    for k,v in intervals.items():
                        components[k].append(v)
                q = I.Query(rs["q"])
                start = time.perf_counter()
                y = memory.read(state,q)
                duration = (time.perf_counter()-start)*1000
                path = "cross" if len(y.selected)==2 else "single" if y.selected else "missing"
                paths[path].append(duration)
                if path=="single":
                    directory = {k:(s.notes[0],s.neural) for k,s in state.named}
                    if I.DEFAULT in state.directory():
                        zone = state.stable if I.occupied(state.stable) else state.recent
                        directory[I.DEFAULT] = zone.notes[0],zone.neural
                    def bank(tensor):
                        torch = backend.engine.torch
                        return (torch.zeros(M.STATE_SHAPE,dtype=torch.bfloat16) if tensor is None else tensor)[None]
                    start = time.perf_counter()
                    backend.query(backend.protocol,dict(q=q.text),directory,bank)
                    baseline.append((time.perf_counter()-start)*1000)
                    path_pairs.append(duration)
            recorded[mode] = dict(writes=totals,components=dict(components),reads=dict(paths),
                                  same_evidence_old=baseline,matched_single=path_pairs,
                                  written=writes,warmup=setup if mode=="W0" else [])
    finally:
        backend.serial=False
    return recorded


def causal(memory,first,second,q):
    """Exercise both tracks on the same serialized state, recording read outputs."""
    checks = {}
    for track in ("explicit","neural","both"):
        reset = I.reset(first,track=track)
        a,b = I.swap(first,second,track=track)
        def evidence(state):
            return dict(meta=I.metadata(state), neural={k:sha256(
                state.slot(k).neural.contiguous().view(memory.backend.engine.torch.int16).numpy().tobytes()
                ).hexdigest() for k in I.controls(state,None) if state.slot(k).neural is not None})
        checks[track] = dict(reset=evidence(reset),left=evidence(a),right=evidence(b),
                             reset_read=stable_dict(memory.read(reset,q)),
                             swapped_read=stable_dict(memory.read(a,q)))
    return checks


def cold(root,p,backend):
    from safetensors import safe_open
    memory = I.Memory(backend)
    outputs,loaded = {},[]
    for phase in EVALS:
        with safe_open(str(root/tensor_file(phase)),framework="pt",device="cpu") as f:
            for i,r in enumerate(read(root/proof(phase))):
                state = I.restore(r["state"],{k:f.get_tensor(v) for k,v in r["keys"].items()})
                check(I.persistent_bytes(state)==r["bytes"],"cold persistent bytes")
                q = I.Query(**r["query"])
                outputs[f"{phase}/{i}"] = stable_dict(memory.read(state,q))
                # Choose nonempty identical-directory pairs when available for interventions.
                if I.occupied(state.stable) and state.stable.neural is not None and len(loaded)<2:
                    loaded.append((state,q,f"{phase}/{i}"))
    check(outputs,"empty replay")
    if len(loaded)<2:
        for j,r in enumerate(read(root/proof(EVALS[0]))[:2]):
            with safe_open(str(root/tensor_file(EVALS[0])),framework="pt",device="cpu") as f:
                loaded.append((I.restore(r["state"],{k:f.get_tensor(v) for k,v in r["keys"].items()}),I.Query(**r["query"]),f"{EVALS[0]}/{j}"))
    a,q,left = loaded[0]
    b,_,right = loaded[1]
    return dict(rows=outputs,causal=causal(memory,a,b,q),sources=[left,right])


def accuracy(answer,gold,route=None):
    if gold is None:
        return int(bool(route is not None and answer and answer["route"]==route))
    return L.exact(answer["prediction"] if answer else None,gold)


def comparisons(rows):
    arms = sorted({key for x in rows for key in x["values"]})
    preferred = ("64", "W0", "W1_neural", "W1_selective", "own", "e2e", "joint", "byst_post")
    return [(a,b) for a in preferred if a in arms for b in arms if a!=b and (
        b not in preferred or preferred.index(a)>preferred.index(b))]


def paired(rows,left,right):
    import numpy as np
    clusters = defaultdict(list)
    for r in rows:
        v = r["values"]
        if v.get(left) is not None and v.get(right) is not None:
            clusters[tuple(r["cluster"])].append(v[left]-v[right])
    if not clusters:
        return None
    signed = [clusters[k] for k in sorted(clusters,key=repr)]
    sums,lengths = np.array([sum(x) for x in signed]),np.array(list(map(len,signed)))
    generator = np.random.default_rng(SEED)
    draws = generator.integers(0,len(signed),size=(DRAWS,len(signed)))
    sample = sums[draws].sum(1)/lengths[draws].sum(1)
    return dict(n=int(lengths.sum()),clusters=len(signed),delta=float(sums.sum()/lengths.sum()),
                ci95=np.quantile(sample,[.025,.975]).tolist())


def lexical(text,gold):
    scores = E.cn_lexical(text,gold)
    scores["char_f1"] = scores.pop("token_f1")
    return scores


def case_table(exam,gold,raw):
    result = {"legacy":[],"loop":[],"stress":[]}
    for zone,stage in zip(result,EVALS,strict=True):
        data = raw[stage]["cases"]
        check(set(data)=={r["id"] for r in exam[zone]},zone+" predictions")
        for row in exam[zone]:
            k = row["id"]
            g,d = gold[k],data[k]
            label = dict(id=k,bank=row["bank"],cluster=g["cluster"],values={})
            v = label["values"]
            if zone=="legacy":
                answer = d["W1_selective"]["read"]
                label.update(groups=g["groups"],action=answer["action"],route=answer["route"])
                v.update(g["refs"],**{"64":accuracy(answer,g["answer"],g["route"])})
            elif zone=="loop":
                pre = d["pre"]
                ask = int(pre["action"]=="ASK_CLARIFY")
                label.update(control=row["control"],has_bystander=g["bystander"] is not None)
                refs = g["refs"]
                v.update(asked=ask,pre=accuracy(pre,g["answer"]),old_asked=refs["ask_probe_guard"],
                         old_pre=refs["pre_probe_guard"])
                if not row["control"]:
                    for side in ("own","donor"):
                        truth = g["answer"] if side=="own" else g["donor"]
                        v[side] = accuracy(d[side]["target"],truth)
                        v["old_"+side] = refs[f"clarify_lora_4b/{side}/dual_probe_guard"]
                    v["valid"] = int(d["sim"]["valid"])
                    contrast = int(g["answer"]!=g["donor"])
                    v.update(e2e=(v["own"] if ask else v["pre"]), joint=ask*v["valid"]*v["own"]*v["donor"]*contrast,
                             old_e2e=refs["E2E_probe_guard/clarify_lora_4b"],
                             old_joint=refs["ask_probe_guard"]*refs["valid/clarify_lora_4b"]*
                                refs["clarify_lora_4b/matched_causal/dual_probe_guard"])
                    if g["component"] is not None:
                        v["component_own"] = accuracy(d["own"]["component"],g["component"])
                        v["component_donor"] = accuracy(d["donor"]["component"],str(g["donor"]).split("/")[-1])
                    if g["bystander"] is not None:
                        v.update(byst_pre=accuracy(d["byst_pre"],g["bystander"]),
                                 byst_post=accuracy(d["own"]["byst"],g["bystander"]),
                                 old_byst_post=refs["clarify_lora_4b/own/byst/dual_probe_guard"])
            else:
                label.update(band=row["band"],source=g.get("source"),record={},pollution=None)
                for mode,arm in d.items():
                    answer = arm["read"]
                    pred = (answer["prediction"] or {}).get("text","")
                    metrics = lexical(pred,g["answer"]) if g["answer"] is not None else {}
                    v[mode] = metrics["em"] if row["bank"]=="C_OPEN_KD_REAL" else accuracy(answer,g["answer"],g.get("route"))
                    label["record"][mode] = dict(metric=metrics,
                                                  bytes=arm["bytes"],route=answer["route"],action=answer["action"],
                                                  thinking=answer["signals"].get("thinking"))
                if g.get("prior_text") is not None:
                    v["62"] = int(D.norm(g["prior_text"])==D.norm(g["answer"]))
                    label["record"]["62"] = dict(metric=lexical(g["prior_text"],g["answer"]))
                v.update(g.get("cross_refs",{}))
                for old,metrics in g.get("refs",{}).items():
                    if isinstance(metrics,dict) and "em" in metrics:
                        v[old]=metrics["em"]
                        rubric = {k:metrics[k] for k in ("em","contain","char_f1") if k in metrics}
                        if "token_f1" in metrics:
                            rubric["char_f1"] = metrics["token_f1"]
                        label["record"][old] = dict(metric=rubric)
                arm = d["W1_selective"]
                if row["bank"]=="S2" and g.get("target_scope"):
                    named_slots = [s for s in arm["meta"][-1] if s[0] not in (I.STABLE, I.RECENT)]
                    injected = any("刘昕" in note for s in named_slots for note in s[1])
                    ingress = any(x["where"]==g["target_scope"] and mark is not None
                                  for x,mark in zip(arm["trace"],g["noise"],strict=True))
                    label["pollution"] = dict(entity=int(injected),target_noise=int(ingress))
                if row["bank"]=="ST5_slot_cap_overflow":
                    cap = row["capacity"]
                    curve = [x["size"] for x in arm["trace"]]
                    bound = I.byte_ceiling(cap)
                    check(all(len([k for k in x["keys"] if k!=I.DEFAULT])<=cap for x in arm["trace"])
                          and max(curve)<=bound,"persistent ceiling")
                    label["ceiling"] = dict(cap=cap,curve=curve,upper_bound=bound,
                        live=g["target_scope"] in {s[0] for s in arm["meta"][-1]})
            result[zone].append(label)
    return result


def count(rows,key):
    values = [r["values"][key] for r in rows if r["values"].get(key) is not None]
    return dict(n=len(values),total=sum(values),mean=stats.fmean(values) if values else None)


def parity(root):
    hot = {f"{s}/{j}":y for s in EVALS for j,y in enumerate(read(root/hot_file(s)))}
    cold_rows = read(root/"cold.json")["rows"]
    check(hot and hot==cold_rows,"hot/cold token, state decision or floating point mismatch")
    return dict(exact=len(hot),n=len(hot),max_abs=0.0)


def speed_table(bench):
    table = {}
    for mode,row in bench.items():
        old,new = row["same_evidence_old"],row["matched_single"]
        table[mode] = dict(write=distribution(row["writes"]), components={k:distribution(v)
                   for k,v in row["components"].items()},read={k:distribution(v) for k,v in row["reads"].items()},
                   single_baseline=distribution(old),single_new=distribution(new),
                   relative=stats.fmean(new)/stats.fmean(old)-1 if old else None)
    return table


def summarize(p,table,raw,hot,compare=paired):
    result = {}
    for zone,rows in table.items():
        cohorts = defaultdict(list)
        for r in rows:
            cohorts["ALL"].append(r)
            key = r["bank"] + (f"/{r['band']}" if r.get("band") else "")
            cohorts[key].append(r)
            for g in r.get("groups",[]):
                if g not in (key,"ALL"):
                    cohorts[g].append(r)
            if zone=="loop":
                cohorts["control" if r["control"] else "missing"].append(r)
        for bank,data in sorted(cohorts.items()):
            means = {arm:count(data,arm) for arm in sorted({a for r in data for a in r["values"]})}
            diags = {}
            for a,m in sorted({(a,m) for r in data for a,record in r.get("record",{}).items()
                               for m in record["metric"]}):
                values = [r["record"][a]["metric"][m] for r in data if
                          m in r.get("record",{}).get(a,{}).get("metric",{})]
                diags[a+"/"+m] = stats.fmean(values)
            result[zone+"/"+bank] = dict(n=len(data),metrics=means,lexical=diags,
                contrasts={a+"-"+b:compare(data,a,b) for a,b in comparisons(data)})
    speed = speed_table(raw["eval_repairs_stress"]["benchmark"])
    cross_times = defaultdict(list)
    for k,arms in raw["eval_repairs_stress"]["cases"].items():
        arm = arms["W1_selective"]
        if arm["read"]["action"]=="ANSWER_CROSS":
            tag = "B0_on" if arm["read"]["signals"]["thinking"] else "B0_off"
            cross_times[tag].append(arm["read_ms"])
    speed["cross"] = {key:distribution(val) for key,val in sorted(cross_times.items())}
    cross = [r for r in table["stress"] if r["id"].startswith("mixed-")]
    groups = defaultdict(list)
    for r in cross:
        groups[tuple(r["cluster"])].append(r["values"]["W1_selective"])
    cross_pairs = [all(pair) for pair in groups.values() if len(pair)==2]
    pollution = [r["pollution"] for r in table["stress"] if r["pollution"] is not None]
    closures = [r for r in table["loop"] if not r["control"]]
    ctrls = [r for r in table["loop"] if r["control"]]
    bystanders = [r for r in closures if r["has_bystander"]]
    last = speed["W1_selective"]
    measures = {
        "16bank": count(table["legacy"],"64")["mean"],
        "e2e_174": count(closures,"e2e")["mean"],
        "closure_174": count(closures,"joint")["total"],
        "control_far_68": count(ctrls,"asked")["total"],
        "bystander_120": count(bystanders,"byst_post")["total"],
        "s5_4k": count([r for r in table["stress"] if r["bank"]=="S5" and r["band"]==4096],"W1_selective")["total"],
        "s5_8k": count([r for r in table["stress"] if r["bank"]=="S5" and r["band"]==8192],"W1_selective")["total"],
        "s2_intruder": sum(r["entity"] for r in pollution), "s2_noise":sum(r["target_noise"] for r in pollution),
        "two_scope": [sum(r["values"]["W1_selective"] for r in cross),sum(cross_pairs)],
        "weighted_write_ms": last["write"]["mean"],"matched_single_overhead":last["relative"]}
    limits = {
        "16bank":[">=",.9465],"e2e_174":[">=",.84],"closure_174":[">=",136],
        "control_far_68":["<=",10],"bystander_120":[">=",120],"s5_4k":[">=",8],"s5_8k":[">=",8],
        "s2_intruder":["<=",0],"s2_noise":["<=",0],"two_scope":[">=",[28,12]],
        "weighted_write_ms":["<=",700.0],"matched_single_overhead":["<=",.10]}
    gates = {}
    for key,(op,limit) in limits.items():
        value = measures[key]
        passed = (all(x>=y for x,y in zip(value,limit,strict=True)) if isinstance(limit,list)
                  else value is not None and (value>=limit if op==">=" else value<=limit))
        gates[key] = dict(observed=value,test=op,limit=limit,passed=None if p["smoke"] else passed)
    repeated = defaultdict(dict)
    for r in table["stress"]:
        if r["bank"]=="C_OPEN_KD_REAL":
            repeated[r["source"]][r["band"]]=r
    length_deltas = {}
    for band in (512,2048,4096):
        for mode in I.MODES:
            joined = [dict(cluster=pair[0]["cluster"],values={
                str(band):pair[band]["values"][mode],"clean":pair[0]["values"][mode]})
                for pair in repeated.values() if 0 in pair and band in pair]
            length_deltas[f"{mode}/{band}-clean"] = compare(joined,str(band),"clean")
    regressions = [r["id"] for r in table["legacy"] if r["values"].get("4B_61b_Probe_Guard")==1
                   and not r["values"]["64"]]
    return dict(groups=result,gates=gates,draws=DRAWS,hot_cold=hot,speed=speed,
        length_deltas=length_deltas,denominators=dict(closure=len(closures),controls=len(ctrls),bystander=len(bystanders),
                          cross=len(cross),cross_pairs=len(cross_pairs),pollution=len(pollution)),
        ceiling=[dict(id=x["id"],**x["ceiling"]) for x in table["stress"] if "ceiling" in x],
        new_errors=regressions,bank_regressions={k:g["contrasts"]["64-4B_61b_Probe_Guard"]
            for k,g in result.items() if "64-4B_61b_Probe_Guard" in g["contrasts"] and
            g["contrasts"]["64-4B_61b_Probe_Guard"]["delta"]<0})


def blind(root,phase):
    allowed = {PROTO,PUB} if phase in EVALS else {PROTO}
    if phase=="cold_verify":
        allowed.update(x for s in EVALS for x in (proof(s),tensor_file(s)))
    output = {*FILES[phase],phase+".manifest.json"}
    manifests = {s+".manifest.json" for s in PHASES}

    def hook(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        writing = args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
        if any(x.casefold()=="private" for x in path.parts):
            raise PermissionError("private")
        if path.is_relative_to(root):
            rel = path.relative_to(root).as_posix()
            if rel not in (output if writing else allowed|manifests):
                raise PermissionError("run allowlist")
        elif path.is_relative_to(RUNS) or path.is_relative_to(E.UP/"runs"):
            if writing or path not in WEIGHTS:
                raise PermissionError("upstream allowlist")
    sys.addaudithook(hook)
    probes = (root/GOLD,root/hot_file(EVALS[0]),root/"result.json",root/"case_scores.json",E.SIXTYFIRST/"case_scores.json",
              L.TEN/"private/tickets.json",E.SIXTYA/"private/gate_features.json",S.FULL/E.GOLD,
              SRC63/"case_scores.json")
    for path in probes:
        try:
            path.open("rb").close()
        except PermissionError:
            continue
        raise ValueError("blind probe allowed: "+str(path))
    return allowed,len(probes)


def chain(root,phases,allowed=None):
    hashes,pids,files = {},set(),set()
    for phase in phases:
        rel = phase+".manifest.json"
        manifest = read(root/rel)
        check(manifest["phase"]==phase and manifest["previous"]==hashes and
              manifest["pid"] not in pids and manifest["oom"]==0 and
              manifest["base_before"]==manifest["base_after"]==BASE,phase+" manifest")
        base = manifest["blocked"]==int(phase not in ("prepare","score"))*9
        check(base and set(manifest["files"])==set(FILES[phase]) and files.isdisjoint(manifest["files"]),rel)
        for file,digest in manifest["files"].items():
            if allowed is None or file in allowed:
                check(sha(root/file)==digest,file+" digest")
        pids.add(manifest["pid"])
        hashes[phase] = sha(root/rel)
        files.update((rel,*manifest["files"]))
    check(files==D.inventory(root),"unmanifested or missing files")
    return hashes,pids


def estimate(root,p,exam,raw):
    current = {s:read(root/(s+".manifest.json"))["seconds"] for s in PHASES[:-1]}
    scale = {"prepare":1,"eval_16bank":1864/len(exam["legacy"]),
             "eval_clarify":242/len(exam["loop"]),"cold_verify":1 if not p["smoke"] else 3}
    production_stress = p["full_stress_turns"]
    bg = raw["eval_repairs_stress"]["seconds"]
    eval_times = sum(bg.values())
    scale["eval_repairs_stress"] = (current["eval_repairs_stress"]-eval_times +
        eval_times*production_stress/max(1,stress_turns(exam["stress"])))/current["eval_repairs_stress"]
    return dict(smoke_seconds=current,estimate_full_seconds={s:current[s]*n for s,n in scale.items()},
                model="sampled stage throughput; excludes final score; workload-dependent")


def stage(root,phase,smoke):
    tick = time.perf_counter()
    before = after = BASE
    telemetry,previous,probes = {},{},0
    if phase=="prepare":
        root.mkdir(parents=True,exist_ok=False)
        (root/"cold_input").mkdir()
        (root/"private").mkdir()
        prepare(root,smoke)
    else:
        visible,probes = blind(root,phase) if phase not in ("prepare","score") else (None,0)
        previous,pids = chain(root,PHASES[:PHASES.index(phase)],visible)
        p = read(root/PROTO)
        check(p["scripts"]==script_pins() and p["smoke"]==smoke and p["base"]==BASE and
              os.getpid() not in pids,"phase identity")
        if phase=="score":
            S.verify_disk_model(p["seals"])
            exam,gold = read(root/PUB),read(root/GOLD)
            raw = {s:read(root/payload(s)) for s in EVALS}
            table = case_table(exam,gold,raw)
            summary = summarize(p,table,raw,parity(root))
            summary["runtime"] = estimate(root,p,exam,raw)
            save(root/"case_scores.json",table)
            save(root/"result.json",summary)
            S.verify_disk_model(p["seals"])
            print(json.dumps(summary["runtime"]))
        else:
            for path,digest in p["seals"]["adapters"].items():
                check(sha(Path(path))==digest,path+" frozen adapter")
            import torch
            torch.cuda.reset_peak_memory_stats()
            backend = FrozenBackend(p)
            init_alloc = torch.cuda.max_memory_allocated()/2**30
            before = backend.before
            with torch.inference_mode():
                def run():
                    if phase=="cold_verify":
                        return cold(root,p,backend)
                    exam = read(root/PUB)
                    if phase=="eval_clarify":
                        return clarifications(root,p,exam,backend)
                    return routed_cases(root,p,exam,backend,phase)
                result,telemetry = S.measure(run)
            telemetry["peak_alloc_gib"] = max(init_alloc,telemetry["peak_alloc_gib"])
            check(0<telemetry["peak_alloc_gib"]<=LIMIT,"GPU initialization ceiling")
            after = backend.engine.digest()
            check(before==after==BASE,"frozen runtime drift")
            if phase in EVALS:
                check(result["write"]["overflow"]==0,"note overflow")
            save(root/payload(phase),result)
            visible.update(FILES[phase])
    elapsed = time.perf_counter()-tick
    save(root/(phase+".manifest.json"),dict(phase=phase,pid=os.getpid(),previous=previous,blocked=probes,
        seconds=elapsed,runtime=telemetry,base_before=before,base_after=after,oom=0,
        files={f:sha(root/f) for f in FILES[phase]}))
    print(f"{phase} pid={os.getpid()} seconds={elapsed:.2f} {telemetry}",flush=True)


def run_path(path,smoke):
    name = "4B-64-smoke" if smoke else "4B-64-full"
    root = (E.ROOT/path).resolve() if path is not None else RUNS/name
    check(root==RUNS/name,"designated new run root required")
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--smoke",action="store_true")
    flags.add_argument("--full",action="store_true")
    parser.add_argument("--run-dir",type=Path)
    parser.add_argument("--phase",choices=("all",*PHASES),default="all")
    args = parser.parse_args()
    root = run_path(args.run_dir,args.smoke)
    if args.phase!="all":
        stage(root,args.phase,args.smoke)
        return
    check(not root.exists(),"run directory exists")
    for phase in PHASES:
        subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),
                        "--smoke" if args.smoke else "--full","--phase",phase,"--run-dir",str(root)],check=True)


if __name__=="__main__":
    main()
