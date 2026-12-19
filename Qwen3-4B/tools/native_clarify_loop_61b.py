"""4B-61b: native clarification LoRA and blinded, guarded three-path writeback."""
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
from unittest.mock import patch

sys.dont_write_bytecode = True
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import native_memkv_dual_61a as A

N, C, D = A.N, A.C, A.D
check, read, save, sha = A.check, A.read, A.save, A.sha
ROOT, UP, RUNS = A.ROOT, A.UP, A.RUNS
CACHE = ROOT / ".cache/experiments/runs"
TEN, FIFTEEN = UP/"runs/1.7B-10-full", UP/"runs/1.7B-15-full"
SIXTYA, SIXTYB = RUNS/"4B-61a-full", A.SOURCE
UPSTREAM = {
    SIXTYA:"6f142d206f667a51a7fdd6ae01a3d22360e378c602e2342503f105a422cd65e3",
    SIXTYB:A.SOURCE_PINS[SIXTYB],
    FIFTEEN:A.SOURCE_PINS[FIFTEEN],
    TEN:"0f5077eacdab4b109d4fe26638997ac8f6ccbc16112030c0b18ee98395c48233",
}
PHASES = ("prepare","train_clarify","interact","cold_eval","cold_verify","score")
PUB = "cold_input/public_cases.json"
TAU = "cold_input/guard_thresholds_4b.json"
CL = "cold_input/clarify_4b.safetensors"
JOBS, STATES = "cold_input/post_jobs.json", "cold_input/post_states_bf16.safetensors"
TRAIN, GOLD, TRACE = "private/clarify_train_dev.json","private/cases.json","private/interact_trace.json"
HOT, PRED = "hot_ref.json","cold_predictions.json"
FROZEN = (C.ADAPTER["router"],C.ADAPTER["writer"],A.MEM,A.GATES,A.TAU)
FILES = {
    "prepare":("protocol.json",PUB,TAU,TRAIN,GOLD,*FROZEN),
    "train_clarify":(CL,"clarify_summary.json"),
    "interact":(JOBS,STATES,TRACE,HOT,"interact_summary.json"),
    "cold_eval":(PRED,),
    "cold_verify":("cold.json",),
    "score":("case_scores.json","static_scores.json","result.json"),
}
BLIND = {"interact":{PUB,TAU,CL,*FROZEN}, "cold_eval":{JOBS,STATES,A.MEM,A.GATES,A.TAU,TAU},
         "cold_verify":{JOBS,STATES,A.MEM,A.GATES,A.TAU,TAU}}
ASKERS = ("clarify_lora_4b","bare_4b_std","bare_4b_07")
POLICIES = ("std","probe","probe_guard")
READERS = ("note_only", *("dual_"+k for k in POLICIES))
HARD = {"S2b_ambiguous","S4a_action","S4b_subtract"}
CONFIG = dict(steps=600, eval_every=150, warmup=45, micro=2, accum=4,
              lr=1e-4,min_lr=1e-5,weight_decay=.05,dropout=.05,grad_clip=1.,
              seed=611201,rank=8,ask_cap=48)
SEED, DRAWS = CONFIG["seed"],10000
VOCAB_PATCH = {
    "TRAIN_SCOPES":{"乐团提琴":"缂帛提琴","试训前期":"垒阵前期"},
    "DEV_SCOPES":{"巡查后期":"勘甃后期","制琴帮手":"斫桐帮手","试演时段":"校弦时段"},
    "DEV_ITEMS":{"湘妃竹":"苍玉节","实木":"棱檀板","铸铁":"乌锡架"},
}


@lru_cache(maxsize=1)
def upstream():
    sys.path.insert(0,str(UP/"tools"))
    import clarify_loop_10 as U
    check(Path(U.__file__).resolve()==UP/"tools/clarify_loop_10.py","unexpected clarify imports")
    return U


def sources():
    check(sha(D.MODEL/"SHA256SUMS.txt")==A.MODEL_PIN and sha(A.LIB)==A.LIB_PIN,"official asset pins")
    records = dict(line.split()[::-1] for line in (D.MODEL/"SHA256SUMS.txt").read_text("utf8").splitlines())
    files = {name.lstrip("*"):pin for name,pin in records.items()}
    check(len(files)==12 and all(sha(D.MODEL/k)==v for k,v in files.items()),"official weight files")
    seals = {}
    for root,expected in UPSTREAM.items():
        terminal = root/"score.manifest.json"
        check(sha(terminal)==expected,root.name)
        chain, inventory = {},{}
        for stage,pin in (read(terminal)["previous"]|{"score":expected}).items():
            location = root/(stage+".manifest.json")
            row = read(location)
            check(sha(location)==pin and row["phase"]==stage and row["previous"]==chain and
                  row["files"].keys().isdisjoint(inventory),str(location))
            inventory.update(row["files"])
            chain[stage] = pin
        for key,pin in inventory.items():
            check(sha(root/key)==pin,f"sealed file mismatch {root.name}/{key}")
        seals[root.name] = dict(chain=chain,files=inventory)
    return dict(model=files,model_seal=A.MODEL_PIN,memkv_code=A.LIB_PIN,runs=seals)


def script_pins():
    paths = [Path(__file__),Path(__file__).with_name("audit_native_clarify_loop_61b.py"),
             *map(lambda m:Path(m.__file__),(A,C,N,D)),UP/"tools/clarify_loop_10.py"]
    return {p.name:sha(p) for p in paths}


def calibration(dev, thresholds):
    probe = dev["probe"]
    h = sorted({x["h"] for x in probe})
    candidates = sorted({.05,.40,*((a+b)/2 for a,b in zip(h,h[1:]) if .05<=(a+b)/2<=.40)})
    positive = [r for r in probe if r["label"]==1]
    negative = [r for r in probe if r["label"]==0]
    check(positive and negative and all(math.isfinite(x) and x>=0 for x in h),"dev probe calibration")
    curve = []
    for limit in candidates:
        def accept(r):
            return r["prob"]>=thresholds["probe"] and "信息不足" not in r["text"] and r["h"]<=limit
        tp,tn = sum(map(accept,positive)),sum(not accept(x) for x in negative)
        curve.append(dict(tau=limit,balanced=(tp/len(positive)+tn/len(negative))/2,
                          accuracy=(tp+tn)/len(probe),tp=tp,tn=tn))
    best = max(curve,key=lambda x:(x["balanced"],x["accuracy"],-x["tau"]))
    return dict(tau_h_ask=best["tau"],tau_h_keep=min(.01,float(D.np.quantile([r["h"] for r in positive],.90))),
        tau_h_mem_uncertain=max(.50,float(D.np.quantile([r["h"] for r in dev["mem"] if r["label"]==1],.40))),
        tau_shield_p=.15, dev_n=len(probe), dev_positive=len(positive), candidates=curve)


def materials():
    u = upstream()
    vocabulary = {}
    for field,replacements in VOCAB_PATCH.items():
        value = getattr(u,field)
        for old,new in replacements.items():
            check(old in value,"inactive vocabulary correction")
            value = value.replace(old,new)
        vocabulary[field] = value
    with patch.multiple(u,**vocabulary):
        pools = {split:list(u.clarify_samples(dev)) for split,dev in (("train",False),("dev",True))}
        inventory = {split:u.pool_inventory(dev,pools[split]) for split,dev in (("train",False),("dev",True))}
    for split,size in (("train",800),("dev",28)):
        counts = Counter(r["bucket"] for r in pools[split])
        check(len(counts)==6 and set(counts.values())=={size},"clarification buckets")
    return pools,inventory


def leakage(inventory):
    u = upstream()
    base = read(SIXTYB/C.PUB)
    ten = read(TEN/"private/cases.json")
    exams = {k:base[k] for k in ("legacy","episodes","cn","router","loop")} | {
        "cases":ten,"tickets":read(TEN/"private/tickets.json")}
    lexical = {"name","scope","alias","attr","value"}
    # Names, scenes and values are checked as substrings. Compare whole rendered
    # utterances as well, including 10's target and donor tickets.
    report = {}
    train,dev = inventory["train"],inventory["dev"]
    report["train/dev"] = {k:len(train[k] & dev[k]) for k in train}
    for label,rows in exams.items():
        text = {u.T.canon(s) for s in N.strings(rows)}
        all_text = "\n".join(text)
        patterns = {u.T.template(s) for s in text if "{" in s}
        for split,bins in inventory.items():
            report[f"{split}/{label}"] = {k:sum(x in all_text for x in terms) if k in lexical else
                len(terms & (patterns if k=="template" else text)) for k,terms in bins.items()}
    check(not any(x for stats in report.values() for x in stats.values()),
          f"zero-leakage violations {[(k,v) for k,v in report.items() if any(v.values())]}")
    return report


def exam(smoke):
    public = read(TEN/PUB)
    baseline = {r["id"]:r for r in read(SIXTYB/C.PUB)["loop"]}
    check(len(public)==242 and sum(x["control"] for x in public)==68,"sealed interaction population")
    chosen = public if not smoke else [r for rows in N.grouped(public,lambda r:r["bank"]).values() for r in rows[:2]]
    selected = []
    for r in chosen:
        base = baseline["i"+str(r["cid"])]
        check(base["q"]==r["question"] and base["path"]==r["path"] and base["bank"]==r["bank"],"sealed cohort alignment")
        row = {k:r[k] for k in ("cid","bank","path","control","question","bystander","component")}
        row.update(turns=base["turns"],bystander_scope=r.get("bystander_scope"))
        selected.append(row)
    labels = {x["cid"]:x for x in read(TEN/"private/cases.json")}
    return selected,[labels[r["cid"]] for r in selected]


def prepare(root,smoke):
    from shutil import copyfile
    pins = sources()
    pools,vocab = materials()
    checks = leakage(vocab)
    public,private = exam(smoke)
    tau = calibration(read(SIXTYA/"private/gate_features.json"),read(SIXTYA/A.TAU))
    config = CONFIG | (dict(steps=4,eval_every=4,warmup=2) if smoke else {})
    parent = read(SIXTYB/"protocol.json")
    root.mkdir(parents=True)
    for subdir in ("cold_input","private"):
        (root/subdir).mkdir()
    asset_hashes = {}
    for path in FROZEN:
        origin = SIXTYA if path in (A.MEM,A.GATES,A.TAU) else SIXTYB
        digest = pins["runs"][origin.name]["files"][path]
        copyfile(origin/path,root/path)
        check(sha(root/path)==digest,"staged frozen asset "+path)
        asset_hashes[path] = digest
    save(root/PUB,public)
    save(root/GOLD,private)
    save(root/TRAIN,pools)
    save(root/TAU,tau)
    save(root/"protocol.json",dict(experiment="4B-61b",smoke=smoke,config=config,scripts=script_pins(),
         seals=pins,frozen=asset_hashes,splits=checks,draws=DRAWS,vocab_patch=VOCAB_PATCH,
         case_count=len(public),missing=sum(not x["control"] for x in public),
         calibration_sha=sha(SIXTYA/"private/gate_features.json"),threshold_sha=sha(SIXTYA/A.TAU),
         cn_system=parent["cn_system"],router_system=parent["router_system"]))
    print("PREPARED",len(public),"cases",len(checks),"split comparisons",flush=True)


def dev_score(rows,outputs):
    u = upstream()
    reasons = [u.judge_clarify(s,row["check"]|{"question":row["question"]})
               for row,s in zip(rows,outputs,strict=True)]
    buckets = defaultdict(list)
    for r,why in zip(rows,reasons,strict=True):
        buckets[r["bucket"]].append(int(why=="accepted"))
    stats = {k:sum(v)/len(v) for k,v in buckets.items()}
    return dict(macro=math.fsum(stats.values())/len(stats),accuracy=reasons.count("accepted")/len(rows),
                mean_length=math.fsum(map(len,outputs))/len(rows),by_bucket=stats,reasons=reasons)


def validation_rows(pools,smoke):
    return (pools["dev"] if not smoke else
            [r for rows in N.grouped(pools["dev"],lambda r:r["bucket"]).values() for r in rows[:2]])


def requests(rows):
    u = upstream()
    return [(u.CLARIFY_SYS,u.clarify_prompt(r["mode"],r["question"],r["slots"],r["note"]),CONFIG["ask_cap"])
            for r in rows]


def train_clarify(root,p,runtime):
    from safetensors.torch import save_file
    pools,cfg = read(root/TRAIN),p["config"]
    model,tk,_ = N.ready()
    torch = D.torch
    torch.manual_seed(SEED)
    base = list(model.named_parameters())
    before = N.frozen(base)
    handles = D.attach(model,cfg["rank"])
    params = N.adapter_tensors(model)
    check(sum(x.numel() for x in params.values())==16515072 and
          {id(x) for x in model.parameters() if x.requires_grad}=={id(x) for x in params.values()},"LoRA geometry")
    train = pools["train"]
    dev = validation_rows(pools,p["smoke"])
    dev_reqs = requests(dev)
    examples = [N.model_targets(tk,r,x["gold"]) for r,x in zip(requests(train),train,strict=True)]
    tests = [N.model_targets(tk,r,x["gold"]) for r,x in zip(dev_reqs[:2],dev[:2],strict=True)]
    with torch.no_grad():
        patched = N.teacher(model,tk,tests)
        with N.unmounted(handles):
            bare = N.teacher(model,tk,tests)
            ids = torch.tensor([tests[0][0]],device="cuda")
            bare_logits = model(input_ids=ids,use_cache=False,logits_to_keep=1).logits
        attached_logits = model(input_ids=ids,use_cache=False,logits_to_keep=1).logits
        zero = float((attached_logits-bare_logits).abs().max())
        ce_diff = float((patched-N.teacher(model,tk,tests,full=True)).abs().max())
    check(zero==0 and torch.equal(bare,patched) and ce_diff<=.01,"zero-init and right-padding gates")
    perm = list(range(len(train)))
    random.Random(SEED).shuffle(perm)
    perm = perm[:cfg["steps"]*8]
    opt = torch.optim.AdamW(params.values(),lr=cfg["lr"],weight_decay=cfg["weight_decay"],foreach=False)
    trace,curve,best = [],[],None
    def validate(step):
        model.eval()
        gen = [x["text"] for x in N.generate(model,tk,dev_reqs,24)]
        return dict(step=step,outputs=gen,**dev_score(dev,gen))
    def rank(row):
        return row["macro"],row["accuracy"],-row["mean_length"],-row["step"]
    with A.measuring(runtime):
        with N.unmounted(handles):
            curve.append(validate(0))
        best = (curve[0],N.snapshot(params))
        for step,idx in enumerate(N.chunked(perm,8),1):
            model.train()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
            model.enable_input_require_grads()
            age = (step-cfg["warmup"])/max(1,cfg["steps"]-cfg["warmup"])
            lr = (cfg["lr"]*step/cfg["warmup"] if age<=0 else
                  cfg["min_lr"]+.5*(cfg["lr"]-cfg["min_lr"])*(1+math.cos(math.pi*age)))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            start = time.perf_counter()
            costs = []
            for group in N.chunked(idx,cfg["micro"]):
                loss = N.teacher(model,tk,[examples[j] for j in group]).mean()
                (loss/cfg["accum"]).backward()
                costs.append(float(loss.detach()))
            norm = float(torch.nn.utils.clip_grad_norm_(params.values(),cfg["grad_clip"]))
            check(math.isfinite(norm) and norm>0,"clarification gradient")
            opt.step()
            torch.cuda.synchronize()
            model.disable_input_require_grads()
            trace.append(dict(step=step,indices=idx,seconds=time.perf_counter()-start,lr=lr,
                              ce=math.fsum(costs)/len(costs),grad_norm=norm))
            if step%cfg["eval_every"]==0 or step==cfg["steps"]:
                model.gradient_checkpointing_disable()
                result = validate(step)
                curve.append(result)
                if rank(result)>rank(best[0]):
                    best = (result,N.snapshot(params))
                print("CLARIFY",step,result["macro"],flush=True)
    after = N.frozen(base)
    check(before==after,"frozen 4B drift")
    save_file(best[1],str(root/CL))
    save(root/"clarify_summary.json",dict(parameters=16515072,base_before=before,base_after=after,
         zero_init=zero,teacher_loss_diff=ce_diff,trace=trace,curve=curve,best_step=best[0]["step"],
         adapter_sha=sha(root/CL),sec_per_step=float(D.np.median([x["seconds"] for x in trace[1:] or trace]))))


@contextmanager
def clarify_adapter(model, root):
    handles = D.attach(model,8)
    try:
        C.load_adapter(N.adapter_tensors(model),root/CL)
        model.eval()
        yield
    finally:
        for obj,key,weight in handles:
            setattr(obj,key,weight)


def guard_decision(row,note,mem,fallback,tau,limits):
    if row["path"] in A.MISSING:
        return "ASK_CLARIFY",None
    ready = row["note"] not in (None,"","无") and not note["explicit"]
    static = row["zone"]=="legacy"
    if ready and note["prob"]>=tau["probe"] and (static or note["h"]<=limits["tau_h_ask"]):
        return "ANSWER_NOTE",note
    shield = (ready and note["h"]<=limits["tau_h_keep"] and note["prob"]>=limits["tau_shield_p"] and
              mem is not None and mem["h"]>=limits["tau_h_mem_uncertain"])
    if shield:
        return "ANSWER_NOTE",note
    if mem["prob"]>=tau["mem"]:
        return "ANSWER_MEMKV",mem
    if static:
        return "REVERT_NOTE",fallback
    if note["explicit"] or note["h"]>limits["tau_h_ask"]:
        return "ASK_CLARIFY",None
    if ready and note["h"]<=tau["tau_revert"] and mem["h"]>=tau["tau_hmem_clueless"]:
        return "REVERT_NOTE",note
    return "ASK_CLARIFY",None


def signals(reader, requests, bank, limits):
    rows = [r|{"zone":"loop" if r["interactive"] else "legacy"} for r in requests]
    probe = reader.read(rows,"probe")
    selected = [i for i,r in enumerate(rows) if r["path"] not in A.MISSING]
    active = [rows[i] for i in selected]
    standard = dict(zip(selected,reader.read(active,"std"),strict=True))
    mem = dict(zip(selected,reader.read(active,"mem",bank([r["slot"] for r in active]) if active else None),
                   strict=True))
    result = []
    for i,r in enumerate(rows):
        n,m = standard.get(i),mem.get(i)
        decision = {}
        for role,readout in (("std",n),("probe",probe[i])):
            action,pred = A.outcome(role,r,readout,m,n,reader.tau)
            decision[role] = dict(action=action,pred=pred)
        action,pred = guard_decision(r,probe[i],m,n,reader.tau,limits)
        decision["probe_guard"] = dict(action=action,pred=pred)
        result.append(dict(note=n,probe=probe[i],mem=m,decision=decision))
    return result


def run_jobs(reader,jobs,keys,bank,limits,batch):
    result = {}
    for part in N.chunked(list(keys),batch):
        result.update(zip(part,signals(reader,[jobs[k] for k in part],bank,limits),strict=True))
    return result


class Slots:
    def __init__(self,engine):
        self.engine = engine
        self.ids = {}
        self.items = []

    def ref(self,turns,note):
        turns = tuple(turns)
        slot = None
        if turns:
            if turns not in self.ids:
                self.ids[turns] = len(self.items)
                self.items.append(turns)
            slot = self.ids[turns]
        return dict(turns=turns,note=note,slot=slot)

    def encode(self, config, start=0):
        engine,torch = self.engine,self.engine.torch
        with torch.no_grad():
            for n,part in engine.S.R.batches(self.items[start:],12):
                rows = engine.tensor(engine.encode(part,config)).to(device="cpu",dtype=torch.bfloat16)
                for i,state in enumerate(rows,start+n):
                    yield i,state


class Jobs:
    def __init__(self):
        self.ids = {}
        self.rows = {}

    def ref(self,question,entry,route,interactive=False):
        if question is None:
            return None
        path = route if entry is not None or route in A.MISSING else "MISSING"
        note = entry["note"] if entry is not None else None
        slot = entry["slot"] if entry is not None else None
        fields = (question,note,slot,path,interactive)
        if fields not in self.ids:
            ident = str(len(self.rows))
            self.ids[fields] = ident
            self.rows[ident] = dict(q=question,note=note,slot=slot,path=path,interactive=interactive)
        return self.ids[fields]


def initial(reader,root,p,public,slots):
    model,tk = reader.engine.model,reader.engine.tok.tk
    inputs = [{"id":str(r["cid"]),"turns":r["turns"]} for r in public]
    with C.mounted(model,root,"router"):
        dirs,traces = N.route_streams(model,tk,p,inputs)
        indices = {k:(v or {"默认":[]}) for k,v in dirs.items()}
        query = [dict(keys=list(indices[str(r["cid"])]),text=r["question"],read=True) for r in public]
        reads = N.ask_routes(model,tk,p,query)
    route_info = []
    note_dirs = {}
    units = list(dict.fromkeys(tuple(r["turns"][i] for i in ns)
                               for r in public for ns in indices[str(r["cid"])].values()))
    with C.mounted(model,root,"writer"):
        values,ticks = N.rollout(model,tk,reader.engine.stops,p,units)
    lookup = dict(zip(units,values,strict=True))
    for r,y in zip(public,reads,strict=True):
        key = str(r["cid"])
        d = note_dirs[key] = {}
        for k,idxs in indices[key].items():
            turns = tuple(r["turns"][i] for i in idxs)
            d[k] = slots.ref(turns,lookup[turns])
        route_info.append(dict(cid=r["cid"],read=y,keys=list(d),turn_routing=traces[key]))
    return note_dirs,route_info,ticks


def questions(reader,root,p,public,dirs,routes,pre,plan):
    u = upstream()
    model,tk = reader.engine.model,reader.engine.tok.tk
    pending = [r for r in public if not r["control"]]
    ask07,ask = [],[]
    modes = {}
    for r in pending:
        cid = str(r["cid"])
        d = dirs[cid]
        key = routes[cid]
        confirmed = pre[plan[cid]["pre"]]["decision"]
        forced = not any(confirmed[k]["action"]=="ASK_CLARIFY" for k in POLICIES)
        planned = {"P1_ambiguity":"AMBIGUOUS","P2_absent_slot":"MISSING","P3_in_slot":"IN_SLOT"}[r["path"]]
        mode = (key if key in A.MISSING else "IN_SLOT") if not forced else planned
        # A forced diagnostic uses the public task's declared path. A triggered
        # interaction receives the observed routing mode.
        note = d.get(key,d.get("默认",{})).get("note")
        modes[cid] = dict(mode=mode,forced=forced)
        ask.append((u.CLARIFY_SYS,u.clarify_prompt(mode,r["question"],list(d),note),48))
        core = u.T.question_core_display(r["question"])
        context = f"已有资料：{note}\n" if note not in (None,"","无") else ""
        ask07.append((u.T.ASK_SYS,context+"原问题："+core,48))
    with clarify_adapter(model,root):
        lora = N.generate(model,tk,ask,24)
    bare = N.generate(model,tk,ask,24)
    old = N.generate(model,tk,ask07,24)
    by_case = {}
    with u.isolated_simulator(TEN) as (respond,hello):
        for r,*ys in zip(pending,lora,bare,old,strict=True):
            key = str(r["cid"])
            proposed = {k:y["text"] for k,y in zip(ASKERS,ys,strict=True)}
            replies = {k:respond(r["cid"],text) for k,text in proposed.items()}
            check(all(set(v)=={"valid","reason","own","donor"} and v["own"] and v["donor"]
                      for v in replies.values()),"simulator response schema")
            by_case[key] = dict(asks=proposed,sim=replies,**modes[key])
    return by_case,hello


def post_variants(reader,root,p,public,dirs,routes,dialogue,slots):
    model,tk = reader.engine.model,reader.engine.tok.tk
    rows = {str(r["cid"]):r for r in public if not r["control"]}
    spec = [(cid,asker,cond) for cid in rows for asker in ASKERS[:2] for cond in ("own","donor")]
    keys,write_turns = {},defaultdict(list)
    base_ref = {}
    state_labels = {}
    for cid,asker,cond in spec:
        tag=(cid,asker,cond)
        d=dirs[cid]
        keys[tag] = list(d)
        initial = routes[cid]
        if rows[cid]["path"]=="P3_in_slot":
            picked = initial if initial in d else ("默认" if "默认" in d else None)
            base_ref[tag] = d.get(picked)
            state_labels[tag] = picked
            if picked is not None:
                write_turns[tag].extend(dialogue[cid]["sim"][asker][cond])
    routed = [t for t in spec if rows[t[0]]["path"]!="P3_in_slot"]
    with C.mounted(model,root,"router"):
        depth = max((len(dialogue[cid]["sim"][asker][cond]) for cid,asker,cond in routed),default=0)
        for i in range(depth):
            batch = [t for t in routed if i<len(dialogue[t[0]]["sim"][t[1]][t[2]])]
            req = [dict(keys=keys[t],text=dialogue[t[0]]["sim"][t[1]][t[2]][i],
                        read=rows[t[0]]["path"]=="P1_ambiguity") for t in batch]
            for tag,result in zip(batch,N.ask_routes(model,tk,p,req),strict=True):
                cid,asker,cond = tag
                key = result["key"]
                if rows[cid]["path"]=="P1_ambiguity":
                    state_labels[tag] = key
                    base_ref[tag] = dirs[cid].get(key)
                elif key!="=" and key not in dirs[cid] and (tag not in state_labels or state_labels[tag]==key):
                    # A new-slot reply may never overwrite any of the old slots.
                    state_labels[tag] = key
                    base_ref[tag] = None
                    if key not in keys[tag]:
                        keys[tag].append(key)
                    write_turns[tag].append(dialogue[cid]["sim"][asker][cond][i])
        reread = [t for t in routed if rows[t[0]]["path"]=="P2_absent_slot"]
        req = [dict(keys=keys[t],text=rows[t[0]]["question"],read=True) for t in reread]
        selected = {t:y["key"] for t,y in zip(reread,N.ask_routes(model,tk,p,req),strict=True)}
    units = {}
    for tag in spec:
        if write_turns[tag]:
            base = base_ref.get(tag) or {"turns":(),"note":"无"}
            units[tag] = (tuple(base["turns"]),base["note"],tuple(write_turns[tag]))
    unique = list(dict.fromkeys(units.values()))
    with C.mounted(model,root,"writer"):
        notes,ticks = N.rollout(model,tk,reader.engine.stops,p,[u[2] for u in unique],[u[1] for u in unique])
    written = {u:slots.ref(u[0]+u[2],n) for u,n in zip(unique,notes,strict=True)}
    variants = defaultdict(dict)
    for tag in spec:
        cid,asker,cond = tag
        key = state_labels.get(tag)
        updated = written[units[tag]] if tag in units else base_ref.get(tag)
        target_key = selected.get(tag,key)
        target = updated if key==target_key else dirs[cid].get(target_key)
        variants[cid][asker+"_"+cond] = dict(key=key,target_key=target_key,target=target,updated=updated,
             written=tag in units,replies_written=list(write_turns[tag]))
    return variants,ticks


def state_sink(path,count):
    """Single safetensors shard, opened exclusively and written in ascending slot order."""
    header = {str(i):dict(dtype="BF16",shape=A.STATE_SHAPE,
                         data_offsets=[i*A.STATE_BYTES,(i+1)*A.STATE_BYTES]) for i in range(count)}
    encoded = json.dumps(header,separators=(",",":")).encode("ascii")
    encoded += b" "*(-len(encoded)%8)
    return encoded


def trace_counts(values):
    return dict(n=len(values),max_bytes=max((len(x["text"].encode("utf8")) for x in values), default=0),
                overflow=sum(len(x["text"].encode("utf8"))>80 for x in values),
                raw_biyong=sum("避用:" in x["raw"] or "避用：" in x["raw"] for x in values))


def interact(root,p,runtime):
    reader = A.Reader(root)
    engine,torch = reader.engine,reader.engine.torch
    before = engine.digest()
    public = read(root/PUB)
    limits = read(root/TAU)
    slots,jobs = Slots(engine),Jobs()
    cfg = A.CONFIG
    with A.measuring(runtime):
        dirs,routed,initial_trace = initial(reader,root,p,public,slots)
        keys = {str(r["cid"]):r["read"]["key"] for r in routed}
        plan = {}
        for row in public:
            k = str(row["cid"])
            d = dirs[k]
            target = keys[k]
            # Auxiliary facts with a named scope keep that pointer. Unscoped
            # bystanders sit in the target slot or the default slot.
            by_key = row["bystander_scope"] or (target if target in d else "默认")
            plan[k] = dict(pre=jobs.ref(row["question"],d.get(target),target,True),
                byst=jobs.ref(row["bystander"],d.get(by_key),by_key),
                component=jobs.ref(row["component"],d.get(target),target),by_key=by_key)
        initial_count = len(slots.items)
        initial_bank = dict(slots.encode(cfg))
        def hot_bank(indices):
            return torch.stack([torch.zeros(A.STATE_SHAPE,dtype=torch.bfloat16) if i is None else initial_bank[i]
                                for i in indices])
        pre_keys = list(dict.fromkeys(x["pre"] for x in plan.values()))
        pre = run_jobs(reader,jobs.rows,pre_keys,hot_bank,limits,batch=1)
        asks,hello = questions(reader,root,p,public,dirs,keys,pre,plan)
        variants,write_trace = post_variants(reader,root,p,public,dirs,keys,asks,slots)
        audit = trace_counts(write_trace)
        check(audit["overflow"]==audit["raw_biyong"]==0,"writer overflow or raw legacy polarity token")
        for row in public:
            cid = str(row["cid"])
            d,entry = dirs[cid],plan[cid]
            entry["variants"] = {}
            for name,v in variants.get(cid,{}).items():
                bkey = entry["by_key"]
                later_byst = v["updated"] if bkey==v["key"] and v["updated"] is not None else d.get(bkey)
                target_key = v["target_key"] or "MISSING"
                entry["variants"][name] = dict(
                    target=jobs.ref(row["question"],v["target"],target_key),
                    byst=jobs.ref(row["bystander"],later_byst,bkey),
                    component=jobs.ref(row["component"],v["target"],target_key),
                    wrote=v["written"])
        # Stratify hot replay over pre, own/donor target, bystander and component jobs.
        cohorts = [pre_keys,
                   [v["target"] for r in plan.values() for name,v in r["variants"].items() if name.endswith("_own")],
                   [v["target"] for r in plan.values() for name,v in r["variants"].items() if name.endswith("_donor")],
                   [v["byst"] for r in plan.values() for v in r["variants"].values()],
                   [v["component"] for r in plan.values() for v in r["variants"].values()]]
        priority = [x for chunk in zip_lists(cohorts) for x in chunk if x is not None]
        hot = list(dict.fromkeys(priority+list(jobs.rows)))[:64]
        targets = {jobs.rows[k]["slot"] for k in hot}
        header = state_sink(root/STATES,len(slots.items))
        with (root/STATES).open("xb") as stream:
            stream.write(len(header).to_bytes(8,"little"))
            stream.write(header)
            for i in range(initial_count):
                stream.write(memoryview(initial_bank[i].view(torch.int16).numpy()).cast("B"))
            for i,state in slots.encode(cfg,initial_count):
                stream.write(memoryview(state.view(torch.int16).numpy()).cast("B"))
                if i in targets:
                    initial_bank[i] = state
        hot_values = {k:pre[k] for k in hot if k in pre}
        hot_values.update(run_jobs(reader,jobs.rows,[k for k in hot if k not in pre],hot_bank,limits,batch=1))
    check(before==engine.digest(),"frozen 4B drift during interaction")
    save(root/JOBS,dict(jobs=jobs.rows,plan=plan,hot=hot,pre=pre_keys,slots=len(slots.items),initial_slots=initial_count))
    save(root/HOT,hot_values)
    save(root/TRACE,dict(simulator=hello,asks=asks,routes=routed,variants=variants,
         initial_trace=initial_trace,write_trace=write_trace,pre=pre))
    save(root/"interact_summary.json",dict(base_before=before,base_after=engine.digest(),paths=dict(Counter(
         r["path"] for r in public if not r["control"])),simulator_pid=hello["pid"],writer=trace_counts(write_trace),
         slots=len(slots.items),jobs=len(jobs.rows),hot=len(hot)))


def zip_lists(rows):
    for i in range(max(map(len,rows),default=0)):
        yield [r[i] for r in rows if i<len(r)]


def cold(root,p,runtime,verify):
    from safetensors import safe_open
    reader = A.Reader(root)
    bundle,limits = read(root/JOBS),read(root/TAU)
    jobs = bundle["jobs"]
    hot = list(dict.fromkeys(bundle["pre"]+bundle["hot"])) if not verify else bundle["hot"]
    with A.measuring(runtime),safe_open(str(root/STATES),framework="pt",device="cpu") as store:
        def bank(ids):
            return A.slot_batch(reader.engine.torch,store,{str(i):str(i) for i in range(bundle["slots"])},ids)
        result = run_jobs(reader,jobs,hot,bank,limits,1)
        if not verify:
            result.update(run_jobs(reader,jobs,[k for k in jobs if k not in result],bank,limits,12))
    save(root/("cold.json" if verify else PRED),result)


def exact(answer,gold):
    return int(answer is not None and bool(D.em(answer["text"],gold)))


def answered(readout,method):
    return readout["note"] if method=="note_only" else readout["decision"][method.removeprefix("dual_")]["pred"]


def loop_cases(root):
    gold,raw,bundle,tr = (read(root/f) for f in (GOLD,PRED,JOBS,TRACE))
    prior15 = {r["cid"]:r for r in read(FIFTEEN/"case_scores.json")["interaction"]}
    prior60 = {int(r["id"][1:]):r["values"] for r in read(SIXTYB/"case_scores.json") if r["zone"]=="loop"}
    results = []
    for r in gold:
        cid = str(r["cid"])
        plan = bundle["plan"][cid]
        pre = raw[plan["pre"]]
        check(pre==tr["pre"][plan["pre"]],"interaction and cold pre-trigger disagreement")
        old15,old60 = prior15[r["cid"]],prior60[r["cid"]]
        values = {"17_pre_sym":old15["no_wb_sym"],"17_post_sym":old15.get("clarify_own_sym"),
                  "17_e2e_sym":old15.get("e2e_sym_clarify_own"),"60b_pre":old60[C.PRE]["em"],
                  "60b_post":old60.get(C.POST,{}).get("em")}
        risk = {}
        for policy in POLICIES:
            action = pre["decision"][policy]["action"]
            values["ask_"+policy] = int(action=="ASK_CLARIFY")
            values["pre_"+policy] = exact(pre["decision"][policy]["pred"],r["gold"])
            note = pre["note"] if policy=="std" else pre["probe"]
            mem = pre["mem"]
            p_note = note["prob"] if note and not (policy!="std" and note["explicit"]) else 0
            h = note["h"] if note else pre["probe"]["h"]
            risk[policy] = dict(h=h,dual=2.0 if note is None or mem is None else 1-max(p_note,mem["prob"]),
                                probe_score=100*int(bool(note and note["explicit"]))+h)
        values["pre_note_only"] = exact(pre["note"],r["gold"])
        reasons = {}
        if not r["control"]:
            asked = tr["asks"][cid]
            for asker in ASKERS:
                reply = asked["sim"][asker]
                values["valid/"+asker] = int(reply["valid"])
                values["chars/"+asker] = len(asked["asks"][asker])
                reasons[asker] = reply["reason"]
            for name,v in plan["variants"].items():
                asker,side = name.rsplit("_",1)
                expected = r["gold" if side=="own" else "donor_gold"]
                for method in READERS:
                    def metric(job,expected):
                        return exact(answered(raw[job],method),expected) if job is not None else int(expected is None)
                    post = metric(v["target"],expected)
                    values[f"{asker}/{side}/{method}"] = post
                    if side=="own" and method!="note_only":
                        key = method.removeprefix("dual_")
                        values[f"E2E_{key}/{asker}"] = post if values["ask_"+key] else values["pre_"+key]
                        values[f"accepted_and_restored/{key}/{asker}"] = (
                            values["ask_"+key]*values["valid/"+asker]*post)
                    if r["bystander_gold"] is not None:
                        values[f"byst_pre/{method}"] = metric(plan["byst"],r["bystander_gold"])
                        values[f"{asker}/{side}/byst/{method}"] = metric(v["byst"],r["bystander_gold"])
                    if r["component_gold"] is not None:
                        component = r["component_gold"] if side=="own" else str(r["donor_gold"]).split("/")[-1]
                        values[f"comp_pre/{method}"] = metric(plan["component"],r["component_gold"])
                        values[f"{asker}/{side}/comp/{method}"] = metric(v["component"],component)
                if r["bystander_gold"] is not None:
                    note_text = bundle["jobs"][v["byst"]]["note"] if v["byst"] else None
                    values[f"{asker}/{side}/byst_note_no_coverage"] = int(not note_text or r["bystander_gold"] not in note_text)
            for asker in ASKERS[:2]:
                for method in READERS:
                    a = values[f"{asker}/own/{method}"]
                    b = values[f"{asker}/donor/{method}"]
                    values[f"{asker}/matched_causal/{method}"] = a*b*int(r["gold"]!=r["donor_gold"])
        results.append(dict(cid=r["cid"],bank=r["bank"],cluster=[r["bank"],r["pair"]],control=r["control"],
            valid_initial_note=bool(values["pre_note_only"] and bundle["jobs"][plan["pre"]]["note"] not in
                                  (None,"","无")),values=values,reasons=reasons,risk=risk))
    return results


def static_cases(limits):
    base = {r["id"]:r for r in read(SIXTYA/"case_scores.json") if r["zone"]=="legacy"}
    queries = [x for x in read(SIXTYA/A.TEST) if x["zone"]=="legacy"]
    gold = read(SIXTYA/A.LABELS)
    preds,tau = (read(SIXTYA/f) for f in ("predictions.json",A.TAU))
    check(len(queries)==1864 and len(base)==len(queries),"static legacy population")
    output = []
    for q in queries:
        k = q["id"]
        old = base[k]
        prediction = preds[k]
        row = q|dict(zone="legacy",path=q["route"])
        action,result = guard_decision(row,prediction["probe_routed"]["note"],prediction["mem_routed"],
                                      prediction["std_routed"]["note"],tau,limits)
        truth = gold[k]
        em = int(q["route"]==truth["target"]) if truth["answer"] is None else exact(result,truth["answer"])
        contrasts = [A.PREFIX+"sym_probe_routed","4B_fullcomp",C.MAIN[0],"17_sym"]
        # The locked FullComp reference has no answer record for 48 route-only
        # cases. Keep them in the static suite, with paired CIs on common rows.
        values = {name:old["values"][name]["em"] for name in contrasts if name in old["values"]}
        values["4B_61b_Probe_Guard"] = em
        output.append(dict(id=k,bank=q["bank"],groups=old["groups"],cluster=old["cluster"],action=action,values=values))
    return output


def paired(rows,left,right):
    groups = defaultdict(list)
    for r in rows:
        a,b = (r["values"].get(k) for k in (left,right))
        if a is not None and b is not None:
            groups[tuple(r["cluster"])].append(a-b)
    if not groups:
        return None
    totals = D.np.asarray([math.fsum(v) for v in groups.values()])
    n = D.np.asarray([len(v) for v in groups.values()])
    rng = D.np.random.default_rng(SEED)
    sampled = []
    for _ in range(DRAWS//250):
        draw = rng.integers(len(n),size=(250,len(n)))
        sampled.extend(totals[draw].sum(1)/n[draw].sum(1))
    return dict(n=int(n.sum()),clusters=len(n),delta=float(totals.sum()/n.sum()),
                ci95=D.np.quantile(sampled,[.025,.975]).tolist())


def means(rows):
    values = defaultdict(list)
    for r in rows:
        for k,v in r["values"].items():
            if v is not None:
                values[k].append(v)
    return {k:dict(n=len(v),mean=math.fsum(v)/len(v)) for k,v in values.items()}


def summary(cases,static,hot):
    missing = [x for x in cases if not x["control"]]
    controls = [x for x in cases if x["control"]]
    covered = [x for x in controls if x["valid_initial_note"]]
    scopes = {"ALL":cases,"MISSING":missing,"CTRL":controls,
              "HARD":[r for r in missing if r["bank"] in HARD]}
    scopes.update(N.grouped(cases,lambda x:x["bank"]))
    contrasts = [(f"valid/{ASKERS[0]}",f"valid/{x}") for x in ASKERS[1:]]
    contrasts += [("ask_probe_guard","ask_"+x) for x in ("probe","std")]
    for method in READERS:
        lora = f"{ASKERS[0]}/own/{method}"
        contrasts += [(lora,f"{ASKERS[1]}/own/{method}"),(lora,"17_post_sym"),(lora,"60b_post")]
        for who in ASKERS[:2]:
            contrasts.append((f"{who}/own/byst/{method}",f"byst_pre/{method}"))
    for mode in POLICIES:
        key = f"E2E_{mode}/{ASKERS[0]}"
        contrasts += [(key,"17_e2e_sym"),(key,"60b_post"),(key,f"E2E_{mode}/{ASKERS[1]}")]
    contrasts += [(f"E2E_probe_guard/{ASKERS[0]}",f"E2E_{mode}/{ASKERS[0]}") for mode in ("std","probe")]
    def intervals(rows,pairs):
        return {f"{a} - {b}":c for a,b in pairs if (c:=paired(rows,a,b)) is not None}
    def rate(rows,k):
        return math.fsum(r["values"][k] for r in rows)/len(rows) if rows else None
    def detection(role):
        def auc(positive,feature):
            pos,neg = ([x["risk"][role][feature] for x in g] for g in (positive,controls))
            return D.auc(pos,neg) if pos and neg else None
        return dict(TAR=rate(missing,"ask_"+role),FAR=rate(controls,"ask_"+role),
            valid_note_FAR=rate(covered,"ask_"+role),valid_note_n=len(covered),control_EM=rate(controls,"pre_"+role),
            by_bank={key:rate([x for x in rows if not x["control"]],"ask_"+role)
                     for key,rows in N.grouped(cases,lambda r:r["bank"]).items()},
            auc={g:{f:auc(rows,f) for f in ("h","dual","probe_score")} for g,rows in (
                ("missing_vs_control",missing),("D1_vs_control",[x for x in missing if x["bank"]=="D1_premise"]))})
    stat_groups = N.grouped([(g,r) for r in static for g in r["groups"]],lambda r:r[0])
    stat_pairs = [("4B_61b_Probe_Guard",m) for m in (
        A.PREFIX+"sym_probe_routed","4B_fullcomp",C.MAIN[0],"17_sym")]
    return dict(n=len(cases),missing=len(missing),controls=len(controls),hot=hot,draws=DRAWS,
        loop={k:dict(n=len(rows),means=means(rows),paired=intervals(rows,contrasts),
            reasons={a:dict(Counter(x["reasons"][a] for x in rows if a in x["reasons"])) for a in ASKERS})
            for k,rows in scopes.items()},detection={r:detection(r) for r in POLICIES},
        static={k:dict(n=len(group),means=means(rows),paired=intervals(rows,stat_pairs),
            actions=dict(Counter(x["action"] for x in rows))) for k,group in stat_groups.items()
                for rows in [[r for _,r in group]]})


def score(root):
    hot = read(root/HOT)
    check(hot==read(root/"cold.json") and all(read(root/PRED)[k]==v for k,v in hot.items()),
          "token, entropy or gating probability parity")
    cases = loop_cases(root)
    static = static_cases(read(root/TAU))
    result = summary(cases,static,dict(n=len(hot),exact=len(hot),max_abs_h_diff=0.0,max_abs_p_diff=0.0))
    save(root/"case_scores.json",cases)
    save(root/"static_scores.json",static)
    save(root/"result.json",result)


def guard(root,phase):
    allow = BLIND[phase]|{"protocol.json"}
    manifests = {s+".manifest.json" for s in PHASES}
    outputs = set(FILES[phase])|{phase+".manifest.json"}
    def hook(event,args):
        if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        writing = args[2] & (os.O_RDWR|os.O_WRONLY)
        if path.is_relative_to(root):
            key = path.relative_to(root).as_posix()
            if key not in (outputs if writing else allow|manifests):
                raise PermissionError("blind phase allowlist")
        elif any(part.casefold()=="private" for part in path.parts) or any(
                path.is_relative_to(r) for r in (UP/"runs",RUNS)):
            raise PermissionError("sealed upstream run")
    sys.addaudithook(hook)
    probes = (root/GOLD,root/TRAIN,root/TRACE,root/HOT,TEN/"private/tickets.json",TEN/"private/cases.json",
              SIXTYA/"private/gate_features.json",FIFTEEN/"case_scores.json")
    if phase!="interact":
        probes += (root/PUB,)
    for path in probes:
        try:
            path.open("rb").close()
        except PermissionError:
            continue
        raise ValueError("blind read succeeded "+str(path))
    return allow,len(probes)


def chain(root,stages,allow=None):
    expected,seen,pids = {},set(),[]
    for stage in stages:
        name = stage+".manifest.json"
        row = read(root/name)
        check(row["phase"]==stage and row["previous"]==expected and row["pid"] not in pids and
              set(row["files"])==set(FILES[stage]) and seen.isdisjoint(row["files"]),name)
        check(row["blocked"]==(8 if stage=="interact" else 9 if stage in BLIND else 0),name+" blind boundary")
        for path,pin in row["files"].items():
            if allow is None or path in allow:
                check(sha(root/path)==pin,path)
        pids.append(row["pid"])
        expected[stage] = sha(root/name)
        seen.update((name,*row["files"]))
    check(seen==D.inventory(root),"unsealed or missing run files")
    return expected,pids


def stage(root,smoke,name):
    runtime = {}
    start = time.perf_counter()
    if name=="prepare":
        check(not root.exists(),"run path exists")
        prepare(root,smoke)
        before,blocked = {},0
    else:
        allowed,blocked = guard(root,name) if name in BLIND else (None,0)
        before,pids = chain(root,PHASES[:PHASES.index(name)],allowed)
        p = read(root/"protocol.json")
        check(p["experiment"]=="4B-61b" and p["smoke"]==smoke and p["scripts"]==script_pins()
              and os.getpid() not in pids and sha(D.MODEL/"SHA256SUMS.txt")==A.MODEL_PIN and sha(A.LIB)==A.LIB_PIN,
              "phase identity and asset pins")
        if name=="train_clarify":
            train_clarify(root,p,runtime)
        elif name=="interact":
            interact(root,p,runtime)
        elif name.startswith("cold_"):
            cold(root,p,runtime,name=="cold_verify")
        else:
            score(root)
        if allowed is not None:
            allowed.update(FILES[name])
    elapsed = time.perf_counter()-start
    save(root/(name+".manifest.json"),dict(phase=name,pid=os.getpid(),previous=before,seconds=elapsed,
         runtime=runtime,blocked=blocked,files={f:sha(root/f) for f in FILES[name]}))
    print(name,"PID",os.getpid(),round(elapsed,2),"s",runtime,flush=True)


def arguments(parser):
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--full",action="store_true")
    parser.add_argument("--run-dir",type=Path)


def run_path(args):
    parent = CACHE if args.smoke else RUNS
    root = (args.run_dir or parent/("4B-61b-smoke" if args.smoke else "4B-61b-full")).resolve()
    check(root.parent==parent and root.name.startswith("4B-61b-"),"run directory outside 61b scope")
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--phase",choices=(*PHASES,"all"),default="all")
    args = parser.parse_args()
    root = run_path(args)
    if args.phase!="all":
        stage(root,args.smoke,args.phase)
        return
    start = time.perf_counter()
    for name in PHASES:
        subprocess.run([sys.executable,"-B","-X","utf8",str(Path(__file__).resolve()),
                        "--smoke" if args.smoke else "--full","--run-dir",str(root),"--phase",name],check=True)
    print("PIPELINE_SECONDS",time.perf_counter()-start,flush=True)


if __name__=="__main__":
    main()
