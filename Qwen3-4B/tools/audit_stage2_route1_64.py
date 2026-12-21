"""Read-only reproduction of sealed Route I counts, state invariants and paired CIs."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import math
import os
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True

import stage2_route1_64 as J
from stage2_route1_64 import I,check,read,sha


BLOCKED = re.compile(
    r"(?i)(?:\bbank\b|\bcase_id\b|\bsubtype\b|(?:^|\W)S[25](?:\W|$)|C_OPEN|A1_|"
    r"cap_6topic|cross_eq|cross_conflict|ST[1-5](?:\W|_|$)|刘昕|荀芷|蔚瑾|蔚缙)")


def static_clean():
    root = Path(__file__).parent
    engine = ast.parse((root/"memory_interface_64.py").read_text("utf8"))
    driver = ast.parse((root/"stage2_route1_64.py").read_text("utf8"))
    selected = {"FrozenBackend","write_evidence","write_many","plain_read","post_read","causal"}
    nodes = [node for node in driver.body if getattr(node,"name",None) in selected]
    check(len(nodes)==len(selected),"runtime scan coverage")
    hits = []
    for tree in [engine,*nodes]:
        for n in ast.walk(tree):
            if isinstance(n,(ast.Dict,ast.Call,ast.Attribute,ast.Name,ast.arg,ast.Constant)):
                value = next((getattr(n,key) for key in ("attr","id","arg","value") if
                              isinstance(getattr(n,key,None),str)),"")
                if BLOCKED.search(value):
                    hits.append((n.lineno,value))
    sources = [(root/"memory_interface_64.py").read_text("utf8")]
    lines = (root/"stage2_route1_64.py").read_text("utf8").splitlines()
    sources.extend("\n".join(lines[node.lineno-1:node.end_lineno]) for node in nodes)
    check(not hits and not any(BLOCKED.search(source) for source in sources),
          "runtime benchmark literals: "+str(hits))
    check(not any(isinstance(n,(ast.Import,ast.ImportFrom)) and (
        isinstance(n,ast.ImportFrom) and n.module not in {"__future__","dataclasses","time","typing"} or
        isinstance(n,ast.Import) and any(a.name not in {"json","re"} for a in n.names))
        for n in ast.walk(engine)),"engine must not import evaluation code")
    return len(list(ast.walk(engine)))+sum(len(list(ast.walk(x))) for x in nodes)


def same(a,b):
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b,strict=True))
    if isinstance(a,float) or isinstance(b,float):
        return (isinstance(a,(float,int)) and isinstance(b,(float,int)) and math.isfinite(a)
                and math.isfinite(b) and abs(a-b)<=1e-12)
    return a==b


def paired(rows,left,right):
    """Independently build a cluster-weighted bootstrap over paired differences."""
    import numpy as np
    groups = defaultdict(lambda:[0.0,0])
    for case in rows:
        x,y = (case["values"].get(k) for k in (left,right))
        if x is None or y is None:
            continue
        group = groups[repr(tuple(case["cluster"]))]
        group[0] += x-y
        group[1] += 1
    if not groups:
        return None
    data = np.asarray([groups[k] for k in sorted(groups)])
    rng = np.random.default_rng(J.SEED)
    weights = rng.integers(len(data),size=(J.DRAWS,len(data)))
    paired_sums = data[weights].sum(axis=1)
    ci95 = np.quantile(paired_sums[:,0]/paired_sums[:,1],[.025,.975])
    return dict(n=int(data[:,1].sum()),clusters=len(data),delta=float(data[:,0].sum()/data[:,1].sum()),
                ci95=ci95.tolist())


def independent_conjunction(rows):
    eligible = [r for r in rows if not r["control"]]
    keys = ("ask_probe_guard","valid/clarify_lora_4b","clarify_lora_4b/own/dual_probe_guard",
            "clarify_lora_4b/donor/dual_probe_guard","clarify_lora_4b/matched_causal/dual_probe_guard")
    n = sum(all(r["values"][key]==1 for key in keys) for r in eligible)
    check((n,len(eligible))==(136,174),"sealed baseline changed")
    return n,len(eligible)


def sample_states(root):
    from safetensors import safe_open
    import torch
    all_rows = {}
    for phase in J.EVALS:
        rows = read(root/J.proof(phase))
        reference = read(root/J.hot_file(phase))
        check(len(reference)==len(rows) and all(set(r)=={"state","keys","query","group","bytes"} for r in rows),
              "blind cold input schema")
        with safe_open(str(root/J.tensor_file(phase)),framework="pt",device="cpu") as f:
            keys = {name for r in rows for name in r["keys"].values()}
            check(keys==set(f.keys()) or (not keys and f.keys()==["empty"]),"snapshot tensor inventory")
            for i,r in enumerate(rows):
                digests = {}
                n = len(J.json.dumps(r["state"],ensure_ascii=False,separators=(",",":")).encode())
                for k,name in r["keys"].items():
                    t = f.get_tensor(name)
                    check(t.dtype==torch.bfloat16 and tuple(t.shape)==J.M.STATE_SHAPE,"BF16 slot format")
                    digests[k] = sha256(t.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()
                    n += I.NEURAL_BYTES
                check(n==r["bytes"] and n<=I.byte_ceiling(r["state"][1]),"persistent snapshot accounting")
                all_rows[f"{phase}/{i}"] = dict(meta=r["state"],neural=digests,hot=reference[i])
    return all_rows


def interventions(cold,snapshots):
    left,right = [snapshots[x] for x in cold["sources"]]
    check(set(cold["causal"])=={"neural","explicit","both"},"intervention matrix")
    for track,parts in cold["causal"].items():
        slots = lambda obj:{r[0]:r for r in obj["meta"][3]}
        source = slots(left)
        reset = slots(parts["reset"])
        if track=="both":
            check(not parts["reset"]["neural"] and set(reset)=={I.STABLE,I.RECENT}
                  and not any(any(r[1]) for r in reset.values()),"reset both")
        else:
            check(set(reset)==set(source),"single-track reset directory changed")
            if track=="neural":
                check(not parts["reset"]["neural"] and all(reset[k][1]==v[1] for k,v in source.items()),
                      "neural reset touched notes")
            else:
                check(parts["reset"]["neural"]==left["neural"] and not any(any(r[1]) for r in reset.values()),
                      "explicit reset touched neural state")
        for side,self_state,donor in (("left",left,right),("right",right,left)):
            out = parts[side]
            reference = donor if track!="explicit" else self_state
            check(out["neural"]==reference["neural"],"neural swap evidence")
            note_source = slots(donor if track!="neural" else self_state)
            actual = slots(out)
            for k,v in actual.items():
                check(v[1]==note_source[k][1] if k in note_source else not any(v[1]),
                      "explicit swap evidence")
        check(all("action" in parts[x] for x in ("reset_read","swapped_read")),"causal read missing")


LEGACY_POLARITY = re.compile("避用[:：]")


def recount_turns(turns):
    raw_count = 0
    for turn in turns:
        raw = turn["raw_notes"]
        stored = turn["written_note"] or ""
        bad = sum(LEGACY_POLARITY.search(text) is not None for text in raw)
        check(bad==turn["raw_biyong"] and I.size(stored)<=80,"raw writer evidence")
        check(bool(turn["note"])==bool(raw),"writer-call trace")
        raw_count += bad
    return raw_count


def artifact_checks(root,p,exam,raw):
    for phase in J.EVALS:
        value = raw[phase]["write"]
        check(value["overflow"]==value["raw_biyong"]==0 and value["max_bytes"]<=80,phase+" note gate")
    for zone,phase in (("legacy","eval_16bank"),("stress","eval_repairs_stress")):
        cases = raw[phase]["cases"]
        seen,raw_count = set(),0
        for r in exam[zone]:
            check(set(cases[r["id"]])==set(r.get("modes",("W1_selective",))),"missing ablation")
            for method,arm in cases[r["id"]].items():
                trace = arm["trace"]
                k = method,r.get("capacity",16),tuple(r["turns"])
                if k not in seen:
                    raw_count += recount_turns(trace)
                    seen.add(k)
                check(len(trace)==len(r["turns"]) and not any(x["raw_biyong"] for x in trace),"trace writes")
                cap = r.get("capacity",16)
                for step in trace:
                    check(step["size"]<=I.byte_ceiling(cap) and len(set(step["keys"])-{I.DEFAULT})<=cap,
                          "byte/capacity gate")
                    check(step["where"]!=I.SKIP or not (step["mem"] or step["note"]),"write after skip")
                    check(method!="W1_neural" or step["where"]!=I.RECENT or not step["note"] or step["guard"],
                          "recent-only ablation")
                prefix = J.json.dumps(arm["meta"],ensure_ascii=False,separators=(",",":")).encode()
                slots = arm["meta"][3]
                check(len(prefix)+sum(x[-1] for x in slots)*I.NEURAL_BYTES==arm["bytes"] and
                      max(I.size(n) for x in slots for n in x[1])<=80,"live state byte accounting")
        if zone=="stress":
            raw_count += sum(recount_turns(arm["written"]+arm["warmup"])
                             for arm in raw[phase]["benchmark"].values())
        check(raw_count==raw[phase]["write"]["raw_biyong"],"raw polarity total")
    loop_raw = 0
    for item in raw["eval_clarify"]["cases"].values():
        loop_raw += recount_turns(item["initial_trace"])
        for side in ("own","donor"):
            if side in item:
                loop_raw += recount_turns(item[side]["trace"])
    check(loop_raw==raw["eval_clarify"]["write"]["raw_biyong"],"raw loop polarity total")
    hot = sample_states(root)
    cold = read(root/"cold.json")
    check(hot and set(hot)==set(cold["rows"]) and all(pick["hot"]==cold["rows"][k] for k,pick in hot.items()),
          "strict hot/cold parity")
    interventions(cold,hot)
    return dict(exact=len(hot),n=len(hot),max_abs=0.0)


def audit(root):
    check(root in (J.RUNS/"4B-64-smoke",J.RUNS/"4B-64-full"),"unexpected audit root")
    _,pids = J.chain(root,J.PHASES)
    p = read(root/J.PROTO)
    static = static_clean()
    check(p["scripts"]==J.script_pins() and p["seals"]==J.seals() and p["base"]==J.BASE,"sources")
    exam,labels,leak = J.cohort(p["smoke"])
    check(same(exam,read(root/J.PUB)) and same(labels,read(root/J.GOLD)) and same(leak,p["leakage"])
          and leak["violations"]==0,"exact dataset and leakage recompute")
    check(p["draws"]==J.DRAWS and p["full_stress_turns"]==J.stress_turns(J.cohort(False,False)[0]["stress"]),
          "sealed workload")
    check(all(0<read(root/(s+".manifest.json"))["runtime"]["peak_alloc_gib"]<=J.LIMIT
              for s in (*J.EVALS,"cold_verify")),"GPU limits")
    raw = {phase:read(root/J.payload(phase)) for phase in J.EVALS}
    child = raw["eval_clarify"]["simulator"]["pid"]
    check(isinstance(child,int) and child>0 and child not in pids,"simulator isolation")
    independent_conjunction(read(J.E.SIXTYFIRST/"case_scores.json"))
    hot = artifact_checks(root,p,exam,raw)
    cases = J.case_table(exam,labels,raw)
    check(same(cases,read(root/"case_scores.json")),"case recompute")
    for row in cases["loop"]:
        v = row["values"]
        if not row["control"]:
            contrast = labels[row["id"]]["answer"]!=labels[row["id"]]["donor"]
            check(v["joint"]==int(contrast and all(v[k] for k in ("asked","valid","own","donor"))),
                  "per-case conjunction")
    expected = J.summarize(p,cases,raw,hot,compare=paired)
    expected["runtime"] = J.estimate(root,p,exam,raw)
    check(same(expected,read(root/"result.json")),"independent score and bootstrap")
    print(f"AUDIT_OK 4B-64 pids={len(pids)}+1 hot/cold={hot['exact']}/{hot['n']} max_abs=0.0 "
          f"violations=0 baseline_joint=136/174 static_nodes={static} bootstrap={J.DRAWS}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path)
    parser.add_argument("--cpu-check",action="store_true")
    args = parser.parse_args()
    if args.cpu_check:
        cpu_check()
    else:
        check(args.run_dir is not None,"--run-dir is required")
        audit((J.E.ROOT/args.run_dir).resolve())


class FixtureBackend:
    """Functional double. It never reads model weights or evaluates accuracy."""
    def __init__(self):
        self.routes = []
        self.writes = []
        self.reads = []

    def route(self,rows):
        self.routes.extend(rows)
        out = []
        for directory,text,reading in rows:
            tagged = re.findall(r"【([^】]*)】",text)
            if reading:
                if tagged:
                    out.append(tagged[0] if tagged[0] in directory else I.MISSING)
                elif "两处" in text and [k for k in directory if k != I.DEFAULT]:
                    out.append(next(k for k in directory if k!=I.DEFAULT))
                else:
                    out.append(I.DEFAULT if I.DEFAULT in directory else I.MISSING)
            else:
                out.append(tagged[0] if tagged else I.DEFAULT)
        return out

    def notes(self,rows):
        out = []
        for old,text in rows:
            self.writes.append(("note",text))
            if "毁坏" in text:
                y = "陌生人 项:坏"
            elif "追加" in text:
                y = old+";旁项:正常"
            else:
                y = old if "平时" not in text and not old else (
                    ("杜杭 属性:"+text.split("用")[-1].strip("。")) if "用" in text else old)
            out.append(I.NoteProposal(y,y))
        return out

    def advance(self,rows):
        out = []
        for prev,text in rows:
            self.writes.append(("mem",text))
            out.append(sha256((prev or b"")+text.encode()).digest())
        return out

    def single(self,q,note,neural,key):
        self.reads.append((key,note,neural))
        return I.Read("ANSWER_NOTE" if note else "ANSWER_MEMKV",key,
                      dict(text=note,ids=[17]),{},(key,))

    def combined(self,q,evidence,thinking):
        self.reads.append((thinking,evidence))
        return dict(text=evidence,ids=[21])


def unit_tests():
    fake = FixtureBackend()
    m = I.Memory(fake)
    s = I.State()
    updated = m.update(s,I.Experience("谢谢。"))
    check(updated==s and not fake.writes,"greetings")
    check(not I.level0_durability(I.Experience("那件东西平常都怎么用？")).worth,"pure question")
    check(I.level0_durability(I.Experience("甲的底盘固定用铁。那个盒子呢？")).worth,"answer plus question")
    a = m.update(s,I.Experience("【北亭】杜杭平时用铜。"))
    first = a.slot("北亭")
    check(first and first.neural and first.notes==("杜杭 属性:铜",),"new slot commit")
    y = m.update_many([(a,I.Experience("【北亭】杜杭平时用毁坏。"))])[0]
    check(y.destination==I.RECENT and y.state.slot("北亭")==first and y.state.recent.neural,
          "reject candidate before neural commit")
    z = m.update_many([(a,I.Experience("她的同事好像用铁。"))])[0]
    check(z.destination==I.RECENT and z.state.slot("北亭")==first,"uncertain attribution")
    r = m.update_many([(a,I.Experience("她现在固定改用铁。"))])[0]
    check(r.destination=="北亭" and r.state.slot("北亭").neural!=first.neural,"anchored pronoun")
    r2 = m.update_many([(a,I.Experience("更正一下，现在改用银。"))])[0]
    check(r2.destination=="北亭" and r2.state.slot("北亭").revision==2,"elliptical correction")
    blocked = m.update_many([(a,I.Experience("张禾和岑可都在，她改用银。"))])[0]
    check(blocked.destination!= "北亭", "competing subjects")
    default = m.update(I.State(),I.Experience("杜杭平时用石英。"))
    check(default.stable.neural and default.recent.neural is None,"stable default")
    uncertain = "据说展示品用蓝色。"
    concrete = "展览门口的说明是晶砂。"
    for mode,called in (("W0",True),("W1_neural",False),("W1_selective",False)):
        z = m.update_many([(default,I.Experience(uncertain))],write_mode=mode)[0]
        check(z.destination==I.RECENT and z.note_called==called and z.neural_called and
              z.state.stable==default.stable,"write ablation")
    z = m.update_many([(default,I.Experience(concrete))],write_mode="W1_selective")[0]
    check(z.destination==I.RECENT and z.note_called and z.neural_called,"selective specific assertion")
    box = m.update(a,I.Experience("【南坊】杜杭平时用银。"))
    f = m.read(box,I.Query("【北亭】和【南坊】的规则相同吗？"))
    check(f.action=="ANSWER_CROSS" and not f.signals["thinking"],"explicit two-slot")
    f = m.read(box,I.Query("【北亭】和【南坊】的规则有冲突吗？"))
    check(f.action=="ANSWER_CROSS" and f.signals["thinking"],"conditional two-slot")
    f = m.read(box,I.Query("这两处的规则一致吗？"))
    check(f.selected==("北亭","南坊") and not f.signals["thinking"],"two pass masked recall")
    check(m.read(box,I.Query("【别处】选什么？")).action=="ASK_CLARIFY","missing route")
    first_calls = len(fake.routes)
    check(m.read(box,I.Query("【北亭】选什么？")).route=="北亭" and
          len(fake.routes)==first_calls+1,"single slot fast route")
    m.read(box,I.Query("【北亭】选什么？"),enable_neural=False)
    check(fake.reads[-1][-1] is None,"disable neural read")
    m.read(box,I.Query("【北亭】选什么？"),enable_explicit=False)
    check(fake.reads[-1][1]=="" and fake.reads[-1][2],"disable explicit read")
    inactive = m.update(box,I.Experience("【北亭】杜杭平时用纸。"),enable_neural=False)
    check(inactive.slot("北亭").neural==box.slot("北亭").neural,"disable neural write")
    inactive = m.update(box,I.Experience("【北亭】杜杭平时用纸。"),enable_explicit=False)
    check(inactive.slot("北亭").notes==box.slot("北亭").notes,"disable explicit write")
    check(m.update(box,I.Experience("【北亭】杜杭平时用纸。"),enable_explicit=False,enable_neural=False)==box,
          "disable both")
    check(m.update(box,I.Experience("更正，改用纸。"),enable_explicit=False,enable_neural=False)==box,
          "disabled tracks cannot commit via revision")
    check(m.update(box,I.Experience("她现在改用什么？"))==box,
          "question cannot commit via active subject")
    changed = m.update(box,I.Experience("【北亭】杜杭平时用岩。"))
    for track in ("explicit","neural","both"):
        cleaned = I.reset(changed,track=track,target="北亭").slot("北亭")
        x,y = I.swap(changed,box,track=track,target="北亭")
        slot = x.slot("北亭")
        check(cleaned is None if track=="both" else (
            cleaned.notes==("",) and cleaned.neural==changed.slot("北亭").neural if track=="explicit"
            else cleaned.neural is None and cleaned.notes==changed.slot("北亭").notes),"independent reset")
        check(slot.notes==(box if track!="neural" else changed).slot("北亭").notes
              and slot.neural==(box if track!="explicit" else changed).slot("北亭").neural
              and I.swap(x,y,track=track,target="北亭")== (changed,box),"track swap involution")
    for cap in (8,16):
        state = I.State(cap)
        for j in range(400):
            key = "场所"+str(j)
            state = m.update(state,I.Experience(f"【{key}】杜杭平时用钢。"))
            check(I.persistent_bytes(state)<=I.byte_ceiling(cap) and len(state.named)<=cap,"global bound")
        check(state.slot("场所0") is None and state.slot("场所399"),"evicted and retained names")
        dictionaries = {k:state.slot(k).neural for k in I.controls(state,None) if state.slot(k).neural}
        check(I.restore(I.metadata(state),dictionaries)==state,"persistent round trip")
    return 31


def score_probe(exam,labels):
    # CPU plumbing fixture. Fake readouts deliberately include successful and
    # failed labels and are discarded before any run directories are created.
    m = I.Memory(FixtureBackend())
    raw = {}
    synthetic = dict(action="ASK_CLARIFY",route=I.MISSING,prediction=None,signals={},selected=[])
    for zone,phase in zip(("legacy","loop","stress"),J.EVALS,strict=True):
        cases = {}
        for r in exam[zone]:
            if zone=="loop":
                item = dict(pre=synthetic,byst_pre=None)
                if not r["control"]:
                    item.update(sim=dict(valid=False),own=dict(target=synthetic,byst=None,component=None),
                                donor=dict(target=None,byst=None,component=None))
            else:
                state,trace = J.write_many(m,[(r["turns"],r.get("capacity",16))])
                item = {mode:dict(read=synthetic,trace=trace[0],meta=I.metadata(state[0]),
                                  bytes=I.persistent_bytes(state[0]),read_ms=1.0)
                        for mode in r.get("modes",("W1_selective",))}
            cases[r["id"]] = item
        raw[phase] = dict(cases=cases)
    raw[J.EVALS[-1]]["benchmark"] = {
        k:dict(writes=[1.0],components={},reads={},same_evidence_old=[1.0],matched_single=[1.0])
        for k in I.MODES}
    table = J.case_table(exam,labels,raw)
    signals = J.summarize({"smoke":True},table,raw,hot={"n":0},compare=paired)
    check(len(signals["gates"])==12 and all(g["passed"] is None for g in signals["gates"].values()),
          "smoke score and gate plumbing")


def cpu_check():
    static = static_clean()
    n = unit_tests()
    base = independent_conjunction(read(J.E.SIXTYFIRST/"case_scores.json"))
    protocols = {}
    for smoke in (True,False):
        exam,labels,leak = J.cohort(smoke)
        keys = {r["id"] for region in ("legacy","loop","stress") for r in exam[region]}
        check(keys==set(labels) and len(keys)==sum(len(exam[r]) for r in ("legacy","loop","stress")),
              "public/private case mapping")
        for region in ("legacy","loop","stress"):
            for row in exam[region]:
                check(set(row).isdisjoint({"gold","answer","expected","oracle_writes","tickets","donor_gold","path"}),
                      "label in public exam")
        if smoke:
            score_probe(exam,labels)
        protocols[smoke] = dict(counts={k:len(v) for k,v in exam.items()},leakage=leak,
                                stress_turns=J.stress_turns(exam["stress"]),
                                unique_legacy_turns=sum(map(len,{tuple(r["turns"]) for r in exam["legacy"]})),
                                batch1_speed_turns=sum(len(r["turns"]) for r in exam["speed"]))
    fixture = [dict(cluster=["a",1],values=dict(x=1,y=0)),dict(cluster=["a",1],values=dict(x=1,y=1)),
               dict(cluster=["b",1],values=dict(x=0,y=1))]
    check(same(paired(fixture,"x","y"),J.paired(fixture,"x","y")),"independent bootstrap vector")
    upstream = J.seals()
    print(f"CPU_CHECK_OK static_nodes={static} unit_checks={n} baseline_joint={base[0]}/{base[1]} "
          f"official_files={len(upstream['model'])} bootstrap={J.DRAWS}")
    for key,report in protocols.items():
        print("SMOKE_DESIGN" if key else "FULL_DESIGN",report)


if __name__=="__main__":
    main()
