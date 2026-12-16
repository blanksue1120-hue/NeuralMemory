"""Independently replay the Round 60b evidence without writing artifacts or using CUDA."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import math
import random
import re
import sys

sys.dont_write_bytecode = True
import numpy as np
import audit_native_explicit_60 as A
import native_cn_polish_60b as M

N,D = M.N,M.D
check,read,sha,same = M.check,M.read,M.sha,A.same


def audit_prepare(root,p):
    check(p["assets"]==M.assets() and p["scripts"]==M.script_pins() and p["warm"]==M.WARM,
          "asset and source pins")
    check(p["experiment"]=="4B-60b" and p["seed"]==M.SEED and p["draws"]==10000
          and p["dtype"]=="bfloat16" and p["closed_thinking"],"protocol identity")
    same(p["hyper"],{r:M.config(r,p["smoke"]) for r in M.HYPER},"configuration")
    same(p["cn_alloc"],M.CN_ALLOC_60B,"CN allocation")
    parent = read(M.PARENT/"protocol.json")
    check(all(p[k]==parent[k] for k in ("cn_system","router_system")),"prompt parity")
    allowed = {"legacy":{"id","bank","stream","q"},"episodes":{"id","bank","turns"},
               "router":{"case_id","bank","keys","text","read"},"cn":{"id","bank","q","turns"},
               "loop":{"id","bank","q","turns","path","reply_turns"}}
    data, labels, oracle = (read(root/name) for name in (M.PUB,M.LABELS,M.ORACLE))
    same((data,labels,oracle),M.materials(p["smoke"]),"sealed CN material")
    check(data.keys()==allowed.keys() and all(x.keys()==allowed[z] for z,rows in data.items() for x in rows)
          and all(x.keys()=={"streams","queries"} for x in oracle.values()),"public fields")
    all_episodes = {row["id"]:row for row in data["episodes"]}
    for key,schedule in oracle.items():
        n = len(all_episodes[key]["turns"])
        check(all(0<=i<n for s in schedule["streams"] for i in s)
              and all(i is None or 0<=i<len(schedule["streams"]) for i in schedule["queries"].values()),
              "oracle schedule indices")
    same({k:len(v) for k,v in data.items()},p["counts"],"theater sizes")
    if not p["smoke"]:
        check([len(data[k]) for k in ("legacy","cn","loop","router")]==[1864,288,242,500],"full size")
    pool = read(root/M.PRIVATE)
    same(pool,M.training_material(),"private training provenance")
    same(p["split"],M.split_report(pool),"budget and leakage")
    state = Counter(x["kind"] for x in pool["dev"]["state_dev"])
    check(sum(v for k,v in state.items() if k.startswith("habit/"))==12
          and sum(v for k,v in state.items() if k.startswith("trust/"))==12
          and len(state)==9,"state transition coverage")
    unchanged = {"habit/exception-ignore","trust/steady-keep"}
    check(all((x["target"]==x["old"])==(x["kind"] in unchanged) for x in pool["dev"]["state_dev"]),
          "state dev targets must describe persisted notes")
    for tag in ("state_dev","compact_dev"):
        rows = pool["dev"][tag]
        check(len({(x["old"],tuple(x["turns"])) for x in rows})==len(rows)==24,"unique dev transitions")
    check(all(len(x["target"].split(";"))==4 and all(len(s.split(":")[0].split()[-1])==2
          for s in x["target"].split(";")) for x in pool["dev"]["compact_dev"]),"four compact entries")
    return data,labels,oracle,pool


def audit_epoch(log,pool,n):
    excluded = set(pool["seen"])
    check(len(excluded)==6400 and len(pool["router_train"])==15850,"previous epoch draw")
    rng = random.Random(M.SEED+1)
    remaining = sorted(set(range(15850))-excluded)
    rng.shuffle(remaining)
    second = list(range(15850))
    rng.shuffle(second)
    picks = [index for row in log["trace"] for index in row["router_indices"]]
    check(all(len(row["router_indices"])==8 for row in log["trace"]),"router microbatch supply")
    same(picks,(remaining+second)[:8*n],"unseen-first routing sampler")
    first,other = picks[:9450],picks[9450:]
    check(len(set(first))==len(first) and not excluded.intersection(first),"epoch 1 duplication")
    same(log["coverage"],len(excluded.union(first)),"epoch 1 union")
    same((log["epoch1_new"],log["epoch2"]),(len(first),len(other)),"epoch boundaries")
    if n==1200:
        check(len(excluded.union(first))==15850 and len(other)==150,"full epoch completeness")


def audit_dev_cn(dev,evidence):
    macro, diagnostics = {},{}
    check(evidence.keys()==dev.keys(),"dev bucket evidence")
    for tag,rows in dev.items():
        scores, reader = [],[]
        for x,y in zip(rows,evidence[tag],strict=True):
            note = y["note"]
            valid = len(note.encode("utf8"))<=80
            check(valid and isinstance(y["noop"],bool),"dev 80B")
            if tag=="chatter_keep":
                check(y["response"] is None,"chatter reader")
                scores.append(int(note==x["old"] and y["noop"]))
                continue
            hit = D.em(y["response"],x["gold"])
            reader.append(hit)
            exact = int(x.get("target")==note)
            if tag=="d1_ban_dev":
                clause = "禁用:"+x["target"].rsplit("禁用:",1)[1]
                score = .5*(exact + int(clause in note and valid and not re.search(r"避用[:：]",note)))
            elif tag=="kdconv_dev":
                gold = D.norm(x["gold"])
                score = int(gold!="" and gold in D.norm(y["response"]))
            elif tag=="overflow_latest":
                score = hit if x["gold"] in note and note.count(";")+1>=min(4,x["target"].count(";")+1) else 0
            elif tag=="ban_alt_dev":
                score = hit if f"禁用:{x['banned']}" in note and f"可用:{x['gold']}" in note else 0
            elif tag=="compact_dev":
                score = .5*(hit+int(valid and note.count(";")>=3 and x["gold"] in note))
            else:
                score = .5*(hit+exact)
            scores.append(score)
        macro[tag] = math.fsum(scores)/len(scores)
        diagnostics[tag] = math.fsum(reader)/len(reader) if reader else None
    return dict(cn_select=math.fsum(macro.values())/8,buckets=macro,reader_em=diagnostics)


def audit_train(root,p,pool,role):
    log = read(root/f"{role}_summary.json")
    cfg,adapter = p["hyper"][role],root/M.ADAPTER[role]
    baseline = read(M.PARENT/f"{role}_summary.json")
    warm_path = M.PARENT/N.ADAPTER[role]
    check(sha(warm_path)==log["warm_sha"]==M.WARM[role]==baseline["adapter_sha"]
          and sha(adapter)==log["adapter_sha"],"adapter provenance")
    check(log["base_before"]==log["base_after"]==baseline["base_after"]
          and log["no_lora_diff"]==0 and 0<=log["teacher_loss_diff"]<=.01,"frozen base/teacher gates")
    trace = log["trace"]
    same([r["step"] for r in trace],list(range(1,cfg["steps"]+1)),"optimizer steps")
    for r in trace:
        step = r["step"]
        if step<=cfg["warmup"]:
            lr = cfg["lr"]*(step/cfg["warmup"])
        else:
            phase = (step-cfg["warmup"])/(cfg["steps"]-cfg["warmup"])
            lr = cfg["min_lr"]+(cfg["lr"]-cfg["min_lr"])*(math.cos(math.pi*phase)+1)/2
        same(r["lr"],lr,"step learning rate")
        check(len(r["lengths"])==cfg["effective"]//2 and all(n>0 for n in r["lengths"])
              and math.isfinite(r["loss"]) and r["seconds"]>0
              and 0<r["peak_alloc_gib"]<=r["peak_reserved_gib"],"train telemetry")
    if role=="router":
        audit_epoch(log,pool,cfg["steps"])
    else:
        check(log["fast_decode"]==1.0,"fast decode parity")
        totals, counts = Counter(), {}
        for bucket,bins in pool["cn"].items():
            order = sorted(bins)
            counts[bucket] = dict.fromkeys(order,0)
            for row in trace:
                check(row["cn_sub_bins"].keys()==pool["cn"].keys(),"CN-only batch structure")
                expected = [order[(totals[bucket]+j)%len(order)] for j in range(p["cn_alloc"][bucket])]
                same(row["cn_sub_bins"][bucket],expected,"CN sub-bin schedule")
                totals[bucket] += len(expected)
                for key in expected:
                    counts[bucket][key] += 1
        same(log["cn_counts"],totals,"CN sample counts")
        same(log["cn_sub_counts"],counts,"CN sub-bin coverage")
    curve = log["curve"]
    same([x["step"] for x in curve],list(range(0,cfg["steps"]+1,cfg["eval_every"])),"step zero and eval schedule")
    dev = M.dev_data(pool,role,p["smoke"])
    for a,b in zip(curve,read(root/f"{role}_dev.json"),strict=True):
        if role == "router":
            intro,normal = [],[]
            for x,y in zip(dev,b,strict=True):
                (intro if x["kind"] in ("intro_meta_dev","intro_meta_skip") else normal).append(x["gold"]==y["text"])
            breakdown = {"intro":sum(intro)/len(intro),"base":sum(normal)/len(normal)}
            values = dict(macro=math.fsum(breakdown.values())/2,breakdown=breakdown,
                          total=(sum(intro)+sum(normal))/(len(intro)+len(normal)))
        else:
            values = audit_dev_cn(dev,b)
        same({k:a[k] for k in values},values,role+" dev")
    best = max(curve,key=lambda x:(x["macro"],x["total"]) if role=="router" else x["cn_select"])
    digest,count = A.adapter_geometry(adapter,cfg["rank"])
    warm_digest,_ = A.adapter_geometry(warm_path,cfg["rank"])
    check(curve[0]["weight_digest"]==warm_digest and digest==best["weight_digest"]
          and log["best_step"]==best["step"] and count==log["params"]==N.RANKS[role][1],
          "step-zero provenance or checkpoint selection")


def audit_write(root,data,oracle):
    routes,notes,rep = (read(root/name) for name in (M.ROUTES,M.NOTES,"write_summary.json"))
    A.route_inventory(data,routes)
    units,refs,plan = N.unit_plan(data,oracle,routes)
    updated,suffixes = N.update_plan(plan)
    check(rep["unique_streams"]==len(units) and rep["unique_updates"]==len(suffixes),"slot write de-dup")
    eos = read(N.MODEL/"generation_config.json")["eos_token_id"]
    eos = {eos} if isinstance(eos,int) else set(eos)
    before = A.replay_notes(units,[N.NONE]*len(units),rep["cn_trace"],eos)
    initial = [N.NONE if x["base"] is None else before[x["base"]] for x in suffixes]
    after = A.replay_notes([x["turns"] for x in suffixes],initial,rep["post_trace"],eos)
    derived = N.notes_payload(data|{"en":[]},refs,plan,before,{k:after[i] for k,i in updated.items()},{})
    del derived["en"]
    same(notes,derived,"blind note inventory")
    for tag,stats in rep["stats"].items():
        trace = rep[tag+"_trace"]
        sizes = [len(row["text"].encode()) for row in trace]
        for metric,key in (("raw_biyong_count","raw"),("stored_biyong_count","text")):
            same(stats[metric],sum(bool(re.search(r"避用[:：]",row[key])) for row in trace),tag+"/"+metric)
        check(max(sizes,default=0)==stats["max_bytes"]<=80 and stats["overflow_count"]==0,"write cap")
        same(stats["n"],len(trace),"trace count")
        same(stats["avg_bytes"],math.fsum(sizes)/len(sizes) if sizes else 0,"byte mean")
        same(stats["skip_rate"],sum(int(x["noop"]) for x in trace)/len(trace) if trace else 0,"skip rate")
        same(stats["clip_rate"],sum(int(x["clipped"]) for x in trace)/len(trace) if trace else 0,"clip rate")
    return notes,routes


def audit_infer(root,p,notes):
    preds = read(root/"cn.json")
    jobs = M.jobs_for(notes)
    check({(k,m) for k,v in preds.items() for m in v}==jobs.keys(),"evaluated methods")
    seen = {}
    for (k,method),job in jobs.items():
        out = preds[k][method]
        check(0<=out["h_note"]<=20 and 1<=len(out["ids"])<=job[-1] and len(out["top5"])==5
              and all(0<=prob<=1 for _,prob in out["top5"]),"prediction format")
        check(seen.setdefault(job,out)==out,"identical prompt de-duplication")
    hot,cold = read(root/"hot_ref.json"),read(root/"cold.json")
    keys = [(x["id"],x["method"]) for x in hot]
    check(keys==M.hot_keys(notes,p) and len(keys)==len(set(keys))==(16 if p["smoke"] else 64),
          "stratified reference keys")
    check(hot==cold and hot==[dict(id=k,method=m,**preds[k][m]) for k,m in keys],"hot/cold full exact")
    return preds,len(keys)

def audit_cases(data,labels,pred,routes):
    prior = {x["id"]:x for x in read(M.PARENT/"case_scores.json") if x["zone"]!="en"}
    diag = {x["id"]:x for x in read(N.ROUND59/"case_scores.json")}
    cn15 = read(N.CN/"case_scores.json")
    output = []
    for zone in M.PAIRS:
        for x in data[zone]:
            k = x["case_id"] if zone=="router" else x["id"]
            g,base = labels[k],prior[k]
            values = dict(base["values"])
            entropy = dict(base["entropy"])
            for name,stats in diag.get(k,{}).get("values",{}).items():
                if name in values:
                    same(values[name],stats,"Round 59 reference scores")
                values[name] = stats
            if zone=="loop":
                original = cn15["interaction"][g["i"]]
                same(values["17_note"]["em"],original["no_wb_note"],"1.7B note reference")
                same(values["17_sym"]["em"],original["no_wb_sym"],"1.7B symmetric reference")
                if "17_post_note" in values:
                    same(values["17_post_note"]["em"],original["clarify_own_note"],"1.7B post reference")
            elif zone=="router":
                original = cn15["router"][g["i"]]["metrics"]
                same(values["17_router_v31"],{"raw":original["v31_raw"],"normalized":original["v31_norm"]},"1.7B router")
            for method,y in pred.get(k,{}).items():
                t,answer = y["text"],g["answer"]
                entropy[method] = y["h_note"]
                if zone=="cn":
                    a,b = D.norm(t),D.norm(answer)
                    values[method] = {"em":int(a==b),"contain":int(bool(b) and b in a),"token_f1":D.f1(a,b)}
                elif zone=="loop":
                    values[method] = {"em":D.em(t,answer),"abstain":D.em(t,"信息不足")}
                else:
                    slot = routes["reads"][k]["key"] if method==M.MAIN[0] else g["target"]
                    values[method] = {"em":D.em(t,answer) if answer is not None else int(slot==g["target"])}
            if zone in ("legacy","router"):
                y = routes["router" if zone=="router" else "reads"][k]
                target = g["answer"] if zone=="router" else g["target"]
                values[M.ROUTER] = {"raw":int(target==y["text"]),"normalized":int(target==y["key"])}
            row = base | {"values":values,"entropy":entropy}
            if zone=="loop":
                row["probe_score"] = entropy[M.PROBE]+(100.0 if values[M.PROBE]["abstain"] else 0.0)
            output.append(row)
    return output


def bootstrap(rows,left,right,metric):
    pairs = {}
    for row in rows:
        a,b = (row["values"].get(name,{}).get(metric) for name in (left,right))
        if a is not None and b is not None:
            pairs.setdefault(tuple(row["cluster"]),[]).append(a-b)
    if not pairs:
        return None
    sums = np.array([math.fsum(x) for x in pairs.values()])
    n = np.array([len(x) for x in pairs.values()])
    ci = np.empty(10000)
    rng = np.random.default_rng(602001)
    for block in range(0,len(ci),250):
        take = rng.integers(0,len(n),(250,len(n)))
        ci[block:block+250] = sums[take].sum(axis=1)/n[take].sum(axis=1)
    return dict(n=int(n.sum()),clusters=len(pairs),delta=math.fsum(sums)/n.sum(),
                ci95=np.percentile(ci,[2.5,97.5]).tolist())


def audit_groups(rows,report):
    for zone,contrasts in M.PAIRS.items():
        cohort = [r for r in rows if r["zone"]==zone]
        tags = {g for r in cohort for g in r["groups"]}
        check(tags==report[zone].keys(),"score grouping")
        for tag in tags:
            group = [r for r in cohort if tag in r["groups"]]
            columns,entropies = defaultdict(list),defaultdict(list)
            for r in group:
                for k,v in r["values"].items():
                    for metric,x in v.items():
                        columns[k,metric].append(x)
                for k,v in r["entropy"].items():
                    entropies[k].append(v)
            methods = defaultdict(dict)
            for (k,m),v in columns.items():
                methods[k].update(n=len(v),**{m:math.fsum(v)/len(v)})
            cs = {}
            for a,b in contrasts:
                for metric in methods.get(a,{}).keys() & methods.get(b,{}).keys() - {"n"}:
                    ci = bootstrap(group,a,b,metric)
                    if ci is not None:
                        cs[f"{a} - {b}/{metric}"] = ci
            same(report[zone][tag],dict(n=len(group),methods=methods,paired=cs,
                 h_q10_median_q90={k:np.percentile(v,[10,50,90]).tolist() for k,v in entropies.items()}),
                 zone+"/"+tag)


def audit_detection(data,labels,rows,report,routes):
    loop = [r for r in rows if r["zone"]=="loop"]
    control,missing = ([r for r in loop if x in r["groups"]] for x in ("control","missing"))
    rates = {"TAR":sum(r["values"][M.PROBE]["abstain"] for r in missing)/len(missing),
             "FAR":sum(r["values"][M.PROBE]["abstain"] for r in control)/len(control),
             "control_accuracy":sum(r["values"][M.PROBE]["em"] for r in control)/len(control)}
    same(report["probe_detection"],rates,"probe TAR/FAR")
    aucs = {}
    for tag in (D.D1,"missing"):
        positives = [r for r in loop if tag in r["groups"]]
        aucs[tag+" vs control"] = {}
        for key,metric in (("h_note",lambda r:r["entropy"][M.PROBE]),("probe_score",lambda r:r["probe_score"])):
            pairs = [metric(a)-metric(b) for a in positives for b in control]
            aucs[tag+" vs control"][key] = (sum(x>0 for x in pairs)+.5*pairs.count(0))/len(pairs) if pairs else None
    same(report["loop_auc"],aucs,"both AUC signals")
    readouts = report["routing"]
    for signal in (N.AMB,N.MISS):
        pairs = [(labels[r["id"]]["target"]==signal,routes["reads"][r["id"]]["text"]==signal)
                 for r in data["legacy"]]
        yes,no = sum(a for a,b in pairs),sum(not a for a,b in pairs)
        tp,fp = sum(a and b for a,b in pairs),sum(not a and b for a,b in pairs)
        same(readouts["detection"][signal],dict(positive_n=yes,other_n=no,TP=tp,FP=fp,
             TAR=tp/yes if yes else None,FAR=fp/no if no else None),"route TAR/FAR")
    stream_labels = {x["stream"]:labels[x["id"]] for x in data["legacy"]}
    expected = defaultdict(dict)
    for zone in ("episodes","loop"):
        for x in data[zone]:
            key = x["id"]
            g = (stream_labels if zone=="episodes" else labels)[key]["writes"]
            y = routes["turns"][key]
            count = expected[x["bank"]].setdefault(zone,Counter())
            count.update(correct=sum(t==r["key"] for t,r in zip(g,y,strict=True)),
                         n=len(g),slots=len(routes["dirs"][key]),streams=1)
    for banks in expected.values():
        for stats in banks.values():
            stats["accuracy"] = stats["correct"]/stats["n"] if stats["n"] else None
    same(readouts["banks"],expected,"per-bank routing")
    same(readouts["s2b_raw"],Counter(routes["reads"][x["id"]]["text"] for x in data["loop"]
                                    if x["path"]=="P1_ambiguity"),"S2b raw outputs")


def audit(root,smoke,prepare_only):
    _,pids = M.chain(root,M.PHASES[:1] if prepare_only else M.PHASES)
    p = read(root/"protocol.json")
    check(p["smoke"]==smoke,"run mode")
    data,labels,oracle,pool = audit_prepare(root,p)
    if prepare_only:
        print("PREPARE_AUDIT_OK",p["counts"],"violations=0 overflow=0",flush=True)
        return
    for role in ("router","writer"):
        audit_train(root,p,pool,role)
    notes,routes = audit_write(root,data,oracle)
    preds,n = audit_infer(root,p,notes)
    rows = audit_cases(data,labels,preds,routes)
    same(read(root/"case_scores.json"),rows,"case-by-case score")
    result = read(root/"result.json")
    audit_groups(rows,result["results"])
    audit_detection(data,labels,rows,result,routes)
    check(result["hot_cold"]==n and result["max_abs_h_note_diff"]==0.0 and result["draws"]==10000,
          "result gates")
    english = result["english_frozen"]
    check(english["adapter_sha"]==M.WARM["writer"] and english["source_score_manifest"]==M.PARENT_SEAL,
          "preserved EN provenance")
    old = read(M.PARENT/"result.json")["results"]["en"]
    same(english["tracks"],{tag:{g:{k:stats["methods"][k] for k in N.EN_NATIVE if k in stats["methods"]}
                                 for g,stats in track.items()} for tag,track in old.items()},"sealed EN metrics")
    coverage = read(root/"router_summary.json")["coverage"]
    print(f"AUDIT_OK smoke={smoke} PIDs={pids} hot/cold={n}/{n} max_abs_h_note_diff=0.0 "
          f"epoch1_coverage={coverage}/15850 violations=0 overflow=0 draws=10000",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    M.arguments(parser)
    parser.add_argument("--prepare-only",action="store_true")
    args = parser.parse_args()
    audit(M.run_root(args),args.smoke,args.prepare_only)


if __name__=="__main__":
    main()
