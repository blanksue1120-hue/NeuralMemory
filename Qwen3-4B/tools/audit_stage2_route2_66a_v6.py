"""Offline, read-only contract and artifact checks."""
import ast
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import argparse
import math
import hashlib
import torch
import numpy as np
import stage2_route2_66a_v6 as X
from torch.nn import functional as F
from safetensors.torch import load_file


def require(b,msg):
    if not b:
        raise AssertionError(msg)



import json,os,copy
from collections import defaultdict,Counter
import statistics, itertools, re
import audit_stage2_route2_66a_v4 as old
from transformers import AutoTokenizer
check=X.check
LOCKS={'exp_operator_66.py': '88d1bb6df4d627187d4e678266c8e05bb8a3563901f8457bf67fc182402c7537', 'exp_operator_66a_reader.py': '7a24dbf93b1d5242781029dc481efef5a82f3442cb2d83021dc1a6031b17f2a8', 'exp_operator_66a_reader_v2.py': '2d66abdd4ebefbe135b3a4dc30a824ccaa6ce518dd9f12fa3e1b01964374cc7e', 'exp_operator_66a_reader_v3.py': 'cbf1891a9d0b1ea4d0398cfc196a25d02c0a63e062e94b26e4b7cfe64625775e', 'audit_stage2_route2_66a_v5.py': 'abb923f42a096e05a186e5e1ec7d351ef781c57a8da9ae93f7817efc3ff4950b', 'stage2_route2_66a_v4.py': '5b7f43011626a4f11ef746c7491c5a8e44401b2536a0a886cd3a029138f8c991', 'stage2_route2_66a_v5.py': '34309692b4ac30f545dc422c183c1d168431060be01042be99ce665260c28faf'}
def locks():
    require(LOCKS==X.LOCKS and len(LOCKS)==7,'pins')
    for path,h in LOCKS.items():
        require(hashlib.sha256((X.ROOT/path).read_bytes()).hexdigest()==h,path)

def probe():
    import tempfile
    # Locked v5 probe executes against dummy names in a separate interpreter.
    import subprocess
    cmd="import stage2_route2_66a_v5 as m; assert m.probe()==4"
    subprocess.run([sys.executable,'-B','-X','utf8','-c',cmd],cwd=X.ROOT,check=True)

def contracts():
    locks()
    source=Path(X.R.__file__).read_bytes().decode('ascii')
    prohibited={'topk','argsort','sort','argmax','kthvalue','sorted','max','eval','exec','open','__import__','getattr','re'}
    for n in ast.walk(ast.parse(source)):
        if isinstance(n,ast.Name):
            require(n.id not in prohibited,n.id)
        if isinstance(n,ast.Attribute):
            require(n.attr not in prohibited,n.attr)
        if isinstance(n,ast.Constant) and isinstance(n.value,str):
            require('[M]' not in n.value,'marker')
    probe()
    torch.manual_seed(903)
    torch.set_num_threads(1)
    q=X.Reader(.8,1.,.25,.25,hidden=128)
    require(q.inject_layers==(16,18,20),'layers')
    op=X.build_operator_arm(X.FULL_OP,torch.randn(len(X.LAYER_SPEC),128),seed=X.SEED)
    assert op.initial(1,'cpu',torch.bfloat16).numel()*2==282624
    h=torch.randn(2,24,128)
    h[0,:,0]=-0.
    def scan(t,zero=False):
        data=dict(readout_seq=torch.randn(2,t,2048),score_seq=torch.randn(2,t),
             head_scores=torch.randn(2,t,32),g_read=torch.rand(2,t),tau_sel=torch.rand(2,t),
             cos_sel=torch.rand(2,t),active=torch.ones(2,dtype=torch.bool),
             sel_eff_var=torch.rand(2,t),run_sigma2=torch.tensor(.1))
        if zero:
            for x in data.values():
                x.zero_()
        return data
    def apply(sr,x):
        out=q.prepare_read(sr)
        layers=sum([q.apply_layer(i,x,*out[:3]) for i in range(3)],())
        return out+layers
    with torch.no_grad():
        for length in (1,24):
            x=h[:,:length]
            out=apply(scan(length,length!=1),x)
            for i in (6,8,10):
                require(torch.equal(out[i].view(torch.int32),x.view(torch.int32)) and not out[i+1].count_nonzero(),'neutral')
        data=scan(24)
        data['tau_sel'].zero_()
        data['cos_sel'].fill_(1)
        data['g_read'].fill_(.03)
        q.exist_B[0].weight.normal_()
        out=apply(data,h)
        for name,i in [('use_fam_rescue',1),('use_cond_mod',7),('use_cond_exist',7)]:
            setattr(q,name,False)
            require(not torch.equal(out[i],apply(data,h)[i]),name)
            setattr(q,name,True)
        for param in q.parameters():
            param.mul_(1000)
        out=apply(data,h)
        small=apply({k:x[:,:19] if x.ndim>1 else x for k,x in data.items()},h[:,:19])
        for u,w in zip(out,small):
            require(torch.equal(u[:,:19],w),'prefix')
        for i in (7,9,11):
            require(float((out[i].norm(dim=-1)/h.norm(dim=-1)).max())<=.35+1e-7,'clip')
    q=X.Reader(.8,1.,.25,.25,hidden=128)
    X.projection_policy(q,True)
    snap=X.blocked_set(q)
    opt=torch.optim.AdamW([x for x in q.parameters() if x.requires_grad])
    apply(data,h)[7].sum().backward()
    opt.step()
    X.identical(snap,X.blocked_set(q))
    return 'locks=3 state_bytes=282624 S0=0.0 decode=0.0 ClipRel<=0.35 prefix=0.0 ranking=0.0 sealed_blocked=4'

def matches(a,b):
    check(a.keys()==b.keys(),'keys')
    for k in a:
        if not k.endswith(('rho_fast_logit','rho_slow_logit','eta_bias')):
            check(torch.equal(a[k],b[k]),k)

def verify_exam(ex,labels):
    grouped=defaultdict(set)
    rows=defaultdict(list)
    for c in ex['cases']:
        if c['bank']=='C1_reverse':
            a,b=c['choices']
            fam=c['source_family']
            check(any(X.reverse(fam,j,'sealed_v3').format(a=a,b=b)==c['q'] for j in range(3)),'reverse family')
            grouped[fam].add(c['q'].replace(a,'{a}').replace(b,'{b}'))
        if c['bank'] in ('N3_anti_shortcut_eq','N3_reverse_freq'):
            rows[c['bank']].append(c)
    check((len(ex['cases'])<500 or set(grouped)=={'N1','N2','N3'} and min(map(len,grouped.values()))>=2),'C1 confounded')
    stats=X.frequency(ex,labels)
    eq=stats['N3_anti_shortcut_eq']
    check(eq['clusters']>=16 and eq['n']>=64 and max(eq[k] for k in ('shorter','longer','first','last'))<=.55,'N3 frequency')
    check(stats['N3_reverse_freq']['shorter']==0,'reverse exposure')
    for c in rows['N3_anti_shortcut_eq']:
        x,y=c['choices']
        if x!=labels[c['id']]['answer']:
            x,y=y,x
        turns=ex['worlds'][c['world']]
        check(len(turns)==7 and all(t.count(x)==t.count(y)==1 for t in turns),'exposure')
        for name,counts in ((x,[4,0,3]),(y,[4,3,0])):
            clauses=[part for t in turns for part in t.split(chr(0xff0c)) if name in part]
            check([sum(word in t for t in clauses) for word in ('\u6838\u9a8c\u51c6\u786e','\u6838\u9a8c\u6709\u8bef','\u6682\u672a\u6838\u9a8c')]==counts,'verification counts')
    return stats

def cpu_data():
    tk=AutoTokenizer.from_pretrained(str(X.D.MODEL),local_files_only=True)
    for smoke in (True,False):
        tr,dv,ex,lab=X.build_data(smoke)
        verify_exam(ex,lab)
        check(len(dv['idle_chats'])>=128,'idle')
        X.leakage(tr,dv,ex,X.read(X.OLD66A_V1/'cold_input/exam.json'),X.read(X.OLD66A_V2/'cold_input/exam_v2.json'),tk)
    check(X.PIN3==X.sha(X.PUB3),'old exam')


def cpu():
    locks()
    torch.set_num_threads(2)
    old.cpu_unit_tests()
    contracts()
    cpu_data()
    import io
    def parity(data):
        stream=io.StringIO(newline=chr(13)+chr(10))
        json.dump(data,stream,ensure_ascii=False,allow_nan=False,indent=1)
        return hashlib.sha256(stream.getvalue().encode()).hexdigest()
    tr,dv,exam,labels=X.build_data(False)
    require([parity(k) for k in (exam,labels)]==list(X.PAPER.values()),'generated paper seal')
    require(dv==X.L.build_data(False)[1],'dev change')
    mu=torch.randn(len(X.LAYER_SPEC),64)
    op=X.build_operator_arm(X.FULL_OP,mu,seed=X.SEED)
    X.isolate(op)
    event=X.C65.clone_weights(op)
    arms=[X.matched(mu,event,name,True) for name in X.OP_ARMS]
    matches(*(o.state_dict() for o in arms))
    for op in arms:
        row=tuple(torch.randn(2,16,64) for _ in X.LAYER_SPEC)
        mask=torch.ones(2,16,dtype=torch.bool)
        before=op.scan_sequence(row,mask)['g_write'].detach().clone()
        opt=torch.optim.AdamW([p for p in op.parameters() if p.requires_grad])
        op.scan_sequence(row,mask)['g_read'].sum().backward()
        opt.step()
        check(torch.equal(before,op.scan_sequence(row,mask)['g_write']),'write freeze')
    print('CPU_AUDIT_OK 4B-66a-v6 locks=7 state_bytes=282624 S0=0.0 decode=0.0 ClipRel<=0.35 prefix=0.0 g_write=0.0 ranking=0.0 splits=6 violations=0 sealed_parity=True')


def ranking(weights):
    return {k:v for k,v in weights.items() if not k.startswith(('exist_','raw_exist_eps'))}


def audit(root,smoke):
    locks()
    root=root.resolve()
    proto=X.read(root/'protocol.json')
    check(proto['smoke']==smoke and proto['scripts']==X.scripts() and proto['upstream']==X.upstream_seals(),'protocol')
    check(proto['locked']==LOCKS and proto['base']==X.BASE and proto['state_bytes']==282624,'pins')
    stop=X.read(root/'stop.json') if (root/'stop.json').exists() else None
    phases=X.PHASES
    if stop:
        check(not smoke,'smoke stop')
        phases=phases[:2 if stop.get('stopped_at')=='stage1_ops' else 4]
    seq={}
    files=set()
    pids=set()
    times=[]
    peak=0.
    for step,n in zip(phases,(0,17,17,17,15,18,0)):
        path=step+'.manifest.json'
        m=X.read(root/path)
        require(m['phase']==step and m['previous']==seq and m['pid'] not in pids,step)
        pids.add(m['pid'])
        check(m['blocked']==n and m['before']==m['after']==X.BASE and m['oom']==m['colab_cu']==0,'runtime')
        check(0<=m['peak_gib']<=11.5 and m['seconds']>=0,'runtime bounds')
        peak=max(peak,m['peak_gib'])
        times.append(m['seconds'])
        seq[step]=X.sha(root/path)
        files.add(path)
        check(set(m['files'])==set(X.FILES[step]) and files.isdisjoint(m['files']),'inventory')
        for k,h in m['files'].items():
            p=root/k
            check(p.resolve().is_relative_to(root) and X.sha(p)==h,k)
            files.add(k)
    check(X.D.inventory(root)==files|({'stop.json'} if stop else set()),'extra files')
    ex,lab=X.read(root/X.PUBLIC),X.read(root/X.LABELS)
    ds=X.read(root/X.TRAIN)
    verify_exam(ex,lab)
    if not smoke:
        check(all(X.sha(root/k)==h for k,h in X.PAPER.items()),'paper')
    tk=AutoTokenizer.from_pretrained(str(X.D.MODEL),local_files_only=True)
    leak=X.leakage(ds['train_v3'],ds['dev_ood_v3'],ex,X.read(X.OLD66A_V1/'cold_input/exam.json'),
                   X.read(X.OLD66A_V2/'cold_input/exam_v2.json'),tk)
    check(leak==proto['leakage'] and leak['violations']==0,'split leak')
    first=X.read(root/'diag_ops_stage1.json')
    event=load_file(str(root/X.ST1))
    check(X.digest(event)==first['initial_tensor_hash'],'event seal')
    check(first['eligible']==all(first['checks'].values()) and len(first['checks'])==7,'stage1')
    if len(phases)==2:
        check(not first['eligible'],'unexpected stop')
        print('AUDIT_OK 4B-66a-v6 stopped_at=stage1_ops')
        return
    ops=X.read(root/X.OPS_META)['arms']
    check(set(ops)==set(X.OP_ARMS),'operators')
    for name,report in ops.items():
        current=load_file(str(root/X.OP_WEIGHT_FILES[name]))
        for key in report['frozen_keys']:
            check(torch.equal(current[key],event[key]),key)
        check(report['g_write_max_abs']==0 and report['steps']==(16 if smoke else 220),'frozen write')
    meta=X.read(root/X.WIRE_META)
    gates=X.read(root/'admission.json')
    rep=X.read(root/X.WIRE_REPORT)['projectors']
    for tag,parent in X.PARENTS.items():
        r=rep[tag]
        check(r['ranking_before']==r['ranking_after'],'ranking hash')
        sd,pre=[load_file(str(root/X.PROJ_WEIGHT_FILES[name])) for name in (tag,parent)]
        X.identical(ranking(sd),ranking(pre))
        check(r['steps']==(16 if smoke else 480) and rep[parent]['steps']==(24 if smoke else 1300),'matched budget')
        check(float(sd['exist_cap'])>0 and all(torch.isfinite(t).all() for t in sd.values()),'weights')
        check(X.admission(r['best_dev'])==r['best_dev']['admission'],'dev checklist')
    for tag in (X.COND,X.PLAIN):
        check(gates['arms'][tag]==rep[tag]['best_dev']['admission'] and len(gates['arms'][tag]['checks'])==13,'arms')
    winner=max((X.COND,X.PLAIN),key=lambda k:(int(gates['arms'][k]['eligible']),sum(gates['arms'][k]['checks'].values()),rep[k]['best_dev_score']))
    check(winner==meta['primary_arm']==gates['primary_arm'] and gates['eligible']==all(gates['checks'].values()),'primary')
    if len(phases)==4:
        check(not gates['eligible'] and stop['stopped_before_blind'],'blind stop')
        print('AUDIT_OK 4B-66a-v6 stopped_before_blind=True')
        return
    ev=X.read(root/X.EVAL_BLIND)
    cold=X.exact_cold_66a(root,ev)
    raw=X.read(root/'cold.json')
    check(raw['prefix_exact_zero'] and len(raw['prefix_invariance'])==12 and raw['noop_bit_exact']
          and raw['zero_vs_bare_max_abs']==raw['s0_delta_max_abs']==0 and cold['exact'] and cold['max_abs']==0 and cold['count']==20,'cold')
    check(raw['stability_1024']['passed'] and raw['profile']['state_bytes']==282624,'stability')
    result=X.read(root/'result.json')
    check(result['cold']==cold and result['primary_arm']==winner and len(result['gates'])==8,'report')
    table=X.read(root/'case_scores.json')
    for case,row in zip(ex['cases'],table,strict=True):
        cid=case['id']
        check(row['id']==cid,'case')
        if case['choices']:
            for arm,hit in row['hits'].items():
                predicted=X.parse_answer(ev['arms_answers'][arm][cid],case['choices'],allow_abstain=case['allow_abstain'],k_cand=case['k_cand'])
                gold=lab[cid]['donor_answer'] if arm=='donor_swap' and lab[cid]['donor_answer'] is not None else lab[cid]['answer']
                check(hit==int(predicted==gold),'case score')
    print(f"AUDIT_OK 4B-66a-v6 smoke={smoke} phases=7 cases={len(table)} state_bytes=282624 hot_cold=20/20 max_abs={cold['max_abs']} zero_vs_bare={raw['zero_vs_bare_max_abs']} s0_delta={raw['s0_delta_max_abs']} prefix_12=0.0 noop=0.0 primary={winner} eligible={gates['eligible']} violations=0 peak_gib={peak:.3f} oom=0 colab_cu=0 seconds={sum(times):.2f}")


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    mx=parser.add_mutually_exclusive_group(required=True)
    mx.add_argument('--cpu-only',action='store_true')
    mx.add_argument('--run-dir',type=Path)
    parser.add_argument('--smoke',action='store_true',default=None)
    opts=parser.parse_args()
    if opts.cpu_only:
        cpu()
    else:
        audit(opts.run_dir,X.read(opts.run_dir/'protocol.json')['smoke'] if opts.smoke is None else True)
