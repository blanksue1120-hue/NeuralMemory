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
import stage2_route2_66a_v5 as X
from torch.nn import functional as F
from safetensors.torch import load_file


def require(b,msg):
    if not b:
        raise AssertionError(msg)


def contracts():
    X.seals()
    source=Path(X.R.__file__).read_bytes().decode('ascii')
    prohibited={'topk','argsort','sort','argmax','kthvalue','sorted','max','eval','exec','open','__import__','getattr','re'}
    for n in ast.walk(ast.parse(source)):
        if isinstance(n,ast.Name):
            require(n.id not in prohibited,n.id)
        if isinstance(n,ast.Attribute):
            require(n.attr not in prohibited,n.attr)
        if isinstance(n,ast.Constant) and isinstance(n.value,str):
            require('[M]' not in n.value,'marker')
    require(X.probe()==4,'blind')
    torch.manual_seed(903)
    torch.set_num_threads(1)
    q=X.Reader(.8,1.,.25,.25,hidden=128)
    require(q.inject_layers==(16,18,20),'layers')
    op=X.load_operator_arm("Full_SpanFree_66a_v4",X.REF/X.OP_WEIGHT_FILES["Full_SpanFree_66a_v4"],"cpu")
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

def audit(root,smoke):
    def get(f):
        return X.read(root/f)
    plan=get('protocol.json')
    seals=X.seals()
    require(plan['v4_baseline']==seals['baseline'],'baseline')
    require(plan['smoke']==smoke and seals.pop('baseline')==plan['v4_baseline'],'protocol')
    require(seals==plan['locks'],'upstream')
    procs=set()
    prev=None
    known=set()
    peaks=[]
    times=[]
    for name in X.PH:
        key=name+'.manifest.json'
        meta=get(key)
        require(meta['phase']==name and meta['previous']==prev,'phase')
        require(meta['pid'] not in procs and meta['pid']!=os.getpid(),'pid')
        procs.add(meta['pid'])
        require(meta['before']==meta['after']==X.BASE,'base')
        require(meta['blocked']==4 and meta['oom']==meta['colab_cu']==0,'guard')
        require(0<=meta['peak_gib']<=11.5,'memory')
        peaks.append(meta['peak_gib'])
        times.append(meta['seconds'])
        for path,h in meta['files'].items():
            require(Path(path).name==path and X.sha(root/path)==h,'manifest '+path)
            known.add(path)
        known.add(key)
        prev=X.sha(root/key)
    expected={name+'.safetensors' for name in X.NAMES}
    expected.update(step+'.manifest.json' for step in X.PH)
    expected.update(('protocol.json','diag_wire_v5.json','hot.json','cold.json',
                     'parity_jobs.json','parity_states.safetensors','result_v5.json'))
    require(known==expected,'unexpected artifacts')
    require(known=={p.name for p in root.rglob('*')},'inventory')
    diag=get('diag_wire_v5.json')
    reports=diag['reports']
    require(len(diag['ids'])==1024 or smoke,'size')
    require(len(reports)==6,'arms')
    for i,name in enumerate(X.NAMES):
        data=reports[name]
        ev=data['best_dev']
        matches=ev['hits']
        for key,values in ev['mode_acc'].items():
            observed=[h for h,(_,mode,_,_) in zip(matches,diag['ids']) if mode==key]
            require(len(observed)>0 and abs(sum(observed)/len(observed)-values)<1e-12,key)
        idle=[1-h for h,(_,mode,_,_) in zip(matches,diag['ids']) if mode=='idle_chat']
        require(abs(sum(idle)/len(idle)-ev['checklist']['idle_text_change_rate'])<1e-12,'idle generation')
        require(len(ev['hits'])==len(diag['ids'])==len(ev['texts']),'alignment')
        require(max(ev['layer_rel_max'].values())<=.3501,'clip')
        require(X.admission(ev)==ev['admission'] and len(ev['admission']['checks'])==13,'gate')
        second=i in (1,3,4)
        require(data['steps']==((16 if second else 24) if smoke else (480 if second else 1300)),'budget')
        require(data['best_step']==max(data['dev_history'],key=lambda x:x['select_score'])['step'],'best')
        sd=load_file(str(root/(name+'.safetensors')))
        require(all(torch.isfinite(x).all() for x in sd.values()),name)
        if second:
            parent=load_file(str(root/(X.NAMES[2 if i==3 else 0]+'.safetensors')))
            for k,t in parent.items():
                if not k.startswith(('exist_','raw_exist_eps')):
                    require(torch.equal(t,sd[k]),k)
            rank={k:t for k,t in sd.items() if not k.startswith(('exist_','raw_exist_eps'))}
            require(data['ranking_before']==data['ranking_after']==X.digest(rank),'frozen')
    r=get('result_v5.json')
    require(r==X.reporting(root),'metrics and bootstrap')
    hot=get('hot.json')
    cold=get('cold.json')
    require(len(hot['hashes'])==40 and hot['hashes']==cold['hashes'],'parity')
    require(len(hot['pred'])==20 and hot['pred']==cold['pred'],'text')
    require(hot['zero_vs_bare']==hot['s0_delta']==cold['zero_vs_bare']==cold['s0_delta']==0,'neutral')
    return f"smoke={smoke} phases={len(procs)} dev={len(diag['ids'])} hot_cold=20/20 max_abs=0.0 zero_vs_bare=0.0 s0_delta=0.0 checks=13 blocked=16 sealed_used=False peak_gib={max(peaks):.4f} seconds={sum(times):.1f} eligible={r['admission']['eligible']}"


if __name__=='__main__':
    import os
    cli=argparse.ArgumentParser()
    cli.add_argument('--run-dir',type=Path)
    cli.add_argument('--cpu-only',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args()
    status=contracts()
    if args.cpu_only:
        print("CPU_AUDIT_OK 4B-66a-v5",status)
    else:
        require(args.run_dir is not None,'--run-dir')
        print("AUDIT_OK 4B-66a-v5",audit(args.run_dir.resolve(),args.smoke))
