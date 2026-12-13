"""Prequential trust forecasts after hidden source changes, using a four-float recurrent source state."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import save_file

from source_evidence_trial import (decisions, dump, gen, label, logit, machine, metadata,
                                   paired_interval, pair_values, scalar, torch)

FITS=(36037,36061)
STAGES=(0,1,2,4,8,16,32)
RATES=(.53,.91)


class TrustGRU(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=torch.nn.GRU(1,4,batch_first=True)
        self.output=torch.nn.Linear(4,1)

    def forward(self,x):
        # Position j predicts the observation following the j already verified outcomes.
        h=torch.zeros(1,x.shape[0],4,device=x.device)
        sequence,_=self.gru(2*x[:,:,None]-1,h)
        previous=torch.cat((h.transpose(0,1),sequence),dim=1)
        return self.output(previous).squeeze(-1)


def train_model(seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=TrustGRU()
    opt=torch.optim.AdamW(net.parameters(),lr=.012)
    losses=[]
    for _ in range(360):
        batch,n=96,56
        flip=rng.random((batch,n))<rng.uniform(.012,.09,(batch,1))
        flip[:,0]=rng.random(batch)<.5
        # Use cumulative integer parity (stable for arbitrary array lengths).
        regime=np.cumsum(flip.astype(np.int32),axis=1)%2
        p_lo=rng.uniform(.50,.60,(batch,1))
        p_hi=rng.uniform(.86,.96,(batch,1))
        hit=torch.tensor(rng.random((batch,n))<np.where(regime,p_hi,p_lo),dtype=torch.float32)
        logits=net(hit[:,:-1])
        loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,hit)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        losses.append(loss.item())
    return net.eval().requires_grad_(False),losses


def episodes(seed,blocks):
    rng=np.random.default_rng(seed)
    result=[]
    for b in range(blocks):
        uniforms=rng.random((4,57))
        offset=int(rng.integers(0,2))
        for i,(old,new) in enumerate(((0,0),(1,1),(1,0),(0,1))):
            p=np.where(np.arange(57)<24,RATES[old],RATES[new])
            hit=(uniforms[i]<p).astype(int)
            result.append(dict(block=b,old=old,new=new,observations=hit.tolist(),orientation=offset))
    return result


def simple_forecast(seq,gamma):
    success=total=0.
    forecast=[]
    for hit in seq:
        forecast.append((success+2*.72)/(total+2))
        success=gamma*success+hit
        total=gamma*total+1.
    return forecast


def forecast(net,rows):
    x=torch.tensor([e["observations"][:-1] for e in rows],dtype=torch.float32)
    return torch.sigmoid(net(x)).numpy().astype(float)


def weighted_window(seq):
    # Exact finite-state baseline of the same 16-byte payload = last four outcomes as FP32.
    out=[]
    for j in range(len(seq)):
        window=seq[max(j-4,0):j]
        out.append((sum(window)+2*.72)/(len(window)+2))
    return out


def run(root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    torch.set_num_threads(2)
    dump(root/"protocol.json",dict(metadata=metadata(),fits=FITS,dev=36433,test=36523,stages=STAGES,
         training="two frozen-test GRUs (4 FP32 hidden values/source) trained separately for 360 AdamW steps; source correctness bits only, forecast next bit before reveal. Synthetic varying switch rates; disjoint seeds. Shared parameter count recorded from model.",
         population="96 independent blocks, 4 source trajectories each: 24 outcomes from first regime then 33 from hidden second regime. No regime flags or true p given to estimators.",
         primary="Brier vs dev-selected discounted estimator pooled over 4,8,16 post-change steps in reversal sources: lower CI>0 for improvement in average across two fits, both means positive, stable penalty <=.01. Also compare equal 16-byte rolling window and analytic conditional calibration risk.",
         language="constructed contradictory report pair on new beacon. Two observations from now-high versus two separate now-low witnesses with matched estimated trust (magnify by factor 2, no past text). Old-vs-new dynamic and stable cases at step 8 and 16. This is a controlled reliability contrast.",
         correction="Time counted in verified outcomes/source, not messages forwarded. Dirichlet-style baseline prior fixed mean .72 strength 2."))
    models={}
    for seed in FITS:
        net,losses=train_model(seed)
        models[str(seed)]=net
        save_file(net.state_dict(),root/f"gru_{seed}.safetensors")
        dump(root/f"loss_{seed}.json",losses)
    dev=episodes(36433,128)
    dev_bits=np.array([r["observations"] for r in dev])
    candidates=(.62,.75,.85,.92,.97,1.)
    grid={}
    for g in candidates:
        prediction=np.array([simple_forecast(r["observations"],g) for r in dev])
        grid[g]=float(np.mean((prediction[:,[28,32,40]]-dev_bits[:,[28,32,40]])**2))
    best=min(candidates,key=grid.get)
    dump(root/"development.json",dict(seed=36433,brier=grid,selected=best))
    rows=episodes(36523,96)
    dump(root/"worlds.json",rows)
    truth=np.array([r["observations"] for r in rows])
    rates=np.array([RATES[r["new"]] for r in rows])
    forecasts={k:forecast(net,rows) for k,net in models.items()}
    forecasts.update(all=np.array([simple_forecast(r["observations"],1.) for r in rows]),
                     discount=np.array([simple_forecast(r["observations"],best) for r in rows]),
                     last4=np.array([weighted_window(r["observations"]) for r in rows]))
    dump(root/"forecasts.json",{k:v.tolist() for k,v in forecasts.items()})
    metrics,losses={},{}
    for arm,v in forecasts.items():
        metrics[arm]={}
        for tag,indices in (("switch",(2,3)),("stable",(0,1))):
            brier=(v-truth)**2
            calibration=(v-rates[:,None])**2
            losses[arm,tag]=brier.reshape(96,4,57)[:,indices,:][:,:,[28,32,40]].mean((1,2))
            metrics[arm][tag]={s:dict(brier=float(brier.reshape(96,4,57)[:,indices,24+s].mean()),
                 squared_probability_error=float(calibration.reshape(96,4,57)[:,indices,24+s].mean())) for s in STAGES}
    comparisons={}
    for base in ("discount","last4","all"):
        comparisons[base]={}
        for tag in ("switch","stable"):
            d=np.stack([losses[base,tag]-losses[str(seed),tag] for seed in FITS])
            comparisons[base][tag]=dict(**paired_interval(d.mean(0)),by_fit=d.mean(1).tolist())
    qwen,_,directions=machine()
    behavior={}
    for s in (8,16):
        for group,ix in (("switch",(2,3)),("stable",(0,1))):
            name=group+str(s)
            behavior[name]={}
            for arm,values in forecasts.items():
                cues,rs,expected=[],[],[]
                for b in range(96):
                    low,high=(values[4*b+i,24+s] for i in ix)
                    rr=scalar(2*(logit(max(.5,high))-logit(max(.5,low))))
                    first=1 if rows[4*b]["orientation"] else -1
                    for sign in (first,-first):
                        cues.append(f"TR{b:04d}")
                        rs.append(sign*rr)
                        expected.append(dict(truth=label(sign)))
                predictions=gen(qwen,directions,cues,rs)
                dump(root/f"{name}_{arm}.json",dict(r=rs,target=expected,text=predictions))
                behavior[name][arm]=decisions(predictions,expected)
    criterion=comparisons["discount"]
    dump(root/"result.json",dict(metrics=metrics,contrasts=comparisons,actions=behavior,selected_discount=best,
         shared_parameters=sum(p.numel() for p in net.parameters()),
         passed=criterion["switch"]["ci"][0]>0 and min(criterion["switch"]["by_fit"])>0 and criterion["stable"]["mean"]>=-.01,
         seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)

