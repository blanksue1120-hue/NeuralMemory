"""A query-independent 4/8-bit codec for the frozen layer-6 episodic activation store."""
import argparse
from pathlib import Path
from time import perf_counter

from safetensors.torch import load_file,save_file
from memory_trial import RUNS,digest,dump,read
from one_question_trial import init_model,metadata,torch
from record_activation_trial import norm
from record_layer_transfer import paired_delta,read_memory

PARENT=RUNS/"record-layer-transfer-01"
BITS=(4,8)


def encode(memory,bits):
    bound=(1<<(bits-1))-1
    x=memory.float()
    scale=(x.abs().amax(dim=-1,keepdim=True)/bound).clamp_min(2**-24).half()
    q=(x/scale).round().clamp(-bound,bound).to(torch.int16)
    if bits==8:
        return dict(codes=q.to(torch.int8),scale=scale)
    unsigned=(q+bound).to(torch.uint8)
    return dict(codes=(unsigned[...,::2]<<4)|unsigned[...,1::2],scale=scale)


def unpack(data,bits):
    codes=data["codes"]
    if bits==4:
        codes=torch.stack((codes>>4,codes&15),dim=-1).flatten(-2).to(torch.int16)-7
    return (codes.float()*data["scale"]).to(torch.bfloat16)


def write(root):
    root.mkdir(exist_ok=False,parents=True)
    start=perf_counter();torch.set_num_threads(2)
    dump(root/"protocol.json",dict(metadata=metadata(),parent=PARENT.name,
        parent_sha=digest(PARENT/"layer6_full.safetensors"),bit_depth=BITS,
        design="Exploratory extension on the already evaluated 39 bank. No adjustment to names, queries, data, Qwen, signs or prompts. Encode each 2560-D position independently with one fp16 max-absolute scale, nearest signed symmetric integer. Physically pack two 4-bit codes per byte. No questions, field labels or future answers used at encoding. No learned weights.",
        gate="Preservation gate per bit depth: no more than two fewer both-fields-correct episodes than full BF16 in each domain (24 episodes/domain), for own and donor answers separately. Report paired differences, actual payload vs 16-position and 56-position BF16, per-text equality and independent cold readback. New-domain replication still necessary."))
    memory=load_file(PARENT/"layer6_full.safetensors")["record"]
    stats={}
    for bits in BITS:
        q=encode(memory,bits); recovered=unpack(q,bits)
        assert recovered.shape==memory.shape and torch.isfinite(recovered).all()
        test=torch.tensor([[[-2.,-.6,0.,2.]]],dtype=torch.bfloat16)
        toy=unpack(encode(test,bits),bits)
        assert torch.equal(toy[:,:,[0,2,3]],test[:,:,[0,2,3]])
        save_file(q,root/(f"int{bits}.safetensors"))
        stats[str(bits)]=dict(bytes_per_episode=sum(t.element_size()*t.numel() for t in q.values())//len(memory),
                              mse=float((recovered.float()-memory.float()).square().mean()))
    dump(root/"queries.json",read(PARENT/"queries.json"))
    dump(root/"write_runtime.json",dict(seconds=perf_counter()-start,codec=stats))


def cold(root):
    if (root/"cold.json").exists():raise FileExistsError("Existing readback")
    start=perf_counter();torch.set_num_threads(2)
    qwen=init_model();jobs=read(root/"queries.json");outputs={}
    for bits in BITS:
        memory=unpack(load_file(root/f"int{bits}.safetensors"),bits)
        outputs[f"int{bits}"]=read_memory(qwen,jobs,6,memory)
        outputs[f"int{bits}_donor"]=read_memory(qwen,[dict(j,mem=j["donor"]) for j in jobs],6,memory)
    dump(root/"cold.json",outputs)
    dump(root/"cold_runtime.json",dict(seconds=perf_counter()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30))


def score(root):
    if (root/"result.json").exists():raise FileExistsError("Existing scores")
    cases=read(PARENT/"scoring_records.json");jobs=read(root/"queries.json")
    old=read(PARENT/"cold.json");outputs=read(root/"cold.json");report={}
    for domain in sorted({j["domain"] for j in jobs}):
        area={}
        for arm,texts in outputs.items():
            donor=arm.endswith("_donor")
            base=old["layer6_full_donor" if donor else "layer6_full"]
            hs=[];bs=[];same=0
            for j,t,b in zip(jobs,texts,base,strict=True):
                if j["domain"]!=domain:continue
                target=cases[j["donor"] if donor else j["mem"]]["values"][j["field"]]
                hs.append(norm(t)==target);bs.append(norm(b)==target);same+=int(t==b)
            both=lambda hits:[x and y for x,y in zip(hits[::2],hits[1::2])]
            h=both(hs);b=both(bs)
            area[arm]=dict(exact=sum(hs),both=sum(h),bf16_both=sum(b),identical_text=same,
                           delta=paired_delta(h,b),within_margin=sum(h)>=sum(b)-2)
        report[domain]=area
    dump(root/"result.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("phase",choices=("write","cold","score"));p.add_argument("root",type=Path)
    a=p.parse_args();{"write":write,"cold":cold,"score":score}[a.phase](a.root)
