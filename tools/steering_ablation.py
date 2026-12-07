"""Exploratory location/timing ablation of the locked sentence-trained directions."""
import argparse
import random
from time import perf_counter
from steering_trial import (RUNS, Path, torch, read, dump, digest, load_file, FrozenQwen,
                            ReaderWriter, Features, worlds, pool, run, metrics)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent",type=Path,default=RUNS/"steering-01")
    args=parser.parse_args()
    root=args.parent/"layer_ablation"
    root.mkdir(exist_ok=False)
    selected=read(args.parent/"selected.json")["winner"]
    if selected!="sentence_single_read":
        raise ValueError("This ablation is defined for the original reader and two trained directions")
    seed=7109
    dump(root/"protocol.json",dict(seed=seed,prefix="E",pairs=32,source=digest(Path(__file__)),
         purpose="post-primary exploratory ablation; identical fixed directions and r, remove one layer or later decoding interventions"))
    start=perf_counter()
    torch.set_num_threads(2)
    qwen=FrozenQwen()
    qwen.tokenizer.padding_side="left"
    reader=ReaderWriter(2560)
    reader.load_state_dict(load_file(RUNS/"initial-01"/"interface.safetensors"))
    reader.eval().requires_grad_(False)
    cases=worlds(Features(qwen),[reader],pool("E"),32,random.Random(seed))
    dump(root/"worlds.json",cases)
    ds=load_file(args.parent/"sentence_directions.safetensors")["directions"].to("cuda")
    result={}
    settings=[("zero",(18,30),ds,True,"zero"),("18_only",(18,),ds[:1],True,"own"),
              ("30_only",(30,),ds[1:],True,"own"),("both_prefill",(18,30),ds,False,"own"),
              ("both_continuous",(18,30),ds,True,"own")]
    for tag,layers,selected_ds,continuous,mode in settings:
        outputs=run(qwen,cases,(layers,1.,continuous,True,0),ds[:1],selected_ds,mode=mode)
        dump(root/(tag+".json"),outputs)
        result[tag]=metrics(cases,outputs)
        print(tag,result[tag],flush=True)
    dump(root/"result.json",dict(counts=result,seconds=perf_counter()-start))

if __name__=="__main__":
    main()
