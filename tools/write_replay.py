"""Replay each delta write, recording when the target beacon's sign changes."""
from pathlib import Path
import argparse
from collections import Counter
from uuid import uuid4

from correspondence_trial import Readouts, FrozenQwen, RUNS, F, torch, load_file, dump, digest
from memory_trial import read, WIDTH

PARENT = RUNS / "prompt-diversity-01"
HEADS = RUNS / "correspondence-02" / "read_heads.safetensors"


def load_readers(qwen):
    reader = Readouts(qwen)
    reader.heads.load_state_dict(load_file(HEADS))
    reader.heads.eval().requires_grad_(False)
    return reader


@torch.no_grad()
def trace(qwen, reader, writer, rows):
    records=[]
    for row in rows:
        q=F.normalize(reader.heads[0](reader.query(row["cue"])[0]),dim=0)
        m=torch.zeros(WIDTH)
        steps=[]
        for cue, label in row["events"]:
            feature=qwen.feature(cue,"write")
            key=F.normalize(writer.key(feature),dim=0)
            previous=float(m@q)
            error=float((2*label-1) - m@key)
            similarity=float(key@q)
            m=writer.write(m,feature,2*label-1)
            score=float(m@q)
            assert abs(score-previous-error*similarity)<1e-5
            own_query=F.normalize(reader.heads[0](reader.query(cue)[0]),dim=0)
            steps.append(dict(score=score,delta=score-previous,similarity=similarity,
                              write_error=error,new_item_score=float(m@own_query)))
        records.append(dict(cue=row["cue"],truth=row["truth"],events=row["events"],
                            seed=row["seed"],steps=steps))
    return records


def sign(r):
    return "B" if r>0 else "A"


def stage_summary(records):
    result=[]
    for t in range(3):
        retained=[sign(w["steps"][t]["score"])==w["truth"] for w in records]
        both=sum(a and b for a,b in zip(retained[::2],retained[1::2]))
        s=dict(correct=sum(retained), pairs=both, n=len(records), newly_wrong=0,recovered=0)
        if t:
            prior=[sign(w["steps"][t-1]["score"])==w["truth"] for w in records]
            s["newly_wrong"]=sum(a and not b for a,b in zip(prior,retained))
            s["recovered"]=sum(not a and b for a,b in zip(prior,retained))
            for label,mask in (("flip_to_wrong",[a and not b for a,b in zip(prior,retained)]),
                               ("stayed_correct",[a and b for a,b in zip(prior,retained)])):
                sims=[abs(w["steps"][t]["similarity"]) for w,k in zip(records,mask) if k]
                s[label+"_mean_abs_similarity"]=sum(sims)/len(sims) if sims else None
        result.append(s)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=None)
    args=parser.parse_args()
    root=args.out or RUNS/("write-replay-"+uuid4().hex)
    root.mkdir(parents=True,exist_ok=False)
    worldfile=PARENT/"worlds.json"
    rows=read(worldfile)
    qwen=FrozenQwen()
    reader=load_readers(qwen)
    records=trace(qwen,reader,reader.writer,rows)
    error=max(abs(w["r"][0]-v["steps"][-1]["score"]) for w,v in zip(rows,records,strict=True))
    assert error<1e-5
    result=dict(stages=stage_summary(records),max_replay_error=error,world_sha=digest(worldfile),
                heads_sha=digest(HEADS),source=digest(Path(__file__)))
    dump(root/"trace.json",records)
    dump(root/"result.json",result)
    print(result,flush=True)

if __name__=="__main__":
    main()
