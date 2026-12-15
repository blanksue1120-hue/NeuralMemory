"""Read-only independent auditor for 4B-59b English judge parity overlay."""
import argparse, hashlib, statistics, sys
import numpy as np

sys.dont_write_bytecode = True
import cross_scale_diag_59 as D
import judge_parity_59b as P
from cross_scale_diag_59 import check, read


def same(a, b, atol=1e-12, path=""):
    if isinstance(a, dict):
        check(isinstance(b, dict) and set(a) == set(b), "keys " + path)
        for k in a:
            same(a[k], b[k], atol, path + "/" + k)
    elif isinstance(a, (list, tuple)):
        check(isinstance(b, (list, tuple)) and len(a) == len(b), "len " + path)
        for i, v in enumerate(a):
            same(v, b[i], atol, path + "/" + str(i))
    elif type(a) is float or type(b) is float:
        check(type(a) in (int, float) and type(b) in (int, float) and abs(a - b) < atol, f"{path}: {a} vs {b}")
    else:
        check(type(a) == type(b) and a == b, f"mismatch {path}: {a} vs {b}")


def audit(root):
    _, pids = P.chain(root, P.PHASES)
    p = read(root / "protocol.json")
    same(P.scripts(), p["scripts"], path="scripts")
    same(P.verify_seals(), p["seals"], path="seals")
    check(p["experiment"] == "4B-59b" and p["seed"] == 590002 and p["draws"] == 10000, "protocol")

    v2_4b, v2_spot, fact_17b, abs_clean = P.build_jobs()
    j = read(root / "judgments.json")
    check(j["invalid"] == 0, "invalid verdicts")
    for bname, jobs in [("v2_4b", v2_4b), ("v2_spot", v2_spot), ("fact_17b", fact_17b), ("abs_clean", abs_clean)]:
        got = j["buckets"][bname]
        check(sum(len(r) for r in got.values()) == len(jobs), f"count {bname}")
        for (k, t), req in jobs.items():
            y = got[k][t]
            pv = P.parse_verdict(y["text"])
            check(pv in ("YES", "NO") and y["verdict"] == pv and 1 <= len(y["ids"]) <= req[2], f"verdict {bname}/{k}/{t}")
            h = hashlib.sha256((req[0] + "\n" + req[1]).encode()).hexdigest()
            check(y["prompt_sha"] == h, f"prompt_sha {bname}/{k}/{t}")

    old_j = {(r["method"], r["qid"]): r["output"]["text"] for r in read(D.EN / "lme_judge.json")["rows"]}
    gold = read(P.RUN59 / "private/labels.json")
    spot_ok = sum(
        j["buckets"]["v2_spot"][k][t]["verdict"] == old_j[t, gold[k]["qid"]]
        for k, row in j["buckets"]["v2_spot"].items()
        for t in row
    )
    check(spot_ok == j["v2_spot_matches"] and j["v2_spot_total"] == 64, "spot check")

    rows = read(root / "case_scores.json")
    res = read(root / "result.json")
    check(len(rows) == 500, "500 rows")
    check(res["v2_spot_matches"] == spot_ok and res["invalid"] == 0, "res header")

    for track, group_map in res["tracks"].items():
        for grp, obj in group_map.items():
            xs = [r for r in rows if grp in r["groups"] and r["tracks"][track]]
            check(len(xs) == obj["n"], f"n {track}/{grp}")
            for tag, stats in obj["methods"].items():
                vals = [r["tracks"][track][tag] for r in xs]
                for m in ("clean_judge", "raw_judge", "refusal_rate", "contain", "token_f1"):
                    same(float(statistics.mean(v[m] for v in vals)), stats[m], path=f"{track}/{grp}/{tag}/{m}")
            for key, pd in obj["paired"].items():
                pair_s, m = key.split("/")
                a, b = pair_s.split(" - ")
                arr = np.array([r["tracks"][track][a][m] - r["tracks"][track][b][m] for r in xs], dtype=float)
                rng = np.random.default_rng(590002)
                if np.all(arr == arr[0]):
                    ci = [float(arr[0]), float(arr[0])]
                else:
                    draws = []
                    for _ in range(40):
                        idx = rng.integers(0, len(arr), size=(250, len(arr)))
                        draws.append(arr[idx].mean(axis=1))
                    ci = np.quantile(np.concatenate(draws), [0.025, 0.975]).tolist()
                same(dict(n=len(arr), delta=float(arr.mean()), ci95=ci), pd, path=f"{track}/{grp}/{key}")

    print(f"AUDIT_OK_59B PIDs={pids} total_verdicts={len(v2_4b)+len(v2_spot)+len(fact_17b)+len(abs_clean)} "
          f"v2_spot={spot_ok}/64 invalid=0 draws=10000")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="4B-59b-judge-parity")
    args = ap.parse_args()
    root = (D.RUNS / args.run_name).resolve()
    check(root.parent == D.RUNS and root.name.startswith("4B-59b-"), "path")
    audit(root)
