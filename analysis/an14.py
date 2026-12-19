"""Commit 14 analysis (new). Seed 1 (order seed) runs of INT3 on the embedding, its Gaussian noise and INT3 on groups, against the seed 1 baseline of commit 12, and pooled over the seeds 0 and 1."""
import json, os, sys
import numpy as np
EXP = r"<home>\Desktop\proposals\experiment_results"
sys.path.insert(0, EXP + r"\grpo_fast")
import analyze_study as an
crit = json.load(open(EXP + r"\grpo_fast\study_criteria.json"))
BR, BS, CL = crit["bootstrap_resamples"], crit["bootstrap_seed"], crit["ci_level"]
roots = [EXP + r"\study_commit1", EXP + r"\study_commit12", EXP + r"\study_commit13", EXP + r"\study_commit14"]
R = an.find_runs(roots)
def vec(folder):
    pm = an.per_map_stages(folder); maps = sorted(pm)
    return maps, np.array([float(np.mean(pm[m])) for m in maps]), pm
FIN = lambda m, s: R[("final", m, s)]
RUN = lambda m, s: R[("run", m, s)]
c0m, c0, _ = vec(FIN("control", 0)); c1m, c1, _ = vec(FIN("control", 1))
print("control s1 folder", FIN("control", 1)); print("same 15 maps in control s0 and s1", c0m == c1m, "| control mean s0 %.3f s1 %.3f" % (c0.mean(), c1.mean()))
def entropy(path):
    log = an.read_log(os.path.join(path, "run.log")); return float(np.mean([v[an.ENTROPY_KEY] for s, v in log.items() if an.ENTROPY_KEY in v and s >= 1]))
e0, e1 = entropy(RUN("control", 0)), entropy(RUN("control", 1))
print("control entropy s0 %.4f s1 %.4f" % (e0, e1))
out = {}
for mode, name in (("ao_int3_pc_emb", "INT3 on embedding"), ("gauss_ao_int3_pc_emb", "Gaussian as INT3 emb"), ("ao_int3_g32", "INT3 on groups")):
    row = {}
    for s in (0, 1):
        if ("final", mode, s) not in R: continue
        maps, v, pm = vec(FIN(mode, s)); ctrl = c0 if s == 0 else c1
        same = maps == (c0m if s == 0 else c1m)
        m, lo, hi = an.cluster_bootstrap_mean(v, BR, BS, CL); d = an.cluster_bootstrap_diff(v, ctrl, BR, BS, CL)
        allst = np.concatenate([np.array(x) for x in pm.values()])
        ent = entropy(RUN(mode, s)); er = (ent - (e0 if s == 0 else e1)) / (e0 if s == 0 else e1)
        cur = an.val_curve(RUN(mode, s))
        print(f"{name} seed {s}: maps same {same}, mean {m:.3f} [{lo:.2f}, {hi:.2f}], diff vs control s{s} {d[0]:+.3f} [{d[1]:+.2f}, {d[2]:+.2f}] verdict {an.verdict(d[0], d[1], d[2], crit)}, highest stage {allst.max():.0f}, entropy {100*er:+.1f}%, curve {[round(float(x),2) for x in cur.values()]}")
        row[s] = {"mean": [m, lo, hi], "diff": list(d), "entropy_rel": er, "curve": {str(k): float(x) for k, x in cur.items()}, "vec": v.tolist()}
    if 0 in row and 1 in row:
        v0, v1 = np.array(row[0]["vec"]), np.array(row[1]["vec"])
        d = an.cluster_bootstrap_diff((v0 + v1) / 2, (c0 + c1) / 2, BR, BS, CL)
        print(f"   pooled over seeds 0 and 1: {d[0]:+.3f} [{d[1]:+.2f}, {d[2]:+.2f}] verdict {an.verdict(d[0], d[1], d[2], crit)}")
        row["pooled"] = list(d)
    out[mode] = row
print("seed 1 baseline curve", {k: round(float(x), 2) for k, x in an.val_curve(RUN("control", 1)).items()})
json.dump(out, open(r"<home>\AppData\Local\Temp\claude\97b8156d897968f5\db372ed9-c325-4c0e-a016-c9077ed372c8\scratchpad\pres\c14_data.json", "w"), indent=1, default=float)
