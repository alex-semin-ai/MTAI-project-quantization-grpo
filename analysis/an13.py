"""Commit 13 analysis (new, copy of the logic of an12.py): INT3 on groups, its Gaussian noise and the temperature control of INT3 on the embedding, against the seed 0 baseline."""
import json
import os
import sys

import numpy as np

EXP = r"<home>\Desktop\proposals\experiment_results"
sys.path.insert(0, EXP + r"\grpo_fast")
import analyze_study as an

crit = json.load(open(EXP + r"\grpo_fast\study_criteria.json"))
BR, BS, CL = crit["bootstrap_resamples"], crit["bootstrap_seed"], crit["ci_level"]
r0 = an.find_runs([EXP + r"\study_commit1", EXP + r"\study_commit2", EXP + r"\study_commit11"])
r13 = an.find_runs([EXP + r"\study_commit13"])
r12 = an.find_runs([r"<home>\AppData\Local\Temp\claude\97b8156d897968f5\db372ed9-c325-4c0e-a016-c9077ed372c8\scratchpad\c12"])
print(sorted(r13))


def vec(folder):
    pm = an.per_map_stages(folder)
    maps = sorted(pm)
    return maps, np.array([float(np.mean(pm[m])) for m in maps]), pm


cmaps, ctrl, cpm = vec(r0[("final", "control", 0)])
out = {}
RUNS = [("int3_g32", ("ao_int3_g32", 0)), ("gauss_int3_g32", ("gauss_ao_int3_g32", 0)), ("temp_int3_emb", ("temp_ao_int3_pc_emb", 0))]
for name, (mode, seed) in RUNS:
    maps, v, pm = vec(r13[("final", mode, seed)])
    same = maps == cmaps
    n_games = sorted({len(x) for x in pm.values()})
    m, lo, hi = an.cluster_bootstrap_mean(v, BR, BS, CL)
    d = an.cluster_bootstrap_diff(v, ctrl, BR, BS, CL) if same else None
    allst = np.concatenate([np.array(x) for x in pm.values()])
    print(f"{name}: maps {len(maps)} same as baseline {same}, games per map {n_games}, mean {m:.3f} [{lo:.3f}, {hi:.3f}], diff vs baseline {None if d is None else tuple(round(float(x), 3) for x in d)}, "
          f"highest stage {allst.max():.0f}, share with stage>=5 {np.mean(allst >= 5):.3f}, >=6 {np.mean(allst >= 6):.3f}")
    verdict = an.verdict(d[0], d[1], d[2], crit) if d else None
    out[name] = {"mean": [m, lo, hi], "diff": None if d is None else [float(x) for x in d], "same_maps": same, "verdict": verdict}
    print("   verdict by the fixed criteria", verdict)
print("baseline mean %.3f" % ctrl.mean())
ctrl_run = r0[("run", "control", 0)]
elog = an.read_log(os.path.join(ctrl_run, "run.log"))
ctrl_e = float(np.mean([v[an.ENTROPY_KEY] for s, v in elog.items() if an.ENTROPY_KEY in v and s >= 1]))
print("baseline entropy mean %.4f" % ctrl_e)
for name, (mode, seed) in RUNS:
    d = r13[("run", mode, seed)]
    log = an.read_log(os.path.join(d, "run.log"))
    e = [v[an.ENTROPY_KEY] for s, v in log.items() if an.ENTROPY_KEY in v and s >= 1]
    cur = an.val_curve(d)
    kl = [v[an.KL_KEY] for s, v in log.items() if an.KL_KEY in v and s >= 1]
    clip = [v[an.CLIP_KEY] for s, v in log.items() if an.CLIP_KEY in v and s >= 1]
    print(name, "updates logged", len(e), "entropy mean %.4f (%+.1f%% vs baseline)" % (np.mean(e), 100 * (np.mean(e) - ctrl_e) / ctrl_e), "kl mean %.4f" % np.mean(kl), "clipfrac %.4f" % np.mean(clip))
    print("   val curve", {u: round(float(x), 2) for u, x in cur.items()})
    out[name]["entropy"] = float(np.mean(e))
    out[name]["entropy_rel"] = float((np.mean(e) - ctrl_e) / ctrl_e)
    out[name]["curve"] = {str(u): float(x) for u, x in cur.items()}
    logr = [json.loads(l) for l in open(os.path.join(d, "qsampler.jsonl")) if l.strip()]
    keys = sorted({k for r in logr for k in r})
    print("   qsampler.jsonl records", len(logr), "keys", keys[:14])
cc = an.val_curve(ctrl_run)
print("baseline val curve", {u: round(float(x), 2) for u, x in cc.items()})
json.dump(out, open(r"<home>\AppData\Local\Temp\claude\97b8156d897968f5\db372ed9-c325-4c0e-a016-c9077ed372c8\scratchpad\pres\c13_data.json", "w"), indent=1)
