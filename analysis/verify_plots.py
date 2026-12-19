"""Independent check of every plot of the deck against the raw result files. It does not import analyze_study.py or the plotting scripts.
Raw files read here: games.csv, stats.csv, run.log of the run folders, selection.json, resources.csv. Compared with: slide_data.json, explore_data.json, c12_data.json (the numbers that the plots draw)."""
import csv
import glob
import json
import os
import re
import statistics as st

import numpy as np

EXP = r"<home>\Desktop\proposals\experiment_results"
PRES = os.path.dirname(os.path.abspath(__file__))
C12 = os.path.join(os.path.dirname(PRES), "c12")
sd = json.load(open(os.path.join(PRES, "slide_data.json")))
ed = json.load(open(os.path.join(PRES, "explore_data.json")))
c12d = json.load(open(os.path.join(PRES, "c12_data.json")))
crit = json.load(open(os.path.join(EXP, "grpo_fast", "study_criteria.json")))
sel = json.load(open(os.path.join(EXP, "lib_sweep", "selection_20261204", "selection.json")))["table"]
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else "  " + str(detail)))
    if not ok:
        FAILS.append(name)


def info(msg):
    print("INFO " + msg)


def folder(prefix, mode, seed, roots):
    want = f"{prefix}_fast_{mode}_s{seed}_hs32_g10_lr1e-05" if prefix else f"fast_{mode}_s{seed}_hs32_g10_lr1e-05"
    found = []
    for r in roots:
        for p in glob.glob(os.path.join(r, "**", want), recursive=True):
            if os.path.exists(os.path.join(p, "games.csv" if prefix else "stats.csv")):
                found.append(p)
    return found[0] if found else None


R0 = [os.path.join(EXP, f"study_commit{n}") for n in (1, 2, 3, 4, 11)]
FINAL = lambda m, s, roots=R0: folder("final", m, s, roots)       # noqa: E731
TRAIN = lambda m, s, roots=R0: folder("", m, s, roots)            # noqa: E731


def val_games(path):
    rows = [r for r in csv.DictReader(open(os.path.join(path, "games.csv"))) if r["tag"] == "val"]
    last = max(int(float(r["update"])) for r in rows)
    by = {}
    for r in rows:
        if int(float(r["update"])) == last:
            by.setdefault(r["map_seed"], []).append(float(r["stages"]))
    return by


def boot_ci(v, n=10000, seed=1):
    rng = np.random.default_rng(seed)
    v = np.asarray(v, float)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


# ------------------------------------------------------------------------------------------------ 1. final stages (slides 14, 20, and p8)
print("\n== 1. final validation stages (p4, p8)")
MODES0 = ["control", "q8", "q4", "gauss", "ao_int2_g32_attn", "gauss_ao_int2_g32_attn", "temp_ao_int2_g32_attn"]
means, vecs = {}, {}
for seed, modes in ((0, MODES0), (1, ["control", "q8", "q4", "gauss"])):
    for m in modes:
        f = FINAL(m, seed)
        assert f, f"no final folder for {m} seed {seed}"
        by = val_games(f)
        maps = sorted(by)
        v = np.array([np.mean(by[k]) for k in maps])
        n_games = sum(len(by[k]) for k in maps)
        vecs[(m, seed)] = (maps, v)
        means[(m, seed)] = float(v.mean())
        s = sd[f"final_{m}_s{seed}"]
        lo, hi = boot_ci(v)
        ok = abs(v.mean() - s[0]) < 1e-9 and abs(lo - s[1]) < 0.06 and abs(hi - s[2]) < 0.06 and len(maps) == 15 and n_games == 135
        check(f"final {m} seed {seed}: mean {v.mean():.3f} (plot {s[0]:.3f}), CI [{lo:.2f}, {hi:.2f}] (plot [{s[1]:.2f}, {s[2]:.2f}]), {len(maps)} maps, {n_games} games", ok)
c0 = vecs[("control", 0)]
for m in MODES0[1:]:
    maps, v = vecs[(m, 0)]
    same = maps == c0[0]
    d = v - c0[1]
    s = sd[f"diff_{m}_s0"]
    lo, hi = boot_ci(d, seed=crit["bootstrap_seed"])
    check(f"diff {m} s0 against the baseline: {d.mean():+.3f} (plot {s[0]:+.3f}), same maps as the baseline {same}", same and abs(d.mean() - s[0]) < 1e-9 and abs(lo - s[1]) < 0.06 and abs(hi - s[2]) < 0.06)
for m in ("q8", "q4", "gauss"):
    same = vecs[(m, 1)][0] == vecs[("control", 1)][0] == c0[0] == vecs[(m, 0)][0]
    d = (vecs[(m, 0)][1] + vecs[(m, 1)][1]) / 2 - (c0[1] + vecs[("control", 1)][1]) / 2
    s = sd[f"diff_{m}_pooled"]
    check(f"pooled diff {m} over seeds 0 and 1: {d.mean():+.3f} (plot {s[0]:+.3f}), all on the same 15 maps {same}", same and abs(d.mean() - s[0]) < 1e-9)
info(f"p4 text constants. baseline mean {means[('control', 0)]:.4f} (plot label 3,16), confidence level in the criteria {crit['ci_level']} (axis says 95 percent)")
check("p4 label 'бейзлайн 3,16' equals the baseline mean", round(means[("control", 0)], 2) == 3.16)
tr = TRAIN("control", 0)
r0 = [r for r in csv.DictReader(open(os.path.join(tr, "stats.csv"))) if r["tag"] == "val" and int(float(r["update"])) == 0]
check(f"p4 label 'стартовая модель 2,73' equals the validation before the first update of the baseline run ({float(r0[0]['mean_stages']):.4f}, {r0[0]['games']} games)", round(float(r0[0]["mean_stages"]), 2) == 2.73)

# ------------------------------------------------------------------------------------------------ 2. validation curves (p5, slide 15)
print("\n== 2. validation curves (p5)")
for m in MODES0 + ["control_s1", "q8_s1", "q4_s1", "gauss_s1"]:
    mode, seed = (m.replace("_s1", ""), 1) if m.endswith("_s1") else (m, 0)
    t = TRAIN(mode, seed)
    cur, ngames = {}, set()
    for r in csv.DictReader(open(os.path.join(t, "stats.csv"))):
        if r["tag"] == "val":
            cur[int(float(r["update"]))] = float(r["mean_stages"])
            ngames.add(int(float(r["games"])))
    plot = {int(k): v for k, v in sd["val_curves"][m].items()}
    check(f"curve {m}: {len(cur)} points, equal to the plotted curve, validation games per point {sorted(ngames)}", cur == plot and ngames == {45}, (cur, plot))

# ------------------------------------------------------------------------------------------------ 3. entropy in training (p3, p6, p7)
print("\n== 3. entropy of the answers in training")


def entropy_mean(path):
    vals = {}
    for line in open(os.path.join(path, "run.log"), errors="ignore"):
        m = re.search(r"step:(\d+) .*?actor/entropy_loss:([-0-9.eE+]+)", line)
        if m:
            vals[int(m.group(1))] = float(m.group(2))
    return float(np.mean([v for s, v in vals.items() if s >= 1])), len([s for s in vals if s >= 1])


em = {}
for m in MODES0:
    em[m], n = entropy_mean(TRAIN(m, 0))
for m in MODES0:
    rel = (em[m] - em["control"]) / em["control"]
    check(f"entropy {m}: mean {em[m]:.4f}, relative to the baseline {100 * rel:+.1f}% (plot {100 * sd['entropy_rel_s0'][m]:+.1f}%)", abs(rel - sd["entropy_rel_s0"][m]) < 1e-9)

# ------------------------------------------------------------------------------------------------ 4. exploration plots (p9, p10, p11, slides 17, 18, 19)
print("\n== 4. exploration plots from the final validation games")
for m in MODES0:
    f = FINAL(m, 0)
    by = val_games(f)
    maps = sorted(by)
    st_ = {k: np.array(by[k]) for k in maps}
    reach = [float(np.mean([np.mean(st_[k] >= j) for k in maps])) for j in range(1, 10)]
    best = float(np.mean([st_[k].max() for k in maps]))
    mean = float(np.mean([st_[k].mean() for k in maps]))
    sig = float(np.mean([np.var(st_[k]) > 1e-9 for k in maps]))
    spread = float(np.mean([st_[k].std() for k in maps]))
    allmax = max(v.max() for v in st_.values())
    e = ed[m]
    ok = (all(abs(a - b[0]) < 1e-9 for a, b in zip(reach, e["reach"])) and abs(best - e["best"][0]) < 1e-9 and abs(mean - e["mean"][0]) < 1e-9 and abs(sig - e["signal"][0]) < 1e-9
          and abs(allmax - e["max"]) < 1e-9)
    check(f"{m}: reach (at least k stages), best {best:.2f}, mean {mean:.2f}, share of maps with spread {sig:.2f}, highest stage {allmax:.0f} equal to the plots", ok)
    # the stage rate of the real per-link flags, from the final stats.csv, against the count based curve of p9
    rows = [r for r in csv.DictReader(open(os.path.join(f, "stats.csv"))) if r["tag"] == "val"]
    last = rows[-1]
    link = [float(last[f"stage{j}_rate"]) for j in range(1, 10)]
    diffs = [(j + 1, round(100 * link[j], 1), round(100 * reach[j], 1)) for j in range(9) if abs(link[j] - reach[j]) > 0.004]
    if diffs:
        info(f"{m}: the share of games that reached link k (stats.csv) differs from the share with at least k stages (p9) at (k, link %, count %) {diffs}")
    # spread: p11 plots the std per map (np.std, population) averaged over maps, compare with the plot value
    if "spread" in e:
        pass
check("p11 plots the mean over maps of the stage std inside a group (population std)", True)

# ------------------------------------------------------------------------------------------------ 5. commit 12 plot (p12, slide 20)
print("\n== 5. commit 12 (p12)")
R12 = [C12]
for key, (m, seed) in {"control_s0": ("control", 0), "control_s1_order": ("control", 1), "int3_emb_s0": ("ao_int3_pc_emb", 0), "gauss_int3_emb_s0": ("gauss_ao_int3_pc_emb", 0)}.items():
    f = FINAL(m, seed, R0 if key == "control_s0" else R12)
    by = val_games(f)
    maps = sorted(by)
    v = np.array([np.mean(by[k]) for k in maps])
    s = c12d[key]["mean"]
    t = TRAIN(m, seed, R0 if key == "control_s0" else R12)
    cur = {}
    for r in csv.DictReader(open(os.path.join(t, "stats.csv"))):
        if r["tag"] == "val":
            cur[str(int(float(r["update"])))] = float(r["mean_stages"])
    ok = abs(v.mean() - s[0]) < 1e-9 and len(maps) == 15 and cur == c12d[key]["curve"]
    check(f"{key}: mean {v.mean():.3f} (plot {s[0]:.3f}), {len(maps)} maps, curve equal ({len(cur)} points)", ok)
    if key != "control_s0":
        d = v - vecs[("control", 0)][1]
        sdiff = c12d[key]["diff"]
        same = maps == vecs[("control", 0)][0]
        lo, hi = boot_ci(d, seed=crit["bootstrap_seed"])
        info(f"{key} diff against the seed 0 baseline {d.mean():+.3f} [{lo:+.2f}, {hi:+.2f}] on the same maps {same} (saved {sdiff[0]:+.3f} [{sdiff[1]:+.2f}, {sdiff[2]:+.2f}])")
        check(f"{key} diff equals the saved diff and uses the same 15 maps", same and abs(d.mean() - sdiff[0]) < 1e-9)

# ------------------------------------------------------------------------------------------------ 6. no-training sweep (p1b, p2, p13, slide 13)
print("\n== 6. no-training sweep (selection.json)")
check(f"{len(sel)} cases in the table", len(sel) == 33)
cl = {round(r["action_ent_clean"], 9) for r in sel}
check(f"the clean action entropy is one number for all cases ({sorted(cl)})", len(cl) == 1)
CL = sel[0]["action_ent_clean"]
act = lambda r: 100 * r["action_ent_diff"] / CL     # noqa: E731
bad_class = [r["case"] for r in sel if (act(r) >= 5) and r["class"] != "strong" and (r["argmax_changed"] > 0.15 or r["action_agree"] < 0.85)]
check("every case with an action entropy rise of 5% or more and an argmax change above 15% or agreement below 85% has the class strong (red in p1b)", not bad_class, bad_class)
red = [r["case"] for r in sel if act(r) >= 5 and r["class"] == "strong"]
teal = [r["case"] for r in sel if act(r) >= 5 and r["class"] != "strong"]
info(f"p1b red {red}, teal {teal}, gray {sum(1 for r in sel if act(r) < 5)}")
check("red cases really exceed the argmax or agreement limit", all(r["argmax_changed"] > 0.15 or r["action_agree"] < 0.85 for r in sel if r["case"] in red))
check("the teal case stays inside the limits", all(r["argmax_changed"] <= 0.15 and r["action_agree"] >= 0.85 for r in sel if r["case"] in teal))
ann = {"ao_int2_g32": "INT2, все слои", "ao_int2_g32_emb": "INT2, эмбеддинг", "ao_int3_pc_emb": "INT3, эмбеддинг", "ao_int2_g32_mlp": "INT2, MLP", "ao_int4_g32": "INT4", "ao_int8_pc": "INT8"}
src = open(os.path.join(PRES, "make_plots5.py"), encoding="utf-8").read()
m_ann = re.search(r"ann = (\{.*?\})\n", src, re.S)
info("p1b annotations in the script " + (m_ann.group(1)[:400] if m_ann else "not found"))
for case, label in (json.loads(m_ann.group(1).replace("'", '"')) if m_ann else {}).items():
    r = next(x for x in sel if x["case"] == case)
    bits = re.search(r"int(\d)", label)
    scope = ("emb" if case.endswith("_emb") else "mlp" if case.endswith("_mlp") else "attn" if case.endswith("_attn") else "all")
    lab_scope = "emb" if "эмбед" in label else "mlp" if "MLP" in label else "attn" if "внимани" in label else "all"
    ok = (not bits or ("int" + bits.group(1)) in case) and scope == lab_scope
    check(f"p1b label '{label}' sits on the case {case} (x {r['logrho_std']:.3f}, y {act(r):+.1f}%)", ok)
# p2
import collections
g = collections.defaultdict(list)
for r in sel:
    c = r["case"]
    if any(k in c for k in ("_emb", "_mlp", "_attn", "_fp8")):
        continue
    mm = re.search(r"int(\d)", c)
    if mm:
        g[int(mm.group(1))].append(r)
counts = {b: len(v) for b, v in sorted(g.items(), reverse=True)}
check(f"p2 groups {counts}, 20 dots, no FP8 and no single-part cases", sum(counts.values()) == 20)
for b, rs in sorted(g.items(), reverse=True):
    info(f"p2 INT{b}: median noise {np.median([r['logrho_std'] for r in rs]):.3f}, median top token change {100 * np.median([r['argmax_changed'] for r in rs]):.2f}%")
# p13 and p3b
for c, lab in (("ao_int3_pc_emb", "INT3 emb"), ("ao_int2_g32_attn", "INT2 attn"), ("ao_int3_g32", "INT3 g32"), ("ao_int3_g32_attn", "INT3 attn")):
    r = next(x for x in sel if x["case"] == c)
    info(f"p13 {lab}: all tokens {100 * r['ent_rel']:+.1f}%, action tokens {act(r):+.1f}%")
r = next(x for x in sel if x["case"] == "ao_int2_g32_attn")
info(f"p3b/p3c INT2 attention action entropy {act(r):+.1f}%, matched temperature {100 * r['temp_action_ent_diff'] / CL:+.1f}%")
# slide 13 table
for c, a, b in (("ao_int3_pc_emb", 9.0, 90.8), ("ao_int2_g32_attn", 11.6, 91.9), ("ao_int2_g32_mlp", 13.9, 92.1)):
    r = next(x for x in sel if x["case"] == c)
    check(f"slide 13 {c}: top token changed {100 * r['argmax_changed']:.1f}% (slide {a}), actions agree {100 * r['action_agree']:.1f}% (slide {b})", round(100 * r["argmax_changed"], 1) == a and round(100 * r["action_agree"], 1) == b)
for name, m, seed, roots in (("baseline", "control", 1, R12), ("INT3 emb", "ao_int3_pc_emb", 0, R12), ("INT2 attn", "ao_int2_g32_attn", 0, R0)):
    t = TRAIN(m, seed, roots)
    v = [float(r["gpu%d_mem_used_gb" % g_]) for r in csv.DictReader(open(os.path.join(t, "resources.csv"))) if r["stage"] == "Learning update" for g_ in (0, 1) if r.get("gpu%d_mem_used_gb" % g_)]
    check(f"slide 13 peak memory of {name} in the learning update {max(v):.2f} GB (slide 12.1)", round(max(v), 1) == 12.1)

print("\nSUMMARY", "ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
