"""Plots for the presentation, from the real result folders. Writes PNG files into plots/ and the numbers used on the slides into slide_data.json."""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP = Path(r"<home>\Desktop\proposals\experiment_results")
sys.path.insert(0, str(EXP / "grpo_fast"))
import analyze_study as an  # noqa: E402

OUT = Path(__file__).resolve().parent / "plots"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Calibri", "font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 16, "axes.labelsize": 15,
                     "axes.edgecolor": "#8C939C", "axes.labelcolor": "#111111", "xtick.color": "#111111", "ytick.color": "#111111", "figure.dpi": 100, "savefig.dpi": 200})
TEAL, DTEAL, NAVY, GRAY, MID, VIOLET, SAND, RED, LIGHT = "#11C1AC", "#005960", "#151A26", "#494949", "#8C939C", "#614FCE", "#D1A683", "#C8553D", "#E8ECEE"

roots = [str(EXP / f"study_commit{n}") for n in (1, 2, 3, 4, 11)]
runs = an.find_runs(roots)
crit = json.load(open(EXP / "grpo_fast" / "study_criteria.json"))
BR, BS, CL = crit["bootstrap_resamples"], crit["bootstrap_seed"], crit["ci_level"]

LABEL = {"control": "Бейзлайн", "q8": "INT8", "q4": "INT4", "gauss": "Гауссов шум", "ao_int2_g32_attn": "INT2 на внимании", "gauss_ao_int2_g32_attn": "Гауссов шум той же величины", "temp_ao_int2_g32_attn": "Температура"}
COLOR = {"control": GRAY, "q8": "#7FD6CB", "q4": TEAL, "gauss": VIOLET, "ao_int2_g32_attn": DTEAL, "gauss_ao_int2_g32_attn": "#D64F9B", "temp_ao_int2_g32_attn": SAND}      # the Gaussian control of INT2 is pink, the one of INT4 stays violet, so the two differ
S0 = ["control", "q8", "q4", "ao_int2_g32_attn", "gauss_ao_int2_g32_attn", "temp_ao_int2_g32_attn"]    # the seed 0 runs of one comparison (gauss of q4 is shown on its own)


def vec_of(mode, seed):
    pm = an.per_map_stages(runs[("final", mode, seed)])
    maps = sorted(pm)
    return maps, np.array([float(np.mean(pm[m])) for m in maps])


def final_stats(mode, seed):
    maps, v = vec_of(mode, seed)
    m, lo, hi = an.cluster_bootstrap_mean(v, BR, BS, CL)
    return m, lo, hi


def diff_stats(mode, seed, ctrl="control", cseed=None):
    cseed = seed if cseed is None else cseed
    maps, v = vec_of(mode, seed)
    maps_c, c = vec_of(ctrl, cseed)
    assert maps == maps_c
    return an.cluster_bootstrap_diff(v, c, BR, BS, CL)


data = {}
# ------------------------------------------------------------------ numbers
for mode in ("control", "q8", "q4", "gauss", "ao_int2_g32_attn", "gauss_ao_int2_g32_attn", "temp_ao_int2_g32_attn"):
    data[f"final_{mode}_s0"] = final_stats(mode, 0)
    if mode != "control":
        data[f"diff_{mode}_s0"] = diff_stats(mode, 0)
for mode in ("control", "q8", "q4", "gauss"):
    data[f"final_{mode}_s1"] = final_stats(mode, 1)
    if mode != "control":
        data[f"diff_{mode}_s1"] = diff_stats(mode, 1)
# pooled over the seeds 0 and 1 for the four modes that have both (the pooled verdict of analyze_study.py)
for mode in ("q8", "q4", "gauss"):
    m0, v0 = vec_of(mode, 0)
    m1, v1 = vec_of(mode, 1)
    c0 = vec_of("control", 0)[1]
    c1 = vec_of("control", 1)[1]
    data[f"diff_{mode}_pooled"] = an.cluster_bootstrap_diff((v0 + v1) / 2, (c0 + c1) / 2, BR, BS, CL)

curves, ents, ent_mean, steps_ent = {}, {}, {}, {}
for mode in S0 + ["gauss"]:
    d = runs[("run", mode, 0)]
    curves[mode] = an.val_curve(d)
    log = an.read_log(os.path.join(d, "run.log"))
    e = {s: v[an.ENTROPY_KEY] for s, v in log.items() if an.ENTROPY_KEY in v and s >= 1}
    ents[mode] = e
    ent_mean[mode] = float(np.mean(list(e.values())))
for mode in ("control", "q8", "q4", "gauss"):
    d = runs[("run", mode, 1)]
    curves[mode + "_s1"] = an.val_curve(d)
data["entropy_mean_s0"] = ent_mean
data["entropy_rel_s0"] = {m: (ent_mean[m] - ent_mean["control"]) / ent_mean["control"] for m in ent_mean}
data["val_curves"] = {k: {str(u): float(x) for u, x in v.items()} for k, v in curves.items()}
json.dump(data, open(OUT.parent / "slide_data.json", "w"), indent=1, default=float)
print({k: [round(float(x), 3) for x in v] for k, v in data.items() if k.startswith(("final", "diff"))})
print({k: round(v, 3) for k, v in data["entropy_rel_s0"].items()})


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


# ------------------------------------------------------------------ P1 dose response from the noise sweep (no training)
sel = json.load(open(EXP / "lib_sweep" / "selection_20261204" / "selection.json"))
rows = sel["table"]
fig, ax = plt.subplots(figsize=(10.6, 5.0))
cls_color = {"weak": MID, "candidate": TEAL, "strong": RED}
cls_name = {"weak": "энтропия почти не меняется", "candidate": "энтропия значимо выше, качество сохраняется", "strong": "энтропия значимо выше, качество падает"}
for c in ("weak", "candidate", "strong"):
    pts = [(r["logrho_std"], r["ent_rel"] * 100) for r in rows if r["class"] == c]
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=70, color=cls_color[c], label=cls_name[c], edgecolor="white", linewidth=0.8, zorder=3)
ax.set_xscale("log")
ax.axhspan(5, 60, color=TEAL, alpha=0.08, zorder=0)
ax.axhline(0, color=MID, lw=1)
ax.text(0.0065, 24, "зелёная зона, энтропия выросла на 5 процентов и больше,\nшум значимо влияет на ответы", color=DTEAL, fontsize=13, va="center")
ann = {"ao_int2_g32": "INT2, все слои", "ao_int2_g32_emb": "INT2, эмбеддинг", "ao_int3_pc_emb": "INT3, эмбеддинг", "ao_int2_g32_mlp": "INT2, MLP", "ao_int4_g32": "INT4", "ao_int8_pc": "INT8"}
for r in rows:
    if r["case"] in ann:
        dx, dy = {"ao_int3_pc_emb": (-30, 22), "ao_int2_g32_mlp": (8, -22)}.get(r["case"], (6, 6))
        ax.annotate(ann[r["case"]], (r["logrho_std"], r["ent_rel"] * 100), textcoords="offset points", xytext=(dx, dy), fontsize=12, color=NAVY)
ax.set_xlabel("Величина шума, стандартное отклонение log ρ на токенах архива (логарифмическая шкала)")
ax.set_ylabel("Рост энтропии относительно\nполной точности, проценты")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=13)
ax.grid(axis="y", color=LIGHT, lw=1)
save(fig, "p1_dose_response.png")

# ------------------------------------------------------------------ P2 noise by bits
bits_of = lambda n: int(next(t[3:] for t in n.split("_") if t.startswith("int") or t.startswith("fp"))[0]) if False else None  # noqa: E731
import re  # noqa: E402


def bits(n):
    m = re.search(r"int(\d)", n) or re.search(r"fp(\d)", n)
    return int(m.group(1)) if m else None


groups = {}
for r in rows:
    if "_emb" in r["case"] or "_mlp" in r["case"] or "_attn" in r["case"] or "_fp8" in r["case"]:      # the FP8 formats are not INT8, they stay out of this plot (they are in the plot of the action entropy)
        continue
    b = bits(r["case"])
    if b:
        groups.setdefault(b, []).append(r)
order = [8, 6, 5, 4, 3, 2]
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6))
for ax, key, ttl, yl, mult in ((axes[0], "logrho_std", "Величина шума", "Стандартное отклонение log ρ", 1), (axes[1], "argmax_changed", "Смена наиболее вероятного токена", "Доля токенов с другим argmax, проценты", 100)):
    for i, b in enumerate(order):
        ys = [r[key] * mult for r in groups[b]]
        xs = np.random.default_rng(b).normal(i, 0.07, len(ys))
        ax.scatter(xs, ys, s=60, color=TEAL if b >= 4 else RED, edgecolor="white", zorder=3)
        ax.hlines(np.median(ys), i - 0.28, i + 0.28, color=NAVY, lw=2.2, zorder=4)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"INT{b}" if b != 6 or True else "" for b in order])
    ax.set_xlabel("Число бит весов линейных слоёв")
    ax.set_ylabel(yl)
    ax.set_title(ttl, loc="left", color=NAVY)
    ax.grid(axis="y", color=LIGHT)
fig.tight_layout()
save(fig, "p2_noise_by_bits.png")

# ------------------------------------------------------------------ P3 controls of the same strength (quant vs gauss vs temperature), the case INT2 attention
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6))
names = ["ao_int2_g32_attn", "gauss_ao_int2_g32_attn", "temp_ao_int2_g32_attn"]
vals = [data["entropy_rel_s0"][n] * 100 for n in names]
b = axes[0].bar(range(3), vals, color=[COLOR[n] for n in names], width=0.62, zorder=3)
for i, v in enumerate(vals):
    axes[0].text(i, v + 1.5, f"+{v:.0f} %", ha="center", fontsize=15, fontweight="bold", color=NAVY)
axes[0].set_xticks(range(3))
axes[0].set_xticklabels(["Квантизация\nINT2", "Гауссов\nшум", "Температура"], fontsize=13)
axes[0].set_ylabel("Рост энтропии в обучении\nотносительно бейзлайна, проценты")
axes[0].set_title("Как меняется энтропия ответов", loc="left", color=NAVY)
axes[0].set_ylim(0, 70)
axes[0].grid(axis="y", color=LIGHT)
dv = [data[f"diff_{n}_s0"] for n in names]
for i, (m, lo, hi) in enumerate(dv):
    axes[1].errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", color=COLOR[names[i]], ecolor=COLOR[names[i]], capsize=7, ms=12, lw=2.5, zorder=3)
    axes[1].text(i + 0.12, m, f"{m:+.2f}", va="center", fontsize=14, fontweight="bold", color=NAVY)
axes[1].axhline(0, color=GRAY, lw=1.5)
axes[1].set_xticks(range(3))
axes[1].set_xticklabels(["Квантизация\nINT2", "Гауссов\nшум", "Температура"], fontsize=13)
axes[1].set_xlim(-0.5, 2.7)
axes[1].set_ylabel("Разница в этапах с бейзлайном\n(интервал 95 процентов)")
axes[1].set_title("Как меняется достигнутый этап", loc="left", color=NAVY)
axes[1].grid(axis="y", color=LIGHT)
fig.tight_layout()
save(fig, "p3_controls_same_strength.png")

# ------------------------------------------------------------------ P4 final validation, seed 0
fig, ax = plt.subplots(figsize=(10.6, 4.6))
order4 = ["control", "q8", "q4", "gauss_ao_int2_g32_attn", "temp_ao_int2_g32_attn", "ao_int2_g32_attn"]
lab4 = ["Бейзлайн", "INT8", "INT4", "Гауссов шум\nтой же величины", "Температура\nс той же энтропией", "INT2\nна внимании"]
for i, m in enumerate(order4):
    mean, lo, hi = data[f"final_{m}_s0"]
    ax.errorbar(i, mean, yerr=[[mean - lo], [hi - mean]], fmt="o", color=COLOR[m], ecolor=COLOR[m], capsize=7, ms=13, lw=2.5, zorder=3)
    ax.text(i, hi + 0.06, f"{mean:.2f}", ha="center", fontsize=15, fontweight="bold", color=NAVY)
ax.axhline(data["final_control_s0"][0], color=GRAY, ls="--", lw=1.4, zorder=1)
# the start level is the mean of the first validation (update 0, 45 games) of the seven seed 0 runs, they all start from the same weights
start_vals = []
for _m in ("control", "q8", "q4", "gauss", "ao_int2_g32_attn", "gauss_ao_int2_g32_attn", "temp_ao_int2_g32_attn"):
    _c = an.val_curve(runs[("run", _m, 0)])
    start_vals.append(_c[0])
START = float(np.mean(start_vals))
print("start level", round(START, 4), "over", len(start_vals), "runs", [round(v, 3) for v in start_vals])
ax.axhline(START, color=MID, ls=":", lw=1.4, zorder=1)
ax.text(2.5, START - 0.03, f"стартовая модель {START:.2f}".replace(".", ",") + "\n(среднее по 7 запускам)", ha="center", va="top", fontsize=12, color=MID)
ax.text(3.5, data["final_control_s0"][0] + 0.02, "бейзлайн 3,16", ha="center", va="bottom", fontsize=12, color=GRAY)
ax.set_xticks(range(len(order4)))
ax.set_xticklabels(lab4, fontsize=12)
ax.set_ylabel("Средний достигнутый этап\n(135 траекторий, 15 карт, интервал 95 процентов)")
ax.set_ylim(2.2, 4.0)
ax.grid(axis="y", color=LIGHT)
save(fig, "p4_final_seed0.png")

# ------------------------------------------------------------------ P5 validation curves, seed 0
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), sharey=True)
for ax, modes, ttl in ((axes[0], ["control", "q8", "q4"], "INT8 и INT4 против бейзлайна"), (axes[1], ["control", "ao_int2_g32_attn", "gauss_ao_int2_g32_attn", "temp_ao_int2_g32_attn"], "INT2 на внимании и шумы сравнения")):
    for m in modes:
        c = curves[m]
        xs = sorted(c)
        ax.plot(xs, [c[x] for x in xs], marker="o", lw=3.4 if m in ("control", "ao_int2_g32_attn") else 2.2, color=COLOR[m], label=LABEL[m], ms=7)
    ax.set_xlabel("Номер обновления GRPO")
    ax.set_title(ttl, loc="left", color=NAVY, fontsize=15)
    ax.grid(color=LIGHT)
    ax.legend(frameon=False, fontsize=12, loc="lower right", ncol=2)
    ax.set_ylim(2.2, 3.7)
axes[0].set_ylabel("Достигнутый этап, проверка на 45 траекториях\n(максимум в проверке равен 9)")
fig.tight_layout()
save(fig, "p5_val_curves.png")

# ------------------------------------------------------------------ P6 entropy over the updates, seed 0 (exploration)
fig, ax = plt.subplots(figsize=(10.6, 4.6))
for m in ["control", "q8", "q4", "gauss_ao_int2_g32_attn", "temp_ao_int2_g32_attn", "ao_int2_g32_attn"]:
    e = ents[m]
    xs = sorted(e)
    ys = np.array([e[x] for x in xs])
    k = 3
    sm = np.convolve(np.pad(ys, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    ax.plot(xs, sm, lw=3.6 if m in ("control", "ao_int2_g32_attn") else 2.2, color=COLOR[m], label=LABEL[m])
ax.set_xlabel("Номер обновления GRPO")
ax.set_ylabel("Энтропия ответов в обучении\n(среднее по трём соседним обновлениям)")
ax.legend(frameon=False, fontsize=12, ncol=3, loc="upper left")
ax.grid(color=LIGHT)
ax.set_ylim(0.6, 2.0)
ax.set_xticks([1, 5, 10, 15, 20])
save(fig, "p6_entropy_curves.png")

# ------------------------------------------------------------------ P7 entropy against gain (the plot of the task 6)
fig, ax = plt.subplots(figsize=(10.6, 5.0))
ax.axhspan(0, 1.5, xmin=0, xmax=1, color=TEAL, alpha=0.07, zorder=0)
ax.axvline(0, color=MID, lw=1)
ax.axhline(0, color=GRAY, lw=1.5)
pts = [("q8", "INT8"), ("q4", "INT4"), ("gauss_ao_int2_g32_attn", "Гауссов шум той же\nвеличины, что INT2"), ("temp_ao_int2_g32_attn", "Температура"), ("ao_int2_g32_attn", "INT2 на внимании")]
for m, lab in pts:
    x = data["entropy_rel_s0"][m] * 100
    dm, lo, hi = data[f"diff_{m}_s0"]
    ax.errorbar(x, dm, yerr=[[dm - lo], [hi - dm]], fmt="o", color=COLOR[m], ecolor=COLOR[m], capsize=6, ms=13, lw=2.4, zorder=3)
    off = {"q8": (2, -40), "q4": (12, 20), "gauss_ao_int2_g32_attn": (16, 30), "temp_ao_int2_g32_attn": (-20, -58), "ao_int2_g32_attn": (-140, -6)}[m]
    ax.annotate(lab, (x, dm), textcoords="offset points", xytext=off, fontsize=13, color=NAVY)
ax.text(62, 1.2, "энтропия выше и этапов больше, чем у бейзлайна\n(таких точек пока нет)", ha="right", va="top", color=DTEAL, fontsize=13, style="italic")
ax.set_xlim(-12, 64)
ax.set_ylim(-0.75, 1.3)
ax.set_xlabel("Рост энтропии в обучении относительно бейзлайна, проценты")
ax.set_ylabel("Изменение достигнутого этапа относительно бейзлайна\n(интервал 95 процентов по 15 картам)")
ax.grid(color=LIGHT)
save(fig, "p7_entropy_vs_gain.png")

# ------------------------------------------------------------------ P8 seed 0 and seed 1, the case that supports the hypothesis
fig, ax = plt.subplots(figsize=(10.6, 4.8))
modes = ["control", "q8", "q4", "gauss"]
width = 0.36
for j, (seed, alpha, lbl) in enumerate(((0, 1.0, "сид 0"), (1, 1.0, "сид 1"))):
    for i, m in enumerate(modes):
        mean, lo, hi = data[f"final_{m}_s{seed}"]
        x = i + (j - 0.5) * width
        ax.bar(x, mean, width * 0.92, color=COLOR[m] if seed == 0 else "white", edgecolor=COLOR[m], linewidth=2.5, hatch=None if seed == 0 else "//", zorder=3, label=lbl if i == 0 else None)
        ax.errorbar(x, mean, yerr=[[mean - lo], [hi - mean]], color=NAVY, capsize=5, lw=1.8, zorder=4)
        ax.text(x, hi + 0.08, f"{mean:.2f}", ha="center", fontsize=13, fontweight="bold", color=NAVY)
ax.set_xticks(range(len(modes)))
ax.set_xticklabels(["Бейзлайн", "INT8", "INT4", "Гауссов\nшум"], fontsize=14)
ax.set_ylabel("Средний достигнутый этап\n(135 траекторий, интервал 95 процентов)")
ax.legend(frameon=False, loc="upper left", fontsize=13, ncol=2, bbox_to_anchor=(0.0, 1.08))
ax.set_ylim(0, 4.7)
ax.set_xlim(-0.6, 4.8)
ax.grid(axis="y", color=LIGHT)
mm, lo, hi = data["diff_gauss_pooled"]
ax.text(4.15, 2.0, f"по двум сидам вместе\nГауссов шум выше бейзлайна\nна {mm:+.2f} этапа\n[{lo:+.2f}, {hi:+.2f}]", ha="center", fontsize=13, color=VIOLET, fontweight="bold", va="center")
save(fig, "p8_seeds_gauss.png")
print("plots done", sorted(os.listdir(OUT)))
