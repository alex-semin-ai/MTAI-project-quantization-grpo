"""Exploration measures on the final validation games of the seed 0 runs. Writes p9 to p11 into plots/ and numbers into explore_data.json."""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.argv = [sys.argv[0]]
exec(open(HERE / "make_plots.py", encoding="utf-8").read().split("# ------------------------------------------------------------------ numbers")[0])

def save(fig, name):
    fig.savefig(OUT / name, facecolor="white", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


MODES = ["control", "q8", "q4", "gauss", "ao_int2_g32_attn", "gauss_ao_int2_g32_attn", "temp_ao_int2_g32_attn"]


def games(mode):
    rows = [r for r in an.read_csv(os.path.join(runs[("final", mode, 0)], "games.csv")) if r.get("tag") == "val"]
    last = max(int(float(r["update"])) for r in rows)
    rows = [r for r in rows if int(float(r["update"])) == last]
    by = {}
    for r in rows:
        by.setdefault(r["map_seed"], []).append((float(r["stages"]), float(r["team_return"])))
    return by


rng = np.random.default_rng(BS)


def boot(vals, fn=np.mean):
    vals = np.asarray(vals, float)
    n = len(vals)
    bs = [fn(vals[rng.integers(0, n, n)]) for _ in range(BR)]
    return float(np.mean(vals)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


res = {}
for mode in MODES:
    g = games(mode)
    maps = sorted(g)
    st = {m: np.array([x[0] for x in g[m]]) for m in maps}
    rt = {m: np.array([x[1] for x in g[m]]) for m in maps}
    reach = []
    for k in range(1, 10):
        per_map = [float(np.mean(st[m] >= k)) for m in maps]
        reach.append(boot(per_map))
    best = boot([st[m].max() for m in maps])
    mean = boot([st[m].mean() for m in maps])
    gap = boot([st[m].max() - st[m].mean() for m in maps])
    sig = boot([float(np.var(st[m]) > 1e-9) for m in maps])
    link_rows = [r for r in an.read_csv(os.path.join(runs[("final", mode, 0)], "stats.csv")) if r.get("tag") == "val"]
    link = [float(link_rows[-1][f"stage{k}_rate"]) for k in range(1, 10)]      # share of the 135 games that completed the link k (the real chain flags of stats.csv)
    res[mode] = {"link": link, "reach": reach, "best": best, "mean": mean, "gap": gap, "signal": sig, "max": float(max(st[m].max() for m in maps)), "n_maps": len(maps), "n_games": [len(g[m]) for m in maps][:1]}
    print(mode, "maps", len(maps), "reach>=6..9", [round(r[0], 3) for r in reach[5:]], "best", round(best[0], 2), "mean", round(mean[0], 2), "signal", round(sig[0], 2))
json.dump(res, open(HERE / "explore_data.json", "w"), indent=1)

lab = dict(LABEL)
lab["gauss"] = "Гауссов шум как INT4"
lab["gauss_ao_int2_g32_attn"] = "Гауссов шум как INT2"
# ---------------- p9, stage reach rates
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
for mode in MODES:
    r = res[mode]["link"]
    xs = np.arange(1, 10)
    a1.plot(xs, [100 * v for v in r], marker="o", ms=4, lw=2, color=COLOR[mode], label=lab[mode])
    a2.plot(xs[3:8], [100 * v for v in r[3:8]], marker="o", ms=5, lw=2, color=COLOR[mode], label=lab[mode])
a1.set_xlabel("Звено цепочки (этап)")
a1.set_ylabel("Доля траекторий, дошедших до звена, %")
a1.set_xticks(range(1, 10))
a1.set_ylim(0, 102)
a2.set_xlabel("Более глубокие звенья цепочки (этап)")
a2.set_ylabel("Доля траекторий, дошедших до звена, %")
a2.set_xticks(range(4, 9))
a2.set_ylim(bottom=0)
a1.legend(frameon=False, fontsize=12, loc="upper right")
save(fig, "p9_stage_reach.png")

# ---------------- p10, best stage in a group versus mean stage
fig, ax = plt.subplots(figsize=(13.5, 4.6))
x = np.arange(len(MODES))
wd = 0.38
for i, mode in enumerate(MODES):
    b, m = res[mode]["best"], res[mode]["mean"]
    ax.bar(i - wd / 2, m[0], wd, color=COLOR[mode], alpha=0.55, yerr=[[m[0] - m[1]], [m[2] - m[0]]], capsize=3, ecolor="#444444")
    ax.bar(i + wd / 2, b[0], wd, color=COLOR[mode], yerr=[[b[0] - b[1]], [b[2] - b[0]]], capsize=3, ecolor="#444444")
    ax.scatter([i + wd / 2], [res[mode]["max"]], marker="D", s=70, color="white", edgecolor="#151A26", linewidth=1.8, zorder=5)      # the highest stage reached by any game of the mode
ax.set_xticks(x)
ax.set_xticklabels([lab[m].replace(" той же силы", "").replace(" ", "\n", 1) for m in MODES], fontsize=12)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend(handles=[Patch(color="#999999", label="Среднее по группе (светлый столбец)"), Patch(color="#494949", label="Лучшее в группе (тёмный столбец)"),
                   Line2D([], [], marker="D", ls="", markersize=8, markerfacecolor="white", markeredgecolor="#151A26", markeredgewidth=1.8, label="Наивысший этап среди всех игр (ромб)")], frameon=False, fontsize=12, loc="upper right", ncol=3, bbox_to_anchor=(1, 1.13))
ax.set_ylim(0, 6.4)
ax.set_yticks(range(0, 7))
ax.set_xlabel("Режим сэмплера")
ax.set_ylabel("Этап в группе одной карты (среднее по картам)")
save(fig, "p10_best_in_group.png")

# ---------------- p11, learning signal inside groups
for mode in MODES:
    g = games(mode)
    res[mode]["spread"] = boot([float(np.std([x[0] for x in g[m]])) for m in sorted(g)])
json.dump(res, open(HERE / "explore_data.json", "w"), indent=1)
fig, ax = plt.subplots(figsize=(13.5, 4.4))
for i, mode in enumerate(MODES):
    v = res[mode]["spread"]
    ax.bar(i, v[0], 0.6, color=COLOR[mode], yerr=[[v[0] - v[1]], [v[2] - v[0]]], capsize=4, ecolor="#444444")
    ax.text(i, v[0] / 2, f"{v[0]:.2f}", ha="center", va="center", color="white", fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels([lab[m].replace(" той же силы", "").replace(" ", chr(10), 1) for m in MODES], fontsize=12)
ax.set_xlabel("Режим сэмплера")
ax.set_ylabel("Разброс этапа внутри группы (станд. отклонение)")
ax.text(0.99, 0.95, "Карт, где в группе есть различие этапов (есть сигнал для GRPO), 100 % у всех режимов", transform=ax.transAxes, ha="right", va="top", fontsize=13, color="#333333")
ax.set_ylim(0, 1.9)
save(fig, "p11_signal_groups.png")
print("done")
