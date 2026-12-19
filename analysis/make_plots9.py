"""New. Plots for the merged slides. p17_chain_combined.png has the four panels of the old slides 16 and 17, p18_best_signal_combined.png has the two plots of the old slides 18 and 19. Data from explore_data.json, no numbers recomputed."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "Calibri", "font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 12, "axes.edgecolor": "#8C939C", "savefig.dpi": 220})
ed = json.load(open(HERE / "explore_data.json"))
MODES = ["control", "q8", "q4", "gauss", "ao_int2_g32_attn", "gauss_ao_int2_g32_attn", "temp_ao_int2_g32_attn"]
NAMES = ["Бейзлайн", "INT8", "INT4", "Гауссов шум\nкак INT4", "INT2\nна внимании", "Гауссов шум\nкак INT2", "Температура"]
LAB = ["Бейзлайн", "INT8", "INT4", "Гауссов шум как INT4", "INT2 на внимании", "Гауссов шум как INT2", "Температура"]
COLOR = {"control": "#494949", "q8": "#7FD6CB", "q4": "#11C1AC", "gauss": "#614FCE", "ao_int2_g32_attn": "#005960", "gauss_ao_int2_g32_attn": "#D64F9B", "temp_ao_int2_g32_attn": "#D1A683"}
sr = np.array([[100 * v for v in ed[m]["link"]] for m in MODES])
score = np.exp(np.mean(np.log(1 + sr), axis=1)) - 1

# ---- figure A, four panels
fig = plt.figure(figsize=(11.8, 4.0))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[1, 1.15], hspace=0.62, wspace=0.36)
a1, a2, a3, a4 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
xs = np.arange(1, 10)
for i, m in enumerate(MODES):
    a1.plot(xs, sr[i], marker="o", ms=3.5, lw=1.8, color=COLOR[m], label=LAB[i])
    a2.plot(xs[3:8], sr[i][3:8], marker="o", ms=4.5, lw=1.8, color=COLOR[m])
a1.set_xlabel("Звено цепочки (этап)"); a1.set_ylabel("Доля траекторий,\nдошедших до звена, %", fontsize=10.5); a1.set_xticks(range(1, 10)); a1.set_ylim(0, 102)
fig.legend(*a1.get_legend_handles_labels(), frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=7, handlelength=1.1, columnspacing=0.9, handletextpad=0.4)
a2.set_xlabel("Более глубокие звенья цепочки (этап)"); a2.set_ylabel("Доля траекторий,\nдошедших до звена, %", fontsize=10.5); a2.set_xticks(range(4, 9)); a2.set_ylim(bottom=0)
for a in (a1, a2): a.grid(axis="y", color="#E8ECEE"); a.set_axisbelow(True)
im = a3.imshow(sr, cmap="GnBu", aspect="auto", vmin=0, vmax=100)
for i in range(sr.shape[0]):
    for j in range(sr.shape[1]):
        v = sr[i, j]
        a3.text(j, i, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="center", fontsize=9, color="white" if v > 55 else "#151A26")
a3.set_xticks(range(9)); a3.set_xticklabels(range(1, 10)); a3.set_yticks(range(7)); a3.set_yticklabels([n.replace("\n", " ") for n in NAMES], fontsize=9.5)
a3.set_xlabel("Звено цепочки (этап)"); a3.set_ylabel("Режим сэмплера")
for s in ("left", "bottom"): a3.spines[s].set_visible(False)
a3.tick_params(length=0)
cb = fig.colorbar(im, ax=a3, fraction=0.03, pad=0.02); cb.set_label("Успех, % траекторий", fontsize=10, labelpad=4); cb.ax.tick_params(labelsize=10)
a4.bar(np.arange(7), score, color=[COLOR[m] for m in MODES], width=0.7)
for i, s in enumerate(score): a4.text(i, s + 0.2, f"{s:.2f}", ha="center", fontsize=10.5, fontweight="bold", color="#151A26")
a4.set_xticks(range(7)); a4.set_xticklabels(["Бейзлайн", "INT8", "INT4", "Гауссов\nшум как\nINT4", "INT2 на\nвнимании", "Гауссов\nшум как\nINT2", "Темпе-\nратура"], fontsize=9)
a4.set_xlabel("Режим сэмплера"); a4.set_ylabel("Оценка по звеньям,\nсреднее геометрическое", fontsize=10); a4.set_ylim(0, max(score) * 1.17)
a4.grid(axis="y", color="#E8ECEE"); a4.set_axisbelow(True)
fig.savefig(HERE / "plots" / "p17_chain_combined.png", facecolor="white", bbox_inches="tight", pad_inches=0.1)
plt.close(fig)

# ---- figure B, best stage in a group and the signal
fig, (b1, b2) = plt.subplots(1, 2, figsize=(11.8, 4.0), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.24, "top": 0.92})
wd = 0.38
for i, m in enumerate(MODES):
    bb, mm = ed[m]["best"], ed[m]["mean"]
    b1.bar(i - wd / 2, mm[0], wd, color=COLOR[m], alpha=0.55, yerr=[[mm[0] - mm[1]], [mm[2] - mm[0]]], capsize=2.5, ecolor="#444444")
    b1.bar(i + wd / 2, bb[0], wd, color=COLOR[m], yerr=[[bb[0] - bb[1]], [bb[2] - bb[0]]], capsize=2.5, ecolor="#444444")
    b1.scatter([i + wd / 2], [ed[m]["max"]], marker="D", s=45, color="white", edgecolor="#151A26", linewidth=1.5, zorder=5)
X3 = [n.replace(" ", "\n", 1) if len(n) > 12 else n for n in LAB]
X3 = ["Бейзлайн", "INT8", "INT4", "Гауссов\nшум как\nINT4", "INT2 на\nвнимании", "Гауссов\nшум как\nINT2", "Темпе-\nратура"]
b1.set_xticks(range(7)); b1.set_xticklabels(X3, fontsize=9)
fig.legend(handles=[Patch(color="#999999", label="Среднее по группе (светлый столбец)"), Patch(color="#494949", label="Лучшее в группе (тёмный столбец)"),
                   Line2D([], [], marker="D", ls="", markersize=6, markerfacecolor="white", markeredgecolor="#151A26", markeredgewidth=1.5, label="Наивысший этап среди всех игр (ромб)")], frameon=False, fontsize=10, loc="lower left", bbox_to_anchor=(0.0, 0.925), ncol=3, columnspacing=1.5)
b1.set_ylim(0, 6.9); b1.set_yticks(range(0, 7)); b1.set_xlabel("Режим сэмплера"); b1.set_ylabel("Этап в группе одной карты\n(среднее по картам)")
for i, m in enumerate(MODES):
    v = ed[m]["spread"]
    b2.bar(i, v[0], 0.6, color=COLOR[m], yerr=[[v[0] - v[1]], [v[2] - v[0]]], capsize=3, ecolor="#444444")
    b2.text(i, v[0] / 2, f"{v[0]:.2f}", ha="center", va="center", color="white", fontsize=11)
b2.set_xticks(range(7)); b2.set_xticklabels(X3, fontsize=9)
b2.set_xlabel("Режим сэмплера"); b2.set_ylabel("Разброс этапа внутри группы\n(стандартное отклонение)"); b2.set_ylim(0, 1.9)
b2.text(0.99, 0.97, "Карт с различием этапов в группе\n(есть сигнал для GRPO), 100 % у всех режимов", transform=b2.transAxes, ha="right", va="top", fontsize=10, color="#333333")
fig.savefig(HERE / "plots" / "p18_best_signal_combined.png", facecolor="white", bbox_inches="tight", pad_inches=0.1)
print("ok", [round(float(s), 2) for s in score])
