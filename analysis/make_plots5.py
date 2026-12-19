"""p1b dose response and p3b comparison in terms of the ACTION entropy (no-training sweep). Writes into plots/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "Calibri", "font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 15, "axes.edgecolor": "#8C939C", "savefig.dpi": 200})
MID, TEAL, DTEAL, RED, NAVY, LIGHT, VIOLET, SAND = "#8C939C", "#11C1AC", "#005960", "#C8553D", "#151A26", "#E8ECEE", "#614FCE", "#D1A683"
rows = json.load(open(r"<home>\Desktop\proposals\experiment_results\lib_sweep\selection_20261204\selection.json"))["table"]
CL = rows[0]["action_ent_clean"]


def act(r):
    return 100 * r["action_ent_diff"] / CL


fig, ax = plt.subplots(figsize=(10.6, 5.0))
groups = {"low": ("рост энтропии действий меньше 5 процентов", MID), "ok": ("5 процентов и больше, ответы остаются близкими к исходным", TEAL), "bad": ("5 процентов и больше, наиболее вероятное действие часто меняется", RED)}
for g, (name, col) in groups.items():
    pts = []
    for r in rows:
        k = "low" if act(r) < 5 else ("bad" if r["class"] == "strong" else "ok")
        if k == g:
            pts.append((r["logrho_std"], act(r)))
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=70, color=col, label=name, edgecolor="white", linewidth=0.8, zorder=3)
ax.set_xscale("log")
ax.axhline(0, color=MID, lw=1)
ax.axhline(5, color=DTEAL, lw=1.2, ls="--")
ax.text(0.0062, 5.6, "порог 5 процентов", color=DTEAL, fontsize=12)
ann = {"ao_int2_g32": "INT2, все слои", "ao_int2_g32_attn": "INT2, внимание", "ao_int3_pc_emb": "INT3, эмбеддинг", "ao_int2_g32_mlp": "INT2, MLP", "ao_int3_g32": "INT3, группы 32", "ao_int4_g32": "INT4", "ao_int8_pc": "INT8"}
off = {"ao_int3_pc_emb": (-60, 14), "ao_int2_g32_mlp": (-30, 12), "ao_int3_g32": (10, -4), "ao_int2_g32_attn": (-110, 6), "ao_int4_g32": (-14, -24)}
for r in rows:
    if r["case"] in ann:
        ax.annotate(ann[r["case"]], (r["logrho_std"], act(r)), textcoords="offset points", xytext=off.get(r["case"], (6, 6)), fontsize=12, color=NAVY)
ax.set_xlabel("Величина шума, стандартное отклонение log ρ на токенах архива (логарифмическая шкала)")
ax.set_ylabel("Рост энтропии токенов действия\nотносительно полной точности, проценты")
ax.legend(frameon=False, loc="upper left", fontsize=12)
ax.set_ylim(-6, 22)
ax.grid(axis="y", color=LIGHT, lw=1)
fig.savefig(HERE / "plots" / "p1b_dose_response_action.png", facecolor="white", bbox_inches="tight", pad_inches=0.12)
plt.close(fig)

# p3b, INT2 on attention against the temperature matched on all tokens, action entropy
r = next(x for x in rows if x["case"] == "ao_int2_g32_attn")
fig, ax = plt.subplots(figsize=(7.0, 4.4))
vals = [100 * r["action_ent_diff"] / CL, 100 * r["temp_action_ent_diff"] / CL]
ax.bar([0, 1], vals, color=["#005960", SAND], width=0.55, zorder=3)
for i, v in enumerate(vals):
    ax.text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=15, fontweight="bold", color=NAVY)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Квантизация INT2\nна внимании", "Температура с той же\nэнтропией всех токенов"], fontsize=13)
ax.set_ylabel("Рост энтропии токенов действия,\nпроценты")
ax.set_ylim(0, 13)
ax.grid(axis="y", color=LIGHT)
fig.tight_layout()
fig.savefig(HERE / "plots" / "p3b_temp_action.png", facecolor="white", bbox_inches="tight", pad_inches=0.12)

# p3c, left the action entropy (INT2 attention against the matched temperature), right the stage difference of the three sources of noise
sd = json.load(open(HERE / "slide_data.json"))
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6))
ax = axes[0]
ax.bar([0, 1], vals, color=["#005960", SAND], width=0.55, zorder=3)
for i, v in enumerate(vals):
    ax.text(i, v + 0.3, f"+{v:.1f} %", ha="center", fontsize=15, fontweight="bold", color=NAVY)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Квантизация\nINT2", "Температура"], fontsize=13)
ax.set_ylabel("Рост энтропии токенов действия\nотносительно полной точности, проценты")
ax.set_title("Энтропия действий без обучения", loc="left", color=NAVY, fontsize=15)
ax.set_ylim(0, 13)
ax.grid(axis="y", color=LIGHT)
ax = axes[1]
names = ["ao_int2_g32_attn", "gauss_ao_int2_g32_attn", "temp_ao_int2_g32_attn"]
cols = ["#005960", "#D64F9B", SAND]      # pink is the Gaussian control of INT2 in all plots
for i, n in enumerate(names):
    m, lo, hi = sd[f"diff_{n}_s0"]
    ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", color=cols[i], ecolor=cols[i], capsize=7, ms=12, lw=2.5, zorder=3)
    ax.text(i + 0.12, m, f"{m:+.2f}", va="center", fontsize=14, fontweight="bold", color=NAVY)
ax.axhline(0, color=MID, lw=1.5)
ax.set_xticks(range(3))
ax.set_xticklabels(["Квантизация\nINT2", "Гауссов\nшум", "Температура"], fontsize=13)
ax.set_xlim(-0.5, 2.7)
ax.set_ylabel("Разница в этапах с бейзлайном\n(интервал 95 процентов)")
ax.set_title("Достигнутый этап после обучения", loc="left", color=NAVY, fontsize=15)
ax.grid(axis="y", color=LIGHT)
fig.tight_layout()
fig.savefig(HERE / "plots" / "p3c_controls_action.png", facecolor="white", bbox_inches="tight", pad_inches=0.12)
