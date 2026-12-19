"""New. Re-draws plots with the legend outside the axes and without decimal commas, from the code of the older plot scripts (changed in memory only). New files get the suffix _v6, the old files stay."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
def run(name, replacements):
    src = open(HERE / name, encoding="utf-8").read()
    for a, b in replacements:
        assert src.count(a) >= 1, (name, a[:60])
        src = src.replace(a, b)
    sys.argv = [sys.argv[0]]
    exec(compile(src, name, "exec"), {"__name__": "__main__", "__file__": str(HERE / name)})
# slide 12, p4, decimal dots
run("make_plots.py", [('f"стартовая модель {START:.2f}".replace(".", ",")', 'f"стартовая модель {START:.2f}"'),
                      ('"бейзлайн 3,16"', 'f"бейзлайн {data[\'final_control_s0\'][0]:.2f}"'),
                      ("fig.savefig(OUT / name,", 'fig.savefig(OUT / name.replace(".png", "_v6.png"),')])
# slide 9, p1b, legend below the axes
run("make_plots5.py", [('ax.legend(frameon=False, loc="upper left", fontsize=12)', 'ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=12, ncol=2)'),
                       ("dose_response_action.png", "dose_response_action_v6.png"), ("p3b_temp_action.png", "p3b_temp_action_v6.png"), ("p3c_controls_action.png", "p3c_controls_action_v6.png")])
# slide 15, p9, legend below the two panels
run("make_plots2.py", [('a1.legend(frameon=False, fontsize=12, loc="upper right")', 'fig.legend(*a1.get_legend_handles_labels(), frameon=False, fontsize=12, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4)'),
                       ("fig.savefig(OUT / name,", 'fig.savefig(OUT / name.replace(".png", "_v6.png"),')])
# slide 20, p16, legend above the axes
run("make_plots8.py", [('loc="upper center", ncol=3, fontsize=11, frameon=False, bbox_to_anchor=(0.5, 1.0)', 'loc="lower center", ncol=3, fontsize=11, frameon=False, bbox_to_anchor=(0.5, 1.0)'),
                       ("a1.set_xlim(-0.8, 11.3); a1.set_ylim(-0.9, 0.6)", "a1.set_xlim(-0.8, 11.3); a1.set_ylim(-0.9, 0.5)"),
                       ("p16_commit14.png", "p16_commit14_v6.png")])
print("done")
