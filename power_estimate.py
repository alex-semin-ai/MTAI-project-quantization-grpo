"""How large a difference to the control can the final validation (135 games on 15 maps) show? From the per-map results of finished runs.
Usage  python power_estimate.py FINAL_DIR_CONTROL FINAL_DIR_OTHER [FINAL_DIR_OTHER ...]
Reads games.csv of each final validation folder (tag val). Per map the mean stages of the games, then for each other run the differences to the control over the maps.
Prints the standard deviation of those differences, the half width of an approximate 95 percent interval of the mean difference (1.96 sd / sqrt(maps)) and, for a design with
S seeds per mode, the smallest true difference that a 95 percent interval would exclude from zero with 80 percent power (2.8 * se, a normal approximation).
A seed adds games on the same maps, so it lowers only the noise inside a map. The part of the sd that comes from the maps stays. The estimate here is for the SAME maps, which is
what the study uses. It uses numbers of the finished runs, it makes no claim about the effect of any mode."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path


def per_map(folder):
    out = defaultdict(list)
    with open(Path(folder) / "games.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["tag"] == "val":
                out[r["map_seed"]].append(float(r["stages"]))
    return {k: sum(v) / len(v) for k, v in out.items()}, {k: len(v) for k, v in out.items()}


def main():
    ctrl, n_ctrl = per_map(sys.argv[1])
    maps = sorted(ctrl)
    print(f"control {Path(sys.argv[1]).name}: {len(maps)} maps, {sum(n_ctrl.values())} games, mean stages {sum(ctrl.values()) / len(ctrl):.3f}")
    sds = []
    for other in sys.argv[2:]:
        o, _ = per_map(other)
        d = [o[m] - ctrl[m] for m in maps if m in o]
        mean = sum(d) / len(d)
        sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1))
        se = sd / math.sqrt(len(d))
        sds.append(sd)
        print(f"{Path(other).name}: mean difference {mean:+.3f}, sd over maps {sd:.3f}, se {se:.3f}, half width of the 95 percent interval {1.96 * se:.3f}")
    if sds:
        sd = sum(sds) / len(sds)
        n_maps = len(maps)
        games_per_map = sum(n_ctrl.values()) / n_maps
        print(f"\nmean sd of the per-map differences {sd:.3f} with {games_per_map:.0f} games per map and mode (one seed)")
        for seeds in (1, 2, 3, 5):
            # a difference of two run means: the sd of one per-map difference is split into a map part and a game part, here only the total is known, so the estimate is for the
            # design that keeps the games per map as they are and averages seeds. A seed adds independent games, a conservative guess is that half of the sd is game noise
            sd_s = math.sqrt((0.5 * sd ** 2) / seeds + 0.5 * sd ** 2)
            se = sd_s / math.sqrt(n_maps)
            print(f"  {seeds} seed(s) per mode (conservative). se {se:.3f}, smallest difference with 80 percent power at the 95 percent level about {2.8 * se:.2f} stages")
        print("The split into a map part and a game part is an assumption (half and half). The first lines above are measured.")


if __name__ == "__main__":
    main()
