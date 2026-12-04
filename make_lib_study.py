"""Makes lib_study.json for the notebook builder from a sweep folder that select_cases.py has processed (selection.json and noise_table.csv in it).
lib_study.json holds
  matched_T  the temperature with the same mean entropy as each library case (from the temp rows of the sweep), for the modes temp_<case>
  schedules  noise schedules built from the picked cases, for example sched_a = strongest first, then the middle one, then the weakest, then no noise
  plan2      the commits 11 and up in order of priority, 3 runs each (about 8.5 hours of a 12 hour Kaggle commit)
Usage  python make_lib_study.py SELECTION_DIR [--out lib_study.json]     (the folder with selection.json, the --out of select_cases.py)
The file is NEW. An existing file is not overwritten, the program stops. Then run make_fast_notebook.py to put it into the notebook.

Order of the commits (a stop after the first two still gives a first answer)
  11  middle case, its gauss control and its temperature control, seed 0
  12  control, middle case and its gauss control, seed 1 (SEED_KIND order, another order of the same training maps)
  13  strongest case with both controls, seed 0
  14  temperature control of the middle case, strongest case and its gauss control, seed 1
  15  the schedules, seed 0 (sched_a, sched_b) and the weakest case
The control of seed 0 is the run of 2026-11-25 (same code path), it is not run again."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep_dir")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "lib_study.json"))
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists. Nothing is overwritten. Choose another --out or move the old file yourself.")
    sel = json.loads((Path(a.sweep_dir) / "selection.json").read_text(encoding="utf-8"))
    picked = sel["picked"]
    table = {t["case"]: t for t in sel["table"]}
    matched = dict(sel.get("matched_T", {}))                       # written by select_cases.py, only temperatures that the search reached inside [0.5, 4]
    picked = sorted(picked, key=lambda c: table[c]["logrho_std"])
    weak, mid, strong = None, None, None
    if picked:
        weak, strong = picked[0], picked[-1]
        mid = picked[len(picked) // 2]
    plan2, schedules = {}, {}
    if mid:
        plan2["11"] = [[mid, 0], ["gauss_" + mid, 0], ["temp_" + mid, 0]]
        plan2["12"] = [["control", 1], [mid, 1], ["gauss_" + mid, 1]]
    if strong and strong != mid:
        plan2["13"] = [[strong, 0], ["gauss_" + strong, 0], ["temp_" + strong, 0]]
        plan2["14"] = [["temp_" + mid, 1], [strong, 1], ["gauss_" + strong, 1]]
        schedules["sched_a"] = "sched:" + ",".join(([f"{strong}@0", f"{mid}@5"] + ([f"{weak}@10"] if weak not in (strong, mid) else [])) + ["off@15"])
        schedules["sched_b"] = f"sched:{strong}@0,off@8"
        plan2["15"] = [["sched_a", 0], ["sched_b", 0], [weak or mid, 0]]
    elif mid:
        schedules["sched_b"] = f"sched:{mid}@0,off@8"
        plan2["13"] = [["sched_b", 0], ["temp_" + mid, 1], ["control", 1]]
    for k, runs in plan2.items():                                  # a temp_ mode needs a matched temperature
        for name, _seed in runs:
            if name.startswith("temp_") and name[5:] not in matched:
                print(f"WARNING no usable matched temperature for {name} (the search did not reach the target in [0.5, 4]). The mode needs TEMP_T by hand.")
    study = {"source": str(a.sweep_dir), "rule": sel["rule"], "picked": picked, "matched_T": matched, "schedules": schedules, "plan2": plan2}
    with open(out, "x", encoding="utf-8") as f:
        json.dump(study, f, indent=1)
    print("wrote", out)
    print("picked", picked)
    for k, v in plan2.items():
        print("commit", k, v)
    print("schedules", schedules)


if __name__ == "__main__":
    main()
