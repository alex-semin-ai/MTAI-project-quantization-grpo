"""Tests of select_cases.py and make_lib_study.py on a made-up noise table. No torch needed.  python tests/test_select_cases.py"""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
FAILED = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok or not detail else "   " + str(detail)))
    if not ok:
        FAILED.append(name)


COLS = ["config", "variant", "T", "n_tokens", "n_action_tokens", "logrho_std", "kl_clean_sampler", "ent_clean", "ent_sampler", "ent_diff", "argmax_changed", "action_argmax_agree",
        "action_ent_clean", "action_ent_sampler", "action_ent_diff", "action_nongreedy_clean", "action_nongreedy_sampler", "temp_note"]
# case, logrho_std, ent_diff (clean entropy 0.80), argmax_changed, action agree
CASES = [("weak_a", 0.01, 0.004, 0.002, 0.999), ("weak_loud", 0.12, 0.010, 0.20, 0.80),               # weak entropy, one of them moves the argmax a lot
         ("cand_low", 0.20, 0.045, 0.05, 0.97), ("cand_mid", 0.30, 0.060, 0.08, 0.95), ("cand_mid2", 0.35, 0.070, 0.10, 0.93), ("cand_high", 0.45, 0.110, 0.14, 0.88),
         ("strong_a", 0.70, 0.200, 0.25, 0.80), ("strong_b", 0.60, 0.150, 0.10, 0.70),                  # one by argmax share, one by action agreement
         ("nan_case", 0.50, 0.100, float("nan"), float("nan"))]
CASES[2] = ("cand_low", 0.20, 0.0432, 0.05, 0.97)                                                      # exactly at the edge, 5.4 percent: a candidate


def write_table(d):
    rows = []
    for name, std, ed, chg, agree in CASES:
        rows.append({"config": name, "variant": "quant", "T": 1.0, "n_tokens": 1000, "n_action_tokens": 200, "logrho_std": std, "kl_clean_sampler": std ** 2 / 2, "ent_clean": 0.8, "ent_sampler": 0.8 + ed,
                     "ent_diff": ed, "argmax_changed": chg, "action_argmax_agree": agree, "action_ent_clean": 0.5, "action_ent_sampler": 0.5 + ed, "action_ent_diff": ed,
                     "action_nongreedy_clean": 0.1, "action_nongreedy_sampler": 0.1 + ed, "temp_note": ""})
        rows.append({"config": name, "variant": "temp", "T": 1.0 + ed, "n_tokens": 1000, "n_action_tokens": 200, "logrho_std": 0.001, "kl_clean_sampler": 0.0, "ent_clean": 0.8, "ent_sampler": 0.8 + ed, "ent_diff": ed,
                     "argmax_changed": 0.0, "action_argmax_agree": 1.0, "action_ent_clean": 0.5, "action_ent_sampler": 0.5 + 0.5 * ed, "action_ent_diff": 0.5 * ed, "action_nongreedy_clean": 0.1,
                     "action_nongreedy_sampler": 0.1 + 0.5 * ed, "temp_note": ""})
    with open(Path(d) / "noise_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)


with tempfile.TemporaryDirectory() as d:
    write_table(d)
    r = subprocess.run([sys.executable, str(HERE / "select_cases.py"), d], capture_output=True, text=True)
    check("select_cases runs", r.returncode == 0, r.stderr[-300:])
    sel = json.loads((Path(d) / "selection.json").read_text(encoding="utf-8"))
    cls = {t["case"]: t["class"] for t in sel["table"]}
    check("weak, candidate, strong and unknown are told apart", cls == {"weak_a": "weak", "weak_loud": "weak", "cand_low": "candidate", "cand_mid": "candidate", "cand_mid2": "candidate", "cand_high": "candidate",
                                                                       "strong_a": "strong", "strong_b": "strong", "nan_case": "unknown"}, cls)
    check("a missing number gives class unknown, not strong", cls["nan_case"] == "unknown")
    check("picks are the weakest, the middle and the strongest candidate by log-ratio spread", sel["picked"] == ["cand_low", "cand_mid2", "cand_high"], sel["picked"])
    md = (Path(d) / "selection.md").read_text(encoding="utf-8")
    check("the table lists every case, none is hidden", all(n in md for n, *_ in CASES))
    check("a weak case that moves the argmax a lot is marked in the table", "weak (argmax changes on 20%)" in md)
    check("the action entropy difference of the temperature control is a column", "action entropy diff of the temp control" in md)
    check("the dose response figure is written", (Path(d) / "dose_response.png").stat().st_size > 5000)
    r2 = subprocess.run([sys.executable, str(HERE / "select_cases.py"), d], capture_output=True, text=True)
    check("a second run does not overwrite and stops with a message", r2.returncode != 0 and "Nothing is overwritten" in (r2.stderr + r2.stdout))
    check("the first outputs are unchanged after the refused second run", json.loads((Path(d) / "selection.json").read_text(encoding="utf-8")) == sel)
    # the study file
    out = Path(d) / "lib_study.json"
    r3 = subprocess.run([sys.executable, str(HERE / "make_lib_study.py"), d, "--out", str(out)], capture_output=True, text=True)
    check("make_lib_study runs", r3.returncode == 0, r3.stderr[-300:] + r3.stdout[-300:])
    st = json.loads(out.read_text(encoding="utf-8"))
    check("the study has the matched temperatures of every case", st["matched_T"].get("cand_mid2") == 1.07 and set(st["matched_T"]) >= {"cand_low", "cand_high"}, st["matched_T"])
    check("commit 11 is the middle case, its gauss control and its temperature control with seed 0", st["plan2"]["11"] == [["cand_mid2", 0], ["gauss_cand_mid2", 0], ["temp_cand_mid2", 0]], st["plan2"].get("11"))
    check("commit 12 starts with the control of seed 1", st["plan2"]["12"][0] == ["control", 1])
    check("every commit of the plan has 3 runs and the keys are 11 and up", all(len(v) == 3 for v in st["plan2"].values()) and all(int(k) >= 11 for k in st["plan2"]), st["plan2"])
    check("the schedules start with the strongest picked case at version 0 and end with off", st["schedules"]["sched_a"].startswith("sched:cand_high@0,cand_mid2@5") and st["schedules"]["sched_a"].endswith(",off@15"), st["schedules"])
    r4 = subprocess.run([sys.executable, str(HERE / "make_lib_study.py"), d, "--out", str(out)], capture_output=True, text=True)
    check("make_lib_study does not overwrite an existing file", r4.returncode != 0 and "Nothing is overwritten" in (r4.stderr + r4.stdout))

print()
print("ALL PASSED" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
