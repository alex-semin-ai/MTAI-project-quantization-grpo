"""Test of analyze_study.py on made-up runs. The made-up effects are known (q4 and gauss help by +0.4 stages, q8 by +0.02, temp hurts by -0.5), so the verdicts can be checked.
Usage  python tests/test_analyze_study.py"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import analyze_study as an  # noqa: E402

FAILED = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {info}"))
    if not ok:
        FAILED.append(name)


EFFECT = {"control": 0.0, "q8": 0.02, "q4": 0.4, "gauss": 0.4, "temp": -0.5}
ENTROPY = {"control": 0.90, "q8": 0.91, "q4": 1.05, "gauss": 1.04, "temp": 0.95}
HEADER = "tag,time,games,mean_stages,win_rate,mean_team_return,mean_steps,update," + ",".join(f"stage{k}_rate" for k in range(1, 10))


def make_run(root, mode, seed, rng):
    d = Path(root) / f"fast_{mode}_s{seed}_hs32_g10_lr1e-05"
    d.mkdir(parents=True)
    rows = [HEADER]
    for u in (0, 5, 10, 15, 20):
        st = 2.8 + EFFECT[mode] * u / 20 + rng.normal(0, 0.03)
        rows.append(f"val,{1000 + u},45,{st},0.0,1.0,100,{u}," + ",".join(["0.5"] * 9))
    (d / "stats.csv").write_text("\n".join(rows) + "\n")
    lines = []
    for step in range(1, 21):
        lines.append(f"noise line step:{step} - actor/entropy_loss:{ENTROPY[mode] + rng.normal(0, 0.005):.4f} - actor/kl_loss:{0.001 * step:.5f} - actor/pg_clipfrac:0.05 - qsampler/logrho_std:0.1 - response_length/mean:20.5")
    (d / "run.log").write_text("\n".join(lines) + "\n")
    if mode != "control":
        counts = np.exp(-np.linspace(-3, 3, 120) ** 2 / (2 * (0.1 + EFFECT.get(mode, 0)) ** 2)) * 1000
        (d / "logrho_hist.jsonl").write_text("\n".join(json.dumps({"step": s, "n": 1000, "counts": counts.astype(int).tolist(), "edges": [-3.0, 3.0, 120]}) for s in range(1, 4)) + "\n")
    f = Path(root) / f"final_fast_{mode}_s{seed}_hs32_g10_lr1e-05"
    f.mkdir()
    final_rows = [HEADER, f"val,2000,135,2.8,0.0,1.0,100,0," + ",".join(["0.5"] * 9)]
    (f / "stats.csv").write_text("\n".join(final_rows) + "\n")
    g = ["tag,update,game,map_slot,map_seed,stages,won,team_return,steps"]
    map_base = np.random.default_rng(7).normal(2.8, 0.4, 15)         # the same difficulty of the maps in every run
    for game in range(135):
        slot = game // 3
        mp = slot % 15
        g.append(f"val,0,{game},{slot},{100 + mp},{max(0, map_base[mp] + EFFECT[mode] + rng.normal(0, 0.15)):.3f},0,1.0,100")
    (f / "games.csv").write_text("\n".join(g) + "\n")


with tempfile.TemporaryDirectory() as d:
    rng = np.random.default_rng(1)
    runs_dir = Path(d) / "runs"
    runs_dir.mkdir()
    for mode in EFFECT:
        for seed in (0, 1):
            make_run(runs_dir, mode, seed, rng)
    base = runs_dir / "baseline_hs32"
    base.mkdir()
    (base / "stats.csv").write_text(HEADER + "\nval,900,45,2.8,0.0,1.0,100,0," + ",".join(["0.5"] * 9) + "\n")
    noise = Path(d) / "noise"
    noise.mkdir()
    (noise / "noise_table.csv").write_text("config,variant,T,logrho_std,kl_clean_sampler,ent_diff,argmax_changed,action_argmax_agree\nint4g64,quant,1.0,0.1,0.01,0.02,0.05,0.99\n")
    import shutil
    crit = Path(d) / "study_criteria.json"             # a copy, the test changes its time stamp and must not touch the real file
    shutil.copy(HERE / "study_criteria.json", crit)
    out = Path(d) / "out"
    # the criteria file must not look newer than the runs, so the test sets the time of the runs after the file
    now = time.time() + 5
    for p in runs_dir.rglob("stats.csv"):
        os.utime(p, (now, now))
    rc = an.main(["--runs", str(runs_dir), "--out", str(out), "--noise", str(noise), "--criteria", str(crit)])
    check("the analysis runs and returns 0", rc == 0)
    s = json.load(open(out / "summary.json"))
    v = {r["mode"]: r for r in s["table"]}
    check("q4 and gauss are helps, q8 and temp are not", v["q4"]["verdict"] == "helps" and v["gauss"]["verdict"] == "helps" and v["q8"]["verdict"] != "helps" and v["temp"]["verdict"] in ("breaks", "hurts_slightly"), {k: x["verdict"] for k, x in v.items()})
    check("temp with a loss of 0.5 stages is breaks", v["temp"]["verdict"] == "breaks", v["temp"])
    check("the control is the reference", v["control"]["verdict"] == "reference")
    check("the difference of q4 is near +0.4 and its interval excludes 0", abs(v["q4"]["diff"] - 0.4) < 0.15 and v["q4"]["diff_low"] > 0, v["q4"])
    check("q4 explores more (entropy 17 percent above the control), q8 does not", v["q4"]["explores_more"] and not v["q8"]["explores_more"], (v["q4"]["entropy_rel_to_control"], v["q8"]["entropy_rel_to_control"]))
    check("the report and all five figures exist", (out / "report.md").exists() and all((out / n).exists() for n in ("curves_stages.png", "curves_entropy.png", "logrho_hist.png", "entropy_vs_gain.png", "per_map_diff.png")), s["plots"])
    rep = (out / "report.md").read_text(encoding="utf-8")
    check("the report has the answer, the table, the rules and the limits", "## Answer in short" in rep and "| q4 | 4 |" in rep and "Rules of the verdict" in rep and "What the numbers cannot say" in rep)
    check("the answer names q4 as helping at 4 bits and says gauss behaves the same", "q4 (4 bits)" in s["answer"][0] and "same" in " ".join(s["answer"]), s["answer"])
    check("15 maps were found", len(s["maps"]) == 15, s["maps"])
    check("the start model stages come from the baseline folder", abs(s["baseline_stages"] - 2.8) < 1e-9)
    # an old criteria file is not flagged, a new one is
    check("no warning when the criteria are older than the runs", not any("WARNING" in n for n in s["notes"]), s["notes"])
    os.utime(crit, None)
    for p in runs_dir.rglob("stats.csv"):
        os.utime(p, (time.time() - 3600, time.time() - 3600))
    out2 = Path(d) / "out2"
    an.main(["--runs", str(runs_dir), "--out", str(out2), "--criteria", str(crit)])
    s2 = json.load(open(out2 / "summary.json"))
    check("a criteria file newer than the runs gives a warning", any("WARNING" in n for n in s2["notes"]), s2["notes"])
    # a missing control and missing files must not crash
    empty = Path(d) / "only_q4"
    (empty).mkdir()
    make_run(empty, "q4", 0, np.random.default_rng(3))
    (empty / "final_fast_q4_s0_hs32_g10_lr1e-05" / "games.csv").unlink()
    rc2 = an.main(["--runs", str(empty), "--out", str(Path(d) / "out3"), "--criteria", str(crit)])
    check("a missing control and a missing games.csv give notes, not a crash", rc2 == 0 and any("no control" in n.lower() for n in json.load(open(Path(d) / "out3" / "summary.json"))["notes"]))
    rc3 = an.main(["--runs", str(Path(d) / "nothing_here"), "--out", str(Path(d) / "out4")])
    check("no runs found returns 1", rc3 == 1)

# the learning signal of GRPO
with tempfile.TemporaryDirectory() as dd:
    rows = ["tag,update,game,map_slot,map_seed,stages,won,team_return,steps"]
    for upd in (1, 2):
        for g in range(20):                                   # two map slots of 10 games
            slot = g // 10
            ret = 3.0 if (upd == 1 and slot == 0) else float(g % 4)      # the group (1, 0) has no spread, the other three have the spread of 0, 1, 2, 3
            rows.append(f"train,{upd},{g},{slot},{slot},2,0,{ret},150")
    rows.append("val,2,0,0,5,3,0,9.0,150")
    (Path(dd) / "games.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    gs = an.group_signal(dd)
    check("group_signal. 4 groups, one without spread", gs["n_groups"] == 4 and abs(gs["share_zero_variance_groups"] - 0.25) < 1e-9, gs)
    check("group_signal. the mean spread is the mean of the group standard deviations (validation rows are ignored)", abs(gs["group_return_std"] - 0.75 * float(np.std([0, 1, 2, 3, 0, 1, 2, 3, 0, 1]))) < 1e-9, gs)
    check("group_signal. no games.csv gives an empty dict", an.group_signal(str(Path(dd) / "nothing")) == {})

# modes of the library study (review of 2026-12-04)
for name, mode, seed, final in (("fast_ao_int3_g64e_s1_hs32_g10_lr1e-05", "ao_int3_g64e", 1, False), ("final_fast_gauss_ao_int3_g64e_s0_hs32_g10_lr1e-05_try2", "gauss_ao_int3_g64e", 0, True),
                                ("fast_sched_a_s0_hs32_g10_lr1e-05", "sched_a", 0, False), ("fast_temp_tn_fp8_e4m3_pc_s0_hs32_g10_lr1e-05", "temp_tn_fp8_e4m3_pc", 0, False),
                                ("fast_control_s0_hs32_g10_lr1e-05", "control", 0, False), ("final_fast_q4_s0_hs32_g10_lr1e-05", "q4", 0, True)):
    m = an.RUN_RX.match(name)
    check(f"run folder {name} parses to mode {mode}", m is not None and m.group("mode") == mode and int(m.group("seed")) == seed and bool(m.group("final")) == final, m and m.groupdict())
check("a new mode gets its own color, never the default black", an.COLORS["ao_int3_g64e"] != "k" and an.COLORS["ao_int3_g64e"] != an.COLORS["gauss_ao_int3_g64e"] and an.COLORS["q4"] == "#d62728")
src_text = Path(an.__file__).read_text(encoding="utf-8")
check("no plot asks a color with dict.get, which skips the default of the color dictionary", 'COLORS.get(' not in src_text)
saved = sys.modules.get("quant_sampler")
sys.modules["quant_sampler"] = None                      # makes "import quant_sampler" raise ImportError, as on a computer without torch
try:
    check("mode_bits reads the number from the name when quant_sampler cannot be imported", [an.mode_bits(x) for x in ("ao_int3_g64e", "mo_fp8_2d", "tn_int8_pc", "gauss_ao_int3_g64e", "temp_ao_int3_g64e", "sched_a", "control", "q4")] == [3, 8, 8, "", "", "", 16, 4])
finally:
    if saved is None:
        sys.modules.pop("quant_sampler", None)
    else:
        sys.modules["quant_sampler"] = saved
check("is_noise_mode is false for the control and the controls of a case", [an.is_noise_mode(x) for x in ("control", "gauss_ao_int3_g64e", "temp_ao_int3_g64e", "ao_int3_g64e", "q4", "sched_a")] == [False, False, False, True, True, True])

# review of 2026-12-06. the control is matched by seed, duplicate folders and runs without a final are reported
with tempfile.TemporaryDirectory() as d2:
    import shutil
    rng2 = np.random.default_rng(5)
    r1 = Path(d2) / "commitA"
    r1.mkdir()
    for mode, seed in (("control", 0), ("control", 1), ("q4", 0)):
        make_run(r1, mode, seed, rng2)
    r2 = Path(d2) / "commitB"
    r2.mkdir()
    make_run(r2, "control", 1, rng2)                                  # the same run name in a second folder
    shutil.rmtree(r1 / "final_fast_control_s1_hs32_g10_lr1e-05")      # a run without its final validation
    shutil.rmtree(r2 / "final_fast_control_s1_hs32_g10_lr1e-05")
    crit2 = Path(d2) / "study_criteria.json"
    shutil.copy(HERE / "study_criteria.json", crit2)
    now2 = time.time() + 5
    for p in list(r1.rglob("stats.csv")) + list(r2.rglob("stats.csv")):
        os.utime(p, (now2, now2))
    an.main(["--runs", str(r1), str(r2), "--out", str(Path(d2) / "out"), "--criteria", str(crit2)])
    s3 = json.load(open(Path(d2) / "out" / "summary.json"))
    notes3 = " ".join(s3["notes"])
    row_q4 = next(r for r in s3["table"] if r["mode"] == "q4")
    check("a mode with seed 0 only is compared with the control on the common seed 0", row_q4.get("diff_seeds") == [0], row_q4)
    check("a duplicate run folder is reported with a warning", "exists in more than one folder" in notes3, notes3)
    check("a run without a final validation is reported", "control seed 1 has no final validation folder" in notes3, notes3)
    rep3 = (Path(d2) / "out" / "report.md").read_text(encoding="utf-8")
    check("the report says that the verdicts are not corrected for many comparisons", "Many comparisons" in rep3 and "no correction" in rep3)

print("\nALL PASSED" if not FAILED else f"\n{len(FAILED)} FAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
