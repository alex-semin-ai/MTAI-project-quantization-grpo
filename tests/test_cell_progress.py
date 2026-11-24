"""Tests of cell_progress.py (the progress bar and the resource log of the notebook cells). Runs on a CPU, no GPU needed.
Usage  python tests/test_cell_progress.py"""
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cell_progress as cp  # noqa: E402

FAILED = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {info}"))
    if not ok:
        FAILED.append(name)


check("the time prefix of a measure_noise line is removed", cp.strip_time_prefix("[  19.4s] stage 1. clean pass") == "stage 1. clean pass" and cp.strip_time_prefix("stage 2. x") == "stage 2. x")

stages = ["start", "rollout", "stats", "report"]
h = cp.render("t", stages, 1, 0.5, time.time() - 65, "text <b>", "cpu 10 percent", None)
check("render shows the title, the percent of the whole job and the elapsed time", "37 percent" in h and "elapsed 1 min" in h, h[:200])
check("render marks done, running and waiting stages", "1. start (done)" in h and "2. rollout (running 50 percent)" in h and "3. stats (waiting)" in h)
check("render escapes text from outside", "&lt;b&gt;" in h and "<b>" not in h.split("text")[1][:12])
check("a finished job shows 100 percent in green", "100 percent" in cp.render("t", stages, 4, 0.0, time.time(), "", "", True) and "finished" in cp.render("t", stages, 4, 0.0, time.time(), "", "", True))
check("a failed job says failed", "failed" in cp.render("t", stages, 1, 0.2, time.time(), "", "", False))

with tempfile.TemporaryDirectory() as d:
    shown = []
    prog = os.path.join(d, "progress.json")
    json.dump({"phase": "rollout", "step": 30, "max_steps": 150, "tag": "val", "games_running": 12, "alive": 30}, open(prog, "w"))
    calls = []

    def fake_res(stage, update):
        calls.append(stage)
        return f"stage {stage} | cpu 5 percent", {"time": 1.0, "stage": stage, "update": update, "cpu_percent": 5.0}

    m = cp.Monitor("job", d, stages, progress_path=prog, display_fn=shown.append, resources_fn=fake_res, interval=0.05, resource_interval=0.05).start()
    time.sleep(0.4)
    check("the stage and the fraction come from progress.json", m.current == 1 and abs(m.fraction - 0.2) < 1e-9, (m.current, m.fraction))
    check("the display function was called many times", len(shown) >= 3)
    check("resources.log and resources.csv are written", os.path.getsize(os.path.join(d, "resources.log")) > 0 and os.path.getsize(os.path.join(d, "resources.csv")) > 0 and len(calls) >= 3)
    m.set_stage(2, "reading")
    json.dump({"phase": "rollout", "step": 90, "max_steps": 150}, open(prog, "w"))
    time.sleep(0.2)
    check("after set_stage by hand the progress file no longer moves the stage", m.current == 2)
    m.stop(ok=True)
    check("stop(ok) shows all stages done", m.current == len(stages) and "finished" in m.last_html)
    log = open(os.path.join(d, "stages.log"), encoding="utf-8").read()
    check("stages.log has the start, a stage change and the end", "start job" in log and "stage 3 of 4" in log and "finished" in log, log)

    def bad_res(stage, update):
        raise RuntimeError("boom")

    d2 = os.path.join(d, "b")
    m2 = cp.Monitor("job2", d2, stages, display_fn=lambda h_: 1 / 0, resources_fn=bad_res, interval=0.05, resource_interval=0.05).start()
    time.sleep(0.3)
    m2.stop(ok=False)
    log2 = open(os.path.join(d2, "stages.log"), encoding="utf-8").read()
    check("errors in the sampler and in the display are logged and nothing stops", "resource sampler error" in log2 and "display error" in log2 and "failed" in log2, log2)

print("\nALL PASSED" if not FAILED else f"\n{len(FAILED)} FAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
