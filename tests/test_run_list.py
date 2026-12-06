"""Tests of run_list.py without a GPU.  python tests/test_run_list.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run_list as rl  # noqa: E402

fails = 0


def check(name, ok, extra=""):
    global fails
    print(("ok   " if ok else "FAIL ") + name, extra if not ok else "")
    fails += 0 if ok else 1


history = ["import os", "# settings. MODE chooses old\nX = 1", "# settings. MODE chooses new\nX = 2", "# data files (only their number\n", "# PREPARE THE COMMAND\n",
           "# THE RUN. Starts\n", "# STOP AND SAVE.\n", "# BEFORE A SECOND MODEL.\n", "# FINAL VALIDATION of\n", 5, None]
src = rl.find_sources(history)
check("finds the 7 cells", sorted(src) == sorted(rl.ORDER), sorted(src))
check("the last text of a cell wins", "new" in src["settings"])

calls = []


def fake_runner(ns, sources, run, label):
    calls.append(run)
    assert ns["_NEXT_RUN"] == run
    if run == ("bad", 1):
        raise RuntimeError("boom")


clock_value = [0.0]
ns = {"COMMIT_T0": 0.0}
rep = rl.drive(ns, [("control", 0), ("q8", 0), ("bad", 1), ("q4", 0)], history, 12.0, 3.0, clock=lambda: clock_value[0], runner=fake_runner)
check("runs 2 to 4 are tried, the first belongs to the notebook", calls == [("q8", 0), ("bad", 1), ("q4", 0)], calls)
check("a failed run does not stop the next one", [r[1][:2] for r in rep] == ["ok", "FA", "ok"], rep)
check("_NEXT_RUN is removed afterwards", "_NEXT_RUN" not in ns)

calls.clear()


def slow_runner(ns, sources, run, label):
    calls.append(run)
    clock_value[0] += 5 * 3600


clock_value[0] = 0.0
rep = rl.drive({"COMMIT_T0": 0.0}, [("control", 0), ("q8", 0), ("q4", 0), ("gauss", 0)], history, 12.0, 3.0, clock=lambda: clock_value[0], runner=slow_runner)
check("the second run starts at hour 0 and ends at hour 5, the third starts at hour 5", calls == [("q8", 0), ("q4", 0)], calls)
check("the fourth is skipped, 2 hours left", rep[-1][1].startswith("SKIPPED"), rep)

try:
    rl.drive({}, [("a", 0), ("b", 0)], ["import os"], runner=fake_runner)
    check("missing cells stop with a clear message", False)
except AssertionError as e:
    check("missing cells stop with a clear message", "were not found" in str(e))

# the real runner runs the texts in the namespace in the right order
order = []
texts = {k: f"ORDER.append({k!r})" for k in rl.ORDER}
ns = {"ORDER": order}
rl.run_cells(ns, texts, ("q8", 0), "t")
check("the real runner runs the cells in the order of a normal run", order == list(rl.ORDER), order)

# after_run is called after every started run, also a failed one, and an error in it does not stop the list
calls.clear()
packed = []


def bad_after():
    packed.append(1)
    raise RuntimeError("pack failed")


clock_value[0] = 0.0
rep = rl.drive({"COMMIT_T0": 0.0}, [("control", 0), ("q8", 0), ("bad", 1), ("q4", 0)], history, 12.0, 3.0, clock=lambda: clock_value[0], runner=fake_runner, after_run=bad_after)
check("after_run is called after each of the 3 started runs, also the failed one", len(packed) == 3, packed)
check("an error in after_run does not stop the list", calls == [("q8", 0), ("bad", 1), ("q4", 0)], calls)

print("FAILS", fails)
sys.exit(1 if fails else 0)
