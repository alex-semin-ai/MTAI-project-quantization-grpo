"""One-off helper, run once. Adds the switches RUN_STEP1, RUN_STEP3 and RUN_FINAL to make_fast_notebook.py, so that Kaggle "Save and Run All" works (see README_FAST.md)."""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def edit(path, pairs):
    p = HERE / path
    s = p.read_text(encoding="utf-8")
    for a, b in pairs:
        assert s.count(a) == 1, (path, a[:70], s.count(a))
        s = s.replace(a, b)
    p.write_text(s, encoding="utf-8")


NL = chr(92) + "n"

edit("make_fast_notebook.py", [
    # the helper that wraps a cell
    ("def patch_files_entry(c4, key, fn):",
     '''def switched(text, flag, what):
    """Wraps the body of a cell in  if globals().get(flag, True):  so that a switch of the settings cell can skip the cell (Kaggle Save and Run All runs every cell in order).
    The comment lines at the top of the cell stay where they are, the first of them is what the tests and the reader use to find the cell."""
    lines = text.split("''' + NL + '''")
    k = 0
    while k < len(lines) and (lines[k].startswith("#") or not lines[k].strip()):
        k += 1
    body = ["    " + ln if ln.strip() else ln for ln in lines[k:]]
    return "''' + NL + '''".join(lines[:k] + [f"if globals().get({flag!r}, True):"] + body + ["else:", f"    print({what!r})"])


def patch_files_entry(c4, key, fn):'''),
    # the switches in the settings cell, after the experiment block
    ("VALIDATE_CLEAN = True         # True",
     '''# Kaggle "Save and Run All" runs every cell in order. These switches decide which of the long cells take part. Step 1 and step 3 are needed once (their results are kept), the
# 10 runs then use RUN_STEP1 = False and RUN_STEP3 = False. The defaults run everything in the real mode and nothing of it in the smoke and stress modes.
RUN_STEP1 = MODE == "real"    # the baseline cell (step 1), 5 to 10 minutes
RUN_STEP3 = MODE == "real"    # the noise cell (step 3), needs the archive of step 1 in this session or as an input dataset
RUN_FINAL = MODE == "real"    # the final validation cell (135 games), needs a finished run of UPDATES updates
VALIDATE_CLEAN = True         # True'''),
    # wrap the three cells
    ('    base_cell = (HERE / "cells" / "baseline_cell_fast.py").read_text(encoding="utf-8")\n    noise_cell = (HERE / "cells" / "noise_cell.py").read_text(encoding="utf-8")\n    final_cell = (HERE / "cells" / "final_validation_cell.py").read_text(encoding="utf-8")\n',
     '    base_cell = switched((HERE / "cells" / "baseline_cell_fast.py").read_text(encoding="utf-8"), "RUN_STEP1", "step 1 skipped (RUN_STEP1 is False)")\n    noise_cell = switched((HERE / "cells" / "noise_cell.py").read_text(encoding="utf-8"), "RUN_STEP3", "step 3 skipped (RUN_STEP3 is False)")\n    final_cell = switched((HERE / "cells" / "final_validation_cell.py").read_text(encoding="utf-8"), "RUN_FINAL", "final validation skipped (RUN_FINAL is False)")\n'),
    # intro text
    ("7. After a run, stop it",
     "**Save and Run All.** The switches `RUN_STEP1`, `RUN_STEP3` and `RUN_FINAL` in the settings cell let the commit of Kaggle run the notebook from top to bottom. One commit is one run (one `QMODE` and one `SEED`). Smoke and stress are commits with `MODE` set to that value, they skip steps 1 and 3 and the final validation by themselves. The first real commit runs step 1 and step 3, the next ones set both switches to `False`.\n7. After a run, stop it"),
])
print("done")
