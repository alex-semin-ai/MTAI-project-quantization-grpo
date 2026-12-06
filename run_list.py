"""Runs several settings (QMODE and SEED) one after another in one Kaggle session (one commit).

The notebook runs the cells top to bottom for the FIRST setting of the commit. The last cell of the notebook then calls drive() for the other settings. For each of them
drive() runs the same cells again in the notebook namespace, in the order of a normal run

    settings, data, prepare, run, export (stop and save), cleanup, final validation

The texts of the cells come from the history of the notebook (the list In of IPython), so every edit that you made in a cell (MODE, UPDATES, CUDA_GRAPHS ...) is used by all runs.
The settings cell reads the variable _NEXT_RUN that drive() sets, and it turns the steps 1 and 3 off for the later runs.

Time limit. A Kaggle commit ends after 12 hours and everything that is not saved by then is lost. Before a new run starts drive() checks the hours left and skips the rest of the
list when fewer than min_hours_left are left. Runs that finished are never lost, each one has its own export zip and its own folder.

A run that fails (an exception in one of the cells) is reported and the next run starts after a cleanup of the GPU processes. The summary at the end lists every run.
"""
import time
import traceback

MARKERS = {
    "settings": "# settings. MODE chooses",
    "data": "# data files (only",
    "prepare": "# PREPARE THE COMMAND",
    "run": "# THE RUN.",
    "export": "# STOP AND SAVE.",
    "cleanup": "# BEFORE A SECOND MODEL.",
    "final": "# FINAL VALIDATION",
}
ORDER = ("settings", "data", "prepare", "run", "export", "cleanup", "final")


def find_sources(history):
    """The last executed text of each cell that the loop needs. history is the list In of the notebook, one text per executed cell."""
    found = {}
    for text in history:
        if isinstance(text, str):
            t = text.lstrip()
            for key, mark in MARKERS.items():
                if t.startswith(mark):
                    found[key] = text
    return found


def run_cells(ns, sources, run, label):
    for step in ORDER:
        print(f"[run list] {label} cell {step}", flush=True)
        exec(compile(sources[step], f"<run list {label} {step}>", "exec"), ns)


def drive(ns, runs, history, hours_limit=12.0, min_hours_left=3.0, clock=time.time, runner=run_cells, after_run=None):
    """Runs runs[1:] (runs[0] was run by the cells of the notebook). Returns the list of (label, status, minutes).
    after_run is called without arguments after every run that was started (also a failed one), for example to pack the results. An error in it is printed and does not stop the list."""
    sources = find_sources(history)
    missing = [k for k in ORDER if k not in sources]
    assert not missing, ("FAILED the texts of these cells were not found in the history of the notebook " + str(missing)
                         + ". The run list needs a notebook that ran the cells in order (Save and Run All).")
    t0 = ns.get("COMMIT_T0", clock())
    report = []
    stop = False
    for i, (qmode, seed) in enumerate(runs[1:], start=2):
        label = f"run {i} of {len(runs)} ({qmode}, seed {seed})"
        hours_left = hours_limit - (clock() - t0) / 3600.0
        if stop or hours_left < min_hours_left:
            stop = True
            report.append((label, f"SKIPPED, {hours_left:.1f} hours left, a run needs about {min_hours_left:.1f}", 0.0))
            print(f"[run list] {label} SKIPPED, {hours_left:.1f} hours left of {hours_limit:.0f}", flush=True)
            continue
        print(f"[run list] {label} starts, {hours_left:.1f} hours left of {hours_limit:.0f}", flush=True)
        ns["_NEXT_RUN"] = (qmode, seed)
        start = clock()
        try:
            runner(ns, sources, (qmode, seed), label)
            status = "ok"
        except Exception as e:
            status = "FAILED " + repr(e)[:300]
            print("[run list] " + label + " " + status, flush=True)
            traceback.print_exc()
            try:
                exec(compile(sources["cleanup"], "<run list cleanup after failure>", "exec"), ns)
            except Exception as e2:
                print("[run list] cleanup after the failure also failed", repr(e2)[:200], flush=True)
        finally:
            ns.pop("_NEXT_RUN", None)
        report.append((label, status, (clock() - start) / 60.0))
        if after_run is not None:
            try:
                after_run()
            except Exception as e3:
                print("[run list] after_run failed", repr(e3)[:200], flush=True)
    print("[run list] SUMMARY")
    for label, status, minutes in report:
        print(f"  {label} | {status} | {minutes:.0f} minutes")
    return report
