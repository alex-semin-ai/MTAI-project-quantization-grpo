"""Noise measurement without training for many library cases (step 3 of the plan, widened). Writes into a NEW folder, nothing is overwritten or deleted.
Usage  python run_lib_sweep.py --out DIR [--cases all|name,name,...] [--max-rows N] [--gauss] [--seeds N] [--model DIR] [--archive FILE]
Defaults. model = the 5M start model of the project, archive = the baseline archive of step 1 (about 20,000 rows), CPU.
It calls measure_noise.run, which logs progress and time to DIR/noise_log.txt and writes noise_table.csv, noise_table.md, noise_summary.json and logrho_hist.png."""
import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure_noise as mn  # noqa: E402
import quant_sampler as qs  # noqa: E402
import lib_backends as lb  # noqa: E402

ROOT = HERE.parent
DEFAULT_MODEL = ROOT / "artifacts" / "models" / "gpt2_5m_start"
DEFAULT_ARCHIVE = ROOT / "study_commit1" / "baseline_hs32" / "archive" / "val_archive_001.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="all", help="all, or a comma separated list of names from quant_sampler.NAMED")
    ap.add_argument("--max-rows", type=int, default=800)
    ap.add_argument("--stride", type=int, default=25, help="use every n-th active row of the archive, so the rows come from the whole game")
    ap.add_argument("--gauss", action="store_true", help="also run the Gaussian control of every case (slower)")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--archive", default=str(DEFAULT_ARCHIVE))
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"the folder {out} is not empty. Nothing is overwritten, choose a new folder.")
    cases = qs.LIB_CASES if a.cases == "all" else [c.strip() for c in a.cases.split(",") if c.strip()]
    for c in cases:
        qs.get_config(c)                                          # a clear error for an unknown name
    print("libraries", lb.backend_versions(), "| cases", len(cases), "| rows", a.max_rows, "| gauss", a.gauss, "| out", out, flush=True)
    t0 = time.time()
    mn.run(a.model, a.archive, str(out), configs=tuple(cases), device="cpu", max_rows=a.max_rows, seeds=a.seeds, with_gauss=a.gauss, row_stride=a.stride)
    print(f"finished in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
