"""Test of pack_outputs.py and restore_models.py on made-up checkpoints. The parts are small (1 MB limit) so that splitting into parts and into chunks of a large file is tested.
Usage  python tests/test_pack_outputs.py"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import pack_outputs as po  # noqa: E402

FAILED = []


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {info}"))
    if not ok:
        FAILED.append(name)


def tree_hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(root).rglob("*") if p.is_file()}


RESTORE = (HERE / "restore_models.py").read_text(encoding="utf-8")
with tempfile.TemporaryDirectory() as d:
    work = Path(d) / "work"
    rng = os.urandom
    for run in ("fast_a_s0", "fast_b_s0"):
        (work / "runs" / run).mkdir(parents=True)
        (work / "runs" / run / "stats.csv").write_text("tag,update\nval,0\n")
        (work / "runs" / run / "games.csv").write_text("g\n")
        for step in (5, 20):
            base = work / "ckpt" / run / f"global_step_{step}" / "actor"
            base.mkdir(parents=True)
            for r in range(2):                                              # a shard per GPU
                (base / f"model_world_size_2_rank_{r}.pt").write_bytes(rng(300_000))
                (base / f"optim_world_size_2_rank_{r}.pt").write_bytes(rng(600_000))
            (base / "huggingface").mkdir()
            (base / "huggingface" / "config.json").write_text('{"a": 1}')
    (work / "ckpt" / "fast_a_s0" / "big.bin").write_bytes(rng(2_500_000))   # larger than a part, must be cut into chunks
    (work / "ckpt" / "fast_a_s0" / "empty.txt").write_bytes(b"")
    (work / "ckpt" / "latest_checkpointed_iteration.txt").write_text("20")
    before = tree_hashes(work / "ckpt")
    made = po.pack_all(str(work), "commit99", {"COMMIT": 99, "RUNS": [["control", 1]]}, RESTORE, limit_mb=1.0)
    check("no errors", not made["errors"], made["errors"])
    parts = [n for n, _s in made["models"]]
    check("several parts were made", len(parts) >= 4, parts)
    check("every part is at most 1 MB plus the manifest", all(s <= 1.0 * po.MB + 20_000 for _n, s in made["models"]), made["models"])
    man = json.load(open(made["manifest"]))
    check("the manifest lists every file with a sha256 and every part with a sha256", len(man["files"]) == len(before) and all(len(f["sha256"]) == 64 for f in man["files"].values()) and len(man["parts"]) == len(parts))
    big = man["files"]["fast_a_s0/big.bin"]
    check("the large file was cut into chunks", len(big["chunks"]) >= 3, big)
    out = Path(d) / "restored"
    out.mkdir()
    r = subprocess.run([sys.executable, str(HERE / "restore_models.py"), str(work), str(out)], capture_output=True, text=True)
    check("restore runs and reports a match", r.returncode == 0 and "matches the manifest" in r.stdout, r.stdout + r.stderr)
    after = tree_hashes(out / "ckpt")
    check("the restored tree is identical byte for byte, also the empty file and the chunked file", after == before, set(before) ^ set(after))
    r2 = subprocess.run([sys.executable, str(HERE / "restore_models.py"), str(work), str(out)], capture_output=True, text=True)
    check("a second restore into the same folder refuses to overwrite", r2.returncode != 0 and "nothing is overwritten" in (r2.stdout + r2.stderr))
    # a damaged part is found, a missing part is found
    bad_dir = Path(d) / "bad"
    bad_dir.mkdir()
    for n in parts:
        (bad_dir / n).write_bytes((work / n).read_bytes())
    victim = bad_dir / parts[1]
    raw = bytearray(victim.read_bytes())
    # flip a byte inside the first stored entry data (after the local header)
    with zipfile.ZipFile(victim) as zz:
        info = zz.infolist()[0]
    pos = info.header_offset + 30 + len(info.filename.encode()) + 20 + 10
    raw[pos] ^= 0xFF
    victim.write_bytes(bytes(raw))
    o2 = Path(d) / "out_bad"
    o2.mkdir()
    r3 = subprocess.run([sys.executable, str(HERE / "restore_models.py"), str(bad_dir), str(o2)], capture_output=True, text=True)
    check("a damaged part is detected", r3.returncode != 0, r3.stdout + r3.stderr)
    (bad_dir / parts[2]).unlink()
    o3 = Path(d) / "out_missing"
    o3.mkdir()
    r4 = subprocess.run([sys.executable, str(HERE / "restore_models.py"), str(bad_dir), str(o3)], capture_output=True, text=True)
    check("a missing part is named", r4.returncode != 0 and parts[2] in (r4.stdout + r4.stderr), r4.stdout + r4.stderr)
    # the results zip
    with zipfile.ZipFile(made["results"][0]) as z:
        names = set(z.namelist())
    check("the results zip has the run folders at the top, the info and the restore script, and no checkpoint", {"fast_a_s0/stats.csv", "fast_b_s0/games.csv", "commit_info.json", "restore_models.py"} <= names and not any("global_step" in n for n in names), sorted(names))
    # a second pack replaces the parts of the same tag and never leaves a stale part
    (work / "ckpt" / "fast_a_s0" / "big.bin").write_bytes(rng(100_000))
    made2 = po.pack_all(str(work), "commit99", {"COMMIT": 99}, RESTORE, limit_mb=1.0)
    left = sorted(n for n in os.listdir(work) if n.startswith("models_commit99_part"))
    check("a second pack leaves exactly the parts of the new manifest", left == sorted(n for n, _s in made2["models"]) and len(left) < len(parts), (left, parts))
    # missing folders do not raise
    empty = Path(d) / "empty_work"
    empty.mkdir()
    made3 = po.pack_all(str(empty), "none", {}, RESTORE)
    check("without runs and checkpoints it reports problems and does not raise", len(made3["errors"]) >= 2 and made3["results"] is None, made3)

print("\nALL PASSED" if not FAILED else f"\n{len(FAILED)} FAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
