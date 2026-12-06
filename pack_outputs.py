"""Packs the output of a Kaggle commit into archives that can be downloaded one by one (Kaggle offers only "download all" or one file at a time).
  results_<tag>.zip           the logs, statistics, games.csv, qsampler.jsonl, logrho histograms, TensorBoard files, final validations, the info of the commit and restore_models.py.
                              One top level folder per run, so analyze_study.py works on the extracted folder. Extract it into a folder named after the zip.
  models_<tag>_partNN.zip     the raw checkpoints of verl-agent (the FSDP shards of the actor with the optimizer state and the random states), byte for byte, as the files lay in
                              /kaggle/working/ckpt. The parts are at most PACK_MAX_MB large. A file larger than a part is cut into chunks.
  models_<tag>_manifest.json  every part with its size and sha256, every file with its size and sha256 and the chunks of it.
  restore_models.py           puts the files back and checks every sha256. After it the folder ckpt/<run> is identical to the one of the run and a run can resume from it.
Nothing is deleted except the files that an earlier call of the same tag wrote (the parts and the zips with the same names, so a later call replaces them).
The cell never raises, a failure is printed and the run goes on.
"""
import hashlib
import json
import os
import time
import zipfile

MB = 1024 * 1024
RESTORE_SCRIPT_NAME = "restore_models.py"
CHUNK_NOTE = ".chunk"


def sha256_file(path, block=8 * MB):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def list_files(root):
    out = []
    for d, _dirs, files in os.walk(root):
        for n in files:
            p = os.path.join(d, n)
            out.append((os.path.relpath(p, root).replace(os.sep, "/"), p, os.path.getsize(p)))
    return sorted(out)


def plan_parts(files, limit):
    """files is a list of (relative path, full path, size). Returns a list of parts, a part is a list of entries (entry name, full path, offset, length, file relative path, chunk index or None).
    A file that fits goes whole. A file larger than the limit is cut into chunks of limit bytes. The parts are filled in the order of the files, the next file starts a new part when it does not fit."""
    parts, cur, cur_size = [], [], 0
    slack = 64 * 1024                                      # room for the zip headers of the entries
    for rel, full, size in files:
        if size + slack > limit:
            n = max(1, -(-size // (limit - slack)))
            step = limit - slack
            if cur:
                parts.append(cur)
                cur, cur_size = [], 0
            for k in range(n):
                off = k * step
                ln = min(step, size - off)
                parts.append([(f"{rel}{CHUNK_NOTE}{k:04d}", full, off, ln, rel, k)])
            continue
        if cur and cur_size + size + slack > limit:
            parts.append(cur)
            cur, cur_size = [], 0
        cur.append((rel, full, 0, size, rel, None))
        cur_size += size + slack
    if cur:
        parts.append(cur)
    return parts


def _write_entry(z, name, full, offset, length):
    """Writes length bytes of the file from offset into the zip as a stored entry, in blocks (no big file in memory)."""
    zi = zipfile.ZipInfo(name, date_time=time.localtime(os.path.getmtime(full))[:6])
    zi.compress_type = zipfile.ZIP_STORED
    zi.external_attr = 0o644 << 16
    with open(full, "rb") as src, z.open(zi, "w", force_zip64=True) as dst:
        src.seek(offset)
        left = length
        while left > 0:
            b = src.read(min(8 * MB, left))
            if not b:
                break
            dst.write(b)
            left -= len(b)


def build_model_archives(ckpt_root, out_dir, tag, limit_bytes):
    """Packs everything under ckpt_root into parts of at most limit_bytes. Returns the manifest (also written as models_<tag>_manifest.json)."""
    files = list_files(ckpt_root)
    prefix = f"models_{tag}_part"
    old = [n for n in os.listdir(out_dir) if n.startswith(prefix) and n.endswith(".zip")]
    for n in old:                                           # only the parts that an earlier call of this tag wrote
        os.remove(os.path.join(out_dir, n))
    file_info = {rel: {"size": size, "sha256": sha256_file(full), "chunks": []} for rel, full, size in files}
    parts = plan_parts(files, limit_bytes)
    names = []
    for i, entries in enumerate(parts, start=1):
        name = f"{prefix}{i:02d}.zip"
        names.append(name)
        for e in entries:
            if e[5] is not None:
                file_info[e[4]]["chunks"].append({"entry": e[0], "part": name, "offset": e[2], "length": e[3]})
    embedded = {"tag": tag, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "root_name": os.path.basename(os.path.normpath(ckpt_root)), "n_parts": len(parts),
                "part_names": names, "files": {rel: {"size": v["size"], "sha256": v["sha256"], "chunks": v["chunks"], "part": None} for rel, v in file_info.items()}}
    for name, entries in zip(names, parts):                 # the part of a whole file
        for e in entries:
            if e[5] is None:
                embedded["files"][e[4]]["part"] = name
    for name, entries in zip(names, parts):
        with zipfile.ZipFile(os.path.join(out_dir, name), "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            for e in entries:
                _write_entry(z, e[0], e[1], e[2], e[3])
            z.writestr("MANIFEST.json", json.dumps(embedded))
    manifest = dict(embedded)
    manifest["parts"] = [{"name": n, "size": os.path.getsize(os.path.join(out_dir, n)), "sha256": sha256_file(os.path.join(out_dir, n))} for n in names]
    with open(os.path.join(out_dir, f"models_{tag}_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def build_results_zip(runs_root, out_zip, info, restore_script_text):
    """One zip with every run folder (also the final_ ones) under runs_root, the info of the commit and the restore script. The folders are the top level of the zip."""
    tmp = out_zip + ".tmp"
    n = 0
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
        for rel, full, _size in list_files(runs_root):
            z.write(full, arcname=rel)
            n += 1
        z.writestr("commit_info.json", json.dumps(info, indent=1, default=str))
        z.writestr(RESTORE_SCRIPT_NAME, restore_script_text)
    os.replace(tmp, out_zip)
    return n


def pack_all(work, tag, info, restore_script_text, limit_mb=450, runs_dir=None, ckpt_dir=None, out_dir=None):
    """Makes results_<tag>.zip, models_<tag>_partNN.zip, models_<tag>_manifest.json and restore_models.py in out_dir (default work). Never raises. Returns a dict with what was made."""
    runs_dir = runs_dir or os.path.join(work, "runs")
    ckpt_dir = ckpt_dir or os.path.join(work, "ckpt")
    out_dir = out_dir or work
    made = {"results": None, "models": [], "manifest": None, "errors": []}
    try:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, RESTORE_SCRIPT_NAME), "w", encoding="utf-8") as f:
            f.write(restore_script_text)
    except Exception as e:                                  # noqa: BLE001
        made["errors"].append("restore script " + repr(e)[:200])
    try:
        if os.path.isdir(runs_dir):
            p = os.path.join(out_dir, f"results_{tag}.zip")
            n = build_results_zip(runs_dir, p, info, restore_script_text)
            made["results"] = (p, n, os.path.getsize(p))
        else:
            made["errors"].append(f"no folder {runs_dir}")
    except Exception as e:                                  # noqa: BLE001
        made["errors"].append("results " + repr(e)[:300])
    try:
        if os.path.isdir(ckpt_dir) and list_files(ckpt_dir):
            man = build_model_archives(ckpt_dir, out_dir, tag, int(limit_mb * MB))
            made["models"] = [(x["name"], x["size"]) for x in man["parts"]]
            made["manifest"] = os.path.join(out_dir, f"models_{tag}_manifest.json")
        else:
            made["errors"].append(f"no checkpoint files in {ckpt_dir}")
    except Exception as e:                                  # noqa: BLE001
        made["errors"].append("models " + repr(e)[:300])
    print("[pack] results ", made["results"])
    print("[pack] model parts", made["models"])
    for e in made["errors"]:
        print("[pack] PROBLEM", e)
    return made
