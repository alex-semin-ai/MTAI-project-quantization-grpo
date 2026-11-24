"""A progress bar with stages and the logging of CPU, RAM and GPU use, for the notebook cells that run a long job (step 1 baseline, step 3 noise measurement, final validation).
The run cell of the classic notebook has its own, richer display. These three cells had only a text line every 30 seconds, so they get this small monitor.
What it does while the job runs
  a progress bar for the whole job and one line per stage (done, running, waiting), updated in place every few seconds,
  one measurement of the machine every 10 seconds, written to resources.log and resources.csv in the folder of the job (the same files as the run cell writes, so
  analyze_resources.py reads them), taken with diagnose.sample_resources when it exists and with a plain fallback otherwise,
  a log of the stage changes in stages.log.
Nothing here can stop the job. Every error inside a thread is written to stages.log and the thread goes on.
Usage
  mon = Monitor("step 1 baseline", BASE_DIR, ["start verl-agent", "validation rollout", "statistics", "baseline report"], progress_path=BASE_DIR + "/progress.json")
  mon.start()
  mon.set_stage(2, "reading stats.csv")        # moves to a stage by hand
  mon.set_fraction(0.4)                         # the fraction inside the stage
  mon.stop(ok=True)
Pass progress_path of the game manager (progress.json) and the monitor sets the stage 1 and the fraction from the game step itself (phase rollout, step / max_steps)."""
import html as _html
import json
import os
import threading
import time


_ACTIVE = []                  # monitors that run now. A cell that failed leaves its monitor behind, the next monitor stops it


def _now():
    return time.time()


def strip_time_prefix(line):
    """measure_noise.py prints lines like "[  19.4s] stage 1. clean pass". This gives the text after the bracket."""
    line = line.strip()
    if line.startswith("[") and "]" in line:
        return line.split("]", 1)[1].strip()
    return line


def render(title, stages, current, fraction, started, text, resources, done=None, now=None):
    """The HTML of the bar. current is the index of the running stage (len(stages) means all done), fraction is the part of the running stage that is done."""
    now = now or _now()
    n = max(1, len(stages))
    total = min(1.0, (min(current, n) + (fraction if current < n else 0.0)) / n)
    color = "#2e7d32" if done is True else ("#c62828" if done is False else "#4c8bf5")
    rows = []
    for i, s in enumerate(stages):
        if i < current:
            mark, style = "done", "color:#2e7d32"
        elif i == current:
            mark, style = f"running {int(fraction * 100)} percent", "color:#1565c0;font-weight:bold"
        else:
            mark, style = "waiting", "color:#888"
        rows.append(f"<div style='{style}'>{i + 1}. {_html.escape(s)} ({mark})</div>")
    el = int(now - started)
    head = f"<div style='font-family:sans-serif;font-size:13px'><b>{_html.escape(title)}</b> | {int(total * 100)} percent | elapsed {el // 60} min {el % 60} s"
    if done is True:
        head += " | <b style='color:#2e7d32'>finished</b>"
    elif done is False:
        head += " | <b style='color:#c62828'>failed</b>"
    head += "</div>"
    bar = (f"<div style='width:100%;max-width:700px;background:#e0e0e0;height:14px;border-radius:4px;margin:4px 0'>"
           f"<div style='width:{int(total * 100)}%;background:{color};height:14px;border-radius:4px'></div></div>")
    extra = ""
    if text:
        extra += f"<div style='font-family:monospace;font-size:11px;white-space:pre-wrap'>{_html.escape(text[-240:])}</div>"
    if resources:
        extra += f"<div style='font-family:monospace;font-size:11px;color:#555'>{_html.escape(resources[-300:])}</div>"
    return head + bar + "<div style='font-family:sans-serif;font-size:12px'>" + "".join(rows) + "</div>" + extra


class Monitor:
    def __init__(self, title, out_dir, stages, progress_path=None, display_fn=None, resources_fn=None, interval=5.0, resource_interval=10.0):
        self.title, self.out_dir, self.stages = title, out_dir, list(stages)
        self.progress_path = progress_path
        self.interval, self.resource_interval = interval, resource_interval
        self.current, self.fraction, self.text, self.resources = 0, 0.0, "", ""
        self.done = None
        self.started = _now()
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.manual = False                      # set when a stage was chosen by hand, then the progress file no longer moves the stage
        os.makedirs(out_dir, exist_ok=True)
        self.stage_log = os.path.join(out_dir, "stages.log")
        self.res_log = os.path.join(out_dir, "resources.log")
        self.res_csv = os.path.join(out_dir, "resources.csv")
        self.display_fn = display_fn
        self.handle = None
        self.resources_fn = resources_fn
        self.threads = []
        self.last_html = ""

    # ------------------------------------------------------------------ logging
    def log(self, msg):
        try:
            with open(self.stage_log, "a", encoding="utf-8") as f:
                f.write(time.strftime("%H:%M:%S ") + msg + "\n")
        except OSError:
            pass

    # ------------------------------------------------------------------ state
    def set_stage(self, index, text=None):
        with self.lock:
            changed = index != self.current
            self.current, self.fraction, self.manual = index, 0.0, True
            if text is not None:
                self.text = text
        if changed:
            name = self.stages[index] if index < len(self.stages) else "all stages done"
            self.log(f"stage {index + 1} of {len(self.stages)}. {name}")

    def set_fraction(self, fraction, text=None):
        with self.lock:
            self.fraction = max(0.0, min(1.0, float(fraction)))
            if text is not None:
                self.text = text

    def set_text(self, text):
        with self.lock:
            self.text = text

    def _from_progress(self):
        """The game manager writes progress.json. A validation rollout is the stage 1 of a job with the stages [start, rollout, ...]."""
        if not self.progress_path or self.manual:
            return
        try:
            with open(self.progress_path, encoding="utf-8") as f:
                p = json.load(f)
        except (OSError, ValueError):
            return
        phase, step, mx = p.get("phase"), p.get("step") or 0, p.get("max_steps") or 0
        with self.lock:
            if phase == "rollout" and mx:
                if self.current != 1:
                    self.log(f"stage 2 of {len(self.stages)}. {self.stages[1] if len(self.stages) > 1 else 'rollout'}")
                self.current, self.fraction = 1, step / mx
                self.text = f"{p.get('tag')} game step {step} of {mx}, games running {p.get('games_running')}, players alive {p.get('alive')}"
            elif phase == "rollout_done":
                self.fraction = 1.0
                self.text = f"{p.get('tag')} rollout done, {p.get('games')} games, mean stages {p.get('mean_stages')}"

    # ------------------------------------------------------------------ threads
    def _resource_loop(self):
        while not self.stop_event.is_set():
            try:
                stage_name = self.stages[self.current] if self.current < len(self.stages) else "done"
                if self.resources_fn is not None:
                    line, row = self.resources_fn(stage_name, self.current + 1)
                else:
                    line, row = _default_resources(stage_name, self.current + 1)
                self.resources = line
                with open(self.res_log, "a", encoding="utf-8") as f:
                    f.write(time.strftime("%H:%M:%S ") + line + "\n")
                _append_csv(self.res_csv, row)
            except Exception as e:                                  # a sampler that fails must not stop anything
                self.resources = "resource sampler error " + repr(e)[:100]
                self.log("resource sampler error " + repr(e)[:200])
            self.stop_event.wait(self.resource_interval)

    def _display_loop(self):
        while not self.stop_event.is_set():
            self.refresh()
            self.stop_event.wait(self.interval)

    def refresh(self):
        try:
            self._from_progress()
            with self.lock:
                html = render(self.title, self.stages, self.current, self.fraction, self.started, self.text, self.resources, self.done)
            self.last_html = html
            if self.display_fn is not None:
                self.display_fn(html)
        except Exception as e:
            self.log("display error " + repr(e)[:200])

    def start(self):
        if self.display_fn is None:
            try:
                from IPython.display import HTML, display
                handle = display(HTML(""), display_id=True)
                self.display_fn = lambda html: handle.update(HTML(html))
            except Exception:
                self.display_fn = None
        for old in list(_ACTIVE):
            if old is not self:
                old.stop(ok=False)
        _ACTIVE.append(self)
        self.log(f"start {self.title}, {len(self.stages)} stages")
        for target in (self._resource_loop, self._display_loop):
            t = threading.Thread(target=target, daemon=True)
            t.start()
            self.threads.append(t)
        return self

    def stop(self, ok=True):
        with self.lock:
            self.done = bool(ok)
            if ok:
                self.current, self.fraction = len(self.stages), 0.0
        self.stop_event.set()
        if self in _ACTIVE:
            _ACTIVE.remove(self)
        self.refresh()
        self.log("finished" if ok else "failed")


def _default_resources(stage, update):
    """Used when diagnose.py is not importable (a test, another machine)."""
    try:
        import diagnose
        return diagnose.sample_resources(stage, update)
    except Exception:
        pass
    line = f"stage {stage}"
    row = {"time": round(_now(), 1), "stage": stage, "update": update}
    try:
        import psutil
        vm = psutil.virtual_memory()
        line += f" | cpu {psutil.cpu_percent(interval=None):.0f} percent | ram {vm.used / 1e9:.1f} of {vm.total / 1e9:.1f} GB"
        row.update(cpu_percent=psutil.cpu_percent(interval=None), ram_used_gb=round(vm.used / 1e9, 2))
    except Exception:
        pass
    return line, row


def _append_csv(path, row):
    try:
        import resource_monitor
        resource_monitor.append_csv(path, row)
        return
    except Exception:
        pass
    import csv
    flat = {k: v for k, v in row.items() if not isinstance(v, (list, dict))}
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat), lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(flat)
