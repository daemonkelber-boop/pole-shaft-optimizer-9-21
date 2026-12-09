"""Optimizer run tracker: background runs + tracing + error log.

Why this exists
---------------
The optimizer used to run inside the Streamlit script. When the browser tab is
in the background the websocket can drop; Streamlit keeps a disconnected
session only for ``server.disconnectedSessionTTL`` seconds (default 120), then
cleans it up -- and the run inside it dies with no error shown. Any widget
click during the run also restarted the script and killed the run.

Here each run lives in its own worker thread owned by the server process, not
by a browser session. The page only *watches* it, so switching windows,
reloading, or a session reset no longer stops it. Re-open the page (the URL
carries ``?run=<id>``) or re-upload the same XML to re-attach.

What is traced (``<tmp>/pole_opt_runs/<run id>/``)
-------------------------------------------------
* ``trace.jsonl``  -- one JSON event per line: start, phase changes, progress
  every few seconds, a heartbeat every 15 s (phase, evaluations, designs
  found, best weight, memory RSS, CPU, and WHERE in the code the worker is),
  stall warnings with the worker's full stack, UI attach/detach, finish.
* ``status.json``  -- latest state (rewritten atomically on every heartbeat).
* ``error.log``    -- full traceback if the run raises.
* ``faults.log``   -- (process-wide, in the runs folder) Python stacks of all
  threads on a fatal crash or SIGTERM (container stop / redeploy).

Heartbeats are also printed to stdout with the prefix ``[opt-trace]`` so they
appear in the Streamlit Cloud "Manage app" log even if the container restarts
and /tmp is wiped.

When the server process itself restarts (out of memory, redeploy, app sleep),
every run it owned is gone. On the next start, runs whose status file still
says "running" are marked ``orphaned`` with the last heartbeat kept, so the
log shows how far they got and how much memory they were using.
"""
from __future__ import annotations

import atexit
import faulthandler
import json
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback
import uuid
from typing import Any, Callable, Dict, List, Optional

try:
    import psutil
    _PROC = psutil.Process(os.getpid())
except Exception:                                    # pragma: no cover
    psutil, _PROC = None, None

RUNS_DIR = os.path.join(tempfile.gettempdir(), "pole_opt_runs")
HEARTBEAT_S = 15.0           # heartbeat / status.json interval
PROGRESS_TRACE_S = 5.0       # min interval between 'progress' trace events
STALL_S = 120.0              # no progress callback for this long -> stall event + stack
KEEP_RUNS = 25               # run folders kept on disk (oldest removed)
_REPO = os.path.dirname(os.path.abspath(__file__))

_LOCK = threading.RLock()
_RUNS: Dict[str, "Run"] = {}          # this process's runs (in memory)
_PROCESS_STARTED = time.time()


# ───────────────────────── helpers ─────────────────────────
def _mem() -> dict:
    if _PROC is None:
        return {}
    try:
        mi = _PROC.memory_info()
        out = {"rss_mb": round(mi.rss / 2**20, 1)}
        vm = psutil.virtual_memory()
        out["sys_avail_mb"] = round(vm.available / 2**20, 0)
        out["cpu_pct"] = _PROC.cpu_percent(interval=None)
        return out
    except Exception:
        return {}


def _atomic_json(path: str, obj: dict):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, default=str, indent=1)
    os.replace(tmp, path)


def _where(thread: Optional[threading.Thread], full: bool = False) -> Any:
    """Where the worker thread is right now.

    full=False: compact chain of this repo's frames, outermost first,
    e.g. 'optimizer.py:1133 run > optimizer.py:1100 _search > ...'.
    full=True : the complete formatted stack (list of lines)."""
    if thread is None or thread.ident is None:
        return None
    fr = sys._current_frames().get(thread.ident)
    if fr is None:
        return None
    stack = traceback.extract_stack(fr)
    if full:
        return traceback.format_list(stack)
    mine = [s for s in stack if s.filename.startswith(_REPO)
            and not s.filename.endswith("run_tracker.py")]
    return " > ".join(f"{os.path.basename(s.filename)}:{s.lineno} {s.name}" for s in mine[-6:])


def _say(msg: str):
    try:
        print(f"[opt-trace] {msg}", flush=True)
    except Exception:
        pass


# ───────────────────────── run object ─────────────────────────
class Run:
    def __init__(self, label: str, meta: dict):
        self.id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        self.label = label
        self.meta = meta                     # file, w_base, file_name, time_limit_s ...
        self.dir = os.path.join(RUNS_DIR, self.id)
        os.makedirs(self.dir, exist_ok=True)
        self.started = time.time()
        self.ended: Optional[float] = None
        self.status = "starting"             # starting/running/done/stopped/error/orphaned
        self.phase = "Starting"
        self.frac = 0.0
        self.msg = ""
        self.opt = None                      # Optimizer instance (set once built)
        self.result: Optional[dict] = None   # dict(res, C, log, file, w_base) when done
        self.error: Optional[str] = None
        self.tb: Optional[str] = None
        self.thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.last_progress = time.time()
        self._last_trace = 0.0
        self._stall_reported = 0.0
        self.peak_rss = 0.0
        self.sessions: List[str] = []        # browser sessions that attached
        self.collected_by: List[str] = []    # sessions that already took the result
        self._fh = open(os.path.join(self.dir, "trace.jsonl"), "a", encoding="utf-8", buffering=1)

    # ---- trace ----
    def trace(self, event: str, **kw):
        rec = {"t": time.strftime("%H:%M:%S"), "elapsed_s": round(time.time() - self.started, 1),
               "event": event, "phase": self.phase}
        rec.update(kw)
        try:
            with _LOCK:
                self._fh.write(json.dumps(rec, default=str) + "\n")
        except Exception:
            pass

    def snapshot(self) -> dict:
        o = self.opt
        m = _mem()
        if m.get("rss_mb"):
            self.peak_rss = max(self.peak_rss, m["rss_mb"])
        best = getattr(o, "best_weight", float("inf")) if o is not None else float("inf")
        return dict(
            id=self.id, label=self.label, status=self.status, phase=self.phase,
            frac=round(self.frac, 4), msg=self.msg, pid=os.getpid(),
            started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.started)),
            elapsed_s=round((self.ended or time.time()) - self.started, 1),
            n_evals=getattr(o, "n_evals", 0) if o is not None else 0,
            n_found=len(getattr(o, "found", {}) or {}) if o is not None else 0,
            log_rows=len(getattr(o, "log", []) or []) if o is not None else 0,
            best_weight=None if best == float("inf") else round(best, 1),
            since_progress_s=round(time.time() - self.last_progress, 1),
            peak_rss_mb=self.peak_rss, error=self.error,
            file_name=self.meta.get("file_name"), sessions=list(self.sessions),
            **m)

    def write_status(self, **extra):
        s = self.snapshot()
        s.update(extra)
        try:
            _atomic_json(os.path.join(self.dir, "status.json"), s)
        except Exception:
            pass
        return s

    # ---- progress callback handed to the Optimizer ----
    def progress(self, f: float, m: str):
        now = time.time()
        self.frac, self.msg, self.last_progress = f, m, now
        o = self.opt
        ph = getattr(o, "phase", None) if o is not None else None
        if ph and ph != self.phase:
            self.phase = ph
            self.trace("phase", msg=m)
            _say(f"{self.id} phase -> {ph}")
        if now - self._last_trace >= PROGRESS_TRACE_S:
            self._last_trace = now
            self.trace("progress", frac=round(f, 4), msg=m,
                       n_evals=getattr(o, "n_evals", None) if o is not None else None)

    @property
    def alive(self) -> bool:
        return self.thread is not None and self.thread.is_alive()


# ───────────────────────── worker + heartbeat ─────────────────────────
def _worker(run: Run, factory: Callable[[Run], Any], finish: Callable[[Run, Any, Any], dict]):
    run.status = "running"
    run.trace("worker_start", thread=threading.current_thread().name, **_mem())
    _say(f"{run.id} started ({run.label})")
    try:
        opt = factory(run)                   # Optimizer(...) -- baseline analysis runs here
        run.opt = opt
        opt.stop_check = run.stop_event.is_set
        run.trace("optimizer_built", screen_cases=[str(c) for c in getattr(opt, "screen_cases", [])])
        res = opt.run()
        run.result = finish(run, opt, res)
        run.status = "stopped" if run.stop_event.is_set() else "done"
        run.trace("finished", status=run.status, n_evals=res.get("n_evals"),
                  truncated=res.get("truncated"), trunc_reason=res.get("trunc_reason"),
                  winner_weight=getattr(res.get("winner"), "weight", None), **_mem())
        _say(f"{run.id} finished: {run.status}")
    except BaseException as e:               # noqa: BLE001 -- we want MemoryError etc. too
        run.status = "error"
        run.error = f"{type(e).__name__}: {e}"
        run.tb = traceback.format_exc()
        tbx = [f for f in traceback.extract_tb(e.__traceback__)
               if not f.filename.endswith("run_tracker.py")]
        where = " > ".join(f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in tbx[-6:])
        run.trace("error", error=run.error, where=where, **_mem())
        try:
            with open(os.path.join(run.dir, "error.log"), "w", encoding="utf-8") as f:
                f.write(f"Run {run.id}  ({run.label})\n")
                f.write(f"Phase: {run.phase}\nLast progress: {run.msg}\n")
                f.write(f"Elapsed: {time.time() - run.started:.1f} s\n")
                f.write(json.dumps(_mem()) + "\n\n")
                f.write(run.tb)
        except Exception:
            pass
        _say(f"{run.id} ERROR {run.error}\n{run.tb}")
    finally:
        run.ended = time.time()
        run.write_status()


def _heartbeat(run: Run):
    while True:
        time.sleep(HEARTBEAT_S)
        if run.thread is None:
            continue
        if not run.alive:
            break
        s = run.write_status()
        where = _where(run.thread)
        run.trace("heartbeat", n_evals=s["n_evals"], n_found=s["n_found"], log_rows=s["log_rows"],
                  best_weight=s["best_weight"], rss_mb=s.get("rss_mb"),
                  sys_avail_mb=s.get("sys_avail_mb"), cpu_pct=s.get("cpu_pct"),
                  since_progress_s=s["since_progress_s"], where=where)
        _say(f"{run.id} hb {s['elapsed_s'] / 60:.1f} min | {run.phase} | evals {s['n_evals']:,} | "
             f"found {s['n_found']:,} | rss {s.get('rss_mb')} MB | where {where}")
        idle = time.time() - run.last_progress
        if idle >= STALL_S and time.time() - run._stall_reported >= 300:
            run._stall_reported = time.time()
            stack = _where(run.thread, full=True)
            run.trace("stall", idle_s=round(idle, 1), stack=stack)
            _say(f"{run.id} STALL {idle:.0f} s without progress at {where}")


# ───────────────────────── public API ─────────────────────────
def start(label: str, meta: dict, factory: Callable[[Run], Any],
          finish: Callable[[Run, Any, Any], dict], settings: Optional[dict] = None) -> Run:
    """Start a run in a background thread.

    factory(run) -> Optimizer, built with ``run.progress`` as its progress
    callback. finish(run, opt, res) -> the result dict stored for the UI."""
    _init_process()
    run = Run(label, meta)
    with _LOCK:
        _RUNS[run.id] = run
    run.trace("created", label=label, settings=settings or {}, **_mem())
    run.thread = threading.Thread(target=_worker, args=(run, factory, finish),
                                  name=f"opt-{run.id}", daemon=True)
    hb = threading.Thread(target=_heartbeat, args=(run,), name=f"hb-{run.id}", daemon=True)
    run.write_status()
    run.thread.start()
    hb.start()
    _prune()
    return run


def get(run_id: Optional[str]) -> Optional[Run]:
    if not run_id:
        return None
    with _LOCK:
        return _RUNS.get(run_id)


def runs_for_file(path: str) -> List[Run]:
    with _LOCK:
        rs = [r for r in _RUNS.values() if r.meta.get("file") == path]
    return sorted(rs, key=lambda r: r.started, reverse=True)


def active_runs() -> List[Run]:
    with _LOCK:
        return [r for r in _RUNS.values() if r.alive]


def stop(run_id: str):
    r = get(run_id)
    if r is not None and r.alive:
        r.stop_event.set()
        r.trace("stop_requested")


def note_session(run: Run, session_id: Optional[str]):
    """Record which browser session is watching. A new session on a running
    run means the page was reloaded or the old session was reset."""
    if not session_id or session_id in run.sessions:
        return
    first = not run.sessions
    run.sessions.append(session_id)
    run.trace("ui_attached", session=session_id[:8],
              note="original session" if first else "RE-ATTACHED from a new browser session "
                                                     "(page reload or session reset)")


def history() -> List[dict]:
    """All runs on disk (this process and earlier ones), newest first."""
    _init_process()
    out = []
    if not os.path.isdir(RUNS_DIR):
        return out
    for d in sorted(os.listdir(RUNS_DIR), reverse=True):
        p = os.path.join(RUNS_DIR, d, "status.json")
        r = get(d)
        if r is not None:
            out.append(r.snapshot())
        elif os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as f:
                    out.append(json.load(f))
            except Exception:
                pass
    return out


def read_trace(run_id: str, last: int = 500) -> List[dict]:
    p = os.path.join(RUNS_DIR, run_id, "trace.jsonl")
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        lines = f.readlines()[-last:]
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except Exception:
            pass
    return out


def file_bytes(run_id: str, name: str) -> Optional[bytes]:
    p = os.path.join(RUNS_DIR, run_id, name)
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        return f.read()


def faults_log() -> Optional[str]:
    p = os.path.join(RUNS_DIR, "faults.log")
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return None
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.read()[-20000:]


def process_info() -> dict:
    return dict(pid=os.getpid(),
                started=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(_PROCESS_STARTED)),
                uptime_min=round((time.time() - _PROCESS_STARTED) / 60, 1), **_mem())


# ───────────────────────── process-level setup ─────────────────────────
_INIT_DONE = False
_FAULT_FH = None


def _init_process():
    """Once per server process: fault handler, orphan detection, exit hook."""
    global _INIT_DONE, _FAULT_FH
    with _LOCK:
        if _INIT_DONE:
            return
        _INIT_DONE = True
        os.makedirs(RUNS_DIR, exist_ok=True)
        try:
            _FAULT_FH = open(os.path.join(RUNS_DIR, "faults.log"), "a", encoding="utf-8")
            _FAULT_FH.write(f"\n=== process {os.getpid()} started "
                            f"{time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
            _FAULT_FH.flush()
            faulthandler.enable(file=_FAULT_FH, all_threads=True)
            if hasattr(faulthandler, "register") and hasattr(signal, "SIGTERM"):
                # dump every thread's stack when the container is told to stop,
                # then let the normal handler run
                faulthandler.register(signal.SIGTERM, file=_FAULT_FH, all_threads=True, chain=True)
        except Exception:
            pass
        # runs left "running" by a previous process -> orphaned
        for d in os.listdir(RUNS_DIR):
            p = os.path.join(RUNS_DIR, d, "status.json")
            if not os.path.exists(p):
                continue
            try:
                with open(p, encoding="utf-8") as f:
                    s = json.load(f)
                if s.get("status") in ("running", "starting") and s.get("pid") != os.getpid():
                    s["status"] = "orphaned"
                    s["error"] = ("server process restarted while this run was going "
                                  "(out of memory, redeploy, or app sleep/reboot). Last "
                                  f"heartbeat: phase '{s.get('phase')}', {s.get('n_evals', 0):,} "
                                  f"evaluations, RSS {s.get('rss_mb')} MB "
                                  f"(peak {s.get('peak_rss_mb')} MB).")
                    _atomic_json(p, s)
                    with open(os.path.join(RUNS_DIR, d, "trace.jsonl"), "a", encoding="utf-8") as f:
                        f.write(json.dumps({"t": time.strftime("%H:%M:%S"), "event": "orphaned",
                                            "note": s["error"]}) + "\n")
                    _say(f"{d} ORPHANED -- {s['error']}")
            except Exception:
                pass
        atexit.register(_on_exit)
        _say(f"tracker ready, pid {os.getpid()}, runs dir {RUNS_DIR}")


def _on_exit():
    for r in list(_RUNS.values()):
        if r.alive:
            r.trace("process_exit", note="server process exiting while the run was going", **_mem())
            r.write_status(status="orphaned", error="server process exited during the run")


def _prune():
    try:
        ds = sorted(d for d in os.listdir(RUNS_DIR) if os.path.isdir(os.path.join(RUNS_DIR, d)))
        for d in ds[:-KEEP_RUNS]:
            if get(d) is None or not get(d).alive:
                shutil.rmtree(os.path.join(RUNS_DIR, d), ignore_errors=True)
    except Exception:
        pass
