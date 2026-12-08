"""Shared helpers: job runner (one process per job, cached results), checks, plan metrics, pickles."""
import multiprocessing as mp
import pickle
import sys
import time

import numpy as np
import pandas as pd

import model as M

TA_COLS = [f"turnaround {s} ({g})" for g in ("all", "urgent", "regular") for s in ("mean", "SD")]


def peak_memory_gb():
    """Peak resident memory of this process so far (ru_maxrss: kB on Linux, bytes on macOS)."""
    import resource
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / 1024 ** 3 if sys.platform == "darwin" else v / 1024 ** 2


def _child(fn, job, max_mem_gb):
    if max_mem_gb:
        try:
            import resource
            lim = int(max_mem_gb * 1024 ** 3)
            resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
        except Exception:
            pass                                             # not enforced on every system (e.g. macOS)
    fn(job)


def _rss_peak_gb(pid):
    """Peak resident memory of a running process from /proc (Linux); None where not available."""
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024 ** 2
    except OSError:
        return None


def run_jobs(fn, jobs, names, cache_of, workers=1, max_mem_gb=None):
    """Run each job in its own process, up to `workers` at a time; jobs whose cache file exists are skipped."""
    ctx = mp.get_context("spawn")
    pending = [(n, j) for n, j in zip(names, jobs) if not cache_of(n).exists()]
    done = [n for n in names if cache_of(n).exists()]
    if done:
        print(f"{len(done)} job(s) already cached")
    running, t_run, peak = {}, time.time(), {}
    while pending or running:
        while pending and len(running) < workers:
            n, j = pending.pop(0)
            p = ctx.Process(target=_child, args=(fn, j, max_mem_gb), daemon=False)
            p.start()
            running[n] = (p, time.time())
        time.sleep(0.5)
        for n, (p, t0) in list(running.items()):
            g = _rss_peak_gb(p.pid)
            if g is not None:
                peak[n] = max(peak.get(n, 0.0), g)
            if not p.is_alive():
                p.join()
                del running[n]
                ok = cache_of(n).exists()
                done.append(n)
                print(f"[{len(done):>3}/{len(names)}] {n}: {'done' if ok else f'FAILED (exit code {p.exitcode})'} in "
                      f"{time.time() - t0:,.1f}s" + (f", peak memory {peak[n]:.2f} GB" if n in peak else "")
                      + f"  (elapsed {time.time() - t_run:,.0f}s)", flush=True)
    return done


def _chk_factory(checks, inst):
    def chk(model, name, ok, note=""):
        checks.append(dict(instance=inst, model=model, check=name,
                           result=ok if isinstance(ok, str) else ("PASS" if ok else "FAIL"), note=note))
    return chk


def _evaluate(d, plans, mdl, chk, label, s, eps=None):
    chk(label, "solve optimal or logged", True if s["status"] == "optimal"
        else f"LOGGED ({s['status']}, gap {s['mip_gap']:.2e})" if s["has_solution"] else f"LOGGED ({s['status']})")
    if not s["has_solution"]:
        return None, None
    tab = M.plan_table(d, plans, mdl)
    for c, ok in M.check_plan(d, plans, tab, mdl, eps=eps).items():
        chk(label, c, ok)
    return M.plan_metrics(tab), tab


def turnaround(tab):
    """Turnaround = delivery day - collection day (TRT); also delivery day - arrival day at the facility."""
    out = {}
    fac = tab.delivery - tab.arrival
    for grp, m in (("all", slice(None)), ("urgent", tab.cls == "U"), ("regular", tab.cls == "R")):
        out[f"turnaround mean ({grp})"] = tab.TRT[m].mean()
        out[f"turnaround SD ({grp})"] = tab.TRT[m].std(ddof=1)
        out[f"delivery - facility arrival mean ({grp})"] = fac[m].mean()
        out[f"delivery - facility arrival SD ({grp})"] = fac[m].std(ddof=1)
    out["total waiting days"] = int(tab.W.sum())
    return out


def _dump(path, obj):
    with open(path.with_suffix(".tmp"), "wb") as fh:
        pickle.dump(obj, fh)
    path.with_suffix(".tmp").replace(path)


def _load(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def sem(x):
    x = pd.Series(x).dropna()
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0

