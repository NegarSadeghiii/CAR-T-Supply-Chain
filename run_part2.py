"""Part 2: Latin hypercube sample over published ranges (epsilon-constraint model, same models as Part 1).

Inputs, one LHS dimension each (scipy.stats.qmc.LatinHypercube, fixed seed):
  ND               integer 36..63
  urgent share     0.10..0.30
  demand           1,000..3,000 patients/year
  arrival period   integer 10..90 days (Poisson arrivals on every day at demand / 365 per day)
  lines            one of {4, 10, 31} for Philadelphia, Houston and Los Angeles, drawn independently
                   (each LHS dimension mapped to three equal bins)
Hospitals are drawn with the same regional shares as before (East 0.60, Central 0.13, West 0.27; demand weights
within a region); the urgent patients are the first round(share * N) of a random permutation.

Per instance: the helper solve ED_cap first; if it is infeasible the instance is set aside. Otherwise
Baseline-MinRisk and PatientAware at 5 eps values from ED_minrisk down to ED_cap. Baseline-FIFO is left out
(its model grows with the square of the number of patients); --with-fifo adds it back.
Time limit 3,600 s per solve; status and gap are recorded.

The design always has DESIGN_SIZE points; --n K runs the first K of them, so smaller and larger runs share their
first instances.

Usage
  python run_part2.py --count-only --pilot 20      # sizes only, no solving
  python run_part2.py --pilot 20                   # first 20 instances, stops if one takes > 10 minutes
  python run_part2.py --n 500 --workers 4          # full run (caching and resume)
"""
import argparse
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

import instances as I
import model as M

ROOT = Path(__file__).resolve().parent
DESIGN_SIZE = 500
LHS_SEED = 20261130
INSTANCE_SEED0 = 200_000             # patients of design point i use seed INSTANCE_SEED0 + i
TIME_LIMIT = 3600.0
LINE_CHOICES = (4, 10, 31)
FACILITY_NAMES = ["Philadelphia", "Houston", "Los Angeles"]


# ----------------------------------------------------------------------------------------------------------------
# Design
# ----------------------------------------------------------------------------------------------------------------
def design(n=DESIGN_SIZE):
    u = qmc.LatinHypercube(d=7, seed=LHS_SEED).random(n)
    bin3 = lambda x: LINE_CHOICES[min(int(x * 3), 2)]
    rows = []
    for i, x in enumerate(u, start=1):
        rows.append({"instance": f"LHS{i:03d}", "i": i, "seed": INSTANCE_SEED0 + i,
                     "ND": min(36 + int(x[0] * 28), 63),
                     "urgent_share": 0.10 + 0.20 * x[1],
                     "demand": 1000 + 2000 * x[2],
                     "arrival_days": min(10 + int(x[3] * 81), 90),
                     "lines_Philadelphia": bin3(x[4]), "lines_Houston": bin3(x[5]), "lines_Los Angeles": bin3(x[6])})
    return pd.DataFrame(rows)


def build_instance(row):
    D = int(row["arrival_days"])
    pat = I.generate_poisson(D, I.daily_rates(D, row["demand"]), row["urgent_share"], int(row["seed"]))
    lines = tuple(int(row[f"lines_{f}"]) for f in FACILITY_NAMES)
    d = I.make_data_continuous(pat, int(row["ND"]), lines)
    return pat, d, lines


def instance_info(row, pat, d, lines, plans):
    info = {k: row[k] for k in ["instance", "i", "seed", "ND", "urgent_share", "demand", "arrival_days",
                                "lines_Philadelphia", "lines_Houston", "lines_Los Angeles"]}
    info.update({"N": len(pat), "n_urgent": int((pat["class"] == "U").sum()) if len(pat) else 0, "NT": d["NT"],
                 "n_plans": len(plans), **I.facility_loads(pat, lines, int(row["arrival_days"]))})
    return info


# ----------------------------------------------------------------------------------------------------------------
# One instance, in its own process (shared with run_part3.py)
# ----------------------------------------------------------------------------------------------------------------
def peak_memory_gb():
    """Peak resident memory of this process so far (ru_maxrss: kB on Linux, bytes on macOS)."""
    import resource
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / 1024 ** 3 if sys.platform == "darwin" else v / 1024 ** 2


def solve_and_cache(info, d, plans, cache, solver, time_limit, threads, with_fifo=False, extra_rows=None):
    t0 = time.time()
    log = lambda msg: print(f"  [{info['instance']}] {msg.strip()}", flush=True)
    log(f"N {info['N']}, {info['n_plans']:,} plans, NT {d['NT']}: solving")
    res = M.solve_models(d, plans, solver, time_limit, threads, with_fifo=with_fifo, prune_fifo=True, log=log)
    info.update(set_aside=res["set_aside"], set_aside_reason=res["reason"], seconds=time.time() - t0,
                peak_memory_GB=peak_memory_gb(), with_fifo=with_fifo,
                n_fifo_constraints=next((r["n_fifo_constraints"] for r in res["rows"] if r["model"] == "Baseline-FIFO"), np.nan))
    for r in res["rows"]:
        r.update({k: v for k, v in info.items() if k not in ("seconds",)}, **(extra_rows or {}))
    for c in res["checks"]:
        c["instance"] = info["instance"]
    out = dict(info=info, rows=res["rows"], checks=res["checks"],
               plans=res["plans"].assign(instance=info["instance"]) if len(res["plans"]) else res["plans"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(out, fh)
    os.replace(tmp, cache)
    return out


def part2_job(job):
    row, out_dir, solver, time_limit, threads, with_fifo = job
    pat, d, lines = build_instance(row)
    plans = M.enumerate_plans(d)
    info = instance_info(row, pat, d, lines, plans)
    solve_and_cache(info, d, plans, Path(out_dir) / "_cache" / f"{row['instance']}.pkl", solver, time_limit, threads,
                    with_fifo=with_fifo)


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


def run_jobs(fn, jobs, names, cache_of, workers=1, stop_after_s=None, max_mem_gb=None):
    """Run each job in its own process, up to `workers` at a time. A job whose wall time exceeds stop_after_s
    stops the whole run (all running jobs are terminated). Returns (finished names, stopped name or None)."""
    ctx = mp.get_context("spawn")
    pending = [(n, j) for n, j in zip(names, jobs) if not cache_of(n).exists()]
    done = [n for n in names if cache_of(n).exists()]
    if done:
        print(f"{len(done)} instance(s) already cached")
    running, t_run, peak = {}, time.time(), {}
    while pending or running:
        while pending and len(running) < workers:
            n, j = pending.pop(0)
            p = ctx.Process(target=_child, args=(fn, j, max_mem_gb), daemon=False)
            p.start()
            running[n] = (p, time.time())
        time.sleep(0.5)
        for n, (p, t0) in list(running.items()):
            el = time.time() - t0
            g = _rss_peak_gb(p.pid)
            if g is not None:
                peak[n] = max(peak.get(n, 0.0), g)
            if not p.is_alive():
                p.join()
                del running[n]
                ok = cache_of(n).exists()
                done.append(n)
                print(f"[{len(done):>3}/{len(names)}] {n}: {'done' if ok else f'FAILED (exit code {p.exitcode})'} in "
                      f"{el:,.1f}s" + (f", peak memory {peak[n]:.2f} GB" if n in peak else "")
                      + f"  (elapsed {time.time() - t_run:,.0f}s)", flush=True)
            elif stop_after_s and el > stop_after_s:
                print(f"\nSTOP: {n} has run for {el / 60:.1f} minutes (> {stop_after_s / 60:.0f}); terminating the run"
                      + (f" (peak memory so far {peak[n]:.2f} GB)" if n in peak else ""), flush=True)
                for q, _ in running.values():
                    q.terminate()
                for q, _ in running.values():
                    q.join()
                return done, n
    return done, None


# ----------------------------------------------------------------------------------------------------------------
# Outputs
# ----------------------------------------------------------------------------------------------------------------
RUN_COLS = ["instance", "ND", "urgent_share", "demand", "arrival_days", "lines_Philadelphia", "lines_Houston",
            "lines_Los Angeles", "N", "n_urgent", "load overall", "load m1 Philadelphia", "load m2 Houston",
            "load m3 Los Angeles", "load busiest facility", "model", "eps", "eps_step", "ED_minrisk", "ED_cap",
            "status", "objective", "best_bound", "mip_gap", "cost", "E_D", "E_U",
            "extra cost vs MinRisk (USD)", "extra cost vs MinRisk (%)", "E_D reduction vs MinRisk",
            "E_D reduction vs MinRisk (%)", "cost per protected patient (USD)", "mean wait urgent", "max wait urgent",
            "mean wait regular", "max wait regular", "non-nearest assignments", "max TRT", "solve_s", "C* (stage a)",
            "stage a gap", "n_plans", "n_fifo_constraints", "NT", "seed"]


def instance_table(results):
    rows = []
    for res in results:
        info, by = dict(res["info"]), {r["model"]: r for r in res["rows"]}
        strict = next((r for r in res["rows"] if r.get("eps_step") == M.N_EPS), {})
        mid = next((r for r in res["rows"] if r.get("eps_step") == 3), {})
        info.update({"E_D Baseline-FIFO": by.get("Baseline-FIFO", {}).get("E_D", np.nan),
                     "E_D Baseline-MinRisk": by.get("Baseline-MinRisk", {}).get("E_D", np.nan),
                     "ED_cap": by.get("ED_cap (diagnostic)", {}).get("E_D", np.nan),
                     "cost Baseline-MinRisk": by.get("Baseline-MinRisk", {}).get("cost", np.nan),
                     "E_D reduction at strictest eps": strict.get("E_D reduction vs MinRisk", np.nan),
                     "E_D reduction at strictest eps (%)": strict.get("E_D reduction vs MinRisk (%)", np.nan),
                     "E_D reduction at 50% level": mid.get("E_D reduction vs MinRisk", np.nan),
                     "E_D reduction at 50% level (%)": mid.get("E_D reduction vs MinRisk (%)", np.nan),
                     "extra cost at strictest eps (%)": strict.get("extra cost vs MinRisk (%)", np.nan),
                     "solves not optimal": sum(r["status"] != "optimal" for r in res["rows"]),
                     "max solve time (s)": max((r["solve_s"] for r in res["rows"]), default=np.nan)})
        rows.append(info)
    return pd.DataFrame(rows)


def write_outputs(results, out_dir):
    ALL = pd.DataFrame([r for res in results for r in res["rows"]]).reindex(columns=RUN_COLS)
    ALL.to_csv(out_dir / "all_runs.csv", index=False)
    INST = instance_table(results)
    INST.to_csv(out_dir / "instances.csv", index=False)
    CHK = pd.DataFrame([c for res in results for c in res["checks"]], columns=["instance", "model", "check", "result", "note"])
    CHK.to_csv(out_dir / "checks.csv", index=False)
    plans = [res["plans"] for res in results if len(res["plans"])]
    if plans:
        pd.concat(plans, ignore_index=True).to_csv(out_dir / "all_plans.csv.gz", index=False, compression="gzip")
    return ALL, INST, CHK


def print_checks(CHK):
    res_type = CHK.result.where(~CHK.result.str.startswith("LOGGED"), "LOGGED")
    if len(CHK):
        print(CHK.assign(r=res_type).groupby(["check", "r"]).size().unstack(fill_value=0).to_string())
    bad = CHK[CHK.result == "FAIL"]
    print(f"\n{len(bad)} FAIL, {int((res_type == 'LOGGED').sum())} LOGGED, {int((CHK.result == 'PASS').sum())} PASS")
    if len(bad):
        print(bad.to_string(index=False))


def load_cached(names, cache_of):
    out = []
    for n in names:
        if cache_of(n).exists():
            with open(cache_of(n), "rb") as fh:
                out.append(pickle.load(fh))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", type=int, metavar="N", help="pilot: run the first N instances (results_part2_pilot/)")
    g.add_argument("--n", type=int, metavar="K", help=f"full run: the first K of the {DESIGN_SIZE} design points (results_part2/)")
    ap.add_argument("--solver", choices=["highs", "gurobi"], default="highs")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, help="solver threads per solve (default: solver default with 1 worker, 1 otherwise)")
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT)
    ap.add_argument("--with-fifo", action="store_true", help="also build and solve Baseline-FIFO (off by default)")
    ap.add_argument("--stop-after-min", type=float, help="stop the run if one instance takes longer (default 10 for --pilot)")
    ap.add_argument("--max-mem-gb", type=float, help="memory cap per instance process (Linux only)")
    ap.add_argument("--count-only", action="store_true", help="instance sizes only, no solving")
    ap.add_argument("--out", help="output folder")
    ap.add_argument("--tables-only", action="store_true", help="rebuild the outputs from the cache, no solving")
    args = ap.parse_args()

    K = args.pilot if args.pilot else args.n
    if K > DESIGN_SIZE:
        sys.exit(f"at most {DESIGN_SIZE} design points (change DESIGN_SIZE to sample more)")
    out_dir = Path(args.out) if args.out else ROOT / ("results_part2_pilot" if args.pilot else "results_part2")
    (out_dir / "_cache").mkdir(parents=True, exist_ok=True)
    des = design().head(K)
    des.to_csv(out_dir / "design.csv", index=False)
    names = list(des.instance)
    cache_of = lambda n: out_dir / "_cache" / f"{n}.pkl"

    if args.count_only:
        rows = []
        for _, row in des.iterrows():
            pat, d, lines = build_instance(row)
            plans = M.enumerate_plans(d)
            by_pm = {}
            for k in plans:
                by_pm.setdefault((k[0], k[1]), []).append(k)
            n_fifo = sum(1 for _ in M.fifo_pairs(d, by_pm))
            rows.append({**instance_info(row, pat, d, lines, plans), "FIFO constraints (pruned)": n_fifo})
        T = pd.DataFrame(rows)
        T.to_csv(out_dir / "sizes.csv", index=False)
        pd.set_option("display.width", 250, "display.max_columns", 30)
        print(T[["instance", "ND", "arrival_days", "demand", "N", "n_plans", "FIFO constraints (pruned)", "lines_Philadelphia",
                 "lines_Houston", "lines_Los Angeles", "load busiest facility"]].to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
        return

    if not args.tables_only:
        threads = args.threads if args.threads is not None else (0 if args.workers == 1 else 1)
        stop = (args.stop_after_min if args.stop_after_min is not None else (10 if args.pilot else None))
        print(f"Part 2: {K} instances, solver {args.solver}, {args.workers} worker(s), time limit {args.time_limit:.0f}s, "
              f"Baseline-FIFO {'on' if args.with_fifo else 'off'}"
              + (f", stop if one instance takes > {stop:g} min" if stop else "") + f" -> {out_dir}", flush=True)
        jobs = [(row.to_dict(), str(out_dir), args.solver, args.time_limit, threads, args.with_fifo)
                for _, row in des.iterrows()]
        done, stopped = run_jobs(part2_job, jobs, names, cache_of, args.workers, stop * 60 if stop else None, args.max_mem_gb)
    else:
        stopped = None
    results = load_cached(names, cache_of)
    if not results:
        print("no finished instances")
        return
    ALL, INST, CHK = write_outputs(results, out_dir)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(f"\n{'=' * 100}\n{len(results)} of {K} instances finished -> {out_dir}")
    print(INST[["instance", "N", "ND", "arrival_days", "lines_Philadelphia", "lines_Houston", "lines_Los Angeles",
                "load busiest facility", "set_aside", "seconds", "peak_memory_GB", "solves not optimal",
                "E_D reduction at strictest eps (%)"]].to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    big = INST.loc[INST.N.idxmax()]
    print(f"\nrun time per instance: mean {INST.seconds.mean():,.1f}s, median {INST.seconds.median():,.1f}s, "
          f"max {INST.seconds.max():,.1f}s ({INST.loc[INST.seconds.idxmax(), 'instance']})")
    typ = ALL.model.where(~ALL.model.str.startswith("PatientAware"), "PatientAware (each eps level)")
    per_model = ALL.assign(model_type=typ).groupby("model_type").solve_s.agg(["count", "mean", "median", "max"])
    per_model.to_csv(out_dir / "run_time_per_model.csv")
    print("\nrun time per model (s; Baseline-MinRisk = both of its solves):")
    print(per_model.to_string(float_format=lambda x: f"{x:,.1f}"))
    print(f"\nlargest instance: {big.instance} with N = {big.N} patients ({big.n_plans:,} plans), {big.seconds:,.1f}s, "
          f"peak memory {big.peak_memory_GB:.2f} GB")
    print(f"peak memory over all instances: {INST.peak_memory_GB.max():.2f} GB "
          f"({INST.loc[INST.peak_memory_GB.idxmax(), 'instance']})")
    print(f"set aside: {int(INST.set_aside.sum())} of {len(INST)} ({100 * INST.set_aside.mean():.0f}%)"
          + ("" if not INST.set_aside.any() else "  reasons: " + "; ".join(INST[INST.set_aside].set_aside_reason.unique())))
    nopt = ALL[ALL.status.notna() & (ALL.status != "optimal")]
    if len(nopt):
        print(f"\n{len(nopt)} solves not optimal:")
        print(nopt[["instance", "model", "status", "mip_gap", "solve_s"]].to_string(index=False))
    print("\nCHECKS (checks.csv)")
    print_checks(CHK)
    if stopped:
        print(f"\nRun stopped: {stopped} exceeded the per-instance limit; instances after it were not run.")


if __name__ == "__main__":
    main()
