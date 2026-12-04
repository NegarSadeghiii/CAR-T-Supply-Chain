"""Exploration scan: where is the gap between the two ends of the eps range large?

Gap = ED_minrisk - ED_cap: the E_D of the cheapest plan (Baseline-MinRisk, ties broken by E_D) minus the lowest E_D
that capacity allows (ED_cap). No eps levels are solved.

Fixed: layouts C2 (4, 10, 10) and C3 (4, 4, 10); urgent share 30%; collection days 1..10 (as in Part 1).
Varied: demand 1,000 / 1,500 / 2,000 / 2,500 / 3,000 patients per year (number of patients = demand / 365 x 10,
rounded: 27, 41, 55, 68, 82) and ND 36 / 41 / 46 / 52 / 57 / 63 days; 3 replications each, generated exactly as in
Part 1 (seed 1000 * N + r, regional counts, urgent = first 30% of a random permutation). 180 instances.

Per instance: ED_cap first (3,600 s limit); if it is infeasible the instance is recorded as infeasible and the
other solves are skipped. Otherwise Baseline-MinRisk (its two solves).

Usage
  python run_scan.py --workers 4               # results in results_scan/ (caching and resume)
  python run_scan.py --tables-only             # rebuild scan.csv and summary.csv from the cache
  python figures.py --only S                   # heatmap of the mean gap
"""
import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

import instances as I
import model as M
from run_part2 import peak_memory_gb, run_jobs

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results_scan"
LAYOUTS = ["C2", "C3"]
DEMANDS = [1000, 1500, 2000, 2500, 3000]
ND_LEVELS = [36, 41, 46, 52, 57, 63]
REPS = [1, 2, 3]
URGENT_SHARE = 0.30
COLLECTION_DAYS = 10
TIME_LIMIT = 3600.0
n_patients = lambda demand: int(round(demand / 365 * COLLECTION_DAYS))
KEYS = [(layout, demand, ND, r) for layout in LAYOUTS for demand in DEMANDS for ND in ND_LEVELS for r in REPS]
name_of = lambda k: f"{k[0]}_D{k[1]}_ND{k[2]}_r{k[3]:02d}"


def scan_job(job):
    key, out_dir, solver, time_limit, threads = job
    layout, demand, ND, r = key
    t0 = time.time()
    N = n_patients(demand)
    d = I.make_data(out_dir, ND, N, layout, URGENT_SHARE, r)
    pat = I.patients(out_dir, N, r)
    plans = M.enumerate_plans(d)
    res = M.solve_models(d, plans, solver, time_limit, threads, n_eps=0)
    by = {row["model"]: row for row in res["rows"]}
    cap, mr = by.get("ED_cap (diagnostic)", {}), by.get("Baseline-MinRisk", {})
    if res["set_aside"]:
        status = "infeasible" if cap.get("status") in (None, "infeasible") else f"ED_cap: {cap.get('status')}"
    elif mr.get("status") == "optimal" and cap.get("status") == "optimal":
        status = "optimal"
    else:
        status = f"ED_cap {cap.get('status')}; Baseline-MinRisk {mr.get('status')}"
    ed_mr, ed_cap = mr.get("E_D", np.nan), cap.get("E_D", np.nan)
    row = {"instance": name_of(key), "layout": layout, "lines": str(I.LAYOUTS[layout]), "demand": demand, "ND": ND, "rep": r,
           "N": N, "n_urgent": int((pat["urgent at 30%"] == "U").sum()), "n_plans": len(plans), "status": status,
           "ED_minrisk": ed_mr, "ED_cap": ed_cap, "gap": ed_mr - ed_cap,
           "gap (% of ED_minrisk)": 100 * (ed_mr - ed_cap) / ed_mr if ed_mr and np.isfinite(ed_mr) else np.nan,
           "ED_cap (% of patients)": 100 * ed_cap / N, "ED_minrisk (% of patients)": 100 * ed_mr / N,
           "cost Baseline-MinRisk": mr.get("cost", np.nan),
           **{k: v for k, v in I.facility_loads(pat, I.LAYOUTS[layout], COLLECTION_DAYS).items()},
           "ED_cap status": cap.get("status"), "ED_cap solve (s)": cap.get("solve_s", np.nan), "ED_cap gap": cap.get("mip_gap", np.nan),
           "Baseline-MinRisk status": mr.get("status"), "Baseline-MinRisk solve, both stages (s)": mr.get("solve_s", np.nan),
           "Baseline-MinRisk gap": mr.get("mip_gap", np.nan), "seconds": time.time() - t0, "peak_memory_GB": peak_memory_gb(),
           "checks failed": sum(c["result"] == "FAIL" for c in res["checks"])}
    cache = Path(out_dir) / "_cache" / f"{name_of(key)}.pkl"
    with open(cache.with_suffix(".tmp"), "wb") as fh:
        pickle.dump(dict(row=row, checks=[dict(c, instance=name_of(key)) for c in res["checks"]]), fh)
    cache.with_suffix(".tmp").replace(cache)


def tables(out_dir):
    rows, checks = [], []
    for k in KEYS:
        c = out_dir / "_cache" / f"{name_of(k)}.pkl"
        if c.exists():
            with open(c, "rb") as fh:
                res = pickle.load(fh)
            rows.append(res["row"])
            checks += res["checks"]
    S = pd.DataFrame(rows)
    if S.empty:
        print("no finished instances")
        return
    S.to_csv(out_dir / "scan.csv", index=False)
    pd.DataFrame(checks).to_csv(out_dir / "checks.csv", index=False)
    feas = S[S.status != "infeasible"]
    g = S.groupby(["layout", "demand", "ND"])
    summ = pd.DataFrame({"N": g.N.first(), "replications": g.size(),
                         "infeasible replications": g.status.apply(lambda s: int((s == "infeasible").sum()))})
    fg = feas.groupby(["layout", "demand", "ND"])
    for c in ["gap", "gap (% of ED_minrisk)", "ED_minrisk", "ED_cap", "ED_cap (% of patients)", "ED_minrisk (% of patients)",
              "load busiest facility"]:
        summ[f"mean {c}"] = fg[c].mean()
    summ["mean load busiest facility"] = g["load busiest facility"].mean()
    summ.reset_index().to_csv(out_dir / "summary.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(f"\n{len(S)} of {len(KEYS)} instances -> {out_dir}")
    print("status:", S.status.value_counts().to_dict())
    for layout in LAYOUTS:
        sl = summ.loc[layout]
        gap = sl["mean gap"].unstack("demand")
        inf = sl["infeasible replications"].unstack("demand")
        cell = gap.map(lambda x: "  –  " if pd.isna(x) else f"{x:5.2f}") + inf.map(lambda n: "" if pd.isna(n) or n == 0 else f" ({int(n)}x)")
        print(f"\n{layout} {I.LAYOUTS[layout]}: mean gap ED_minrisk - ED_cap (patients); (kx) = k of 3 replications infeasible")
        print(cell.sort_index(ascending=False).to_string())
        ok = sl["infeasible replications"] == 0
        anyok = sl["infeasible replications"] < sl["replications"]
        largest = pd.DataFrame({"largest demand, all 3 feasible": sl[ok].reset_index().groupby("ND").demand.max(),
                                "largest demand, at least 1 feasible": sl[anyok].reset_index().groupby("ND").demand.max()})
        print(largest.reindex(ND_LEVELS).to_string())
    top = feas.sort_values("gap", ascending=False).head(5)
    print("\nlargest gaps (instances):")
    print(top[["instance", "N", "gap", "gap (% of ED_minrisk)", "ED_minrisk", "ED_cap", "load busiest facility"]]
          .to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print(f"\nrun time: sum over instances {S.seconds.sum():,.0f} s; ED_cap solves {S['ED_cap solve (s)'].sum():,.0f} s, "
          f"Baseline-MinRisk solves {S['Baseline-MinRisk solve, both stages (s)'].sum():,.0f} s; slowest instance "
          f"{S.seconds.max():,.0f} s ({S.loc[S.seconds.idxmax(), 'instance']}); peak memory {S.peak_memory_GB.max():.2f} GB")
    nf = sum(c["result"] == "FAIL" for c in checks)
    print(f"checks: {sum(c['result'] == 'PASS' for c in checks)} PASS, {nf} FAIL"
          + f", {sum(str(c['result']).startswith('LOGGED') for c in checks)} LOGGED")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solver", choices=["highs", "gurobi"], default="highs")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT)
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()
    out_dir = Path(args.out)
    (out_dir / "_cache").mkdir(parents=True, exist_ok=True)
    for demand in DEMANDS:
        I.write_instances(out_dir, n_levels=[n_patients(demand)], reps=REPS)
    if not args.tables_only:
        threads = args.threads if args.threads is not None else (0 if args.workers == 1 else 1)
        t0 = time.time()
        print(f"scan: {len(KEYS)} instances (ED_cap + Baseline-MinRisk), solver {args.solver}, {args.workers} worker(s), "
              f"time limit {args.time_limit:.0f}s -> {out_dir}", flush=True)
        jobs = [(k, str(out_dir), args.solver, args.time_limit, threads) for k in KEYS]
        run_jobs(scan_job, jobs, [name_of(k) for k in KEYS], lambda n: out_dir / "_cache" / f"{n}.pkl", args.workers)
        print(f"wall time of this run: {time.time() - t0:,.0f} s")
    tables(out_dir)


if __name__ == "__main__":
    main()
