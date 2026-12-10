"""E_UR table for the capacity check: expected patients who arrived regular and are urgent (not ineligible) on their
delivery day, E_UR = sum over regular patients of pi[R, TRT, U] (the same Markov chain as r^D), next to E_D and total
cost, at the worst-case Baseline (k = 0) and every worst-case PatientAware point (each k and the floor).

E_UR is read from the cached solves of run_capacity_check.py. Solves made before E_UR was recorded do not have it (the
cache keeps no per-patient plans); --resolve solves those points again in a separate folder (<out>/eur_resolve/, the
existing results are not touched), with the same eps and two steps, and reports whether E_D and the cost match the
cached point (a re-solve can return another plan with the same cost and E_D, whose E_UR can differ).

Usage
  python run_eur_table.py --nd 63 --totals 14 18                        # from the cache only
  python run_eur_table.py --nd 63 --totals 14 18 --resolve --workers 4  # re-solve points without E_UR (Gurobi)
Outputs: <out>/<capacity check folder>/eur_table.csv (default results/capacity_check_nd63/ for ND 63).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import run_capacity_check as C
import run_experiments as X
from common import _load, run_jobs


def table(out_dir, days, rdir=None):
    rows = []
    for t in C.TOTALS:
        cfg = C.cfg_of(t)
        key = X.cfg_key(cfg, days)
        f = out_dir / "_cache" / f"{C.base_name(key)}.pkl"
        base = {"total lines": t, "layout": str(cfg["lines"]), "ND": cfg["ND"]}
        if not f.exists():
            rows.append({**base, "point": "-", "note": "no Baseline in the cache (run run_capacity_check.py first)"})
            continue
        b = _load(f)["row"]
        if "ED_worst" not in b:
            rows.append({**base, "point": "-", "note": f"Baseline: {b.get('status')}"})
            continue
        for k, eps in C.points(b):
            name = C.base_name(key) if k == 0 else C.point_name(key, k)
            g = out_dir / "_cache" / f"{name}.pkl"
            r = {**base, "point": "Baseline (k = 0)" if k == 0 else ("floor (ED_cap)" if k == "cap" else f"k = {k}"),
                 "eps": eps}
            if not g.exists():
                rows.append({**r, "note": "point not in the cache"})
                continue
            p = _load(g)["row"]
            sfx = " (worst)" if k == 0 else ""
            E_D = p["ED_worst"] if k == 0 else p.get("E_D", np.nan)
            cost = p["cost (worst)"] if k == 0 else p.get("cost", np.nan)
            eur = p.get(f"E_UR{sfx}", np.nan)
            r.update({"E_D": E_D, "total cost (USD)": cost, "E_UR": eur, "E_UR source": "cache" if np.isfinite(eur) else ""})
            if not np.isfinite(eur) and rdir is not None:
                h = rdir / "_cache" / f"{name}.pkl"
                if h.exists():
                    q = _load(h)["row"]
                    qE_D = q["ED_worst"] if k == 0 else q.get("E_D", np.nan)
                    qcost = q["cost (worst)"] if k == 0 else q.get("cost", np.nan)
                    r.update({"E_UR": q.get(f"E_UR{sfx}", np.nan), "E_UR source": "re-solve",
                              "re-solve E_D": qE_D, "re-solve cost (USD)": qcost,
                              "re-solve matches E_D (1e-6) and cost (1e-6 rel.)":
                                  bool(abs(qE_D - E_D) <= 1e-6 and abs(qcost - cost) <= 1e-6 * max(cost, 1))})
            if not np.isfinite(r.get("E_UR", np.nan)):
                r["note"] = "E_UR not recorded for this solve (run with --resolve)"
            rows.append(r)
    cols = ["total lines", "layout", "ND", "point", "eps", "E_D", "E_UR", "total cost (USD)", "E_UR source"]
    T = pd.DataFrame(rows)
    return T.reindex(columns=cols + [c for c in T if c not in cols])


def resolve(out_dir, rdir, args, threads):
    """Re-solve, into rdir, the points whose cached solve has no E_UR (same eps; Baseline E_D and cost from the cache)."""
    days = args.arrival_days
    cache = lambda d, n: d / "_cache" / f"{n}.pkl"
    (rdir / "_cache").mkdir(parents=True, exist_ok=True)
    base_jobs, base_names, pa_jobs, pa_names = [], [], [], []
    for t in C.TOTALS:
        cfg = C.cfg_of(t)
        key = X.cfg_key(cfg, days)
        f = cache(out_dir, C.base_name(key))
        if not f.exists():
            continue
        b = _load(f)["row"]
        if "ED_worst" not in b:
            continue
        for k, eps in C.points(b):
            name = C.base_name(key) if k == 0 else C.point_name(key, k)
            g = cache(out_dir, name)
            if not g.exists() or np.isfinite(_load(g)["row"].get("E_UR (worst)" if k == 0 else "E_UR", np.nan)):
                continue
            if cache(rdir, name).exists():
                continue
            if k == 0:
                base_jobs.append((cfg, C.REP, days, str(rdir), args.solver_name, args.time_limit, threads))
                base_names.append(name)
            else:
                pa_jobs.append((cfg, C.REP, C.CASE, k, eps, b["cost (worst)"], b["ED_worst"], days, str(rdir),
                                args.solver_name, args.time_limit, threads, name))
                pa_names.append(name)
    print(f"re-solving {len(base_jobs)} Baseline(s) and {len(pa_jobs)} PatientAware point(s) without E_UR into {rdir}",
          flush=True)
    run_jobs(X.base_job, base_jobs, base_names, lambda n: cache(rdir, n), args.workers, max_mem_gb=args.max_mem_gb)
    run_jobs(X.pa_job, pa_jobs, pa_names, lambda n: cache(rdir, n), args.workers, max_mem_gb=args.max_mem_gb)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nd", type=int, default=63)
    ap.add_argument("--totals", type=int, nargs="+", default=[14, 18])
    ap.add_argument("--out-name", help="capacity check folder (default capacity_check_nd<ND>, or capacity_check for ND 52)")
    ap.add_argument("--resolve", action="store_true", help="re-solve points whose cached solve has no E_UR")
    ap.add_argument("--solver", choices=["gurobi", "highs"], default="gurobi")
    ap.add_argument("--time-limit", type=float, default=3600.0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--max-mem-gb", type=float)
    ap.add_argument("--arrival-days", type=int, default=X.ARRIVAL_DAYS, help="arrival period (default 90; for tests)")
    ap.add_argument("--out", default=str(X.OUT_DIR))
    args = ap.parse_args()
    C.TOTALS, C.ND = list(args.totals), args.nd
    args.solver_name = "gurobi_tight" if args.solver == "gurobi" else "highs"
    out_dir = Path(args.out)
    rdir = out_dir / "eur_resolve"
    threads = args.threads if args.threads is not None else (0 if args.workers == 1 else 1)
    if args.resolve:
        resolve(out_dir, rdir, args, threads)
    T = table(out_dir, args.arrival_days, rdir if rdir.exists() else None)
    od = out_dir / (args.out_name or ("capacity_check" if args.nd == 52 else f"capacity_check_nd{args.nd}"))
    od.mkdir(parents=True, exist_ok=True)
    T.to_csv(od / "eur_table.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    for t, g in T.groupby("total lines", sort=False):
        print(f"\n{t} lines {g.layout.iloc[0]}, ND {g.ND.iloc[0]}:")
        show = [c for c in ["point", "eps", "E_D", "E_UR", "total cost (USD)", "E_UR source",
                            "re-solve matches E_D (1e-6) and cost (1e-6 rel.)", "note"] if c in g and g[c].notna().any()]
        print(g[show].to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    print(f"\n  saved {od / 'eur_table.csv'}")


if __name__ == "__main__":
    main()
