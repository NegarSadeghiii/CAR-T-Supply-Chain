"""Quick test of the top of the baseline range, holding cost IN the objective (HC = 177.22 USD per waiting day).

Setting: C3 (4, 4, 10), 1,000 per year, 90-day arrivals, ND 52, 30% urgent, replications 1-3, seed
900,000 + 1,000 + replication (the same patients as the other runs). Cost = manufacturing + transport + HC x wait.
Per replication:
  ED_cap            min E_D subject to capacity only
  step 1            min cost -> C* (shared by both baselines)
  Baseline-MinRisk  step 2: min E_D s.t. cost <= C*(1 + 1e-6)  -> ED_minrisk
  Baseline-MaxRisk  step 2: max E_D s.t. cost <= C*(1 + 1e-6)  -> ED_maxrisk
Results in results_maxrisk_test/ (maxrisk.csv, checks.csv).

Usage
  python run_maxrisk_test.py --solver gurobi --workers 3 --time-limit 3600
  python run_maxrisk_test.py --tables-only
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo

import instances as I
import model as M
from run_scan90 import _chk_factory, _dump, _load, peak_memory_gb, run_jobs

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results_maxrisk_test"
ARRIVAL_DAYS, DEMAND, ND, SHARE, LINES = 90, 1000, 52, 0.30, (4, 4, 10)
SEED0 = 900_000
REPS = [1, 2, 3]
SOLVES = ["ED_cap", "step 1 (min cost)", "MinRisk step 2 (min E_D)", "MaxRisk step 2 (max E_D)"]
name_of = lambda r: f"C3_D{DEMAND}_r{r:02d}"


def job(j):
    r, out_dir, solver, time_limit, threads = j
    t0 = time.time()
    seed = SEED0 + DEMAND + r
    pat = I.generate_poisson(ARRIVAL_DAYS, I.daily_rates(ARRIVAL_DAYS, DEMAND), SHARE, seed)
    d = I.make_data_continuous(pat, ND, LINES)
    plans = M.enumerate_plans(d, holding=True)
    inst = name_of(r)
    checks = []
    chk = _chk_factory(checks, inst)
    row = {"instance": inst, "rep": r, "seed": seed, "solver": solver, "N": len(pat),
           "n_urgent": int((pat["class"] == "U").sum()), "NT": d["NT"], "n_plans": len(plans), "HC": d["HC"]}
    mdl = M.build_model(d, plans)
    mdl.obj_EDmax = pyo.Objective(expr=mdl.ED, sense=pyo.maximize)
    mdl.obj_EDmax.deactivate()
    opt = M.new_solver(solver, time_limit, threads)

    def run(label, objective, **kw):
        s = M.solve(opt, mdl, objective, **kw)
        row.update({f"{label} status": s["status"], f"{label} solve (s)": s["solve_s"], f"{label} MIP gap": s["mip_gap"]})
        chk(label, "solve optimal or logged", True if s["status"] == "optimal"
            else f"LOGGED ({s['status']}, gap {s['mip_gap']:.2e})" if s["has_solution"] else f"LOGGED ({s['status']})")
        if not s["has_solution"]:
            return s, None
        tab = M.plan_table(d, plans, mdl)
        for c, ok in M.check_plan(d, plans, tab, mdl).items():
            chk(label, c, ok)
        return s, M.plan_metrics(tab)

    _, m = run("ED_cap", "ED")
    if m is None:
        row["status"] = "ED_cap " + row["ED_cap status"]
    else:
        row["ED_cap"] = m["E_D"]
        s1, _ = run("step 1 (min cost)", "cost")
        if s1["has_solution"]:
            C = s1["objective"]
            cap = C * (1 + M.TIE_TOL)
            row["C*"] = C
            for label, obj, col, tag in (("MinRisk step 2 (min E_D)", "ED", "ED_minrisk", "MinRisk"),
                                         ("MaxRisk step 2 (max E_D)", "EDmax", "ED_maxrisk", "MaxRisk")):
                _, m2 = run(label, obj, cost_cap=cap)
                if m2 is None:
                    continue
                row.update({col: m2["E_D"], f"cost, {tag}": m2["cost"], f"mean wait urgent, {tag}": m2["mean wait urgent"],
                            f"mean wait regular, {tag}": m2["mean wait regular"]})
                chk(f"Baseline-{tag}", "step 2 keeps the minimum cost (within 1e-6 relative)", m2["cost"] <= cap + 1e-6,
                    f"{m2['cost']:,.2f} vs C* {C:,.2f}")
            if "ED_minrisk" in row and "ED_maxrisk" in row:
                chk("Baselines", "ED_cap <= ED_minrisk <= ED_maxrisk",
                    row["ED_cap"] <= row["ED_minrisk"] + 1e-6 <= row["ED_maxrisk"] + 2e-6)
        row["status"] = "optimal" if all(row.get(f"{s} status") == "optimal" for s in SOLVES) else "not optimal (see the solve statuses)"
    for tag, col in (("MinRisk", "ED_minrisk"), ("MaxRisk", "ED_maxrisk")):
        v, c = row.get(col, np.nan), row.get("ED_cap", np.nan)
        row[f"gap {tag} (patients)"] = v - c
        row[f"gap {tag} (% of {col})"] = 100 * (v - c) / v if np.isfinite(v) and v > 0 else np.nan
    row.update({"seconds": time.time() - t0, "peak_memory_GB": peak_memory_gb()})
    _dump(Path(out_dir) / "_cache" / f"{inst}.pkl", dict(row=row, checks=checks))


def tables(out_dir):
    rows, checks = [], []
    for r in REPS:
        c = out_dir / "_cache" / f"{name_of(r)}.pkl"
        if c.exists():
            res = _load(c)
            rows.append(res["row"])
            checks += res["checks"]
    S = pd.DataFrame(rows)
    if S.empty:
        print("no finished replications")
        return
    cols = (["instance", "rep", "seed", "solver", "N", "n_urgent", "status", "ED_cap", "ED_minrisk", "ED_maxrisk",
             "gap MinRisk (patients)", "gap MinRisk (% of ED_minrisk)", "gap MaxRisk (patients)", "gap MaxRisk (% of ED_maxrisk)",
             "mean wait urgent, MinRisk", "mean wait regular, MinRisk", "mean wait urgent, MaxRisk", "mean wait regular, MaxRisk",
             "C*", "cost, MinRisk", "cost, MaxRisk"]
            + [f"{s} {x}" for s in SOLVES for x in ("status", "solve (s)", "MIP gap")])
    S = S.reindex(columns=cols + [c for c in S if c not in cols])
    S.to_csv(out_dir / "maxrisk.csv", index=False)
    CHK = pd.DataFrame(checks, columns=["instance", "model", "check", "result", "note"])
    CHK.to_csv(out_dir / "checks.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print(S.set_index("instance")[cols[3:]].T.to_string(float_format=lambda x: f"{x:,.4g}"))
    res = CHK.result.where(~CHK.result.str.startswith("LOGGED"), "LOGGED")
    print(f"\nchecks: {int((res == 'PASS').sum())} PASS, {int((res == 'FAIL').sum())} FAIL, {int((res == 'LOGGED').sum())} LOGGED")
    bad = CHK[CHK.result != "PASS"]
    if len(bad):
        print(bad.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solver", choices=["highs", "gurobi"], default="gurobi")
    ap.add_argument("--time-limit", type=float, default=3600.0, help="seconds per solve")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--max-mem-gb", type=float)
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()
    out_dir = Path(args.out)
    (out_dir / "_cache").mkdir(parents=True, exist_ok=True)
    if not args.tables_only:
        threads = args.threads if args.threads is not None else (0 if args.workers == 1 else 1)
        t0 = time.time()
        run_jobs(job, [(r, str(out_dir), args.solver, args.time_limit, threads) for r in REPS], [name_of(r) for r in REPS],
                 lambda n: out_dir / "_cache" / f"{n}.pkl", args.workers, max_mem_gb=args.max_mem_gb)
        print(f"wall time of this run: {time.time() - t0:,.0f} s")
    tables(out_dir)


if __name__ == "__main__":
    main()
