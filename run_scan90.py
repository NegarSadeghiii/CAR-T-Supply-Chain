"""Scan with 90-day arrivals: ED_cap and Baseline-MinRisk only.

Arrivals: Poisson on collection days 1..90 at demand / 365 per day; no arrivals after day 90. The horizon is
last collection day + ND + 2; every patient must be delivered within ND days of collection, so every delivery falls
inside it.
Fixed: urgent share 30% (first 30% of a random permutation), ND 52, the transition probabilities of the workbook.
Layouts (lines at Philadelphia, Houston, Los Angeles): C3 (4, 4, 10) and (4, 2, 10).
Demand: 1,000 / 1,500 / 2,000 / 2,500 / 3,000 patients per year. 3 replications with fixed seeds
(SEED0 + demand + replication; the same patients for both layouts). 30 instances.

Per instance: ED_cap (min E_D subject to capacity only). If it is infeasible, the instance is marked infeasible and
the rest is skipped. Otherwise Baseline-MinRisk: (a) min cost -> C*; (b) min E_D s.t. cost <= C*(1 + 1e-6).

Usage
  python run_scan90.py --workers 3                 # results in results_scan90/ (caching and resume)
  python run_scan90.py --tables-only               # rebuild the tables from the cache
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
OUT_DIR = ROOT / "results_scan90"
ARRIVAL_DAYS = 90
ND = 52
URGENT_SHARE = 0.30
LAYOUTS = {"C3": (4, 4, 10), "4-2-10": (4, 2, 10)}
DEMANDS = [1000, 1500, 2000, 2500, 3000]
REPS = [1, 2, 3]
SEED0 = 900_000
TIME_LIMIT = 3600.0
KEYS = [(layout, demand, r) for layout in LAYOUTS for demand in DEMANDS for r in REPS]
name_of = lambda k: f"{k[0]}_D{k[1]}_r{k[2]:02d}"


def scan90_job(job):
    key, out_dir, solver, time_limit, threads = job
    layout, demand, r = key
    t0 = time.time()
    lines = LAYOUTS[layout]
    pat = I.generate_poisson(ARRIVAL_DAYS, I.daily_rates(ARRIVAL_DAYS, demand), URGENT_SHARE, SEED0 + demand + r)
    d = I.make_data_continuous(pat, ND, lines)
    plans = M.enumerate_plans(d)
    N = len(pat)
    row = {"instance": name_of(key), "layout": layout, "lines": str(lines), "demand": demand, "rep": r,
           "seed": SEED0 + demand + r, "N": N, "n_urgent": int((pat["class"] == "U").sum()), "NT": d["NT"],
           "last collection day": int(pat["collection day"].max()) if N else np.nan, "n_plans": len(plans),
           **I.facility_loads(pat, lines, ARRIVAL_DAYS)}
    checks = []

    def chk(model, name, ok, note=""):
        checks.append(dict(instance=name_of(key), model=model, check=name,
                           result=ok if isinstance(ok, str) else ("PASS" if ok else "FAIL"), note=note))

    def evaluate(model, s, mdl):
        chk(model, "solve optimal or logged", True if s["status"] == "optimal"
            else f"LOGGED ({s['status']}, gap {s['mip_gap']:.2e})" if s["has_solution"] else f"LOGGED ({s['status']})")
        if not s["has_solution"]:
            return None
        tab = M.plan_table(d, plans, mdl)
        for c, ok in M.check_plan(d, plans, tab, mdl).items():
            chk(model, c, ok)
        return M.plan_metrics(tab)

    if len({k[0] for k in plans}) < N:                      # some patient cannot meet ND at all
        row.update(status="infeasible", note="a patient has no admissible plan within ND")
    else:
        mdl = M.build_model(d, plans)
        opt = M.new_solver(solver, time_limit, threads)
        s_cap = M.solve(opt, mdl, "ED")
        m_cap = evaluate("ED_cap (diagnostic)", s_cap, mdl)
        row.update({"ED_cap status": s_cap["status"], "ED_cap solve (s)": s_cap["solve_s"], "ED_cap gap": s_cap["mip_gap"]})
        if m_cap is None:
            row.update(status="infeasible" if s_cap["status"] == "infeasible" else f"ED_cap {s_cap['status']}")
        else:
            row["ED_cap"] = m_cap["E_D"]
            sa = M.solve(opt, mdl, "cost")
            row.update({"Baseline-MinRisk stage a status": sa["status"], "Baseline-MinRisk stage a solve (s)": sa["solve_s"]})
            if sa["has_solution"]:
                C_star = sa["objective"]
                sb = M.solve(opt, mdl, "ED", cost_cap=C_star * (1 + M.TIE_TOL))
                m_mr = evaluate("Baseline-MinRisk", sb, mdl)
                row.update({"Baseline-MinRisk stage b status": sb["status"], "Baseline-MinRisk stage b solve (s)": sb["solve_s"],
                            "C* (stage a)": C_star})
                if m_mr is not None:
                    row.update({"ED_minrisk": m_mr["E_D"], "cost Baseline-MinRisk": m_mr["cost"],
                                "mean wait urgent, Baseline-MinRisk": m_mr["mean wait urgent"],
                                "mean wait regular, Baseline-MinRisk": m_mr["mean wait regular"]})
                    chk("Baseline-MinRisk", "stage (b) keeps the minimum cost (within 1e-6 relative)",
                        m_mr["cost"] <= C_star * (1 + M.TIE_TOL) + 1e-6, f"{m_mr['cost']:,.2f} vs C* {C_star:,.2f}")
                    chk("Baseline-MinRisk", "ED_cap <= ED_minrisk", row["ED_cap"] <= m_mr["E_D"] + 1e-6)
            ok = all(row.get(k) == "optimal" for k in ("ED_cap status", "Baseline-MinRisk stage a status",
                                                       "Baseline-MinRisk stage b status"))
            row["status"] = "optimal" if ok else "not optimal (see the solve statuses)"
    ed_mr, ed_cap = row.get("ED_minrisk", np.nan), row.get("ED_cap", np.nan)
    row.update({"gap": ed_mr - ed_cap,
                "gap (% of ED_minrisk)": 100 * (ed_mr - ed_cap) / ed_mr if np.isfinite(ed_mr) and ed_mr > 0 else np.nan,
                "Baseline-MinRisk solve, both stages (s)": row.get("Baseline-MinRisk stage a solve (s)", np.nan)
                + row.get("Baseline-MinRisk stage b solve (s)", 0.0),
                "seconds": time.time() - t0, "peak_memory_GB": peak_memory_gb()})
    cache = Path(out_dir) / "_cache" / f"{name_of(key)}.pkl"
    with open(cache.with_suffix(".tmp"), "wb") as fh:
        pickle.dump(dict(row=row, checks=checks), fh)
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
    cols = ["instance", "layout", "lines", "demand", "rep", "seed", "N", "n_urgent", "status", "ED_minrisk", "ED_cap", "gap",
            "gap (% of ED_minrisk)", "cost Baseline-MinRisk", "load overall", "load busiest facility",
            "ED_cap status", "ED_cap solve (s)", "Baseline-MinRisk stage a status", "Baseline-MinRisk stage b status",
            "Baseline-MinRisk solve, both stages (s)", "seconds", "peak_memory_GB", "n_plans", "NT", "last collection day"]
    S = S.reindex(columns=cols + [c for c in S.columns if c not in cols])
    S.to_csv(out_dir / "scan90.csv", index=False)
    CHK = pd.DataFrame(checks, columns=["instance", "model", "check", "result", "note"])
    CHK.to_csv(out_dir / "checks.csv", index=False)
    g = S.groupby(["layout", "demand"], sort=False)
    feas = S[S.status != "infeasible"].groupby(["layout", "demand"], sort=False)
    summ = pd.DataFrame({"lines": g.lines.first(), "replications": g.size(), "N (mean)": g.N.mean(), "N (min)": g.N.min(),
                         "N (max)": g.N.max(),
                         "infeasible replications": g.status.apply(lambda s: int((s == "infeasible").sum())),
                         "mean ED_minrisk": feas.ED_minrisk.mean(), "mean ED_cap": feas.ED_cap.mean(),
                         "mean gap": feas.gap.mean(), "mean gap (% of ED_minrisk)": feas["gap (% of ED_minrisk)"].mean(),
                         "mean load overall": g["load overall"].mean(),
                         "ED_cap solve (s), mean": g["ED_cap solve (s)"].mean(), "ED_cap solve (s), max": g["ED_cap solve (s)"].max(),
                         "Baseline-MinRisk solve (s), mean": feas["Baseline-MinRisk solve, both stages (s)"].mean(),
                         "Baseline-MinRisk solve (s), max": feas["Baseline-MinRisk solve, both stages (s)"].max(),
                         "instance time (s), mean": g.seconds.mean(), "instance time (s), max": g.seconds.max(),
                         "peak memory (GB), max": g.peak_memory_GB.max()}).reset_index()
    summ.to_csv(out_dir / "summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(f"\n{len(S)} of {len(KEYS)} instances -> {out_dir}; status {S.status.value_counts().to_dict()}")
    print(summ.set_index(["layout", "demand"]).T.to_string(float_format=lambda x: f"{x:,.3f}"))
    res_type = CHK.result.where(~CHK.result.str.startswith("LOGGED"), "LOGGED")
    print(f"\nchecks: {int((res_type == 'PASS').sum())} PASS, {int((res_type == 'FAIL').sum())} FAIL, "
          f"{int((res_type == 'LOGGED').sum())} LOGGED")
    bad = CHK[CHK.result == "FAIL"]
    if len(bad):
        print(bad.to_string(index=False))
    print(f"run time: sum over instances {S.seconds.sum():,.0f} s; slowest {S.seconds.max():,.0f} s "
          f"({S.loc[S.seconds.idxmax(), 'instance']}); peak memory {S.peak_memory_GB.max():.2f} GB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solver", choices=["highs", "gurobi"], default="highs")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT)
    ap.add_argument("--max-mem-gb", type=float, help="memory cap per instance process (Linux only)")
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()
    out_dir = Path(args.out)
    (out_dir / "_cache").mkdir(parents=True, exist_ok=True)
    if not args.tables_only:
        threads = args.threads if args.threads is not None else (0 if args.workers == 1 else 1)
        t0 = time.time()
        print(f"scan90: {len(KEYS)} instances (ED_cap + Baseline-MinRisk), solver {args.solver}, {args.workers} worker(s), "
              f"time limit {args.time_limit:.0f}s -> {out_dir}", flush=True)
        _, stopped = run_jobs(scan90_job, [(k, str(out_dir), args.solver, args.time_limit, threads) for k in KEYS],
                              [name_of(k) for k in KEYS], lambda n: out_dir / "_cache" / f"{n}.pkl", args.workers,
                              max_mem_gb=args.max_mem_gb)
        print(f"wall time of this run: {time.time() - t0:,.0f} s")
    tables(out_dir)


if __name__ == "__main__":
    main()
