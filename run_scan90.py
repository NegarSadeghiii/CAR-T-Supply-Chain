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

Baseline-Earliest (--earliest): demand 1,000 per year only, both layouts, the same 3 replications and seeds.
  (a) min cost -> C*; (b) min total waiting days sum_p W_p s.t. cost <= C*(1 + 1e-6). W_p = manufacturing start day
  - arrival day at the facility (the waiting time already in the cost). No patient state or risk in either step.
  E_D of the resulting plan is ED_earliest. ED_cap and Baseline-MinRisk are solved again on the same model, so the
  three values come from one instance. Results in results_scan90/earliest/.

No holding cost (--no-holding): the same 6 instances as Baseline-Earliest, with the holding cost HC*wait removed from
  every plan cost (cost = manufacturing + transport) for every model of the run:
  ED_cap; Baseline-Earliest (a) min cost -> C*, (b) min sum_p W_p s.t. cost <= C*(1 + 1e-6) -> ED_earliest;
  PatientAware min cost s.t. E_D <= eps at eps = ED_earliest - f (ED_earliest - ED_cap), f = 0, 25, 50, 75, 100%
  (0% = ED_earliest, 100% = ED_cap). Results in results_scan90/no_holding/.

Trade-offs (--no-holding --tradeoffs), holding cost removed, 1,000 per year, replications 1-3 (same seeds):
  B. Capacity: the C3 lines scaled in proportion to total lines 14, 16, ..., 30 (largest-remainder rounding, ties to
     the facility listed first); per level and replication ED_cap and Baseline-Earliest.
  A. C3 (4, 4, 10): PatientAware at eps = ED_earliest - k, k = 0, 1, 2, ... while eps >= ED_cap, in two steps:
     (1) min cost s.t. E_D <= eps -> C_eps; (2) min total waiting days s.t. cost <= C_eps (1 + 1e-6), E_D <= eps. Turnaround time = delivery day - collection day (the patient's arrival in the 90-day arrival
     process; = TRT), mean and SD across patients, for all, urgent and regular patients.
  Figures (patients saved vs Baseline-Earliest on the x-axis; total lines vs patients lost). Results and figures in
  results_scan90/tradeoffs/.

Usage
  python run_scan90.py --workers 3                 # results in results_scan90/ (caching and resume)
  python run_scan90.py --tables-only               # rebuild the tables from the cache
  python run_scan90.py --earliest --workers 3      # Baseline-Earliest, results in results_scan90/earliest/
  python run_scan90.py --no-holding --workers 3    # no holding cost, results in results_scan90/no_holding/
  python run_scan90.py --no-holding --tradeoffs --workers 4   # parts A, B and figures, results_scan90/tradeoffs/
  python run_scan90.py --no-holding --tradeoffs --tables-only # tables and figures from the cache
"""
import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo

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
EARLIEST_DEMAND = 1000
EARLIEST_KEYS = [(layout, EARLIEST_DEMAND, r) for layout in LAYOUTS for r in REPS]
LEVELS = [0, 25, 50, 75, 100]            # PatientAware without holding cost: % of ED_earliest - ED_cap removed
TOTAL_LINES = [14, 16, 18, 20, 22, 24, 26, 28, 30]   # trade-offs part B: C3 scaled in proportion
BASE_TOTAL = 18                                      # C3 itself (part A)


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


# ----------------------------------------------------------------------------------------------------------------
# Baseline-Earliest
# ----------------------------------------------------------------------------------------------------------------
def earliest_job(job):
    key, out_dir, solver, time_limit, threads = job
    layout, demand, r = key
    t0 = time.time()
    lines = LAYOUTS[layout]
    seed = SEED0 + demand + r
    pat = I.generate_poisson(ARRIVAL_DAYS, I.daily_rates(ARRIVAL_DAYS, demand), URGENT_SHARE, seed)
    d = I.make_data_continuous(pat, ND, lines)
    plans = M.enumerate_plans(d)
    N = len(pat)
    row = {"instance": name_of(key), "layout": layout, "lines": str(lines), "demand": demand, "rep": r, "seed": seed,
           "N": N, "n_urgent": int((pat["class"] == "U").sum()), "NT": d["NT"], "n_plans": len(plans),
           **I.facility_loads(pat, lines, ARRIVAL_DAYS)}
    checks = []

    def chk(model, name, ok, note=""):
        checks.append(dict(instance=name_of(key), model=model, check=name,
                           result=ok if isinstance(ok, str) else ("PASS" if ok else "FAIL"), note=note))

    def record(label, s):
        row.update({f"{label} status": s["status"], f"{label} solve (s)": s["solve_s"], f"{label} MIP gap": s["mip_gap"]})
        chk(label, "solve optimal or logged", True if s["status"] == "optimal"
            else f"LOGGED ({s['status']}, gap {s['mip_gap']:.2e})" if s["has_solution"] else f"LOGGED ({s['status']})")

    def evaluate(label, s, mdl):
        record(label, s)
        if not s["has_solution"]:
            return None, None
        tab = M.plan_table(d, plans, mdl)
        for c, ok in M.check_plan(d, plans, tab, mdl).items():
            chk(label, c, ok)
        return M.plan_metrics(tab), tab

    if len({k[0] for k in plans}) < N:
        row.update(status="infeasible", note="a patient has no admissible plan within ND")
    else:
        mdl = M.build_model(d, plans)
        # total waiting days; uses only the plan's start and arrival days (no patient state, no risk)
        mdl.obj_wait = pyo.Objective(expr=sum(plans[k]["wait"] * mdl.X[k] for k in plans), sense=pyo.minimize)
        mdl.obj_wait.deactivate()
        opt = M.new_solver(solver, time_limit, threads)
        m_cap, _ = evaluate("ED_cap", M.solve(opt, mdl, "ED"), mdl)
        if m_cap is None:
            row["status"] = "infeasible" if row["ED_cap status"] == "infeasible" else f"ED_cap {row['ED_cap status']}"
        else:
            row["ED_cap"] = m_cap["E_D"]
            sa = M.solve(opt, mdl, "cost")
            record("stage a (min cost)", sa)
            if sa["has_solution"]:
                C_star = sa["objective"]
                row["C*"] = C_star
                cap = C_star * (1 + M.TIE_TOL)
                for label, obj, col in (("Baseline-MinRisk", "ED", "ED_minrisk"), ("Baseline-Earliest", "wait", "ED_earliest")):
                    m, tab = evaluate(label, M.solve(opt, mdl, obj, cost_cap=cap), mdl)
                    if m is None:
                        continue
                    row.update({col: m["E_D"], f"total waiting days, {label}": int(tab.W.sum()), f"cost, {label}": m["cost"],
                                f"mean wait urgent, {label}": m["mean wait urgent"],
                                f"mean wait regular, {label}": m["mean wait regular"]})
                    chk(label, "stage (b) keeps the minimum cost (within 1e-6 relative)", m["cost"] <= cap + 1e-6,
                        f"{m['cost']:,.2f} vs C* {C_star:,.2f}")
                    chk(label, "ED_cap <= E_D", row["ED_cap"] <= m["E_D"] + 1e-6)
                if "ED_minrisk" in row and "ED_earliest" in row:
                    chk("Baseline-Earliest", "ED_minrisk <= ED_earliest", row["ED_minrisk"] <= row["ED_earliest"] + 1e-6)
                    chk("Baseline-Earliest", "total waiting days: Earliest <= MinRisk",
                        row["total waiting days, Baseline-Earliest"] <= row["total waiting days, Baseline-MinRisk"])
            ok = all(row.get(f"{k} status") == "optimal" for k in
                     ("ED_cap", "stage a (min cost)", "Baseline-MinRisk", "Baseline-Earliest"))
            row["status"] = "optimal" if ok else "not optimal (see the solve statuses)"
    cap_ = row.get("ED_cap", np.nan)
    for model, col in (("MinRisk", "ED_minrisk"), ("Earliest", "ED_earliest")):
        v = row.get(col, np.nan)
        row[f"gap {model} (patients)"] = v - cap_
        row[f"gap {model} (% of {col})"] = 100 * (v - cap_) / v if np.isfinite(v) and v > 0 else np.nan
    row.update({"seconds": time.time() - t0, "peak_memory_GB": peak_memory_gb()})
    cache = Path(out_dir) / "_cache" / f"{name_of(key)}.pkl"
    with open(cache.with_suffix(".tmp"), "wb") as fh:
        pickle.dump(dict(row=row, checks=checks), fh)
    cache.with_suffix(".tmp").replace(cache)


def earliest_tables(out_dir):
    rows, checks = [], []
    for k in EARLIEST_KEYS:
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
    solves = ["ED_cap", "stage a (min cost)", "Baseline-MinRisk", "Baseline-Earliest"]
    cols = (["instance", "layout", "lines", "demand", "rep", "seed", "N", "n_urgent", "status",
             "ED_cap", "ED_minrisk", "ED_earliest", "gap MinRisk (patients)", "gap MinRisk (% of ED_minrisk)",
             "gap Earliest (patients)", "gap Earliest (% of ED_earliest)",
             "total waiting days, Baseline-MinRisk", "total waiting days, Baseline-Earliest", "C*"]
            + [f"{s} {x}" for s in solves for x in ("status", "solve (s)", "MIP gap")])
    S = S.reindex(columns=cols + [c for c in S.columns if c not in cols])
    S.to_csv(out_dir / "earliest.csv", index=False)
    CHK = pd.DataFrame(checks, columns=["instance", "model", "check", "result", "note"])
    CHK.to_csv(out_dir / "checks.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print(f"\n{len(S)} of {len(EARLIEST_KEYS)} instances -> {out_dir}; status {S.status.value_counts().to_dict()}")
    print(S.set_index("instance")[cols[6:]].T.to_string(float_format=lambda x: f"{x:,.4g}"))
    res_type = CHK.result.where(~CHK.result.str.startswith("LOGGED"), "LOGGED")
    print(f"\nchecks: {int((res_type == 'PASS').sum())} PASS, {int((res_type == 'FAIL').sum())} FAIL, "
          f"{int((res_type == 'LOGGED').sum())} LOGGED")
    bad = CHK[CHK.result == "FAIL"]
    if len(bad):
        print(bad.to_string(index=False))
    print(f"run time: sum over instances {S.seconds.sum():,.0f} s; slowest {S.seconds.max():,.0f} s; "
          f"peak memory {S.peak_memory_GB.max():.2f} GB")


# ----------------------------------------------------------------------------------------------------------------
# No holding cost: ED_cap, Baseline-Earliest, PatientAware from ED_earliest to ED_cap
# ----------------------------------------------------------------------------------------------------------------
def noholding_job(job):
    key, out_dir, solver, time_limit, threads = job
    layout, demand, r = key
    t0 = time.time()
    lines = LAYOUTS[layout]
    seed = SEED0 + demand + r
    pat = I.generate_poisson(ARRIVAL_DAYS, I.daily_rates(ARRIVAL_DAYS, demand), URGENT_SHARE, seed)
    d = I.make_data_continuous(pat, ND, lines)
    plans = M.enumerate_plans(d, holding=False)
    N = len(pat)
    row = {"instance": name_of(key), "layout": layout, "lines": str(lines), "demand": demand, "rep": r, "seed": seed,
           "N": N, "n_urgent": int((pat["class"] == "U").sum()), "NT": d["NT"], "n_plans": len(plans),
           "holding cost in objective": False}
    levels, checks = [], []

    def chk(model, name, ok, note=""):
        checks.append(dict(instance=name_of(key), model=model, check=name,
                           result=ok if isinstance(ok, str) else ("PASS" if ok else "FAIL"), note=note))

    def evaluate(label, s, mdl, eps=None):
        chk(label, "solve optimal or logged", True if s["status"] == "optimal"
            else f"LOGGED ({s['status']}, gap {s['mip_gap']:.2e})" if s["has_solution"] else f"LOGGED ({s['status']})")
        if not s["has_solution"]:
            return None
        tab = M.plan_table(d, plans, mdl)
        for c, ok in M.check_plan(d, plans, tab, mdl, eps=eps).items():
            chk(label, c, ok)
        chk(label, "plan cost = manufacturing + transport (no holding cost)",
            abs(tab.cost.sum() - sum(d["CVM"][m] + d["TT1"][c, m, j1] * d["U1"][c, m, j1] + d["TT2"][m, h, j2] * d["U2"][m, h, j2]
                                     for c, m, h, j1, j2 in zip(tab.site, tab.facility, tab.hospital, tab.j1, tab.j2)))
            <= 1e-6 * max(1.0, tab.cost.sum()))
        return dict(M.plan_metrics(tab), **{"total waiting days": int(tab.W.sum())})

    def stats(label, s):
        row.update({f"{label} status": s["status"], f"{label} solve (s)": s["solve_s"], f"{label} MIP gap": s["mip_gap"]})

    if len({k[0] for k in plans}) < N:
        row.update(status="infeasible", note="a patient has no admissible plan within ND")
    else:
        mdl = M.build_model(d, plans)
        mdl.obj_wait = pyo.Objective(expr=sum(plans[k]["wait"] * mdl.X[k] for k in plans), sense=pyo.minimize)
        mdl.obj_wait.deactivate()
        opt = M.new_solver(solver, time_limit, threads)
        s = M.solve(opt, mdl, "ED")
        stats("ED_cap", s)
        m_cap = evaluate("ED_cap", s, mdl)
        sa = M.solve(opt, mdl, "cost") if m_cap is not None else None
        m_e = None
        if m_cap is not None:
            row["ED_cap"] = m_cap["E_D"]
            stats("Earliest stage a (min cost)", sa)
            chk("Baseline-Earliest stage a", "solve optimal or logged", True if sa["status"] == "optimal"
                else f"LOGGED ({sa['status']})")
        if sa is not None and sa["has_solution"]:
            C_star = sa["objective"]
            cap = C_star * (1 + M.TIE_TOL)
            row["C*"] = C_star
            sb = M.solve(opt, mdl, "wait", cost_cap=cap)
            stats("Earliest stage b (min waiting)", sb)
            m_e = evaluate("Baseline-Earliest", sb, mdl)
        if m_e is not None:
            row.update({"ED_earliest": m_e["E_D"], "cost, Baseline-Earliest": m_e["cost"],
                        "total waiting days, Baseline-Earliest": m_e["total waiting days"],
                        "mean wait urgent, Baseline-Earliest": m_e["mean wait urgent"],
                        "mean wait regular, Baseline-Earliest": m_e["mean wait regular"]})
            chk("Baseline-Earliest", "stage (b) keeps the minimum cost (within 1e-6 relative)", m_e["cost"] <= cap + 1e-6,
                f"{m_e['cost']:,.2f} vs C* {C_star:,.2f}")
            chk("Baseline-Earliest", "ED_cap <= ED_earliest", row["ED_cap"] <= m_e["E_D"] + 1e-6)
            gap = m_e["E_D"] - row["ED_cap"]
            for i, f in enumerate(LEVELS, 1):
                eps = m_e["E_D"] - f / 100 * gap
                label = f"PatientAware {f}%"
                s = M.solve(opt, mdl, "cost", eps=eps)
                m = evaluate(label, s, mdl, eps=eps)
                lv = {"instance": name_of(key), "layout": layout, "rep": r, "level (% of gap)": f, "eps_step": i, "eps": eps,
                      "status": s["status"], "solve (s)": s["solve_s"], "MIP gap": s["mip_gap"]}
                if m is not None:
                    inc = m["cost"] - m_e["cost"]
                    lv.update({"E_D": m["E_D"], "cost": m["cost"], "cost increase vs Baseline-Earliest": inc,
                               "cost increase vs Baseline-Earliest (%)": 100 * inc / m_e["cost"],
                               "mean wait urgent": m["mean wait urgent"], "mean wait regular": m["mean wait regular"],
                               "total waiting days": m["total waiting days"]})
                levels.append(lv)
            ok_lv = [x for x in levels if "cost" in x]
            if ok_lv and ok_lv[0]["level (% of gap)"] == 0:
                chk("PatientAware 0%", "cost at eps = ED_earliest equals C* (limit inactive)",
                    abs(ok_lv[0]["cost"] - C_star) <= 1e-6 * max(1.0, C_star), f"{ok_lv[0]['cost']:,.2f} vs {C_star:,.2f}")
            if len(ok_lv) >= 2:
                chk("PatientAware", "along the eps levels E_D falls (does not rise)",
                    all(b["E_D"] <= a["E_D"] + 1e-6 for a, b in zip(ok_lv, ok_lv[1:])))
                chk("PatientAware", "along the eps levels cost rises (does not fall)",
                    all(b["cost"] >= a["cost"] - 1e-6 * max(1.0, a["cost"]) for a, b in zip(ok_lv, ok_lv[1:])))
        statuses = [v for k, v in row.items() if k.endswith(" status")] + [x["status"] for x in levels]
        row["status"] = ("infeasible" if m_cap is None and row.get("ED_cap status") == "infeasible"
                         else "optimal" if statuses and all(v == "optimal" for v in statuses) and len(levels) == len(LEVELS)
                         else "not optimal (see the solve statuses)")
    e, c_ = row.get("ED_earliest", np.nan), row.get("ED_cap", np.nan)
    row.update({"gap (patients)": e - c_, "gap (% of ED_earliest)": 100 * (e - c_) / e if np.isfinite(e) and e > 0 else np.nan,
                "seconds": time.time() - t0, "peak_memory_GB": peak_memory_gb()})
    cache = Path(out_dir) / "_cache" / f"{name_of(key)}.pkl"
    with open(cache.with_suffix(".tmp"), "wb") as fh:
        pickle.dump(dict(row=row, levels=levels, checks=checks), fh)
    cache.with_suffix(".tmp").replace(cache)


def noholding_tables(out_dir):
    rows, levels, checks = [], [], []
    for k in EARLIEST_KEYS:
        c = out_dir / "_cache" / f"{name_of(k)}.pkl"
        if c.exists():
            with open(c, "rb") as fh:
                res = pickle.load(fh)
            rows.append(res["row"])
            levels += res["levels"]
            checks += res["checks"]
    S = pd.DataFrame(rows)
    if S.empty:
        print("no finished instances")
        return
    solves = ["ED_cap", "Earliest stage a (min cost)", "Earliest stage b (min waiting)"]
    cols = (["instance", "layout", "lines", "demand", "rep", "seed", "N", "n_urgent", "status", "ED_cap", "ED_earliest",
             "gap (patients)", "gap (% of ED_earliest)", "C*", "cost, Baseline-Earliest", "total waiting days, Baseline-Earliest",
             "mean wait urgent, Baseline-Earliest", "mean wait regular, Baseline-Earliest"]
            + [f"{s} {x}" for s in solves for x in ("status", "solve (s)", "MIP gap")])
    S = S.reindex(columns=cols + [c for c in S.columns if c not in cols])
    S.to_csv(out_dir / "replications.csv", index=False)
    L = pd.DataFrame(levels)
    L.to_csv(out_dir / "patientaware.csv", index=False)
    CHK = pd.DataFrame(checks, columns=["instance", "model", "check", "result", "note"])
    CHK.to_csv(out_dir / "checks.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print(f"\n{len(S)} of {len(EARLIEST_KEYS)} instances -> {out_dir}; status {S.status.value_counts().to_dict()}")
    print(S.set_index("instance")[cols[6:]].T.to_string(float_format=lambda x: f"{x:,.4g}"))
    if len(L):
        print(L.drop(columns=["layout", "rep"]).to_string(index=False, float_format=lambda x: f"{x:,.4g}"))
    res_type = CHK.result.where(~CHK.result.str.startswith("LOGGED"), "LOGGED")
    print(f"\nchecks: {int((res_type == 'PASS').sum())} PASS, {int((res_type == 'FAIL').sum())} FAIL, "
          f"{int((res_type == 'LOGGED').sum())} LOGGED")
    bad = CHK[CHK.result != "PASS"]
    if len(bad):
        print(bad.to_string(index=False))
    print(f"run time: sum over instances {S.seconds.sum():,.0f} s; slowest {S.seconds.max():,.0f} s; "
          f"peak memory {S.peak_memory_GB.max():.2f} GB")


# ----------------------------------------------------------------------------------------------------------------
# Trade-offs (no holding cost): B capacity scaling, A PatientAware at eps = ED_earliest - k, figures
# ----------------------------------------------------------------------------------------------------------------
def scaled_lines(total, base=LAYOUTS["C3"]):
    """C3 lines scaled in proportion to `total`, rounded by largest remainder (ties to the facility listed first)."""
    exact = np.array(base, dtype=float) * total / sum(base)
    lines = np.floor(exact).astype(int)
    rem = exact - lines
    for i in sorted(range(len(base)), key=lambda i: (-round(rem[i], 9), i))[:total - lines.sum()]:
        lines[i] += 1
    return tuple(int(x) for x in lines)


def tradeoff_instance(r, lines):
    seed = SEED0 + EARLIEST_DEMAND + r
    pat = I.generate_poisson(ARRIVAL_DAYS, I.daily_rates(ARRIVAL_DAYS, EARLIEST_DEMAND), URGENT_SHARE, seed)
    d = I.make_data_continuous(pat, ND, lines)
    plans = M.enumerate_plans(d, holding=False)
    return seed, pat, d, plans


def tradeoff_model(d, plans):
    mdl = M.build_model(d, plans)
    mdl.obj_wait = pyo.Objective(expr=sum(plans[k]["wait"] * mdl.X[k] for k in plans), sense=pyo.minimize)
    mdl.obj_wait.deactivate()
    return mdl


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


base_name = lambda total, r: f"lines{total}_r{r:02d}"
pa_name = lambda r, k: f"C3_r{r:02d}_k{k:02d}"


def tradeoff_base_job(job):
    """Part B (and the reference of part A at 18 lines): ED_cap, Baseline-Earliest (a) min cost, (b) min waiting."""
    (total, r), out_dir, solver, time_limit, threads = job
    t0 = time.time()
    lines = scaled_lines(total)
    seed, pat, d, plans = tradeoff_instance(r, lines)
    inst = base_name(total, r)
    checks = []
    chk = _chk_factory(checks, inst)
    row = {"instance": inst, "total lines": total, "lines": str(lines), "rep": r, "seed": seed, "N": len(pat),
           "n_urgent": int((pat["class"] == "U").sum()), "NT": d["NT"], "n_plans": len(plans),
           **I.facility_loads(pat, lines, ARRIVAL_DAYS)}

    def stats(label, s):
        row.update({f"{label} status": s["status"], f"{label} solve (s)": s["solve_s"], f"{label} MIP gap": s["mip_gap"]})

    if len({k[0] for k in plans}) < len(pat):
        row.update(status="infeasible", note="a patient has no admissible plan within ND")
    else:
        mdl = tradeoff_model(d, plans)
        opt = M.new_solver(solver, time_limit, threads)
        s = M.solve(opt, mdl, "ED")
        stats("ED_cap", s)
        m_cap, _ = _evaluate(d, plans, mdl, chk, "ED_cap", s)
        if m_cap is None:
            row["status"] = "infeasible" if s["status"] == "infeasible" else f"ED_cap {s['status']}"
        else:
            row["ED_cap"] = m_cap["E_D"]
            sa = M.solve(opt, mdl, "cost")
            stats("Earliest stage a (min cost)", sa)
            chk("Baseline-Earliest stage a", "solve optimal or logged",
                True if sa["status"] == "optimal" else f"LOGGED ({sa['status']})")
            if sa["has_solution"]:
                C_star = sa["objective"]
                cap = C_star * (1 + M.TIE_TOL)
                row["C*"] = C_star
                sb = M.solve(opt, mdl, "wait", cost_cap=cap)
                stats("Earliest stage b (min waiting)", sb)
                m_e, tab = _evaluate(d, plans, mdl, chk, "Baseline-Earliest", sb)
                if m_e is not None:
                    row.update({"ED_earliest": m_e["E_D"], "cost, Baseline-Earliest": m_e["cost"], **turnaround(tab)})
                    chk("Baseline-Earliest", "stage (b) keeps the minimum cost (within 1e-6 relative)",
                        m_e["cost"] <= cap + 1e-6, f"{m_e['cost']:,.2f} vs C* {C_star:,.2f}")
                    chk("Baseline-Earliest", "ED_cap <= ED_earliest", row["ED_cap"] <= m_e["E_D"] + 1e-6)
            st = [v for k_, v in row.items() if k_.endswith(" status")]
            row["status"] = "optimal" if len(st) == 3 and all(v == "optimal" for v in st) else "not optimal (see the solve statuses)"
    row.update({"seconds": time.time() - t0, "peak_memory_GB": peak_memory_gb()})
    _dump(Path(out_dir) / "_cache" / f"{inst}.pkl", dict(row=row, checks=checks))


def tradeoff_pa_job(job):
    """Part A: PatientAware on C3 at eps = ED_earliest - k, two steps (the same second step as Baseline-Earliest):
    (1) min cost s.t. E_D <= eps -> C_eps; (2) min total waiting days s.t. cost <= C_eps (1 + 1e-6) and E_D <= eps."""
    (r, k, eps, cost_e), out_dir, solver, time_limit, threads = job
    t0 = time.time()
    lines = LAYOUTS["C3"]
    seed, pat, d, plans = tradeoff_instance(r, lines)
    inst = pa_name(r, k)
    label = f"PatientAware k={k}"
    checks = []
    chk = _chk_factory(checks, inst)
    mdl = tradeoff_model(d, plans)
    opt = M.new_solver(solver, time_limit, threads)
    s1 = M.solve(opt, mdl, "cost", eps=eps)
    row = {"instance": inst, "rep": r, "k": k, "eps": eps,
           "step 1 (min cost) status": s1["status"], "step 1 (min cost) solve (s)": s1["solve_s"],
           "step 1 (min cost) MIP gap": s1["mip_gap"]}
    chk(f"{label} step 1", "solve optimal or logged", True if s1["status"] == "optimal"
        else f"LOGGED ({s1['status']}, gap {s1['mip_gap']:.2e})" if s1["has_solution"] else f"LOGGED ({s1['status']})")
    if s1["has_solution"]:
        C_eps = s1["objective"]
        cap = C_eps * (1 + M.TIE_TOL)
        row["C_eps"] = C_eps
        s2 = M.solve(opt, mdl, "wait", cost_cap=cap, eps=eps)
        row.update({"step 2 (min waiting) status": s2["status"], "step 2 (min waiting) solve (s)": s2["solve_s"],
                    "step 2 (min waiting) MIP gap": s2["mip_gap"]})
        m, tab = _evaluate(d, plans, mdl, chk, label, s2, eps=eps)
        if m is not None:
            inc = m["cost"] - cost_e
            row.update({"E_D": m["E_D"], "cost": m["cost"], "cost increase vs Baseline-Earliest": inc,
                        "cost increase vs Baseline-Earliest (%)": 100 * inc / cost_e, **turnaround(tab)})
            chk(label, "step 2 keeps the minimum cost (within 1e-6 relative)", m["cost"] <= cap + 1e-6,
                f"{m['cost']:,.2f} vs C_eps {C_eps:,.2f}")
            chk(label, "cost >= cost of Baseline-Earliest (within 1e-6 relative)",
                m["cost"] >= cost_e * (1 - M.TIE_TOL) - 1e-6, f"{m['cost']:,.2f} vs {cost_e:,.2f}")
    row["status"] = ("optimal" if row.get("step 1 (min cost) status") == "optimal"
                     and row.get("step 2 (min waiting) status") == "optimal" else "not optimal (see the solve statuses)")
    row["solve (s)"] = row["step 1 (min cost) solve (s)"] + row.get("step 2 (min waiting) solve (s)", 0.0)
    row["MIP gap"] = max(row["step 1 (min cost) MIP gap"], row.get("step 2 (min waiting) MIP gap", 0.0))
    row.update({"seconds": time.time() - t0, "peak_memory_GB": peak_memory_gb()})
    _dump(Path(out_dir) / "_cache" / f"{inst}.pkl", dict(row=row, checks=checks))


def _dump(path, obj):
    with open(path.with_suffix(".tmp"), "wb") as fh:
        pickle.dump(obj, fh)
    path.with_suffix(".tmp").replace(path)


def _load(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def pa_keys(out_dir):
    """(r, k, eps, cost of Baseline-Earliest) for every k with eps = ED_earliest - k >= ED_cap (needs part B at 18 lines)."""
    keys = []
    for r in REPS:
        c = out_dir / "_cache" / f"{base_name(BASE_TOTAL, r)}.pkl"
        if not c.exists():
            continue
        row = _load(c)["row"]
        if "ED_earliest" not in row:
            continue
        e, cap = row["ED_earliest"], row["ED_cap"]
        k = 0
        while e - k >= cap - 1e-9:
            keys.append((r, k, max(e - k, cap), row["cost, Baseline-Earliest"]))
            k += 1
    return keys


def run_tradeoffs(out_dir, args, threads):
    base = [(t, r) for t in TOTAL_LINES for r in REPS]
    base = sorted(base, key=lambda x: x[0] != BASE_TOTAL)            # C3 first, so part A can start early
    print(f"tradeoffs part B: {len(base)} instances (ED_cap + Baseline-Earliest), layouts "
          + ", ".join(f"{t}: {scaled_lines(t)}" for t in TOTAL_LINES), flush=True)
    run_jobs(tradeoff_base_job, [(b, str(out_dir), args.solver, args.time_limit, threads) for b in base],
             [base_name(*b) for b in base], lambda n: out_dir / "_cache" / f"{n}.pkl", args.workers, max_mem_gb=args.max_mem_gb)
    keys = pa_keys(out_dir)
    keys = sorted(keys, key=lambda x: (x[1], x[0]))
    print(f"tradeoffs part A: {len(keys)} PatientAware solves on C3", flush=True)
    run_jobs(tradeoff_pa_job, [(k, str(out_dir), args.solver, args.time_limit, threads) for k in keys],
             [pa_name(k[0], k[1]) for k in keys], lambda n: out_dir / "_cache" / f"{n}.pkl", args.workers,
             max_mem_gb=args.max_mem_gb)


TA_COLS = [f"turnaround {s} ({g})" for g in ("all", "urgent", "regular") for s in ("mean", "SD")]


def tradeoff_tables(out_dir):
    B, A, checks = [], [], []
    for t in TOTAL_LINES:
        for r in REPS:
            c = out_dir / "_cache" / f"{base_name(t, r)}.pkl"
            if c.exists():
                res = _load(c)
                B.append(res["row"])
                checks += res["checks"]
    for r, k, _, _ in pa_keys(out_dir):
        c = out_dir / "_cache" / f"{pa_name(r, k)}.pkl"
        if c.exists():
            res = _load(c)
            A.append(res["row"])
            checks += res["checks"]
    B, A = pd.DataFrame(B), pd.DataFrame(A)
    chk = _chk_factory(checks, "C3 (part A)")
    if B.empty:
        print("no finished instances")
        return
    solves = ["ED_cap", "Earliest stage a (min cost)", "Earliest stage b (min waiting)"]
    cols = (["instance", "total lines", "lines", "rep", "seed", "N", "n_urgent", "status", "load overall", "ED_cap",
             "ED_earliest", "C*", "cost, Baseline-Earliest"] + [f"{s} {x}" for s in solves for x in ("status", "solve (s)", "MIP gap")])
    B = B.reindex(columns=cols + [c for c in B.columns if c not in cols])
    B.to_csv(out_dir / "capacity.csv", index=False)
    g = B.groupby("total lines")
    feas = B[B.status != "infeasible"].groupby("total lines")
    gap_cols = [f"{s} MIP gap" for s in solves]
    CS = pd.DataFrame({"lines": g.lines.first(), "replications": g.size(),
                       "infeasible replications": g.status.apply(lambda x: int((x == "infeasible").sum())),
                       "load overall (mean)": g["load overall"].mean(),
                       "ED_cap (mean)": feas.ED_cap.mean(), "ED_cap (SE)": feas.ED_cap.sem(),
                       "ED_earliest (mean)": feas.ED_earliest.mean(), "ED_earliest (SE)": feas.ED_earliest.sem(),
                       **{f"{s} solve (s), max": g[f"{s} solve (s)"].max() for s in solves},
                       "MIP gap, max over solves": g[gap_cols].max().max(axis=1)}).reset_index()
    CS.to_csv(out_dir / "capacity_summary.csv", index=False)
    E = B[B["total lines"] == BASE_TOTAL]
    ecols = (["instance", "rep", "N", "n_urgent", "ED_cap", "ED_earliest", "cost, Baseline-Earliest", "total waiting days"]
             + TA_COLS + [c for c in E.columns if c.startswith("delivery - facility")]
             + [f"{s} {x}" for s in solves for x in ("solve (s)", "MIP gap")])
    E = E.reindex(columns=ecols)
    E.to_csv(out_dir / "baseline_earliest.csv", index=False)
    if len(A):
        A = A.sort_values(["rep", "k"])
        acols = (["instance", "rep", "k", "eps", "E_D", "C_eps", "cost", "cost increase vs Baseline-Earliest",
                  "cost increase vs Baseline-Earliest (%)"] + TA_COLS + ["total waiting days", "status"]
                 + [f"step {i} ({n}) {x}" for i, n in ((1, "min cost"), (2, "min waiting")) for x in ("status", "solve (s)", "MIP gap")])
        A = A.reindex(columns=acols + [c for c in A.columns if c not in acols])
        A.to_csv(out_dir / "patientaware_k.csv", index=False)
        for r, a in A.groupby("rep"):
            a = a.dropna(subset=["E_D"])
            e = E[E.rep == r]
            if len(a) and len(e) and a.k.iloc[0] == 0:
                a0, e0 = a.iloc[0], e.iloc[0]
                chk(f"PatientAware r{r:02d} k=0", "cost = cost of Baseline-Earliest (1e-6 relative)",
                    abs(a0.cost - e0["cost, Baseline-Earliest"]) <= 1e-6 * a0.cost,
                    f"{a0.cost:,.2f} vs {e0['cost, Baseline-Earliest']:,.2f}")
                chk(f"PatientAware r{r:02d} k=0", "total waiting days = Baseline-Earliest",
                    a0["total waiting days"] == e0["total waiting days"],
                    f"{a0['total waiting days']} vs {e0['total waiting days']}")
                for c in TA_COLS:
                    chk(f"PatientAware r{r:02d} k=0", f"{c} = Baseline-Earliest (1e-9)", abs(a0[c] - e0[c]) <= 1e-9,
                        f"{a0[c]:.4f} vs {e0[c]:.4f}")
            if len(a) >= 2:
                chk(f"PatientAware r{r:02d}", "along k cost rises (does not fall)",
                    bool((a.cost.diff().dropna() >= -1e-6 * a.cost.max()).all()))
                chk(f"PatientAware r{r:02d}", "along k E_D falls (does not rise)", bool((a.E_D.diff().dropna() <= 1e-6).all()))
    CHK = pd.DataFrame(checks, columns=["instance", "model", "check", "result", "note"])
    CHK.to_csv(out_dir / "checks.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print(f"\npart B: {len(B)} instances; status {B.status.value_counts().to_dict()}")
    print(CS.to_string(index=False, float_format=lambda x: f"{x:,.4g}"))
    print("\nBaseline-Earliest (C3):")
    print(E.set_index("instance").T.to_string(float_format=lambda x: f"{x:,.4g}"))
    if len(A):
        print(f"\npart A: {len(A)} PatientAware solves; status {A.status.value_counts().to_dict()}")
        print(A[acols[1:]].to_string(index=False, float_format=lambda x: f"{x:,.4g}"))
    res_type = CHK.result.where(~CHK.result.str.startswith("LOGGED"), "LOGGED")
    print(f"\nchecks: {int((res_type == 'PASS').sum())} PASS, {int((res_type == 'FAIL').sum())} FAIL, "
          f"{int((res_type == 'LOGGED').sum())} LOGGED")
    bad = CHK[CHK.result != "PASS"]
    if len(bad):
        print(bad.to_string(index=False))
    allsec = pd.concat([B.seconds, A.seconds]) if len(A) else B.seconds
    print(f"run time: sum over solves {allsec.sum():,.0f} s; peak memory "
          f"{max(B.peak_memory_GB.max(), A.peak_memory_GB.max() if len(A) else 0):.2f} GB")
    tradeoff_figures(out_dir, A, CS, B)


def tradeoff_figures(out_dir, A, CS, B):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures import LEGEND_OUT, save, sem
    fig_dir = out_dir / "figures"
    blue, orange, green, ochre = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
    if len(A):
        A = A.dropna(subset=["E_D"])
        kmax = int(A.groupby("rep").k.max().min())            # the largest k reached in every replication
        A = A[A.k <= kmax]
        ks = np.arange(kmax + 1)
        # 1 mean E_D (x) vs mean total cost (y), one point per k, SE both ways
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        for r, a in A.groupby("rep"):
            ax.scatter(a.E_D, a.cost / 1e6, s=12, color="black", alpha=0.35, zorder=3,
                       label="Replication" if r == A.rep.min() else None)
        g = A.groupby("k")
        ax.errorbar(g.E_D.mean().reindex(ks), g.cost.mean().reindex(ks) / 1e6, xerr=g.E_D.apply(sem).reindex(ks),
                    yerr=g.cost.apply(sem).reindex(ks) / 1e6, color=blue, marker="o", capsize=3, linewidth=1.6, zorder=2,
                    label=f"PatientAware, k = 0 to {kmax}, mean ± SE")
        ax.set_xlabel("Patients lost (E_D)")
        ax.set_ylabel("Total cost (million USD)")
        ax.legend(**LEGEND_OUT)
        save(fig, fig_dir, "fig_T1_cost_vs_ED")
        # 2 turnaround vs k
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        for grp, col in (("all", INK_COL), ("urgent", orange), ("regular", blue)):
            c = f"turnaround mean ({grp})"
            g = A.groupby("k")[c]
            ax.errorbar(ks, g.mean().reindex(ks), yerr=g.apply(sem).reindex(ks), color=col, marker="o", capsize=3,
                        linewidth=1.6, label=f"{grp.capitalize()} patients, mean ± SE")
        ax.set_xlabel("Patients saved vs Baseline-Earliest")
        ax.set_ylabel("Turnaround time (days)")
        ax.set_xticks(ks)
        ax.legend(**LEGEND_OUT)
        save(fig, fig_dir, "fig_T2_turnaround_vs_k")
    # 3 total lines vs patients lost
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    F = B[B.ED_earliest.notna()]
    for col, name, color, ls, mk in (("ED_earliest", "Baseline-Earliest (ED_earliest)", blue, "--", "s"),
                                     ("ED_cap", "ED_cap", orange, "-", "o")):
        ax.scatter(F["total lines"], F[col], s=12, color=color, alpha=0.45, zorder=3)
        ax.errorbar(CS["total lines"], CS[f"{col} (mean)"], yerr=CS[f"{col} (SE)"].fillna(0), color=color, linestyle=ls,
                    marker=mk, capsize=3, linewidth=1.6, label=f"{name}, mean ± SE")
    ax.scatter([], [], s=12, color="grey", alpha=0.45, label="Replication")
    ax.set_xlabel("Total lines (C3 scaled in proportion)")
    ax.set_ylabel("Patients lost (E_D)")
    ax.set_xticks(TOTAL_LINES)
    ax.legend(**LEGEND_OUT)
    save(fig, fig_dir, "fig_T3_lines_vs_patients_lost")


INK_COL = "#1a1a1a"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solver", choices=["highs", "gurobi"], default="highs")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT)
    ap.add_argument("--max-mem-gb", type=float, help="memory cap per instance process (Linux only)")
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("--earliest", action="store_true", help="Baseline-Earliest at 1,000 per year (results_scan90/earliest/)")
    ap.add_argument("--no-holding", action="store_true",
                    help="no holding cost: ED_cap, Baseline-Earliest, PatientAware at 1,000 per year (results_scan90/no_holding/)")
    ap.add_argument("--tradeoffs", action="store_true",
                    help="with --no-holding: parts A (eps = ED_earliest - k), B (capacity) and figures (results_scan90/tradeoffs/)")
    ap.add_argument("--out", help="output folder (default results_scan90/, results_scan90/earliest/ or results_scan90/no_holding/)")
    args = ap.parse_args()
    if args.earliest and args.no_holding:
        ap.error("choose --earliest or --no-holding")
    if args.tradeoffs and not args.no_holding:
        ap.error("--tradeoffs needs --no-holding")
    if args.tradeoffs:
        out_dir = Path(args.out) if args.out else OUT_DIR / "tradeoffs"
        (out_dir / "_cache").mkdir(parents=True, exist_ok=True)
        if not args.tables_only:
            threads = args.threads if args.threads is not None else (0 if args.workers == 1 else 1)
            t0 = time.time()
            run_tradeoffs(out_dir, args, threads)
            print(f"wall time of this run: {time.time() - t0:,.0f} s")
        tradeoff_tables(out_dir)
        return
    if args.no_holding:
        sub, job_fn, keys, tab_fn = "no_holding", noholding_job, EARLIEST_KEYS, noholding_tables
        what = "no holding cost: ED_cap + Baseline-Earliest + PatientAware x 5"
    elif args.earliest:
        sub, job_fn, keys, tab_fn = "earliest", earliest_job, EARLIEST_KEYS, earliest_tables
        what = "ED_cap + Baseline-MinRisk + Baseline-Earliest"
    else:
        sub, job_fn, keys, tab_fn, what = "", scan90_job, KEYS, tables, "ED_cap + Baseline-MinRisk"
    out_dir = Path(args.out) if args.out else OUT_DIR / sub
    (out_dir / "_cache").mkdir(parents=True, exist_ok=True)
    if not args.tables_only:
        threads = args.threads if args.threads is not None else (0 if args.workers == 1 else 1)
        t0 = time.time()
        print(f"scan90: {len(keys)} instances ({what}), solver {args.solver}, {args.workers} worker(s), "
              f"time limit {args.time_limit:.0f}s -> {out_dir}", flush=True)
        _, stopped = run_jobs(job_fn, [(k, str(out_dir), args.solver, args.time_limit, threads) for k in keys],
                              [name_of(k) for k in keys], lambda n: out_dir / "_cache" / f"{n}.pkl", args.workers,
                              max_mem_gb=args.max_mem_gb)
        print(f"wall time of this run: {time.time() - t0:,.0f} s")
    tab_fn(out_dir)


if __name__ == "__main__":
    main()
