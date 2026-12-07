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

Usage
  python run_scan90.py --workers 3                 # results in results_scan90/ (caching and resume)
  python run_scan90.py --tables-only               # rebuild the tables from the cache
  python run_scan90.py --earliest --workers 3      # Baseline-Earliest, results in results_scan90/earliest/
  python run_scan90.py --no-holding --workers 3    # no holding cost, results in results_scan90/no_holding/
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
    ap.add_argument("--out", help="output folder (default results_scan90/, results_scan90/earliest/ or results_scan90/no_holding/)")
    args = ap.parse_args()
    if args.earliest and args.no_holding:
        ap.error("choose --earliest or --no-holding")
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
