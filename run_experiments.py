"""Best-case / worst-case experiments: base case and one-factor sensitivity (holding cost in the objective).

Models, per configuration and replication (cost = manufacturing + transport + holding cost x waiting days):
  ED_cap        lowest E_D the capacity allows (helper solve; ignores cost)
  Baseline      min cost -> C*; then s.t. cost <= C*(1 + 1e-6): (i) max E_D (worst case), (ii) min E_D (best case)
  PatientAware  min cost s.t. E_D <= eps -> C_eps; then s.t. cost <= C_eps(1 + 1e-6) and E_D <= eps:
                (i) max E_D (worst case), (ii) min E_D (best case)
  Worst-case curve: eps = E_D(worst-case Baseline) - k; best-case curve: eps = E_D(best-case Baseline) - k;
  k = 0, 1, 2, ... while eps >= ED_cap; each curve uses its own tie-break. k = 0 must give the matching Baseline.
Instances: Poisson arrivals on collection days 1..90 at demand / 365 per day; seed 900,000 + demand + replication (the
same patients for every lines / ND / urgent-share / holding-cost level at one demand). Horizon = last collection day +
ND + 2. A replication whose ED_cap is infeasible is reported as infeasible and gets no Baseline or PatientAware runs.

x-axis of every figure: patients saved vs the curve's own Baseline = E_D(Baseline of that case) - E_D(solve), from the
actual E_D of each solve. Each point is the mean across the feasible replications; a k is used only if every feasible
replication has it, so every point of a curve averages over the same replications.

--base-case    C3 (4, 4, 10), 1,000 per year, 90-day arrivals, ND 52, 30% urgent, holding 177.22 USD per day.
               fig_tradeoffs (three panels) and fig_base_case (four panels, worst case); in <out>/base_case/.
--sensitivity  One factor at a time, all other inputs at the base case (the base case is a level of every factor):
                 demand   1,000 (4, 4, 10); 1,500 (10, 10, 10); 2,000 (10, 10, 20); 3,000 (20, 20, 20)
                 capacity 1,000 per year, C3 scaled to 14, 18, 22, 26, 30 total lines (largest remainder)
                 ND       36, 41, 52, 63 days
                 urgent   10%, 20%, 30%
                 holding  0, 88.61, 177.22 USD per day
               fig_sensitivity_<factor> (two panels: worst, best) and a table per level; in <out>/sensitivity/.
All solves are cached in <out>/_cache/ (shared by both runs); rerunning the same command resumes.

Usage
  python run_experiments.py --base-case --workers 4 --threads 1                       # Gurobi, 3 replications
  python run_experiments.py --sensitivity --factors urgent ND --workers 4 --threads 1
  python run_experiments.py --sensitivity --tables-only                               # tables and figures only
  python run_experiments.py --base-case --solver highs --reps 1 --arrival-days 20 --max-k 2 --out test_run   # test
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import instances as I
import model as M
from common import TA_COLS, _chk_factory, _dump, _evaluate, _load, peak_memory_gb, run_jobs, sem, turnaround

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results"
ARRIVAL_DAYS = 90
SEED0 = 900_000
REPS = 3
TIME_LIMIT = 3600.0
HC = 177.22
TEAL, PURPLE, RED = "#138D90", "#9B1B8F", "#D62728"
CASES = {"worst": dict(obj="EDmax", color=TEAL, name="Worst case"),
         "best": dict(obj="ED", color=PURPLE, name="Best case")}
SHADES = {"worst": ["#062F31", "#0B5F62", "#138D90", "#4FB3B5", "#9AD5D6"],
          "best": ["#3E0B39", "#6B1563", "#9B1B8F", "#C25DB7", "#E2AEDC"]}
MARKERS = ["o", "s", "^", "D", "v", "P"]
COMPONENTS = [("manufacturing", "Manufacturing", None), ("transport", "Transport", "///"), ("holding", "Holding", "xxx")]
PLAN_KEYS = TA_COLS + ["mean wait urgent", "mean wait regular", "cost manufacturing", "cost transport", "cost holding",
                       "E_U", "E_UR", "E_UU"]


def scaled_lines(total, base=(4, 4, 10)):
    """C3 lines scaled in proportion to `total`, rounded by largest remainder (ties to the facility listed first)."""
    exact = np.array(base, dtype=float) * total / sum(base)
    lines = np.floor(exact).astype(int)
    rem = exact - lines
    for i in sorted(range(len(base)), key=lambda i: (-round(rem[i], 9), i))[:total - lines.sum()]:
        lines[i] += 1
    return tuple(int(x) for x in lines)


BASE = dict(demand=1000, lines=(4, 4, 10), ND=52, share=0.30, hc=HC)
FACTORS = {     # factor: (figure title, [level overrides of BASE])
    "demand": ("Demand with matched capacity", [dict(demand=1000, lines=(4, 4, 10)), dict(demand=1500, lines=(10, 10, 10)),
                                                dict(demand=2000, lines=(10, 10, 20)), dict(demand=3000, lines=(20, 20, 20))]),
    "capacity": ("Capacity (1,000 patients/year)", [dict(lines=scaled_lines(t)) for t in (14, 18, 22, 26, 30)]),
    "ND": ("Delivery deadline ND", [dict(ND=n) for n in (36, 41, 52, 63)]),
    "urgent": ("Urgent share", [dict(share=s) for s in (0.10, 0.20, 0.30)]),
    "holding": ("Holding cost", [dict(hc=0.0), dict(hc=88.61), dict(hc=HC)]),
}


def cfg_of(over):
    return {**BASE, **over}


def cfg_key(cfg, days):
    return (f"A{days}_D{cfg['demand']}_L{'-'.join(map(str, cfg['lines']))}_ND{cfg['ND']}_U{round(100 * cfg['share'])}"
            f"_H{cfg['hc']:g}")


def load_of(cfg):
    return cfg["demand"] / 365 * I.load_base()["T_MFE"] / sum(cfg["lines"])


def level_label(factor, cfg):
    lines = f"({', '.join(map(str, cfg['lines']))})"
    lab = {"demand": f"{cfg['demand']:,}/yr, {lines}",
           "capacity": f"{sum(cfg['lines'])} lines {lines}",
           "ND": f"ND {cfg['ND']} days",
           "urgent": f"{round(100 * cfg['share'])}% urgent",
           "holding": f"{cfg['hc']:g} USD/day"}[factor]
    return lab + (" (base)" if cfg == BASE else "")


def level_slug(factor, cfg):
    return {"demand": f"demand_{cfg['demand']}", "capacity": f"capacity_{sum(cfg['lines'])}lines",
            "ND": f"ND_{cfg['ND']}", "urgent": f"urgent_{round(100 * cfg['share'])}",
            "holding": f"holding_{cfg['hc']:g}"}[factor]


# ----------------------------------------------------------------------------------------------------------------
# Jobs
# ----------------------------------------------------------------------------------------------------------------
def make_instance(cfg, r, days):
    seed = SEED0 + cfg["demand"] + r
    pat = I.generate_poisson(days, I.daily_rates(days, cfg["demand"]), cfg["share"], seed)
    d = I.make_data_continuous(pat, cfg["ND"], cfg["lines"])
    return seed, pat, d, M.enumerate_plans(d, hc=cfg["hc"])


def plan_details(d, tab, hc):
    """Cost by component and lines in use per facility on days 1..NT."""
    manu = float(sum(d["CVM"][m] for m in tab.facility))
    trans = float(sum(d["TT1"][c, m, j1] * d["U1"][c, m, j1] + d["TT2"][m, h, j2] * d["U2"][m, h, j2]
                      for c, m, h, j1, j2 in zip(tab.site, tab.facility, tab.hospital, tab.j1, tab.j2)))
    hold = float(hc * tab.W.sum())
    T, NT = d["T_MFE"], d["NT"]
    use = {}
    for m in d["M"]:
        cnt = np.zeros(NT + 2, int)
        for t0 in tab.start[tab.facility == m].astype(int):
            cnt[t0:min(t0 + T, NT + 1)] += 1
        use[m] = cnt[1:NT + 1].tolist()
    return {"cost manufacturing": manu, "cost transport": trans, "cost holding": hold, "use": use,
            "lines": {m: int(d["FCAP"][m]) for m in d["M"]}}


def _record(row, label, s):
    row.update({f"{label} status": s["status"], f"{label} solve (s)": s["solve_s"], f"{label} MIP gap": s["mip_gap"]})


def _common_row(cfg, r, days, inst, pat, d, plans, seed):
    return {"instance": inst, "config": cfg_key(cfg, days), "demand": cfg["demand"], "lines": str(cfg["lines"]),
            "total lines": sum(cfg["lines"]), "ND": cfg["ND"], "urgent share": cfg["share"], "holding cost": cfg["hc"],
            "arrival days": days, "load": load_of(cfg), "rep": r, "seed": seed, "N": len(pat),
            "n_urgent": int((pat["class"] == "U").sum()), "NT": d["NT"], "n_plans": len(plans)}


def _solved_plan(d, plans, mdl, chk, label, s, hc, eps=None):
    m, tab = _evaluate(d, plans, mdl, chk, label, s, eps=eps)
    if m is None:
        return None, None
    det = plan_details(d, tab, hc)
    tot = det["cost manufacturing"] + det["cost transport"] + det["cost holding"]
    chk(label, "cost components add up to the plan cost (1e-6 relative)", abs(tot - tab.cost.sum()) <= 1e-6 * max(tot, 1))
    return {**m, **turnaround(tab), **{k: v for k, v in det.items() if k.startswith("cost ")}}, det


def base_job(job):
    """ED_cap, min cost -> C*, worst-case and best-case Baseline for one configuration and replication."""
    cfg, r, days, out_dir, solver, time_limit, threads = job
    t0 = time.time()
    inst = f"{cfg_key(cfg, days)}_r{r:02d}_baseline"
    checks = []
    chk = _chk_factory(checks, inst)
    seed, pat, d, plans = make_instance(cfg, r, days)
    row = _common_row(cfg, r, days, inst, pat, d, plans, seed)
    details = {}
    if len({k[0] for k in plans}) < row["N"]:
        row.update(status="infeasible", note="a patient has no admissible plan within ND")
    else:
        mdl = M.build_model(d, plans)
        opt = M.new_solver(solver, time_limit, threads)
        s = M.solve(opt, mdl, "ED")
        _record(row, "ED_cap", s)
        m_cap, _ = _evaluate(d, plans, mdl, chk, "ED_cap", s)
        if m_cap is None:
            row["status"] = "infeasible" if s["status"] == "infeasible" else f"ED_cap {s['status']}"
        else:
            row["ED_cap"] = m_cap["E_D"]
            sa = M.solve(opt, mdl, "cost")
            _record(row, "Baseline step 1 (min cost)", sa)
            chk("Baseline step 1", "solve optimal or logged",
                True if sa["status"] == "optimal" else f"LOGGED ({sa['status']}, gap {sa['mip_gap']:.2e})")
            if sa["has_solution"]:
                C = sa["objective"]
                cap = C * (1 + M.TIE_TOL)
                row["C*"] = C
                for case, c in CASES.items():
                    label = f"Baseline {case}"
                    sb = M.solve(opt, mdl, c["obj"], cost_cap=cap)
                    _record(row, f"{label} (step 2)", sb)
                    m, det = _solved_plan(d, plans, mdl, chk, label, sb, cfg["hc"])
                    if m is None:
                        continue
                    details[case] = det
                    row.update({f"ED_{case}": m["E_D"], f"cost ({case})": m["cost"], **{f"{k} ({case})": m[k] for k in PLAN_KEYS}})
                    chk(label, "step 2 keeps the minimum cost (within 1e-6 relative)", m["cost"] <= cap + 1e-6,
                        f"{m['cost']:,.2f} vs C* {C:,.2f}")
                    chk(label, "ED_cap <= E_D", row["ED_cap"] <= m["E_D"] + 1e-6)
                if "ED_best" in row and "ED_worst" in row:
                    chk("Baseline", "ED_best <= ED_worst", row["ED_best"] <= row["ED_worst"] + 1e-6)
            st = [v for k_, v in row.items() if k_.endswith(" status")]
            row["status"] = "optimal" if len(st) == 4 and all(v == "optimal" for v in st) else "not optimal (see the solve statuses)"
    row.update({"seconds": time.time() - t0, "peak_memory_GB": peak_memory_gb()})
    _dump(Path(out_dir) / "_cache" / f"{inst}.pkl", dict(row=row, checks=checks, details=details))


def pa_job(job):
    """PatientAware for one case at eps = E_D(Baseline of that case) - k. An optional 13th job item names the cache
    file (used by run_old_layout.py for the point at eps = ED_cap, with k = "cap")."""
    cfg, r, case, k, eps, cost_base, ed_base, days, out_dir, solver, time_limit, threads, *name = job
    t0 = time.time()
    inst = name[0] if name else f"{cfg_key(cfg, days)}_r{r:02d}_{case}_k{k:02d}"
    label = f"PatientAware {case} k={k}"
    checks = []
    chk = _chk_factory(checks, inst)
    seed, pat, d, plans = make_instance(cfg, r, days)
    row = _common_row(cfg, r, days, inst, pat, d, plans, seed)
    row.update(case=case, k=k, eps=eps)
    mdl = M.build_model(d, plans)
    opt = M.new_solver(solver, time_limit, threads)
    s1 = M.solve(opt, mdl, "cost", eps=eps)
    _record(row, "step 1 (min cost)", s1)
    chk(f"{label} step 1", "solve optimal or logged", True if s1["status"] == "optimal"
        else f"LOGGED ({s1['status']}, gap {s1['mip_gap']:.2e})" if s1["has_solution"] else f"LOGGED ({s1['status']})")
    det = None
    if s1["has_solution"]:
        C_eps = s1["objective"]
        cap = C_eps * (1 + M.TIE_TOL)
        row["C_eps"] = C_eps
        s2 = M.solve(opt, mdl, CASES[case]["obj"], cost_cap=cap, eps=eps)
        _record(row, "step 2 (tie-break)", s2)
        m, det = _solved_plan(d, plans, mdl, chk, label, s2, cfg["hc"], eps=eps)
        if m is not None:
            inc = m["cost"] - cost_base
            row.update({"E_D": m["E_D"], "patients saved": ed_base - m["E_D"], "cost": m["cost"], "extra cost": inc,
                        "extra cost (%)": 100 * inc / cost_base, **{k_: m[k_] for k_ in PLAN_KEYS}})
            chk(label, "step 2 keeps the minimum cost (within 1e-6 relative)", m["cost"] <= cap + 1e-6,
                f"{m['cost']:,.2f} vs C_eps {C_eps:,.2f}")
            chk(label, "cost >= cost of the Baseline (within 1e-6 relative)",
                m["cost"] >= cost_base * (1 - M.TIE_TOL) - 1e-6, f"{m['cost']:,.2f} vs {cost_base:,.2f}")
    row["status"] = ("optimal" if row.get("step 1 (min cost) status") == "optimal"
                     and row.get("step 2 (tie-break) status") == "optimal" else "not optimal (see the solve statuses)")
    row.update({"seconds": time.time() - t0, "peak_memory_GB": peak_memory_gb()})
    _dump(Path(out_dir) / "_cache" / f"{inst}.pkl", dict(row=row, checks=checks, details=det))


def pa_keys(out_dir, cfg, reps, days, max_k=None):
    """(r, case, k, eps, Baseline cost, Baseline E_D) for every k with eps = E_D(Baseline of the case) - k >= ED_cap."""
    keys = []
    for r in range(1, reps + 1):
        f = out_dir / "_cache" / f"{cfg_key(cfg, days)}_r{r:02d}_baseline.pkl"
        if not f.exists():
            continue
        row = _load(f)["row"]
        for case in CASES:
            if f"ED_{case}" not in row:
                continue
            e, cap = row[f"ED_{case}"], row["ED_cap"]
            k = 0
            while e - k >= cap - 1e-9 and (max_k is None or k <= max_k):
                keys.append((r, case, k, max(e - k, cap), row[f"cost ({case})"], e))
                k += 1
    return keys


def run_all(cfgs, out_dir, args, threads):
    cache = lambda n: out_dir / "_cache" / f"{n}.pkl"
    base = [(c, r) for c in cfgs for r in range(1, args.reps + 1)]
    print(f"{len(cfgs)} configuration(s) x {args.reps} replication(s): ED_cap + Baseline (worst and best) "
          f"(solver {args.solver}, {args.workers} worker(s), time limit {args.time_limit:.0f} s per solve)", flush=True)
    run_jobs(base_job, [(c, r, args.arrival_days, str(out_dir), args.solver, args.time_limit, threads) for c, r in base],
             [f"{cfg_key(c, args.arrival_days)}_r{r:02d}_baseline" for c, r in base], cache, args.workers,
             max_mem_gb=args.max_mem_gb)
    jobs, names = [], []
    for c in cfgs:
        for r, case, k, eps, cost_b, ed_b in pa_keys(out_dir, c, args.reps, args.arrival_days, args.max_k):
            jobs.append((c, r, case, k, eps, cost_b, ed_b, args.arrival_days, str(out_dir), args.solver, args.time_limit, threads))
            names.append(f"{cfg_key(c, args.arrival_days)}_r{r:02d}_{case}_k{k:02d}")
    order = sorted(range(len(jobs)), key=lambda i: (jobs[i][3], i))          # k = 0 of everything first
    print(f"PatientAware: {len(jobs)} two-step solves", flush=True)
    run_jobs(pa_job, [jobs[i] for i in order], [names[i] for i in order], cache, args.workers, max_mem_gb=args.max_mem_gb)


# ----------------------------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------------------------
def collect(out_dir, cfgs, reps, days):
    E, A, checks, det = [], [], [], {}
    for c in cfgs:
        key = cfg_key(c, days)
        for r in range(1, reps + 1):
            f = out_dir / "_cache" / f"{key}_r{r:02d}_baseline.pkl"
            if f.exists():
                res = _load(f)
                E.append(res["row"])
                checks += res["checks"]
                for case, dd in res["details"].items():
                    det[key, r, case, "baseline"] = dd
            for f in sorted((out_dir / "_cache").glob(f"{key}_r{r:02d}_*_k*.pkl")):
                res = _load(f)
                A.append(res["row"])
                checks += res["checks"]
                det[key, r, res["row"]["case"], res["row"]["k"]] = res["details"]
    return pd.DataFrame(E), pd.DataFrame(A), checks, det


CURVE_COLS = {"patients saved": "patients saved", "extra cost": "extra cost (USD)", "E_D": "E_D",
              "turnaround mean (urgent)": "turnaround urgent (days)", "turnaround mean (regular)": "turnaround regular (days)",
              "cost manufacturing per therapy": "manufacturing per therapy (USD)",
              "cost transport per therapy": "transport per therapy (USD)", "cost holding per therapy": "holding per therapy (USD)"}


def curve(E, A, key, case):
    """Per k: mean and SE across the feasible replications; a k only if every feasible replication has it."""
    if E.empty or f"ED_{case}" not in E:
        return pd.DataFrame(), [], {}
    feas = sorted(E[(E.config == key) & E[f"ED_{case}"].notna()].rep)
    a = A[(A.config == key) & (A.case == case)] if len(A) and "case" in A else pd.DataFrame()
    if "E_D" in a:
        a = a[a.E_D.notna()]
    if not feas or a.empty:
        return pd.DataFrame(), feas, {}
    have = a.groupby("k").rep.apply(lambda s: sorted(s.unique()))
    ks = [k for k in have.index if have[k] == feas]
    missing = {int(k): [r for r in feas if r not in have[k]] for k in have.index if have[k] != feas}
    a = a.assign(**{f"cost {c} per therapy": a[f"cost {c}"] / a.N for c, _, _ in COMPONENTS})
    g = a[a.k.isin(ks)].groupby("k")
    F = pd.DataFrame({"replications": ", ".join(map(str, feas)), "n": g.size()})
    for c, name in CURVE_COLS.items():
        F[f"{name}, mean"] = g[c].mean()
        F[f"{name}, SE"] = g[c].apply(sem)
    return F.reset_index(), feas, missing


def checks_table(E, A, checks):
    if len(A):
        for (key, r, case), a in A.groupby(["config", "rep", "case"]):
            a = a.dropna(subset=["E_D"]).sort_values("k")
            e = E[(E.config == key) & (E.rep == r)]
            chk = _chk_factory(checks, f"{key}_r{r:02d}")
            if len(a) and len(e) and a.k.iloc[0] == 0 and f"ED_{case}" in e:
                a0, e0 = a.iloc[0], e.iloc[0]
                chk(f"PatientAware {case} k=0", "cost = cost of the matching Baseline (1e-6 relative)",
                    abs(a0.cost - e0[f"cost ({case})"]) <= 1e-6 * a0.cost, f"{a0.cost:,.2f} vs {e0[f'cost ({case})']:,.2f}")
                chk(f"PatientAware {case} k=0", "E_D = E_D of the matching Baseline (1e-6)",
                    abs(a0.E_D - e0[f"ED_{case}"]) <= 1e-6, f"{a0.E_D:.6f} vs {e0[f'ED_{case}']:.6f}")
            if len(a) >= 2:
                chk(f"PatientAware {case}", "along k cost rises (does not fall)",
                    bool((a.cost.diff().dropna() >= -1e-6 * a.cost.max()).all()))
                chk(f"PatientAware {case}", "along k E_D falls (does not rise)", bool((a.E_D.diff().dropna() <= 1e-6).all()))
    CHK = pd.DataFrame(checks, columns=["instance", "model", "check", "result", "note"])
    res = CHK.result.where(~CHK.result.str.startswith("LOGGED"), "LOGGED")
    print(f"checks: {int((res == 'PASS').sum())} PASS, {int((res == 'FAIL').sum())} FAIL, {int((res == 'LOGGED').sum())} LOGGED")
    bad = CHK[CHK.result != "PASS"]
    if len(bad):
        print(bad.to_string(index=False))
    return CHK


def write_tables(out, E, A, CHK):
    out.mkdir(parents=True, exist_ok=True)
    first = ["config", "rep", "seed", "demand", "lines", "total lines", "load", "ND", "urgent share", "holding cost",
             "arrival days", "N", "n_urgent", "status", "ED_cap", "ED_worst", "ED_best", "C*"]
    E.reindex(columns=[c for c in first if c in E] + [c for c in E if c not in first]).to_csv(out / "baseline.csv", index=False)
    if len(A):
        firstA = (["config", "rep", "case", "k", "eps", "E_D", "patients saved", "C_eps", "cost", "extra cost", "extra cost (%)",
                   "cost manufacturing", "cost transport", "cost holding", "mean wait urgent", "mean wait regular"] + TA_COLS
                  + ["status"] + [f"step {i} {n} {x}" for i, n in ((1, "(min cost)"), (2, "(tie-break)"))
                                  for x in ("status", "solve (s)", "MIP gap")])
        A.sort_values(["config", "case", "rep", "k"]).reindex(
            columns=[c for c in firstA if c in A] + [c for c in A if c not in firstA]).to_csv(out / "patientaware_k.csv", index=False)
    CHK.to_csv(out / "checks.csv", index=False)
    secs = [E.filter(like="solve (s)").values.ravel()] + ([A.filter(like="solve (s)").values.ravel()] if len(A) else [])
    print(f"jobs: {len(E)} Baseline, {len(A)} PatientAware; time in solves {np.nansum(np.concatenate(secs)):,.0f} s; "
          f"peak memory {max(E.peak_memory_GB.max(), A.peak_memory_GB.max() if len(A) else 0):.2f} GB")


def level_table(E, key, curves):
    """Per level: patients, ED_cap, E_D of both Baselines, and per case and k extra cost and turnaround."""
    e = E[E.config == key]
    head = {"patients (mean)": e.N.mean(), "ED_cap (mean)": e.ED_cap.mean() if "ED_cap" in e else np.nan,
            "E_D worst-case Baseline (mean)": e.ED_worst.mean() if "ED_worst" in e else np.nan,
            "E_D best-case Baseline (mean)": e.ED_best.mean() if "ED_best" in e else np.nan,
            "replications": len(e), "infeasible replications": int((e.status == "infeasible").sum())}
    keep = ["patients saved", "extra cost (USD)", "turnaround urgent (days)", "turnaround regular (days)"]
    rows = []
    for case, F in curves.items():
        for _, f in F.iterrows():
            rows.append({**head, "case": case, "k": int(f.k), "n": int(f.n),
                         **{f"{c}, {s}": f[f"{c}, {s}"] for c in keep for s in ("mean", "SE")}})
    return pd.DataFrame(rows) if rows else pd.DataFrame([head])


# ----------------------------------------------------------------------------------------------------------------
# Figures (data only: bold title, panel labels, axis labels, legends inside top right)
# ----------------------------------------------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                         "axes.edgecolor": "black", "axes.linewidth": 0.8, "axes.grid": False, "axes.spines.top": True,
                         "axes.spines.right": True, "font.size": 10, "legend.frameon": False, "hatch.linewidth": 0.7})
    return plt


def _save(plt, fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"  saved {out / name}.png and .pdf")


def _headroom(ax, frac, min_span=1.0):
    """Room above the data for the legend; a minimum y range and x range of 1 when all points coincide."""
    lo, hi = ax.get_ylim()
    if hi - lo < min_span:
        mid = (hi + lo) / 2
        lo, hi = mid - min_span / 2, mid + min_span / 2
    ax.set_ylim(lo, hi + frac * (hi - lo))
    xlo, xhi = ax.get_xlim()
    if xhi - xlo < 1.0:
        ax.set_xlim(-0.5, 1.5)


def _usd(plt, ax):
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{round(v) + 0:,.0f}"))


def _series(ax, F, ycol, color, marker, ls, label, err=True):
    """One curve: mean +/- SE in x (patients saved) and y; the k = 0 (Baseline) point hollow."""
    x, y = F["patients saved, mean"], F[f"{ycol}, mean"]
    kw = dict(color=color, marker=marker, linestyle=ls, markersize=5, linewidth=1.5, label=label, zorder=2)
    if err:
        ax.errorbar(x, y, xerr=F["patients saved, SE"], yerr=F[f"{ycol}, SE"], capsize=3, **kw)
    else:
        ax.plot(x, y, **kw)
    k0 = F.k == 0
    if k0.any():
        ax.plot(x[k0], y[k0], marker=marker, markersize=8, markerfacecolor="white", markeredgecolor=color,
                markeredgewidth=1.5, linestyle="none", zorder=3)


def _hollow_handle(ax, color="black"):
    ax.plot([], [], marker="o", markersize=8, markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.5,
            linestyle="none", label="Baseline (k = 0)")


def _panel(ax, lab, xlabel="Patients saved vs Baseline", ncol=1):
    ax.set_title(lab, loc="left", fontsize=11)
    ax.set_xlabel(xlabel)
    ax.legend(loc="upper right", fontsize=8.5, ncol=ncol)


def fig_tradeoffs(fig_dir, curves, title):
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.3))
    for case, mk, ls in (("worst", "o", "-"), ("best", "s", "--")):
        if len(curves[case]):
            _series(axs[0], curves[case], "extra cost (USD)", CASES[case]["color"], mk, ls, CASES[case]["name"])
    _hollow_handle(axs[0])
    axs[0].set_ylabel("Extra cost vs Baseline (USD)")
    _usd(plt, axs[0])
    _headroom(axs[0], 0.0, min_span=1000.0)
    for ax, case in ((axs[1], "worst"), (axs[2], "best")):
        F = curves[case]
        if len(F):
            _series(ax, F, "turnaround urgent (days)", CASES[case]["color"], "o", "-", "Urgent patients")
            _series(ax, F, "turnaround regular (days)", CASES[case]["color"], "s", "--", "Regular patients")
        _hollow_handle(ax, CASES[case]["color"])
        ax.set_ylabel("Mean turnaround time (days)")
    for ax, lab, room in ((axs[0], "(a)", 0.3), (axs[1], "(b) Worst case", 0.45), (axs[2], "(c) Best case", 0.45)):
        _headroom(ax, room)
        _panel(ax, lab)
    fig.suptitle(title, fontweight="bold", fontsize=13)
    fig.tight_layout()
    _save(plt, fig, fig_dir, "fig_tradeoffs")


def fig_base_case(fig_dir, F, det, key, title):
    """Worst case: (a) cost per therapy by component, (b) extra cost, (c) facility use, (d) lines in use (replication 1)."""
    plt = _plt()
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.2))
    (a, b), (c, dd) = axs
    x = F["patients saved, mean"].values
    bottom = np.zeros(len(F))
    for comp, name, hatch in COMPONENTS:
        v = F[f"{comp} per therapy (USD), mean"].values
        a.bar(x, v, 0.6, bottom=bottom, color=TEAL if hatch is None else "white", edgecolor=TEAL, hatch=hatch,
              linewidth=0.8, label=name)
        bottom += v
    a.set_ylabel("Average cost per therapy (USD)")
    _usd(plt, a)
    _headroom(a, 0.35)
    _series(b, F, "extra cost (USD)", TEAL, "o", "-", "Worst case")
    _hollow_handle(b, TEAL)
    b.set_ylabel("Extra cost vs Baseline (USD)")
    _usd(plt, b)
    _headroom(b, 0.3)
    r1 = int(F.replications.iloc[0].split(",")[0])
    k_hi = int(F.k.max())
    plans = [("Worst-case Baseline", det.get((key, r1, "worst", "baseline")), dict(color=TEAL, linestyle="--")),
             ("Best-case Baseline", det.get((key, r1, "best", "baseline")), dict(color=PURPLE, linestyle=":")),
             (f"PatientAware, worst case, k = {k_hi}", det.get((key, r1, "worst", k_hi)), dict(color="#062F31", linestyle="-"))]
    base = I.load_base()
    fac_marker = dict(zip(base["M"], ["o", "s", "^"]))
    days = np.arange(1, ARRIVAL_DAYS + 1)
    cap_total = None
    for name, p_det, st in plans:
        if p_det is None:
            continue
        n = min(len(days), len(next(iter(p_det["use"].values()))))
        for m, use in p_det["use"].items():
            c.plot(days[:n], 100 * np.array(use[:n]) / p_det["lines"][m], marker=fac_marker[m], markevery=10, markersize=4,
                   linewidth=1.0, **st)
        dd.plot(days[:n], np.sum([p_det["use"][m][:n] for m in p_det["use"]], axis=0), linewidth=1.3, label=name, **st)
        cap_total = sum(p_det["lines"].values())
    for name, _, st in plans:
        c.plot([], [], label=name, **st)
    for m in base["M"]:
        c.plot([], [], color="black", marker=fac_marker[m], linestyle="none", markersize=5, label=base["CITY_SHORT_M"][m])
    if cap_total:
        dd.axhline(cap_total, color=RED, linewidth=1.3, label=f"Total capacity ({cap_total} lines)")
    c.set_ylabel(f"Use of each facility (% of its lines)\nreplication {r1}")
    dd.set_ylabel(f"Lines in use, all facilities\nreplication {r1}")
    _headroom(c, 0.8)
    _headroom(dd, 0.55)
    _panel(a, "(a)")
    _panel(b, "(b)")
    _panel(c, "(c)", "Day", ncol=2)
    _panel(dd, "(d)", "Day")
    for ax in (c, dd):
        ax.set_xlim(0, ARRIVAL_DAYS + 1)
    fig.suptitle(title + ", worst case", fontweight="bold", fontsize=13)
    fig.tight_layout()
    _save(plt, fig, fig_dir, "fig_base_case")


def fig_sensitivity(fig_dir, factor, title, levels):
    """levels: [(label, {case: F}, n_feasible, n_reps)]; panel (a) worst case, (b) best case."""
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    n = len(levels)
    for ax, case, lab in ((axs[0], "worst", "(a) Worst case"), (axs[1], "best", "(b) Best case")):
        shades = SHADES[case]
        idx = np.round(np.linspace(0, len(shades) - 1, n)).astype(int) if n > 1 else [2]
        for i, (label, curves, nf, nr) in enumerate(levels):
            col, mk = shades[idx[i]], MARKERS[i % len(MARKERS)]
            lab_i = label + (f" ({nr - nf} of {nr} infeasible)" if nf < nr else "")
            F = curves.get(case, pd.DataFrame())
            if F.empty:
                ax.plot([], [], color=col, marker=mk, label=lab_i + ", no result")
                continue
            _series(ax, F, "extra cost (USD)", col, mk, "-", lab_i, err=False)
        _hollow_handle(ax, CASES[case]["color"])
        ax.set_ylabel("Extra cost vs Baseline (USD)")
        _usd(plt, ax)
        _headroom(ax, 0.0, min_span=1000.0)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        _headroom(ax, 0.5)
        _panel(ax, lab)
    fig.suptitle(title, fontweight="bold", fontsize=13)
    fig.tight_layout()
    _save(plt, fig, fig_dir, f"fig_sensitivity_{factor}")


# ----------------------------------------------------------------------------------------------------------------
def report_base(out_dir, args):
    key = cfg_key(BASE, args.arrival_days)
    E, A, checks, det = collect(out_dir, [BASE], args.reps, args.arrival_days)
    if E.empty:
        print("no finished jobs")
        return
    out = out_dir / "base_case"
    write_tables(out, E, A, checks_table(E, A, checks))
    curves = {}
    for case in CASES:
        F, _, missing = curve(E, A, key, case)
        curves[case] = F
        if missing:
            print(f"  {case}: left out (not in every feasible replication): "
                  + "; ".join(f"k = {k} (missing replication {', '.join(map(str, r))})" for k, r in missing.items()))
    if not any(len(F) for F in curves.values()):
        print("no PatientAware results for the figures")
        return
    pd.concat([F.assign(case=c) for c, F in curves.items() if len(F)], ignore_index=True).to_csv(out / "curve_data.csv", index=False)
    title = f"{BASE['demand']} patients/year"
    fig_tradeoffs(out / "figures", curves, title)
    if len(curves["worst"]):
        fig_base_case(out / "figures", curves["worst"], det, key, title)


def report_sensitivity(out_dir, args, factors):
    cfgs = unique_cfgs(factors)
    E, A, checks, det = collect(out_dir, cfgs, args.reps, args.arrival_days)
    if E.empty:
        print("no finished jobs")
        return
    out = out_dir / "sensitivity"
    write_tables(out, E, A, checks_table(E, A, checks))
    (out / "tables").mkdir(parents=True, exist_ok=True)
    summary, all_curves = [], []
    for f in factors:
        title, overs = FACTORS[f]
        levels = []
        for i, o in enumerate(overs, 1):
            c = cfg_of(o)
            key = cfg_key(c, args.arrival_days)
            curves, feas_n = {}, 0
            for case in CASES:
                F, feas, _ = curve(E, A, key, case)
                curves[case] = F
                feas_n = max(feas_n, len(feas))
                if len(F):
                    all_curves.append(F.assign(factor=f, level=i, label=level_label(f, c), case=case, config=key))
            e = E[E.config == key]
            level_table(E, key, curves).to_csv(out / "tables" / f"{level_slug(f, c)}.csv", index=False)
            summary.append({"factor": f, "level": i, "label": level_label(f, c), "demand": c["demand"],
                            "lines": str(c["lines"]), "total lines": sum(c["lines"]), "load": load_of(c), "ND": c["ND"],
                            "urgent share": c["share"], "holding cost": c["hc"], "replications run": len(e),
                            "feasible replications": feas_n, "infeasible replications": int((e.status == "infeasible").sum()),
                            "patients (mean)": e.N.mean(), "ED_cap (mean)": e.ED_cap.mean() if "ED_cap" in e else np.nan,
                            "ED worst Baseline (mean)": e.ED_worst.mean() if "ED_worst" in e else np.nan,
                            "ED best Baseline (mean)": e.ED_best.mean() if "ED_best" in e else np.nan,
                            "last k, worst": int(curves["worst"].k.max()) if len(curves["worst"]) else np.nan,
                            "last k, best": int(curves["best"].k.max()) if len(curves["best"]) else np.nan, "config": key})
            levels.append((level_label(f, c), curves, feas_n, len(e)))
        fig_sensitivity(out / "figures", f, title, levels)
    L = pd.DataFrame(summary)
    L.to_csv(out / "levels.csv", index=False)
    if all_curves:
        pd.concat(all_curves, ignore_index=True).to_csv(out / "curve_data.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(L.drop(columns=["config"]).to_string(index=False, float_format=lambda x: f"{x:,.3f}"))


def unique_cfgs(factors):
    out = []
    for f in factors:
        for o in FACTORS[f][1]:
            c = cfg_of(o)
            if c not in out:
                out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--base-case", action="store_true", help="base case and its figures (<out>/base_case/)")
    mode.add_argument("--sensitivity", action="store_true", help="one-factor sensitivity (<out>/sensitivity/)")
    ap.add_argument("--factors", nargs="+", choices=list(FACTORS), default=list(FACTORS), help="sensitivity factors to run")
    ap.add_argument("--solver", choices=["gurobi", "highs"], default="gurobi")
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT, help="seconds per solve (default 3600)")
    ap.add_argument("--workers", type=int, default=1, help="solves run in parallel, one process each")
    ap.add_argument("--threads", type=int, help="solver threads per solve (default: 1 with several workers, else all)")
    ap.add_argument("--max-mem-gb", type=float, help="memory cap per job process (Linux only)")
    ap.add_argument("--reps", type=int, default=REPS, help="replications (default 3)")
    ap.add_argument("--arrival-days", type=int, default=ARRIVAL_DAYS, help="arrival period in days (default 90; for tests)")
    ap.add_argument("--max-k", type=int, help="largest k to solve (default: all k with eps >= ED_cap; for tests)")
    ap.add_argument("--tables-only", action="store_true", help="tables and figures from the cache, no solves")
    ap.add_argument("--out", default=str(OUT_DIR), help="results folder (default results/)")
    args = ap.parse_args()
    out_dir = Path(args.out)
    (out_dir / "_cache").mkdir(parents=True, exist_ok=True)
    threads = args.threads if args.threads is not None else (0 if args.workers == 1 else 1)
    cfgs = [BASE] if args.base_case else unique_cfgs(args.factors)
    t0 = time.time()
    if not args.tables_only:
        run_all(cfgs, out_dir, args, threads)
        print(f"wall time of this run: {time.time() - t0:,.0f} s")
    if args.base_case:
        report_base(out_dir, args)
    else:
        report_sensitivity(out_dir, args, args.factors)


if __name__ == "__main__":
    main()
