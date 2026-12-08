"""Base case and one-factor sensitivity, holding cost removed (cost = manufacturing + transport).

Every run is a set of configurations (demand, lines, ND, urgent share). For each configuration and replication:
  ED_cap             min E_D subject to capacity only
  Baseline-Earliest  (a) min cost -> C*; (b) min total waiting days sum_p W_p s.t. cost <= C*(1 + 1e-6)
                     (no patient state or risk); its E_D is ED_earliest
  PatientAware       at eps = ED_earliest - k, k = 0, 1, 2, ... while eps >= ED_cap, in two steps:
                     (1) min cost s.t. E_D <= eps -> C_eps; (2) min sum_p W_p s.t. cost <= C_eps(1 + 1e-6), E_D <= eps
W_p = manufacturing start day - arrival day at the facility; turnaround = delivery day - collection day (TRT).
Instances: Poisson arrivals on collection days 1..90 at demand / 365 per day; seed 900,000 + demand + replication
(the same patients for every lines / ND / urgent-share level at one demand). Horizon = last collection day + ND + 2.
A replication whose ED_cap is infeasible is reported as infeasible and has no PatientAware runs.

Averaging: for each configuration and k, mean and SE across the feasible replications; a k is used only if every
feasible replication has it, so every point of a curve averages over the same replications.

--base-case    C3 (4, 4, 10), 1,000 per year, ND 52, 30% urgent. Four-panel figure: (a) cost per therapy by component,
               (b) extra cost vs patients saved, (c) facility use over time, (d) lines in use with the capacity line
               ((c) and (d) for replication 1); and the two-panel trade-off figure (extra cost; turnaround of urgent
               and regular patients). Tables and figures in <out>/base_case/.
--sensitivity  One factor at a time around the base case (the base case is one level of every factor):
                 demand   1,000 (4, 4, 10); 1,500 (10, 10, 10); 2,000 (10, 10, 20); 3,000 (20, 20, 20)
                 capacity 1,000 per year, C3 scaled to 14, 18, 22, 26, 30 total lines (largest remainder)
                 ND       36, 41, 52, 63 days
                 urgent   10%, 20%, 30%
               One figure per factor: extra cost vs patients saved, one curve per level; and the two-panel
               trade-off figure for every level (<out>/sensitivity/figures/tradeoffs/). In <out>/sensitivity/.
All solves are cached in <out>/_cache/ (shared by both runs); rerunning the same command resumes.

Usage
  python run_experiments.py --base-case --solver gurobi --workers 4 --time-limit 3600
  python run_experiments.py --sensitivity --solver gurobi --workers 4 --time-limit 3600
  python run_experiments.py --sensitivity --factors ND urgent ...      # some factors only
  python run_experiments.py --base-case --tables-only                  # tables and figures from the cache
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import instances as I
import model as M
from run_scan90 import (TA_COLS, _chk_factory, _dump, _evaluate, _load, peak_memory_gb, run_jobs, sem, tradeoff_model,
                        turnaround)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results_experiments"
ARRIVAL_DAYS = 90
SEED0 = 900_000
REPS = 3
TIME_LIMIT = 3600.0
TEAL, PURPLE = "#138D90", "#9B1B8F"
LEVEL_COLORS = ["#0B5557", "#138D90", "#6FC0C2", "#C77DBE", "#9B1B8F", "#5E1057"]   # dark teal ... dark purple
MARKERS = ["o", "s", "^", "D", "v", "P"]


def scaled_lines(total, base=(4, 4, 10)):
    """C3 lines scaled in proportion to `total`, rounded by largest remainder (ties to the facility listed first)."""
    exact = np.array(base, dtype=float) * total / sum(base)
    lines = np.floor(exact).astype(int)
    rem = exact - lines
    for i in sorted(range(len(base)), key=lambda i: (-round(rem[i], 9), i))[:total - lines.sum()]:
        lines[i] += 1
    return tuple(int(x) for x in lines)


BASE = dict(demand=1000, lines=(4, 4, 10), ND=52, share=0.30)
FACTORS = {     # factor: (figure title, [level overrides of BASE])
    "demand": ("Demand (system size)", [dict(demand=1000, lines=(4, 4, 10)), dict(demand=1500, lines=(10, 10, 10)),
                                        dict(demand=2000, lines=(10, 10, 20)), dict(demand=3000, lines=(20, 20, 20))]),
    "capacity": ("Capacity (1,000 patients/year)", [dict(lines=scaled_lines(t)) for t in (14, 18, 22, 26, 30)]),
    "ND": ("Delivery deadline ND", [dict(ND=n) for n in (36, 41, 52, 63)]),
    "urgent": ("Urgent share", [dict(share=s) for s in (0.10, 0.20, 0.30)]),
}


def cfg_of(over):
    return {**BASE, **over}


def cfg_key(cfg, days):
    return f"A{days}_D{cfg['demand']}_L{'-'.join(map(str, cfg['lines']))}_ND{cfg['ND']}_U{round(100 * cfg['share'])}"


def load_of(cfg):
    return cfg["demand"] / 365 * I.load_base()["T_MFE"] / sum(cfg["lines"])


def level_label(factor, cfg):
    tag = " (base)" if cfg == BASE else ""
    lines = f"({', '.join(map(str, cfg['lines']))})"
    return {"demand": f"{cfg['demand']:,}/yr, {lines}, {sum(cfg['lines'])} lines",
            "capacity": f"{sum(cfg['lines'])} lines {lines}",
            "ND": f"ND {cfg['ND']} days",
            "urgent": f"{round(100 * cfg['share'])}% urgent"}[factor] + tag


# ----------------------------------------------------------------------------------------------------------------
# Jobs
# ----------------------------------------------------------------------------------------------------------------
def make_instance(cfg, r, days):
    seed = SEED0 + cfg["demand"] + r
    pat = I.generate_poisson(days, I.daily_rates(days, cfg["demand"]), cfg["share"], seed)
    d = I.make_data_continuous(pat, cfg["ND"], cfg["lines"])
    return seed, pat, d, M.enumerate_plans(d, holding=False)


def plan_details(d, tab):
    """Cost by component (manufacturing, outbound, return) and lines in use per facility on days 1..NT."""
    manu = float(sum(d["CVM"][m] for m in tab.facility))
    out = float(sum(d["TT1"][c, m, j] * d["U1"][c, m, j] for c, m, j in zip(tab.site, tab.facility, tab.j1)))
    ret = float(sum(d["TT2"][m, h, j] * d["U2"][m, h, j] for m, h, j in zip(tab.facility, tab.hospital, tab.j2)))
    T, NT = d["T_MFE"], d["NT"]
    use = {}
    for m in d["M"]:
        cnt = np.zeros(NT + 2, int)
        for t0 in tab.start[tab.facility == m].astype(int):
            cnt[t0:min(t0 + T, NT + 1)] += 1
        use[m] = cnt[1:NT + 1].tolist()
    return {"cost manufacturing": manu, "cost outbound": out, "cost return": ret, "use": use,
            "lines": {m: int(d["FCAP"][m]) for m in d["M"]}}


def _common(job_cfg, r, days, inst):
    seed, pat, d, plans = make_instance(job_cfg, r, days)
    row = {"instance": inst, "config": cfg_key(job_cfg, days), "demand": job_cfg["demand"], "lines": str(job_cfg["lines"]),
           "total lines": sum(job_cfg["lines"]), "ND": job_cfg["ND"], "urgent share": job_cfg["share"],
           "arrival days": days, "load": load_of(job_cfg), "rep": r, "seed": seed, "N": len(pat),
           "n_urgent": int((pat["class"] == "U").sum()), "NT": d["NT"], "n_plans": len(plans)}
    return d, plans, row


def _record(row, label, s):
    row.update({f"{label} status": s["status"], f"{label} solve (s)": s["solve_s"], f"{label} MIP gap": s["mip_gap"]})


def _details_check(chk, label, det, tab):
    tot = det["cost manufacturing"] + det["cost outbound"] + det["cost return"]
    chk(label, "cost components add up to the plan cost (1e-6 relative)", abs(tot - tab.cost.sum()) <= 1e-6 * tot)


def base_job(job):
    """ED_cap and Baseline-Earliest for one configuration and replication."""
    cfg, r, days, out_dir, solver, time_limit, threads = job
    t0 = time.time()
    inst = f"{cfg_key(cfg, days)}_r{r:02d}_earliest"
    checks = []
    chk = _chk_factory(checks, inst)
    d, plans, row = _common(cfg, r, days, inst)
    det = None
    if len({k[0] for k in plans}) < row["N"]:
        row.update(status="infeasible", note="a patient has no admissible plan within ND")
    else:
        mdl = tradeoff_model(d, plans)
        opt = M.new_solver(solver, time_limit, threads)
        s = M.solve(opt, mdl, "ED")
        _record(row, "ED_cap", s)
        m_cap, _ = _evaluate(d, plans, mdl, chk, "ED_cap", s)
        if m_cap is None:
            row["status"] = "infeasible" if s["status"] == "infeasible" else f"ED_cap {s['status']}"
        else:
            row["ED_cap"] = m_cap["E_D"]
            sa = M.solve(opt, mdl, "cost")
            _record(row, "Earliest step 1 (min cost)", sa)
            chk("Baseline-Earliest step 1", "solve optimal or logged",
                True if sa["status"] == "optimal" else f"LOGGED ({sa['status']}, gap {sa['mip_gap']:.2e})")
            if sa["has_solution"]:
                C_star = sa["objective"]
                cap = C_star * (1 + M.TIE_TOL)
                row["C*"] = C_star
                sb = M.solve(opt, mdl, "wait", cost_cap=cap)
                _record(row, "Earliest step 2 (min waiting)", sb)
                m_e, tab = _evaluate(d, plans, mdl, chk, "Baseline-Earliest", sb)
                if m_e is not None:
                    det = plan_details(d, tab)
                    _details_check(chk, "Baseline-Earliest", det, tab)
                    row.update({"ED_earliest": m_e["E_D"], "cost, Baseline-Earliest": m_e["cost"], **turnaround(tab),
                                **{k: v for k, v in det.items() if k.startswith("cost ")}})
                    chk("Baseline-Earliest", "step 2 keeps the minimum cost (within 1e-6 relative)",
                        m_e["cost"] <= cap + 1e-6, f"{m_e['cost']:,.2f} vs C* {C_star:,.2f}")
                    chk("Baseline-Earliest", "ED_cap <= ED_earliest", row["ED_cap"] <= m_e["E_D"] + 1e-6)
            st = [v for k_, v in row.items() if k_.endswith(" status")]
            row["status"] = "optimal" if len(st) == 3 and all(v == "optimal" for v in st) else "not optimal (see the solve statuses)"
    row.update({"seconds": time.time() - t0, "peak_memory_GB": peak_memory_gb()})
    _dump(Path(out_dir) / "_cache" / f"{inst}.pkl", dict(row=row, checks=checks, details=det))


def pa_job(job):
    """PatientAware (two steps) at eps = ED_earliest - k for one configuration and replication."""
    cfg, r, k, eps, cost_e, days, out_dir, solver, time_limit, threads = job
    t0 = time.time()
    inst = f"{cfg_key(cfg, days)}_r{r:02d}_k{k:02d}"
    label = f"PatientAware k={k}"
    checks = []
    chk = _chk_factory(checks, inst)
    d, plans, row = _common(cfg, r, days, inst)
    row.update(k=k, eps=eps)
    mdl = tradeoff_model(d, plans)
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
        s2 = M.solve(opt, mdl, "wait", cost_cap=cap, eps=eps)
        _record(row, "step 2 (min waiting)", s2)
        m, tab = _evaluate(d, plans, mdl, chk, label, s2, eps=eps)
        if m is not None:
            det = plan_details(d, tab)
            _details_check(chk, label, det, tab)
            inc = m["cost"] - cost_e
            row.update({"E_D": m["E_D"], "cost": m["cost"], "extra cost": inc, "extra cost (%)": 100 * inc / cost_e,
                        **turnaround(tab), **{k_: v for k_, v in det.items() if k_.startswith("cost ")}})
            chk(label, "step 2 keeps the minimum cost (within 1e-6 relative)", m["cost"] <= cap + 1e-6,
                f"{m['cost']:,.2f} vs C_eps {C_eps:,.2f}")
            chk(label, "cost >= cost of Baseline-Earliest (within 1e-6 relative)",
                m["cost"] >= cost_e * (1 - M.TIE_TOL) - 1e-6, f"{m['cost']:,.2f} vs {cost_e:,.2f}")
    row["status"] = ("optimal" if row.get("step 1 (min cost) status") == "optimal"
                     and row.get("step 2 (min waiting) status") == "optimal" else "not optimal (see the solve statuses)")
    row["MIP gap (max of the two steps)"] = np.nanmax([row["step 1 (min cost) MIP gap"],
                                                      row.get("step 2 (min waiting) MIP gap", np.nan)])
    row.update({"seconds": time.time() - t0, "peak_memory_GB": peak_memory_gb()})
    _dump(Path(out_dir) / "_cache" / f"{inst}.pkl", dict(row=row, checks=checks, details=det))


def pa_keys(out_dir, cfg, reps, days, max_k=None):
    keys = []
    for r in range(1, reps + 1):
        c = out_dir / "_cache" / f"{cfg_key(cfg, days)}_r{r:02d}_earliest.pkl"
        if not c.exists():
            continue
        row = _load(c)["row"]
        if "ED_earliest" not in row:
            continue
        e, cap = row["ED_earliest"], row["ED_cap"]
        k = 0
        while e - k >= cap - 1e-9 and (max_k is None or k <= max_k):
            keys.append((r, k, max(e - k, cap), row["cost, Baseline-Earliest"]))
            k += 1
    return keys


def run_all(cfgs, out_dir, args, threads):
    cache = lambda n: out_dir / "_cache" / f"{n}.pkl"
    base = [(c, r) for c in cfgs for r in range(1, args.reps + 1)]
    print(f"{len(cfgs)} configuration(s) x {args.reps} replication(s): ED_cap + Baseline-Earliest "
          f"(solver {args.solver}, {args.workers} worker(s), time limit {args.time_limit:.0f} s per solve)", flush=True)
    run_jobs(base_job, [(c, r, args.arrival_days, str(out_dir), args.solver, args.time_limit, threads) for c, r in base],
             [f"{cfg_key(c, args.arrival_days)}_r{r:02d}_earliest" for c, r in base], cache, args.workers,
             max_mem_gb=args.max_mem_gb)
    jobs, names = [], []
    for c in cfgs:
        for r, k, eps, cost_e in pa_keys(out_dir, c, args.reps, args.arrival_days, args.max_k):
            jobs.append((c, r, k, eps, cost_e, args.arrival_days, str(out_dir), args.solver, args.time_limit, threads))
            names.append(f"{cfg_key(c, args.arrival_days)}_r{r:02d}_k{k:02d}")
    order = sorted(range(len(jobs)), key=lambda i: (jobs[i][2], i))          # k = 0 of every configuration first
    print(f"PatientAware: {len(jobs)} two-step solves", flush=True)
    run_jobs(pa_job, [jobs[i] for i in order], [names[i] for i in order], cache, args.workers, max_mem_gb=args.max_mem_gb)


# ----------------------------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------------------------
def collect(out_dir, cfgs, reps, days):
    """Rows of Baseline-Earliest (E) and PatientAware (A) with their plan details, and all checks."""
    E, A, checks, det = [], [], [], {}
    for c in cfgs:
        key = cfg_key(c, days)
        for r in range(1, reps + 1):
            f = out_dir / "_cache" / f"{key}_r{r:02d}_earliest.pkl"
            if f.exists():
                res = _load(f)
                E.append(res["row"])
                checks += res["checks"]
                det[key, r, "E"] = res["details"]
            for f in sorted((out_dir / "_cache").glob(f"{key}_r{r:02d}_k*.pkl")):
                res = _load(f)
                A.append(res["row"])
                checks += res["checks"]
                det[key, r, res["row"]["k"]] = res["details"]
    return pd.DataFrame(E), pd.DataFrame(A), checks, det


def curve(E, A, key):
    """Per k for one configuration: mean and SE across the feasible replications, k only if every one has it."""
    feas = sorted(E[(E.config == key) & E.ED_earliest.notna()].rep) if "ED_earliest" in E else []
    a = A[(A.config == key) & A.E_D.notna()] if len(A) and "E_D" in A else pd.DataFrame()
    if not feas or a.empty:
        return pd.DataFrame(), feas, {}
    have = a.groupby("k").rep.apply(lambda s: sorted(s.unique()))
    ks = [k for k in have.index if have[k] == feas]
    missing = {int(k): [r for r in feas if r not in have[k]] for k in have.index if have[k] != feas}
    comps = ("cost manufacturing", "cost outbound", "cost return")
    a = a.assign(**{f"{c} per therapy": a[c] / a.N for c in comps})
    g = a[a.k.isin(ks)].groupby("k")
    F = pd.DataFrame({"replications": ", ".join(map(str, feas)), "n": g.size()})
    cols = {"extra cost": "extra cost (USD)", "E_D": "E_D", "turnaround mean (urgent)": "turnaround urgent (days)",
            "turnaround mean (regular)": "turnaround regular (days)",
            **{f"{c} per therapy": f"{c} per therapy (USD)" for c in comps}}
    for c, name in cols.items():
        F[f"{name}, mean"] = g[c].mean()
        F[f"{name}, SE"] = g[c].apply(sem)
    return F.reset_index(), feas, missing


def checks_table(E, A, checks, keys):
    for key in keys:
        e_all = E[E.config == key] if len(E) else E
        for r, a in (A[A.config == key].groupby("rep") if len(A) else []):
            a = a.dropna(subset=["E_D"]).sort_values("k")
            e = e_all[e_all.rep == r]
            chk = _chk_factory(checks, f"{key}_r{r:02d}")
            if len(a) and len(e) and a.k.iloc[0] == 0:
                a0, e0 = a.iloc[0], e.iloc[0]
                chk("PatientAware k=0", "cost = cost of Baseline-Earliest (1e-6 relative)",
                    abs(a0.cost - e0["cost, Baseline-Earliest"]) <= 1e-6 * a0.cost)
                chk("PatientAware k=0", "total waiting days = Baseline-Earliest",
                    a0["total waiting days"] == e0["total waiting days"])
            if len(a) >= 2:
                chk("PatientAware", "along k cost rises (does not fall)",
                    bool((a.cost.diff().dropna() >= -1e-6 * a.cost.max()).all()))
                chk("PatientAware", "along k E_D falls (does not rise)", bool((a.E_D.diff().dropna() <= 1e-6).all()))
    CHK = pd.DataFrame(checks, columns=["instance", "model", "check", "result", "note"])
    res = CHK.result.where(~CHK.result.str.startswith("LOGGED"), "LOGGED")
    print(f"checks: {int((res == 'PASS').sum())} PASS, {int((res == 'FAIL').sum())} FAIL, {int((res == 'LOGGED').sum())} LOGGED")
    bad = CHK[CHK.result != "PASS"]
    if len(bad):
        print(bad.to_string(index=False))
    return CHK


E_COLS = (["config", "rep", "seed", "demand", "lines", "total lines", "load", "ND", "urgent share", "arrival days", "N",
           "n_urgent", "NT", "n_plans", "status", "ED_cap", "ED_earliest", "C*", "cost, Baseline-Earliest",
           "cost manufacturing", "cost outbound", "cost return", "total waiting days"] + TA_COLS
          + [f"{s} {x}" for s in ("ED_cap", "Earliest step 1 (min cost)", "Earliest step 2 (min waiting)")
             for x in ("status", "solve (s)", "MIP gap")] + ["seconds", "peak_memory_GB"])
A_COLS = (["config", "rep", "k", "eps", "E_D", "C_eps", "cost", "extra cost", "extra cost (%)", "cost manufacturing",
           "cost outbound", "cost return", "total waiting days"] + TA_COLS
          + ["status"] + [f"{s} {x}" for s in ("step 1 (min cost)", "step 2 (min waiting)") for x in ("status", "solve (s)", "MIP gap")]
          + ["N", "n_plans", "seconds", "peak_memory_GB"])


def write_tables(out, E, A, CHK):
    out.mkdir(parents=True, exist_ok=True)
    E.reindex(columns=[c for c in E_COLS if c in E] + [c for c in E if c not in E_COLS]).to_csv(out / "baseline_earliest.csv", index=False)
    if len(A):
        A = A.sort_values(["config", "rep", "k"])
        A.reindex(columns=[c for c in A_COLS if c in A] + [c for c in A if c not in A_COLS]).to_csv(out / "patientaware_k.csv", index=False)
    CHK.to_csv(out / "checks.csv", index=False)
    solve_cols = [c for c in list(E) + list(A) if c.endswith("solve (s)")]
    t = pd.concat([E[[c for c in solve_cols if c in E]], A[[c for c in solve_cols if c in A]]], axis=1) if len(A) else E
    print(f"jobs: {len(E)} Baseline-Earliest, {len(A)} PatientAware; time in solves {np.nansum(t.filter(like='solve (s)').values):,.0f} s; "
          f"peak memory {max(E.peak_memory_GB.max(), A.peak_memory_GB.max() if len(A) else 0):.2f} GB")


# ----------------------------------------------------------------------------------------------------------------
# Figures (data only: titles, panel labels, axis labels, legends)
# ----------------------------------------------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                         "axes.edgecolor": "black", "axes.linewidth": 0.8, "axes.grid": False, "axes.spines.top": True,
                         "axes.spines.right": True, "font.size": 10, "legend.frameon": False})
    return plt


def _save(plt, fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"  saved {out / name}.png and .pdf")


def _headroom(ax, frac):
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + frac * (hi - lo))


def _usd(plt, ax):
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))


SOLID = dict(color=TEAL, marker="o", linestyle="-", markersize=5, capsize=3, linewidth=1.6)
DASHED = dict(color=PURPLE, marker="s", linestyle="--", markersize=5, capsize=3, linewidth=1.6)


def tradeoff_figure(fig_dir, F, title, name):
    """Two panels against patients saved: (a) extra cost, (b) mean turnaround of urgent and regular patients."""
    plt = _plt()
    ks = list(F.k)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.errorbar(F.k, F["extra cost (USD), mean"], yerr=F["extra cost (USD), SE"], label="PatientAware", **SOLID)
    ax1.set_ylabel("Extra cost vs Baseline (USD)")
    _usd(plt, ax1)
    ax2.errorbar(F.k, F["turnaround urgent (days), mean"], yerr=F["turnaround urgent (days), SE"], label="Urgent patients", **SOLID)
    ax2.errorbar(F.k, F["turnaround regular (days), mean"], yerr=F["turnaround regular (days), SE"], label="Regular patients", **DASHED)
    ax2.set_ylabel("Mean turnaround time (days)")
    for ax, lab, room in ((ax1, "(a)", 0.25), (ax2, "(b)", 0.45)):
        ax.set_xlabel("Patients saved vs Baseline")
        ax.set_xticks(ks)
        ax.set_title(lab, loc="left", fontsize=11)
        _headroom(ax, room)
        ax.legend(loc="upper right")
    fig.suptitle(title, fontweight="bold", fontsize=13)
    fig.tight_layout()
    _save(plt, fig, fig_dir, name)


def level_title(factor, cfg):
    """Title of a level's trade-off figure: the demand, plus the level of the other factors."""
    t = f"{cfg['demand']} patients/year"
    lines = f"({', '.join(map(str, cfg['lines']))})"
    return {"demand": f"{t}, {sum(cfg['lines'])} lines {lines}", "capacity": f"{t}, {sum(cfg['lines'])} lines {lines}",
            "ND": f"{t}, ND {cfg['ND']} days", "urgent": f"{t}, {round(100 * cfg['share'])}% urgent"}[factor]


def level_name(factor, cfg):
    return {"demand": f"fig_tradeoffs_demand_{cfg['demand']}", "capacity": f"fig_tradeoffs_capacity_{sum(cfg['lines'])}lines",
            "ND": f"fig_tradeoffs_ND_{cfg['ND']}", "urgent": f"fig_tradeoffs_urgent_{round(100 * cfg['share'])}"}[factor]


def base_figures(out, F, cfg, det, key, E):
    plt = _plt()
    fig_dir = out / "figures"
    title = f"{cfg['demand']} patients/year"
    ks = list(F.k)
    tradeoff_figure(fig_dir, F, title, "fig_tradeoffs")
    # four-panel figure
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5))
    (a, b), (c, dd) = axs
    bottom = np.zeros(len(F))
    for comp, col, hatch, lab in (("cost manufacturing", TEAL, None, "Manufacturing"), ("cost outbound", PURPLE, None, "Outbound transport"),
                                  ("cost return", "#6FC0C2", "///", "Return transport")):
        v = F[f"{comp} per therapy (USD), mean"].values
        a.bar(F.k, v, 0.7, bottom=bottom, color=col, hatch=hatch, edgecolor="black", linewidth=0.5, label=lab)
        bottom += v
    a.set_ylabel("Cost per therapy (USD)")
    _usd(plt, a)
    b.errorbar(F.k, F["extra cost (USD), mean"], yerr=F["extra cost (USD), SE"], label="PatientAware", **SOLID)
    b.set_ylabel("Extra cost vs Baseline (USD)")
    _usd(plt, b)
    for ax in (a, b):
        ax.set_xlabel("Patients saved vs Baseline")
        ax.set_xticks(ks)
    _headroom(a, 0.45)
    _headroom(b, 0.25)
    # (c), (d): replication 1 (the first feasible replication), Baseline-Earliest and PatientAware at the largest k
    r1 = int(F.replications.iloc[0].split(",")[0])
    k_hi = int(F.k.max())
    eb, pk = det.get((key, r1, "E")), det.get((key, r1, k_hi))
    base = I.load_base()
    names = base["CITY_SHORT_M"]
    styles = [dict(color=TEAL, linestyle="-", marker="o"), dict(color=PURPLE, linestyle="--", marker="s"),
              dict(color="#0B5557", linestyle=":", marker="^")]
    if eb is not None:
        days = np.arange(1, len(next(iter(eb["use"].values()))) + 1)
        for (m, use), st in zip(eb["use"].items(), styles):
            c.plot(days, 100 * np.array(use) / eb["lines"][m], markevery=10, markersize=4, linewidth=1.2,
                   label=f"{names[m]} ({eb['lines'][m]} lines)", **st)
        dd.plot(days, np.sum([eb["use"][m] for m in eb["use"]], axis=0), markevery=10, markersize=4, linewidth=1.2,
                label="Baseline-Earliest", **styles[0])
        if pk is not None:
            dd.plot(days, np.sum([pk["use"][m] for m in pk["use"]], axis=0), markevery=10, markersize=4, linewidth=1.2,
                    label=f"PatientAware (k = {k_hi})", **styles[1])
        dd.axhline(sum(eb["lines"].values()), color="black", linestyle="-.", linewidth=1.0,
                   label=f"Capacity ({sum(eb['lines'].values())} lines)")
    c.set_ylabel(f"Lines in use (% of the facility's lines)\nBaseline-Earliest, replication {r1}")
    dd.set_ylabel(f"Lines in use, all facilities\nreplication {r1}")
    for ax, room in ((c, 0.6), (dd, 0.45)):
        ax.set_xlabel("Day")
        _headroom(ax, room)
    for ax, lab in ((a, "(a)"), (b, "(b)"), (c, "(c)"), (dd, "(d)")):
        ax.set_title(lab, loc="left", fontsize=11)
        ax.legend(loc="upper right", fontsize=9)
    fig.suptitle(title, fontweight="bold", fontsize=13)
    fig.tight_layout()
    _save(plt, fig, fig_dir, "fig_base_case")


def sensitivity_figure(out, factor, title, curves):
    """curves: [(label, F, n_feasible, n_reps)]; one curve per level, each ending at the level's last k."""
    plt = _plt()
    n = len(curves)
    idx = np.round(np.linspace(0, len(LEVEL_COLORS) - 1, n)).astype(int) if n > 1 else [1]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for i, (label, F, nf, nr) in enumerate(curves):
        col = LEVEL_COLORS[idx[i]]
        ls = "-" if idx[i] < len(LEVEL_COLORS) / 2 else "--"
        lab = label + (f" ({nr - nf} of {nr} replications infeasible)" if nf < nr else "")
        if F.empty:
            ax.plot([], [], color=col, linestyle=ls, marker=MARKERS[i % len(MARKERS)], label=lab + " – no result")
            continue
        ax.plot(F.k, F["extra cost (USD), mean"], color=col, linestyle=ls, marker=MARKERS[i % len(MARKERS)],
                markersize=5, linewidth=1.5, label=lab)
    ax.set_xlabel("Patients saved vs Baseline")
    ax.set_ylabel("Extra cost vs Baseline (USD)")
    _usd(plt, ax)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    _headroom(ax, 0.35)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_title(title, fontweight="bold", fontsize=12)
    fig.tight_layout()
    _save(plt, fig, out / "figures", f"fig_sensitivity_{factor}")


# ----------------------------------------------------------------------------------------------------------------
def report_base(out_dir, args):
    cfg = BASE
    key = cfg_key(cfg, args.arrival_days)
    E, A, checks, det = collect(out_dir, [cfg], args.reps, args.arrival_days)
    if E.empty:
        print("no finished jobs")
        return
    out = out_dir / "base_case"
    CHK = checks_table(E, A, checks, [key])
    write_tables(out, E, A, CHK)
    F, feas, missing = curve(E, A, key)
    if missing:
        print("  left out of the figures (not in every feasible replication): "
              + "; ".join(f"k = {k} (missing replication {', '.join(map(str, r))})" for k, r in missing.items()))
    if F.empty:
        print("no PatientAware results for the figures")
        return
    F.to_csv(out / "figure_data.csv", index=False)
    base_figures(out, F, cfg, det, key, E)


def report_sensitivity(out_dir, args, factors):
    cfgs = unique_cfgs(factors)
    E, A, checks, det = collect(out_dir, cfgs, args.reps, args.arrival_days)
    if E.empty:
        print("no finished jobs")
        return
    out = out_dir / "sensitivity"
    CHK = checks_table(E, A, checks, [cfg_key(c, args.arrival_days) for c in cfgs])
    write_tables(out, E, A, CHK)
    levels, curves_all = [], []
    for f in factors:
        title, overs = FACTORS[f]
        curves = []
        for i, o in enumerate(overs, 1):
            c = cfg_of(o)
            key = cfg_key(c, args.arrival_days)
            F, feas, missing = curve(E, A, key)
            e = E[E.config == key]
            levels.append({"factor": f, "level": i, "label": level_label(f, c), "config": key, "demand": c["demand"],
                           "lines": str(c["lines"]), "total lines": sum(c["lines"]), "load": load_of(c), "ND": c["ND"],
                           "urgent share": c["share"], "replications run": len(e), "feasible replications": len(feas),
                           "infeasible replications": int((e.status == "infeasible").sum()),
                           "last k in every feasible replication": int(F.k.max()) if len(F) else np.nan,
                           "k left out (missing in a replication)": "; ".join(f"{k}: {r}" for k, r in missing.items()),
                           "ED_cap (mean)": e.ED_cap.mean() if "ED_cap" in e else np.nan,
                           "ED_earliest (mean)": e.ED_earliest.mean() if "ED_earliest" in e else np.nan})
            if len(F):
                curves_all.append(F.assign(factor=f, level=i, label=level_label(f, c), config=key))
            curves.append((level_label(f, c), F, len(feas), len(e)))
            if len(F):
                tradeoff_figure(out / "figures" / "tradeoffs", F, level_title(f, c), level_name(f, c))
        sensitivity_figure(out, f, title, curves)
    L = pd.DataFrame(levels)
    L.to_csv(out / "levels.csv", index=False)
    if curves_all:
        pd.concat(curves_all, ignore_index=True).to_csv(out / "curve_data.csv", index=False)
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
    mode.add_argument("--sensitivity", action="store_true", help="one-factor sensitivity and its figures (<out>/sensitivity/)")
    ap.add_argument("--factors", nargs="+", choices=list(FACTORS), default=list(FACTORS), help="sensitivity factors to run")
    ap.add_argument("--solver", choices=["highs", "gurobi"], default="highs")
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT, help="seconds per solve (default 3600)")
    ap.add_argument("--workers", type=int, default=1, help="solves run in parallel, one process each")
    ap.add_argument("--threads", type=int, help="solver threads per solve (default: 1 with several workers, else all)")
    ap.add_argument("--max-mem-gb", type=float, help="memory cap per job process (Linux only)")
    ap.add_argument("--reps", type=int, default=REPS, help="replications (default 3)")
    ap.add_argument("--arrival-days", type=int, default=ARRIVAL_DAYS, help="arrival period in days (default 90; for tests)")
    ap.add_argument("--max-k", type=int, help="largest k to solve (default: all k with eps >= ED_cap; for tests)")
    ap.add_argument("--tables-only", action="store_true", help="tables and figures from the cache, no solves")
    ap.add_argument("--out", default=str(OUT_DIR), help="results folder (default results_experiments/)")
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
