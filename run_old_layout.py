"""Base-case trade-off figure in the layout of the old Part 1 figure, replication 1.

Reuses the base-case results of run_experiments.py (results/_cache/: ED_cap, worst-case and best-case Baseline); a
replication whose Baseline results are missing is solved first (only for the replications in --solve-reps).
PatientAware (best-case tie-break): min cost s.t. E_D <= eps -> C_eps; then min E_D s.t. cost <= C_eps(1 + 1e-6) and
E_D <= eps, at eps = ED_best - f (ED_best - ED_cap), f = 25, 50, 75, 100% (0% is the best-case Baseline itself).

Figure (two panels, x = E_D): (a) total cost (thousand USD), PatientAware curve from the best-case Baseline (0%) to
100%, each point labelled with its %; best-case Baseline filled diamond, worst-case Baseline hollow square;
(b) mean turnaround of urgent and regular patients at the same points. Table for all 3 replications: worst-case and
best-case Baseline E_D, ED_cap and the total cost at 0, 25, 50, 75, 100%, with a note on what still needs a run.
Outputs in <out>/base_case/old_layout/ (fig_old_layout.png and .pdf, table.csv).

Usage
  python run_old_layout.py --workers 4 --threads 1                 # Gurobi, replication 1
  python run_old_layout.py --solve-reps 1 2 3 --workers 4          # also the levels of replications 2 and 3
  python run_old_layout.py --tables-only                           # figure and table from the cache
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import model as M
import run_experiments as X
from common import _chk_factory, _dump, _load, peak_memory_gb, run_jobs

LEVELS = [25, 50, 75, 100]
REPS_TABLE = [1, 2, 3]


def base_name(key, r):
    return f"{key}_r{r:02d}_baseline"


def level_name(key, r, pct):
    return f"{key}_r{r:02d}_best_pct{pct:03d}"


def level_job(job):
    """PatientAware with the best-case tie-break at eps = ED_best - pct% (ED_best - ED_cap)."""
    cfg, r, pct, eps, days, out_dir, solver, time_limit, threads = job
    t0 = time.time()
    key = X.cfg_key(cfg, days)
    inst = level_name(key, r, pct)
    label = f"PatientAware best {pct}%"
    checks = []
    chk = _chk_factory(checks, inst)
    seed, pat, d, plans = X.make_instance(cfg, r, days)
    row = X._common_row(cfg, r, days, inst, pat, d, plans, seed)
    row.update(level=pct, eps=eps)
    mdl = M.build_model(d, plans)
    opt = M.new_solver(solver, time_limit, threads)
    s1 = M.solve(opt, mdl, "cost", eps=eps)
    X._record(row, "step 1 (min cost)", s1)
    chk(f"{label} step 1", "solve optimal or logged", True if s1["status"] == "optimal"
        else f"LOGGED ({s1['status']}, gap {s1['mip_gap']:.2e})" if s1["has_solution"] else f"LOGGED ({s1['status']})")
    if s1["has_solution"]:
        C_eps = s1["objective"]
        cap = C_eps * (1 + M.TIE_TOL)
        row["C_eps"] = C_eps
        s2 = M.solve(opt, mdl, "ED", cost_cap=cap, eps=eps)
        X._record(row, "step 2 (min E_D)", s2)
        m, _ = X._solved_plan(d, plans, mdl, chk, label, s2, cfg["hc"], eps=eps)
        if m is not None:
            row.update({"E_D": m["E_D"], "cost": m["cost"], **{k: m[k] for k in X.PLAN_KEYS}})
            chk(label, "step 2 keeps the minimum cost (within 1e-6 relative)", m["cost"] <= cap + 1e-6,
                f"{m['cost']:,.2f} vs C_eps {C_eps:,.2f}")
    row["status"] = ("optimal" if row.get("step 1 (min cost) status") == "optimal"
                     and row.get("step 2 (min E_D) status") == "optimal" else "not optimal (see the solve statuses)")
    row.update({"seconds": time.time() - t0, "peak_memory_GB": peak_memory_gb()})
    _dump(Path(out_dir) / "_cache" / f"{inst}.pkl", dict(row=row, checks=checks))


def eps_of(brow, pct):
    return brow["ED_best"] - pct / 100 * (brow["ED_best"] - brow["ED_cap"])


def run(out_dir, args, threads):
    cfg, days = X.BASE, args.arrival_days
    key = X.cfg_key(cfg, days)
    cache = lambda n: out_dir / "_cache" / f"{n}.pkl"
    reps = sorted(set(args.solve_reps))
    missing = [r for r in reps if not cache(base_name(key, r)).exists()]
    if missing:
        print(f"Baseline results missing for replication(s) {missing}: solving them first", flush=True)
        run_jobs(X.base_job, [(cfg, r, days, str(out_dir), args.solver, args.time_limit, threads) for r in missing],
                 [base_name(key, r) for r in missing], cache, args.workers, max_mem_gb=args.max_mem_gb)
    else:
        print(f"Baseline results found for replication(s) {reps} (reused)", flush=True)
    jobs, names = [], []
    for r in reps:
        f = cache(base_name(key, r))
        if not f.exists():
            continue
        b = _load(f)["row"]
        if "ED_best" not in b:
            print(f"  replication {r}: no best-case Baseline ({b.get('status')}); skipped")
            continue
        for pct in LEVELS:
            jobs.append((cfg, r, pct, eps_of(b, pct), days, str(out_dir), args.solver, args.time_limit, threads))
            names.append(level_name(key, r, pct))
    print(f"PatientAware: {len(jobs)} two-step solves (levels {LEVELS}%)", flush=True)
    run_jobs(level_job, jobs, names, cache, args.workers, max_mem_gb=args.max_mem_gb)


def collect(out_dir, days):
    key = X.cfg_key(X.BASE, days)
    rows, levels, checks = {}, {}, []
    for r in REPS_TABLE:
        f = out_dir / "_cache" / f"{base_name(key, r)}.pkl"
        if f.exists():
            res = _load(f)
            rows[r] = res["row"]
        for pct in LEVELS:
            f = out_dir / "_cache" / f"{level_name(key, r, pct)}.pkl"
            if f.exists():
                res = _load(f)
                levels[r, pct] = res["row"]
                checks += res["checks"]
    return rows, levels, checks


def table(rows, levels):
    out = []
    for r in REPS_TABLE:
        b = rows.get(r)
        t = {"replication": r}
        need = []
        if b is None or "ED_best" not in b:
            need.append("Baseline (run_experiments.py --base-case)")
            t.update({"E_D worst-case Baseline": np.nan, "E_D best-case Baseline": np.nan, "ED_cap": np.nan})
        else:
            t.update({"E_D worst-case Baseline": b.get("ED_worst", np.nan), "E_D best-case Baseline": b["ED_best"],
                      "ED_cap": b["ED_cap"], "total cost, worst-case Baseline (USD)": b.get("cost (worst)", np.nan)})
        t["total cost at 0% (best-case Baseline) (USD)"] = b.get("cost (best)", np.nan) if b else np.nan
        for pct in LEVELS:
            lv = levels.get((r, pct))
            t[f"eps at {pct}%"] = lv["eps"] if lv else (eps_of(b, pct) if b and "ED_best" in b else np.nan)
            t[f"E_D at {pct}%"] = lv.get("E_D", np.nan) if lv else np.nan
            t[f"total cost at {pct}% (USD)"] = lv.get("cost", np.nan) if lv else np.nan
            if lv is None:
                need.append(f"{pct}%")
            elif lv.get("status") != "optimal":
                t[f"status at {pct}%"] = lv.get("status")
        t["still needs a run"] = "; ".join(need) if need else ""
        if need and any(n.endswith("%") for n in need):
            t["still needs a run"] += f"  (python run_old_layout.py --solve-reps {r})"
        out.append(t)
    return pd.DataFrame(out)


def figure(fig_dir, b, levels, r):
    plt = X._plt()
    pts = [(0, b["ED_best"], b["cost (best)"], b["turnaround mean (urgent) (best)"], b["turnaround mean (regular) (best)"])]
    for pct in LEVELS:
        lv = levels.get((r, pct))
        if lv and "E_D" in lv:
            pts.append((pct, lv["E_D"], lv["cost"], lv["turnaround mean (urgent)"], lv["turnaround mean (regular)"]))
    P = pd.DataFrame(pts, columns=["pct", "E_D", "cost", "urgent", "regular"])
    W = (b["ED_worst"], b["cost (worst)"], b["turnaround mean (urgent) (worst)"], b["turnaround mean (regular) (worst)"])
    fig, (a, c) = plt.subplots(1, 2, figsize=(12, 4.6))
    # (a) total cost
    a.plot(P.E_D, P.cost / 1e3, color=X.TEAL, marker="o", linestyle="-", markersize=6, linewidth=1.6, label="PatientAware")
    for _, p in P.iterrows():
        a.annotate(f"{int(p.pct)}%", (p.E_D, p.cost / 1e3), textcoords="offset points", xytext=(4, 7), fontsize=8.5)
    a.plot(P.E_D.iloc[0], P.cost.iloc[0] / 1e3, marker="D", markersize=9, color=X.PURPLE, linestyle="none",
           label="Best-case Baseline", zorder=4)
    a.plot(W[0], W[1] / 1e3, marker="s", markersize=9, markerfacecolor="white", markeredgecolor=X.PURPLE,
           markeredgewidth=1.6, linestyle="none", label="Worst-case Baseline", zorder=4)
    a.set_ylabel("Total cost (thousand USD)")
    a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    # (b) turnaround
    for col, color, mk, ls, name in (("urgent", X.TEAL, "o", "-", "Urgent patients"), ("regular", X.PURPLE, "o", "--", "Regular patients")):
        c.plot(P.E_D, P[col], color=color, marker=mk, linestyle=ls, markersize=5, linewidth=1.5, label=name)
        c.plot(P.E_D.iloc[0], P[col].iloc[0], marker="D", markersize=8, color=color, linestyle="none", zorder=4)
        c.plot(W[0], W[2 if col == "urgent" else 3], marker="s", markersize=8, markerfacecolor="white", markeredgecolor=color,
               markeredgewidth=1.5, linestyle="none", zorder=4)
    c.plot([], [], marker="D", markersize=8, color="black", linestyle="none", label="Best-case Baseline")
    c.plot([], [], marker="s", markersize=8, markerfacecolor="white", markeredgecolor="black", linestyle="none",
           label="Worst-case Baseline")
    c.set_ylabel("Mean turnaround time (days)")
    for ax, lab, room in ((a, "(a)", 0.35), (c, "(b)", 0.45)):
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + room * (hi - lo))
        xlo, xhi = ax.get_xlim()
        ax.set_xlim(xlo, xhi + 0.04 * (xhi - xlo))
        ax.set_title(lab, loc="left", fontsize=11)
        ax.set_xlabel("E_D (expected patients lost)")
        ax.legend(loc="upper right", fontsize=8.5)
    fig.suptitle(f"{X.BASE['demand']} patients/year (replication {r})", fontweight="bold", fontsize=13)
    fig.tight_layout()
    X._save(plt, fig, fig_dir, "fig_old_layout")


def report(out_dir, args):
    rows, levels, checks = collect(out_dir, args.arrival_days)
    od = out_dir / "base_case" / "old_layout"
    od.mkdir(parents=True, exist_ok=True)
    T = table(rows, levels)
    T.to_csv(od / "table.csv", index=False)
    if checks:
        C = pd.DataFrame(checks, columns=["instance", "model", "check", "result", "note"])
        C.to_csv(od / "checks.csv", index=False)
        res = C.result.where(~C.result.str.startswith("LOGGED"), "LOGGED")
        print(f"checks: {int((res == 'PASS').sum())} PASS, {int((res == 'FAIL').sum())} FAIL, {int((res == 'LOGGED').sum())} LOGGED")
        bad = C[C.result != "PASS"]
        if len(bad):
            print(bad.to_string(index=False))
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(T.set_index("replication").T.to_string(float_format=lambda x: f"{x:,.4f}"))
    r = args.rep
    b = rows.get(r)
    if b is None or "ED_best" not in b:
        print(f"no Baseline results for replication {r}: no figure")
        return
    if not all((r, p) in levels for p in LEVELS):
        print(f"  replication {r}: levels missing {[p for p in LEVELS if (r, p) not in levels]}%; the figure shows the rest")
    figure(od, b, levels, r)
    print(f"  saved {od / 'table.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rep", type=int, default=1, help="replication shown in the figure (default 1)")
    ap.add_argument("--solve-reps", type=int, nargs="+", default=[1], help="replications whose levels are solved (default 1)")
    ap.add_argument("--solver", choices=["gurobi", "highs"], default="gurobi")
    ap.add_argument("--time-limit", type=float, default=X.TIME_LIMIT, help="seconds per solve (default 3600)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--max-mem-gb", type=float)
    ap.add_argument("--arrival-days", type=int, default=X.ARRIVAL_DAYS, help="arrival period (default 90; for tests)")
    ap.add_argument("--tables-only", action="store_true", help="figure and table from the cache, no solves")
    ap.add_argument("--out", default=str(X.OUT_DIR), help="results folder of run_experiments.py (default results/)")
    args = ap.parse_args()
    out_dir = Path(args.out)
    (out_dir / "_cache").mkdir(parents=True, exist_ok=True)
    threads = args.threads if args.threads is not None else (0 if args.workers == 1 else 1)
    t0 = time.time()
    if not args.tables_only:
        run(out_dir, args, threads)
        print(f"wall time of this run: {time.time() - t0:,.0f} s")
    report(out_dir, args)


if __name__ == "__main__":
    main()
