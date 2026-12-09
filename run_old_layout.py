"""Base-case trade-off figure in the layout of the old Part 1 figure, replication 1 by default.

Two curves, each from its own Baseline with its own tie-break (as in run_experiments.py):
  worst case  PatientAware min cost s.t. E_D <= eps -> C_eps; then MAX E_D s.t. cost <= C_eps(1 + 1e-6), E_D <= eps;
              eps = E_D(worst-case Baseline) - k
  best case   the same with MIN E_D in the second step; eps = E_D(best-case Baseline) - k
k = 0, 1, 2, ... while eps >= ED_cap, plus one last point at eps = ED_cap. Points already in <out>/_cache/ (from
run_experiments.py --base-case) are reused; only missing ones are solved. Baselines and ED_cap are reused too and solved
only if missing.

Figure (three panels; x = patients saved vs that curve's own Baseline, from the actual E_D of each solve):
  (a) total cost (thousand USD), worst case (teal) and best case (purple), Baselines (k = 0) as hollow markers;
  (b) mean turnaround of urgent and regular patients, worst case; (c) the same, best case.
Table for replications 1-3: E_D of both Baselines, ED_cap and the total cost at each k and at ED_cap for both curves,
with a column saying what still needs a run. Outputs in <out>/base_case/old_layout/ (fig_old_layout.png and .pdf,
table.csv, checks.csv).

Usage
  python run_old_layout.py --workers 4 --threads 1                 # Gurobi, replication 1
  python run_old_layout.py --solve-reps 1 2 3 --workers 4          # also the missing points of replications 2 and 3
  python run_old_layout.py --tables-only                           # figure and table from the cache
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import run_experiments as X
from common import _load, run_jobs

REPS_TABLE = [1, 2, 3]


def base_name(key, r):
    return f"{key}_r{r:02d}_baseline"


def point_name(key, r, case, k):
    return f"{key}_r{r:02d}_{case}_cap" if k == "cap" else f"{key}_r{r:02d}_{case}_k{k:02d}"


def points(b):
    """[(case, k, eps)] for one replication's Baseline row: k = 0, 1, ... while eps >= ED_cap, then eps = ED_cap."""
    out = []
    for case in X.CASES:
        if f"ED_{case}" not in b:
            continue
        e, cap = b[f"ED_{case}"], b["ED_cap"]
        k = 0
        while e - k >= cap - 1e-9:
            out.append((case, k, max(e - k, cap)))
            k += 1
        if e - (k - 1) > cap + 1e-9:                  # the last k stops above ED_cap: add the point at ED_cap
            out.append((case, "cap", cap))
    return out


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
    jobs, names, have = [], [], 0
    for r in reps:
        f = cache(base_name(key, r))
        if not f.exists():
            continue
        b = _load(f)["row"]
        if "ED_best" not in b:
            print(f"  replication {r}: no Baseline ({b.get('status')}); skipped")
            continue
        for case, k, eps in points(b):
            n = point_name(key, r, case, k)
            if cache(n).exists():
                have += 1
                continue
            jobs.append((cfg, r, case, k, eps, b[f"cost ({case})"], b[f"ED_{case}"], days, str(out_dir), args.solver,
                         args.time_limit, threads, n))
            names.append(n)
    print(f"PatientAware: {have} point(s) reused from the cache, {len(jobs)} to solve (two steps each)", flush=True)
    run_jobs(X.pa_job, jobs, names, cache, args.workers, max_mem_gb=args.max_mem_gb)


def collect(out_dir, days):
    key = X.cfg_key(X.BASE, days)
    rows, pts, checks = {}, {}, []
    for r in REPS_TABLE:
        f = out_dir / "_cache" / f"{base_name(key, r)}.pkl"
        if not f.exists():
            continue
        res = _load(f)
        rows[r] = res["row"]
        checks += res["checks"]
        if "ED_best" not in res["row"]:
            continue
        for case, k, eps in points(res["row"]):
            f = out_dir / "_cache" / f"{point_name(key, r, case, k)}.pkl"
            if f.exists():
                res = _load(f)
                pts[r, case, k] = res["row"]
                checks += res["checks"]
            else:
                pts[r, case, k] = None
    return rows, pts, checks


def table(rows, pts):
    out = []
    for r in REPS_TABLE:
        b = rows.get(r)
        t = {"replication": r}
        if b is None or "ED_best" not in b:
            t["still needs a run"] = "Baseline and all points" + (f" (status: {b.get('status')})" if b else "")
            out.append(t)
            continue
        t.update({"E_D worst-case Baseline": b["ED_worst"], "E_D best-case Baseline": b["ED_best"], "ED_cap": b["ED_cap"]})
        need = []
        for case, k, eps in points(b):
            lab = f"{case}, {'ED_cap' if k == 'cap' else f'k={k}'}"
            row = pts.get((r, case, k))
            t[f"total cost (USD), {lab}"] = row.get("cost", np.nan) if row else np.nan
            if row is None:
                need.append(lab)
            elif row.get("status") != "optimal":
                t[f"status, {lab}"] = row.get("status")
        t["still needs a run"] = (f"{'; '.join(need)}  (python run_old_layout.py --solve-reps {r})" if need else "")
        out.append(t)
    T = pd.DataFrame(out)
    lead = ["replication", "E_D worst-case Baseline", "E_D best-case Baseline", "ED_cap"]
    cost_cols = sorted([c for c in T if c.startswith("total cost")],
                       key=lambda c: (0 if ", worst," in c else 1, 10 ** 6 if c.endswith("ED_cap") else int(c.split("k=")[1])))
    return T.reindex(columns=[c for c in lead if c in T] + cost_cols + [c for c in T if c not in lead + cost_cols])


def curve_points(b, pts, r):
    """Per case: DataFrame of k, patients saved, cost and turnaround (k = 0 included), for the solved points."""
    out = {}
    for case in X.CASES:
        rows = []
        for (rr, c, k), row in pts.items():
            if rr == r and c == case and row and "E_D" in row:
                rows.append({"k": k, "saved": b[f"ED_{case}"] - row["E_D"], "cost": row["cost"],
                             "urgent": row["turnaround mean (urgent)"], "regular": row["turnaround mean (regular)"]})
        out[case] = pd.DataFrame(rows).sort_values("saved") if rows else pd.DataFrame()
    return out


def figure(fig_dir, b, pts, r):
    plt = X._plt()
    C = curve_points(b, pts, r)
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.4))

    def series(ax, P, ycol, color, marker, ls, label, scale=1.0):
        ax.plot(P.saved, P[ycol] / scale, color=color, marker=marker, linestyle=ls, markersize=5, linewidth=1.5, label=label)
        k0 = P[P.k == 0]
        ax.plot(k0.saved, k0[ycol] / scale, marker=marker, markersize=9, markerfacecolor="white", markeredgecolor=color,
                markeredgewidth=1.6, linestyle="none", zorder=3)

    for case, mk, ls in (("worst", "o", "-"), ("best", "s", "--")):
        if len(C[case]):
            series(axs[0], C[case], "cost", X.CASES[case]["color"], mk, ls, X.CASES[case]["name"], scale=1e3)
    for case, mk in (("worst", "o"), ("best", "s")):
        axs[0].plot([], [], marker=mk, markersize=9, markerfacecolor="white", markeredgecolor=X.CASES[case]["color"],
                    markeredgewidth=1.6, linestyle="none", label=f"{X.CASES[case]['name']} Baseline (k = 0)")
    axs[0].set_ylabel("Total cost (thousand USD)")
    axs[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    for ax, case in ((axs[1], "worst"), (axs[2], "best")):
        P, color = C[case], X.CASES[case]["color"]
        if len(P):
            series(ax, P, "urgent", color, "o", "-", "Urgent patients")
            series(ax, P, "regular", color, "s", "--", "Regular patients")
        ax.plot([], [], marker="o", markersize=9, markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.6,
                linestyle="none", label="Baseline (k = 0)")
        ax.set_ylabel("Mean turnaround time (days)")
    for ax, lab, room in ((axs[0], "(a)", 0.8), (axs[1], "(b) Worst case", 0.45), (axs[2], "(c) Best case", 0.45)):
        X._headroom(ax, room)
        X._panel(ax, lab)
    fig.suptitle(f"{X.BASE['demand']} patients/year (replication {r})", fontweight="bold", fontsize=13)
    fig.tight_layout()
    X._save(plt, fig, fig_dir, "fig_old_layout")


def report(out_dir, args):
    rows, pts, checks = collect(out_dir, args.arrival_days)
    od = out_dir / "base_case" / "old_layout"
    od.mkdir(parents=True, exist_ok=True)
    T = table(rows, pts)
    T.to_csv(od / "table.csv", index=False)
    if checks:
        Ck = pd.DataFrame(checks, columns=["instance", "model", "check", "result", "note"])
        Ck.to_csv(od / "checks.csv", index=False)
        res = Ck.result.where(~Ck.result.str.startswith("LOGGED"), "LOGGED")
        print(f"checks: {int((res == 'PASS').sum())} PASS, {int((res == 'FAIL').sum())} FAIL, {int((res == 'LOGGED').sum())} LOGGED")
        bad = Ck[Ck.result != "PASS"]
        if len(bad):
            print(bad.to_string(index=False))
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print(T.set_index("replication").T.to_string(float_format=lambda x: f"{x:,.4f}"))
    r = args.rep
    b = rows.get(r)
    if b is None or "ED_best" not in b:
        print(f"no Baseline results for replication {r}: no figure")
        return
    gaps = [f"{c}, k={k}" for (rr, c, k), row in pts.items() if rr == r and row is None]
    if gaps:
        print(f"  replication {r}: points missing ({'; '.join(gaps)}); the figure shows the rest")
    figure(od, b, pts, r)
    print(f"  saved {od / 'table.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rep", type=int, default=1, help="replication shown in the figure (default 1)")
    ap.add_argument("--solve-reps", type=int, nargs="+", default=[1], help="replications whose missing points are solved (default 1)")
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
