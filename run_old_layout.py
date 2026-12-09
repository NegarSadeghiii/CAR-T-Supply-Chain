"""Base-case trade-off figure in the layout of the old Part 1 figure, replication 1 (two curves, five levels each).

Each curve starts from its own Baseline and uses its own tie-break (as in run_experiments.py):
  worst case  PatientAware min cost s.t. E_D <= eps -> C_eps; then MAX E_D s.t. cost <= C_eps(1 + 1e-6), E_D <= eps
  best case   the same with MIN E_D in the second step
at eps = E_D(Baseline of the curve) - f (E_D(Baseline of the curve) - ED_cap), f = 0, 25, 50, 75, 100%.
0% is the matching Baseline itself; 100% is eps = ED_cap. Cached solves in <out>/_cache/ (from run_experiments.py
--base-case: Baselines and ED_cap; and the earlier eps = ED_cap points) are reused; only missing levels are solved.

Figure (three panels; x = patients saved vs the curve's own Baseline, from the actual E_D of each solve):
  (a) total cost (thousand USD), worst case (teal, circles) and best case (purple, squares), each Baseline (0%) as a
      hollow marker of its curve's shape;
  (b) mean turnaround of urgent and regular patients, worst case; (c) the same, best case.
Table: for both curves and every level, eps, E_D, patients saved, total cost and mean turnaround of urgent and regular
patients. Outputs in <out>/base_case/old_layout/ (fig_old_layout.png and .pdf, table.csv, checks.csv).

Usage
  python run_old_layout.py --workers 4 --threads 1                 # Gurobi, replication 1
  python run_old_layout.py --tables-only                           # figure and table from the cache
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import run_experiments as X
from common import _load, run_jobs

LEVELS = [0, 25, 50, 75, 100]
SHAPE = {"worst": ("o", "-"), "best": ("s", "--")}


def base_name(key, r):
    return f"{key}_r{r:02d}_baseline"


def level_name(key, r, case, pct):
    """Cache name of a PatientAware level; 100% is the eps = ED_cap point (shared with the earlier version)."""
    return f"{key}_r{r:02d}_{case}_cap" if pct == 100 else f"{key}_r{r:02d}_{case}_pct{pct:03d}"


def eps_of(b, case, pct):
    e = b[f"ED_{case}"]
    return e - pct / 100 * (e - b["ED_cap"])


def run(out_dir, args, threads):
    cfg, days, r = X.BASE, args.arrival_days, args.rep
    key = X.cfg_key(cfg, days)
    cache = lambda n: out_dir / "_cache" / f"{n}.pkl"
    if not cache(base_name(key, r)).exists():
        print(f"Baseline results missing for replication {r}: solving them first", flush=True)
        run_jobs(X.base_job, [(cfg, r, days, str(out_dir), args.solver, args.time_limit, threads)], [base_name(key, r)],
                 cache, 1, max_mem_gb=args.max_mem_gb)
    else:
        print(f"Baseline results found for replication {r} (reused)", flush=True)
    b = _load(cache(base_name(key, r)))["row"]
    if "ED_best" not in b or "ED_worst" not in b:
        print(f"replication {r}: no Baseline ({b.get('status')}); nothing to solve")
        return
    jobs, names, have = [], [], 0
    for case in X.CASES:
        for pct in LEVELS[1:]:
            n = level_name(key, r, case, pct)
            if cache(n).exists():
                have += 1
                continue
            jobs.append((cfg, r, case, f"{pct}%", eps_of(b, case, pct), b[f"cost ({case})"], b[f"ED_{case}"], days,
                         str(out_dir), args.solver, args.time_limit, threads, n))
            names.append(n)
    print(f"PatientAware: {have} level(s) reused from the cache, {len(jobs)} to solve (two steps each)", flush=True)
    run_jobs(X.pa_job, jobs, names, cache, args.workers, max_mem_gb=args.max_mem_gb)


def collect(out_dir, days, r):
    """Baseline row of replication r and a table of both curves at every level (None where a level is missing)."""
    key = X.cfg_key(X.BASE, days)
    f = out_dir / "_cache" / f"{base_name(key, r)}.pkl"
    if not f.exists():
        return None, pd.DataFrame(), []
    res = _load(f)
    b, checks, rows = res["row"], list(res["checks"]), []
    if "ED_best" not in b or "ED_worst" not in b:
        return b, pd.DataFrame(), checks
    for case in X.CASES:
        for pct in LEVELS:
            t = {"curve": case, "level (%)": pct, "eps": eps_of(b, case, pct)}
            if pct == 0:
                t.update({"E_D": b[f"ED_{case}"], "total cost (USD)": b[f"cost ({case})"],
                          "turnaround urgent (days)": b[f"turnaround mean (urgent) ({case})"],
                          "turnaround regular (days)": b[f"turnaround mean (regular) ({case})"],
                          "status": "Baseline", "source": "Baseline"})
            else:
                g = out_dir / "_cache" / f"{level_name(key, r, case, pct)}.pkl"
                if not g.exists():
                    t.update(status="still needs a run (python run_old_layout.py)")
                    rows.append(t)
                    continue
                res = _load(g)
                p = res["row"]
                checks += res["checks"]
                t.update({"E_D": p.get("E_D", np.nan), "total cost (USD)": p.get("cost", np.nan),
                          "turnaround urgent (days)": p.get("turnaround mean (urgent)", np.nan),
                          "turnaround regular (days)": p.get("turnaround mean (regular)", np.nan),
                          "status": p.get("status"), "source": g.stem,
                          "solve (s), step 1": p.get("step 1 (min cost) solve (s)"),
                          "solve (s), step 2": p.get("step 2 (tie-break) solve (s)"),
                          "MIP gap, step 1": p.get("step 1 (min cost) MIP gap"),
                          "MIP gap, step 2": p.get("step 2 (tie-break) MIP gap")})
            t["patients saved"] = b[f"ED_{case}"] - t["E_D"] if "E_D" in t else np.nan
            rows.append(t)
    cols = ["curve", "level (%)", "eps", "E_D", "patients saved", "total cost (USD)", "turnaround urgent (days)",
            "turnaround regular (days)", "status"]
    T = pd.DataFrame(rows)
    T = T.reindex(columns=cols + [c for c in T if c not in cols])
    T.insert(0, "replication", r)
    return b, T, checks


def figure(fig_dir, T, r):
    plt = X._plt()
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.4))
    D = T.dropna(subset=["E_D"])

    def draw(ax, P, ycol, color, marker, ls, scale=1.0):
        ax.plot(P["patients saved"], P[ycol] / scale, color=color, linestyle=ls, linewidth=1.5, zorder=2)
        lv = P[P["level (%)"] > 0]                      # filled markers at 25-100%; the Baseline (0%) hollow only
        ax.plot(lv["patients saved"], lv[ycol] / scale, color=color, marker=marker, linestyle="none", markersize=5, zorder=2)
        b0 = P[P["level (%)"] == 0]
        ax.plot(b0["patients saved"], b0[ycol] / scale, marker=marker, markersize=9, markerfacecolor="none",
                markeredgecolor=color, markeredgewidth=1.6, linestyle="none", zorder=3)

    def handle(ax, color, marker, ls, label, hollow=False):
        if hollow:
            ax.plot([], [], marker=marker, markersize=9, markerfacecolor="none", markeredgecolor=color,
                    markeredgewidth=1.6, linestyle="none", label=label)
        else:
            ax.plot([], [], color=color, marker=marker, linestyle=ls, markersize=5, linewidth=1.5, label=label)

    a = axs[0]
    for case in X.CASES:
        mk, ls = SHAPE[case]
        P = D[D.curve == case].sort_values("level (%)")
        color = X.CASES[case]["color"]
        if len(P):
            draw(a, P, "total cost (USD)", color, mk, ls, scale=1e3)
        handle(a, color, mk, ls, X.CASES[case]["name"])
    for case in X.CASES:
        handle(a, X.CASES[case]["color"], SHAPE[case][0], "none", f"{X.CASES[case]['name']} Baseline (0%)", hollow=True)
    a.set_ylabel("Total cost (thousand USD)")
    a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    for ax, case in ((axs[1], "worst"), (axs[2], "best")):
        color = X.CASES[case]["color"]
        P = D[D.curve == case].sort_values("level (%)")
        if len(P):
            draw(ax, P, "turnaround urgent (days)", color, "o", "-")
            draw(ax, P, "turnaround regular (days)", color, "s", "--")
        handle(ax, color, "o", "-", "Urgent patients")
        handle(ax, color, "s", "--", "Regular patients")
        handle(ax, color, "o", "none", "Baseline (0%), urgent", hollow=True)
        handle(ax, color, "s", "none", "Baseline (0%), regular", hollow=True)
        ax.set_ylabel("Mean turnaround time (days)")
    for ax, lab, room in ((axs[0], "(a)", 0.8), (axs[1], "(b) Worst case", 0.6), (axs[2], "(c) Best case", 0.6)):
        X._headroom(ax, room)
        X._panel(ax, lab)
    fig.suptitle(f"{X.BASE['demand']} patients/year (replication {r})", fontweight="bold", fontsize=13)
    fig.tight_layout()
    X._save(plt, fig, fig_dir, "fig_old_layout")


def report(out_dir, args):
    r = args.rep
    b, T, checks = collect(out_dir, args.arrival_days, r)
    od = out_dir / "base_case" / "old_layout"
    od.mkdir(parents=True, exist_ok=True)
    if b is None or T.empty:
        print(f"no Baseline results for replication {r}: no figure or table")
        return
    T.to_csv(od / "table.csv", index=False)
    if checks:
        Ck = pd.DataFrame(checks, columns=["instance", "model", "check", "result", "note"])
        Ck.to_csv(od / "checks.csv", index=False)
        res = Ck.result.where(~Ck.result.str.startswith("LOGGED"), "LOGGED")
        print(f"checks (Baseline and the levels shown): {int((res == 'PASS').sum())} PASS, {int((res == 'FAIL').sum())} FAIL, "
              f"{int((res == 'LOGGED').sum())} LOGGED")
        bad = Ck[Ck.result != "PASS"]
        if len(bad):
            print(bad.to_string(index=False))
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(T[["curve", "level (%)", "eps", "E_D", "patients saved", "total cost (USD)", "turnaround urgent (days)",
             "turnaround regular (days)", "status"]].to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    figure(od, T, r)
    print(f"  saved {od / 'table.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rep", type=int, default=1, help="replication (default 1)")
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
