"""Capacity check: worst-case trade-off curve at five capacity levels, replication 1.

Base case (1,000 per year, 90-day arrivals, ND 52, 30% urgent, holding cost 177.22 USD per day), replication 1, with
C3 (4, 4, 10) scaled in proportion to 14, 18, 22, 26 and 30 total lines (largest remainder).
Per capacity level:
  ED_cap; Baseline min cost -> C*, then worst case (max E_D, "top") and best case (min E_D) s.t. cost <= C*(1 + 1e-6);
  PatientAware worst case: min cost s.t. E_D <= eps -> C_eps, then max E_D s.t. cost <= C_eps(1 + 1e-6), E_D <= eps,
  at eps = top - k, k = 0, 1, 2, ... while eps >= ED_cap ("floor"), plus the point at eps = ED_cap.
Cached solves in results/_cache/ (same names as run_experiments.py and run_old_layout.py) are reused, so at 18 lines
nothing is solved again. New solves use Gurobi with IntFeasTol and FeasibilityTol 1e-9 ("gurobi_tight").

Inflection point = the largest number of patients saved at no extra cost = top - E_D(best-case Baseline): the cost stays
at C* exactly while eps >= E_D(best-case Baseline), and at eps = E_D(best-case Baseline) the worst-case solution is the
best-case Baseline plan itself (cost C*), so the point (inflection, C*) is on the curve. Check: the last k with no extra
cost equals floor(inflection) and the next k has extra cost.

Options --nd, --totals, --out-name and --title run the same check at another ND or other capacity levels (defaults:
ND 52, 14-30 lines, results/capacity_check/). The cache names include ND, so other NDs never reuse ND 52 solves.
A level whose ED_cap is infeasible is reported as infeasible and gets no further solves.

Outputs in results/<out-name>/: table.csv (one row per capacity level), curve_data.csv (every point), checks.csv,
fig_capacity_check.png (300 dpi) and .pdf.

Usage
  python run_capacity_check.py --workers 4 --threads 1           # Gurobi (tight tolerances), 3600 s per solve
  python run_capacity_check.py --tables-only                     # table and figure from the cache
  python run_capacity_check.py --nd 63 --totals 14 18 --out-name capacity_check_nd63 --title "ND = 63 days" --workers 4
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

import run_experiments as X
from common import _load, run_jobs

TOTALS = [14, 18, 22, 26, 30]          # set from --totals in main()
ND = 52                                # set from --nd in main()
TITLE = None                           # set from --title in main()
REP = 1
CASE = "worst"
FREE_TOL = 1e-6          # relative: a point has "no extra cost" if cost <= C* (1 + FREE_TOL)


def cfg_of(total):
    return {**X.BASE, "lines": X.scaled_lines(total), "ND": ND}


def base_name(key):
    return f"{key}_r{REP:02d}_baseline"


def point_name(key, k):
    return f"{key}_r{REP:02d}_{CASE}_cap" if k == "cap" else f"{key}_r{REP:02d}_{CASE}_k{k:02d}"


def points(b):
    """[(k, eps)]: k = 0, 1, ... while eps = top - k >= ED_cap, then ("cap", ED_cap) unless the last k reaches it."""
    e, cap = b["ED_worst"], b["ED_cap"]
    out, k = [], 0
    while e - k >= cap - 1e-9:
        out.append((k, max(e - k, cap)))
        k += 1
    if e - (k - 1) > cap + 1e-9:
        out.append(("cap", cap))
    return out


def run(out_dir, args, threads):
    days = args.arrival_days
    cache = lambda n: out_dir / "_cache" / f"{n}.pkl"
    cfgs = {t: cfg_of(t) for t in TOTALS}
    need = [t for t in TOTALS if not cache(base_name(X.cfg_key(cfgs[t], days))).exists()]
    print(f"Baselines: reused for {[t for t in TOTALS if t not in need]} lines, solving {need} lines", flush=True)
    run_jobs(X.base_job, [(cfgs[t], REP, days, str(out_dir), args.solver_name, args.time_limit, threads) for t in need],
             [base_name(X.cfg_key(cfgs[t], days)) for t in need], cache, args.workers, max_mem_gb=args.max_mem_gb)
    jobs, names, have = [], [], 0
    for t in TOTALS:
        key = X.cfg_key(cfgs[t], days)
        f = cache(base_name(key))
        if not f.exists():
            continue
        b = _load(f)["row"]
        if "ED_worst" not in b:
            print(f"  {t} lines: no Baseline ({b.get('status')}); no PatientAware runs")
            continue
        for k, eps in points(b):
            if k == 0:
                continue
            n = point_name(key, k)
            if cache(n).exists():
                have += 1
                continue
            jobs.append((cfgs[t], REP, CASE, k, eps, b["cost (worst)"], b["ED_worst"], days, str(out_dir),
                         args.solver_name, args.time_limit, threads, n))
            names.append(n)
    print(f"PatientAware worst case: {have} point(s) reused from the cache, {len(jobs)} to solve (two steps each)", flush=True)
    run_jobs(X.pa_job, jobs, names, cache, args.workers, max_mem_gb=args.max_mem_gb)


def collect(out_dir, days):
    rows, pts, checks = [], [], []
    for t in TOTALS:
        cfg = cfg_of(t)
        key = X.cfg_key(cfg, days)
        row = {"total lines": t, "layout": str(cfg["lines"]), "load (planned: demand/365 x T_MFE / lines)": X.load_of(cfg)}
        f = out_dir / "_cache" / f"{base_name(key)}.pkl"
        if not f.exists():
            rows.append({**row, "status": "still needs a run"})
            continue
        res = _load(f)
        b = res["row"]
        checks += res["checks"]
        T_MFE = X.I.load_base()["T_MFE"]
        row.update({"patients": b["N"], "load (actual: patients/day x T_MFE / lines)": b["N"] / days * T_MFE / t})
        if "ED_worst" not in b or "ED_best" not in b:
            rows.append({**row, "status": b.get("status")})
            continue
        top, best, cap, C = b["ED_worst"], b["ED_best"], b["ED_cap"], b["cost (worst)"]
        infl = top - best
        row.update({"worst-case Baseline E_D (top)": top, "ED_cap (floor)": cap, "range (top - floor)": top - cap,
                    "best-case Baseline E_D": best, "inflection point (top - best-case Baseline E_D)": infl,
                    "Baseline cost C* (USD)": C})
        curve, missing = [], []
        for k, eps in points(b):
            if k == 0:
                p = {"E_D": top, "cost": C, "status": "Baseline", "turnaround mean (urgent)": b["turnaround mean (urgent) (worst)"],
                     "turnaround mean (regular)": b["turnaround mean (regular) (worst)"]}
            else:
                g = out_dir / "_cache" / f"{point_name(key, k)}.pkl"
                if not g.exists():
                    missing.append("ED_cap" if k == "cap" else f"k={k}")
                    continue
                r = _load(g)
                checks += r["checks"]
                p = r["row"]
            curve.append({"total lines": t, "layout": str(cfg["lines"]), "point": "Baseline (k = 0)" if k == 0 else
                          ("ED_cap" if k == "cap" else f"k = {k}"), "k": np.nan if k == "cap" else k, "eps": eps,
                          "E_D": p.get("E_D", np.nan), "patients saved": top - p.get("E_D", np.nan),
                          "total cost (USD)": p.get("cost", np.nan), "extra cost (USD)": p.get("cost", np.nan) - C,
                          "no extra cost": bool(p.get("cost", np.inf) <= C * (1 + FREE_TOL)),
                          "turnaround urgent (days)": p.get("turnaround mean (urgent)"),
                          "turnaround regular (days)": p.get("turnaround mean (regular)"), "status": p.get("status")})
        floor_pts = [c for c in curve if abs(c["eps"] - cap) <= 1e-9]
        row["cost at the floor minus Baseline cost (USD)"] = floor_pts[0]["extra cost (USD)"] if floor_pts else np.nan
        pts += curve
        ks = [c for c in curve if not np.isnan(c["k"])]
        free = [int(c["k"]) for c in ks if c["no extra cost"]]
        last_free = max(free) if free else np.nan
        nxt = next((c for c in ks if c["k"] == last_free + 1), None) if free else None
        expect = math.floor(infl + 1e-6)
        ok = (last_free == expect) and (nxt is None or not nxt["no extra cost"])
        note = (f"last k at no extra cost = {last_free}, floor(inflection) = {expect}; next k "
                + ("does not exist (end of the range)" if nxt is None else f"= {int(nxt['k'])}, extra cost {nxt['extra cost (USD)']:,.2f} USD"))
        row.update({"last k with no extra cost": last_free, "next k": (int(nxt["k"]) if nxt else np.nan),
                    "extra cost at next k (USD)": (nxt["extra cost (USD)"] if nxt else np.nan),
                    "inflection check": ("PASS" if ok else "FAIL") if not missing else "incomplete", "check note": note,
                    "still needs a run": "; ".join(missing), "status": b.get("status")})
        checks.append({"instance": key, "model": "capacity check", "check": "last free k = floor(inflection), next k costs more",
                       "result": row["inflection check"], "note": note})
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(pts), checks


def figure(od, T, P):
    plt = X._plt()
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    n = len(TOTALS)
    shades = X.SHADES["worst"]
    hi = len(shades) - 1 if n >= len(shades) else len(shades) - 2       # skip the lightest shade with fewer levels
    idx = np.round(np.linspace(0, hi, n)).astype(int)
    for i, t in enumerate(TOTALS):
        col, mk = shades[idx[i]], X.MARKERS[i % len(X.MARKERS)]
        row = T[T["total lines"] == t].iloc[0]
        lab = f"{t} lines {row['layout']}, load {row['load (planned: demand/365 x T_MFE / lines)']:.2f}"
        C = P[P["total lines"] == t].sort_values("patients saved") if len(P) else pd.DataFrame()
        if C.empty or "inflection point (top - best-case Baseline E_D)" not in row or pd.isna(row.get("inflection point (top - best-case Baseline E_D)")):
            ax.plot([], [], color=col, marker=mk, label=f"{lab}: {row.get('status', 'no result')}")
            continue
        infl, cost0 = row["inflection point (top - best-case Baseline E_D)"], row["Baseline cost C* (USD)"]
        xs = np.append(C["patients saved"].to_numpy(), infl)          # the inflection point is a point of the curve
        ys = np.append(C["total cost (USD)"].to_numpy(), cost0)
        o = np.argsort(xs, kind="stable")
        ax.plot(xs[o], ys[o] / 1e3, color=col, linestyle="-", linewidth=1.5, zorder=2)
        ax.plot(C["patients saved"], C["total cost (USD)"] / 1e3, color=col, marker=mk, linestyle="none", markersize=5,
                zorder=2, label=lab)
        ax.plot([infl], [cost0 / 1e3], marker=mk, markersize=10, markerfacecolor="none", markeredgecolor=col,
                markeredgewidth=1.6, linestyle="none", zorder=3)
    ax.plot([], [], marker="o", markersize=10, markerfacecolor="none", markeredgecolor="black", markeredgewidth=1.6,
            linestyle="none", label="Inflection point (hollow, level's marker)")
    ax.set_xlabel("Patients saved vs worst-case Baseline")
    ax.set_ylabel("Total cost (thousand USD)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    X._headroom(ax, 0.55)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_title(TITLE or f"Capacity check: {X.BASE['demand']} patients/year (replication {REP}), worst case",
                 fontweight="bold", fontsize=12)
    fig.tight_layout(pad=1.5)
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(od / f"fig_capacity_check.{ext}", bbox_inches="tight", pad_inches=0.3, **kw)
    plt.close(fig)
    print(f"  saved {od / 'fig_capacity_check'}.png and .pdf")


def report(out_dir, args):
    od = out_dir / args.out_name
    od.mkdir(parents=True, exist_ok=True)
    T, P, checks = collect(out_dir, args.arrival_days)
    T.to_csv(od / "table.csv", index=False)
    P.to_csv(od / "curve_data.csv", index=False)
    C = pd.DataFrame(checks, columns=["instance", "model", "check", "result", "note"])
    C.to_csv(od / "checks.csv", index=False)
    res = C.result.where(~C.result.str.startswith("LOGGED"), "LOGGED")
    print(f"checks: {int((res == 'PASS').sum())} PASS, {int((res == 'FAIL').sum())} FAIL, {int((res == 'LOGGED').sum())} LOGGED, "
          f"{int((res == 'incomplete').sum())} incomplete")
    bad = C[~C.result.isin(["PASS"])]
    if len(bad):
        print(bad.to_string(index=False))
    pd.set_option("display.width", 250, "display.max_columns", 40)
    show = [c for c in ["total lines", "layout", "load (planned: demand/365 x T_MFE / lines)", "patients",
                        "worst-case Baseline E_D (top)", "ED_cap (floor)", "range (top - floor)",
                        "inflection point (top - best-case Baseline E_D)", "cost at the floor minus Baseline cost (USD)",
                        "last k with no extra cost", "next k",
                        "inflection check", "status", "still needs a run"] if c in T]
    print(T[show].to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    if len(P):
        figure(od, T, P)
    print(f"  saved {od / 'table.csv'}, {od / 'curve_data.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solver", choices=["gurobi", "highs"], default="gurobi",
                    help="gurobi (with IntFeasTol and FeasibilityTol 1e-9) or highs")
    ap.add_argument("--time-limit", type=float, default=3600.0, help="seconds per solve (default 3600)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--max-mem-gb", type=float)
    ap.add_argument("--arrival-days", type=int, default=X.ARRIVAL_DAYS, help="arrival period (default 90; for tests)")
    ap.add_argument("--tables-only", action="store_true", help="table and figure from the cache, no solves")
    ap.add_argument("--out", default=str(X.OUT_DIR), help="results folder of run_experiments.py (default results/)")
    ap.add_argument("--nd", type=int, default=52, help="ND in days (default 52)")
    ap.add_argument("--totals", type=int, nargs="+", default=[14, 18, 22, 26, 30], help="total lines (default 14 18 22 26 30)")
    ap.add_argument("--out-name", default="capacity_check", help="output folder under --out (default capacity_check)")
    ap.add_argument("--title", help="figure title (default: 'Capacity check: ...')")
    args = ap.parse_args()
    global TOTALS, ND, TITLE
    TOTALS, ND, TITLE = list(args.totals), args.nd, args.title
    if ND > X.I.TAU_MAX:
        ap.error(f"ND {ND} exceeds the risk table (TAU_MAX = {X.I.TAU_MAX} days in instances.py)")
    args.solver_name = "gurobi_tight" if args.solver == "gurobi" else "highs"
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
