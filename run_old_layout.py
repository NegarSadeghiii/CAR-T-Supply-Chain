"""Base-case trade-off figure in the layout of the old Part 1 figure, replication 1.

Each curve starts from its own Baseline and uses its own tie-break (as in run_experiments.py):
  worst case  PatientAware min cost s.t. E_D <= eps -> C_eps; then MAX E_D s.t. cost <= C_eps(1 + 1e-6), E_D <= eps;
              G = E_D(worst-case Baseline) - ED_cap
  best case   the same with MIN E_D in the second step; G = E_D(best-case Baseline) - ED_cap
Points: eps = E_D(Baseline of the curve) - k, k = 0, 1, 2, ... while eps >= ED_cap (one patient at a time), plus one
last point at eps = ED_cap. k = 0 is the matching Baseline; k >= 1 is the same solve as run_experiments.py's point k and
the ED_cap point is the one this script solved before, so cached solves in <out>/_cache/ are reused; only missing ones
are solved.

Figure (three panels; x = patients saved vs the curve's own Baseline, from the actual E_D of each solve; integer ticks):
  (a) total cost (thousand USD), worst case (teal, circles) and best case (purple, squares), each Baseline (k = 0) as a
      hollow marker of its curve's shape;
  (b) mean turnaround of urgent and regular patients, worst case; (c) the same, best case;
  (d) worst case, (e) best case: at each point a stacked bar of the patients sent to Philadelphia, Houston and
      Los Angeles (told apart by hatching; counted from the cached lines in use, so no new solve), Baseline bar marked.
Table: for both curves and every point, eps, E_D, patients saved, total cost and mean turnaround of urgent and regular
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

SHAPE = {"worst": ("o", "-"), "best": ("s", "--")}
REP = 1


def base_name(key, r):
    return f"{key}_r{r:02d}_baseline"


def point_name(key, r, case, k):
    """k = 0: the Baseline; k >= 1: run_experiments.py's point k; k = "cap": eps = ED_cap."""
    if k == 0:
        return base_name(key, r)
    return f"{key}_r{r:02d}_{case}_cap" if k == "cap" else f"{key}_r{r:02d}_{case}_k{k:02d}"


def points(b, case):
    """[(k, eps)] of one curve: k = 0, 1, 2, ... while eps = E_D(Baseline) - k >= ED_cap, then ("cap", ED_cap) unless
    the last k already reaches ED_cap."""
    e, cap = b[f"ED_{case}"], b["ED_cap"]
    out, k = [], 0
    while e - k >= cap - 1e-9:
        out.append((k, max(e - k, cap)))
        k += 1
    if e - (k - 1) > cap + 1e-9:
        out.append(("cap", cap))
    return out


def run(out_dir, args, threads):
    cfg, days, r = X.BASE, args.arrival_days, REP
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
        for k, eps in points(b, case):
            if k == 0:
                continue
            n = point_name(key, r, case, k)
            if cache(n).exists():
                have += 1
                continue
            jobs.append((cfg, r, case, k, eps, b[f"cost ({case})"], b[f"ED_{case}"], days, str(out_dir), args.solver,
                         args.time_limit, threads, n))
            names.append(n)
    print(f"PatientAware: {have} point(s) reused from the cache, {len(jobs)} to solve (two steps each)", flush=True)
    run_jobs(X.pa_job, jobs, names, cache, args.workers, max_mem_gb=args.max_mem_gb)


FACILITIES = [("m1", "Philadelphia"), ("m2", "Houston"), ("m3", "Los Angeles")]
FAC_HATCH = {"m1": None, "m2": "///", "m3": "xxx"}


def facility_counts(det):
    """Patients sent to each facility, from the cached lines in use per day: each patient holds one line for exactly
    T_MFE days (the manufacturing window always ends inside the horizon), so patients = sum of daily lines / T_MFE."""
    if not det or "use" not in det:
        return {}
    T = X.I.load_base()["T_MFE"]
    out = {}
    for m, name in FACILITIES:
        tot = int(sum(det["use"][m]))
        assert tot % T == 0, f"lines-in-use total {tot} at {m} is not a multiple of T_MFE {T}"
        out[f"patients to {name}"] = tot // T
    return out


def collect(out_dir, days):
    """Baseline row and a table of both curves at every point; None values where a point is missing."""
    key = X.cfg_key(X.BASE, days)
    f = out_dir / "_cache" / f"{base_name(key, REP)}.pkl"
    if not f.exists():
        return None, pd.DataFrame(), []
    res = _load(f)
    b, checks, rows = res["row"], list(res["checks"]), []
    base_det = res.get("details") or {}
    if "ED_best" not in b or "ED_worst" not in b:
        return b, pd.DataFrame(), checks
    for case in X.CASES:
        for k, eps in points(b, case):
            t = {"curve": case, "point": "Baseline (k = 0)" if k == 0 else ("ED_cap" if k == "cap" else f"k = {k}"),
                 "order": 10 ** 6 if k == "cap" else k, "eps": eps}
            if k == 0:
                t.update({"E_D": b[f"ED_{case}"], "total cost (USD)": b[f"cost ({case})"],
                          "turnaround urgent (days)": b[f"turnaround mean (urgent) ({case})"],
                          "turnaround regular (days)": b[f"turnaround mean (regular) ({case})"],
                          "status": "Baseline", "source": "Baseline"})
                t.update(facility_counts(base_det.get(case)))
            else:
                g = out_dir / "_cache" / f"{point_name(key, REP, case, k)}.pkl"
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
                t.update(facility_counts(res.get("details")))
            t["patients saved"] = b[f"ED_{case}"] - t["E_D"] if "E_D" in t else np.nan
            rows.append(t)
    cols = ["curve", "point", "eps", "E_D", "patients saved", "total cost (USD)", "turnaround urgent (days)",
            "turnaround regular (days)"] + [f"patients to {n}" for _, n in FACILITIES] + ["status"]
    T = pd.DataFrame(rows)
    T = T.reindex(columns=cols + [c for c in T if c not in cols])
    T.insert(0, "replication", REP)
    return b, T, checks


def figure(fig_dir, T):
    plt = X._plt()
    fig = plt.figure(figsize=(15.5, 9.2))
    gs = fig.add_gridspec(2, 6)
    axs = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6]),
           fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:6])]
    D = T.dropna(subset=["E_D"]).sort_values(["curve", "order"])

    def draw(ax, P, ycol, color, marker, ls, scale=1.0):
        ax.plot(P["patients saved"], P[ycol] / scale, color=color, linestyle=ls, linewidth=1.5, zorder=2)
        lv = P[P["order"] > 0]                              # filled markers; the Baseline (k = 0) hollow only
        ax.plot(lv["patients saved"], lv[ycol] / scale, color=color, marker=marker, linestyle="none", markersize=5, zorder=2)
        b0 = P[P["order"] == 0]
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
        P = D[D.curve == case]
        if len(P):
            draw(a, P, "total cost (USD)", X.CASES[case]["color"], mk, ls, scale=1e3)
        handle(a, X.CASES[case]["color"], mk, ls, X.CASES[case]["name"])
    for case in X.CASES:
        handle(a, X.CASES[case]["color"], SHAPE[case][0], "none", f"{X.CASES[case]['name']} Baseline (k = 0)", hollow=True)
    a.set_ylabel("Total cost\n(thousand USD)")
    a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    for ax, case in ((axs[1], "worst"), (axs[2], "best")):
        color = X.CASES[case]["color"]
        P = D[D.curve == case]
        if len(P):
            draw(ax, P, "turnaround urgent (days)", color, "o", "-")
            draw(ax, P, "turnaround regular (days)", color, "s", "--")
        handle(ax, color, "o", "-", "Urgent patients")
        handle(ax, color, "s", "--", "Regular patients")
        handle(ax, color, "o", "none", "Baseline (k = 0), urgent", hollow=True)
        handle(ax, color, "s", "none", "Baseline (k = 0), regular", hollow=True)
        ax.set_ylabel("Mean turnaround time (days)")
    # (d) worst case, (e) best case: patients sent to each facility, stacked, at the same points as panel (a)
    for ax, case in ((axs[3], "worst"), (axs[4], "best")):
        color, mk = X.CASES[case]["color"], SHAPE[case][0]
        P = D[D.curve == case].dropna(subset=[f"patients to {n}" for _, n in FACILITIES])
        bottom = np.zeros(len(P))
        for m, name in FACILITIES:
            v = P[f"patients to {name}"].to_numpy(dtype=float)
            hatch = FAC_HATCH[m]
            ax.bar(P["patients saved"], v, 0.35, bottom=bottom, color=color if hatch is None else "white",
                   edgecolor=color, hatch=hatch, linewidth=0.9, label=name)
            for x, y0, n in zip(P["patients saved"], bottom, v):     # count in the middle of each segment
                if n > 0:
                    ax.text(x, y0 + n / 2, f"{int(n)}", ha="center", va="center", fontsize=7.5, zorder=4,
                            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none"))
            bottom += v
        b0 = P["order"].to_numpy() == 0
        if b0.any():                                    # mark the Baseline bar: thick outline and a hollow marker on top
            ax.bar(P["patients saved"][b0], bottom[b0], 0.35, fill=False, edgecolor=color, linewidth=2.2)
            ax.plot(P["patients saved"][b0], bottom[b0] * 1.04, marker=mk, markersize=9, markerfacecolor="none",
                    markeredgecolor=color, markeredgewidth=1.6, linestyle="none")
        handle(ax, color, mk, "none", "Baseline (k = 0)", hollow=True)
        ax.set_ylabel("Patients sent to each facility")
    for ax, lab, room in ((axs[0], "(a)", 0.8), (axs[1], "(b) Worst case", 0.6), (axs[2], "(c) Best case", 0.6),
                          (axs[3], "(d) Worst case", 0.35), (axs[4], "(e) Best case", 0.35)):
        X._headroom(ax, room)
        X._panel(ax, lab)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    fig.suptitle(f"{X.BASE['demand']} patients/year (replication {REP})", fontweight="bold", fontsize=13)
    fig.tight_layout(pad=1.5)
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):         # extra margin so no axis label is clipped
        fig.savefig(fig_dir / f"fig_old_layout.{ext}", bbox_inches="tight", pad_inches=0.3, **kw)
    plt.close(fig)
    print(f"  saved {fig_dir / 'fig_old_layout'}.png and .pdf")


def report(out_dir, args):
    b, T, checks = collect(out_dir, args.arrival_days)
    od = out_dir / "base_case" / "old_layout"
    od.mkdir(parents=True, exist_ok=True)
    if b is None or T.empty:
        print(f"no Baseline results for replication {REP}: no figure or table")
        return
    T.drop(columns=["order"]).to_csv(od / "table.csv", index=False)
    if checks:
        Ck = pd.DataFrame(checks, columns=["instance", "model", "check", "result", "note"])
        Ck.to_csv(od / "checks.csv", index=False)
        res = Ck.result.where(~Ck.result.str.startswith("LOGGED"), "LOGGED")
        print(f"checks (Baseline and the points shown): {int((res == 'PASS').sum())} PASS, {int((res == 'FAIL').sum())} FAIL, "
              f"{int((res == 'LOGGED').sum())} LOGGED")
        bad = Ck[Ck.result != "PASS"]
        if len(bad):
            print(bad.to_string(index=False))
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(T[["curve", "point", "eps", "E_D", "patients saved", "total cost (USD)", "turnaround urgent (days)",
             "turnaround regular (days)"] + [f"patients to {n}" for _, n in FACILITIES] + ["status"]]
          .to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    figure(od, T)
    print(f"  saved {od / 'table.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
