"""Gap test: what happens to the gap between the two ends of the eps range when the risk difference between urgent
and regular patients is widened? Only the daily transition probabilities change.

Fixed: layout (4, 2, 10) (lines at Philadelphia, Houston, Los Angeles), demand 3,000 per year (82 patients over
10 days), ND 57, urgent share 30%, the scan's patients and seeds (3 replications), regular -> urgent 1% per day.
Grid: regular -> ineligible 0.3% (current), 0.2%, 0.1% per day; urgent -> ineligible 2% (current), 3%, 4%, 5% per day.
12 combinations x 3 replications = 36 instances; per instance only ED_cap and Baseline-MinRisk (as in the scan).

Usage
  python run_gap_test.py --workers 4          # results and heatmaps in results_gap_test/ (caching and resume)
  python run_gap_test.py --tables-only        # rebuild the tables and heatmaps from the cache
"""
import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

import instances as I
import model as M
import run_scan as RS
from run_part2 import peak_memory_gb, run_jobs

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results_gap_test"
LAYOUT = "4-2-10"
DEMAND = 3000
ND = 57
Q_RU = 0.01
Q_RD_LEVELS = [0.003, 0.002, 0.001]          # regular -> ineligible per day (0.003 = current)
Q_UD_LEVELS = [0.02, 0.03, 0.04, 0.05]       # urgent -> ineligible per day (0.02 = current)
CURRENT = (0.003, 0.02)
HORIZON_DAYS = 41                            # P(ineligible after 41 days), from the Markov chain only
REPS = RS.REPS
TIME_LIMIT = 3600.0
REFERENCE = ("capacity scan, (4, 2, 10), 3,000 per year, ND 57", ROOT / "results_scan" / "capacity" / "summary.csv")
KEYS = [(qrd, qud, r) for qrd in Q_RD_LEVELS for qud in Q_UD_LEVELS for r in REPS]
name_of = lambda k: f"qRD{k[0] * 100:.1f}_qUD{k[1] * 100:.0f}_r{k[2]:02d}"


def gap_job(job):
    key, out_dir, solver, time_limit, threads = job
    q_rd, q_ud, r = key
    t0 = time.time()
    N = RS.n_patients(DEMAND)
    d = I.make_data(str(RS.INST_DIR), ND, N, LAYOUT, RS.URGENT_SHARE, r, lines=RS.LINES[LAYOUT])
    q = {"q_RU": Q_RU, "q_RD": q_rd, "q_UD": q_ud}
    d["PI"] = I.markov_pi(q, max(d["NT"], HORIZON_DAYS))      # only change: the transition probabilities
    plans = M.enumerate_plans(d)
    res = M.solve_models(d, plans, solver, time_limit, threads, n_eps=0)
    by = {row["model"]: row for row in res["rows"]}
    cap, mr = by.get("ED_cap (diagnostic)", {}), by.get("Baseline-MinRisk", {})
    if res["set_aside"]:
        status = "infeasible" if cap.get("status") in (None, "infeasible") else f"ED_cap: {cap.get('status')}"
    elif mr.get("status") == "optimal" and cap.get("status") == "optimal":
        status = "optimal"
    else:
        status = f"ED_cap {cap.get('status')}; Baseline-MinRisk {mr.get('status')}"
    ed_mr, ed_cap = mr.get("E_D", np.nan), cap.get("E_D", np.nan)
    row = {"instance": name_of(key), "q_RU": Q_RU, "q_RD": q_rd, "q_UD": q_ud, "rep": r, "layout": str(RS.LINES[LAYOUT]),
           "demand": DEMAND, "ND": ND, "N": N, "status": status, "ED_minrisk": ed_mr, "ED_cap": ed_cap, "gap": ed_mr - ed_cap,
           "gap (% of ED_minrisk)": 100 * (ed_mr - ed_cap) / ed_mr if np.isfinite(ed_mr) and ed_mr > 0 else np.nan,
           "ED_minrisk (% of patients)": 100 * ed_mr / N, "ED_cap (% of patients)": 100 * ed_cap / N,
           "ED_cap solve (s)": cap.get("solve_s", np.nan), "Baseline-MinRisk solve, both stages (s)": mr.get("solve_s", np.nan),
           "seconds": time.time() - t0, "peak_memory_GB": peak_memory_gb()}
    cache = Path(out_dir) / "_cache" / f"{name_of(key)}.pkl"
    with open(cache.with_suffix(".tmp"), "wb") as fh:
        pickle.dump(dict(row=row, checks=[dict(c, instance=name_of(key)) for c in res["checks"]]), fh)
    cache.with_suffix(".tmp").replace(cache)


def chain_probabilities():
    """P(ineligible after HORIZON_DAYS days) for a regular and an urgent patient, directly from the Markov chain."""
    rows = []
    for q_rd in Q_RD_LEVELS:
        for q_ud in Q_UD_LEVELS:
            pi = I.markov_pi({"q_RU": Q_RU, "q_RD": q_rd, "q_UD": q_ud}, HORIZON_DAYS)
            rows.append({"q_RD": q_rd, "q_UD": q_ud, f"P(ineligible after {HORIZON_DAYS} days), regular": pi["R", HORIZON_DAYS, "D"],
                         f"P(ineligible after {HORIZON_DAYS} days), urgent": pi["U", HORIZON_DAYS, "D"]})
    return pd.DataFrame(rows)


def heatmaps(summ, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    import figures as F                      # shared style and save()
    cmap = LinearSegmentedColormap.from_list("blue", ["#e8f1fd", "#86b6ef", "#2a78d6", "#104281"])
    xs, ys = Q_UD_LEVELS, sorted(Q_RD_LEVELS)
    for col, label, fname in [("mean gap", "mean gap, ED_minrisk − ED_cap (patients)", "gap_test_heatmap_patients"),
                              ("mean gap (% of ED_minrisk)", "mean gap (% of ED_minrisk)", "gap_test_heatmap_percent")]:
        Z = np.full((len(ys), len(xs)), np.nan)
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                v = summ[np.isclose(summ.q_RD, y) & np.isclose(summ.q_UD, x)][col]
                Z[i, j] = v.iloc[0] if len(v) else np.nan
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        m = ax.pcolormesh(np.arange(len(xs) + 1) - 0.5, np.arange(len(ys) + 1) - 0.5, np.ma.masked_invalid(Z), cmap=cmap,
                          vmin=np.nanmin(Z), vmax=np.nanmax(Z), edgecolors=F.SURF, linewidth=1.5)
        ci, cj = ys.index(CURRENT[0]), xs.index(CURRENT[1])
        ax.add_patch(plt.Rectangle((cj - 0.5, ci - 0.5), 1, 1, fill=False, edgecolor=F.INK, linewidth=2.2, zorder=3))
        ax.set_xticks(range(len(xs)), [f"{x * 100:g}%" for x in xs])
        ax.set_yticks(range(len(ys)), [f"{y * 100:g}%" for y in ys])
        ax.set_xlabel("urgent → ineligible, per day")
        ax.set_ylabel("regular → ineligible, per day")
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        cb = fig.colorbar(m, ax=ax, pad=0.03)
        cb.set_label(label)
        cb.outline.set_visible(False)
        handle = plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor=F.INK, linewidth=2.2)
        ax.legend([handle], ["current probabilities (0.3%, 2%)"], loc="upper center", bbox_to_anchor=(0.5, -0.2),
                  frameon=False)
        ax.set_title("Gap by transition probabilities: (4, 2, 10), 3,000 per year, ND 57", loc="left", fontsize=10)
        F.save(fig, out_dir, fname)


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
    S.to_csv(out_dir / "gap_test.csv", index=False)
    pd.DataFrame(checks).to_csv(out_dir / "checks.csv", index=False)
    feas = S[S.status != "infeasible"]
    g = S.groupby(["q_RD", "q_UD"])
    summ = pd.DataFrame({"replications": g.size(),
                         "infeasible replications": g.status.apply(lambda s: int((s == "infeasible").sum()))})
    fg = feas.groupby(["q_RD", "q_UD"])
    for c in ["gap", "gap (% of ED_minrisk)", "ED_minrisk", "ED_cap", "ED_minrisk (% of patients)", "ED_cap (% of patients)"]:
        summ[f"mean {c}"] = fg[c].mean()
    summ = summ.reset_index().merge(chain_probabilities(), on=["q_RD", "q_UD"])
    summ.to_csv(out_dir / "summary.csv", index=False)

    pd.set_option("display.width", 240, "display.max_columns", 30)
    print(f"\n{len(S)} of {len(KEYS)} instances -> {out_dir}; status {S.status.value_counts().to_dict()}")
    show = summ.copy()
    show["q_RD"] = (show.q_RD * 100).map(lambda x: f"{x:g}%")
    show["q_UD"] = (show.q_UD * 100).map(lambda x: f"{x:g}%")
    cols = ["q_RD", "q_UD", "infeasible replications", "mean gap", "mean gap (% of ED_minrisk)", "mean ED_minrisk (% of patients)",
            "mean ED_cap (% of patients)", f"P(ineligible after {HORIZON_DAYS} days), regular",
            f"P(ineligible after {HORIZON_DAYS} days), urgent"]
    print(show[cols].to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    for col in ["mean gap", "mean gap (% of ED_minrisk)"]:
        print(f"\n{col} (rows regular -> ineligible, columns urgent -> ineligible):")
        print(summ.pivot(index="q_RD", columns="q_UD", values=col).sort_index(ascending=False)
              .rename(index=lambda v: f"{v * 100:g}%", columns=lambda v: f"{v * 100:g}%").to_string(float_format=lambda x: f"{x:.3f}"))

    # check: the current probabilities must reproduce the capacity scan
    label, ref_path = REFERENCE
    cur = summ[np.isclose(summ.q_RD, CURRENT[0]) & np.isclose(summ.q_UD, CURRENT[1])]
    if ref_path.exists() and len(cur):
        ref = pd.read_csv(ref_path)
        ref = ref[(ref.layout == LAYOUT) & (ref.demand == DEMAND) & (ref.ND == ND)]
        ok = len(ref) and abs(ref["mean gap"].iloc[0] - cur["mean gap"].iloc[0]) <= 1e-6
        print(f"\nCHECK current probabilities (0.3%, 2%) reproduce the {label}: {'PASS' if ok else 'FAIL'} "
              f"(gap test {cur['mean gap'].iloc[0]:.6f}, scan {ref['mean gap'].iloc[0] if len(ref) else float('nan'):.6f})")
        pd.DataFrame([{"check": f"current probabilities reproduce the {label}", "result": "PASS" if ok else "FAIL",
                       "gap test": cur["mean gap"].iloc[0], "scan": ref["mean gap"].iloc[0] if len(ref) else np.nan}]) \
            .to_csv(out_dir / "reference_check.csv", index=False)
    nf = sum(c["result"] == "FAIL" for c in checks)
    print(f"checks: {sum(c['result'] == 'PASS' for c in checks)} PASS, {nf} FAIL, "
          f"{sum(str(c['result']).startswith('LOGGED') for c in checks)} LOGGED")
    print(f"run time: sum over instances {S.seconds.sum():,.0f} s, slowest {S.seconds.max():,.0f} s, "
          f"peak memory {S.peak_memory_GB.max():.2f} GB")
    heatmaps(summ, out_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solver", choices=["highs", "gurobi"], default="highs")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT)
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()
    out_dir = Path(args.out)
    (out_dir / "_cache").mkdir(parents=True, exist_ok=True)
    I.write_instances(RS.INST_DIR, n_levels=[RS.n_patients(DEMAND)], reps=REPS)
    if not args.tables_only:
        threads = args.threads if args.threads is not None else (0 if args.workers == 1 else 1)
        t0 = time.time()
        print(f"gap test: {len(KEYS)} instances (ED_cap + Baseline-MinRisk), solver {args.solver}, {args.workers} worker(s) "
              f"-> {out_dir}", flush=True)
        run_jobs(gap_job, [(k, str(out_dir), args.solver, args.time_limit, threads) for k in KEYS],
                 [name_of(k) for k in KEYS], lambda n: out_dir / "_cache" / f"{n}.pkl", args.workers)
        print(f"wall time of this run: {time.time() - t0:,.0f} s")
    tables(out_dir)


if __name__ == "__main__":
    main()
