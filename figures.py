"""Figures for the epsilon-constraint study. Each figure is saved as PNG (300 dpi) and PDF in figures/.

  Figure 1  Trade-off curve, base case                      Part 1  results_doe/all_runs.csv
  Figure 2  Extra cost by capacity layout                    Part 1
  Figure 3  E_D components by layout (ND 41, 30 patients)    Part 1
  Figure 4  Mean wait by patient class, base case            Part 1
  Figure 5  Benefit map                                      Part 2  results_part2/all_runs.csv, instances.csv
  Figure 6  Scenarios                                        Part 3  results_part3/all_runs.csv
  Figure A1 Main result vs number of instances               Part 2
  Figure A2 Solve time vs number of patients                 Part 2
  Figure S  Gap between the ends of the eps range (scan)     Scan    results_scan/summary.csv
A figure whose results do not exist yet is skipped with a message.

Usage:  python figures.py                         (all figures whose results exist)
        python figures.py --only 1 2 A2           (some figures)
        python figures.py --part1 DIR --part2 DIR --part3 DIR --out DIR
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
LAYOUTS = {"C1": (10, 10, 10), "C2": (4, 10, 10), "C3": (4, 4, 10), "C4": (4, 4, 4)}
# one colour per layout, used in every figure (colorblind-safe categorical palette, fixed order)
LAYOUT_COLOR = {"C1": "#2a78d6", "C2": "#eb6834", "C3": "#1baf7a", "C4": "#eda100"}
BASE_LAYOUT = "C3"
BASE_CASE = dict(ND=41, N=30, layout="C3", share=0.30)
SELLING_PRICE = 373_000          # USD per patient (reference slope in Figure 1)
N_EPS = 5
INK, INK2, GRID, SURF = "#1a1a1a", "#52514e", "#e4e3df", "#ffffff"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "axes.edgecolor": "#9a9893", "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 10,
                     "hatch.linewidth": 0.8, "legend.frameon": False})
LEGEND_OUT = dict(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)


def lighten(hex_color, amount):
    c = np.array(matplotlib.colors.to_rgb(hex_color))
    return tuple(c + (1 - c) * amount)


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"  saved {out / name}.png and .pdf")


def sem(x):
    x = pd.Series(x).dropna()
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def bar(ax, x, values, color, kind, width, label=None):
    """kind 'baseline': light, hatched; 'aware': solid. Mean bar, +/- SE error bar, replications as black dots."""
    v = pd.Series(values).dropna()
    m = v.mean() if len(v) else np.nan
    if kind == "baseline":
        ax.bar(x, m, width, color=lighten(color, 0.75), edgecolor=color, hatch="///", linewidth=0.8, label=label, zorder=2)
    else:
        ax.bar(x, m, width, color=color, edgecolor=color, linewidth=0.8, label=label, zorder=2)
    ax.errorbar(x, m, yerr=sem(v), color=INK, capsize=3, linewidth=1, zorder=4)
    if len(v):
        jit = np.linspace(-width * 0.25, width * 0.25, len(v)) if len(v) > 1 else [0.0]
        ax.scatter(np.asarray(x) + jit, v, s=7, color="black", zorder=5, linewidths=0)
    return m


# ----------------------------------------------------------------------------------------------------------------
# Part 1
# ----------------------------------------------------------------------------------------------------------------
def base_case(df):
    return df[(df.ND == BASE_CASE["ND"]) & (df.N == BASE_CASE["N"]) & (df.layout == BASE_CASE["layout"])
              & np.isclose(df.urgent_share, BASE_CASE["share"])]


def share_of_reduction(step):
    return 100 * (step - 1) / (N_EPS - 1)


def fig1(p1, out):
    bc = base_case(p1)
    pa = bc[bc.eps_step.notna() & bc.cost.notna()]
    if pa.empty:
        return print("  Figure 1: no base-case results")
    k = 1e3
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    g = pa.groupby("eps_step")
    mx, my = g.E_D.mean(), g.cost.mean() / k
    ex, ey = g.E_D.apply(sem), g.cost.apply(sem) / k
    color = LAYOUT_COLOR[BASE_LAYOUT]
    ax.errorbar(mx, my, xerr=ex, yerr=ey, fmt="none", ecolor=INK2, elinewidth=1, capsize=3, zorder=2)
    ax.plot(mx, my, color=color, lw=2, marker="o", ms=6, mec=SURF, mew=1.2, zorder=3,
            label="PatientAware (min cost s.t. E_D ≤ ε)")
    for step in mx.index:
        ax.annotate(f"{share_of_reduction(step):.0f}%", (mx[step], my[step]), xytext=(6, 6), textcoords="offset points",
                    fontsize=9, color=INK2)
    mr = bc[(bc.model == "Baseline-MinRisk") & bc.cost.notna()]
    if len(mr):
        ax.errorbar(mr.E_D.mean(), mr.cost.mean() / k, xerr=sem(mr.E_D), yerr=sem(mr.cost) / k, fmt="D", ms=7,
                    color=INK, capsize=3, zorder=4, label="Baseline-MinRisk")
        x0, y0 = mr.E_D.mean(), mr.cost.mean() / k
        xs = np.array([mx.min() - 0.05 * (mx.max() - mx.min() + 1e-9), x0])
        ax.plot(xs, y0 + SELLING_PRICE / k * (x0 - xs), ls="--", color=INK2, lw=1,
                label=f"slope = selling price (USD {SELLING_PRICE:,.0f} per patient)")
    ax.set_xlabel("E_D: expected patients ineligible at delivery")
    ax.set_ylabel("total cost (thousand USD)")
    ax.set_title("Trade-off curve, base case", loc="left", fontsize=11)
    ax.legend(**LEGEND_OUT)
    save(fig, out, "fig1_tradeoff_base_case")


def rep_means(df, by, cols):
    """Average over all other factors within each replication."""
    return df.groupby(by + ["rep"])[cols].mean().reset_index()


def fig2(p1, out):
    pa = p1[p1.eps_step.notna() & p1["extra cost vs MinRisk (%)"].notna()].copy()
    if pa.empty:
        return print("  Figure 2: no PatientAware results")
    pa["share"] = share_of_reduction(pa.eps_step)
    R = rep_means(pa, ["layout", "share"], ["extra cost vs MinRisk (%)"])
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for layout in LAYOUTS:
        r = R[R.layout == layout]
        if r.empty:
            continue
        g = r.groupby("share")["extra cost vs MinRisk (%)"]
        x = g.mean().index.values
        ax.fill_between(x, g.min(), g.max(), color=LAYOUT_COLOR[layout], alpha=0.15, linewidth=0)
        ax.errorbar(x, g.mean(), yerr=g.apply(sem), color=LAYOUT_COLOR[layout], lw=2, marker="o", ms=5, mec=SURF,
                    capsize=2.5, label=f"{layout} {LAYOUTS[layout]}")
    ax.set_xlabel("share of the possible reduction in E_D saved (%)")
    ax.set_ylabel("extra cost over Baseline-MinRisk (%)")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_title("Extra cost by capacity layout", loc="left", fontsize=11)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(color=INK2, alpha=0.15)); labels.append("min–max over replications")
    ax.legend(handles, labels, title="Lines (Phil, Hou, LA)", **LEGEND_OUT)
    save(fig, out, "fig2_extra_cost_by_layout")


def fig3(p1, out):
    sub = p1[(p1.ND == 41) & (p1.N == 30)]
    piv = sub.pivot_table(index=["layout", "urgent_share", "rep"], columns="model", values="E_D")
    need = {"ED_cap (diagnostic)", "Baseline-MinRisk"}
    if piv.empty or not need <= set(piv.columns):
        return print("  Figure 3: no results for ND 41, 30 patients")
    piv = piv.reset_index()
    piv["bottom"] = piv["ED_cap (diagnostic)"]
    piv["middle"] = piv["Baseline-MinRisk"] - piv["ED_cap (diagnostic)"]
    R = rep_means(piv, ["layout"], ["bottom", "middle", "Baseline-MinRisk"])
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    w = 0.6
    for i, layout in enumerate(LAYOUTS):
        r = R[R.layout == layout]
        if r.empty:
            continue
        col = LAYOUT_COLOR[layout]
        b, m = r.bottom.mean(), r.middle.mean()
        ax.bar(i, b, w, color=col, edgecolor=col, zorder=2)
        ax.bar(i, m, w, bottom=b, color=lighten(col, 0.75), edgecolor=col, hatch="///", zorder=2)
        ax.errorbar(i, r["Baseline-MinRisk"].mean(), yerr=sem(r["Baseline-MinRisk"]), color=INK, capsize=3, lw=1, zorder=4)
        jit = np.linspace(-w * 0.25, w * 0.25, len(r)) if len(r) > 1 else [0.0]
        ax.scatter(i + jit, r["Baseline-MinRisk"], s=7, color="black", zorder=5, linewidths=0)
    ax.set_xticks(range(len(LAYOUTS)), [f"{c}\n{LAYOUTS[c]}" for c in LAYOUTS])
    ax.set_ylabel("E_D: expected patients ineligible at delivery")
    ax.set_title("E_D components by layout (ND 41, 30 patients)", loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    grey = "#7a7974"
    handles = [Patch(facecolor=lighten(grey, 0.75), edgecolor=grey, hatch="///", label="Baseline-MinRisk − ED_cap"),
               Patch(facecolor=grey, edgecolor=grey, label="ED_cap"),
               Line2D([], [], marker="o", ls="none", color="black", ms=3, label="Baseline-MinRisk E_D, replications")]
    ax.legend(handles=handles, **LEGEND_OUT)
    save(fig, out, "fig3_ED_components_by_layout")


def fig4(p1, out):
    bc = base_case(p1)
    models = [("Baseline-MinRisk", "baseline"), (None, "aware")]
    if bc.empty:
        return print("  Figure 4: no base-case results")
    col = LAYOUT_COLOR[BASE_LAYOUT]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    w = 0.36
    for gi, (cls, colname) in enumerate([("urgent", "mean wait urgent"), ("regular", "mean wait regular")]):
        for j, (model, kind) in enumerate(models):
            sub = bc[bc.eps_step == 3] if model is None else bc[bc.model == model]
            x = gi + (j - 0.5) * (w + 0.03)
            label = None if gi else ("PatientAware (50% of the possible reduction)" if model is None else model)
            bar(ax, x, sub.set_index("rep")[colname], col, kind, w, label=label)
    ax.set_xticks([0, 1], ["urgent patients", "regular patients"])
    ax.set_ylabel("mean wait at the facility (days)")
    ax.set_title("Mean wait by patient class, base case", loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    ax.legend(**LEGEND_OUT)
    save(fig, out, "fig4_wait_by_class")


# ----------------------------------------------------------------------------------------------------------------
# Part 2
# ----------------------------------------------------------------------------------------------------------------
def fig5(inst, out):
    if inst is None or inst.empty:
        return print("  Figure 5: no Part 2 results")
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ok = inst[~inst.set_aside.astype(bool)]
    aside = inst[inst.set_aside.astype(bool)]
    cmap = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#2a78d6", "#0d366b"])
    sc = ax.scatter(ok["load busiest facility"], ok.arrival_days, c=ok["E_D reduction at strictest eps (%)"], cmap=cmap,
                    s=26, edgecolors=SURF, linewidths=0.5, zorder=3)
    ax.scatter(aside["load busiest facility"], aside.arrival_days, marker="x", color="#9a9893", s=26, zorder=2,
               label="set aside (ED_cap infeasible)")
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("reduction in E_D at the strictest ε (% of Baseline-MinRisk)")
    cb.outline.set_visible(False)
    ax.set_xlabel("load of the busiest facility")
    ax.set_ylabel("arrival period (days)")
    ax.set_title("Benefit map", loc="left", fontsize=11)
    if len(aside):
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.14), borderaxespad=0)
    save(fig, out, "fig5_benefit_map")


def figA1(inst, out):
    if inst is None or inst.empty:
        return print("  Figure A1: no Part 2 results")
    s = inst.sort_values("i")
    v = s["E_D reduction at strictest eps (%)"]
    k = np.arange(1, len(s) + 1)
    run_mean = v.expanding().mean().values
    run_se = np.array([sem(v.iloc[:i]) for i in k])
    n_ok = v.notna().cumsum().values
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.fill_between(k, run_mean - run_se, run_mean + run_se, color="#2a78d6", alpha=0.18, linewidth=0, label="± standard error")
    ax.plot(k, run_mean, color="#2a78d6", lw=2, label="mean over the first k instances")
    for ref in (300, 500):
        ax.axvline(ref, ls="--", color=INK2, lw=1)
    ax.set_xlabel("number of instances k (design order)")
    ax.set_ylabel("mean reduction in E_D at the strictest ε (%)")
    ax.set_title("Main result vs number of instances", loc="left", fontsize=11)
    ax.set_xlim(0, max(510, len(s) + 10))
    ax.legend(**LEGEND_OUT)
    save(fig, out, "figA1_main_result_vs_instances")


def figA2(p2, out):
    if p2 is None or p2.empty:
        return print("  Figure A2: no Part 2 results")
    d = p2[p2.solve_s.notna()].copy()
    d["type"] = d.model.where(~d.model.str.startswith("PatientAware"), "PatientAware (any ε)")
    colors = {"Baseline-MinRisk": "#2a78d6", "ED_cap (diagnostic)": "#eb6834", "PatientAware (any ε)": "#1baf7a"}
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for t, c in colors.items():
        s = d[d.type == t]
        if len(s):
            ax.scatter(s.N, s.solve_s.clip(lower=1e-2), s=12, color=c, alpha=0.7, linewidths=0, label=t)
    ax.set_yscale("log")
    ax.set_xlabel("number of patients")
    ax.set_ylabel("solve time (s, log scale)")
    ax.set_title("Solve time vs number of patients", loc="left", fontsize=11)
    ax.legend(**LEGEND_OUT)
    save(fig, out, "figA2_solve_time_vs_patients")


# ----------------------------------------------------------------------------------------------------------------
# Part 3
# ----------------------------------------------------------------------------------------------------------------
SCENARIOS = ["Base case", "Steady arrivals", "Transport delay", "Line outage", "30-day arrivals, no surge", "Demand surge"]
SURGE_BLOCK = ["30-day arrivals, no surge", "Demand surge"]     # the surge is compared with its 30-day reference


def fig6(p3, out):
    if p3 is None or p3.empty:
        return print("  Figure 6: no Part 3 results")
    by = p3.set_index(["scenario", "rep"])
    red = {lvl: by[by.eps_step == step]["E_D reduction vs MinRisk"] for lvl, step in (("50", 3), ("strict", N_EPS))}
    col = LAYOUT_COLOR[BASE_LAYOUT]
    c50 = lighten(col, 0.45)
    scen = [s for s in SCENARIOS if s in p3.scenario.unique()]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    w = 0.36
    get = lambda lvl, s: red[lvl].xs(s, level="scenario") if s in red[lvl].index.get_level_values(0) else pd.Series(dtype=float)
    for i, s in enumerate(scen):
        bar(ax, i - w / 2 - 0.015, get("50", s), c50, "aware", w, label="PatientAware, 50% level" if i == 0 else None)
        bar(ax, i + w / 2 + 0.015, get("strict", s), col, "aware", w, label="PatientAware, strictest ε" if i == 0 else None)
    first_ref = next((i for i, s in enumerate(scen) if s in SURGE_BLOCK), len(scen))
    blocks = [("Base case", 0, first_ref, "base case value", "--"),
              ("30-day arrivals, no surge", first_ref, len(scen), "30-day reference value", ":")]
    for ref, lo, hi, lab, ls in blocks:
        if ref not in scen or hi <= lo:
            continue
        for lvl, c in (("50", c50), ("strict", col)):
            ax.hlines(get(lvl, ref).mean(), lo - 0.5, hi - 0.5, colors=c, linestyles=ls, linewidth=1.3, zorder=1,
                      label=f"{lab}, {'50% level' if lvl == '50' else 'strictest ε'}")
    if 0 < first_ref < len(scen):
        ax.axvline(first_ref - 0.5, color="#c9c7c1", lw=0.8, zorder=0)
    ax.axhline(0, color="#9a9893", lw=0.8)
    ax.set_xticks(range(len(scen)), [s.replace(", ", ",\n") for s in scen])
    ax.set_ylabel("reduction in E_D vs Baseline-MinRisk (patients)")
    ax.set_title("Scenarios", loc="left", fontsize=11)
    ax.grid(axis="x", visible=False)
    ax.legend(**LEGEND_OUT)
    save(fig, out, "fig6_scenarios")


# ----------------------------------------------------------------------------------------------------------------
# Exploration scan
# ----------------------------------------------------------------------------------------------------------------
def figS(summ, out):
    if summ is None or summ.empty:
        return print("  Figure S: no scan results")
    layouts = [c for c in LAYOUTS if c in summ.layout.unique()]
    demands, nds = sorted(summ.demand.unique()), sorted(summ.ND.unique())
    cmap = LinearSegmentedColormap.from_list("blue", ["#e8f1fd", "#86b6ef", "#2a78d6", "#104281"])
    vmax = np.nanmax(summ["mean gap"].values) if summ["mean gap"].notna().any() else 1.0
    fig, axes = plt.subplots(1, len(layouts), figsize=(4.2 * len(layouts) + 1.6, 4.4), sharey=True, squeeze=False)
    for ax, layout in zip(axes[0], layouts):
        sub = summ[summ.layout == layout].set_index(["ND", "demand"])
        Z = np.full((len(nds), len(demands)), np.nan)
        for i, nd in enumerate(nds):
            for j, dm in enumerate(demands):
                if (nd, dm) in sub.index:
                    Z[i, j] = sub.loc[(nd, dm), "mean gap"]
        ax.pcolormesh(np.arange(len(demands) + 1) - 0.5, np.arange(len(nds) + 1) - 0.5, np.ma.masked_invalid(Z),
                      cmap=cmap, vmin=0, vmax=vmax, edgecolors=SURF, linewidth=1.5)
        for i, nd in enumerate(nds):
            for j, dm in enumerate(demands):
                if (nd, dm) not in sub.index:
                    continue
                n_inf, n_rep = sub.loc[(nd, dm), "infeasible replications"], sub.loc[(nd, dm), "replications"]
                if n_inf >= n_rep:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#ecebe7", edgecolor=SURF, lw=1.5))
                    ax.scatter(j, i, marker="x", s=70, color="#6b6a66", linewidths=1.6, zorder=3)
                elif n_inf > 0:
                    ax.scatter(j + 0.3, i + 0.3, marker="x", s=22, color="#3b3a37", linewidths=1.2, zorder=3)
        ax.set_xticks(range(len(demands)), [f"{d:,.0f}" for d in demands])
        ax.set_yticks(range(len(nds)), [str(n) for n in nds])
        ax.set_xlabel("demand (patients per year)")
        ax.set_title(f"{layout} {LAYOUTS[layout]}", loc="left", fontsize=10)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0][0].set_ylabel("ND (days)")
    sm = matplotlib.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(0, vmax))
    cb = fig.colorbar(sm, ax=axes[0].tolist(), pad=0.02, fraction=0.04)
    cb.set_label("mean gap, ED_minrisk − ED_cap (patients)")
    cb.outline.set_visible(False)
    n_inf, n_rep = summ["infeasible replications"], summ["replications"]
    handles = []
    if (n_inf >= n_rep).any():
        handles.append(Line2D([], [], marker="x", ls="none", color="#6b6a66", ms=8, mew=1.6, label="all replications infeasible"))
    if ((n_inf > 0) & (n_inf < n_rep)).any():
        handles.append(Line2D([], [], marker="x", ls="none", color="#3b3a37", ms=5, mew=1.2, label="some replications infeasible"))
    if handles:
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, 0.0), ncol=2, frameon=False)
    fig.suptitle("Gap between the ends of the ε range", x=0.01, ha="left", fontsize=11)
    save(fig, out, "figS_scan_gap_heatmap")


def read(path):
    return pd.read_csv(path) if path.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part1", default=str(ROOT / "results_doe"))
    ap.add_argument("--part2", default=str(ROOT / "results_part2"))
    ap.add_argument("--part3", default=str(ROOT / "results_part3"))
    ap.add_argument("--scan", default=str(ROOT / "results_scan"))
    ap.add_argument("--out", default=str(ROOT / "figures"))
    ap.add_argument("--only", nargs="+", help="figure ids, e.g. 1 2 5 A1")
    args = ap.parse_args()
    out = Path(args.out)
    want = lambda f: not args.only or f in args.only
    p1 = read(Path(args.part1) / "all_runs.csv")
    p2 = read(Path(args.part2) / "all_runs.csv")
    inst = read(Path(args.part2) / "instances.csv")
    p3 = read(Path(args.part3) / "all_runs.csv")
    scan = read(Path(args.scan) / "summary.csv")
    for fid, fn, data, src in [("1", fig1, p1, args.part1), ("2", fig2, p1, args.part1), ("3", fig3, p1, args.part1),
                               ("4", fig4, p1, args.part1), ("5", fig5, inst, args.part2), ("6", fig6, p3, args.part3),
                               ("A1", figA1, inst, args.part2), ("A2", figA2, p2, args.part2), ("S", figS, scan, args.scan)]:
        if not want(fid):
            continue
        print(f"Figure {fid}:")
        if data is None:
            print(f"  skipped: no results in {src}")
            continue
        fn(data, out)


if __name__ == "__main__":
    main()
