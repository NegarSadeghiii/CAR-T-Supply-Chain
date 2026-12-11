"""Fairness check: the ND = 63 capacity check with an extra limit E_UR <= delta on PatientAware.

E_UR = expected number of patients who arrived regular and are urgent (not ineligible) on their delivery day, the sum
over regular patients of pi[R, TRT, U] (the same Markov chain as r^D), computed per plan in the model.
Setting: 1,000 per year, 90-day arrivals, ND 63, 30% urgent, holding 177.22 USD per day, replication 1, worst case,
14 lines (3, 3, 8) and 18 lines (4, 4, 10). The Baseline does not change (min cost, then max E_D); it is reused from the
capacity check (results/_cache/).

delta: two whole numbers per capacity level from the worst-case Baseline E_UR, rounded up so the Baseline still meets
it: ceil(E_UR) + 1 and ceil(E_UR). The Baseline E_UR is read from the cached Baseline, or from results/eur_resolve/
(written by run_eur_table.py --resolve) when the Baseline was solved before E_UR was recorded; --deltas overrides.
Per capacity level and delta:
  lowest E_UR the capacity allows   min E_UR subject to capacity only (cost ignored); one solve per capacity level
  floor                             min E_D subject to capacity and E_UR <= delta (cost ignored)
  PatientAware                      min cost s.t. E_D <= eps, E_UR <= delta -> C; then max E_D s.t. cost <= C(1 + 1e-6),
                                    E_D <= eps, E_UR <= delta; at eps = worst-case Baseline E_D - k, k = 0, 1, 2, ...
                                    while eps >= the floor, plus the floor point
If the lowest E_UR exceeds delta, or PatientAware is infeasible at k = 0, the delta is reported and skipped.
Inflection point = the last k with no extra cost (cost <= C* (1 + 1e-6)).

Figure fig_fairness_check (one panel per capacity level, title "ND = 63 days"): total cost (thousand USD) against
patients saved vs the worst-case Baseline; three curves: no constraint (the capacity-check results) and the two deltas;
each curve's inflection point hollow. Tables: table.csv (per capacity level and delta), points.csv (every point),
checks.csv. Outputs in results/fairness_check/. Gurobi with IntFeasTol and FeasibilityTol 1e-9, 3600 s per solve.

Usage
  python run_fairness_check.py --workers 4 --threads 1
  python run_fairness_check.py --deltas 14:30,29 18:27,26 --workers 4 --threads 1     # deltas given
  python run_fairness_check.py --tables-only
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo

import model as M
import run_capacity_check as C
import run_experiments as X
from common import TA_COLS, _chk_factory, _dump, _load, peak_memory_gb, run_jobs

REP = 1
FREE_TOL = 1e-6


def names(key, delta=None, k=None, kind="pa"):
    base = f"{key}_r{REP:02d}"
    if kind == "eurmin":
        return f"{base}_eurmin"
    if kind == "floor":
        return f"{base}_eur{delta}_floor"
    return f"{base}_eur{delta}_worst_cap" if k == "cap" else f"{base}_eur{delta}_worst_k{k:02d}"


def fair_job(job):
    """kind 'eurmin': min E_UR; 'floor': min E_D s.t. E_UR <= delta; 'pa': PatientAware worst case with E_UR <= delta."""
    kind, cfg, delta, k, eps, cost_base, ed_base, days, out_dir, solver, time_limit, threads, inst = job
    t0 = time.time()
    checks = []
    chk = _chk_factory(checks, inst)
    seed, pat, d, plans = X.make_instance(cfg, REP, days)
    row = X._common_row(cfg, REP, days, inst, pat, d, plans, seed)
    row.update(kind=kind, delta=delta, k=k, eps=eps)
    mdl = M.build_model(d, plans)
    opt = M.new_solver(solver, time_limit, threads)

    def finish(label, s, eps_=None):
        m, det = X._solved_plan(d, plans, mdl, chk, label, s, cfg["hc"], eps=eps_)
        if m is None:
            return None
        chk(label, "E_UR recomputed = solver value (1e-6)", abs(m["E_UR"] - pyo.value(mdl.EUR)) <= 1e-6,
            f"{m['E_UR']:.6f} vs {pyo.value(mdl.EUR):.6f}")
        if delta is not None:
            chk(label, "E_UR <= delta", m["E_UR"] <= delta + 1e-6, f"{m['E_UR']:.6f} vs {delta}")
        row.update({"E_D": m["E_D"], "E_UR": m["E_UR"], "E_U": m["E_U"], "cost": m["cost"],
                    **{c: m[c] for c in TA_COLS + ["mean wait urgent", "mean wait regular"]},
                    **{c: m[c] for c in ("cost manufacturing", "cost transport", "cost holding")}})
        return m

    if kind == "eurmin":
        s = M.solve(opt, mdl, "EUR")
        X._record(row, "min E_UR", s)
        finish("lowest E_UR (capacity only)", s)
        row["status"] = s["status"]
    elif kind == "floor":
        s = M.solve(opt, mdl, "ED", eur_cap=delta)
        X._record(row, "min E_D", s)
        finish(f"floor (E_UR <= {delta})", s)
        row["status"] = s["status"]
    else:
        label = f"PatientAware worst E_UR<={delta} k={k}"
        s1 = M.solve(opt, mdl, "cost", eps=eps, eur_cap=delta)
        X._record(row, "step 1 (min cost)", s1)
        chk(f"{label} step 1", "solve optimal or logged", True if s1["status"] == "optimal"
            else f"LOGGED ({s1['status']}, gap {s1['mip_gap']:.2e})" if s1["has_solution"] else f"LOGGED ({s1['status']})")
        if s1["has_solution"]:
            cap = s1["objective"] * (1 + M.TIE_TOL)
            row["C_eps"] = s1["objective"]
            s2 = M.solve(opt, mdl, "EDmax", cost_cap=cap, eps=eps, eur_cap=delta)
            X._record(row, "step 2 (max E_D)", s2)
            m = finish(label, s2, eps)
            if m is not None:
                row.update({"patients saved": ed_base - m["E_D"], "extra cost": m["cost"] - cost_base})
                chk(label, "step 2 keeps the minimum cost (within 1e-6 relative)", m["cost"] <= cap + 1e-6)
                chk(label, "cost >= Baseline cost (within 1e-6 relative)", m["cost"] >= cost_base * (1 - M.TIE_TOL) - 1e-6)
        row["status"] = ("infeasible" if s1["status"] == "infeasible" else
                         "optimal" if s1["status"] == "optimal" and row.get("step 2 (max E_D) status") == "optimal"
                         else "not optimal (see the solve statuses)")
    row.update({"seconds": time.time() - t0, "peak_memory_GB": peak_memory_gb()})
    _dump(Path(out_dir) / "_cache" / f"{inst}.pkl", dict(row=row, checks=checks))


def baseline_eur(out_dir, key):
    """Worst-case Baseline E_UR and where it came from."""
    for src, d in (("cached Baseline", out_dir / "_cache"), ("results/eur_resolve (re-solved Baseline)", out_dir / "eur_resolve" / "_cache")):
        f = d / f"{C.base_name(key)}.pkl"
        if f.exists():
            v = _load(f)["row"].get("E_UR (worst)", np.nan)
            if np.isfinite(v):
                return v, src
    return np.nan, "not available"


def parse_deltas(spec):
    out = {}
    for item in spec or []:
        t, vals = item.split(":")
        out[int(t)] = [int(v) for v in vals.split(",")]
    return out


def setup(out_dir, args):
    """Per capacity level: Baseline row, its E_UR, and the deltas."""
    days = args.arrival_days
    given = parse_deltas(args.deltas)
    levels = {}
    for t in C.TOTALS:
        cfg = C.cfg_of(t)
        key = X.cfg_key(cfg, days)
        f = out_dir / "_cache" / f"{C.base_name(key)}.pkl"
        b = _load(f)["row"] if f.exists() else None
        eur, src = baseline_eur(out_dir, key) if b is not None else (np.nan, "no Baseline")
        if t in given:
            deltas, how = given[t], "given (--deltas)"
        elif np.isfinite(eur):
            deltas, how = [math.ceil(eur - 1e-9) + 1, math.ceil(eur - 1e-9)], f"ceil(Baseline E_UR) + 1 and ceil; E_UR from {src}"
        else:
            deltas, how = [], "Baseline E_UR not available: run run_eur_table.py --nd 63 --totals 14 18 --resolve, or give --deltas"
        levels[t] = dict(cfg=cfg, key=key, base=b, eur=eur, eur_src=src, deltas=deltas, how=how)
    return levels


def run(out_dir, args, threads):
    days = args.arrival_days
    cache = lambda n: out_dir / "_cache" / f"{n}.pkl"
    need = [t for t in C.TOTALS if not cache(C.base_name(X.cfg_key(C.cfg_of(t), days))).exists()]
    if need:
        print(f"Baselines missing for {need} lines: solving them (run_capacity_check.py normally does this)", flush=True)
        run_jobs(X.base_job, [(C.cfg_of(t), REP, days, str(out_dir), args.solver_name, args.time_limit, threads) for t in need],
                 [C.base_name(X.cfg_key(C.cfg_of(t), days)) for t in need], cache, args.workers, max_mem_gb=args.max_mem_gb)
    L = setup(out_dir, args)
    for t, lv in L.items():
        print(f"{t} lines: Baseline E_UR {lv['eur']:.4f} ({lv['eur_src']}); deltas {lv['deltas']} ({lv['how']})", flush=True)
    jobs, nm = [], []

    def add(j):
        if not cache(j[-1]).exists():
            jobs.append(j)
            nm.append(j[-1])

    common = lambda: (days, str(out_dir), args.solver_name, args.time_limit, threads)
    for t, lv in L.items():
        if lv["base"] is None or "ED_worst" not in lv["base"]:
            continue
        add(("eurmin", lv["cfg"], None, None, None, None, None, *common(), names(lv["key"], kind="eurmin")))
        for dl in lv["deltas"]:
            add(("floor", lv["cfg"], dl, None, None, None, None, *common(), names(lv["key"], dl, kind="floor")))
    print(f"helper solves (lowest E_UR, floors): {len(jobs)} to solve", flush=True)
    run_jobs(fair_job, jobs, nm, cache, args.workers, max_mem_gb=args.max_mem_gb)
    for phase in ("k0", "rest"):
        jobs, nm = [], []
        for t, lv in L.items():
            b = lv["base"]
            if b is None or "ED_worst" not in b:
                continue
            em = cache(names(lv["key"], kind="eurmin"))
            eurmin = _load(em)["row"].get("E_UR", np.nan) if em.exists() else np.nan
            for dl in lv["deltas"]:
                if np.isfinite(eurmin) and eurmin > dl + 1e-6:
                    continue
                fl = cache(names(lv["key"], dl, kind="floor"))
                floor = _load(fl)["row"].get("E_D", np.nan) if fl.exists() else np.nan
                if not np.isfinite(floor):
                    continue
                if phase == "rest":
                    k0 = cache(names(lv["key"], dl, 0))
                    if not k0.exists() or _load(k0)["row"].get("status") == "infeasible":
                        continue
                for k, eps in points(b["ED_worst"], floor):
                    if (phase == "k0") != (k == 0):
                        continue
                    add(("pa", lv["cfg"], dl, k, eps, b["cost (worst)"], b["ED_worst"], *common(), names(lv["key"], dl, k)))
        print(f"PatientAware with E_UR <= delta ({'k = 0' if phase == 'k0' else 'k >= 1 and the floor'}): {len(jobs)} to solve",
              flush=True)
        run_jobs(fair_job, jobs, nm, cache, args.workers, max_mem_gb=args.max_mem_gb)


def points(top, floor):
    """[(k, eps)]: eps = top - k while eps >= floor, then ("cap", floor) unless the last k reaches it."""
    out, k = [], 0
    while top - k >= floor - 1e-9:
        out.append((k, max(top - k, floor)))
        k += 1
    if top - (k - 1) > floor + 1e-9:
        out.append(("cap", floor))
    return out


def collect(out_dir, args):
    L = setup(out_dir, args)
    summ, pts, checks = [], [], []
    for t, lv in L.items():
        b = lv["base"]
        head = {"total lines": t, "layout": str(lv["cfg"]["lines"]), "ND": lv["cfg"]["ND"]}
        if b is None or "ED_worst" not in b:
            summ.append({**head, "status": "no Baseline (run run_capacity_check.py first)"})
            continue
        top, C0 = b["ED_worst"], b["cost (worst)"]
        em = out_dir / "_cache" / f"{names(lv['key'], kind='eurmin')}.pkl"
        eurmin = np.nan
        if em.exists():
            r = _load(em)
            eurmin = r["row"].get("E_UR", np.nan)
            checks += r["checks"]
        # no constraint: the capacity-check curve
        curves = [(None, [])]
        for k, eps in C.points(b):
            if k == 0:
                p = {"E_D": top, "cost": C0, "E_UR": lv["eur"] if lv["eur_src"] == "cached Baseline" else np.nan,
                     "turnaround mean (urgent)": b["turnaround mean (urgent) (worst)"],
                     "turnaround mean (regular)": b["turnaround mean (regular) (worst)"], "status": "Baseline"}
            else:
                g = out_dir / "_cache" / f"{C.point_name(lv['key'], k)}.pkl"
                if not g.exists():
                    continue
                p = _load(g)["row"]
            curves[0][1].append((k, eps, p))
        for dl in lv["deltas"]:
            fl = out_dir / "_cache" / f"{names(lv['key'], dl, kind='floor')}.pkl"
            floor = np.nan
            if fl.exists():
                r = _load(fl)
                floor = r["row"].get("E_D", np.nan)
                checks += r["checks"]
            row = {**head, "delta (E_UR <=)": dl, "Baseline E_UR": lv["eur"], "delta rule": lv["how"],
                   "lowest E_UR the capacity allows": eurmin, "floor (min E_D with E_UR <= delta)": floor,
                   "worst-case Baseline E_D (top)": top, "range (top - floor)": top - floor if np.isfinite(floor) else np.nan}
            if np.isfinite(eurmin) and eurmin > dl + 1e-6:
                summ.append({**row, "status": f"infeasible: lowest E_UR {eurmin:.4f} > {dl}"})
                continue
            if not np.isfinite(floor):
                summ.append({**row, "status": "floor not solved yet"})
                continue
            cur = []
            for k, eps in points(top, floor):
                g = out_dir / "_cache" / f"{names(lv['key'], dl, k)}.pkl"
                if not g.exists():
                    continue
                r = _load(g)
                checks += r["checks"]
                cur.append((k, eps, r["row"]))
            k0 = [p for k, e, p in cur if k == 0]
            if k0 and k0[0].get("status") == "infeasible":
                summ.append({**row, "status": "infeasible at k = 0 (skipped)"})
                continue
            curves.append((dl, cur))
            summ.append({**row, "status": "solved" if len(cur) == len(points(top, floor)) else "incomplete"})
        for dl, cur in curves:
            free = []
            for k, eps, p in cur:
                cost = p.get("cost", np.nan)
                rec = {**head, "curve": "no E_UR constraint" if dl is None else f"E_UR <= {dl}", "delta": dl,
                       "point": "Baseline (k = 0)" if k == 0 else ("floor" if k == "cap" else f"k = {k}"),
                       "k": np.nan if k == "cap" else k, "eps": eps, "E_D": p.get("E_D", np.nan),
                       "patients saved": top - p.get("E_D", np.nan), "E_UR": p.get("E_UR", np.nan),
                       "total cost (USD)": cost, "extra cost (USD)": cost - C0,
                       "turnaround urgent (days)": p.get("turnaround mean (urgent)", np.nan),
                       "turnaround regular (days)": p.get("turnaround mean (regular)", np.nan), "status": p.get("status")}
                rec["no extra cost"] = bool(np.isfinite(cost) and cost <= C0 * (1 + FREE_TOL))
                if rec["no extra cost"] and k != "cap":
                    free.append(k)
                pts.append(rec)
            last = max(free) if free else np.nan
            for s in summ:
                if s.get("total lines") == t and (dl is not None and s.get("delta (E_UR <=)") == dl):
                    s["inflection point (last k with no extra cost)"] = last
            if dl is None:
                summ.append({**head, "delta (E_UR <=)": "none", "worst-case Baseline E_D (top)": top,
                             "floor (min E_D with E_UR <= delta)": b["ED_cap"], "range (top - floor)": top - b["ED_cap"],
                             "inflection point (last k with no extra cost)": last, "status": "capacity-check results"})
    cols = ["total lines", "layout", "ND", "delta (E_UR <=)", "Baseline E_UR", "lowest E_UR the capacity allows",
            "worst-case Baseline E_D (top)", "floor (min E_D with E_UR <= delta)", "range (top - floor)",
            "inflection point (last k with no extra cost)", "status", "delta rule"]
    S = pd.DataFrame(summ)
    S = S.reindex(columns=[c for c in cols if c in S] + [c for c in S if c not in cols])
    return L, S, pd.DataFrame(pts), checks


def figure(od, L, S, P):
    plt = X._plt()
    fig, axs = plt.subplots(1, len(L), figsize=(6.6 * len(L), 4.8), squeeze=False)
    shades = [X.SHADES["worst"][i] for i in (0, 2, 3)]
    markers = ["o", "s", "^"]
    for i, (ax, (t, lv)) in enumerate(zip(axs[0], L.items())):
        labels = ["no E_UR constraint"] + [f"E_UR <= {d}" for d in lv["deltas"]]
        for j, lab in enumerate(labels):
            col, mk = shades[j % 3], markers[j % 3]
            name = "No E_UR constraint" if j == 0 else f"E_UR ≤ {lv['deltas'][j - 1]}"
            Q = P[(P["total lines"] == t) & (P.curve == lab)].dropna(subset=["E_D"]) if len(P) else pd.DataFrame()
            if Q.empty:
                st = S[(S["total lines"] == t) & (S["delta (E_UR <=)"] == (lv["deltas"][j - 1] if j else "none"))]
                note = st.status.iloc[0] if len(st) else "no result"
                ax.plot([], [], color=col, marker=mk, linestyle=("-", "--", ":")[j % 3], label=f"{name}: {note}")
                continue
            Q = Q.sort_values("patients saved")
            ls, lw, ms, z = (("-", 3.0, 8, 1), ("--", 1.5, 5, 2), (":", 1.8, 5, 2))[j % 3]   # all visible where they overlap
            ax.plot(Q["patients saved"], Q["total cost (USD)"] / 1e3, color=col, marker=mk, markersize=ms, linewidth=lw,
                    linestyle=ls, label=name, zorder=z)
            free = Q[Q["no extra cost"] & Q.k.notna()]
            if len(free):
                lf = free.loc[free.k.idxmax()]
                ax.plot([lf["patients saved"]], [lf["total cost (USD)"] / 1e3], marker=mk, markersize=11,
                        markerfacecolor="none", markeredgecolor=col, markeredgewidth=1.6, linestyle="none", zorder=3)
        ax.plot([], [], marker="o", markersize=11, markerfacecolor="none", markeredgecolor="black", markeredgewidth=1.6,
                linestyle="none", label="Inflection point (last k with no extra cost)")
        ax.set_ylabel("Total cost (thousand USD)")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        X._headroom(ax, 0.6)
        X._panel(ax, f"({chr(97 + i)}) {t} lines {lv['cfg']['lines']}", "Patients saved vs worst-case Baseline")
    fig.suptitle(f"ND = {C.ND} days", fontweight="bold", fontsize=13)
    fig.tight_layout(pad=1.5)
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(od / f"fig_fairness_check.{ext}", bbox_inches="tight", pad_inches=0.3, **kw)
    plt.close(fig)
    print(f"  saved {od / 'fig_fairness_check'}.png and .pdf")


def report(out_dir, args):
    od = out_dir / args.out_name
    od.mkdir(parents=True, exist_ok=True)
    L, S, P, checks = collect(out_dir, args)
    S.to_csv(od / "table.csv", index=False)
    P.to_csv(od / "points.csv", index=False)
    Ck = pd.DataFrame(checks, columns=["instance", "model", "check", "result", "note"])
    Ck.to_csv(od / "checks.csv", index=False)
    res = Ck.result.where(~Ck.result.str.startswith("LOGGED"), "LOGGED") if len(Ck) else pd.Series(dtype=str)
    print(f"checks: {int((res == 'PASS').sum())} PASS, {int((res == 'FAIL').sum())} FAIL, {int((res == 'LOGGED').sum())} LOGGED")
    bad = Ck[Ck.result != "PASS"] if len(Ck) else Ck
    if len(bad):
        print(bad.to_string(index=False))
    pd.set_option("display.width", 250, "display.max_columns", 40)
    show = [c for c in ["total lines", "delta (E_UR <=)", "Baseline E_UR", "lowest E_UR the capacity allows",
                        "worst-case Baseline E_D (top)", "floor (min E_D with E_UR <= delta)", "range (top - floor)",
                        "inflection point (last k with no extra cost)", "status"] if c in S]
    print(S[show].to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    if len(P):
        for (t, cur), g in P.groupby(["total lines", "curve"], sort=False):
            print(f"\n{t} lines, {cur}:")
            print(g[["point", "eps", "E_D", "E_UR", "total cost (USD)", "turnaround urgent (days)",
                     "turnaround regular (days)", "status"]].to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
        figure(od, L, S, P)
    print(f"  saved {od / 'table.csv'}, {od / 'points.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nd", type=int, default=63)
    ap.add_argument("--totals", type=int, nargs="+", default=[14, 18])
    ap.add_argument("--deltas", nargs="+", help="per capacity level, e.g. 14:30,29 18:27,26 (default: from the Baseline E_UR)")
    ap.add_argument("--solver", choices=["gurobi", "highs"], default="gurobi")
    ap.add_argument("--time-limit", type=float, default=3600.0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--max-mem-gb", type=float)
    ap.add_argument("--arrival-days", type=int, default=X.ARRIVAL_DAYS, help="arrival period (default 90; for tests)")
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("--out", default=str(X.OUT_DIR))
    ap.add_argument("--out-name", default="fairness_check")
    args = ap.parse_args()
    C.TOTALS, C.ND = list(args.totals), args.nd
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
