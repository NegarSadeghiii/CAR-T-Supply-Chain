"""Concrete examples of equal-cost solutions (holding cost in the objective, HC = 177.22 USD per waiting day).

Base case C3 (4, 4, 10), 1,000 per year, 90-day arrivals, ND 52, 30% urgent, replication 1 (seed 901,001), HiGHS.
  Example 1, Baseline:          min cost -> C*; with cost <= C*(1 + 1e-6): min E_D (plan A), max E_D (plan B).
  Example 2, PatientAware k=3:  eps = E_D(B) - 3; min cost s.t. E_D <= eps -> C_eps; with cost <= C_eps(1 + 1e-6)
                                and E_D <= eps: min E_D (plan C), max E_D (plan D).
Costs are recomputed from the chosen plans: manufacturing CVM[m], transport TT1*U1 + TT2*U2, holding HC * wait.
Outputs in results_tie_examples/: totals.csv, example1_baseline_diff.csv, example2_patientaware_diff.csv,
example*_swaps.csv and summary.md.

Usage
  python run_tie_examples.py              # k = 3: all files above
  python run_tie_examples.py --k 6        # Example 2 at k = 6 only: *_k6 files and summary_k6.md (k = 3 files untouched)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo

import instances as I
import model as M

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_tie_examples"
R, SEED = 1, 900_000 + 1000 + 1
TIME_LIMIT = 3600.0


def plan_frame(d, plans, mdl):
    """Chosen plan of every patient, with its cost recomputed from the data."""
    tab = M.plan_table(d, plans, mdl)
    names = d["CITY_SHORT_M"]
    mode = d.get("MODE", {})
    tab["facility name"] = tab.facility.map(names)
    tab["outbound mode"] = tab.j1.map(lambda j: f"{j} ({mode.get(j, j)})")
    tab["return mode"] = tab.j2.map(lambda j: f"{j} ({mode.get(j, j)})")
    tab["manufacturing"] = [d["CVM"][m] for m in tab.facility]
    tab["transport"] = [d["TT1"][c, m, j1] * d["U1"][c, m, j1] + d["TT2"][m, h, j2] * d["U2"][m, h, j2]
                        for c, m, h, j1, j2 in zip(tab.site, tab.facility, tab.hospital, tab.j1, tab.j2)]
    tab["holding"] = d["HC"] * tab.W
    tab["plan cost"] = tab.manufacturing + tab.transport + tab.holding
    assert np.allclose(tab["plan cost"], tab.cost), "recomputed plan cost differs from the enumerated cost"
    return tab.set_index("p")


def totals(name, tab, eps=None):
    return {"plan": name, "manufacturing (USD)": tab.manufacturing.sum(), "transport (USD)": tab.transport.sum(),
            "holding (USD)": tab.holding.sum(), "total cost (USD)": tab["plan cost"].sum(), "E_D": tab.riskD.sum(),
            "total waiting days": int(tab.W.sum()), "eps": eps if eps is not None else np.nan}


def diff_table(P, Q, a, b):
    """Every patient whose plan (facility, modes, start day) differs between plans P (label a) and Q (label b)."""
    key = ["facility", "j1", "j2", "start"]
    changed = [p for p in P.index if tuple(P.loc[p, key]) != tuple(Q.loc[p, key])]
    cols = {"facility name": "facility", "outbound mode": "outbound", "return mode": "return", "arrival": "arrival at facility",
            "start": "start day", "W": "waiting days", "delivery": "delivery day", "plan cost": "plan cost (USD)", "riskD": "r^D"}
    out = pd.DataFrame({"patient": changed, "class": ["urgent" if P.loc[p, "cls"] == "U" else "regular" for p in changed],
                        "arrival day (collection)": [int(P.loc[p, "collection"]) for p in changed]})
    for lab, T in ((a, P), (b, Q)):
        for c, n in cols.items():
            out[f"{n}, {lab}"] = [T.loc[p, c] for p in changed]
    out["_order"] = [P.loc[p, "facility"] for p in changed]
    return out.sort_values(["_order", "arrival day (collection)", "patient"]).drop(columns="_order").reset_index(drop=True)


def swaps(P, Q, a, b, n=3):
    """Pairs at the same facility with unchanged modes whose start days are exchanged between the two plans."""
    same = [p for p in P.index if (P.loc[p, "facility"], P.loc[p, "j1"], P.loc[p, "j2"]) == (Q.loc[p, "facility"], Q.loc[p, "j1"], Q.loc[p, "j2"])
            and P.loc[p, "start"] != Q.loc[p, "start"]]
    rows = []
    for i, p in enumerate(same):
        for q in same[i + 1:]:
            if (P.loc[p, "facility"] == P.loc[q, "facility"] and P.loc[p, "start"] == Q.loc[q, "start"]
                    and P.loc[q, "start"] == Q.loc[p, "start"]):
                rows.append({"patient 1": p, "class 1": P.loc[p, "cls"], "patient 2": q, "class 2": P.loc[q, "cls"],
                             "facility": P.loc[p, "facility name"],
                             f"start days ({a})": f"{int(P.loc[p, 'start'])}, {int(P.loc[q, 'start'])}",
                             f"start days ({b})": f"{int(Q.loc[p, 'start'])}, {int(Q.loc[q, 'start'])}",
                             f"waiting days ({a})": f"{int(P.loc[p, 'W'])}, {int(P.loc[q, 'W'])}",
                             f"waiting days ({b})": f"{int(Q.loc[p, 'W'])}, {int(Q.loc[q, 'W'])}",
                             f"pair cost ({a}) (USD)": P.loc[p, "plan cost"] + P.loc[q, "plan cost"],
                             f"pair cost ({b}) (USD)": Q.loc[p, "plan cost"] + Q.loc[q, "plan cost"],
                             f"pair r^D ({a})": P.loc[p, "riskD"] + P.loc[q, "riskD"],
                             f"pair r^D ({b})": Q.loc[p, "riskD"] + Q.loc[q, "riskD"]})
    S = pd.DataFrame(rows)
    if len(S):
        S["pair cost difference (USD)"] = S[f"pair cost ({b}) (USD)"] - S[f"pair cost ({a}) (USD)"]
        S["pair r^D difference"] = S[f"pair r^D ({b})"] - S[f"pair r^D ({a})"]
        S = S.reindex(S["pair r^D difference"].abs().sort_values(ascending=False).index).head(n).reset_index(drop=True)
    return S, len(rows)


def md_table(df, floatfmt):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(floatfmt(v) for v in r) + " |")
    return "\n".join(lines)


def fmt(v):
    if isinstance(v, (float, np.floating)):
        return f"{v:,.2f}" if abs(v) >= 100 else f"{v:.4f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=3, help="PatientAware level: eps = E_D(plan B) - k (default 3)")
    k = ap.parse_args().k
    sfx = "" if k == 3 else f"_k{k}"
    OUT.mkdir(exist_ok=True)
    pat = I.generate_poisson(90, I.daily_rates(90, 1000), 0.30, SEED)
    d = I.make_data_continuous(pat, 52, (4, 4, 10))
    plans = M.enumerate_plans(d, holding=True)
    mdl = M.build_model(d, plans)
    mdl.obj_EDmax = pyo.Objective(expr=mdl.ED, sense=pyo.maximize)
    mdl.obj_EDmax.deactivate()
    opt = M.new_solver("highs", TIME_LIMIT, 0)
    log = []

    def solve(label, objective, **kw):
        s = M.solve(opt, mdl, objective, **kw)
        log.append({"solve": label, "status": s["status"], "objective": s["objective"], "MIP gap": s["mip_gap"], "solve (s)": s["solve_s"]})
        print(f"  {label:<45s} {s['status']:<10s} {s['solve_s']:7.1f} s  objective {s['objective']:,.4f}", flush=True)
        assert s["status"] == "optimal", s
        return s

    print(f"replication {R}: {len(pat)} patients, {len(plans):,} plans")
    C = solve("Example 1 step 1: min cost -> C*", "cost")["objective"]
    solve("Example 1 plan A: min E_D, cost <= C*(1+1e-6)", "ED", cost_cap=C * (1 + M.TIE_TOL))
    A = plan_frame(d, plans, mdl)
    solve("Example 1 plan B: max E_D, cost <= C*(1+1e-6)", "EDmax", cost_cap=C * (1 + M.TIE_TOL))
    B = plan_frame(d, plans, mdl)
    eps = B.riskD.sum() - k
    Ce = solve("Example 2 step 1: min cost, E_D <= eps -> C_eps", "cost", eps=eps)["objective"]
    solve("Example 2 plan C: min E_D, cost <= C_eps(1+1e-6), E_D <= eps", "ED", cost_cap=Ce * (1 + M.TIE_TOL), eps=eps)
    Cp = plan_frame(d, plans, mdl)
    solve("Example 2 plan D: max E_D, cost <= C_eps(1+1e-6), E_D <= eps", "EDmax", cost_cap=Ce * (1 + M.TIE_TOL), eps=eps)
    Dp = plan_frame(d, plans, mdl)

    T = pd.DataFrame([totals("A (Baseline, min E_D)", A), totals("B (Baseline, max E_D)", B),
                      totals(f"C (PatientAware k={k}, min E_D)", Cp, eps), totals(f"D (PatientAware k={k}, max E_D)", Dp, eps)])
    T["C_eps - C* (USD)"] = [np.nan, np.nan, Ce - C, Ce - C]
    T.to_csv(OUT / f"totals{sfx}.csv", index=False)
    pd.DataFrame(log).to_csv(OUT / f"solves{sfx}.csv", index=False)
    d1, d2 = diff_table(A, B, "A", "B"), diff_table(Cp, Dp, "C", "D")
    s1, n1 = swaps(A, B, "A", "B")
    s2, n2 = swaps(Cp, Dp, "C", "D")
    if not sfx:
        d1.to_csv(OUT / "example1_baseline_diff.csv", index=False)
        s1.to_csv(OUT / "example1_swaps.csv", index=False)
    d2.to_csv(OUT / f"example2_patientaware{sfx}_diff.csv" if sfx else OUT / "example2_patientaware_diff.csv", index=False)
    s2.to_csv(OUT / f"example2{sfx}_swaps.csv", index=False)

    def block(title, P, Q, a, b, D, S, nS, extra=""):
        tp, tq = totals(a, P), totals(b, Q)
        moved = int((D[f"facility, {a}"] != D[f"facility, {b}"]).sum()) if len(D) else 0
        modes = int(((D[f"outbound, {a}"] != D[f"outbound, {b}"]) | (D[f"return, {a}"] != D[f"return, {b}"])).sum()) if len(D) else 0
        k = ["manufacturing (USD)", "transport (USD)", "holding (USD)", "total cost (USD)"]
        tt = pd.DataFrame({"": [c.replace(" (USD)", "") for c in k] + ["E_D", "total waiting days"],
                           f"plan {a}": [tp[c] for c in k] + [tp["E_D"], tp["total waiting days"]],
                           f"plan {b}": [tq[c] for c in k] + [tq["E_D"], tq["total waiting days"]]})
        tt[f"{b} − {a}"] = tt[f"plan {b}"] - tt[f"plan {a}"]
        out = [f"## {title}", "", extra, md_table(tt, fmt), "",
               f"{len(D)} of {len(P)} patients have a different plan in {a} and {b} (full table: CSV). Of these, {moved} change "
               f"facility, {modes} change a transport mode, and the rest change only the start day.", ""]
        if len(S):
            out += [f"Pairs that simply swap start days (same facility and modes; {nS} such pairs in all, the {len(S)} with the "
                    f"largest change in r^D shown). Arrival days are unchanged, so the pair's total waiting days, and with it "
                    f"the pair's cost, are the same before and after; r^D changes because the delivery days move between an "
                    f"urgent and a regular patient or between patients with different collection days.", "",
                    md_table(S, fmt), ""]
        else:
            out += ["No pair simply swaps start days at the same facility with unchanged modes.", ""]
        return out

    md = ["# Equal-cost solutions: concrete examples", "",
          f"Base case C3 (4, 4, 10), 1,000 per year, 90-day arrivals, ND 52, 30% urgent, replication 1 "
          f"({len(pat)} patients, seed {SEED}); holding cost {d['HC']:.2f} USD per waiting day in the cost; HiGHS, all "
          f"solves optimal (`solves.csv`). Costs are recomputed from the chosen plans (manufacturing CVM, transport "
          f"TT × U on both legs, holding HC × waiting days).", ""]
    if not sfx:
        md += block("Example 1: Baseline, plan A (min E_D) vs plan B (max E_D), cost ≤ C*(1 + 1e-6)", A, B, "A", "B", d1, s1, n1,
                    f"C* = {C:,.2f} USD.\n")
    else:
        md += [f"Example 1 (Baseline, see `summary.md`) is re-solved only for its reference values: C* = {C:,.2f} USD, "
               f"E_D of plan A (min E_D) = {A.riskD.sum():.4f}, E_D of plan B (max E_D) = {B.riskD.sum():.4f}.", ""]
    md += block(f"Example 2: PatientAware k = {k}, plan C (min E_D) vs plan D (max E_D), cost ≤ C_ε(1 + 1e-6), E_D ≤ ε", Cp, Dp,
                "C", "D", d2, s2, n2, f"ε = E_D(B) − {k} = {eps:.4f}; C_ε = {Ce:,.2f} USD; C_ε − C* = {Ce - C:,.2f} USD "
                f"({100 * (Ce - C) / C:.3f}% of C*).\n")
    if not sfx:
        md += ["Files: `totals.csv`, `solves.csv`, `example1_baseline_diff.csv`, `example2_patientaware_diff.csv`, "
               "`example1_swaps.csv`, `example2_swaps.csv`."]
    else:
        md += [f"Files: `totals{sfx}.csv`, `solves{sfx}.csv`, `example2_patientaware{sfx}_diff.csv`, `example2{sfx}_swaps.csv`."]
    (OUT / f"summary{sfx}.md").write_text("\n".join(md) + "\n")
    print(T.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    print(f"example 1: {len(d1)} patients differ, {n1} swap pairs; example 2: {len(d2)} patients differ, {n2} swap pairs")


if __name__ == "__main__":
    main()
