"""Compact CAR-T scheduling model, epsilon-constraint version (as in CART_epsilon.py, branch epsilon-constraint).

Variable X[p, k] = 1 if patient p uses plan k = (m, j1, j2, t): facility m, outbound mode j1, return mode j2,
manufacturing start day t. Precomputed for every admissible plan (t >= arrival, TRT <= ND, delivery <= NT):
    arrival = a_p + T_LS + TT1,  wait = t - arrival,  delivery = t + T_MFE + T_QC + TT2
    cost = CVM + TT1*U1 + TT2*U2 + HC*wait,  riskD / riskU = pi[g_p, delivery - a_p, D / U]
Constraints: one plan per patient (C9); time-indexed capacity (C10); FIFO (C14-C16, Baseline-FIFO only).
Every model minimises total cost (cost only, no weights); E_D = sum riskD*X is either free, used as a tie-break,
or limited from above (E_D <= epsilon). E_U = sum riskU*X is reported, never optimised.
"""
import itertools
import math
import time

import numpy as np
import pandas as pd
import pyomo.environ as pyo

EPS_TOL = 1e-7          # numerical slack on E_D <= epsilon (the endpoints equal E_D values of existing plans)
TIE_TOL = 1e-6          # Baseline-MinRisk stage (b): cost <= C* * (1 + TIE_TOL)
N_EPS = 5               # PatientAware levels from ED_minrisk down to ED_cap


# Optional instance features (Part 3), all absent in Parts 1 and 2:
#   d["FCAP_DAY"][(m, t)]  lines of facility m on day t (line outage); otherwise d["FCAP"][m]
#   d["DELAY1"][(c, m)], d["DELAY2"][(m, h)]  extra days on the outbound / return route; they lengthen the
#   transport time only, the leg price stays U x the original days
def lines_on(d, m, t):
    return d.get("FCAP_DAY", {}).get((m, t), d["FCAP"][m])


def leg_days(d, c, m, h, j1, j2):
    """(outbound days, return days) including any route delay."""
    return (d["TT1"][c, m, j1] + d.get("DELAY1", {}).get((c, m), 0),
            d["TT2"][m, h, j2] + d.get("DELAY2", {}).get((m, h), 0))


def enumerate_plans(d):
    plans = {}
    for p in d["P"]:
        c, h, a, g = d["SITE"][p], d["HOSP"][p], d["A"][p], d["G"][p]
        for m, j1, j2 in itertools.product(d["M"], d["J"], d["J"]):
            tt1, tt2 = leg_days(d, c, m, h, j1, j2)
            price = d["TT1"][c, m, j1] * d["U1"][c, m, j1] + d["TT2"][m, h, j2] * d["U2"][m, h, j2]
            arrival = a + d["T_LS"] + tt1
            for t in range(arrival, d["NT"] + 1):
                delivery = t + d["T_MFE"] + d["T_QC"] + tt2
                if delivery - a > d["ND"] or delivery > d["NT"]:
                    break
                wait = t - arrival
                plans[p, m, j1, j2, t] = dict(
                    arrival=arrival, wait=wait, delivery=delivery, TRT=delivery - a,
                    cost=d["CVM"][m] + price + d["HC"] * wait,
                    riskD=d["PI"][g, delivery - a, "D"], riskU=d["PI"][g, delivery - a, "U"])
    return plans


def fifo_pairs(d, by_pm):
    """(m, p, q) with p before q in FIFO order, both admissible at m, and start windows that overlap
    (p's latest start at m after q's earliest). Ported from branch pilot-continuous-arrivals. Pairs left out
    satisfy S_p <= S_q for every choice, so dropping their constraints does not change the feasible set."""
    window = {key: (min(k[4] for k in ks), max(k[4] for k in ks)) for key, ks in by_pm.items()}
    for m in d["M"]:
        at_m = [p for p in d["ORDER"] if (p, m) in window]
        for i, p in enumerate(at_m):
            p_latest = window[p, m][1]
            for q in at_m[i + 1:]:
                if p_latest > window[q, m][0]:
                    yield m, p, q


def build_model(d, plans, fifo, prune_fifo=False):
    """fifo=True: Baseline-FIFO. fifo=False: the model shared by Baseline-MinRisk, the ED_cap diagnostic and
    PatientAware; its side constraints (cost cap, E_D limit) are switched on per solve.
    prune_fifo=True generates FIFO constraints only for pairs that can be violated (same model, fewer rows);
    Part 1 was run without pruning."""
    mdl = pyo.ConcreteModel()
    mdl.K = pyo.Set(initialize=list(plans), dimen=5, ordered=True)
    mdl.X = pyo.Var(mdl.K, domain=pyo.Binary)
    by_p, by_mt = {}, {}
    for k in plans:
        by_p.setdefault(k[0], []).append(k)
        by_mt.setdefault((k[1], k[4]), []).append(k)
    mdl.R1 = pyo.Constraint(d["P"], rule=lambda mdl, p: sum(mdl.X[k] for k in by_p[p]) == 1)          # C9
    def r2(mdl, m, t):                                                                                    # C10
        ks = [k for tt in range(max(1, t - d["T_MFE"] + 1), t + 1) for k in by_mt.get((m, tt), [])]
        return sum(mdl.X[k] for k in ks) <= lines_on(d, m, t) if ks else pyo.Constraint.Skip
    mdl.R2 = pyo.Constraint(d["M"], range(1, d["NT"] + 1), rule=r2)
    mdl.FIFO = pyo.ConstraintList()                                                                       # C14-C16
    if fifo:
        z = {(p, m): sum(mdl.X[k] for k in by_p[p] if k[1] == m) for p in d["P"] for m in d["M"]}
        S = {p: sum(k[4] * mdl.X[k] for k in by_p[p]) for p in d["P"]}
        if prune_fifo:
            by_pm = {}
            for k in plans:
                by_pm.setdefault((k[0], k[1]), []).append(k)
            for m, p, q in fifo_pairs(d, by_pm):
                mdl.FIFO.add(S[p] <= S[q] + d["NT"] * (2 - z[p, m] - z[q, m]))
        else:
            order = d["ORDER"]
            for m in d["M"]:
                for i, p in enumerate(order):
                    for q in order[i + 1:]:
                        mdl.FIFO.add(S[p] <= S[q] + d["NT"] * (2 - z[p, m] - z[q, m]))
    mdl.cost = pyo.Expression(expr=sum(plans[k]["cost"] * mdl.X[k] for k in plans))
    mdl.ED = pyo.Expression(expr=sum(plans[k]["riskD"] * mdl.X[k] for k in plans))
    mdl.EU = pyo.Expression(expr=sum(plans[k]["riskU"] * mdl.X[k] for k in plans))
    mdl.obj_cost = pyo.Objective(expr=mdl.cost, sense=pyo.minimize)
    mdl.obj_ED = pyo.Objective(expr=mdl.ED, sense=pyo.minimize)
    mdl.obj_ED.deactivate()
    mdl.cost_cap_rhs = pyo.Param(mutable=True, initialize=0.0)
    mdl.cost_cap = pyo.Constraint(expr=mdl.cost <= mdl.cost_cap_rhs)
    mdl.cost_cap.deactivate()
    mdl.eps = pyo.Param(mutable=True, initialize=0.0)
    mdl.ED_cap = pyo.Constraint(expr=mdl.ED <= mdl.eps + EPS_TOL)
    mdl.ED_cap.deactivate()
    return mdl


# ----------------------------------------------------------------------------------------------------------------
# Solvers (Pyomo appsi interface; one solver object per model, reused across that model's solves)
# ----------------------------------------------------------------------------------------------------------------
def new_solver(name, time_limit, threads=1):
    if name == "highs":
        from pyomo.contrib.appsi.solvers import Highs
        opt = Highs()
        opt.highs_options = {"mip_abs_gap": 1e-9, "random_seed": 0}
        if threads:
            opt.highs_options["threads"] = threads
    elif name == "gurobi":
        from pyomo.contrib.appsi.solvers import Gurobi
        opt = Gurobi()
        avail = opt.available()
        if not avail:
            raise RuntimeError(f"Gurobi not usable ({avail.name}): install gurobipy and a Gurobi license")
        opt.gurobi_options = {"MIPGapAbs": 1e-9, "Seed": 0}
        if threads:
            opt.gurobi_options["Threads"] = threads
    else:
        raise ValueError(f"unknown solver {name!r}")
    opt.config.time_limit = time_limit          # None = no time limit
    opt.config.mip_gap = 0.0
    opt.config.load_solution = False
    return opt


def solve(opt, mdl, objective="cost", cost_cap=None, eps=None):
    """objective 'cost' or 'ED'; cost_cap / eps switch the side constraints on (None = off)."""
    from pyomo.contrib.appsi.base import TerminationCondition as TC
    (mdl.obj_cost.activate, mdl.obj_cost.deactivate)[objective != "cost"]()
    (mdl.obj_ED.activate, mdl.obj_ED.deactivate)[objective != "ED"]()
    for con, par, val in ((mdl.cost_cap, mdl.cost_cap_rhs, cost_cap), (mdl.ED_cap, mdl.eps, eps)):
        if val is None:
            con.deactivate()
        else:
            par.set_value(val)
            con.activate()
    t0 = time.time()
    res = opt.solve(mdl)
    secs = time.time() - t0
    tc = res.termination_condition
    obj, bound = res.best_feasible_objective, res.best_objective_bound
    has_sol = obj is not None and tc in (TC.optimal, TC.maxTimeLimit, TC.interrupted, TC.maxIterations)
    if has_sol:
        res.solution_loader.load_vars()
    if tc == TC.optimal and has_sol:
        status = "optimal"
    elif tc in (TC.infeasible, TC.infeasibleOrUnbounded):
        status = "infeasible"
    elif tc == TC.maxTimeLimit:
        status = "time limit, feasible" if has_sol else "time limit, no solution"
    else:
        status = f"{tc.name}{', feasible' if has_sol else ''}"
    gap = (abs(obj - bound) / max(abs(obj), 1e-10)) if has_sol and bound is not None and math.isfinite(bound) else np.nan
    return dict(status=status, has_solution=has_sol, objective=obj if has_sol else np.nan,
                best_bound=bound if bound is not None else np.nan, mip_gap=gap, solve_s=secs)


# ----------------------------------------------------------------------------------------------------------------
# Solution table and checks
# ----------------------------------------------------------------------------------------------------------------
def plan_table(d, plans, mdl):
    rows = []
    for k in plans:
        v = mdl.X[k].value
        if v is not None and v > 0.5:
            p, m, j1, j2, t = k
            a = plans[k]
            rows.append(dict(p=p, cls=d["G"][p], site=d["SITE"][p], hospital=d["HOSP"][p], facility=m,
                             nearest=d["NEAREST"][d["SITE"][p]], j1=j1, j2=j2, collection=d["A"][p],
                             arrival=a["arrival"], start=t, delivery=a["delivery"], TRT=a["TRT"], W=a["wait"],
                             cost=a["cost"], riskD=a["riskD"], riskU=a["riskU"]))
    return pd.DataFrame(rows)


def check_plan(d, plans, tab, mdl, fifo, eps=None):
    out = {}
    out["one plan per patient"] = len(tab) == len(d["P"]) and set(tab.p) == set(d["P"])
    keys = [(r.p, r.facility, r.j1, r.j2, int(r.start)) for r in tab.itertuples()]
    legs = [leg_days(d, r.site, r.facility, r.hospital, r.j1, r.j2) for r in tab.itertuples()]
    tt1 = np.array([x[0] for x in legs], dtype=int)
    tt2 = np.array([x[1] for x in legs], dtype=int)
    a = tab.collection.values
    arrival = a + d["T_LS"] + tt1
    delivery = tab.start.values + d["T_MFE"] + d["T_QC"] + tt2
    out["every plan admissible"] = bool(all(k in plans for k in keys) and (tab.start.values >= arrival).all()
                                        and (delivery <= d["NT"]).all())
    out["capacity respected"] = all(
        int(((tab.facility == m) & (tab.start >= t - d["T_MFE"] + 1) & (tab.start <= t)).sum()) <= lines_on(d, m, t)
        for m in d["M"] for t in range(1, d["NT"] + 1))
    out["TRT <= ND"] = bool((delivery - a <= d["ND"]).all())
    ed = sum(d["PI"][g, int(dl - aa), "D"] for g, dl, aa in zip(tab.cls, delivery, a))
    out["E_D recomputed = solver value (1e-6)"] = abs(ed - pyo.value(mdl.ED)) <= 1e-6
    if eps is not None:
        out["E_D <= epsilon"] = ed <= eps + 1e-6
    if fifo:
        rank = {p: i for i, p in enumerate(d["ORDER"])}
        ok = True
        for m in d["M"]:
            s = tab[tab.facility == m].assign(o=lambda x: x.p.map(rank)).sort_values("o").start.values
            ok &= bool((np.diff(s) >= 0).all())
        out["FIFO holds"] = ok
    return out


def plan_metrics(tab):
    u, r = tab[tab.cls == "U"], tab[tab.cls == "R"]
    return {"cost": tab.cost.sum(), "E_D": tab.riskD.sum(), "E_U": tab.riskU.sum(),
            "mean wait urgent": u.W.mean() if len(u) else np.nan, "max wait urgent": u.W.max() if len(u) else np.nan,
            "mean wait regular": r.W.mean() if len(r) else np.nan, "max wait regular": r.W.max() if len(r) else np.nan,
            "non-nearest assignments": int((tab.facility != tab.nearest).sum()), "max TRT": int(tab.TRT.max())}


# ----------------------------------------------------------------------------------------------------------------
# All models of one instance, ED_cap first (Parts 2 and 3)
# ----------------------------------------------------------------------------------------------------------------
pa_label = lambda eps: f"PatientAware (eps={eps:.3f})"


def solve_models(d, plans, solver, time_limit, threads, with_fifo=False, prune_fifo=True, log=None):
    """ED_cap (diagnostic) first; if it has no solution the instance is set aside. Otherwise Baseline-MinRisk
    (two solves) and PatientAware at N_EPS values of eps from ED_minrisk down to ED_cap. Baseline-FIFO is built and
    solved only with with_fifo=True (off by default in Parts 2 and 3; Part 1 uses run_doe.py, which always has it).
    Returns dict(rows, checks, plans, set_aside, reason). Row and check fields match Part 1 (run_doe.py)."""
    log = log or (lambda *a: None)
    rows, checks, plan_frames = [], [], []

    def chk(model, check, ok, note=""):
        checks.append(dict(model=model, check=check, result=ok if isinstance(ok, str) else ("PASS" if ok else "FAIL"),
                           note=note))

    def record(model, s, mdl, fifo=False, eps=None, eps_step=np.nan, extra=None):
        row = dict(model=model, eps=eps if eps is not None else np.nan, eps_step=eps_step, status=s["status"],
                   objective=s["objective"], best_bound=s["best_bound"], mip_gap=s["mip_gap"], solve_s=s["solve_s"],
                   n_fifo_constraints=len(mdl.FIFO), **(extra or {}))
        chk(model, "solve optimal or logged", True if s["status"] == "optimal"
            else f"LOGGED ({s['status']}, gap {s['mip_gap']:.2e})" if s["has_solution"] else f"LOGGED ({s['status']})")
        if s["has_solution"]:
            tab = plan_table(d, plans, mdl)
            row.update(plan_metrics(tab))
            for c, ok in check_plan(d, plans, tab, mdl, fifo=fifo, eps=eps).items():
                chk(model, c, ok)
            plan_frames.append(tab.assign(model=model))
        rows.append(row)
        log(f"    {model:<28s} {s['status']:<22s} {s['solve_s']:8.1f}s" + (f"  E_D {row['E_D']:.4f}  cost {row['cost']:,.0f}"
                                                                         if s["has_solution"] else ""))
        return row

    def done(set_aside, reason=""):
        for row in rows:
            row["ED_minrisk"], row["ED_cap"] = ED["minrisk"], ED["cap"]
        return dict(rows=rows, checks=checks, plans=pd.concat(plan_frames, ignore_index=True) if plan_frames else pd.DataFrame(),
                    set_aside=set_aside, reason=reason)

    ED = {"minrisk": np.nan, "cap": np.nan}
    if len(d["P"]) == 0:
        return done(True, "no patients")
    if len({k[0] for k in plans}) < len(d["P"]):
        return done(True, "a patient has no admissible plan within ND")
    mdl = build_model(d, plans, fifo=False)
    opt = new_solver(solver, time_limit, threads)
    r_cap = record("ED_cap (diagnostic)", solve(opt, mdl, "ED"), mdl)
    if "E_D" not in r_cap:
        return done(True, f"ED_cap: {r_cap['status']}")
    ED["cap"] = r_cap["E_D"]

    r_fifo = {}
    if with_fifo:
        mf = build_model(d, plans, fifo=True, prune_fifo=prune_fifo)
        log(f"    Baseline-FIFO: {len(mf.FIFO):,} FIFO constraints")
        r_fifo = record("Baseline-FIFO", solve(new_solver(solver, time_limit, threads), mf), mf, fifo=True)
        del mf

    sa = solve(opt, mdl, "cost")
    if sa["has_solution"]:
        C_star = sa["objective"]
        sb = solve(opt, mdl, "ED", cost_cap=C_star * (1 + TIE_TOL))
        s_min = dict(sb, solve_s=sa["solve_s"] + sb["solve_s"],
                     status=sb["status"] if sa["status"] == "optimal" else f"stage a {sa['status']}; stage b {sb['status']}")
    else:
        C_star, s_min = np.nan, sa
    r_min = record("Baseline-MinRisk", s_min, mdl, extra={"C* (stage a)": C_star, "stage a gap": sa["mip_gap"]})
    ED["minrisk"] = r_min.get("E_D", np.nan)

    pa_rows = []
    if np.isfinite(ED["minrisk"]):
        for step in range(1, N_EPS + 1):
            eps = ED["minrisk"] - (step - 1) / (N_EPS - 1) * (ED["minrisk"] - ED["cap"])
            pa_rows.append(record(pa_label(eps), solve(opt, mdl, "cost", eps=eps), mdl, eps=eps, eps_step=step))
    for row in pa_rows:
        if "cost" in row and "cost" in r_min:
            extra, red = row["cost"] - r_min["cost"], r_min["E_D"] - row["E_D"]
            row.update({"extra cost vs MinRisk (USD)": extra, "extra cost vs MinRisk (%)": 100 * extra / r_min["cost"],
                        "E_D reduction vs MinRisk": red,
                        "E_D reduction vs MinRisk (%)": 100 * red / r_min["E_D"] if r_min["E_D"] > 0 else np.nan,
                        "cost per protected patient (USD)": extra / red if red > 1e-9 else np.nan})
    if "cost" in r_fifo and "cost" in r_min:
        chk("Baseline-MinRisk", "Baseline-MinRisk cost <= Baseline-FIFO cost", r_min["cost"] <= r_fifo["cost"] + 1e-6,
            f"{r_min['cost']:,.2f} vs {r_fifo['cost']:,.2f}")
    if pa_rows and "cost" in pa_rows[0] and "cost" in r_min:
        chk(pa_rows[0]["model"], "PatientAware at eps=ED_minrisk has the cost of Baseline-MinRisk (limit inactive)",
            abs(pa_rows[0]["cost"] - r_min["cost"]) <= 1e-6 * max(1.0, r_min["cost"]),
            f"{pa_rows[0]['cost']:,.2f} vs {r_min['cost']:,.2f}")
    solved = [r_ for r_ in pa_rows if "cost" in r_]
    if len(solved) >= 2:
        chk("PatientAware", "along the eps levels E_D falls (does not rise)",
            all(b["E_D"] <= a["E_D"] + 1e-6 for a, b in zip(solved, solved[1:])), " > ".join(f"{x['E_D']:.4f}" for x in solved))
        chk("PatientAware", "along the eps levels cost rises (does not fall)",
            all(b["cost"] >= a["cost"] - 1e-6 * max(1.0, a["cost"]) for a, b in zip(solved, solved[1:])),
            " < ".join(f"{x['cost']:,.0f}" for x in solved))
    return done(False)
