"""Compact CAR-T scheduling model, epsilon-constraint version.

Variable X[p, k] = 1 if patient p uses plan k = (m, j1, j2, t): facility m, outbound mode j1, return mode j2,
manufacturing start day t. Precomputed for every admissible plan (t >= arrival, TRT <= ND, delivery <= NT):
    arrival = a_p + T_LS + TT1,  wait = t - arrival,  delivery = t + T_MFE + T_QC + TT2
    cost = CVM + TT1*U1 + TT2*U2 + HC*wait,  riskD / riskU = pi[g_p, delivery - a_p, D / U]
    HC is the holding cost per waiting day: the workbook value (177.22 USD) unless enumerate_plans(d, hc=...) sets another.
Constraints: one plan per patient (C9); time-indexed capacity (C10).
Objectives obj_cost (min cost), obj_ED (min E_D) and obj_EDmax (max E_D); solve() selects one by name.
Side constraints: cost <= cost cap; E_D = sum riskD*X <= epsilon.
E_U = sum riskU*X is reported, never optimised.
"""
import itertools
import math
import time

import numpy as np
import pandas as pd
import pyomo.environ as pyo

EPS_TOL = 1e-7          # numerical slack on E_D <= epsilon (the endpoints equal E_D values of existing plans)
TIE_TOL = 1e-6          # second steps: cost <= C* * (1 + TIE_TOL)


# Optional instance features (not used by run_scan90.py):
#   d["FCAP_DAY"][(m, t)]  lines of facility m on day t (line outage); otherwise d["FCAP"][m]
#   d["DELAY1"][(c, m)], d["DELAY2"][(m, h)]  extra days on the outbound / return route; they lengthen the
#   transport time only, the leg price stays U x the original days
def lines_on(d, m, t):
    return d.get("FCAP_DAY", {}).get((m, t), d["FCAP"][m])


def leg_days(d, c, m, h, j1, j2):
    """(outbound days, return days) including any route delay."""
    return (d["TT1"][c, m, j1] + d.get("DELAY1", {}).get((c, m), 0),
            d["TT2"][m, h, j2] + d.get("DELAY2", {}).get((m, h), 0))


def enumerate_plans(d, hc=None):
    """All admissible plans. hc: holding cost per waiting day (default d["HC"], the workbook's 177.22 USD)."""
    plans = {}
    hc = d["HC"] if hc is None else float(hc)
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
                    cost=d["CVM"][m] + price + hc * wait,
                    riskD=d["PI"][g, delivery - a, "D"], riskU=d["PI"][g, delivery - a, "U"])
    return plans


def build_model(d, plans):
    """The model shared by Baseline-MinRisk, the ED_cap diagnostic and PatientAware; its side constraints
    (cost cap, E_D limit) are switched on per solve."""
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
    mdl.cost = pyo.Expression(expr=sum(plans[k]["cost"] * mdl.X[k] for k in plans))
    mdl.ED = pyo.Expression(expr=sum(plans[k]["riskD"] * mdl.X[k] for k in plans))
    mdl.EU = pyo.Expression(expr=sum(plans[k]["riskU"] * mdl.X[k] for k in plans))
    # E_UR: expected patients who arrived regular and are urgent (not ineligible) at delivery, sum of pi[R, TRT, U]
    mdl.EUR = pyo.Expression(expr=sum(plans[k]["riskU"] * mdl.X[k] for k in plans if d["G"][k[0]] == "R"))
    mdl.obj_cost = pyo.Objective(expr=mdl.cost, sense=pyo.minimize)
    mdl.obj_ED = pyo.Objective(expr=mdl.ED, sense=pyo.minimize)
    mdl.obj_ED.deactivate()
    mdl.obj_EDmax = pyo.Objective(expr=mdl.ED, sense=pyo.maximize)       # worst-case tie-break
    mdl.obj_EDmax.deactivate()
    mdl.obj_EUR = pyo.Objective(expr=mdl.EUR, sense=pyo.minimize)        # lowest E_UR the capacity allows
    mdl.obj_EUR.deactivate()
    mdl.cost_cap_rhs = pyo.Param(mutable=True, initialize=0.0)
    mdl.cost_cap = pyo.Constraint(expr=mdl.cost <= mdl.cost_cap_rhs)
    mdl.cost_cap.deactivate()
    mdl.eps = pyo.Param(mutable=True, initialize=0.0)
    mdl.ED_cap = pyo.Constraint(expr=mdl.ED <= mdl.eps + EPS_TOL)
    mdl.ED_cap.deactivate()
    mdl.delta = pyo.Param(mutable=True, initialize=0.0)
    mdl.EUR_cap = pyo.Constraint(expr=mdl.EUR <= mdl.delta + EPS_TOL)     # E_UR <= delta (off unless a solve sets it)
    mdl.EUR_cap.deactivate()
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
    elif name in ("gurobi", "gurobi_tight"):
        from pyomo.contrib.appsi.solvers import Gurobi
        opt = Gurobi()
        avail = opt.available()
        if not avail:
            raise RuntimeError(f"Gurobi not usable ({avail.name}): install gurobipy and a Gurobi license")
        opt.gurobi_options = {"MIPGapAbs": 1e-9, "Seed": 0}
        if name == "gurobi_tight":                  # integrality and feasibility to 1e-9 (default 1e-5 and 1e-6)
            opt.gurobi_options.update({"IntFeasTol": 1e-9, "FeasibilityTol": 1e-9})
        if threads:
            opt.gurobi_options["Threads"] = threads
    else:
        raise ValueError(f"unknown solver {name!r}")
    opt.config.time_limit = time_limit          # None = no time limit
    opt.config.mip_gap = 0.0
    opt.config.load_solution = False
    return opt


def solve(opt, mdl, objective="cost", cost_cap=None, eps=None, eur_cap=None):
    """objective: name of an objective component obj_<name> on mdl ('cost', 'ED', 'EDmax', 'EUR');
    all other objectives are switched off. cost_cap / eps / eur_cap switch the side constraints on (None = off)."""
    from pyomo.contrib.appsi.base import TerminationCondition as TC
    for o in mdl.component_objects(pyo.Objective):
        o.deactivate()
    getattr(mdl, "obj_" + objective).activate()
    for con, par, val in ((mdl.cost_cap, mdl.cost_cap_rhs, cost_cap), (mdl.ED_cap, mdl.eps, eps),
                          (mdl.EUR_cap, mdl.delta, eur_cap)):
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


def check_plan(d, plans, tab, mdl, eps=None):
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
    return out


def plan_metrics(tab):
    u, r = tab[tab.cls == "U"], tab[tab.cls == "R"]
    # E_U = expected patients urgent (not ineligible) at delivery; E_UR its part from patients who arrived regular
    # (sum of pi[R, TRT, U]), E_UU from patients who arrived urgent (sum of pi[U, TRT, U])
    return {"cost": tab.cost.sum(), "E_D": tab.riskD.sum(), "E_U": tab.riskU.sum(),
            "E_UR": r.riskU.sum(), "E_UU": u.riskU.sum(),
            "mean wait urgent": u.W.mean() if len(u) else np.nan, "max wait urgent": u.W.max() if len(u) else np.nan,
            "mean wait regular": r.W.mean() if len(r) else np.nan, "max wait regular": r.W.max() if len(r) else np.nan,
            "non-nearest assignments": int((tab.facility != tab.nearest).sum()), "max TRT": int(tab.TRT.max())}
