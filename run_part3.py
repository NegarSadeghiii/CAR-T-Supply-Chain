"""Part 3: scenarios around the base case (epsilon-constraint model, same models as Parts 1 and 2).

Base case: ND 41, layout C3 (Philadelphia 4, Houston 4, Los Angeles 10 lines), 30% urgent, demand 1,000 patients/
year, Poisson arrivals on collection days 1..10. Ten replications; replication r uses the same patient seed in every
scenario. Each scenario changes one thing:

  Steady arrivals   the same yearly demand (same daily rate) over 90 days instead of 10
  Transport delay   every directed route (site -> facility and facility -> hospital) gets +0, +1 or +2 days, drawn
                    uniformly per replication; the extra days lengthen the transport time, not its price
                    (set DELAY_ADDS_COST = True to charge U per extra day as well)
  Line outage       Philadelphia has half its lines (2 of 4) on days 11..20
  30-day arrivals, no surge
                    reference for the surge: arrival period SURGE_ARRIVAL_DAYS = 30 days at the base rate every day
  Demand surge      the same 30-day arrival period, with the rate x2.5 on days 11..20 (base rate on days 1..10 and
                    21..30). Its effect is measured against "30-day arrivals, no surge", so that only the surge changes;
                    every other scenario is measured against the base case.

Per instance: ED_cap first (set aside if infeasible), then Baseline-MinRisk and PatientAware at 5 eps values from
ED_minrisk down to ED_cap. Baseline-FIFO is left out; --with-fifo adds it back.

Usage
  python run_part3.py --count-only        # sizes only
  python run_part3.py --workers 4         # all scenarios x 10 replications (caching and resume)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import instances as I
import model as M
from run_part2 import load_cached, print_checks, run_jobs, solve_and_cache

ROOT = Path(__file__).resolve().parent
BASE = dict(ND=41, lines=(4, 4, 10), urgent_share=0.30, demand=1000, arrival_days=10)
REPS = list(range(1, 11))
PATIENT_SEED0 = 300_000          # replication r: patients seed PATIENT_SEED0 + r (all scenarios)
DELAY_SEED0 = 310_000            # replication r: route delays seed DELAY_SEED0 + r
DELAY_RANGE = (0, 2)
DELAY_ADDS_COST = False
OUTAGE = dict(facility="m1", first_day=11, last_day=20, share_lost=0.5)
SURGE = dict(factor=2.5, first_day=11, last_day=20)
SURGE_ARRIVAL_DAYS = 30
STEADY_ARRIVAL_DAYS = 90
TIME_LIMIT = 3600.0
SCENARIOS = ["Base case", "Steady arrivals", "Transport delay", "Line outage", "30-day arrivals, no surge", "Demand surge"]
REFERENCE = {"Demand surge": "30-day arrivals, no surge"}       # every other scenario: "Base case"
reference_of = lambda s: REFERENCE.get(s, "Base case")


def build(scenario, r):
    D = BASE["arrival_days"]
    rate = I.daily_rates(D, BASE["demand"])
    fcap_day, delay1, delay2 = None, None, None
    if scenario == "Steady arrivals":
        D = STEADY_ARRIVAL_DAYS
        rate = I.daily_rates(D, BASE["demand"])
    elif scenario == "30-day arrivals, no surge":
        D = SURGE_ARRIVAL_DAYS
        rate = I.daily_rates(D, BASE["demand"])
    elif scenario == "Demand surge":
        D = SURGE_ARRIVAL_DAYS
        rate = I.daily_rates(D, BASE["demand"], SURGE["factor"], SURGE["first_day"], SURGE["last_day"])
    pat = I.generate_poisson(D, rate, BASE["urgent_share"], PATIENT_SEED0 + r)
    base = I.load_base()
    if scenario == "Transport delay":
        rng = np.random.default_rng(DELAY_SEED0 + r)
        lo, hi = DELAY_RANGE
        delay1 = {(c, m): int(rng.integers(lo, hi + 1)) for c in base["C"] for m in base["M"]}
        delay2 = {(m, base["PAIRED_H"][c]): int(rng.integers(lo, hi + 1)) for m in base["M"] for c in base["C"]}
    elif scenario == "Line outage":
        m = OUTAGE["facility"]
        full = BASE["lines"][base["M"].index(m)]
        fcap_day = {(m, t): int(full * (1 - OUTAGE["share_lost"])) for t in range(OUTAGE["first_day"], OUTAGE["last_day"] + 1)}
    d = I.make_data_continuous(pat, BASE["ND"], BASE["lines"], fcap_day=fcap_day, delay1=delay1, delay2=delay2)
    return pat, d, D


def part3_job(job):
    scenario, r, out_dir, solver, time_limit, threads, with_fifo = job
    pat, d, D = build(scenario, r)
    plans = M.enumerate_plans(d)
    if scenario == "Transport delay" and DELAY_ADDS_COST:      # price the extra days at U per day as well
        for k, v in plans.items():
            p, m, j1, j2, t = k
            c, h = d["SITE"][p], d["HOSP"][p]
            v["cost"] += d["DELAY1"].get((c, m), 0) * d["U1"][c, m, j1] + d["DELAY2"].get((m, h), 0) * d["U2"][m, h, j2]
    name = job_name(scenario, r)
    info = {"instance": name, "scenario": scenario, "rep": r, "ND": BASE["ND"], "urgent_share": BASE["urgent_share"],
            "demand": BASE["demand"], "arrival_days": D, "N": len(pat), "n_urgent": int((pat["class"] == "U").sum()),
            "NT": d["NT"], "n_plans": len(plans), **I.facility_loads(pat, BASE["lines"], D)}
    solve_and_cache(info, d, plans, Path(out_dir) / "_cache" / f"{name}.pkl", solver, time_limit, threads,
                    with_fifo=with_fifo)


job_name = lambda scenario, r: f"{scenario.replace(',', '').replace(' ', '_')}_r{r:02d}"

COLS = ["instance", "scenario", "rep", "arrival_days", "N", "n_urgent", "load overall", "load m1 Philadelphia",
        "load m2 Houston", "load m3 Los Angeles", "load busiest facility", "model", "eps", "eps_step", "ED_minrisk", "ED_cap",
        "status", "objective", "best_bound", "mip_gap", "cost", "E_D", "E_U", "extra cost vs MinRisk (USD)",
        "extra cost vs MinRisk (%)", "E_D reduction vs MinRisk", "E_D reduction vs MinRisk (%)",
        "cost per protected patient (USD)", "mean wait urgent", "max wait urgent", "mean wait regular", "max wait regular",
        "non-nearest assignments", "max TRT", "solve_s", "C* (stage a)", "stage a gap", "n_plans", "n_fifo_constraints", "NT"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solver", choices=["highs", "gurobi"], default="highs")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT)
    ap.add_argument("--with-fifo", action="store_true", help="also build and solve Baseline-FIFO (off by default)")
    ap.add_argument("--scenarios", nargs="+", choices=SCENARIOS, help="only these scenarios (default: all)")
    ap.add_argument("--reps", type=int, nargs="+", help="only these replications (default 1..10)")
    ap.add_argument("--stop-after-min", type=float, help="stop the run if one instance takes longer")
    ap.add_argument("--max-mem-gb", type=float)
    ap.add_argument("--count-only", action="store_true")
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results_part3"))
    args = ap.parse_args()
    out_dir = Path(args.out)
    (out_dir / "_cache").mkdir(parents=True, exist_ok=True)
    scen, reps = args.scenarios or SCENARIOS, args.reps or REPS
    pairs = [(s, r) for s in scen for r in reps]
    names = [job_name(s, r) for s, r in pairs]
    cache_of = lambda n: out_dir / "_cache" / f"{n}.pkl"

    if args.count_only:
        rows = []
        for s, r in pairs:
            pat, d, D = build(s, r)
            plans = M.enumerate_plans(d)
            by_pm = {}
            for k in plans:
                by_pm.setdefault((k[0], k[1]), []).append(k)
            rows.append({"scenario": s, "rep": r, "arrival_days": D, "N": len(pat), "n_plans": len(plans),
                         "FIFO constraints (pruned)": sum(1 for _ in M.fifo_pairs(d, by_pm))})
        T = pd.DataFrame(rows)
        print(T.groupby("scenario")[["N", "n_plans", "FIFO constraints (pruned)"]].agg(["min", "max"]).to_string())
        return
    if not args.tables_only:
        threads = args.threads if args.threads is not None else (0 if args.workers == 1 else 1)
        jobs = [(s, r, str(out_dir), args.solver, args.time_limit, threads, args.with_fifo) for s, r in pairs]
        print(f"Part 3: {len(jobs)} instances, solver {args.solver}, {args.workers} worker(s), time limit "
              f"{args.time_limit:.0f}s -> {out_dir}", flush=True)
        _, stopped = run_jobs(part3_job, jobs, names, cache_of, args.workers,
                              args.stop_after_min * 60 if args.stop_after_min else None, args.max_mem_gb)
        if stopped:
            print(f"Run stopped at {stopped}")
    results = load_cached(names, cache_of)
    if not results:
        print("no finished instances")
        return
    ALL = pd.DataFrame([r for res in results for r in res["rows"]]).reindex(columns=COLS)
    ALL.to_csv(out_dir / "all_runs.csv", index=False)
    CHK = pd.DataFrame([c for res in results for c in res["checks"]], columns=["instance", "model", "check", "result", "note"])
    CHK.to_csv(out_dir / "checks.csv", index=False)
    INST = pd.DataFrame([res["info"] for res in results])
    INST.to_csv(out_dir / "instances.csv", index=False)
    # per scenario x replication, then mean and standard error over replications
    by = ALL.set_index(["scenario", "rep"])
    mr = by[by.model == "Baseline-MinRisk"]
    mid, strict = by[by.eps_step == 3], by[by.eps_step == M.N_EPS]
    S = pd.DataFrame({"N": mr.N, "E_D Baseline-MinRisk": mr.E_D, "ED_cap": mr.ED_cap,
                      "E_D reduction vs MinRisk, 50% level": mid["E_D reduction vs MinRisk"],
                      "E_D reduction vs MinRisk, strictest eps": strict["E_D reduction vs MinRisk"],
                      "E_D reduction vs MinRisk (%), 50% level": mid["E_D reduction vs MinRisk (%)"],
                      "E_D reduction vs MinRisk (%), strictest eps": strict["E_D reduction vs MinRisk (%)"],
                      "extra cost vs MinRisk (%), 50% level": mid["extra cost vs MinRisk (%)"],
                      "extra cost vs MinRisk (%), strictest eps": strict["extra cost vs MinRisk (%)"]})
    if (ALL.model == "Baseline-FIFO").any():
        S["E_D Baseline-FIFO"] = by[by.model == "Baseline-FIFO"].E_D
    S.to_csv(out_dir / "scenario_replications.csv")
    g = S.groupby(level="scenario")
    order = [s for s in SCENARIOS if s in S.index.get_level_values(0)]
    summ = pd.concat({"mean": g.mean(), "SE": g.sem()}, axis=1).reindex(order)
    summ.columns = [f"{c} ({s})" for s, c in summ.columns]
    summ.to_csv(out_dir / "scenario_summary.csv")
    # effect of each scenario against its reference (the surge against the 30-day arrivals without surge)
    means = g.mean()
    eff = []
    for s in order:
        ref = reference_of(s)
        if s == ref or ref not in means.index:
            continue
        row = {"scenario": s, "reference": ref}
        for c in means.columns:
            row[f"{c}: scenario"] = means.loc[s, c]
            row[f"{c}: reference"] = means.loc[ref, c]
            row[f"{c}: difference"] = means.loc[s, c] - means.loc[ref, c]
        eff.append(row)
    EFF = pd.DataFrame(eff)
    EFF.to_csv(out_dir / "scenario_effects.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(f"\n{len(results)} of {len(pairs)} instances -> {out_dir}")
    print(means.reindex(order).T.to_string(float_format=lambda x: f"{x:,.3f}"))
    if len(EFF):
        print("\nEFFECT AGAINST THE REFERENCE (scenario mean - reference mean; scenario_effects.csv)")
        cols = [c for c in EFF.columns if c.endswith(": difference")]
        print(EFF.set_index(["scenario", "reference"])[cols].rename(columns=lambda c: c.replace(": difference", ""))
              .T.to_string(float_format=lambda x: f"{x:+,.3f}"))
    print("\nCHECKS (checks.csv)")
    print_checks(CHK)


if __name__ == "__main__":
    main()
