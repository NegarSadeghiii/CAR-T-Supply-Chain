"""No-holding-cost runs with 90-day arrivals (holding cost removed from every plan cost: manufacturing + transport).

Common: Poisson arrivals on collection days 1..90 at 1,000 / 365 per day, none after day 90; ND 52; urgent share 30%
(first 30% of a random permutation); the transition probabilities of the workbook. Horizon = last collection day +
ND + 2. Replications 1-3, seed 900,000 + 1,000 + replication (the same patients for every layout).
W_p = manufacturing start day - arrival day at the facility.

--no-holding  (results_scan90/no_holding/)
  Layouts C3 (4, 4, 10) and (4, 2, 10). ED_cap (min E_D, capacity only); Baseline-Earliest (a) min cost -> C*,
  (b) min sum_p W_p s.t. cost <= C*(1 + 1e-6) -> ED_earliest; PatientAware min cost s.t. E_D <= eps at
  eps = ED_earliest - f (ED_earliest - ED_cap), f = 0, 25, 50, 75, 100%.

--tradeoffs   (results_scan90/tradeoffs/)
  Layout C3. ED_cap and Baseline-Earliest as above; PatientAware at eps = ED_earliest - k, k = 0, 1, 2, ... while
  eps >= ED_cap, in two steps: (1) min cost s.t. E_D <= eps -> C_eps; (2) min sum_p W_p s.t. cost <= C_eps(1 + 1e-6)
  and E_D <= eps. Turnaround = delivery day - collection day (the patient's arrival day; = TRT), mean and SD across
  patients. One figure (results_scan90/tradeoffs/figures/fig_tradeoffs_1000): x = k (patients saved vs
  Baseline-Earliest), (a) extra cost, (b) mean turnaround of urgent and of regular patients; mean +/- SE across
  replications, using only the k values present in every replication.

Usage
  python run_scan90.py --no-holding --workers 3
  python run_scan90.py --tradeoffs --workers 4
  python run_scan90.py --tradeoffs --tables-only      # tables and figures from the cache
"""
import argparse
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo

import instances as I
import model as M

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results_scan90"
ARRIVAL_DAYS = 90
ND = 52
URGENT_SHARE = 0.30
LAYOUTS = {"C3": (4, 4, 10), "4-2-10": (4, 2, 10)}
DEMAND = 1000
REPS = [1, 2, 3]
SEED0 = 900_000
TIME_LIMIT = 3600.0
KEYS = [(layout, DEMAND, r) for layout in LAYOUTS for r in REPS]     # --no-holding
name_of = lambda k: f"{k[0]}_D{k[1]}_r{k[2]:02d}"
LEVELS = [0, 25, 50, 75, 100]            # --no-holding PatientAware: % of ED_earliest - ED_cap removed


# ----------------------------------------------------------------------------------------------------------------
# Job runner: one process per job, results cached as pickles (rerun to resume)
# ----------------------------------------------------------------------------------------------------------------
def peak_memory_gb():
    """Peak resident memory of this process so far (ru_maxrss: kB on Linux, bytes on macOS)."""
    import resource
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / 1024 ** 3 if sys.platform == "darwin" else v / 1024 ** 2


def _child(fn, job, max_mem_gb):
    if max_mem_gb:
        try:
            import resource
            lim = int(max_mem_gb * 1024 ** 3)
            resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
        except Exception:
            pass                                             # not enforced on every system (e.g. macOS)
    fn(job)


def _rss_peak_gb(pid):
    """Peak resident memory of a running process from /proc (Linux); None where not available."""
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024 ** 2
    except OSError:
        return None


def run_jobs(fn, jobs, names, cache_of, workers=1, max_mem_gb=None):
    """Run each job in its own process, up to `workers` at a time; jobs whose cache file exists are skipped."""
    ctx = mp.get_context("spawn")
    pending = [(n, j) for n, j in zip(names, jobs) if not cache_of(n).exists()]
    done = [n for n in names if cache_of(n).exists()]
    if done:
        print(f"{len(done)} job(s) already cached")
    running, t_run, peak = {}, time.time(), {}
    while pending or running:
        while pending and len(running) < workers:
            n, j = pending.pop(0)
            p = ctx.Process(target=_child, args=(fn, j, max_mem_gb), daemon=False)
            p.start()
            running[n] = (p, time.time())
        time.sleep(0.5)
        for n, (p, t0) in list(running.items()):
            g = _rss_peak_gb(p.pid)
            if g is not None:
                peak[n] = max(peak.get(n, 0.0), g)
            if not p.is_alive():
                p.join()
                del running[n]
                ok = cache_of(n).exists()
                done.append(n)
                print(f"[{len(done):>3}/{len(names)}] {n}: {'done' if ok else f'FAILED (exit code {p.exitcode})'} in "
                      f"{time.time() - t0:,.1f}s" + (f", peak memory {peak[n]:.2f} GB" if n in peak else "")
                      + f"  (elapsed {time.time() - t_run:,.0f}s)", flush=True)
    return done


# ----------------------------------------------------------------------------------------------------------------
# --no-holding: ED_cap, Baseline-Earliest, PatientAware at 5 levels from ED_earliest to ED_cap
# ----------------------------------------------------------------------------------------------------------------
def noholding_job(job):
    key, out_dir, solver, time_limit, threads = job
    layout, demand, r = key
    t0 = time.time()
    lines = LAYOUTS[layout]
    seed = SEED0 + demand + r
    pat = I.generate_poisson(ARRIVAL_DAYS, I.daily_rates(ARRIVAL_DAYS, demand), URGENT_SHARE, seed)
    d = I.make_data_continuous(pat, ND, lines)
    plans = M.enumerate_plans(d, holding=False)
    N = len(pat)
    row = {"instance": name_of(key), "layout": layout, "lines": str(lines), "demand": demand, "rep": r, "seed": seed,
           "N": N, "n_urgent": int((pat["class"] == "U").sum()), "NT": d["NT"], "n_plans": len(plans),
           "holding cost in objective": False}
    levels, checks = [], []

    def chk(model, name, ok, note=""):
        checks.append(dict(instance=name_of(key), model=model, check=name,
                           result=ok if isinstance(ok, str) else ("PASS" if ok else "FAIL"), note=note))

    def evaluate(label, s, mdl, eps=None):
        chk(label, "solve optimal or logged", True if s["status"] == "optimal"
            else f"LOGGED ({s['status']}, gap {s['mip_gap']:.2e})" if s["has_solution"] else f"LOGGED ({s['status']})")
        if not s["has_solution"]:
            return None
        tab = M.plan_table(d, plans, mdl)
        for c, ok in M.check_plan(d, plans, tab, mdl, eps=eps).items():
            chk(label, c, ok)
        chk(label, "plan cost = manufacturing + transport (no holding cost)",
            abs(tab.cost.sum() - sum(d["CVM"][m] + d["TT1"][c, m, j1] * d["U1"][c, m, j1] + d["TT2"][m, h, j2] * d["U2"][m, h, j2]
                                     for c, m, h, j1, j2 in zip(tab.site, tab.facility, tab.hospital, tab.j1, tab.j2)))
            <= 1e-6 * max(1.0, tab.cost.sum()))
        return dict(M.plan_metrics(tab), **{"total waiting days": int(tab.W.sum())})

    def stats(label, s):
        row.update({f"{label} status": s["status"], f"{label} solve (s)": s["solve_s"], f"{label} MIP gap": s["mip_gap"]})

    if len({k[0] for k in plans}) < N:
        row.update(status="infeasible", note="a patient has no admissible plan within ND")
    else:
        mdl = M.build_model(d, plans)
        mdl.obj_wait = pyo.Objective(expr=sum(plans[k]["wait"] * mdl.X[k] for k in plans), sense=pyo.minimize)
        mdl.obj_wait.deactivate()
        opt = M.new_solver(solver, time_limit, threads)
        s = M.solve(opt, mdl, "ED")
        stats("ED_cap", s)
        m_cap = evaluate("ED_cap", s, mdl)
        sa = M.solve(opt, mdl, "cost") if m_cap is not None else None
        m_e = None
        if m_cap is not None:
            row["ED_cap"] = m_cap["E_D"]
            stats("Earliest stage a (min cost)", sa)
            chk("Baseline-Earliest stage a", "solve optimal or logged", True if sa["status"] == "optimal"
                else f"LOGGED ({sa['status']})")
        if sa is not None and sa["has_solution"]:
            C_star = sa["objective"]
            cap = C_star * (1 + M.TIE_TOL)
            row["C*"] = C_star
            sb = M.solve(opt, mdl, "wait", cost_cap=cap)
            stats("Earliest stage b (min waiting)", sb)
            m_e = evaluate("Baseline-Earliest", sb, mdl)
        if m_e is not None:
            row.update({"ED_earliest": m_e["E_D"], "cost, Baseline-Earliest": m_e["cost"],
                        "total waiting days, Baseline-Earliest": m_e["total waiting days"],
                        "mean wait urgent, Baseline-Earliest": m_e["mean wait urgent"],
                        "mean wait regular, Baseline-Earliest": m_e["mean wait regular"]})
            chk("Baseline-Earliest", "stage (b) keeps the minimum cost (within 1e-6 relative)", m_e["cost"] <= cap + 1e-6,
                f"{m_e['cost']:,.2f} vs C* {C_star:,.2f}")
            chk("Baseline-Earliest", "ED_cap <= ED_earliest", row["ED_cap"] <= m_e["E_D"] + 1e-6)
            gap = m_e["E_D"] - row["ED_cap"]
            for i, f in enumerate(LEVELS, 1):
                eps = m_e["E_D"] - f / 100 * gap
                label = f"PatientAware {f}%"
                s = M.solve(opt, mdl, "cost", eps=eps)
                m = evaluate(label, s, mdl, eps=eps)
                lv = {"instance": name_of(key), "layout": layout, "rep": r, "level (% of gap)": f, "eps_step": i, "eps": eps,
                      "status": s["status"], "solve (s)": s["solve_s"], "MIP gap": s["mip_gap"]}
                if m is not None:
                    inc = m["cost"] - m_e["cost"]
                    lv.update({"E_D": m["E_D"], "cost": m["cost"], "cost increase vs Baseline-Earliest": inc,
                               "cost increase vs Baseline-Earliest (%)": 100 * inc / m_e["cost"],
                               "mean wait urgent": m["mean wait urgent"], "mean wait regular": m["mean wait regular"],
                               "total waiting days": m["total waiting days"]})
                levels.append(lv)
            ok_lv = [x for x in levels if "cost" in x]
            if ok_lv and ok_lv[0]["level (% of gap)"] == 0:
                chk("PatientAware 0%", "cost at eps = ED_earliest equals C* (limit inactive)",
                    abs(ok_lv[0]["cost"] - C_star) <= 1e-6 * max(1.0, C_star), f"{ok_lv[0]['cost']:,.2f} vs {C_star:,.2f}")
            if len(ok_lv) >= 2:
                chk("PatientAware", "along the eps levels E_D falls (does not rise)",
                    all(b["E_D"] <= a["E_D"] + 1e-6 for a, b in zip(ok_lv, ok_lv[1:])))
                chk("PatientAware", "along the eps levels cost rises (does not fall)",
                    all(b["cost"] >= a["cost"] - 1e-6 * max(1.0, a["cost"]) for a, b in zip(ok_lv, ok_lv[1:])))
        statuses = [v for k, v in row.items() if k.endswith(" status")] + [x["status"] for x in levels]
        row["status"] = ("infeasible" if m_cap is None and row.get("ED_cap status") == "infeasible"
                         else "optimal" if statuses and all(v == "optimal" for v in statuses) and len(levels) == len(LEVELS)
                         else "not optimal (see the solve statuses)")
    e, c_ = row.get("ED_earliest", np.nan), row.get("ED_cap", np.nan)
    row.update({"gap (patients)": e - c_, "gap (% of ED_earliest)": 100 * (e - c_) / e if np.isfinite(e) and e > 0 else np.nan,
                "seconds": time.time() - t0, "peak_memory_GB": peak_memory_gb()})
    cache = Path(out_dir) / "_cache" / f"{name_of(key)}.pkl"
    with open(cache.with_suffix(".tmp"), "wb") as fh:
        pickle.dump(dict(row=row, levels=levels, checks=checks), fh)
    cache.with_suffix(".tmp").replace(cache)


def noholding_tables(out_dir):
    rows, levels, checks = [], [], []
    for k in KEYS:
        c = out_dir / "_cache" / f"{name_of(k)}.pkl"
        if c.exists():
            with open(c, "rb") as fh:
                res = pickle.load(fh)
            rows.append(res["row"])
            levels += res["levels"]
            checks += res["checks"]
    S = pd.DataFrame(rows)
    if S.empty:
        print("no finished instances")
        return
    solves = ["ED_cap", "Earliest stage a (min cost)", "Earliest stage b (min waiting)"]
    cols = (["instance", "layout", "lines", "demand", "rep", "seed", "N", "n_urgent", "status", "ED_cap", "ED_earliest",
             "gap (patients)", "gap (% of ED_earliest)", "C*", "cost, Baseline-Earliest", "total waiting days, Baseline-Earliest",
             "mean wait urgent, Baseline-Earliest", "mean wait regular, Baseline-Earliest"]
            + [f"{s} {x}" for s in solves for x in ("status", "solve (s)", "MIP gap")])
    S = S.reindex(columns=cols + [c for c in S.columns if c not in cols])
    S.to_csv(out_dir / "replications.csv", index=False)
    L = pd.DataFrame(levels)
    L.to_csv(out_dir / "patientaware.csv", index=False)
    CHK = pd.DataFrame(checks, columns=["instance", "model", "check", "result", "note"])
    CHK.to_csv(out_dir / "checks.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print(f"\n{len(S)} of {len(KEYS)} instances -> {out_dir}; status {S.status.value_counts().to_dict()}")
    print(S.set_index("instance")[cols[6:]].T.to_string(float_format=lambda x: f"{x:,.4g}"))
    if len(L):
        print(L.drop(columns=["layout", "rep"]).to_string(index=False, float_format=lambda x: f"{x:,.4g}"))
    res_type = CHK.result.where(~CHK.result.str.startswith("LOGGED"), "LOGGED")
    print(f"\nchecks: {int((res_type == 'PASS').sum())} PASS, {int((res_type == 'FAIL').sum())} FAIL, "
          f"{int((res_type == 'LOGGED').sum())} LOGGED")
    bad = CHK[CHK.result != "PASS"]
    if len(bad):
        print(bad.to_string(index=False))
    print(f"run time: sum over instances {S.seconds.sum():,.0f} s; slowest {S.seconds.max():,.0f} s; "
          f"peak memory {S.peak_memory_GB.max():.2f} GB")


# ----------------------------------------------------------------------------------------------------------------
# --tradeoffs: Baseline-Earliest and two-step PatientAware at eps = ED_earliest - k on C3
# ----------------------------------------------------------------------------------------------------------------
def tradeoff_instance(r, lines):
    seed = SEED0 + DEMAND + r
    pat = I.generate_poisson(ARRIVAL_DAYS, I.daily_rates(ARRIVAL_DAYS, DEMAND), URGENT_SHARE, seed)
    d = I.make_data_continuous(pat, ND, lines)
    plans = M.enumerate_plans(d, holding=False)
    return seed, pat, d, plans


def tradeoff_model(d, plans):
    mdl = M.build_model(d, plans)
    mdl.obj_wait = pyo.Objective(expr=sum(plans[k]["wait"] * mdl.X[k] for k in plans), sense=pyo.minimize)
    mdl.obj_wait.deactivate()
    return mdl


def turnaround(tab):
    """Turnaround = delivery day - collection day (TRT); also delivery day - arrival day at the facility."""
    out = {}
    fac = tab.delivery - tab.arrival
    for grp, m in (("all", slice(None)), ("urgent", tab.cls == "U"), ("regular", tab.cls == "R")):
        out[f"turnaround mean ({grp})"] = tab.TRT[m].mean()
        out[f"turnaround SD ({grp})"] = tab.TRT[m].std(ddof=1)
        out[f"delivery - facility arrival mean ({grp})"] = fac[m].mean()
        out[f"delivery - facility arrival SD ({grp})"] = fac[m].std(ddof=1)
    out["total waiting days"] = int(tab.W.sum())
    return out


def _chk_factory(checks, inst):
    def chk(model, name, ok, note=""):
        checks.append(dict(instance=inst, model=model, check=name,
                           result=ok if isinstance(ok, str) else ("PASS" if ok else "FAIL"), note=note))
    return chk


def _evaluate(d, plans, mdl, chk, label, s, eps=None):
    chk(label, "solve optimal or logged", True if s["status"] == "optimal"
        else f"LOGGED ({s['status']}, gap {s['mip_gap']:.2e})" if s["has_solution"] else f"LOGGED ({s['status']})")
    if not s["has_solution"]:
        return None, None
    tab = M.plan_table(d, plans, mdl)
    for c, ok in M.check_plan(d, plans, tab, mdl, eps=eps).items():
        chk(label, c, ok)
    return M.plan_metrics(tab), tab


base_name = lambda r: f"C3_r{r:02d}_earliest"
pa_name = lambda r, k: f"C3_r{r:02d}_k{k:02d}"
TA_COLS = [f"turnaround {s} ({g})" for g in ("all", "urgent", "regular") for s in ("mean", "SD")]


def tradeoff_base_job(job):
    """C3: ED_cap, Baseline-Earliest (a) min cost -> C*, (b) min total waiting days s.t. cost <= C*(1 + 1e-6)."""
    r, out_dir, solver, time_limit, threads = job
    t0 = time.time()
    lines = LAYOUTS["C3"]
    seed, pat, d, plans = tradeoff_instance(r, lines)
    inst = base_name(r)
    checks = []
    chk = _chk_factory(checks, inst)
    row = {"instance": inst, "lines": str(lines), "rep": r, "seed": seed, "N": len(pat),
           "n_urgent": int((pat["class"] == "U").sum()), "NT": d["NT"], "n_plans": len(plans)}

    def stats(label, s):
        row.update({f"{label} status": s["status"], f"{label} solve (s)": s["solve_s"], f"{label} MIP gap": s["mip_gap"]})

    if len({k[0] for k in plans}) < len(pat):
        row.update(status="infeasible", note="a patient has no admissible plan within ND")
    else:
        mdl = tradeoff_model(d, plans)
        opt = M.new_solver(solver, time_limit, threads)
        s = M.solve(opt, mdl, "ED")
        stats("ED_cap", s)
        m_cap, _ = _evaluate(d, plans, mdl, chk, "ED_cap", s)
        if m_cap is None:
            row["status"] = "infeasible" if s["status"] == "infeasible" else f"ED_cap {s['status']}"
        else:
            row["ED_cap"] = m_cap["E_D"]
            sa = M.solve(opt, mdl, "cost")
            stats("Earliest stage a (min cost)", sa)
            chk("Baseline-Earliest stage a", "solve optimal or logged",
                True if sa["status"] == "optimal" else f"LOGGED ({sa['status']})")
            if sa["has_solution"]:
                C_star = sa["objective"]
                cap = C_star * (1 + M.TIE_TOL)
                row["C*"] = C_star
                sb = M.solve(opt, mdl, "wait", cost_cap=cap)
                stats("Earliest stage b (min waiting)", sb)
                m_e, tab = _evaluate(d, plans, mdl, chk, "Baseline-Earliest", sb)
                if m_e is not None:
                    row.update({"ED_earliest": m_e["E_D"], "cost, Baseline-Earliest": m_e["cost"], **turnaround(tab)})
                    chk("Baseline-Earliest", "stage (b) keeps the minimum cost (within 1e-6 relative)",
                        m_e["cost"] <= cap + 1e-6, f"{m_e['cost']:,.2f} vs C* {C_star:,.2f}")
                    chk("Baseline-Earliest", "ED_cap <= ED_earliest", row["ED_cap"] <= m_e["E_D"] + 1e-6)
            st = [v for k_, v in row.items() if k_.endswith(" status")]
            row["status"] = "optimal" if len(st) == 3 and all(v == "optimal" for v in st) else "not optimal (see the solve statuses)"
    row.update({"seconds": time.time() - t0, "peak_memory_GB": peak_memory_gb()})
    _dump(Path(out_dir) / "_cache" / f"{inst}.pkl", dict(row=row, checks=checks))


def tradeoff_pa_job(job):
    """Part A: PatientAware on C3 at eps = ED_earliest - k, two steps (the same second step as Baseline-Earliest):
    (1) min cost s.t. E_D <= eps -> C_eps; (2) min total waiting days s.t. cost <= C_eps (1 + 1e-6) and E_D <= eps."""
    (r, k, eps, cost_e), out_dir, solver, time_limit, threads = job
    t0 = time.time()
    lines = LAYOUTS["C3"]
    seed, pat, d, plans = tradeoff_instance(r, lines)
    inst = pa_name(r, k)
    label = f"PatientAware k={k}"
    checks = []
    chk = _chk_factory(checks, inst)
    mdl = tradeoff_model(d, plans)
    opt = M.new_solver(solver, time_limit, threads)
    s1 = M.solve(opt, mdl, "cost", eps=eps)
    row = {"instance": inst, "rep": r, "k": k, "eps": eps,
           "step 1 (min cost) status": s1["status"], "step 1 (min cost) solve (s)": s1["solve_s"],
           "step 1 (min cost) MIP gap": s1["mip_gap"]}
    chk(f"{label} step 1", "solve optimal or logged", True if s1["status"] == "optimal"
        else f"LOGGED ({s1['status']}, gap {s1['mip_gap']:.2e})" if s1["has_solution"] else f"LOGGED ({s1['status']})")
    if s1["has_solution"]:
        C_eps = s1["objective"]
        cap = C_eps * (1 + M.TIE_TOL)
        row["C_eps"] = C_eps
        s2 = M.solve(opt, mdl, "wait", cost_cap=cap, eps=eps)
        row.update({"step 2 (min waiting) status": s2["status"], "step 2 (min waiting) solve (s)": s2["solve_s"],
                    "step 2 (min waiting) MIP gap": s2["mip_gap"]})
        m, tab = _evaluate(d, plans, mdl, chk, label, s2, eps=eps)
        if m is not None:
            inc = m["cost"] - cost_e
            row.update({"E_D": m["E_D"], "cost": m["cost"], "cost increase vs Baseline-Earliest": inc,
                        "cost increase vs Baseline-Earliest (%)": 100 * inc / cost_e, **turnaround(tab)})
            chk(label, "step 2 keeps the minimum cost (within 1e-6 relative)", m["cost"] <= cap + 1e-6,
                f"{m['cost']:,.2f} vs C_eps {C_eps:,.2f}")
            chk(label, "cost >= cost of Baseline-Earliest (within 1e-6 relative)",
                m["cost"] >= cost_e * (1 - M.TIE_TOL) - 1e-6, f"{m['cost']:,.2f} vs {cost_e:,.2f}")
    row["status"] = ("optimal" if row.get("step 1 (min cost) status") == "optimal"
                     and row.get("step 2 (min waiting) status") == "optimal" else "not optimal (see the solve statuses)")
    row["solve (s)"] = row["step 1 (min cost) solve (s)"] + row.get("step 2 (min waiting) solve (s)", 0.0)
    row["MIP gap"] = max(row["step 1 (min cost) MIP gap"], row.get("step 2 (min waiting) MIP gap", 0.0))
    row.update({"seconds": time.time() - t0, "peak_memory_GB": peak_memory_gb()})
    _dump(Path(out_dir) / "_cache" / f"{inst}.pkl", dict(row=row, checks=checks))


def _dump(path, obj):
    with open(path.with_suffix(".tmp"), "wb") as fh:
        pickle.dump(obj, fh)
    path.with_suffix(".tmp").replace(path)


def _load(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def pa_keys(out_dir):
    """(r, k, eps, cost of Baseline-Earliest) for every k with eps = ED_earliest - k >= ED_cap (needs the Baseline-Earliest job)."""
    keys = []
    for r in REPS:
        c = out_dir / "_cache" / f"{base_name(r)}.pkl"
        if not c.exists():
            continue
        row = _load(c)["row"]
        if "ED_earliest" not in row:
            continue
        e, cap = row["ED_earliest"], row["ED_cap"]
        k = 0
        while e - k >= cap - 1e-9:
            keys.append((r, k, max(e - k, cap), row["cost, Baseline-Earliest"]))
            k += 1
    return keys


def run_tradeoffs(out_dir, args, threads):
    print(f"tradeoffs: ED_cap + Baseline-Earliest on C3, {len(REPS)} replications", flush=True)
    run_jobs(tradeoff_base_job, [(r, str(out_dir), args.solver, args.time_limit, threads) for r in REPS],
             [base_name(r) for r in REPS], lambda n: out_dir / "_cache" / f"{n}.pkl", args.workers, max_mem_gb=args.max_mem_gb)
    keys = sorted(pa_keys(out_dir), key=lambda x: (x[1], x[0]))
    print(f"tradeoffs: {len(keys)} PatientAware solves (two steps each) on C3", flush=True)
    run_jobs(tradeoff_pa_job, [(k, str(out_dir), args.solver, args.time_limit, threads) for k in keys],
             [pa_name(k[0], k[1]) for k in keys], lambda n: out_dir / "_cache" / f"{n}.pkl", args.workers,
             max_mem_gb=args.max_mem_gb)


def tradeoff_tables(out_dir):
    E, A, checks = [], [], []
    for r in REPS:
        c = out_dir / "_cache" / f"{base_name(r)}.pkl"
        if c.exists():
            res = _load(c)
            E.append(res["row"])
            checks += res["checks"]
    for r, k, _, _ in pa_keys(out_dir):
        c = out_dir / "_cache" / f"{pa_name(r, k)}.pkl"
        if c.exists():
            res = _load(c)
            A.append(res["row"])
            checks += res["checks"]
    E, A = pd.DataFrame(E), pd.DataFrame(A)
    chk = _chk_factory(checks, "C3")
    if E.empty:
        print("no finished instances")
        return
    solves = ["ED_cap", "Earliest stage a (min cost)", "Earliest stage b (min waiting)"]
    ecols = (["instance", "rep", "N", "n_urgent", "ED_cap", "ED_earliest", "cost, Baseline-Earliest", "total waiting days"]
             + TA_COLS + [c for c in E.columns if c.startswith("delivery - facility")]
             + [f"{s} {x}" for s in solves for x in ("solve (s)", "MIP gap")])
    E = E.reindex(columns=ecols + ["status", "seed", "lines", "n_plans", "NT", "C*", "seconds", "peak_memory_GB"])
    E.to_csv(out_dir / "baseline_earliest.csv", index=False)
    if len(A):
        A = A.sort_values(["rep", "k"])
        acols = (["instance", "rep", "k", "eps", "E_D", "C_eps", "cost", "cost increase vs Baseline-Earliest",
                  "cost increase vs Baseline-Earliest (%)"] + TA_COLS + ["total waiting days", "status"]
                 + [f"step {i} ({n}) {x}" for i, n in ((1, "min cost"), (2, "min waiting")) for x in ("status", "solve (s)", "MIP gap")])
        A = A.reindex(columns=acols + [c for c in A.columns if c not in acols])
        A.to_csv(out_dir / "patientaware_k.csv", index=False)
        for r, a in A.groupby("rep"):
            a = a.dropna(subset=["E_D"])
            e = E[E.rep == r]
            if len(a) and len(e) and a.k.iloc[0] == 0:
                a0, e0 = a.iloc[0], e.iloc[0]
                chk(f"PatientAware r{r:02d} k=0", "cost = cost of Baseline-Earliest (1e-6 relative)",
                    abs(a0.cost - e0["cost, Baseline-Earliest"]) <= 1e-6 * a0.cost,
                    f"{a0.cost:,.2f} vs {e0['cost, Baseline-Earliest']:,.2f}")
                chk(f"PatientAware r{r:02d} k=0", "total waiting days = Baseline-Earliest",
                    a0["total waiting days"] == e0["total waiting days"],
                    f"{a0['total waiting days']} vs {e0['total waiting days']}")
                for c in TA_COLS:
                    chk(f"PatientAware r{r:02d} k=0", f"{c} = Baseline-Earliest (1e-9)", abs(a0[c] - e0[c]) <= 1e-9,
                        f"{a0[c]:.4f} vs {e0[c]:.4f}")
            if len(a) >= 2:
                chk(f"PatientAware r{r:02d}", "along k cost rises (does not fall)",
                    bool((a.cost.diff().dropna() >= -1e-6 * a.cost.max()).all()))
                chk(f"PatientAware r{r:02d}", "along k E_D falls (does not rise)", bool((a.E_D.diff().dropna() <= 1e-6).all()))
    CHK = pd.DataFrame(checks, columns=["instance", "model", "check", "result", "note"])
    CHK.to_csv(out_dir / "checks.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print("\nBaseline-Earliest (C3):")
    print(E.set_index("instance").T.to_string(float_format=lambda x: f"{x:,.4g}"))
    if len(A):
        print(f"\n{len(A)} PatientAware solves; status {A.status.value_counts().to_dict()}")
        print(A[acols[1:]].to_string(index=False, float_format=lambda x: f"{x:,.4g}"))
    res_type = CHK.result.where(~CHK.result.str.startswith("LOGGED"), "LOGGED")
    print(f"\nchecks: {int((res_type == 'PASS').sum())} PASS, {int((res_type == 'FAIL').sum())} FAIL, "
          f"{int((res_type == 'LOGGED').sum())} LOGGED")
    bad = CHK[CHK.result != "PASS"]
    if len(bad):
        print(bad.to_string(index=False))
    allsec = pd.concat([E.seconds, A.seconds]) if len(A) else E.seconds
    print(f"run time: sum over jobs {allsec.sum():,.0f} s; peak memory "
          f"{max(E.peak_memory_GB.max(), A.peak_memory_GB.max() if len(A) else 0):.2f} GB")
    if len(A):
        tradeoff_figures(out_dir, A)


# ----------------------------------------------------------------------------------------------------------------
# Figure (data only: title, panel labels, axis labels and legends; no annotations)
# ----------------------------------------------------------------------------------------------------------------
TEAL, PURPLE = "#138D90", "#9B1B8F"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                         "axes.edgecolor": "black", "axes.linewidth": 0.8, "axes.grid": False,
                         "axes.spines.top": True, "axes.spines.right": True, "xtick.direction": "out",
                         "ytick.direction": "out", "font.size": 10, "legend.frameon": False})
    return plt


def sem(x):
    x = pd.Series(x).dropna()
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def figure_data(A):
    """Per k: mean and SE across replications. Only k values present in every replication are used, so every point
    averages over the same replications (a k missing in one replication is left out and listed)."""
    A = A.dropna(subset=["E_D"])
    reps = sorted(A.rep.unique())
    have = A.groupby("k").rep.apply(lambda r: sorted(r.unique()))
    ks = [k for k in have.index if have[k] == reps]
    missing = {int(k): [r for r in reps if r not in have[k]] for k in have.index if have[k] != reps}
    A = A[A.k.isin(ks)]
    g = A.groupby("k")
    F = pd.DataFrame({"replications": g.rep.apply(lambda r: ", ".join(str(x) for x in sorted(r))), "n": g.size()})
    for c, name in (("cost increase vs Baseline-Earliest", "extra cost (USD)"), ("E_D", "E_D"),
                    ("turnaround mean (urgent)", "turnaround urgent (days)"),
                    ("turnaround mean (regular)", "turnaround regular (days)")):
        F[f"{name}, mean"] = g[c].mean()
        F[f"{name}, SE"] = g[c].apply(sem)
    return F.reset_index(), missing


def tradeoff_figures(out_dir, A):
    """One figure, two panels: (a) extra cost vs Baseline-Earliest, (b) mean turnaround of urgent and regular patients,
    both against k = patients saved vs Baseline-Earliest. Mean +/- SE across replications."""
    plt = _plt()
    F, missing = figure_data(A)
    F.to_csv(out_dir / "figure_data.csv", index=False)
    if missing:
        print("  left out of the figure (not in every replication): "
              + "; ".join(f"k = {k} (missing replication {', '.join(map(str, r))})" for k, r in missing.items()))
    solid = dict(color=TEAL, marker="o", linestyle="-", markersize=5, capsize=3, linewidth=1.6)
    dashed = dict(color=PURPLE, marker="s", linestyle="--", markersize=5, capsize=3, linewidth=1.6)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.errorbar(F.k, F["extra cost (USD), mean"], yerr=F["extra cost (USD), SE"], label="PatientAware", **solid)
    ax1.set_ylabel("Extra cost vs Baseline (USD)")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax2.errorbar(F.k, F["turnaround urgent (days), mean"], yerr=F["turnaround urgent (days), SE"], label="Urgent patients", **solid)
    ax2.errorbar(F.k, F["turnaround regular (days), mean"], yerr=F["turnaround regular (days), SE"], label="Regular patients", **dashed)
    ax2.set_ylabel("Mean turnaround time (days)")
    for ax, lab in ((ax1, "(a)"), (ax2, "(b)")):
        ax.set_xlabel("Patients saved vs Baseline")
        ax.set_xticks(range(0, int(F.k.max()) + 1))
        ax.set_title(lab, loc="left", fontsize=11)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + (0.25 if ax is ax1 else 0.45) * (hi - lo))      # room for the legend above the data
        ax.legend(loc="upper right")
    fig.suptitle("1000 patients/year", fontweight="bold", fontsize=13)
    fig.tight_layout()
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
        fig.savefig(fig_dir / f"fig_tradeoffs_1000.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"  saved {fig_dir / 'fig_tradeoffs_1000'}.png and .pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--no-holding", action="store_true", help="C3 and (4, 2, 10), 5 eps levels (results_scan90/no_holding/)")
    mode.add_argument("--tradeoffs", action="store_true", help="C3, eps = ED_earliest - k, figures (results_scan90/tradeoffs/)")
    ap.add_argument("--solver", choices=["highs", "gurobi"], default="highs")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT)
    ap.add_argument("--max-mem-gb", type=float, help="memory cap per job process (Linux only)")
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("--out", help="output folder (default results_scan90/no_holding/ or results_scan90/tradeoffs/)")
    args = ap.parse_args()
    out_dir = Path(args.out) if args.out else OUT_DIR / ("tradeoffs" if args.tradeoffs else "no_holding")
    (out_dir / "_cache").mkdir(parents=True, exist_ok=True)
    threads = args.threads if args.threads is not None else (0 if args.workers == 1 else 1)
    t0 = time.time()
    if args.tradeoffs:
        if not args.tables_only:
            run_tradeoffs(out_dir, args, threads)
            print(f"wall time of this run: {time.time() - t0:,.0f} s")
        tradeoff_tables(out_dir)
        return
    if not args.tables_only:
        print(f"no holding cost: {len(KEYS)} instances (ED_cap + Baseline-Earliest + PatientAware x 5), solver "
              f"{args.solver}, {args.workers} worker(s), time limit {args.time_limit:.0f}s -> {out_dir}", flush=True)
        run_jobs(noholding_job, [(k, str(out_dir), args.solver, args.time_limit, threads) for k in KEYS],
                 [name_of(k) for k in KEYS], lambda n: out_dir / "_cache" / f"{n}.pkl", args.workers,
                 max_mem_gb=args.max_mem_gb)
        print(f"wall time of this run: {time.time() - t0:,.0f} s")
    noholding_tables(out_dir)


if __name__ == "__main__":
    main()
