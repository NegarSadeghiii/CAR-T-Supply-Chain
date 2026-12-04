"""Fixed network data and instance generation (Part 1: same factors, seeds and urgent sets as the earlier DOE).

Network (read-only, data_only=True) from the Houston 4 / T_MFE 7 workbook CART_instance_30patients_cap4.xlsx:
hospitals c1..c10, facilities m1 Philadelphia, m2 Houston, m3 Los Angeles, transport times and unit costs,
CVM, HC, T_LS, T_MFE, T_QC and the Liu transition rates. Per run only three things are overwritten:
facility lines (factor C), ND (factor A) and the patients. Horizon NT = last collection day + ND + 2.

Patients: for each demand level N and replication r one numpy.random.default_rng(1000*N + r) stream, drawn in
this order:
  1. hospitals, region by region (East, Central, West; counts round(0.60 N), round(0.13 N), rest), each patient
     with probability proportional to the Wan et al. (2026) demand weights;
  2. collection days, uniform integers on 1..10;
  3. a random permutation; the urgent patients are the first round(share * N) of it, so the 10% set is inside
     the 20% set, which is inside the 30% set.
Patients are numbered p1..pN by collection day (ties in generation order).
The same patients are used for every ND, capacity layout and urgent share with that N and r.

Parts 2 and 3 use continuous arrivals instead (functions daily_rates, generate_poisson and make_data_continuous,
ported from branch pilot-continuous-arrivals): Poisson arrivals on every day of an arrival period of any length,
with a day-by-day rate vector (used for the demand surge).
"""
import functools
import os
import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE_WORKBOOK = ROOT / "CART_instance_30patients_cap4.xlsx"     # Houston 4 / T_MFE 7

# ---- design (factors A-D) ---------------------------------------------------------------------------------------
ND_LEVELS = [41, 52]                                              # A
N_LEVELS = [30, 60]                                               # B: patients collected over days 1..10
LAYOUTS = {"C1": (10, 10, 10), "C2": (4, 10, 10), "C3": (4, 4, 10), "C4": (4, 4, 4)}   # C: (Phil, Houston, LA) lines
SHARES = [0.10, 0.20, 0.30]                                       # D: urgent share
REPS = list(range(1, 11))
COLLECTION_DAYS = 10
REGION_SHARE = {"East": 0.60, "Central": 0.13}                    # West = the rest
REGION_SHARES_ALL = {"East": 0.60, "Central": 0.13, "West": 0.27}  # the same shares, as probabilities (Parts 2 and 3)
DEMAND_WEIGHT = {"Boston": 24, "New York": 29, "Philadelphia": 14, "Baltimore": 23, "Durham": 12, "Chicago": 14,
                 "Houston": 14, "Denver": 30, "Los Angeles": 37, "Palo Alto": 28}
pnum = lambda p: int(p[1:])


@functools.lru_cache(maxsize=None)
def load_base(path=str(BASE_WORKBOOK)):
    wb = openpyxl.load_workbook(path, data_only=True)

    def table(sheet, first_row, ncols, prefix):
        out = []
        for r in wb[sheet].iter_rows(min_row=first_row, max_col=ncols, values_only=True):
            if not (isinstance(r[0], str) and re.fullmatch(prefix + r"\d+", r[0])):
                break
            out.append(r)
        return out

    settings = {str(lab): val for lab, val, *_ in wb["Settings"].iter_rows(min_row=4, max_col=3, values_only=True) if lab}
    get = lambda start: next(v for k, v in settings.items() if k.startswith(start))
    b = dict(T_LS=int(get("T_LS")), T_MFE=int(get("T_MFE")), T_QC=int(get("T_QC")), HC=float(get("HC")))
    fac = table("Facilities", 4, 5, "m")
    b["M"] = [r[0] for r in fac]
    b["M_CITY"] = {r[0]: r[1] for r in fac}
    b["CVM"] = {r[0]: float(r[4]) for r in fac}
    sites = table("Sites", 4, 5, "c")
    b["C"] = [r[0] for r in sites]
    b["CITY"] = {r[0]: r[1] for r in sites}
    b["REGION"] = {r[0]: r[4] for r in sites}
    b["PAIRED_H"] = {r[0]: r[3] for r in sites}
    out_rows = table("Transport_out", 4, 7, "c")
    ret_rows = table("Transport_return", 4, 7, "m")
    b["DIST1"] = {(r[0], r[1]): float(r[3]) for r in out_rows}
    b["TT1"] = {(r[0], r[1], r[2]): int(r[5]) for r in out_rows}
    b["U1"] = {(r[0], r[1], r[2]): float(r[6]) for r in out_rows}
    b["TT2"] = {(r[0], r[1], r[2]): int(r[5]) for r in ret_rows}
    b["U2"] = {(r[0], r[1], r[2]): float(r[6]) for r in ret_rows}
    b["J"] = sorted({k[2] for k in b["TT1"]} | {k[2] for k in b["TT2"]})
    b["MODE"] = {"j1": "fast", "j2": "slow"}
    q = {str(r[0]).split(":")[0]: float(r[1]) for r in wb["Clinical"].iter_rows(min_row=4, max_row=6, max_col=2, values_only=True)}
    Pm = np.array([[1 - q["q_RU"] - q["q_RD"], q["q_RU"], q["q_RD"]], [0.0, 1 - q["q_UD"], q["q_UD"]], [0.0, 0.0, 1.0]])
    tau_max = COLLECTION_DAYS + max(ND_LEVELS) + 2
    pi, Pk = {}, np.eye(3)
    for tau in range(tau_max + 1):
        for gi, g in enumerate("RU"):
            for si, s in enumerate("RUD"):
                pi[g, tau, s] = float(Pk[gi, si])
        Pk = Pk @ Pm
    dev = 0.0
    for r in wb["Pi"].iter_rows(min_row=5, max_col=7, values_only=True):
        if not isinstance(r[0], (int, float)):
            break
        for (g, s), v in zip([("R", "R"), ("R", "U"), ("R", "D"), ("U", "R"), ("U", "U"), ("U", "D")], r[1:7]):
            dev = max(dev, abs(pi[g, int(r[0]), s] - v))
    assert dev <= 1e-6, f"pi does not match the Pi sheet ({dev})"
    b["PI"] = pi
    b["q"] = dict(q)                      # daily transition probabilities (Clinical sheet)
    b["NEAREST"] = {c: min(b["M"], key=lambda m: b["DIST1"][c, m]) for c in b["C"]}
    b["CITY_SHORT"] = {c: b["CITY"][c].split(",")[0] for c in b["C"]}
    b["CITY_SHORT_M"] = {m: b["M_CITY"][m].split(",")[0] for m in b["M"]}
    assert set(DEMAND_WEIGHT) == set(b["CITY_SHORT"].values())
    return b


def markov_pi(q, tau_max):
    """pi[g, tau, s] = (P^tau)[g, s] for P built from the daily probabilities q (keys q_RU, q_RD, q_UD), states
    ordered (R, U, D); D is absorbing. The same construction as load_base (eq. 21)."""
    Pm = np.array([[1 - q["q_RU"] - q["q_RD"], q["q_RU"], q["q_RD"]], [0.0, 1 - q["q_UD"], q["q_UD"]], [0.0, 0.0, 1.0]])
    pi, Pk = {}, np.eye(3)
    for tau in range(tau_max + 1):
        for gi, g in enumerate("RU"):
            for si, s in enumerate("RUD"):
                pi[g, tau, s] = float(Pk[gi, si])
        Pk = Pk @ Pm
    return pi


def region_counts(N):
    nE, nC = round(REGION_SHARE["East"] * N), round(REGION_SHARE["Central"] * N)
    return {"East": nE, "Central": nC, "West": N - nE - nC}


def generate(N, r):
    base = load_base()
    rng = np.random.default_rng(1000 * N + r)
    hosp, region = [], []
    for reg, n in region_counts(N).items():
        sites = [c for c in base["C"] if base["REGION"][c] == reg]
        w = np.array([DEMAND_WEIGHT[base["CITY_SHORT"][c]] for c in sites], float)
        hosp += list(rng.choice(sites, size=n, p=w / w.sum()))
        region += [reg] * n
    days = rng.integers(1, COLLECTION_DAYS + 1, size=N)
    perm = rng.permutation(N)
    rank = np.empty(N, int)
    rank[perm] = np.arange(N)
    order = sorted(range(N), key=lambda i: (days[i], i))
    rows = []
    for k, i in enumerate(order, start=1):
        rows.append({"p": f"p{k}", "collection day": int(days[i]), "site": hosp[i], "hospital": base["PAIRED_H"][hosp[i]],
                     "city": base["CITY"][hosp[i]], "region": region[i], "permutation rank": int(rank[i]) + 1,
                     **{f"urgent at {int(round(s * 100))}%": "U" if rank[i] < round(s * N) else "R" for s in SHARES}})
    return pd.DataFrame(rows)


def instance_path(out_dir, N, r):
    return Path(out_dir) / "instances" / f"patients_N{N}_r{r:02d}.csv"


def write_instance(out_dir, N, r):
    """Generate the (N, r) patient list once and save it; an existing file is kept (and reused)."""
    path = instance_path(out_dir, N, r)
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate(N, r)
    cnt = df.region.value_counts()
    assert (cnt.get("East", 0), cnt.get("Central", 0), cnt.get("West", 0)) == tuple(region_counts(N).values())
    for s in SHARES:
        assert (df[f"urgent at {int(round(s * 100))}%"] == "U").sum() == round(s * N)
    u = {s: set(df[df[f"urgent at {int(round(s * 100))}%"] == "U"].p) for s in SHARES}
    assert u[0.10] <= u[0.20] <= u[0.30]
    df.to_csv(path, index=False)


def write_instances(out_dir, n_levels=N_LEVELS, reps=REPS):
    """Generate every (N, r) patient list once and save it; existing files are kept (and reused by the runs)."""
    for N in n_levels:
        for r in reps:
            write_instance(out_dir, N, r)


@functools.lru_cache(maxsize=None)
def patients(out_dir, N, r):
    return pd.read_csv(instance_path(out_dir, N, r))


def make_data(out_dir, ND, N, layout, share, r, lines=None):
    """Model data for one instance (one combination of factors A-D and one replication).
    lines: (Philadelphia, Houston, Los Angeles) lines; default LAYOUTS[layout]."""
    base = load_base()
    pat = patients(str(out_dir), N, r)
    gcol = f"urgent at {int(round(share * 100))}%"
    d = dict(base)
    d.update(ND=ND, NT=int(pat["collection day"].max()) + ND + 2, FCAP=dict(zip(base["M"], lines or LAYOUTS[layout])),
             P=list(pat.p), A=dict(zip(pat.p, pat["collection day"].astype(int))), SITE=dict(zip(pat.p, pat.site)),
             HOSP=dict(zip(pat.p, pat.hospital)), G=dict(zip(pat.p, pat[gcol])))
    return d


# ----------------------------------------------------------------------------------------------------------------
# Continuous arrivals (Parts 2 and 3). Ported from branch pilot-continuous-arrivals (pilot_continuous/instances.py).
# ----------------------------------------------------------------------------------------------------------------
def daily_rates(D, annual_demand, surge_factor=1.0, surge_start=None, surge_end=None):
    """Arrival rate (patients/day) for each day 1..D: annual_demand / 365, multiplied by surge_factor on days
    surge_start..surge_end (inclusive)."""
    base = annual_demand / 365.0
    rate = {d: base for d in range(1, D + 1)}
    if surge_start is not None:
        for d in range(surge_start, min(surge_end, D) + 1):
            rate[d] = base * surge_factor
    return rate


def generate_poisson(D, rate, urgent_share, seed, region_shares=REGION_SHARES_ALL):
    """Poisson arrivals over collection days 1..D.

    One numpy.random.default_rng(seed) stream, drawn day by day: the number of new patients on day d is
    Poisson(rate[d]); then for each new patient, in turn, its region (independent draw with region_shares) and its
    hospital within the region (probability proportional to the demand weights). After the last day, one random
    permutation of the patients; the urgent patients are the first round(urgent_share * N) of it (as in Part 1).
    Patients are numbered p1, p2, ... in generation order, which is also collection-day order.
    """
    base = load_base()
    rng = np.random.default_rng(seed)
    regions = list(region_shares)
    reg_p = np.array([region_shares[r] for r in regions], float)
    assert abs(reg_p.sum() - 1) < 1e-9, "region shares must sum to 1"
    sites_of = {r: [c for c in base["C"] if base["REGION"][c] == r] for r in regions}
    w_of = {r: np.array([DEMAND_WEIGHT[base["CITY_SHORT"][c]] for c in sites_of[r]], float) for r in regions}
    rows = []
    for d in range(1, D + 1):
        for _ in range(int(rng.poisson(rate[d]))):
            reg = regions[rng.choice(len(regions), p=reg_p)]
            site = sites_of[reg][rng.choice(len(sites_of[reg]), p=w_of[reg] / w_of[reg].sum())]
            rows.append({"collection day": d, "site": site, "hospital": base["PAIRED_H"][site], "city": base["CITY"][site],
                         "region": reg})
    df = pd.DataFrame(rows, columns=["collection day", "site", "hospital", "city", "region"])
    n = len(df)
    rank = np.empty(n, int)
    rank[rng.permutation(n)] = np.arange(n)
    df["class"] = np.where(rank < round(urgent_share * n), "U", "R")
    df.insert(0, "p", [f"p{i}" for i in range(1, n + 1)])
    return df


def make_data_continuous(pat, ND, lines, fcap_day=None, delay1=None, delay2=None):
    """Model data for a continuous-arrival instance. Horizon NT = last collection day + ND + 2.
    fcap_day: {(m, day): lines} overrides the lines of facility m on that day (line outage).
    delay1 / delay2: {(c, m): days} / {(m, h): days} added to the outbound / return transport time."""
    base = load_base()
    d = dict(base)
    last = int(pat["collection day"].max()) if len(pat) else 0
    d.update(ND=int(ND), NT=last + int(ND) + 2, FCAP=dict(zip(base["M"], [int(x) for x in lines])),
             P=list(pat.p), A=dict(zip(pat.p, pat["collection day"].astype(int))), SITE=dict(zip(pat.p, pat.site)),
             HOSP=dict(zip(pat.p, pat.hospital)), G=dict(zip(pat.p, pat["class"])))
    if fcap_day:
        d["FCAP_DAY"] = dict(fcap_day)
    if delay1:
        d["DELAY1"] = dict(delay1)
    if delay2:
        d["DELAY2"] = dict(delay2)
    return d


def facility_loads(pat, lines, D):
    """Load of each facility: patients per day whose nearest facility (by distance) it is x T_MFE / its lines;
    overall load: patients per day x T_MFE / total lines."""
    base = load_base()
    lines = dict(zip(base["M"], [int(x) for x in lines]))
    T = base["T_MFE"]
    out = {"load overall": len(pat) / D * T / sum(lines.values())}
    nearest = pat.site.map(base["NEAREST"]) if len(pat) else pd.Series(dtype=str)
    for m in base["M"]:
        out[f"load {m} {base['CITY_SHORT_M'][m]}"] = (nearest == m).sum() / D * T / lines[m]
    out["load busiest facility"] = max(out[f"load {m} {base['CITY_SHORT_M'][m]}"] for m in base["M"])
    return out
