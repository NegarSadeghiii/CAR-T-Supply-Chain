"""Fixed network data and continuous-arrival instances.

Network (read-only, data_only=True) from the Houston 4 / T_MFE 7 workbook CART_instance_30patients_cap4.xlsx:
hospitals c1..c10, facilities m1 Philadelphia, m2 Houston, m3 Los Angeles, transport times and unit costs,
CVM, HC, T_LS, T_MFE, T_QC and the Liu transition rates. Per run only three things are overwritten:
facility lines, ND and the patients. Horizon NT = last collection day + ND + 2.

Patients: Poisson arrivals on every day of an arrival period, with a day-by-day rate vector (daily_rates,
generate_poisson); model data in make_data_continuous.
"""
import functools
import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE_WORKBOOK = ROOT / "CART_instance_30patients_cap4.xlsx"     # Houston 4 / T_MFE 7

TAU_MAX = 64        # risk table pi[g, tau, s] for tau = 0..TAU_MAX days (enough for ND <= 64, since TRT <= ND)
REGION_SHARES_ALL = {"East": 0.60, "Central": 0.13, "West": 0.27}  # region probabilities of a new patient
DEMAND_WEIGHT = {"Boston": 24, "New York": 29, "Philadelphia": 14, "Baltimore": 23, "Durham": 12, "Chicago": 14,
                 "Houston": 14, "Denver": 30, "Los Angeles": 37, "Palo Alto": 28}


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
    tau_max = TAU_MAX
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
    b["NEAREST"] = {c: min(b["M"], key=lambda m: b["DIST1"][c, m]) for c in b["C"]}
    b["CITY_SHORT"] = {c: b["CITY"][c].split(",")[0] for c in b["C"]}
    b["CITY_SHORT_M"] = {m: b["M_CITY"][m].split(",")[0] for m in b["M"]}
    assert set(DEMAND_WEIGHT) == set(b["CITY_SHORT"].values())
    return b


# ----------------------------------------------------------------------------------------------------------------
# Continuous arrivals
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
    permutation of the patients; the urgent patients are the first round(urgent_share * N) of it.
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
