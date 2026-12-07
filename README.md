# CAR-T scheduling — ε-constraint study

Every model minimises total cost. Expected ineligible patients (E_D) is limited from above (E_D ≤ ε), and the model is
solved repeatedly from the cheapest solution to the safest one. E_U is reported for every solution, never optimised.

## Models per instance

| Model | What it solves |
|---|---|
| `Baseline-MinRisk` | (a) min cost → C\*; (b) min E_D s.t. cost ≤ C\*(1 + 1e-6). Its E_D is `ED_minrisk` |
| `Baseline-Earliest` | 90-day scan only (`run_scan90.py --earliest`): (a) min cost → C\*; (b) min total waiting days Σ W_p s.t. cost ≤ C\*(1 + 1e-6). No patient state or risk in either step. Its E_D is `ED_earliest` |
| `ED_cap (diagnostic)` | min E_D subject to capacity only (no cost term) |
| `PatientAware (eps=…)` | min cost s.t. E_D ≤ ε, for 5 values of ε evenly spaced from `ED_minrisk` down to `ED_cap` |

Rows are labelled by the numeric ε (3 decimals). `eps_step` (1 = `ED_minrisk` … 5 = `ED_cap`) records the position of
a level, so that levels can be averaged across instances; in the figures the steps are shown as 0, 25, 50, 75 and
100% of the possible reduction. Baseline-MinRisk is the only baseline.

## Files

| File | Content |
|---|---|
| `model.py` | Compact model (plan variable X[p,k]), cost cap, E_D ≤ ε; HiGHS / Gurobi wrapper; plan checks; `solve_models` (Parts 2 and 3); `enumerate_plans(d, holding=False)` drops the holding cost |
| `instances.py` | Network data (read from `CART_instance_30patients_cap4.xlsx`); Part 1 instances; Poisson arrivals with a day-by-day rate vector (Parts 2 and 3) |
| `run_doe.py` | Part 1: full factorial (ND × demand × layout × urgent share, 10 replications) |
| `run_part2.py` | Part 2: Latin hypercube sample over published ranges |
| `run_part3.py` | Part 3: scenarios around the base case |
| `run_scan90.py` | Scan with 90-day arrivals: `ED_cap` and Baseline-MinRisk for C3 and (4, 2, 10), demand 1,000–3,000; `--earliest` adds Baseline-Earliest at 1,000 per year; `--no-holding` removes the holding cost |
| `figures.py` | All figures (PNG 300 dpi and PDF, in `figures/`) |
| `results_doe/` | Part 1 outputs (the 20 patient lists are in `results_doe/instances/`) |
| `results_part2_pilot/` | Part 2 pilot (`run_part2.py --pilot 20`) |

## Setup

```bash
conda create -n cart-doe -c conda-forge python=3.11 pyomo pandas numpy scipy openpyxl matplotlib -y
```

```bash
conda activate cart-doe
```

```bash
pip install highspy gurobipy
```

The default solver is HiGHS; add `--solver gurobi` to use Gurobi (it needs your full license: the pip license is
limited to 2,000 variables). Every script caches each finished instance in `<results folder>/_cache/`. Running the
same command again resumes where it stopped.

## Part 1 (full factorial)

```bash
python run_doe.py --workers 4 --solver gurobi
```

Eight solves per instance: Baseline-MinRisk (2), `ED_cap` (1) and the 5 ε levels. Results made with an older
version that still had Baseline-FIFO keep working: `--tables-only` rebuilds the outputs from the cache and drops those
rows and checks.

Other options: `--smoke` (2 instances), `--tables-only` (rebuild outputs from the cache), `--time-limit`, `--threads`.

## Part 2 (Latin hypercube sample)

Seven LHS dimensions (fixed seed): ND 36–63, urgent share 0.10–0.30, demand 1,000–3,000 per year, arrival period
10–90 days, and the lines of each facility (one of 4, 10, 31; three equal bins per dimension). The design always has
500 points; `--n K` runs the first K.

Sizes only, no solving:

```bash
python run_part2.py --count-only --n 500
```

Pilot (first 20 instances; stops when one instance runs longer than 10 minutes):

```bash
python run_part2.py --pilot 20 --solver gurobi
```

Full run:

```bash
python run_part2.py --n 500 --workers 4 --solver gurobi
```

Per instance: `ED_cap` first (set aside if infeasible), then Baseline-MinRisk and the 5 ε levels.

Other options: `--time-limit` (default 3600 s), `--stop-after-min`, `--max-mem-gb` (Linux),
`--tables-only`.

Outputs:
- `all_runs.csv`: one row per instance × model.
- `instances.csv`: inputs, number of patients, loads, set aside, run time, peak memory, main outputs.
- `run_time_per_model.csv`, `design.csv`, `checks.csv`, `all_plans.csv.gz`.

**Instance size:** the number of patients is demand / 365 × arrival period, from about 30 to about 720 (median
about 250; `results_part2_pilot/sizes.csv` lists the first 20 design points.

**Pilot** (`run_part2.py --pilot 20`, HiGHS, cloud machine, 10-minute rule; results in
`results_part2_pilot/`):

| Instance | Patients | Time | Peak memory |
|---|---|---|---|
| LHS001 | 294 | 89 s | 0.78 GB |
| LHS002 | 492 | 259 s | 1.56 GB |
| LHS003 | 252 | 91 s | 0.65 GB |
| LHS004 | 287 | 107 s | 0.99 GB |
| LHS005 | 215 | stopped at 10 minutes | 1.13 GB so far |

- **LHS005** (lines 10, 10, 4; busiest-facility load 4.4): its fourth ε level was still solving at 10 minutes, after
  the first three took 6–81 s. Instances 6–20 were not run.
- **Run time per model:**
  - `ED_cap`: 4–14 s;
  - Baseline-MinRisk (both solves): 19–82 s;
  - each ε level: 5–58 s on the finished instances.
- **Largest finished instance:** LHS002, 492 patients, 211,772 plans.
- **Set aside:** 0 of 4.
- **Checks:** all 200 PASS.

`pilot_log.txt` is this run's log.

## Part 3 (scenarios)

Base case: ND 41, layout C3 (4, 4, 10), 30% urgent, 1,000 patients per year, Poisson arrivals on days 1–10;
10 replications, with the same patient seed for every scenario.

| Scenario | Change |
|---|---|
| Steady arrivals | the same yearly demand over 90 days instead of 10 |
| Transport delay | every directed route +0, +1 or +2 days, drawn per replication (time only, not price) |
| Line outage | Philadelphia has 2 of its 4 lines on days 11–20 |
| 30-day arrivals, no surge | reference for the surge: arrival period 30 days at the base rate every day |
| Demand surge | the same 30-day arrival period, with the rate ×2.5 on days 11–20 |

Each scenario is reported against its reference, so that only one thing changes. The demand surge is compared with
"30-day arrivals, no surge"; every other scenario is compared with the base case.

```bash
python run_part3.py --count-only
```

```bash
python run_part3.py --workers 4 --solver gurobi
```

Outputs in `results_part3/`:
- `all_runs.csv`, `instances.csv` and `checks.csv`.
- `scenario_replications.csv`: per scenario and replication.
- `scenario_summary.csv`: mean and SE per scenario.
- `scenario_effects.csv`: each scenario minus its reference.

Steady arrivals (about 220–260 patients) and the surge pair (about 80–145 patients) are the largest instances. A
surge replication whose `ED_cap` is infeasible (no schedule meets ND = 41) is set aside and left out of the means and
of Figure 6; `instances.csv` lists the set-aside replications.

## Scan with 90-day arrivals

`ED_cap` and Baseline-MinRisk only (no ε levels):
- **Arrivals:** Poisson on days 1–90 at demand / 365 per day, none after day 90. The horizon is the last collection
  day + ND + 2, so every patient can be delivered within it.
- **Fixed:** 30% urgent, ND 52, the workbook's transition probabilities.
- **Layouts:** C3 (4, 4, 10) and (4, 2, 10).
- **Demand:** 1,000, 1,500, 2,000, 2,500 and 3,000 per year.
- **Replications:** 3, with fixed seeds (900,000 + demand + replication; the same patients for both layouts).
  30 instances.
- **Per instance:** `ED_cap` first; if it is infeasible the instance is marked infeasible and the rest is skipped.
  Otherwise Baseline-MinRisk (min cost, then the lowest E_D among equal-cost plans).

```bash
python run_scan90.py --workers 3
```

Outputs in `results_scan90/`:
- `scan90.csv`: per instance.
- `summary.csv`: per layout × demand — patients, `ED_minrisk`, `ED_cap`, the gap in patients and %, infeasible
  replications, solve times.
- `checks.csv`.

**Results** (HiGHS, 3 workers, cloud machine): 4 min 14 s wall time (646 s of instance time), peak memory 1.15 GB.
6 of 30 instances solved to optimality; 24 infeasible. All 84 plan checks PASS; the 24 LOGGED are the infeasible
`ED_cap` solves. Means over the replications; × = all 3 replications infeasible.

| Layout | Demand | Patients | Infeasible | `ED_minrisk` | `ED_cap` | Gap (patients) | Gap (%) | `ED_cap` solve (s) | Baseline-MinRisk solve (s) |
|---|---|---|---|---|---|---|---|---|---|
| C3 (4, 4, 10) | 1,000 | 255 | 0 of 3 | 44.38 | 41.99 | 2.39 | 5.4% | 5.4 | 23.8 |
| | 1,500 | 391 | 3 of 3 | × | × | × | × | 8.8 | – |
| | 2,000 | 503 | 3 of 3 | × | × | × | × | 12.1 | – |
| | 2,500 | 623 | 3 of 3 | × | × | × | × | 15.9 | – |
| | 3,000 | 761 | 3 of 3 | × | × | × | × | 21.5 | – |
| (4, 2, 10) | 1,000 | 255 | 0 of 3 | 52.08 | 50.01 | 2.07 | 4.0% | 4.8 | 25.0 |
| | 1,500 | 391 | 3 of 3 | × | × | × | × | 8.8 | – |
| | 2,000 | 503 | 3 of 3 | × | × | × | × | 12.0 | – |
| | 2,500 | 623 | 3 of 3 | × | × | × | × | 16.0 | – |
| | 3,000 | 761 | 3 of 3 | × | × | × | × | 20.8 | – |

The overall load (patients per day × 7 ÷ total lines) is 1.10 (C3) and 1.24 ((4, 2, 10)) at 1,000 per year, and 1.7 or
more from 1,500 per year.

### Baseline-Earliest (1,000 per year)

- **Model:** (a) min cost → C\*; (b) min total waiting days Σ_p W_p s.t. cost ≤ C\*(1 + 1e-6). W_p = manufacturing
  start day − arrival day at the facility, the waiting time already in the cost (HC per day). Neither step uses the
  patient's class, state or risk. `ED_earliest` is the E_D of the resulting plan.
- **Settings:** 90-day arrivals, demand 1,000 per year, ND 52, 30% urgent; C3 and (4, 2, 10); replications 1–3 with
  the same seeds as the scan above (the same patients).
- **Per instance:** `ED_cap`, stage (a), Baseline-MinRisk stage (b) and Baseline-Earliest stage (b) are solved on one
  model; the two stage (b) solves share C\*.
- **Gaps:** `ED_minrisk − ED_cap` as % of `ED_minrisk`; `ED_earliest − ED_cap` as % of `ED_earliest`.

```bash
python run_scan90.py --earliest --workers 3
```

Outputs in `results_scan90/earliest/`: `earliest.csv` (per replication: the three E_D values, both gaps, total
waiting days, cost, mean wait by class, status, solve time and MIP gap of each solve) and `checks.csv`.

**Results** (HiGHS, 3 workers, cloud machine): 3 min 29 s wall time, peak memory 0.60 GB. All 24 solves optimal
(MIP gap 0 up to 1.5e-16); 150 checks PASS, 0 FAIL. `ED_cap` and `ED_minrisk` equal the values of the scan above.

| Layout | Rep | Patients | `ED_cap` | `ED_minrisk` | `ED_earliest` | MinRisk − cap | % | Earliest − cap | % | Waiting days, MinRisk | Waiting days, Earliest |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C3 (4, 4, 10) | 1 | 260 | 41.851 | 43.829 | 45.732 | 1.978 | 4.5% | 3.881 | 8.5% | 1,172 | 1,172 |
| | 2 | 242 | 39.206 | 41.760 | 44.149 | 2.554 | 6.1% | 4.943 | 11.2% | 1,210 | 1,210 |
| | 3 | 262 | 44.924 | 47.557 | 50.905 | 2.633 | 5.5% | 5.981 | 11.7% | 1,690 | 1,690 |
| (4, 2, 10) | 1 | 260 | 50.567 | 52.497 | 56.739 | 1.930 | 3.7% | 6.172 | 10.9% | 2,542 | 2,542 |
| | 2 | 242 | 46.691 | 49.047 | 52.833 | 2.356 | 4.8% | 6.141 | 11.6% | 2,344 | 2,344 |
| | 3 | 262 | 52.768 | 54.698 | 59.308 | 1.930 | 3.5% | 6.540 | 11.0% | 2,833 | 2,833 |

Solve times (s), `ED_cap` / stage (a) / MinRisk (b) / Earliest (b): C3 6.4–6.9 / 3.4–3.9 / 20.4–24.5 / 18.1–23.0;
(4, 2, 10) 5.3–5.8 / 3.7–4.7 / 20.3–30.1 / 18.3–94.9.

Total waiting days are the same under MinRisk and Earliest in all 6 replications. The cost includes HC = 177.22 per
waiting day and the cost cap allows C\* × 1e-6 ≈ 3.4–4.1 above C\*, less than one waiting day, so every plan within the
cap has the same total waiting days here. Stage (b) of Baseline-Earliest therefore does not narrow the minimum-cost
set, and `ED_earliest` is the E_D of the minimum-cost plan that HiGHS returns; another solver or version may return
another plan with a different E_D.

### No holding cost (1,000 per year)

`enumerate_plans(d, holding=False)` removes HC × wait from every plan cost, so cost = manufacturing + transport. It
applies to every model of the run.
- **Instances:** the 6 of Baseline-Earliest (C3 and (4, 2, 10), 1,000 per year, replications 1–3, the same seeds).
- **ED_cap:** min E_D subject to capacity only.
- **Baseline-Earliest:** (a) min cost → C\*; (b) min Σ W_p s.t. cost ≤ C\*(1 + 1e-6). Its E_D is `ED_earliest`.
- **PatientAware:** min cost s.t. E_D ≤ ε, ε = `ED_earliest` − f × (`ED_earliest` − `ED_cap`), f = 0, 25, 50, 75 and
  100% (0% = `ED_earliest`, 100% = `ED_cap`). The cost increase is over the cost of Baseline-Earliest.

```bash
python run_scan90.py --no-holding --workers 3
```

Outputs in `results_scan90/no_holding/`: `replications.csv` (per replication: `ED_cap`, `ED_earliest`, gap, cost,
total waiting days and mean wait by class of Baseline-Earliest, status, solve time and MIP gap of each solve),
`patientaware.csv` (per replication × ε level: ε, E_D, cost, cost increase, mean wait by class, total waiting days,
status, solve time, MIP gap) and `checks.csv`.

**Results** (HiGHS, 3 workers, cloud machine): 18 min 37 s wall time (3,158 s of instance time; slowest 1,065 s),
peak memory 1.49 GB. All 48 solves optimal (MIP gap 0 up to 5.4e-15); 360 checks PASS, 0 FAIL.

| Layout | Rep | Patients | `ED_cap` | `ED_earliest` | Gap (patients) | Gap (% of `ED_earliest`) | Cost, Earliest | Waiting days | Mean wait urgent / regular | Solve (s): `ED_cap` / (a) / (b) |
|---|---|---|---|---|---|---|---|---|---|---|
| C3 | 1 | 260 | 41.851 | 53.808 | 11.957 | 22.2% | 3,351,218 | 2,359 | 9.05 / 9.08 | 6.5 / 4.0 / 20.9 |
| | 2 | 242 | 39.206 | 50.997 | 11.791 | 23.1% | 3,107,488 | 2,250 | 10.12 / 8.94 | 5.9 / 23.3 / 17.5 |
| | 3 | 262 | 44.924 | 53.512 | 8.588 | 16.0% | 3,441,326 | 2,080 | 9.43 / 7.30 | 6.6 / 15.0 / 21.5 |
| (4, 2, 10) | 1 | 260 | 50.567 | 57.846 | 7.279 | 12.6% | 3,492,320 | 2,653 | 10.91 / 9.90 | 6.4 / 10.7 / 26.6 |
| | 2 | 242 | 46.691 | 53.339 | 6.647 | 12.5% | 3,235,122 | 2,449 | 10.37 / 10.01 | 5.3 / 8.7 / 14.5 |
| | 3 | 262 | 52.768 | 60.555 | 7.787 | 12.9% | 3,574,004 | 2,924 | 12.04 / 10.78 | 6.4 / 15.0 / 22.5 |

PatientAware:

| Layout | Rep | Level | ε | E_D | Cost | Increase | Increase (%) | Mean wait urgent / regular | Solve (s) |
|---|---|---|---|---|---|---|---|---|---|
| C3 | 1 | 0% | 53.808 | 53.724 | 3,351,218 | 0 | 0.00% | 4.27 / 12.71 | 14.5 |
| | | 25% | 50.819 | 50.819 | 3,354,156 | 2,938 | 0.09% | 2.26 / 11.68 | 62.2 |
| | | 50% | 47.830 | 47.830 | 3,371,836 | 20,618 | 0.62% | 0.60 / 10.11 | 616.1 |
| | | 75% | 44.840 | 44.840 | 3,399,838 | 48,620 | 1.45% | 0.33 / 7.35 | 323.8 |
| | | 100% | 41.851 | 41.851 | 3,834,064 | 482,846 | 14.41% | 0.32 / 4.99 | 7.7 |
| C3 | 2 | 0% | 50.997 | 50.996 | 3,107,488 | 0 | 0.00% | 6.67 / 11.66 | 21.9 |
| | | 25% | 48.049 | 48.049 | 3,109,594 | 2,106 | 0.07% | 3.04 / 11.66 | 98.6 |
| | | 50% | 45.102 | 45.102 | 3,129,614 | 22,126 | 0.71% | 1.00 / 10.21 | 361.1 |
| | | 75% | 42.154 | 42.152 | 3,179,222 | 71,734 | 2.31% | 0.66 / 7.53 | 8.9 |
| | | 100% | 39.206 | 39.206 | 3,576,749 | 469,261 | 15.10% | 0.36 / 4.99 | 6.4 |
| C3 | 3 | 0% | 53.512 | 53.507 | 3,441,326 | 0 | 0.00% | 4.78 / 11.13 | 27.7 |
| | | 25% | 51.365 | 51.356 | 3,441,326 | 0 | 0.00% | 2.56 / 10.97 | 27.5 |
| | | 50% | 49.218 | 49.218 | 3,447,644 | 6,318 | 0.18% | 0.78 / 10.60 | 460.3 |
| | | 75% | 47.071 | 47.071 | 3,491,576 | 50,250 | 1.46% | 0.52 / 8.85 | 393.4 |
| | | 100% | 44.924 | 44.924 | 3,873,402 | 432,076 | 12.56% | 0.19 / 7.55 | 8.5 |
| (4, 2, 10) | 1 | 0% | 57.846 | 57.698 | 3,492,320 | 0 | 0.00% | 6.86 / 13.02 | 45.2 |
| | | 25% | 56.026 | 55.962 | 3,492,320 | 0 | 0.00% | 5.35 / 12.95 | 23.8 |
| | | 50% | 54.207 | 54.197 | 3,492,320 | 0 | 0.00% | 2.22 / 14.03 | 15.3 |
| | | 75% | 52.387 | 52.387 | 3,503,818 | 11,498 | 0.33% | 0.49 / 14.07 | 69.1 |
| | | 100% | 50.567 | 50.567 | 3,878,496 | 386,176 | 11.06% | 0.49 / 13.04 | 9.7 |
| (4, 2, 10) | 2 | 0% | 53.339 | 53.339 | 3,235,122 | 0 | 0.00% | 6.15 / 13.56 | 20.8 |
| | | 25% | 51.677 | 51.669 | 3,235,122 | 0 | 0.00% | 4.93 / 13.11 | 18.1 |
| | | 50% | 50.015 | 50.013 | 3,235,122 | 0 | 0.00% | 2.89 / 13.42 | 15.0 |
| | | 75% | 48.353 | 48.348 | 3,266,218 | 31,096 | 0.96% | 1.01 / 13.27 | 123.0 |
| | | 100% | 46.691 | 46.691 | 3,579,641 | 344,519 | 10.65% | 0.60 / 12.46 | 8.8 |
| (4, 2, 10) | 3 | 0% | 60.555 | 60.552 | 3,574,004 | 0 | 0.00% | 5.92 / 15.66 | 20.4 |
| | | 25% | 58.608 | 58.585 | 3,574,004 | 0 | 0.00% | 4.34 / 15.31 | 19.6 |
| | | 50% | 56.661 | 56.648 | 3,574,004 | 0 | 0.00% | 1.44 / 15.96 | 21.6 |
| | | 75% | 54.715 | 54.711 | 3,583,096 | 9,092 | 0.25% | 0.77 / 15.16 | 23.1 |
| | | 100% | 52.768 | 52.768 | 3,939,052 | 365,048 | 10.21% | 0.33 / 14.76 | 9.4 |

Costs and increases in USD; waits in days. The MIP gap of every solve is in the CSV files (all 0 up to 5.4e-15).
At several levels E_D is below ε: the cheapest plan within the limit has a lower E_D than the limit.

## Figures

After the runs:

```bash
python figures.py
```

| Figure | Data |
|---|---|
| 1 Trade-off curve, base case | Part 1 |
| 2 Extra cost by capacity layout | Part 1 |
| 3 E_D components by layout (ND 41, 30 patients) | Part 1 |
| 4 Mean wait by patient class, base case | Part 1 |
| 5 Benefit map | Part 2 |
| 6 Scenarios: reduction in E_D vs Baseline-MinRisk, PatientAware at the 50% level and at the strictest ε | Part 3 |
| A1 Main result vs number of instances | Part 2 |
| A2 Solve time vs number of patients | Part 2 |

A figure whose results do not exist yet is skipped. `--only 1 2` makes some figures only; `--part1`, `--part2`,
`--part3` and `--out` choose the folders.
