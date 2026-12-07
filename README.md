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
| `run_scan90.py` | Scan with 90-day arrivals: `ED_cap` and Baseline-MinRisk for C3 and (4, 2, 10), demand 1,000–3,000; `--earliest` adds Baseline-Earliest at 1,000 per year; `--no-holding` removes the holding cost; `--no-holding --tradeoffs` adds the trade-off runs and figures |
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

### Trade-offs without holding cost (1,000 per year)

Holding cost removed in every model; 90-day arrivals, 1,000 per year, ND 52, 30% urgent; replications 1–3 with the
seeds above (900,000 + 1,000 + replication).
- **A. Cost and turnaround (C3):** PatientAware (min cost s.t. E_D ≤ ε) at ε = `ED_earliest` − k, k = 0, 1, 2, …
  while ε ≥ `ED_cap` (k up to 11, 11 and 8 in replications 1–3). Cost increase over Baseline-Earliest. Turnaround
  time = delivery day − collection day (the patient's arrival day in the 90-day arrival process, = TRT), mean and SD
  across patients. Delivery day − arrival day at the facility is also in the CSV files.
- **B. Capacity:** the lines of C3 scaled in proportion to 14, 16, …, 30 total lines, rounded by largest remainder
  (ties go to the facility listed first: Philadelphia, Houston, Los Angeles). ED_cap and Baseline-Earliest per level
  and replication; an infeasible `ED_cap` marks the replication infeasible.
- **Figures** (`figures/`): T1 cost increase vs patients saved (k); T2 turnaround vs k for all, urgent and regular
  patients, Baseline-Earliest as dashed lines; T3 total lines vs patients lost (`ED_earliest` and `ED_cap`). Mean ±
  SE across replications, replications as dots; k runs to 8, the largest k reached in every replication. At 14 lines
  only one replication is feasible, so its point is that replication alone.

```bash
python run_scan90.py --no-holding --tradeoffs --workers 4
```

Outputs in `results_scan90/tradeoffs/`: `patientaware_k.csv` (A, per replication × k), `baseline_earliest.csv`
(A reference, per replication), `capacity.csv` (B, per level × replication), `capacity_summary.csv` (B, per level),
`checks.csv`, `figures/` (PNG 300 dpi and PDF).

**Results** (HiGHS, 4 workers, cloud machine): 49 min 26 s wall time (7,489 s of solve-process time), peak memory
1.83 GB. All solves optimal (MIP gap 0 up to 1.9e-15) except the 2 infeasible `ED_cap` solves at 14 lines;
648 checks PASS, 0 FAIL, 2 LOGGED (those 2). The two slowest solves are PatientAware k = 5 and k = 6 of replication 1
(1,847 s and 2,373 s); every other solve took under 210 s. The 18-line results equal those of the no-holding run above.

B. Capacity (means over the feasible replications; solve time is the maximum over replications):

| Total lines | Layout | Infeasible | Load | `ED_cap` | `ED_earliest` | Solve (s): `ED_cap` / (a) / (b) | MIP gap (max) |
|---|---|---|---|---|---|---|---|
| 14 | (3, 3, 8) | 2 of 3 | 1.41 | 58.26 | 65.36 | 6.9 / 11.5 / 14.3 | 0 |
| 16 | (4, 3, 9) | 0 of 3 | 1.24 | 50.01 | 56.52 | 6.1 / 60.1 / 28.9 | 4e-16 |
| 18 | (4, 4, 10) | 0 of 3 | 1.10 | 41.99 | 52.77 | 7.0 / 22.0 / 21.0 | 0 |
| 20 | (5, 4, 11) | 0 of 3 | 0.99 | 37.38 | 52.83 | 6.8 / 79.1 / 17.5 | 0 |
| 22 | (5, 5, 12) | 0 of 3 | 0.90 | 36.28 | 49.67 | 6.2 / 19.5 / 15.6 | 0 |
| 24 | (6, 5, 13) | 0 of 3 | 0.83 | 35.66 | 47.65 | 6.1 / 7.7 / 15.8 | 0 |
| 26 | (6, 6, 14) | 0 of 3 | 0.76 | 35.44 | 47.05 | 6.4 / 28.1 / 14.8 | 0 |
| 28 | (6, 6, 16) | 0 of 3 | 0.71 | 35.38 | 47.37 | 6.0 / 9.8 / 14.0 | 0 |
| 30 | (7, 7, 16) | 0 of 3 | 0.66 | 35.23 | 48.63 | 5.8 / 9.5 / 15.3 | 2e-15 |

A. Baseline-Earliest on C3 (turnaround in days, mean ± SD across patients):

| Rep | `ED_cap` | `ED_earliest` | Cost | Turnaround, all | Urgent | Regular |
|---|---|---|---|---|---|---|
| 1 | 41.851 | 53.808 | 3,351,218 | 26.91 ± 12.73 | 26.77 ± 13.33 | 26.97 ± 12.51 |
| 2 | 39.206 | 50.997 | 3,107,488 | 27.10 ± 12.65 | 27.81 ± 12.90 | 26.79 ± 12.56 |
| 3 | 44.924 | 53.512 | 3,441,326 | 25.95 ± 11.03 | 27.49 ± 11.76 | 25.29 ± 10.67 |

A. PatientAware on C3 (cost in USD; turnaround in days, mean ± SD across patients; MIP gap ≤ 1.5e-16 in every solve):

| Rep | k | ε | E_D | Cost | Increase vs Earliest | Turnaround, all | Urgent | Regular | Solve (s) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 53.808 | 53.724 | 3,351,218 | 0 (0.00%) | 28.02 ± 12.17 | 21.96 ± 8.53 | 30.61 ± 12.59 | 16.1 |
| 1 | 1 | 52.808 | 52.803 | 3,351,218 | 0 (0.00%) | 27.63 ± 12.66 | 21.37 ± 8.87 | 30.31 ± 13.10 | 16.4 |
| 1 | 2 | 51.808 | 51.807 | 3,351,218 | 0 (0.00%) | 27.17 ± 12.68 | 20.73 ± 8.58 | 29.93 ± 13.16 | 32.6 |
| 1 | 3 | 50.808 | 50.805 | 3,354,156 | 2,938 (0.09%) | 26.69 ± 12.62 | 19.90 ± 7.09 | 29.60 ± 13.35 | 69.3 |
| 1 | 4 | 49.808 | 49.558 | 3,360,474 | 9,256 (0.28%) | 26.14 ± 11.97 | 18.86 ± 4.80 | 29.26 ± 12.76 | 184.5 |
| 1 | 5 | 48.808 | 48.808 | 3,365,518 | 14,300 (0.43%) | 25.73 ± 11.67 | 18.60 ± 4.41 | 28.78 ± 12.46 | 1846.7 |
| 1 | 6 | 47.808 | 47.807 | 3,372,564 | 21,346 (0.64%) | 25.15 ± 11.20 | 18.23 ± 2.89 | 28.12 ± 12.10 | 2372.6 |
| 1 | 7 | 46.808 | 46.800 | 3,379,428 | 28,210 (0.84%) | 24.52 ± 10.79 | 18.05 ± 1.59 | 27.29 ± 11.82 | 97.3 |
| 1 | 8 | 45.808 | 45.787 | 3,387,852 | 36,634 (1.09%) | 23.85 ± 9.88 | 18.05 ± 1.59 | 26.34 ± 10.86 | 28.1 |
| 1 | 9 | 44.808 | 44.808 | 3,400,488 | 49,270 (1.47%) | 23.22 ± 9.10 | 18.01 ± 1.42 | 25.45 ± 10.04 | 115.5 |
| 1 | 10 | 43.808 | 43.808 | 3,427,566 | 76,348 (2.28%) | 22.58 ± 7.84 | 17.99 ± 1.38 | 24.55 ± 8.62 | 45.7 |
| 1 | 11 | 42.808 | 42.808 | 3,479,207 | 127,989 (3.82%) | 22.03 ± 5.90 | 17.83 ± 1.29 | 23.84 ± 6.18 | 12.7 |
| 2 | 0 | 50.997 | 50.996 | 3,107,488 | 0 (0.00%) | 27.95 ± 12.76 | 24.36 ± 10.60 | 29.51 ± 13.32 | 21.2 |
| 2 | 1 | 49.997 | 49.997 | 3,107,488 | 0 (0.00%) | 27.74 ± 13.09 | 22.59 ± 9.52 | 29.97 ± 13.79 | 16.9 |
| 2 | 2 | 48.997 | 48.997 | 3,107,488 | 0 (0.00%) | 27.36 ± 13.39 | 21.58 ± 9.30 | 29.86 ± 14.12 | 17.6 |
| 2 | 3 | 47.997 | 47.997 | 3,109,594 | 2,106 (0.07%) | 26.84 ± 13.32 | 20.70 ± 7.99 | 29.49 ± 14.28 | 45.0 |
| 2 | 4 | 46.997 | 46.993 | 3,113,806 | 6,318 (0.20%) | 26.29 ± 12.87 | 19.96 ± 6.39 | 29.02 ± 13.97 | 27.4 |
| 2 | 5 | 45.997 | 45.993 | 3,121,398 | 13,910 (0.45%) | 25.80 ± 12.28 | 19.30 ± 5.43 | 28.60 ± 13.32 | 99.5 |
| 2 | 6 | 44.997 | 44.968 | 3,130,654 | 23,166 (0.75%) | 25.23 ± 11.51 | 18.75 ± 3.86 | 28.02 ± 12.56 | 109.5 |
| 2 | 7 | 43.997 | 43.976 | 3,142,250 | 34,762 (1.12%) | 24.62 ± 10.78 | 18.37 ± 1.64 | 27.32 ± 11.88 | 78.4 |
| 2 | 8 | 42.997 | 42.985 | 3,158,682 | 51,194 (1.65%) | 24.04 ± 9.66 | 18.15 ± 1.45 | 26.58 ± 10.56 | 15.7 |
| 2 | 9 | 41.997 | 41.993 | 3,184,162 | 76,674 (2.47%) | 23.40 ± 8.03 | 18.08 ± 1.40 | 25.70 ± 8.60 | 156.8 |
| 2 | 10 | 40.997 | 40.997 | 3,219,288 | 111,800 (3.60%) | 22.79 ± 6.29 | 17.92 ± 1.29 | 24.89 ± 6.42 | 126.4 |
| 2 | 11 | 39.997 | 39.996 | 3,279,296 | 171,808 (5.53%) | 22.17 ± 4.63 | 17.74 ± 1.16 | 24.09 ± 4.23 | 201.3 |
| 3 | 0 | 53.512 | 53.507 | 3,441,326 | 0 (0.00%) | 27.23 ± 11.35 | 22.77 ± 8.47 | 29.16 ± 11.90 | 28.4 |
| 3 | 1 | 52.512 | 52.510 | 3,441,326 | 0 (0.00%) | 26.95 ± 11.38 | 21.70 ± 8.13 | 29.21 ± 11.84 | 88.3 |
| 3 | 2 | 51.512 | 51.507 | 3,441,326 | 0 (0.00%) | 26.48 ± 11.72 | 20.75 ± 6.53 | 28.95 ± 12.58 | 35.1 |
| 3 | 3 | 50.512 | 50.508 | 3,441,326 | 0 (0.00%) | 26.34 ± 12.21 | 19.05 ± 4.12 | 29.48 ± 13.18 | 20.8 |
| 3 | 4 | 49.512 | 49.512 | 3,444,888 | 3,562 (0.10%) | 25.82 ± 11.56 | 18.58 ± 1.93 | 28.94 ± 12.55 | 202.0 |
| 3 | 5 | 48.512 | 48.506 | 3,456,796 | 15,470 (0.45%) | 25.18 ± 10.46 | 18.59 ± 1.91 | 28.02 ± 11.33 | 40.9 |
| 3 | 6 | 47.512 | 47.512 | 3,475,924 | 34,598 (1.01%) | 24.67 ± 9.96 | 18.25 ± 1.59 | 27.44 ± 10.75 | 67.0 |
| 3 | 7 | 46.512 | 46.512 | 3,518,277 | 76,951 (2.24%) | 24.13 ± 7.90 | 18.13 ± 1.60 | 26.73 ± 8.12 | 118.7 |
| 3 | 8 | 45.512 | 45.512 | 3,604,958 | 163,632 (4.75%) | 23.65 ± 6.04 | 17.81 ± 1.25 | 26.17 ± 5.51 | 27.8 |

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
