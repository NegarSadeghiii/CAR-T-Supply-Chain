# CAR-T scheduling: best-case and worst-case trade-offs

The model assigns each patient one plan: facility, outbound and return transport mode, and manufacturing start day.
Cost = manufacturing + transport + holding cost × waiting days (holding cost 177.22 USD per day unless a run sets
another value; 0 is a sensitivity level). E_D is the expected number of patients who become ineligible (patients lost).

## Models

| Model | What it solves |
|---|---|
| `ED_cap` | lowest E_D the capacity allows (helper solve; ignores cost) |
| Baseline | min cost → C\*; then s.t. cost ≤ C\*(1 + 1e-6): (i) **worst case** max E_D, (ii) **best case** min E_D |
| PatientAware | min cost s.t. E_D ≤ ε → C_ε; then s.t. cost ≤ C_ε(1 + 1e-6) and E_D ≤ ε: (i) worst case max E_D, (ii) best case min E_D |

Worst-case curve: ε = E_D(worst-case Baseline) − k; best-case curve: ε = E_D(best-case Baseline) − k; k = 0, 1, 2, …
while ε ≥ `ED_cap`. Each curve uses its own tie-break, and k = 0 is checked to give exactly the matching Baseline (cost
and E_D). W_p = manufacturing start day − arrival day at the facility; turnaround = delivery day − collection day.

## Instances

Poisson arrivals on collection days 1–90 at demand / 365 patients per day; ND 52; 30% urgent; the transition
probabilities of the workbook; horizon = last collection day + ND + 2. Replications 1–3 with seed
900,000 + demand + replication (the same patients for every lines, ND, urgent-share and holding-cost level at one
demand). A replication whose `ED_cap` is infeasible is reported and gets no Baseline or PatientAware runs.

## Files

| File | Content |
|---|---|
| `model.py` | Compact model (binary X[p, plan]); `enumerate_plans(d, hc=...)` sets the holding cost; objectives min cost, min E_D, max E_D; cost cap and E_D ≤ ε; Gurobi / HiGHS wrapper; plan checks |
| `instances.py` | Network data (read from `CART_instance_30patients_cap4.xlsx`); Poisson arrivals; model data |
| `common.py` | Job runner (one process per solve job, cached results), checks, turnaround |
| `run_experiments.py` | The experiments: `--base-case` and `--sensitivity`, tables and figures |
| `run_old_layout.py` | Base-case trade-off figure in the old Part 1 layout (replication 1): worst-case and best-case curves, one patient at a time (k = 0, 1, 2, …) plus the point at `ED_cap` |
| `run_capacity_check.py` | Capacity check: worst-case curve at 14–30 total lines (replication 1) with the inflection point |
| `run_eur_table.py` | E_UR (patients who arrived regular and are urgent at delivery) along the capacity-check curves |
| `run_fairness_check.py` | ND = 63 capacity check with E_UR ≤ δ on PatientAware (14 and 18 lines) |
| `run_maxrisk_test.py` | Quick test: Baseline min and max E_D at 1,000 per year |
| `run_tie_examples.py` | Concrete examples of equal-cost plans |
| `requirements.txt` | Python packages |
| `results_maxrisk_test/`, `results_tie_examples/` | Results of the two quick tests (HiGHS) |
| `results/` | Created by `run_experiments.py` (not in the repository until you run it) |

## Experiments (`run_experiments.py`)

**3a. Base case** (`--base-case`): C3 (4, 4, 10), 1,000 per year, 90-day arrivals, ND 52, 30% urgent, holding
177.22 USD per day, 3 replications.

**3b. One-factor sensitivity** (`--sensitivity`), all other inputs at the base case; the base case is one level of
every factor and is solved once (shared cache):

| Factor (`--factors` name) | Levels | Load (demand / 365 × T_MFE / lines) |
|---|---|---|
| Demand with matched capacity (`demand`) | 1,000 → (4, 4, 10); 1,500 → (10, 10, 10); 2,000 → (10, 10, 20); 3,000 → (20, 20, 20) | 1.07; 0.96; 0.96; 0.96 |
| Capacity at 1,000/yr (`capacity`) | 14 → (3, 3, 8); 18 → (4, 4, 10); 22 → (5, 5, 12); 26 → (6, 6, 14); 30 → (7, 7, 16) total lines (C3 scaled, largest remainder) | 1.37; 1.07; 0.87; 0.74; 0.64 |
| ND (`ND`) | 36, 41, 52, 63 days | 1.07 |
| Urgent share (`urgent`) | 10%, 20%, 30% | 1.07 |
| Holding cost (`holding`) | 0, 88.61, 177.22 USD per day | 1.07 |

**Figures.** x-axis everywhere: patients saved vs that curve's own Baseline, from the actual E_D of each solve. Teal =
worst case, purple = best case; Baseline points (k = 0) hollow. Each point is the mean across replications; a k is used
only if every feasible replication has it.
- `results/base_case/figures/fig_tradeoffs`: (a) extra cost vs Baseline, worst and best case; (b) mean turnaround of
  urgent and regular patients, worst case; (c) the same, best case (mean ± SE).
- `results/base_case/figures/fig_base_case` (worst case): (a) average cost per therapy at each k, stacked
  manufacturing / transport / holding (told apart by hatching); (b) extra cost; (c) % use of each facility on days 1–90
  and (d) lines in use with the total capacity (red), for the worst-case Baseline, the best-case Baseline and
  PatientAware at the last k, replication 1.
- `results/sensitivity/figures/fig_sensitivity_<factor>`: (a) worst case, (b) best case; extra cost against patients
  saved, one curve per level (shades of the panel's colour, one marker per level).

**Tables.** `baseline.csv` (per configuration and replication: `ED_cap`, both Baselines with cost by component,
turnaround and waits, status, solve time and MIP gap of every solve), `patientaware_k.csv` (every PatientAware solve:
case, k, ε, E_D, patients saved, C_ε, cost, extra cost, cost by component, turnaround and waits, status, solve time and
MIP gap of both steps), `curve_data.csv` (the plotted means and SEs), `checks.csv`; for the sensitivity also
`levels.csv` (layout, load, patients, `ED_cap`, Baseline E_D, feasible replications, last k) and `tables/<level>.csv`
(per level: patients, `ED_cap`, E_D of both Baselines, and per case and k the patients saved, extra cost and mean
turnaround of urgent and regular patients).

## Running on my Mac with Gurobi

**1. Install** (once). Python 3.11 or newer; `requirements.txt` lists the packages, including `gurobipy`.

```bash
cd ~/Documents
```

```bash
git clone -b DOE-main https://github.com/NegarSadeghiii/CAR-T-Supply-Chain.git
```

```bash
cd CAR-T-Supply-Chain
```

(If the folder already exists: `cd ~/Documents/CAR-T-Supply-Chain` and `git pull`.)

```bash
conda create -n cart -c conda-forge python=3.11 -y
```

```bash
conda activate cart
```

```bash
pip install -r requirements.txt
```

**2. Gurobi licence.** The licence that comes with `pip install gurobipy` is limited to 2,000 variables and 2,000
constraints; the base case has about 100,000 variables, so a full licence is needed. Request a free academic
(Named-User) licence in the Gurobi User Portal and activate it with the `grbgetkey` command shown there, from a
university network (`grbgetkey` comes with the Gurobi Optimizer installer from gurobi.com). Then check:

```bash
python -c "import gurobipy as gp; m = gp.Model(); print(gp.gurobi.version())"
```

It must print a version and no "Restricted license" message. If it says "Version number is 14.0, license is for
version 13.0", install the matching `gurobipy`:

```bash
pip install "gurobipy>=13,<14"
```

**3. Quick test** (about a minute; deletes nothing else):

```bash
python run_experiments.py --base-case --reps 1 --arrival-days 20 --max-k 2 --workers 2 --out test_run
```

```bash
rm -r test_run
```

**4. Base case (3a)**, 3 replications, 1 hour per solve, 4 solves in parallel; `caffeinate -i` keeps the Mac awake
(keep it plugged in with the lid open):

```bash
caffeinate -i python run_experiments.py --base-case --reps 3 --time-limit 3600 --workers 4 --threads 1
```

**5. Sensitivity (3b)**, after the base case (it reuses the base-case solves), one or two factors at a time:

```bash
caffeinate -i python run_experiments.py --sensitivity --factors urgent ND --reps 3 --time-limit 3600 --workers 4 --threads 1
```

```bash
caffeinate -i python run_experiments.py --sensitivity --factors capacity --reps 3 --time-limit 3600 --workers 4 --threads 1
```

```bash
caffeinate -i python run_experiments.py --sensitivity --factors holding --reps 3 --time-limit 3600 --workers 4 --threads 1
```

```bash
caffeinate -i python run_experiments.py --sensitivity --factors demand --reps 3 --time-limit 3600 --workers 2 --threads 2
```

Then all sensitivity tables and figures together (no solves):

```bash
python run_experiments.py --sensitivity --tables-only
```

Gurobi is the default solver; add `--solver highs` to use HiGHS. Every command can be stopped and run again: finished
solves are kept in `results/_cache/`. A solve that reaches the time limit is kept with status "time limit, feasible"
and its MIP gap, and is listed as LOGGED in `checks.csv`.

**6. Where the results are:** `results/base_case/` (tables, `figures/fig_tradeoffs.*`, `figures/fig_base_case.*`)
and `results/sensitivity/` (tables, `tables/`, `figures/fig_sensitivity_<factor>.*`). PNG at 300 dpi and PDF.

**7. Run times (rough).**
- Tests here (HiGHS, 4 cores, 20-day arrivals, 1 replication): base case with k ≤ 3, 30 s; all 16 sensitivity
  configurations with k ≤ 1, 5 min.
- Full size, measured with HiGHS on replication 1 of the base case: `ED_cap` about 6 s, min cost 4–6 s, each Baseline
  tie-break about 20 s; PatientAware within the Baseline range (ε above the best-case Baseline E_D) about 15 s + 40–160
  s; PatientAware below the best-case Baseline (k = 6 of the worst-case curve) 22 min for the min-cost step alone.
- **The slowest solves are the PatientAware solves below the best-case Baseline** (the far end of the worst-case curve,
  and every best-case k ≥ 1) **and the holding-cost-0 level**, where many more plans tie on cost. Your earlier Gurobi run of
  the old base case took about 10.7 hours of solve time with 10 solves at the 1-hour limit.
- Expect the base case to take several hours to a day with 4 workers, and the sensitivity several days in all (16
  configurations; the demand levels have up to 3 times as many patients). Run the base case first and use its time
  (the `solve (s)` columns) to plan the rest.

## Old-layout trade-off figure (`run_old_layout.py`)

Replication 1 of the base case. Two curves, each from its own Baseline with its own tie-break: worst case (min cost
s.t. E_D ≤ ε → C_ε, then max E_D s.t. cost ≤ C_ε(1 + 1e-6) and E_D ≤ ε) and best case (the same with min E_D), one
patient at a time: ε = Baseline E_D − k, k = 0, 1, 2, … while ε ≥ `ED_cap`, plus one last point at ε = `ED_cap`. k = 0
is the Baseline; k ≥ 1 are the points `run_experiments.py --base-case` solved and ε = `ED_cap` is the point this script
solved before, so after your base-case run nothing new should need solving; missing points are solved.

Figure (x = patients saved vs the curve's own Baseline, integer ticks): (a) total cost (thousand USD), worst case teal
circles and best case purple squares, each Baseline (0%) hollow in its curve's shape; (b) mean turnaround of urgent
and regular patients, worst case; (c) the same, best case; (d) worst case and (e) best case: at each point a stacked
bar from zero of the patients sent to Philadelphia, Houston and Los Angeles (told apart by hatching, the count written
in each segment; counted from the cached
lines in use, so no new solve), the Baseline bar marked. Table: both curves at every point with ε, E_D, patients
saved, total cost, mean turnaround of urgent and regular patients and the patients sent to each facility. Outputs in `results/base_case/old_layout/`:
`fig_old_layout.png` (300 dpi) and `.pdf`, `table.csv`, `checks.csv`.

On your Mac, after the base case has run:

```bash
cd ~/Documents/CAR-T-Supply-Chain
```

```bash
conda activate cart
```

```bash
git pull
```

```bash
python run_old_layout.py --workers 4 --threads 1
```

```bash
open results/base_case/old_layout/fig_old_layout.png
```

```bash
open results/base_case/old_layout/table.csv
```

## Capacity check (`run_capacity_check.py`)

Base case (1,000 per year, 90-day arrivals, ND 52, 30% urgent, holding 177.22 USD per day), replication 1, worst case,
with C3 scaled to 14, 18, 22, 26 and 30 total lines: (3, 3, 8), (4, 4, 10), (5, 5, 12), (6, 6, 14), (7, 7, 16); planned
load 1.37, 1.07, 0.87, 0.74, 0.64. Per level: `ED_cap`; Baseline worst case (top) and best case; worst-case
PatientAware at ε = top − k, k = 0, 1, … while ε ≥ `ED_cap`, plus ε = `ED_cap`. The 18-line solves are reused from
`results/_cache/`. New solves use Gurobi with IntFeasTol and FeasibilityTol 1e-9, 3600 s per solve.

Inflection point = top − best-case Baseline E_D (the most patients saved at no extra cost). It is a point of the curve
(at ε = best-case Baseline E_D the worst-case solution is the best-case Baseline plan, at cost C\*) and is checked
against the curve: the last k with no extra cost must equal ⌊inflection⌋ and the next k must cost more.

Outputs in `results/capacity_check/`: `table.csv` (per level: layout, planned and actual load, patients, top, floor,
range, inflection point, cost at the floor minus the Baseline cost, last free k, next k, check), `curve_data.csv` (every point), `checks.csv`,
`fig_capacity_check.png` (300 dpi) and `.pdf` (one curve per level, inflection points hollow).

```bash
cd ~/Documents/CAR-T-Supply-Chain
```

```bash
conda activate cart
```

```bash
git pull
```

```bash
caffeinate -is python run_capacity_check.py --workers 4 --threads 1
```

```bash
open results/capacity_check/fig_capacity_check.png
```

```bash
open results/capacity_check/table.csv
```

### Capacity check at ND = 63 days

The same check with ND = 63 days (upper end of Kwon et al. 2023) at 14 lines (3, 3, 8) and 18 lines (4, 4, 10); its solves
are separate from the ND 52 ones (the cache names include ND), and `results/capacity_check/` is not touched. A level
whose `ED_cap` is infeasible is reported as infeasible and gets no further solves. Outputs in
`results/capacity_check_nd63/` (same table, plus the cost at the floor minus the Baseline cost; figure titled
"ND = 63 days").

```bash
caffeinate -is python run_capacity_check.py --nd 63 --totals 14 18 --out-name capacity_check_nd63 --title "ND = 63 days" --workers 4 --threads 1
```

```bash
open results/capacity_check_nd63/fig_capacity_check.png
```

```bash
open results/capacity_check_nd63/table.csv
```

### E_UR along the capacity-check curves (`run_eur_table.py`)

E_UR = expected number of patients who arrived regular and are urgent (not ineligible) on their delivery day = the sum
over regular patients of π[R, TRT, U] (the same Markov chain as r^D). Every Baseline and PatientAware solve now records
E_U, E_UR and E_UU (urgent arrivals still urgent). Solves made before this change do not have E_UR and the cache keeps
no per-patient plans, so those points must be solved again: `--resolve` does that in `results/eur_resolve/` (the
existing results are not touched), with the same ε, and checks that E_D and cost match the cached point (a re-solve can
return a different plan with the same cost and E_D, whose E_UR can differ). Output: `eur_table.csv` in the capacity
check folder, one block per capacity level with E_D, E_UR and total cost at the worst-case Baseline, every k and the
floor.

For the ND = 63 results on your Mac (solved before E_UR was recorded; 9–15 quick re-solves):

```bash
caffeinate -is python run_eur_table.py --nd 63 --totals 14 18 --resolve --workers 4 --threads 1
```

```bash
open results/capacity_check_nd63/eur_table.csv
```

### Fairness check: E_UR ≤ δ at ND = 63 days (`run_fairness_check.py`)

The ND = 63 capacity check (14 and 18 lines, replication 1, worst case) with one more constraint on PatientAware:
E_UR ≤ δ (E_UR = sum over regular patients of π[R, TRT, U], in the model). The Baseline is unchanged and reused. δ: two
whole numbers per capacity level, ⌈Baseline E_UR⌉ + 1 and ⌈Baseline E_UR⌉ (given with `--deltas`, or computed from the
Baseline E_UR when it is recorded). Per level: the lowest E_UR the capacity allows (min E_UR, capacity only); per δ: the
floor (min E_D with E_UR ≤ δ) and PatientAware (min cost s.t. E_D ≤ ε and E_UR ≤ δ; then max E_D at that cost) at
ε = top − k while ε ≥ the floor, plus the floor point. A δ below the lowest E_UR, or infeasible at k = 0, is reported and
skipped. Inflection point = the last k with no extra cost. Outputs in `results/fairness_check/`: `table.csv` (per level
and δ), `points.csv` (ε, E_D, E_UR, total cost, turnaround of urgent and regular patients), `checks.csv`,
`fig_fairness_check.png` (300 dpi) and `.pdf` (one panel per level, title "ND = 63 days").

```bash
caffeinate -is python run_fairness_check.py --deltas 14:30,29 18:27,26 --workers 4 --threads 1
```

```bash
open results/fairness_check/fig_fairness_check.png
```

```bash
open results/fairness_check/table.csv
```

## MaxRisk test, holding cost in the objective (`run_maxrisk_test.py`)

Quick test of the top of the baseline range. Holding cost back in the cost (HC = 177.22 USD per waiting day); C3
(4, 4, 10), 1,000 per year, 90-day arrivals, ND 52, 30% urgent, replications 1–3 (same seeds). Per replication:
`ED_cap`; step 1 min cost → C\* (shared); Baseline-MinRisk step 2 min E_D s.t. cost ≤ C\*(1 + 1e-6); Baseline-MaxRisk
step 2 max E_D s.t. the same cost cap. Results in `results_maxrisk_test/` (`maxrisk.csv`, `checks.csv`).

```bash
python run_maxrisk_test.py --solver gurobi --workers 3 --time-limit 3600
```

**Results: HiGHS** (Gurobi could not be used here: the only licence in this environment is size-limited; on your
machine the command above uses Gurobi and writes the same files). 61 s wall time with 3 workers; all 12 solves optimal
(MIP gap 0 up to 1.5e-16); 81 checks PASS. `ED_cap` and `ED_minrisk` equal the earlier 90-day scan. Mean wait in days;
solve time `ED_cap` / step 1 / MinRisk step 2 / MaxRisk step 2.

| Rep | Patients | `ED_cap` | `ED_minrisk` | `ED_maxrisk` | MinRisk − cap | MaxRisk − cap | Wait urgent / regular, MinRisk | Wait urgent / regular, MaxRisk | Solve (s) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 260 | 41.851 | 43.829 | 48.434 | 1.978 (4.5%) | 6.583 (13.6%) | 0.38 / 6.27 | 11.14 / 1.66 | 5.5 / 3.7 / 22.3 / 18.8 |
| 2 | 242 | 39.206 | 41.760 | 47.732 | 2.554 (6.1%) | 8.525 (17.9%) | 1.00 / 6.73 | 14.47 / 0.91 | 7.5 / 3.5 / 22.2 / 19.5 |
| 3 | 262 | 44.924 | 47.557 | 55.030 | 2.633 (5.5%) | 10.107 (18.4%) | 0.89 / 8.85 | 17.92 / 1.50 | 6.6 / 4.2 / 24.3 / 19.2 |

## Equal-cost examples (`run_tie_examples.py`)

Base case, replication 1, holding cost in the cost (177.22 USD per waiting day), HiGHS. Example 1: min cost → C\*, then
with cost ≤ C\*(1 + 1e-6) min E_D (plan A) and max E_D (plan B). Example 2: PatientAware at ε = E_D(B) − 3: min cost
s.t. E_D ≤ ε → C_ε, then with cost ≤ C_ε(1 + 1e-6) and E_D ≤ ε min E_D (plan C) and max E_D (plan D). Costs are
recomputed from the chosen plans. Results and tables in `results_tie_examples/summary.md`.

```bash
python run_tie_examples.py
```

`--k 6` runs Example 2 at k = 6 (ε below the best-case Baseline) and writes `*_k6` files and `summary_k6.md`.
