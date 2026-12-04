# 46750 - Assignment 2: An Energy Community as a Flexibility Provider

Starter package for **Group Assignment 2** of *46750 - Optimization in Modern Power Systems* (DTU).
It contains the input data of every question (in `data/`), the Assignment 1 data loader extended to a
community and the scenario-generation module of Question 3 (in `src/`), and the instructions below.
The assignment text (*Assignment 2 - Instructions* in DTU Learn) is the reference for the questions; this
README documents the data and the code conventions.

**Getting your own copy.** Download the package from DTU Learn (or use the template repository, if one is
announced, with **Use this template -> Create a new repository**). Using the Python code is recommended but
not required; the input data in `data/` must be used as provided, and the scenarios of Question 3
must be drawn with the rules of the uncertainty file (the module in `src/` implements them exactly).

**Submitting your code.** As in Assignment 1: attach your complete project code as a single `.zip` to your
submission in DTU Learn, or give the link to your group's repository on the front page of your report
(accessible to the graders, not modified after the deadline). The README must let the graders reproduce
every number and figure of the report with one command per experiment; the scenarios you generate and any
data you add are part of the code deliverable and must be documented here.

## 1. Setup

### 1.1 Python environment

Use one of the two options (both install the same packages).

**Option A - pip and venv**
```bash
python -m venv venv
source venv/bin/activate            # macOS / Linux
# venv\Scripts\activate.bat         # Windows cmd
# venv\Scripts\Activate.ps1         # Windows PowerShell
pip install -r requirements.txt
```

**Option B - conda**
```bash
conda env create -f environment.yaml
conda activate 46750-a2
```

### 1.2 Gurobi licence

The code uses [Gurobi](https://www.gurobi.com) through the `gurobipy` package. **The restricted licence
shipped with the package (2000 variables/constraints) is not large enough for Questions 2 and 3** - sixteen
members' KKT systems with binaries, replicated per scenario. Request the
free [academic licence](https://www.gurobi.com/academia/academic-program-and-licenses/) with your DTU
e-mail and activate it with `grbgetkey <your-key>` (on the DTU network or VPN) before you start. Every member's
problem is a linear program, so the single-level reformulations of Questions 2-3 are mixed-integer linear programs (KKT
conditions, big-M or SOS1 complementarity, strong-duality linearization of the payments); use a time limit and a MIP gap.

### 1.3 Check that everything works
```bash
python main.py                  # loads the base case (16 members, day d1) and prints a summary
python main.py --members        # ... plus the Assignment 1 summary of every member
python main.py --demo           # ... plus the scenario-generation demonstration (Question 3)
```

## 2. Repository structure

```
main.py                        Entry point: load a community -> summarize (extend with one function per experiment)
src/
  data_loader.py               load_community("base", day="d1") -> CommunityData:
                                 .members     one Assignment 1 InputData per member (same attribute names as in Assignment 1)
                                 .contract    ContractData: cap, penalty, discount, individual caps and shares of model I
  scenario_generation.py       Question 3: independent preference scenarios per member, merged into joint scenarios (numpy only)
data/
  appliance_params.json        SHARED catalogue (Assignment 1 format): the loads FL_L1-FL_L4 (linear disutility 0.25-2.0 DKK/kWh), PV_01_S, BAT_01_S
  bus_params.json              SHARED connection point: day-1 prices and the grid tariffs (unchanged from Assignment 1)
  weekly_profiles.json         Seven days d1-d7 of prices, PV availability ratios and reference load factors
  params_community_base.json   The base-case community (16 members: 4 slopes x 4 asset classes) - the Assignment 1 case-file format (the only community shipped)
  dso_contract_params.json     The capacity limitation contract and the individual contracts of the benchmark model I
  preference_uncertainty_params.json   Question 3: uncertainty about the members' preference parameters
  community_base_case.png/.svg, setup_R.png/.svg, setup_I.png/.svg   Figures 1-3 of the assignment (reference, individual contracts, community contract; schematic)
  fig_q3_scenarios.png/.svg    Figure 4 of the assignment (how the scenarios of Question 3 are generated)
results/                       Written by your code (git-ignored)
requirements.txt, environment.yaml, .gitignore
```

No model code is shipped. Your Assignment 1 code base - the `FlexibleConsumerModel` built on `InputData`,
your scenario helpers and your plotting - is the natural starting point: every member of the community
*is* an Assignment 1 consumer, loaded into the same `InputData` class (Section 4). Build the community
models of the assignment (R, I, C, DP, ...) as one parametrized class with switches rather than as copies,
and the variations of the base case (Section 4.3) as named configurations.

## 3. How to use the code

**From a notebook or your own script** (run from the repository root):
```python
from src.data_loader import load_community
from src import scenario_generation as sg

com = load_community("base")                       # day d1
print(com.summary())
for m in com.members:                              # Assignment 1 InputData objects
    print(m.consumer_id, m.archetype, m.linear_disutility, m.min_daily_energy_kWh, m.pv_max_kW, m.battery_capacity_kWh)

cap   = com.contract.capacity_limit_kW             # 24 values, kW, at the connection point
beta  = com.contract.tariff_discount_ratio         # 0.75 in the base case
alpha = com.contract.penalty_DKK_per_kWh           # 10 in the base case
cap_i = com.contract.individual_capacity_limit_kW  # {consumer_id: 24 values}  (benchmark model I)

com_d4 = load_community("base", day="d4")          # another day of the week (prices, PV, reference profiles and cap)
com_nb = load_community("base")                    # a member-mix variation, built in code (Section 4.3): no batteries
for m in com_nb.members:
    for k in [k for k in vars(m) if k.startswith("battery_")]:
        setattr(m, k, None)

# Question 3: five joint scenarios with the members' reference profiles uncertain (the daily minimum follows); cL at its base value
app, par = com.raw["appliance_params"], com.raw["params"]
rules3 = sg.load_json("preference_uncertainty_params.json")
scenarios = sg.draw_preference_scenarios(app, par, rules3, n=5, seed=1)                  # quantities=("profile",) by default
# ... or tune the hyper-parameters per quantity and per member, draw, and merge yourself:
spec = sg.rules_to_spec(rules3, [c["consumer_id"] for c in par["consumers"]])
sg.set_rule(spec, "profile", None, n_scenarios=10, lo=0.9, hi=1.1, mean=1.0, kappa=4.0)  # all members
sg.set_rule(spec, "cL", "C4", n_scenarios=10, lo=0.6, hi=1.4, mean=1.0, kappa=2.0)       # one member; cL uncertain as a variation
scaling = sg.draw_scaling_scenarios(spec, seed=1)                 # {quantity: {consumer_id: array of theta}}
joint = sg.merge_scenarios(app, par, scaling, mode="aligned")     # joint scenarios with .index, .theta, .members

```

**Conventions.** The hourly resolution makes kW and kWh/h numerically interchangeable, as in Assignment 1.
`InputData` carries the *full* tariffs of `bus_params.json`; the discount of the contract is in
`ContractData.tariff_discount_ratio` and applies to the metered flows of the community (model C) or of the
member (model I) as the assignment defines them. The notation of the assignment follows Assignment 1
(price p_t, tariffs tau_imp / tau_exp, member variables q_imp, q_exp, l, g, battery p_ch, p_dis, s) with a
member index; the community's import and export at the connection point are P_imp_t and P_exp_t, the cap
is P_DSO_t (`capacity_limit_kW`).

## 4. Input data

All input data lives in `data/`, in the conventions of Assignment 1: every field name carries its unit
(`_kW`, `_kWh`, `_KWh_per_hour`, `_DKK_per_kWh`, `_DKK_per_kWh2`), ratios and capacity factors are
dimensionless fractions of the corresponding maximum, every time series is a list of 24 hourly values (hour 0
to 23), `null` means "not applicable", and a community file composes its members from the shared catalogue by
appliance ID. Section 4.1 describes how the members are built; Section 4.2 gives the structure of every file; Section 4.3 says how to build variations of the base case.

### 4.1 The members and the base case

**The members.** Every member is one Assignment 1 consumer with **one load model and an asset mix**:

* *Load* - the structure of the Assignment 1 load (Question 2), with the same parameters for every member except the slope of
  the disutility: a preferred hourly profile `reference_load[t]` = `max_load_KWh_per_hour` x `reference_load_capacity_factor[t]`
  (`max_load_KWh_per_hour` = 3 kWh/h is the connection capacity; 16.2 kWh/day on `d1`); a **maximum hourly deviation**
  `max_hourly_deviation_kWh` = 1 kWh from the reference, so that the hourly bounds are `load_lower_kWh[t]` = max(0, reference - 1)
  and `load_upper_kWh[t]` = min(3, reference + 1) (the loader computes them); a **linear** disutility c_L (DKK/kWh) on the
  absolute hourly deviation from the reference; and a minimum daily
  energy **equal to the daily reference energy**, E_min = sum_t reference_load[t] (16.2 kWh on `d1`; `min_total_energy_rule`
  in the catalogue, and the loader sets the value from the profile of the day loaded). Four slopes exist in the catalogue
  and every member has one of them:

  | Load | c_L (DKK/kWh) | Behaviour against the day's price spread (0.85-2.50 DKK/kWh) |
  |---|---|---|
  | `FL_L1` | 0.25 | shifts on the day-ahead prices alone |
  | `FL_L2` | 0.5 | shifts on the larger price differences of the day |
  | `FL_L3` | 1.0 | shifts only when the cap rent adds to the price difference |
  | `FL_L4` | 2.0 | keeps its profile and pays |

  The daily minimum fixes how much a member uses over the day; the slope fixes when; the deviation limit fixes how much can
  move in one hour, so that the stiffer classes are called only in the most congested hours. With a linear disutility a member keeps
  its reference in an hour as long as the price differs from its internal value of a kWh of daily need (the multiplier of
  the daily minimum) by less than c_L, and otherwise moves the hour's load to a bound; at a price exactly c_L away it is
  indifferent (its problem is a linear program). `InputData.slope_class` returns 1-4 (1 = most flexible).
* *Assets* - with or without a PV system (`PV_01_S`: 3 kW, the day's availability profile, marginal cost 1.41 DKK/kWh;
  `has_pv`) and with or without a battery (`BAT_01_S`: 2 kWh, 0.75 kW charge/discharge, efficiencies 0.95, initial state of
  charge 50 %, end-of-day treatment your choice; `has_battery`). `InputData.archetype` combines slope class and assets:
  `"L1+PV+BAT"`, `"L3+PV"`, `"L4"` (no assets), ...

**Base case** (`params_community_base.json`, day `d1`): 16 small members, one per combination of a slope and an asset class;
the ID carries the slope index and the assets (`C3_PV` = `FL_L3` with a PV system and no battery):

| Load (slope) | no asset | PV | battery | PV and battery |
|---|---|---|---|---|
| `FL_L1` (0.25) | `C1` | `C1_PV` | `C1_B` | `C1_PVB` |
| `FL_L2` (0.5) | `C2` | `C2_PV` | `C2_B` | `C2_PVB` |
| `FL_L3` (1.0) | `C3` | `C3_PV` | `C3_B` | `C3_PVB` |
| `FL_L4` (2.0) | `C4` | `C4_PV` | `C4_B` | `C4_PVB` |

48 kW of connected load, 24 kW of PV (8 systems), 8 batteries. The eight members without PV import their whole daily energy
(16.2 kWh on `d1`) and are what makes the exchange inside the community non-trivial; the low-slope members and the batteries
are where the community's flexibility comes from. `load_community("base")` returns the members in the order of the table, row by row.

Only this community is shipped. Variations of the member mix are built in code, or as your own community file (Section 4.3).

### 4.2 File structures

#### `appliance_params.json` - the shared catalogue (Assignment 1 format)

| Key | Type | Content |
|---|---|---|
| `description` | str | what the catalogue holds |
| `DERs[]` | list | `DER_id` (`PV_01_S`), `DER_type` (`"PV"`), `max_power_kW` (3.0), `marginal_cost_DKK_per_kWh` (1.41), `hourly_profile_ratio[24]` (day `d1`), `hourly_profile_ratio_next_day[24]` (day `d2`) |
| `loads[]` | list | `load_id` (`FL_L1`-`FL_L4`), `load_type`, `consumption_utility_DKK_per_kWh` (`null`), `linear_disutility_DKK_per_kWh` (0.25 / 0.5 / 1.0 / 2.0), `quadratic_disutility_DKK_per_kWh2` (`null`), `min_total_energy_per_day_kWh` (16.17 = the daily reference energy of `d1`), `min_total_energy_rule` (the daily minimum equals the daily reference energy; the loader sets it per day), `max_load_KWh_per_hour` (3.0), `min_load_KWh_per_hour` (0.0), `max_hourly_deviation_kWh` (1.0), `hourly_bounds_rule` (text), `reference_load_capacity_factor[24]` (day `d1`), `reference_hourly_profile_ratio_next_day[24]` (day `d2`) |
| `storages[]` | list | `storage_id` (`BAT_01_S`), `storage_type`, `storage_capacity_kWh` (2.0), `max_charging_power_kW` / `max_discharging_power_kW` (0.75), `charging_efficiency` / `discharging_efficiency` (0.95), `initial_state_of_charge_ratio` (0.5) |

The profiles in the catalogue are those of day `d1`; the loader replaces them by the profiles of the day you ask for.

#### `bus_params.json` - the connection point (unchanged from Assignment 1)

A list with one bus: `bus_id` (`"Bus1"`), `import_tariff_DKK_per_kWh` (0.5), `export_tariff_DKK_per_kWh` (0.4),
`max_import_kW` / `max_export_kW` (`null`: the cap of the contract, not a physical limit, bounds the import),
`energy_price_DKK_per_kWh[24]` (day `d1`), `energy_price_next_day_DKK_per_kWh[24]` (day `d2`).

#### `weekly_profiles.json` - one week of daily profiles

| Key | Type | Content |
|---|---|---|
| `description`, `base_day` | str | `base_day` is `"d1"` |
| `days.<d>` for `d1` ... `d7` | dict | `name` (the day's story), `energy_price_DKK_per_kWh[24]`, `pv_hourly_profile_ratio[24]` (common to every PV system), `reference_load_capacity_factor[24]` (common to the four loads; the reference load is this factor x `max_load_KWh_per_hour`) |

`d1` and `d2` are the two days of Assignment 1; `d3`-`d7` are constructed from them. `load_community(..., day="d3")`
writes a day's profiles into the Assignment 1 fields; `scenario_generation.day_data` does the same on the raw
dictionaries, for your own loader. The "next day" of `d7` is `d1`.

#### `params_community_<name>.json` - a community (Assignment 1 case-file format)

| Key | Type | Content |
|---|---|---|
| `community_id`, `description` | str | |
| `consumers[]` | list of 16 | `consumer_id` (`C<k>`, `C<k>_PV`, `C<k>_B`, `C<k>_PVB`, k = 1..4), `connection_bus` (`"Bus1"` for every member: they share the meter), `list_appliances` (IDs from the catalogue: optionally `PV_01_S`, exactly one load `FL_L<k>`, optionally `BAT_01_S`) |
| `hyperparameters` | `null` | |

One file is shipped (`base`, Section 4.1). You may add your own `params_community_<name>.json` in the same format and load it with `load_community("<name>")`.

#### `dso_contract_params.json` - the capacity limitation contract

| Key | Type | Content |
|---|---|---|
| `contract_id`, `description`, `connection_point_bus` | str | |
| `tariff_discount_ratio` | float | beta = 0.75: the contract holder pays (1 - beta) x the tariffs of `bus_params.json` on its metered import and export |
| `penalty_DKK_per_kWh` | float | alpha = 10: per kWh imported above the cap in an hour |
| `capacity_limit_kW[24]` | list | the base cap: day `d1`, constant over the hours (9.4 kW) |
| `capacity_limit_rule` | str | cap = f x E / 24 in every hour (a feeder capacity), E = daily import of the reference model R on the day, f the energy factor; scale the constant to vary the tightness |
| `capacity_limit_daily_energy_factor` | float | f = 1.3 |
| `capacity_limit_daily_energy_kWh` | float | f x E on `d1` |
| `export_capacity_limit_kW` | `null` | no export cap |
| `capacity_limits_by_day_kW.<d>` | list | the cap of every day `d1`-`d7` (24 equal values) |
| `reference_model_R_by_day.<d>` | dict | `daily_import_kWh`, `peak_import_kW`, `cost_DKK`, `exceedance_kWh` of the reference model R (members alone, no contract) - to check your model R |
| `individual_contracts.rule` | str | model I: cap_{i,t} = share_i x cap_t, share_i proportional to the member's net import in R on the day |
| `individual_contracts.net_import_in_R_kWh_d1` | dict | consumer_id -> kWh |
| `individual_contracts.share`, `.share_by_day.<d>` | dict | consumer_id -> share (day `d1`; every day) |
| `individual_contracts.individual_capacity_limit_kW_d1` | dict | consumer_id -> 24 values |
| `individual_contracts.alternative_split_rules` | dict | `capacity` (rule text, `max_import_capacity_kW` and `share` per member), `peak`, `energy_gross`, `hourly` (rule texts) |

The shares of the file are those of the base community; for a member-mix variant R changes, so the loader falls back on
the capacity rule (`ContractData.share_rule == "capacity"`) - recompute the net-import shares with your own model R if
you keep the base rule.

#### `preference_uncertainty_params.json` - Question 3

The reference profile of every load is uncertain (the base study), and its disutility slope can be made uncertain as a variation. Each
uncertain quantity is driven by **one scaling parameter theta** per member, drawn from a scaled Beta distribution:

    theta ~ lo + (hi - lo) x Beta(a, b),    a = kappa (mean - lo) / (hi - lo),    b = kappa - a

- `lo`, `hi`: hard bounds, never violated (no clipping);
- `mean`: where the scenarios are centred (1 = the base case; another value shifts them);
- `kappa`: concentration, i.e. how uncertain: Var theta = (hi - lo)^2 mu (1 - mu) / (kappa + 1) with mu = (mean - lo)/(hi - lo);
  kappa -> infinity is deterministic, kappa = 2 with the mean at the midpoint is Uniform(lo, hi), kappa < 2 is U-shaped.
  The code computes a and b (`BetaRule.ab`); check them when you tune - a or b below 1 piles density at a bound;
- `n_scenarios`: 1 means the quantity is not uncertain in the experiment (its single scenario is the base value, theta = 1).

| Key | Quantity | Rule | Defaults (base = Uniform) |
|---|---|---|---|
| `quantities.profile` | `reference_load_capacity_factor` rho_t | rho_t ^ theta, one theta per member for all hours (keeps 0 and 1 fixed, stays in [0, 1]); the daily minimum follows: `min_total_energy_per_day_kWh` = max_load x sum_t rho_t^theta in every scenario | 5 scenarios, [0.8, 1.2], mean 1, kappa 2 |
| `quantities.cL` | `linear_disutility_DKK_per_kWh` | value x theta (a variation: not uncertain in the base study) | 1 scenario; when uncertain [0.6, 1.4], mean 1, kappa 2 |
| `daily_minimum_rule` | the rule above, in words | | |
| `per_consumer` | overrides `{quantity: {consumer_id: {...}}}` of any hyper-parameter | | empty |
| `merging` | how independent draws become joint scenarios: joint scenario s takes scenario s of every uncertain (quantity, member) pair (`aligned`; the code also offers `random` and `product`) | | `aligned` |
| `scenarios` | in-sample sizes to study, out-of-sample size, seed policy | | 5 and 10, 100 |

Code (`src/scenario_generation.py`): `rules_to_spec(rules, consumer_ids)` -> `{quantity: {consumer_id: BetaRule}}`;
`set_rule(spec, quantity, consumer_id or None, **hyper-parameters)`; `draw_scaling_scenarios(spec, seed)` -> independent
scenarios of theta per quantity and per member (each pair has its own random stream, so changing one pair's `n_scenarios`
does not change the others' draws); `merge_scenarios(app, community, scaling, mode="aligned")` -> joint scenarios,
each with `index[(quantity, consumer_id)]` (which independent scenario it took), `theta[quantity][consumer_id]` and
`members[consumer_id] -> {appliance_id: scaled appliance dict}`; `draw_preference_scenarios(app, community, rules, n, seed,
quantities)` does the three steps in one call with the file's hyper-parameters; `expected_preference_scenario` is the
baseline (theta = 1 everywhere).

#### Figures

`community_base_case.png/.svg`, `setup_R.png/.svg`, `setup_I.png/.svg`: Figures 1-3 of the assignment (schematic); `fig_q3_scenarios` (.png/.svg): Figure 4, the scenario generation of Question 3.

### 4.3 Variations of the base case

Every sensitivity analysis is a variation of the base case, built *in code* from the loaded objects. The data files are
never edited, so that base-case results are on the data as provided and comparable across groups. Table 11 of the
assignment gives the same list with the rules that keep a variation consistent.

| Dimension | What to change | Rules |
|---|---|---|
| a) Member mix | After `load_community("base")`, edit `com.members`: drop or duplicate `InputData` objects (new `consumer_id` for a copy); change the load slope `linear_disutility` (0.25 to 2.0); remove a PV system (`pv_max_kW = 0`, `pv_available` zero) or a battery (`battery_*` = `None`), or add them with the catalogue values. Or write your own `params_community_<name>.json` (Section 4.2) and load it by name. | One connection point. Recompute the reference import `E^R`, the cap (`f x E^R`, same profile shape) and the shares `kappa_i` from your own model R for the new mix: the loader's shares for a non-base community (`share_rule = "capacity"`) are a placeholder. Name the mix and state what changed. Not required by any question. |
| b) Daily conditions | `load_community("base", day="d3")`, `d1`-`d7`: prices, PV availability, reference profiles and daily minimum, and the cap of that day, all together. | Never combine the prices of one day with the PV or the cap of another. `d1` and `d2` are the Assignment 1 days. |
| c) Contract | `com.contract.tariff_discount_ratio` (beta), `.penalty_DKK_per_kWh` (alpha), `.export_capacity_limit_kW`. Cap tightness: multiply `.capacity_limit_kW` by `f'/1.3`; a time-varying cap profile is a variation of your own. Split rule of the individual contracts: recompute `.share` from your model R with another rule of `dso_contract_params.json / individual_contracts / alternative_split_rules` (peak, gross energy, hourly, capacity) and `.individual_capacity_limit_kW = kappa_i x cap`. | Shares sum to one. Compare I and C under the same contract. Name the benchmark by its split rule. |
| d) Members' parameters | On each `InputData`: `linear_disutility` (one factor for all members keeps the ordering of the slopes); `max_hourly_deviation_kWh` (recompute `load_lower_kWh` / `load_upper_kWh`); `min_daily_energy_kWh` as a ratio of `reference_load.sum()`; `pv_max_kW` (rescale `pv_available`); `battery_capacity_kWh` (scale `battery_max_charge_kW` / `battery_max_discharge_kW` with it). | Keep `reference_load <= load_max_kWh`. A daily minimum above the reference energy forces consumption beyond the preferred profile: say so if intended. Change the same parameter for all members unless heterogeneity is the point. |
| e) Model variations | Switches of your model class (battery end-of-day; cap as hard constraint or penalty; Question 2 objective, requirements, hard or soft, price bound and regularization; Question 3 cap treatment, requirements per scenario or in expectation, risk measure). | One switch at a time, on the same data. Name the variant with a superscript. |
| f) Uncertainty, Question 3 | `sg.set_rule(spec, quantity, consumer_id, n_scenarios=..., lo=..., hi=..., mean=..., kappa=...)` for `"profile"` (the base study) or `"cL"` (the disutility slope uncertain instead, or as well); in-sample `N`, out-of-sample size, seeds. | Same out-of-sample set and common random numbers across the models compared. Seeds reported. |

Write each variation as a small function that returns a modified copy (`with_discount(com, 0.25)`, `without_batteries(com)`),
so that every variant is reproducible from a name and a value, and run your model class over the variants as named
configurations with outputs saved under `results/`. If you add appliances, communities or scenarios, follow the same
file structures and document them here (file, fields, units, seeds).

## 5. What is expected of your code

As in Assignment 1: keep data loading, model building, solving and plotting separate; document every function you add
(a short docstring with inputs, outputs and units); make each experiment of the report runnable with a single command
and save its outputs under `results/`; fix and report the seeds of every scenario set; and commit regularly with
meaningful messages - the git history is also a record of everyone's contribution. The graders should be able to open
the code, follow this README, and reproduce every number and figure of the report.

## 6. Reproducing the results of the report

Every command runs from the repository root and writes its tables (`.csv`) and figures (`.png`) under `results/`.

### Question 1 - models R, I and C (`src/q1/`)

| Command | What it does |
|---|---|
| `python -m src.q1.model_R_I` | Model R on the base case, checked against the reference values of `dso_contract_params.json` |
| `python -m src.q1.model_C` | Model C on the base case; checks: limit case = R, C <= sum of I, no simultaneous import/export, R, I and C are LPs |
| `python -m src.q1.base_case` | `results/q1/base/`: Table 1 (R vs I vs C), Table 2 (settlement of C and the manager's budget), hourly import figure, the other numbers quoted in the text |
| `python -m src.q1.sensitivity` | `results/q1/sensitivity/`: R, I and C for 132 contracts, discount beta in [0, 1] x cap factor f in [0.9, 4]; DSO table; break-even table; heat map; penalty sweep (~1 min) |

Files of Question 1 (`results/q1/`):

| File | Content |
|---|---|
| `base/base_summary.csv` | Table 1: community cost and its parts, import, peak, exceedance and hours above the cap, for R, I and C |
| `base/settlement_by_type.csv` | Table 2: gain of every household in C against R and against I (DKK/day), by load slope x assets |
| `base/budget.csv` | the manager's budget in C: collected, paid to the DSO, surplus, congestion rent |
| `base/fig_q1_hourly_import.png/.pdf` | import at the meter, hour by hour (t = 0..23), under R, I and C against the cap |
| `base/text_numbers.csv` | the other numbers quoted in Sections 1.c and 1.e: load moved per slope class, hours above the cap, penalised households, energy passed between households, cap value paid per household, amount needed for every household to gain |
| `sensitivity/sensitivity.csv` | one row per contract (beta, f): cost, gain vs R, exceedance, peak and DSO revenue change of R, I and C |
| `sensitivity/dso_table.csv` | DSO view at the base contract: revenue change vs R and cost per kWh of congestion removed |
| `sensitivity/fig_q1_gain_map.png/.pdf` | heat map of the community gain vs R over beta x f, for C and I (black line: break-even) |
| `sensitivity/break_even.csv` | per cap factor f: smallest discount at which C and I pay, and the DSO's cost per kWh removed under C at that discount |
| `sensitivity/penalty.csv` | R, I and C at the base discount and cap for penalties alpha in {0, 1, 2, 3, 4, 5, 10, 20} DKK/kWh |

### Question 2 - dynamic pricing DP (`src/q2/model_DP.py`, `src/q2/run_q2.py`)

| Command | Output (`results/q2/...`) |
|---|---|
| `python -m src.q2.model_DP cap BB` | console: cost, budget, IR and the validation checks of the named variants |
| `python -m src.q2.run_q2 base` | `base/`: base case, three-step study (cap -> +BB -> +IR), per-member impact, indifferent member-hours, checks |
| `python -m src.q2.run_q2 sweep` | `sweep_cap/`: the same requirements along the cap tightness f in {1.0, 1.15, 1.2, 1.3, 1.4, 1.5, 1.8, 2, 2.5, 3, 4, 4.5, 5, 6, 7} (cap binding up to f = 6.0, slack above) |
| `python -m src.q2.run_q2 all` | both |

Options of `run_q2`:

| Option | Effect |
|---|---|
| `--time-limit S` | seconds per solve stage (IR gap, welfare, price selection); default 300 |
| `--fast` | all cores at normal priority; without it, Gurobi uses `--threads` (default 1) at low priority |
| `--variants ...`, `--f ...` | only these DP variants / cap factors |
| `--out DIR` | write to `DIR` instead of `results/q2/` (used to rerun single points without overwriting) |

The IR variants are MILPs that do not always close their gap, so the results depend on the time limit. Every number
and figure of the report is reproduced by these two commands (900 s per solve stage, all cores):

```
python -m src.q2.run_q2 base  --fast --time-limit 900     # base case and three-step study, ~3 h
python -m src.q2.run_q2 sweep --fast --time-limit 900     # cap sweep, 15 values of f, ~7 h
```

Gurobi is deterministic for a given machine and thread count; on another machine a time-limited solve may stop at a
different incumbent, which is why the MIP gap of every solve is reported in the `welfare_mip_gap` column. (The sweep
in `results/` was computed in parts with `--f ... --out <dir>` and merged; every part used the settings above, except
the points f = 1.3, 1.5 that ran at 300 s and match the 900 s base case or have a closed gap.)

Files of `run_q2 base` (`results/q2/base/`):

| File | Content |
|---|---|
| `summary.csv` | one row per model (R, I, C, DP variants): cost, loss vs C, value recovered vs R, exceedance, peak, budget surplus, members worse off than I / R, IR gap and blocking members, solve time, binaries, MIP gap |
| `members.csv` | one row per model and member: cost, payment, gain vs I and vs R, IR gap |
| `prices.csv`, `imports.csv` | hourly (t = 0..23): day-ahead and discounted meter prices, duals of C (lambda, gamma), posted prices of every variant; import at the meter |
| `prices_per_member_BB_IR_min_disc.csv` | the per-member prices of `BB_IR_min_disc` |
| `indifference.csv` | member-hours where the best response is not unique at the posted prices (load, PV, battery) |
| `checks.csv` | per variant: strong-duality and complementarity residuals, largest multiplier vs M_D, fictitious exceedance, simultaneous import/export, best-response gap |
| `fig_q2_prices_cap.png` | base case: posted prices of `cap` against the duals of C, and the import against the cap and against the no-contract import R (shaded: hours where the cap binds in C) |
| `fig_q2_indifference.png` | base case: indifferent member-hours of `cap` |
| `fig_q2_prices.png` | three-step study: posted prices and import of `cap`, `BB`, `BB_IR_min` |
| `fig_q2_steps.png` | three-step study: welfare loss, budget surplus, members worse off than I / R, per variant |
| `fig_q2_members.png` | three-step study: heat map of each member's gain vs its IR benchmark min(R, I), per model |
| `fig_q2_prices_per_member.png` | per-member prices of `BB_IR_min_disc` minus the duals of C, per member and hour |

Files of `run_q2 sweep` (`results/q2/sweep_cap/`): `sweep.csv` (the `summary.csv` columns for every f) and
`fig_q2_sweep_cap.png` (welfare loss vs C, IR gap and number of blocking members against f; marked: the break-even
f* where C = sum_i min(R_i, I_i), the base case, and the slack-cap regime).

DP variants (`DPModel(com, variant)`): `cap`, `BB` (budget balance), `BB_IR_min` / `BB_IR_R` / `BB_IR_I` (individual
rationality against the best stand-alone option min(R, I), against R, against I), `BB_IR_min_disc` (per-member prices).
Every IR variant has one slack per member, minimized first: IR holds exactly when the total slack is 0, and the members
with a positive gap block it. No random numbers are drawn in Questions 1-2.

### Question 3 - stochastic pricing SDP (`src/q3/`)

| File | Content |
|---|---|
| `scenarios.py` | draws the scenario sets with `src/scenario_generation.py` and turns each scenario into 16 member `InputData` copies |
| `model_SDP.py` | the stochastic pricing MILP (one posted price per hour for all scenarios, every member's KKT conditions in every scenario) |
| `evaluation.py` | evaluates posted prices and rebates on a scenario set (each member's best response, model C as tie-breaker) |
| `experiments.py` | one function per experiment of the report |
| `plots.py` | the figures of the report |

The code uses the Question 1 classes (`src/q1/consumer.py`, `src/q1/model_C.py`, `src/q1/model_R_I.py`).

**Figures only.** Every table and result file of the report is committed under `results/q3/`, so the figures rebuild in
a few seconds without solving anything:

```bash
python -m src.q3.plots                       # results/q3/figures/fig_q3_*.png (and .pdf)
```

**Everything.** Run from the repository root, in this order. Each command overwrites its own files in `results/q3/`
(`git diff results/q3` then shows what changed). Times are those of the test machine (Intel Core i5-1135G7, 4 cores /
8 threads, Python 3.14, Gurobi 13.0.3 with the academic licence); a full rerun takes about 2.5 h, mostly in the three
studies that run into their time limit.

| Command | What it does | Output (`results/q3/`) | Time | Report |
|---|---|---|---|---|
| `python -m src.q3.scenarios` | draws, checks and saves the in-sample and out-of-sample sets | `data/q3_scenarios/*.json` | 5 s | |
| `python -m src.q3.model_SDP` | validation of the model: 8 checks (N = 1 against model C, three identical copies, each member's cost against its own LP, evaluator against the MILP, a larger big-M, ...) | console | 17 s | |
| `python -m src.q3.experiments references` | stand-alone costs R and perfect-information costs of the 100 out-of-sample days (cache, computed by every command when missing) | `oos_references_base.npz` | 25 s | |
| `python -m src.q3.experiments step1` | the deterministic prices `DP^det` on the 100 unseen days (optimistic; pessimistic on the first 20) | `step1.csv`, `step1_oos_optimistic.csv`, `step1_oos20_pessimistic.csv`, `step1_prices.json` | 33 s | Deterministic Baseline |
| `python -m src.q3.experiments models` | `DP^det` and the six stochastic models side by side, N = 10 | `models.csv`, `models_oos_<model>.csv`, `models_prices.json` | 33 min | Stochastic Models In and Out of Sample |
| `python -m src.q3.experiments jumps` | realized hourly import at the `SDP^E` prices on the 100 unseen days (reads `models_prices.json`) | `jumps.csv`, console | 21 s | same section, "Why the realized import jumps" |
| `python -m src.q3.experiments nstudy` | `SDP^E` for N = 1, 2, 5, 10, 15, 20 (seed 1, nested) and N = 2, 5, 10, 15 (seed 2) | `nstudy.csv` | 6 min | Accuracy against Performance |
| `python -m src.q3.experiments epsstudy` | `SDP^E`, `SDP^All`, eps = 0.1, 0.2, 0.3, 0.5 for the chance constraints and 0.1-1.0 for the CVaR constraints, chi = 0.25, 0.5, 0.75, 1.0 for the CVaR objective, N = 10 | `epsstudy.csv` | 42 min | Protection Level eps of IR and BB |
| `python -m src.q3.experiments capstudy` | the cap as a requirement: in every scenario, or as a chance constraint with eps = 0.1, 0.2, 0.3; alpha = 2, 4, 10 | `capstudy.csv` | 48 min | The Cap as a Requirement |
| `python -m src.q3.experiments penalty` | `DP^det` against `SDP^E` (N = 10) for alpha = 2, 5, 10, 20 DKK/kWh | `penalty.csv` | 5 min | Value of Modelling the Uncertainty |
| `python -m src.q3.experiments uncertainty` | the same for theta ~ U(1 - w, 1 + w), w = 0.1, 0.2, 0.3 | `uncertainty.csv` | 4 min | Value of Modelling the Uncertainty |
| `python -m src.q3.experiments slope` | variation: the disutility slope c_L uncertain instead of the profile, theta ~ U(0.6, 1.4), N = 5 | `slope.csv` | 11 min | Value of Modelling the Uncertainty, "Uncertain slope" |
| `python -m src.q3.plots` | the figures below | `figures/` | 3 s | |

Figures (`results/q3/figures/`, the `.png` files are committed):

| Figure | Data | Report |
|---|---|---|
| `fig_q3_step1` | `step1_oos_optimistic.csv`, `models_oos_SDP^E.csv`, `data/weekly_profiles.json` | Deterministic Baseline |
| `fig_q3_models_ecdf` | `models_oos_<model>.csv` | Stochastic Models In and Out of Sample |
| `fig_q3_nstudy` | `nstudy.csv` | Accuracy against Performance |
| `fig_q3_eps_frontier` | `epsstudy.csv` | Protection Level eps of IR and BB |
| `fig_q3_value` | `penalty.csv`, `uncertainty.csv` | Value of Modelling the Uncertainty |
| `fig_q3_cap` | `capstudy.csv` | not in the report (the study is a table there) |

**Scenarios and seeds.** Only the reference profile is uncertain in the base study: rho_t^theta with one theta per member,
theta ~ 0.8 + 0.4 Beta(1, 1) = U(0.8, 1.2) (`preference_uncertainty_params.json`: kappa = 2, mean 1), aligned merging, day
`d1`; the daily minimum follows the profile. In-sample sets: seed 1 (nested: the first N scenarios of a draw of 20 are the
N-scenario draw) and seed 2 (an independent second draw, for cross-validation). Out-of-sample set: 100 days, seed 999, the
same for every model. N = 1 is the expected scenario (theta = 1): `DP^det` is the same model solved on that one scenario.
The experiments redraw the sets from the seeds; `data/q3_scenarios/` (`in_sample_seed1_N20.json`,
`in_sample_seed2_N20.json`, `out_of_sample_seed999_N100.json`) records them: `seed`, `n` and per scenario `id`,
`probability`, `theta` (per quantity and member), `reference_load_kWh` (24 values per member), `min_daily_energy_kWh`,
`linear_disutility` (DKK/kWh).

**Models** (`MODELS` in `experiments.py`, options of `solve_sdp` in `model_SDP.py`): `SDP^E` (expected cost, BB and IR in
expectation); `SDP^CC` (BB and IR as chance constraints, eps = 0.1); `SDP^CVaR` (as CVaR constraints, eps = 0.2); `SDP^All`
(in every scenario); `SDP^CVaR-obj` ((1 - chi) E + chi CVaR_0.2 of the regret, chi = 0.5) and `SDP^CVaR-obj-cost` (the
same on the cost). The strict styles are elastic (a violation costs 100 DKK per DKK) and start from the `SDP^E` solution.

**Solver settings and what may differ on another machine.** MIP gap 1e-3 (1e-4 for N = 1); time limit 600 s, 900 s in
`nstudy`, 300 s in `epsstudy` and `capstudy`; no thread limit (Gurobi used all 8 threads). These runs stop at the time
limit (`status` 9 in the csv, the remaining gap in `gap`): `SDP^CVaR-obj`, `SDP^CVaR` and `SDP^All` in `models`; `SDP^All`,
`SDP^CVaR` with eps = 0.1-0.3 and `SDP^CVaR-obj` with chi = 0.5-1.0 in `epsstudy`; every cap run at alpha = 2 and 4 in
`capstudy`; `SDP^E` in `slope`. On a slower or faster machine their incumbents, and so their numbers, can differ slightly;
every other run is solved to the gap and reproduces exactly (`step1` and `nstudy` were rerun and matched the committed
files exactly).

**Result files.** `<experiment>.csv`: one row per model run with the solve (`time`, `binaries`, `status`, `gap`,
`objective`, `rebates`, `max_dual`, ...), the in-sample targets `in_*` and the out-of-sample results `out_*` (`cost_mean`,
`regret_mean`, `exceed_freq`, `deficit_freq`, `ir_freq_member`, ...; DKK/day, kWh/day, shares of days).
`models_oos_<model>.csv`, `step1_oos_*.csv`: one row per unseen day (cost and its parts, perfect-information cost `PI`,
`regret`, exceedance `exc_1`-`exc_24`, budget `B`, BB loss, IR loss `ir_<member>`); `jumps.csv`: import `P_imp_1`-`P_imp_24`
per unseen day. Hour columns are numbered 1-24 (= hours 0-23 of the data). `*_prices.json`: posted prices x (24, DKK/kWh)
and rebates r (16, DKK/day) of every model. `oos_references_*.npz`: the cache of R and PI (git-ignored, recomputed when
missing).
