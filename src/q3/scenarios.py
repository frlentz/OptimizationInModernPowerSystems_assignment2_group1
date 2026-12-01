"""Question 3 - scenario sets of the uncertain preferences, as lists of members (InputData) seen by each scenario.

    python -m src.q3.scenarios # draw the in-sample and out-of-sample sets, check them, save them to data/q3_scenarios/
"""

import copy
import dataclasses
import json

import numpy as np
from src import scenario_generation as sg
from src.data_loader import DATA_DIR, load_community

SCEN_DIR = DATA_DIR / 'q3_scenarios'
SEED_IN, SEED_IN_2, SEED_OUT = 1, 2, 999
N_OUT = 100

def scenario_members(com, joint):
    """Copies of the community's members with the reference profile, hourly bounds, daily minumum and slope of one joint scenario"""
    members = []
    for d in com.members:
        load = next(a for a in joint['members'][d.consumer_id].values() if 'load_id' in a)
        ref = d.load_max_kWh * np.array(load['reference_load_capacity_factor'])
        members.append(dataclasses.replace(d,
         reference_load=ref,
         load_lower_kWh=np.maximum(d.load_min_kWh, ref - d.max_hourly_deviation_kWh),
         load_upper_kWh=np.minimum(d.load_max_kWh, ref + d.max_hourly_deviation_kWh),
         min_daily_energy_kWh=float(load['min_total_energy_per_day_kWh']),
         linear_disutility=float(load['linear_disutility_DKK_per_kWh']),
         ))
    return members

def draw(com, n, seed, quantities=('profile',), ** rule):
    """n joint scenarios (n = 1: the expected parameters, theta = 1). rule: lo, hi, mean, kappa of the uncertain quantities."""
    raw = com.raw
    app, _ = sg.day_data(raw['appliance_params'], raw['bus_params'], raw['weekly_profiles'], com.day)
    rules = sg.load_json('preference_uncertainty_params.json')
    spec = sg.rules_to_spec(rules, com.member_ids)
    for q in quantities:
        sg.set_rule(spec, q, None, **rule)

    joint = sg.draw_preference_scenarios(app, raw['params'], rules, n=n, seed=seed, quantities=quantities, spec=spec)
    return [dict(id=s['id'], probability=s['probability'], theta=s['theta'], members=scenario_members(com, s)) for s in joint]

def with_members(com, members):
    """A copy of the community whose members are the ones of a scenario (for the Question 1 models)."""
    new = copy.copy(com)
    new.members = members
    return new

def check(scenarios, lo=0.8, hi=1.2):
    """Validation of a scenario set: theta in its bounds, mean of theta, daily minimum = reference energy."""
    theta = np.array([[s['theta']['profile'][d.consumer_id] for d in s['members']] for s in scenarios])
    e_gap = max(abs(d.min_daily_energy_kWh - d.reference_load.sum()) for s in scenarios for d in s['members'])
    energy = np.array([sum(d.reference_load.sum() for d in s['members']) for s in scenarios])
    return dict(theta_min=float(theta.min()), theta_max=float(theta.max()), theta_mean=float(theta.mean()),
                in_bounds=bool((theta >= lo).all() and (theta <= hi).all()), max_Emin_gap=float(e_gap),
                energy_mean=float(energy.mean()), energy_std=float(energy.std()))

def save(scenarios, name, seed):
    SCEN_DIR.mkdir(parents=True, exist_ok=True)
    out = dict(seed=seed, n=len(scenarios), scenarios=[dict(
        id=s["id"], probability=s["probability"], theta=s["theta"],
        reference_load_kWh={d.consumer_id: d.reference_load.round(6).tolist() for d in s["members"]},
        min_daily_energy_kWh={d.consumer_id: round(d.min_daily_energy_kWh, 6) for d in s["members"]},
        linear_disutility={d.consumer_id: d.linear_disutility for d in s["members"]}) for s in scenarios])
    with open(SCEN_DIR / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)

if __name__ == "__main__":
    com = load_community("base", day="d1")
    sets = {"in_sample_seed1_N20": (draw(com, 20, SEED_IN), SEED_IN),
            "in_sample_seed2_N20": (draw(com, 20, SEED_IN_2), SEED_IN_2),
            "out_of_sample_seed999_N100": (draw(com, N_OUT, SEED_OUT), SEED_OUT)}
    nested = all(np.allclose(a["members"][0].reference_load, b["members"][0].reference_load)
                 for a, b in zip(draw(com, 5, SEED_IN), sets["in_sample_seed1_N20"][0]))
    print("first 5 scenarios of N=20 = the N=5 draw (nested):", nested)
    for name, (scen, seed) in sets.items():
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in check(scen).items()})
        save(scen, name, seed)
    print("saved to", SCEN_DIR)