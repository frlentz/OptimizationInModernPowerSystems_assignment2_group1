"""Question 3 - the numerical experiments, one command each; every result is written to results/q3/.

    python -m src.q3.experiments references   # R and PI of the out-of-sample set (cached, used by all others)
    python -m src.q3.experiments step1        # Q2 prices (deterministic baseline) against 100 unseen profiles
    python -m src.q3.experiments models       # the stochastic models side by side, in- and out-of-sample (N = 10)
    python -m src.q3.experiments nstudy       # accuracy against performance: N = 1 ... 20, nested, two seeds
    python -m src.q3.experiments epsstudy     # protection level eps (chance and CVaR constraints) and chi (CVaR objective)
    python -m src.q3.experiments penalty      # value of the stochastic model against the penalty alpha
    python -m src.q3.experiments slope        # variation: uncertain disutility slope instead of the profile
    python -m src.q3.experiments capstudy     # variation: the cap in every scenario or as a chance constraint (alpha 2, 4, 10)
    python -m src.q3.experiments uncertainty  # variation: width of the uncertainty, theta ~ U(1 - w, 1 + w)
    python -m src.q3.experiments jumps        # realized hourly import at the SDP^E prices: why it jumps between days
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from src.data_loader import ROOT_DIR, load_community
from src.q1.contract import with_contract
from src.q3.evaluation import evaluate, realize, references, summarize
from src.q3.model_SDP import solve_sdp, stand_alone_costs
from src.q3.scenarios import N_OUT, SEED_IN, SEED_IN_2, SEED_OUT, draw

OUT = ROOT_DIR / "results" / "q3"

MODELS = {
    "SDP^E": dict(),
    "SDP^CVaR-obj": dict(objective="cvar", chi=0.5, nu=0.2, risk="regret"),
    "SDP^CVaR-obj-cost": dict(objective="cvar", chi=0.5, nu=0.2),
    "SDP^CC": dict(bb="cc", ir="cc", eps=0.1),
    "SDP^CVaR": dict(bb="cvar", ir="cvar", eps=0.2),
    "SDP^All": dict(bb="all", ir="all"),
}


def setup(alpha=None):
    com = load_community("base", day="d1")
    if alpha is not None:
        com = with_contract(com, alpha=alpha)
    return com


def oos_references(com, tag="base", **rule):
    path = OUT / f"oos_references_{tag}.npz"
    oos = draw(com, N_OUT, SEED_OUT, **rule)
    if path.exists():
        z = np.load(path)
        return oos, z["R"], z["PI"]
    OUT.mkdir(parents=True, exist_ok=True)
    R, PI = references(com, oos)
    np.savez(path, R=R, PI=PI)
    return oos, R, PI


def run(com, name, scen, R_in, oos, R_out, PI_out, x0=None, bins=None, **options):
    """Solve one model on the in-sample set, evaluate it in-sample (target) and out-of-sample (achieved)."""
    _, PI_in = references(com, scen)
    if options.pop("risk", None) == "regret":
        options["risk_ref"] = PI_in
    sol = solve_sdp(com, scen, R=R_in, x0=x0, bins=bins, **options)
    row = dict(model=name, N=len(scen), time=sol["time"], binaries=sol["binaries"], variables=sol["variables"],
               constraints=sol["constraints"], status=sol["status"])
    if sol["solutions"] == 0:
        return row, sol, None
    row.update(gap=sol["gap"], objective=sol["objective"], violation=sol["violation"], violation_cap=sol["violation_cap"], rebates=sol["r"].sum(),
               margin=sol["margin"], max_dual=sol["max_dual"])
    ins = evaluate(com, scen, sol["x"], sol["r"], sol["R"], PI_in)
    out = evaluate(com, oos, sol["x"], sol["r"], R_out, PI_out)
    row["check_in_sample"] = float(np.abs(ins["cost"].to_numpy() - sol["cost"]).max())
    row.update({f"in_{k}": v for k, v in summarize(ins).items()})
    row.update({f"out_{k}": v for k, v in summarize(out).items()})
    return row, sol, out


def save(name, rows, sols=None):
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    if sols:
        with open(OUT / f"{name}_prices.json", "w") as f:
            json.dump({k: dict(x=s["x"].round(6).tolist(), r=s["r"].round(6).tolist()) for k, s in sols.items()}, f, indent=1)


def step1():
    com = setup()
    oos, R_out, PI_out = oos_references(com)
    base = draw(com, 1, 0)
    row, sol, out = run(com, "DP^det", base, None, oos, R_out, PI_out)
    out.to_csv(OUT / "step1_oos_optimistic.csv", index=False)
    pess = evaluate(com, oos[:20], sol["x"], sol["r"], R_out[:20], PI_out[:20], rule="pessimistic")
    pess.to_csv(OUT / "step1_oos20_pessimistic.csv", index=False)
    row.update({f"pess20_{k}": v for k, v in summarize(pess).items()})
    row.update({f"opt20_{k}": v for k, v in summarize(out.iloc[:20]).items()})
    save("step1", [row], {"DP^det": sol})
    print(pd.Series(row).to_string())


def models(N=10):
    com = setup()
    oos, R_out, PI_out = oos_references(com)
    scen = draw(com, N, SEED_IN)
    R_in = stand_alone_costs(com, scen)
    rows, sols = [], {}
    row, sols["DP^det"], out = run(com, "DP^det", draw(com, 1, 0), None, oos, R_out, PI_out)
    rows.append(row)
    out.to_csv(OUT / "models_oos_DP^det.csv", index=False)
    start = dict(x0=sols["DP^det"]["x"])
    for name, opt in MODELS.items():
        row, sols[name], out = run(com, name, scen, R_in, oos, R_out, PI_out, **start, **opt)
        if name == "SDP^E":
            start = dict(x0=sols[name]["x"], bins=sols[name]["bins"])
        rows.append(row)
        if out is not None:
            out.to_csv(OUT / f"models_oos_{name}.csv", index=False)
        print(name, {k: row.get(k) for k in ("time", "gap", "objective", "out_cost_mean", "out_exceed_freq", "out_ir_freq_member", "out_deficit_freq")})
    save("models", rows, {k: v for k, v in sols.items() if "x" in v})


def nstudy(sizes=(1, 2, 5, 10, 15, 20), seeds=(SEED_IN, SEED_IN_2)):
    com = setup()
    oos, R_out, PI_out = oos_references(com)
    rows, x0 = [], None
    for seed in seeds:
        for N in sizes:
            if seed != SEED_IN and N in (1, 20):
                continue
            scen = draw(com, N, seed)
            row, sol, _ = run(com, "SDP^E", scen, None, oos, R_out, PI_out, x0=x0, time_limit=900)
            row["seed"] = seed
            rows.append(row)
            if "x" in sol and N == 1:
                x0 = sol["x"]
            print(seed, N, {k: row.get(k) for k in ("time", "gap", "objective", "in_regret_mean", "out_regret_mean", "out_exceed_freq")})
            save("nstudy", rows)


def epsstudy(N=10, eps_values=(0.1, 0.2, 0.3, 0.5, 1.0), chi_values=(0.25, 0.5, 0.75, 1.0)):
    com = setup()
    oos, R_out, PI_out = oos_references(com)
    scen = draw(com, N, SEED_IN)
    R_in = stand_alone_costs(com, scen)
    start = dict(x0=solve_sdp(com, draw(com, 1, 0))["x"])
    rows = []
    jobs = [("SDP^E", dict(), None), ("SDP^All", dict(bb="all", ir="all"), 0.0)]
    jobs += [("SDP^CC", dict(bb="cc", ir="cc", eps=e), e) for e in eps_values if e < 1]
    jobs += [("SDP^CVaR", dict(bb="cvar", ir="cvar", eps=e), e) for e in eps_values]
    jobs += [("SDP^CVaR-obj", dict(objective="cvar", chi=c, nu=0.2, risk="regret"), c) for c in chi_values]
    for name, opt, level in jobs:
        row, sol, _ = run(com, name, scen, R_in, oos, R_out, PI_out, time_limit=300, **start, **opt)
        if name == "SDP^E":
            start = dict(x0=sol["x"], bins=sol["bins"])
        row["level"] = level
        rows.append(row)
        print(name, level, {k: row.get(k) for k in ("time", "gap", "objective", "rebates", "out_ir_freq_member", "out_deficit_freq")})
        save("epsstudy", rows)


def penalty(alphas=(2.0, 5.0, 10.0, 20.0), N=10):
    rows = []
    for a in alphas:
        com = setup(alpha=a)
        oos, R_out, PI_out = oos_references(com, tag=f"alpha{a:g}")
        scen = draw(com, N, SEED_IN)
        R_in = stand_alone_costs(com, scen)
        row_d, sol_d, _ = run(com, "DP^det", draw(com, 1, 0), None, oos, R_out, PI_out)
        row_s, _, _ = run(com, "SDP^E", scen, R_in, oos, R_out, PI_out, x0=sol_d["x"])
        for row in (row_d, row_s):
            row["alpha"] = a
            rows.append(row)
        print(a, row_d["out_cost_mean"], row_s["out_cost_mean"], row_d["out_exceed_freq"], row_s["out_exceed_freq"])
        save("penalty", rows)


def slope(N=5):
    """Variation: the disutility slope c^L uncertain instead of the profile, theta ~ U(0.6, 1.4)."""
    com = setup()
    oos = draw(com, N_OUT, SEED_OUT, quantities=("cL",))
    R_out, PI_out = references(com, oos)
    det = solve_sdp(com, draw(com, 1, 0))
    out = evaluate(com, oos, det["x"], det["r"], R_out, PI_out)
    rows = [dict(model="DP^det", N=1, **{f"out_{k}": v for k, v in summarize(out).items()})]
    scen = draw(com, N, SEED_IN, quantities=("cL",))
    row, _, _ = run(com, "SDP^E", scen, None, oos, R_out, PI_out, x0=det["x"])
    rows.append(row)
    save("slope", rows)
    print(pd.DataFrame(rows)[["model", "N", "out_cost_mean", "out_regret_mean", "out_exceed_freq", "out_exceed_mean"]
                             + [c for c in ("time", "gap", "status") if c in rows[-1]]].to_string())


def jumps(model="SDP^E"):
    """Realized hourly import of the community at the posted prices of one model, on the 100 unseen days."""
    com = setup()
    oos = draw(com, N_OUT, SEED_OUT)
    x = np.array(json.load(open(OUT / "models_prices.json"))[model]["x"])
    P = np.array([realize(com, s["members"], x)["P_imp"] for s in oos])
    E = np.array([sum(d.reference_load.sum() for d in s["members"]) for s in oos])
    pd.DataFrame(P, columns=[f"P_imp_{t}" for t in range(1, 25)]).assign(energy=E).to_csv(OUT / "jumps.csv", index=False)
    order = np.argsort(E)
    dE, dP = np.diff(E[order]), np.abs(np.diff(P[order], axis=0))
    print(f"community energy {E.min():.1f}-{E.max():.1f} kWh; neighbouring days differ by at most {dE.max():.2f} kWh")
    for t in range(24):
        if P[:, t].std() > 1e-6:
            print(f"hour {t + 1:2d}: import {P[:, t].min():5.2f}-{P[:, t].max():5.2f} kWh, {len(np.unique(P[:, t].round(1))):3d} levels, "
                  f"largest jump between neighbouring days {dP[:, t].max():5.2f} kWh")


def uncertainty(widths=(0.1, 0.2, 0.3), N=10):
    """Variation: how uncertain the members are, theta ~ U(1 - w, 1 + w); same seeds, so common random numbers."""
    com = setup()
    rows = []
    for w in widths:
        rule = dict(lo=1 - w, hi=1 + w)
        oos, R_out, PI_out = oos_references(com, tag=f"width{w:g}", **rule)
        scen = draw(com, N, SEED_IN, **rule)
        R_in = stand_alone_costs(com, scen)
        row_d, sol_d, _ = run(com, "DP^det", draw(com, 1, 0), None, oos, R_out, PI_out)
        row_s, _, _ = run(com, "SDP^E", scen, R_in, oos, R_out, PI_out, x0=sol_d["x"])
        for row in (row_d, row_s):
            row["width"] = w
            rows.append(row)
        print(w, row_d["out_cost_mean"], row_s["out_cost_mean"], row_d["out_exceed_freq"], row_s["out_exceed_freq"])
        save("uncertainty", rows)


def capstudy(alphas=(2.0, 4.0, 10.0), N=10, eps_values=(0.1, 0.2, 0.3)):
    """Variation: the cap as a requirement - in every scenario, or jointly over the hours in all but eps N scenarios."""
    rows = []
    for a in alphas:
        com = setup(alpha=a)
        oos, R_out, PI_out = oos_references(com, tag=f"alpha{a:g}")
        scen = draw(com, N, SEED_IN)
        R_in = stand_alone_costs(com, scen)
        start = dict(x0=solve_sdp(com, draw(com, 1, 0))["x"])
        jobs = [("SDP^E", dict(), None), ("SDP^cap,All", dict(cap="all"), 0.0)]
        jobs += [("SDP^cap,CC", dict(cap="cc", eps_cap=e), e) for e in eps_values]
        for name, opt, level in jobs:
            row, sol, _ = run(com, name, scen, R_in, oos, R_out, PI_out, time_limit=300, **start, **opt)
            if name == "SDP^E":
                start = dict(x0=sol["x"], bins=sol["bins"])
            row.update(alpha=a, level=level)
            rows.append(row)
            print(a, name, level, {k: row.get(k) for k in ("time", "gap", "in_cost_mean", "violation_cap", "in_exceed_freq",
                                                          "out_cost_mean", "out_exceed_freq", "out_exceed_mean")})
            save("capstudy", rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    what = sys.argv[1] if len(sys.argv) > 1 else "step1"
    if what == "references":
        oos_references(setup())
    else:
        globals()[what]()
    print(f"done in {time.time() - start:.0f} s")
