"""Question 3 - evaluation of posted prices x and rebates r on a scenario set (in-sample or out-of-sample).

In every scenario each member plays a best response to x (its own LP); among the best responses, ties are broken for
the community ("optimistic", as the MILP does) or against it ("pessimistic", a stress test).
"""
import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB

from src.q1.consumer import FlexibleConsumer
from src.q1.model_C import CommunityModel
from src.q3.scenarios import with_members

TOL = 1e-6
VIOL = 1e-4


def best_response_costs(members, x):
    out = []
    for d in members:
        c = FlexibleConsumer(d, prices=x)
        c.solve()
        out.append(c.m.ObjVal)
    return np.array(out)


def realize(com, members, x, rule="optimistic"):
    """What happens in one scenario at the posted prices x: the community's cost and its parts, the meter, every member's cost D_i."""
    D = best_response_costs(members, x)
    cm = CommunityModel(with_members(com, members))
    m, T = cm.m, cm.T
    for c, Di in zip(cm.members, D):
        m.addConstr(gp.quicksum(x[t] * (c.p_im[t] - c.p_ex[t]) for t in T) + c.C + c.D <= Di + TOL)
    if rule == "pessimistic":
        cap, M = com.contract.capacity_limit_kW, 60.0
        y, v = m.addVars(T, vtype=GRB.BINARY), m.addVars(T, vtype=GRB.BINARY)
        m.addConstrs(cm.P_imp[t] <= M * y[t] for t in T)
        m.addConstrs(cm.P_exp[t] <= M * (1 - y[t]) for t in T)
        m.addConstrs(cm.E[t] <= cm.P_imp[t] - cap[t] + M * (1 - v[t]) for t in T)
        m.addConstrs(cm.E[t] <= M * v[t] for t in T)
        m.ModelSense = GRB.MAXIMIZE
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        raise RuntimeError(f"evaluation: Gurobi status {m.Status}")
    k = com.contract
    P_imp = np.array([cm.P_imp[t].X for t in T])
    P_exp = np.array([cm.P_exp[t].X for t in T])
    E = np.array([cm.E[t].X for t in T])
    p = com.energy_price
    return dict(cost=m.ObjVal, D=D,
                energy=float(p @ (P_imp - P_exp)),
                tariffs=float((1 - k.tariff_discount_ratio) * (com.import_tariff * P_imp.sum() + com.export_tariff * P_exp.sum())),
                penalty=float(k.penalty_DKK_per_kWh * E.sum()),
                pv=sum(c.C.getValue() for c in cm.members),
                disutility=sum(c.D.getValue() for c in cm.members),
                P_imp=P_imp, exceed=E)


def references(com, scenarios):
    """Per scenario: stand-alone costs R_i (model R) and the cost of central dispatch with perfect information (model C)."""
    from src.q3.model_SDP import stand_alone_costs
    R = stand_alone_costs(com, scenarios)
    PI = np.array([CommunityModel(with_members(com, s["members"])).solve()[0]["total"] for s in scenarios])
    return R, PI


def evaluate(com, scenarios, x, r, R, PI, rule="optimistic"):
    """One row per scenario: cost and parts, regret against PI, exceedance, budget B, BB loss and IR losses."""
    rows = []
    for n, s in enumerate(scenarios):
        o = realize(com, s["members"], x, rule)
        B = o["D"].sum() - o["cost"]
        row = dict(scenario=s["id"], cost=o["cost"], energy=o["energy"], tariffs=o["tariffs"], penalty=o["penalty"],
                   pv=o["pv"], disutility=o["disutility"], PI=PI[n], regret=o["cost"] - PI[n], R_total=R[n].sum(),
                   exceed_kWh=o["exceed"].sum(), peak_kW=o["P_imp"].max(), B=B, bb_loss=r.sum() - B)
        for i, d in enumerate(s["members"]):
            row[f"ir_{d.consumer_id}"] = o["D"][i] - R[n, i] - r[i]
        for t in range(24):
            row[f"exc_{t + 1}"] = o["exceed"][t]
        rows.append(row)
    return pd.DataFrame(rows)


def cvar(values, level):
    v = np.sort(np.asarray(values))[::-1]
    k = max(1, int(np.ceil(level * len(v) - 1e-9)))
    return v[:k].mean()


def summarize(df):
    """The metrics reported side by side for every model."""
    ir = df[[c for c in df.columns if c.startswith("ir_")]].to_numpy()
    return dict(
        cost_mean=df["cost"].mean(), cost_q95=df["cost"].quantile(0.95), cost_cvar05=cvar(df["cost"], 0.05),
        regret_mean=df["regret"].mean(), regret_cvar05=cvar(df["regret"], 0.05),
        energy=df["energy"].mean(), tariffs=df["tariffs"].mean(), penalty=df["penalty"].mean(), pv=df["pv"].mean(),
        disutility=df["disutility"].mean(),
        exceed_freq=(df["exceed_kWh"] > VIOL).mean(), exceed_mean=df["exceed_kWh"].mean(), exceed_max=df["exceed_kWh"].max(),
        B_mean=df["B"].mean(), deficit_freq=(df["bb_loss"] > VIOL).mean(), deficit_mean=df["bb_loss"].clip(lower=0).mean(),
        deficit_cvar05=max(0.0, cvar(df["bb_loss"], 0.05)),
        ir_freq_joint=(ir.max(axis=1) > VIOL).mean(), ir_freq_member=(ir > VIOL).mean(),
        ir_loss_mean=np.clip(ir, 0, None).sum(axis=1).mean(), ir_loss_worst=max(0.0, ir.max()),
    )
