"""Question 3 - stochastic dynamic pricing SDP (MILP): one posted price x_t for all scenarios, every member's KKT
conditions in every scenario, one meter per scenario, and the requirements (BB, IR, cap) in a chosen style.

    objective   "mean"  E[Cost]                         "cvar"  (1 - chi) E[Cost] + chi CVaR_nu[Cost - risk_ref]
    bb, ir, cap "exp"   in expectation                  "all"   in every in-sample scenario
                "cc"    chance constraint (eps)         "cvar"  CVaR_eps of the loss <= 0          cap also "soft" (penalty only)
    Strict styles are elastic: a violation v >= 0 costs W_VIOL DKK per DKK (per kWh for the cap), so the model always has
    a solution and v = 0 at the optimum means the style is met (start it from the SDP^E regimes).

    python -m src.q3.model_SDP        # validation on the base case
"""
import time

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from src.q1.model_C import CommunityModel
from src.q1.model_R_I import solve_members
from src.q3.scenarios import with_members

T = range(1, 25)
R_MAX = 100.0
W_VIOL = 100.0


def require(m, loss, style, eps, big_M, name, slack=0.0):
    """loss[n] = affine expressions that must be <= slack together in scenario n (equiprobable scenarios)."""
    N = len(loss)
    if style == "exp":
        for k in range(len(loss[0])):
            m.addConstr(gp.quicksum(loss[n][k] for n in range(N)) <= N * slack, name=f"{name}_exp")
    elif style == "all":
        for n in range(N):
            for l in loss[n]:
                m.addConstr(l <= slack, name=f"{name}_all")
    elif style == "cc":
        z = m.addVars(N, vtype=GRB.BINARY, name=f"{name}_z")
        for n in range(N):
            for l in loss[n]:
                m.addConstr(l <= big_M * z[n] + slack, name=f"{name}_cc")
        m.addConstr(z.sum() <= int(np.floor(eps * N + 1e-9)), name=f"{name}_eps")
    elif style == "cvar":
        zeta = m.addVar(lb=-GRB.INFINITY, name=f"{name}_zeta")
        eta = m.addVars(N, name=f"{name}_eta")
        for n in range(N):
            for l in loss[n]:
                m.addConstr(eta[n] >= l - zeta, name=f"{name}_cvar")
        m.addConstr(zeta + eta.sum() / (eps * N) <= slack, name=f"{name}_cvar_bound")
    else:
        raise ValueError(style)


def require_members(m, loss, style, eps, joint, big_M, name, slack=0.0):
    """IR: one requirement on all members together (joint) or one per member (individual)."""
    if joint or style in ("exp", "all"):
        require(m, loss, style, eps, big_M, name, slack)
    else:
        for k in range(len(loss[0])):
            require(m, [[loss[n][k]] for n in range(len(loss))], style, eps, big_M, f"{name}{k}", slack)


def stand_alone_costs(com, scenarios):
    """R_i^n: every member's cost alone without contract (model R), in every scenario. Array (N, members)."""
    return np.array([solve_members(with_members(com, s["members"]))[0]["total"].to_numpy() for s in scenarios])


def meter_price(com):
    """r_t of Question 2: discounted import price in the hours the deterministic C imports, discounted export price otherwise."""
    _, meter, _, _ = CommunityModel(com).solve()
    k, p = com.contract, com.energy_price
    imp = p + (1 - k.tariff_discount_ratio) * com.import_tariff
    exp = p - (1 - k.tariff_discount_ratio) * com.export_tariff
    return np.where(meter["P_exp"].to_numpy() > 1e-6, exp, imp)


def allocate_rebates(gap, B, ir, bb, eps, joint, rebates=True):
    """Rebates for given prices: maximize the smallest margin t of the members under the same requirement styles."""
    N, I = gap.shape
    m = gp.Model("rebates")
    m.Params.OutputFlag = 0
    r = m.addVars(I, lb=-R_MAX if rebates else 0.0, ub=R_MAX if rebates else 0.0)
    t = m.addVar(lb=-GRB.INFINITY, ub=R_MAX)
    require_members(m, [[gap[n, i] - r[i] + t for i in range(I)] for n in range(N)], ir, eps, joint, 10 * R_MAX, "ir")
    require(m, [[r.sum() - B[n]] for n in range(N)], bb, eps, 50 * R_MAX, "bb")
    m.setObjective(t, GRB.MAXIMIZE)
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        return None, None
    return np.array([r[i].X for i in range(I)]), t.X


class StochasticPricingModel:

    def __init__(self, com, scenarios, R=None, objective="mean", chi=0.5, nu=0.2, risk_ref=None, bb="exp", ir="exp", ir_joint=True,
                 cap="soft", eps=0.2, eps_cap=None, rebates=True, x_ref=None, select=True, big_M=30.0,
                 time_limit=600, mip_gap=None, verbose=False):
        self.com, self.scen = com, scenarios
        self.N, self.I = len(scenarios), len(com.members)
        self.R = stand_alone_costs(com, scenarios) if R is None else np.asarray(R)
        self.opt = dict(objective=objective, chi=chi, nu=nu, bb=bb, ir=ir, ir_joint=ir_joint, cap=cap, eps=eps,
                        eps_cap=eps if eps_cap is None else eps_cap, rebates=rebates, select=select)
        self.x_ref = meter_price(com) if x_ref is None else np.asarray(x_ref)
        self.risk_ref = np.zeros(self.N) if risk_ref is None else np.asarray(risk_ref)
        self.M = big_M
        self.m = gp.Model("SDP")
        self.m.Params.OutputFlag = 1 if verbose else 0
        self.m.Params.TimeLimit = time_limit
        self.m.Params.MIPGap = (1e-4 if self.N == 1 else 1e-3) if mip_gap is None else mip_gap
        self.boxes, self.bins = [], []
        self.build()

    def box(self, reduced_cost, size, copies, M_a=None, M_b=None):
        """KKT of 0 <= y <= size with reduced cost a - b (a: lower, b: upper bound multiplier), big-M on both pairs.
        Returns the copies of y and b; the box's contribution to the member's optimal cost is -size * b."""
        m = self.m
        M_a = self.M if M_a is None else min(self.M, max(M_a, 0.0))
        M_b = self.M if M_b is None else min(self.M, max(M_b, 0.0))
        if size < 1e-9:
            return [0.0] * copies, 0.0
        a, b = m.addVar(ub=M_a), m.addVar(ub=M_b)
        z0, z1 = m.addVar(vtype=GRB.BINARY), m.addVar(vtype=GRB.BINARY)
        m.addConstr(reduced_cost == a - b)
        m.addConstr(a <= M_a * (1 - z0))
        m.addConstr(b <= M_b * z1)
        m.addConstr(z1 <= z0)
        y = [m.addVar(ub=size) for _ in range(copies)]
        for yk in y:
            m.addConstr(yk <= size * z0)
            m.addConstr(yk >= size * z1)
        self.boxes.append((a, b))
        self.bins += [z0, z1]
        return y, b

    def build(self):
        com, m, N, o = self.com, self.m, self.N, self.opt
        k = com.contract
        p = {t: com.energy_price[t - 1] for t in T}
        pi_imp = {t: p[t] + (1 - k.tariff_discount_ratio) * com.import_tariff for t in T}
        pi_exp = {t: p[t] - (1 - k.tariff_discount_ratio) * com.export_tariff for t in T}
        cap, alpha = {t: k.capacity_limit_kW[t - 1] for t in T}, k.penalty_DKK_per_kWh

        xl, xu = {t: pi_exp[t] for t in T}, {t: pi_imp[t] + alpha for t in T}
        XL, XU = min(xl.values()), max(xu.values())
        x = self.x = m.addVars(T, lb=xl, ub=xu, name="x")

        pv = next(d for d in com.members if d.has_pv)
        g, cost_pv = {}, 0
        for t in T:
            g[t], psi_up = self.box(pv.pv_marginal_cost - x[t], pv.pv_available[t - 1], N,
                                    pv.pv_marginal_cost - xl[t], xu[t] - pv.pv_marginal_cost)
            cost_pv -= pv.pv_available[t - 1] * psi_up
        bat = next(d for d in com.members if d.has_battery)
        eta_ch, eta_dis, S0 = bat.battery_charging_efficiency, bat.battery_discharging_efficiency, bat.battery_initial_soc_kWh
        omega = m.addVars(T, lb=-self.M, ub=self.M, name="omega")
        ch, dis, s, cost_bat = {}, {}, {}, S0 * (omega[1] - omega[24])
        for t in T:
            ch[t], chi_ch = self.box(x[t] + eta_ch * omega[t], bat.battery_max_charge_kW, N)
            dis[t], chi_dis = self.box(-x[t] - omega[t] / eta_dis, bat.battery_max_discharge_kW, N)
            cost_bat -= bat.battery_max_charge_kW * chi_ch + bat.battery_max_discharge_kW * chi_dis
            if t < 24:
                s[t], phi_up = self.box(-omega[t] + omega[t + 1], bat.battery_capacity_kWh, N)
                cost_bat -= bat.battery_capacity_kWh * phi_up
            else:
                s[t] = [S0] * N
            for n in range(N):
                before = s[t - 1][n] if t > 1 else S0
                m.addConstr(s[t][n] == before + eta_ch * ch[t][n] - dis[t][n] / eta_dis)
        n_pv = sum(d.has_pv for d in com.members)
        n_bat = sum(d.has_battery for d in com.members)

        self.D, self.own, self.cost, self.B, self.parts = {}, [], [], [], []
        self.P_imp, self.P_gt, self.load = {}, {}, {}
        for n, sc in enumerate(self.scen):
            load_tot, own_n = {t: 0 for t in T}, 0
            for i, d in enumerate(sc["members"]):
                ref, cL = d.reference_load, d.linear_disutility
                up = np.minimum(d.max_hourly_deviation_kWh, d.load_max_kWh - ref)
                down = np.minimum(d.max_hourly_deviation_kWh, ref - d.load_min_kWh)
                mu = m.addVar(lb=XL - cL, ub=XU + cL)
                d_pos, d_neg, saving = {}, {}, 0
                for t in T:
                    (d_pos[t],), sig_up = self.box(x[t] + cL - mu, up[t - 1], 1, xu[t] - XL + 2 * cL, XU - xl[t])
                    (d_neg[t],), sig_lo = self.box(-x[t] + cL + mu, down[t - 1], 1, XU + 2 * cL - xl[t], xu[t] - XL)
                    saving += up[t - 1] * sig_up + down[t - 1] * sig_lo
                m.addConstr(gp.quicksum(d_pos[t] - d_neg[t] for t in T) == 0)
                self.load[n, i] = {t: ref[t - 1] + d_pos[t] - d_neg[t] for t in T}
                for t in T:
                    load_tot[t] += self.load[n, i][t]
                self.D[n, i] = (gp.quicksum(x[t] * ref[t - 1] for t in T) - saving
                                + (cost_pv if d.has_pv else 0) + (cost_bat if d.has_battery else 0))
                own_n += cL * gp.quicksum(d_pos[t] + d_neg[t] for t in T)
            own_n += n_pv * pv.pv_marginal_cost * gp.quicksum(g[t][n] for t in T)
            q = {t: load_tot[t] - n_pv * g[t][n] + n_bat * (ch[t][n] - dis[t][n]) for t in T}
            P_le = m.addVars(T, ub=cap)
            P_gt = m.addVars(T)
            P_exp = m.addVars(T)
            m.addConstrs(P_le[t] + P_gt[t] - P_exp[t] == q[t] for t in T)
            energy = gp.quicksum(p[t] * (P_le[t] + P_gt[t] - P_exp[t]) for t in T)
            tariffs = gp.quicksum((pi_imp[t] - p[t]) * (P_le[t] + P_gt[t]) + (p[t] - pi_exp[t]) * P_exp[t] for t in T)
            penalty = gp.quicksum(alpha * P_gt[t] for t in T)
            self.parts.append(dict(energy=energy, tariffs=tariffs, penalty=penalty, own=own_n))
            self.own.append(own_n)
            self.cost.append(energy + tariffs + penalty + own_n)
            self.B.append(gp.quicksum(self.D[n, i] for i in range(self.I)) - self.cost[n])
            self.P_imp[n] = {t: P_le[t] + P_gt[t] for t in T}
            self.P_gt[n] = P_gt

        lim = R_MAX if o["rebates"] else 0.0
        r = self.r = m.addVars(self.I, lb=-lim, ub=lim, name="r")
        ir_loss = [[self.D[n, i] - self.R[n, i] - r[i] for i in range(self.I)] for n in range(N)]
        bb_loss = [[r.sum() - self.B[n]] for n in range(N)]
        strict = o["ir"] != "exp" or o["bb"] != "exp"
        self.viol = m.addVar(ub=GRB.INFINITY if strict else 0.0, name="violation")
        require_members(m, ir_loss, o["ir"], o["eps"], o["ir_joint"], 10 * R_MAX, "ir", self.viol)
        require(m, bb_loss, o["bb"], o["eps"], 50 * R_MAX, "bb", self.viol)
        self.viol_cap = 0.0
        if o["cap"] != "soft":
            self.viol_cap = m.addVar(name="cap_violation")
            require(m, [[self.P_gt[n][t] for t in T] for n in range(N)], o["cap"], o["eps_cap"], 60.0, "cap", self.viol_cap)

        mean = gp.quicksum(self.cost) / N
        if o["objective"] == "cvar":
            zeta = self.zeta = m.addVar(lb=-GRB.INFINITY)
            eta = m.addVars(N)
            m.addConstrs(eta[n] >= self.cost[n] - self.risk_ref[n] - zeta for n in range(N))
            obj = (1 - o["chi"]) * mean + o["chi"] * (zeta + eta.sum() / (o["nu"] * N))
        else:
            obj = mean
        obj += W_VIOL * (self.viol + self.viol_cap)
        self.dev = m.addVars(T)
        m.addConstrs(self.dev[t] >= x[t] - self.x_ref[t - 1] for t in T)
        m.addConstrs(self.dev[t] >= self.x_ref[t - 1] - x[t] for t in T)
        self.objective = obj
        m.setObjective(obj, GRB.MINIMIZE)

    def warm_start(self, x0=None, bins=None):
        """Start from given prices and, optionally, the regimes (binaries) of another model on the same scenarios."""
        if x0 is not None:
            for t in T:
                self.x[t].Start = x0[t - 1]
        if bins is not None:
            for z, v in zip(self.bins, bins):
                z.Start = v

    def solve(self):
        m, N, o = self.m, self.N, self.opt
        start = time.time()
        m.optimize()
        wall = time.time() - start
        res = dict(status=m.Status, time=wall, binaries=m.NumBinVars, variables=m.NumVars, constraints=m.NumConstrs,
                   N=N, solutions=m.SolCount, **{k: v for k, v in o.items()})
        if m.SolCount == 0:
            return res
        res.update(gap=m.MIPGap, bound=m.ObjBound)
        if o["select"]:
            value = m.ObjVal
            for v in m.getVars():
                if v.VType == GRB.BINARY:
                    v.LB = v.UB = round(v.X)
            m.addConstr(self.objective <= value + 1e-7 * max(1.0, abs(value)))
            m.setObjective(self.dev.sum(), GRB.MINIMIZE)
            m.optimize()
        D = np.array([[self.D[n, i].getValue() for i in range(self.I)] for n in range(N)])
        B = np.array([b.getValue() for b in self.B])
        r, margin = allocate_rebates(D - self.R, B, o["ir"], o["bb"], o["eps"], o["ir_joint"], o["rebates"])
        res.update(
            objective=self.objective.getValue(), violation=self.viol.X,
            violation_cap=self.viol_cap.X if o["cap"] != "soft" else 0.0,
            x=np.array([self.x[t].X for t in T]), r=r, margin=margin, r_stage1=np.array([self.r[i].X for i in range(self.I)]),
            D=D, R=self.R, B=B, cost=np.array([c.getValue() for c in self.cost]),
            parts={k: np.array([pa[k].getValue() for pa in self.parts]) for k in self.parts[0]},
            P_imp=np.array([[self.P_imp[n][t].getValue() for t in T] for n in range(N)]),
            exceed=np.array([[self.P_gt[n][t].X for t in T] for n in range(N)]),
            max_dual=max(max(a.X, b.X) for a, b in self.boxes), bins=[round(z.X) for z in self.bins])
        return res


def solve_sdp(com, scenarios, R=None, x0=None, bins=None, **options):
    model = StochasticPricingModel(com, scenarios, R=R, **options)
    model.warm_start(x0, bins)
    return model.solve()


if __name__ == "__main__":
    from src.data_loader import load_community
    from src.q1.consumer import FlexibleConsumer
    from src.q3.evaluation import evaluate, references
    from src.q3.scenarios import draw

    com = load_community("base", day="d1")
    base = draw(com, 1, seed=0)
    det = solve_sdp(com, base)
    total_C, _, _, _ = CommunityModel(com).solve()
    print(f"1. N = 1, theta = 1 (DP^det): cost {det['objective']:.4f} DKK, C: {total_C['total']:.4f} DKK, "
          f"{det['binaries']} binaries, {det['time']:.1f} s")
    print("   x_t:", " ".join(f"{v:.2f}" for v in det["x"]))
    copies = solve_sdp(com, base * 3, x0=det["x"])
    print(f"2. three copies of theta = 1: cost {copies['objective']:.4f} DKK")

    scen = draw(com, 5, seed=1)
    sdp = solve_sdp(com, scen, x0=det["x"])
    print(f"3. SDP^E (N = 5, seed 1): cost {sdp['objective']:.4f} DKK, {sdp['binaries']} binaries, {sdp['time']:.1f} s, gap {sdp['gap']:.1e}")
    err = 0.0
    for n, s in enumerate(scen):
        for i, d in enumerate(s["members"]):
            c = FlexibleConsumer(d, prices=sdp["x"])
            c.solve()
            err = max(err, abs(c.m.ObjVal - sdp["D"][n, i]))
    print(f"4. largest |D_i^n of the MILP - optimal cost of the member's own LP at x|: {err:.1e} DKK")
    R_in, PI_in = references(com, scen)
    ins = evaluate(com, scen, sdp["x"], sdp["r"], R_in, PI_in)
    print(f"5. evaluator on the in-sample scenarios: largest cost difference {abs(ins['cost'] - sdp['cost']).max():.1e} DKK; "
          f"in-sample cost - mean PI = {sdp['objective'] - PI_in.mean():.4f} DKK")
    print(f"6. largest multiplier {sdp['max_dual']:.2f} against M = 30; ", end="")
    bigger = solve_sdp(com, scen, R=sdp["R"], x0=sdp["x"], big_M=60.0)
    print(f"with M = 60: cost {bigger['objective']:.4f} DKK")
    gap, B = sdp["D"] - sdp["R"], sdp["B"]
    r_e, _ = allocate_rebates(gap, B, "exp", "exp", 1.0, True)
    r_v, _ = allocate_rebates(gap, B, "cvar", "cvar", 1.0, False)
    r_a, _ = allocate_rebates(gap, B, "all", "all", 0.1, True)
    r_c, _ = allocate_rebates(gap, B, "cc", "cc", 0.1, True)
    print(f"7. same prices: rebates CVaR(eps = 1) {r_v.sum():.4f} = E {r_e.sum():.4f} DKK; "
          f"chance(eps N < 1) {r_c.sum():.4f} = All {r_a.sum():.4f} DKK")
    a = solve_sdp(com, scen, R=sdp["R"], x0=sdp["x"], bb="all", ir="all")
    c = solve_sdp(com, scen, R=sdp["R"], x0=sdp["x"], bb="cc", ir="cc", eps=0.1)
    print(f"8. whole model: chance(eps N < 1) cost {c['objective']:.4f}, rebates {c['r'].sum():.4f}, violation {c['violation']:.1e}; "
          f"All cost {a['objective']:.4f}, rebates {a['r'].sum():.4f}, violation {a['violation']:.1e} DKK")
