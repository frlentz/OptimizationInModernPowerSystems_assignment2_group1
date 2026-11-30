"""Model DP - dynamic pricing: the manager posts hourly prices x_t, the members respond (bilevel -> single-level MILP).

Implements Section 2 of the report (same notation, hours t = 0..23 as in the report, s0 is s_{i,-1}):

    2.a.i   member i's best response to x                       MemberKKT: primal problem (1)
    2.a.ii  its KKT conditions                                  MemberKKT: primal/dual feasibility, stationarity,
                                                                           complementarity (big-M or SOS1)
    2.b.i   the manager's bilevel problem (DP^cap)              DPModel.build(): meter, price bounds, welfare
    2.b.ii  single-level reformulation, payments by strong      MemberKKT.D (dual objective), .payment = D - PV - dis
            duality
    2.b.iii price selection (lexicographic min-max deviation    DPModel.solve(): second stage
            from the meter price r_t at the welfare optimum)

Variants (one class, named configurations):

    DPModel(com, "cap")          DP^cap        cap only
    DPModel(com, "BB")           DP^BB         + budget balance   sum_i pi_i = C^PCC(P)
    DPModel(com, "BB_IR_min")      DP^BB,IR(min)  + individual rationality against the best stand-alone option:
                                                    D_i <= min(cost_i^R, cost_i^I) + s_i
    DPModel(com, "BB_IR_R")        DP^BB,IR(R)    + IR against no contract:          D_i <= cost_i^R + s_i
    DPModel(com, "BB_IR_I")        DP^BB,IR(I)    + IR against the individual contract: D_i <= cost_i^I + s_i
    DPModel(com, "BB_IR_min_disc") DP^BB,IR(min)  with per-member prices x_{i,t} (price discrimination)
    Every IR variant has one slack s_i >= 0 per member, minimized first (lexicographic): IR is met exactly when
    sum_i s_i = 0, and the members with a positive gap are the ones blocking it.

    python -m src.q2.model_DP                     # every variant on the base case (d1), with the checks
    python -m src.q2.model_DP cap BB --threads 1  # only some variants, on fewer cores
"""
import time

import gurobipy as gp
import pandas as pd
from gurobipy import GRB

from src.data_loader import CommunityData, InputData, load_community
from src.q1.consumer import FlexibleConsumer

TOL = 1e-6

class MemberKKT:
    """Member i's LP replaced by its KKT conditions (Section 2.a.ii), inside the manager's model m.
    x: dict t -> price variable (the uniform x_t, or the member's own x_{i,t} under discrimination)."""

    def __init__(self, d: InputData, m: gp.Model, x: dict[int, gp.Var], M_D: float,
                 complementarity: str = "bigM"):
        """
        d                one member's data (as loaded by load_community: profiles, PV, battery, slope c_L)
        m                the manager's Gurobi model, which the member's KKT system is added to
        x                the prices the member responds to, hour t (0..23) -> price variable of m
        M_D              big-M constant for the multipliers (dual side of the complementarity pairs)
        complementarity  "bigM" (binaries) or "sos1" (Gurobi SOS1 constraints, no constant)
        """
        self.data, self.m, self.x = d, m, x
        self.M_D, self.complementarity = M_D, complementarity
        self.T = range(d.n_hours)                     # hours t = 0, ..., 23
        self.pairs = []                       # (multiplier, slack expression, name): for the checks
        self.z = {}                           # name -> binary of the pair (big-M only): fixed in the price selection
        self.build()

    def comp(self, u, slack, M_P, name):
        """One complementarity pair 0 <= u  _|_  slack >= 0 (Step 2 of 2.b.ii):
            big-M:  u <= M_D z,  slack <= M_P (1 - z),  z in {0, 1}   (z = 0: u = 0;  z = 1: constraint binds)
            SOS1:   at most one of (u, slack) is non-zero, no constant needed."""
        if self.complementarity == "sos1":
            v = self.m.addVar(lb=0, name=f"v_{name}")
            self.m.addConstr(v == slack, name=f"vdef_{name}")
            self.m.addSOS(GRB.SOS_TYPE1, [u, v])
        else:
            z = self.z[name] = self.m.addVar(vtype=GRB.BINARY, name=f"z_{name}")
            self.m.addConstr(u <= self.M_D * z, name=f"cD_{name}")
            self.m.addConstr(slack <= M_P * (1 - z), name=f"cP_{name}")
        self.pairs.append((u, slack, name))

    def build(self):
        d, m, T, x = self.data, self.m, self.T, self.x
        i, pv, bat = d.consumer_id, d.has_pv, d.has_battery
        l_ref = {t: d.reference_load[t] for t in T}
        l_lo = {t: d.load_lower_kWh[t] for t in T}
        l_up = {t: d.load_upper_kWh[t] for t in T}
        PV = {t: d.pv_available[t] for t in T}
        c_L, c_PV, E_min = d.linear_disutility, d.pv_marginal_cost, d.min_daily_energy_kWh
        free = -GRB.INFINITY
        # PV hours: hours with PV available. At night PV_bar = 0 fixes g = 0; keeping g there would make both its
        # bounds bind and leave psi_lo, psi_up unbounded (degenerate, they reach the big-M), so g is not created.
        TP = self.TP = [t for t in T if PV[t] > TOL] if pv else []

        # ---- Primal variables Xi_i = {q, l, d+, d-, g, p_ch, p_dis, s}
        #      q free in sign (buys and sells at the same x_t); g only for i in M^PV (PV hours); battery only for i in M^B
        q = self.q = m.addVars(T, lb=free, name=f"q_{i}")
        l = self.l = m.addVars(T, lb=free, name=f"l_{i}")
        dp = self.dp = m.addVars(T, lb=0, name=f"dpos_{i}")
        dn = self.dn = m.addVars(T, lb=0, name=f"dneg_{i}")
        g = self.g = {t: 0.0 for t in T}
        g.update(m.addVars(TP, lb=0, name=f"g_{i}"))
        if bat:
            S_bar, S_init = d.battery_capacity_kWh, d.battery_initial_soc_kWh
            P_ch, P_dis = d.battery_max_charge_kW, d.battery_max_discharge_kW
            e_ch, e_dis = d.battery_charging_efficiency, d.battery_discharging_efficiency
            pch = self.pch = m.addVars(T, lb=0, name=f"pch_{i}")
            pdis = self.pdis = m.addVars(T, lb=0, name=f"pdis_{i}")
            s = self.s = m.addVars(T, lb=0, name=f"s_{i}")
            s0 = self.s0 = m.addVar(lb=free, name=f"s0_{i}")
        else:
            pch = self.pch = {t: 0.0 for t in T}
            pdis = self.pdis = {t: 0.0 for t in T}

        # ---- Dual feasability : dual variables Lambda_i, created with their sign as a variable bound
        #      free:  nu (balance), gamma (deviation split), xi (initial SoC), omega (SoC dynamics)
        #      >= 0:  delta+-, sigma_lo/up, mu, psi_lo/up, phi_lo/up, chi_ch lo/up, chi_dis lo/up, rho
        nu = self.nu = m.addVars(T, lb=free, name=f"nu_{i}")
        gam = self.gam = m.addVars(T, lb=free, name=f"gam_{i}")
        dl_p = m.addVars(T, lb=0, name=f"delp_{i}")
        dl_n = m.addVars(T, lb=0, name=f"deln_{i}")
        sig_lo = m.addVars(T, lb=0, name=f"siglo_{i}")
        sig_up = m.addVars(T, lb=0, name=f"sigup_{i}")
        mu = self.mu = m.addVar(lb=0, name=f"mu_{i}")
        if pv:
            psi_lo = m.addVars(TP, lb=0, name=f"psilo_{i}")
            psi_up = m.addVars(TP, lb=0, name=f"psiup_{i}")
        if bat:
            xi = m.addVar(lb=free, name=f"xi_{i}")
            om = self.om = m.addVars(T, lb=free, name=f"om_{i}")
            phi_lo = m.addVars(T, lb=0, name=f"philo_{i}")
            phi_up = m.addVars(T, lb=0, name=f"phiup_{i}")
            chc_lo = m.addVars(T, lb=0, name=f"chclo_{i}")
            chc_up = m.addVars(T, lb=0, name=f"chcup_{i}")
            chd_lo = m.addVars(T, lb=0, name=f"chdlo_{i}")
            chd_up = m.addVars(T, lb=0, name=f"chdup_{i}")
            rho = m.addVar(lb=0, name=f"rho_{i}")

        # ---- Primal feasability : the constraints of problem (1), each with its multiplier.
        #      Non-negativity of d+-, g, p_ch, p_dis, s is a variable bound (lb=0) here; its multiplier
        #      (delta+-, psi_lo, chi_lo, phi_lo) enters only stationarity and complementarity.
        m.addConstrs((q[t] == l[t] + pch[t] - pdis[t] - g[t] for t in T), name=f"bal_{i}")  # q = l + pch - pdis - g     : nu
        m.addConstrs((l[t] - l_ref[t] == dp[t] - dn[t] for t in T), name=f"split_{i}")       # l - l_ref = d+ - d-        : gamma
        m.addConstrs((l[t] >= l_lo[t] for t in T), name=f"llo_{i}")                           # l >= l_lo                  : sigma_lo
        m.addConstrs((l[t] <= l_up[t] for t in T), name=f"lup_{i}")                           # l <= l_up                  : sigma_up
        m.addConstr(gp.quicksum(l[t] for t in T) >= E_min, name=f"Emin_{i}")                  # sum_t l >= E_min           : mu
        if pv:
            m.addConstrs((g[t] <= PV[t] for t in TP), name=f"gup_{i}")                       # g <= PV_bar                : psi_up
        if bat:
            m.addConstr(s0 == S_init, name=f"s0_{i}")                                         # s_{-1} = s_init            : xi
            m.addConstrs((s[t] == (s[t - 1] if t > 0 else s0) + e_ch * pch[t] - pdis[t] / e_dis
                          for t in T), name=f"soc_{i}")                                       # s_t = s_{t-1} + .. - ..    : omega
            m.addConstrs((s[t] <= S_bar for t in T), name=f"sup_{i}")                         # s <= S_bar                 : phi_up
            m.addConstrs((pch[t] <= P_ch for t in T), name=f"chup_{i}")                       # p_ch <= P_ch_bar           : chi_ch_up
            m.addConstrs((pdis[t] <= P_dis for t in T), name=f"disup_{i}")                    # p_dis <= P_dis_bar         : chi_dis_up
            m.addConstr(s[T[-1]] >= S_init, name=f"send_{i}")                                 # s_23 >= s_init             : rho

        # ---- Stationarity : dL/d(primal variable) = 0, one equation per primal variable (2.a.ii).
        #      The Lagrangian subtracts each multiplier times (lhs - rhs) of its constraint.
        m.addConstrs((x[t] - nu[t] == 0 for t in T), name=f"st_q_{i}")                       # q_t:   x_t - nu_t = 0  (price enters here)
        m.addConstrs((nu[t] - gam[t] - mu - sig_lo[t] + sig_up[t] == 0 for t in T),
                     name=f"st_l_{i}")                                                         # l_t:   nu - gamma - mu - sig_lo + sig_up = 0
        m.addConstrs((c_L + gam[t] - dl_p[t] == 0 for t in T), name=f"st_dp_{i}")             # d+_t:  c_L + gamma - delta+ = 0
        m.addConstrs((c_L - gam[t] - dl_n[t] == 0 for t in T), name=f"st_dn_{i}")             # d-_t:  c_L - gamma - delta- = 0
        if pv:
            m.addConstrs((c_PV - nu[t] - psi_lo[t] + psi_up[t] == 0 for t in TP),
                         name=f"st_g_{i}")                                                     # g_t:   c_PV - nu - psi_lo + psi_up = 0
        if bat:
            m.addConstrs((nu[t] + e_ch * om[t] - chc_lo[t] + chc_up[t] == 0 for t in T),
                         name=f"st_ch_{i}")                                                    # p_ch:  nu + eta_ch omega - chi_lo + chi_up = 0
            m.addConstrs((-nu[t] - om[t] / e_dis - chd_lo[t] + chd_up[t] == 0 for t in T),
                         name=f"st_dis_{i}")                                                   # p_dis: -nu - omega/eta_dis - chi_lo + chi_up = 0
            m.addConstr(om[0] - xi == 0, name=f"st_s0_{i}")                                   # s_{-1}: omega_0 - xi = 0
            m.addConstrs((-om[t] + om[t + 1] - phi_lo[t] + phi_up[t] == 0 for t in T if t < T[-1]),
                         name=f"st_s_{i}")                                                     # s_t (t<23): -omega_t + omega_{t+1} - phi_lo + phi_up = 0
            m.addConstr(-om[T[-1]] - phi_lo[T[-1]] + phi_up[T[-1]] - rho == 0,
                        name=f"st_send_{i}")                                                   # s_23:  -omega_23 - phi_lo + phi_up - rho = 0

        # ---- Complementary slackness : 0 <= multiplier  _|_  slack of its constraint >= 0 (2.a.ii),
        #      linearized in comp() by Step 2 of 2.b.ii (big-M with the primal constant M^P, or SOS1).
        #      The only non-linear KKT conditions; one binary per pair.
        for t in T:
            M_l = max(l_up[t] - l_lo[t], TOL)                     # M^P of the load pairs: <= 2 Delta
            self.comp(dl_p[t], dp[t], M_l, f"dp_{i}_{t}")                             # delta+ d+ = 0
            self.comp(dl_n[t], dn[t], M_l, f"dn_{i}_{t}")                             # delta- d- = 0
            self.comp(sig_lo[t], l[t] - l_lo[t], M_l, f"llo_{i}_{t}")                 # sigma_lo (l - l_lo) = 0
            self.comp(sig_up[t], l_up[t] - l[t], M_l, f"lup_{i}_{t}")                 # sigma_up (l_up - l) = 0
            if t in TP:
                self.comp(psi_lo[t], g[t], PV[t], f"glo_{i}_{t}")                     # psi_lo g = 0
                self.comp(psi_up[t], PV[t] - g[t], PV[t], f"gup_{i}_{t}")             # psi_up (PV_bar - g) = 0
            if bat:
                self.comp(phi_lo[t], s[t], S_bar, f"slo_{i}_{t}")                     # phi_lo s = 0
                self.comp(phi_up[t], S_bar - s[t], S_bar, f"sup_{i}_{t}")             # phi_up (S_bar - s) = 0
                self.comp(chc_lo[t], pch[t], P_ch, f"chlo_{i}_{t}")                   # chi_ch_lo p_ch = 0
                self.comp(chc_up[t], P_ch - pch[t], P_ch, f"chup_{i}_{t}")            # chi_ch_up (P_ch_bar - p_ch) = 0
                self.comp(chd_lo[t], pdis[t], P_dis, f"dislo_{i}_{t}")                # chi_dis_lo p_dis = 0
                self.comp(chd_up[t], P_dis - pdis[t], P_dis, f"disup_{i}_{t}")        # chi_dis_up (P_dis_bar - p_dis) = 0
        self.comp(mu, gp.quicksum(l[t] for t in T) - E_min, sum(l_up.values()) - E_min,
                  f"Emin_{i}")                                                        # mu (sum_t l - E_min) = 0
        if bat:
            self.comp(rho, s[T[-1]] - S_init, S_bar - S_init, f"send_{i}")            # rho (s_23 - s_init) = 0
        # (no complementarity for nu, gamma, xi, omega: they belong to equalities)

        # ---- Strongduality: at a KKT point, primal cost = dual objective D_i, so the
        #      bilinear payment pi_i = sum_t x_t q_it is replaced by the linear D_i - PV cost - disutility.
        #      D_i = sum_t [gamma l_ref + sig_lo l_lo - sig_up l_up - psi_up PV_bar]
        #            - sum_t [phi_up S_bar + chi_ch_up P_ch_bar + chi_dis_up P_dis_bar] + mu E_min + (xi + rho) s_init
        self.PV = gp.quicksum(c_PV * g[t] for t in TP) if pv else gp.LinExpr()
        self.dis = gp.quicksum(c_L * (dp[t] + dn[t]) for t in T)
        D = gp.quicksum(gam[t] * l_ref[t] + sig_lo[t] * l_lo[t] - sig_up[t] * l_up[t] for t in T) + mu * E_min
        if pv:
            D += -gp.quicksum(psi_up[t] * PV[t] for t in TP)
        if bat:
            D += -gp.quicksum(phi_up[t] * S_bar + chc_up[t] * P_ch + chd_up[t] * P_dis for t in T)
            D += (xi + rho) * S_init
        self.D = D
        self.payment = D - self.PV - self.dis
        # kept for indifference(): battery multipliers and efficiencies
        self.c_L, self.c_PV = c_L, c_PV
        if bat:
            self.e_ch, self.e_dis = e_ch, e_dis

    def indifference(self, tol=1e-5):
        """Member-hours where the best response is not unique (2.a.ii, Regimes), at the solved prices:
        load     |x_t - mu_i| = c_L      (any load between the reference and the bound is optimal)
        PV       x_t = c_PV              (any production between 0 and PV_bar)
        battery  x_t = -eta_ch omega_t (charging) or x_t = -omega_t / eta_dis (discharging)"""
        rows, mu = [], self.mu.X
        for t in self.T:
            x = self.x[t].X
            if abs(abs(x - mu) - self.c_L) <= tol:
                rows.append((t, "load", x, mu, self.l[t].X - self.data.reference_load[t]))
            if t in self.TP and abs(x - self.c_PV) <= tol:
                rows.append((t, "PV", x, self.c_PV, self.g[t].X))
            if self.data.has_battery:
                om = self.om[t].X
                if abs(x + self.e_ch * om) <= tol:
                    rows.append((t, "battery charge", x, -self.e_ch * om, self.pch[t].X))
                if abs(x + om / self.e_dis) <= tol:
                    rows.append((t, "battery discharge", x, -om / self.e_dis, self.pdis[t].X))
        df = pd.DataFrame(rows, columns=["t", "asset", "x", "threshold", "chosen_value"])
        df.insert(0, "member", self.data.consumer_id)
        return df

    def hourly(self):
        T, val = self.T, (lambda v: v if isinstance(v, float) else v.X)
        return pd.DataFrame({
            "x": [self.x[t].X for t in self.T], "q": [self.q[t].X for t in T], "l": [self.l[t].X for t in T],
            "g": [val(self.g[t]) for t in T], "p_ch": [val(self.pch[t]) for t in T],
            "p_dis": [val(self.pdis[t]) for t in T],
        }, index=pd.Index(T, name="t"))


class DPModel:
    """The manager's problem (2) with the variant's requirements; solve() also does the price selection."""

    VARIANTS = {   # budget balance, IR benchmark (min = min(R, I) per member), per-member prices
        "cap":            dict(bb=False, ir=None,  disc=False),
        "BB":             dict(bb=True,  ir=None,  disc=False),
        "BB_IR_min":      dict(bb=True,  ir="min", disc=False),
        "BB_IR_R":        dict(bb=True,  ir="R",   disc=False),
        "BB_IR_I":        dict(bb=True,  ir="I",   disc=False),
        "BB_IR_min_disc": dict(bb=True,  ir="min", disc=True),
    }

    def __init__(self, com: CommunityData, variant: str = "cap", benchmark: pd.Series | None = None,
                 complementarity: str = "bigM", M_D: float | None = None, select_prices: bool = True,
                 time_limit: float = 600, mip_gap: float = 1e-6, threads: int = 2):
        """com              the community (members, contract, prices), from load_community or with_contract
        variant          a key of VARIANTS: "cap", "BB", "BB_IR_min", "BB_IR_R", "BB_IR_I", "BB_IR_min_disc"
        benchmark        per-member cost [DKK/day] for IR, indexed by consumer_id; computed from model I
                         (or R, or the member-wise minimum of both) when None
        complementarity  "bigM" or "sos1" (see MemberKKT)
        M_D              big-M constant for the multipliers; 4 x the highest price bound when None
        select_prices    run the price selection of 2.b.iii after the welfare solve
        time_limit       seconds per solve stage;  mip_gap  relative MIP gap;  threads  Gurobi threads"""
        if variant not in self.VARIANTS:
            raise ValueError(f"unknown DP variant {variant!r}; choose from {list(self.VARIANTS)}")
        self.com, self.variant = com, variant
        self.cfg = self.VARIANTS[variant]
        self.complementarity, self.select_prices = complementarity, select_prices
        self.T = range(com.members[0].n_hours)         # hours t = 0, ..., 23
        if self.cfg["ir"] is not None and benchmark is None:
            from src.q1.model_R_I import solve_members
            cost_R = solve_members(com)[0]["total"]
            cost_I = solve_members(com, contract=com.contract)[0]["total"]
            benchmark = {"R": cost_R, "I": cost_I, "min": pd.concat([cost_R, cost_I], axis=1).min(axis=1)}[self.cfg["ir"]]
        self.benchmark = benchmark

        k = com.contract
        f = 1.0 - k.tariff_discount_ratio
        p = {t: com.energy_price[t] for t in self.T}
        self.pi_imp = {t: p[t] + f * com.import_tariff for t in self.T}      # discounted import price at the meter
        self.pi_exp = {t: p[t] - f * com.export_tariff for t in self.T}      # discounted export price at the meter
        self.alpha = k.penalty_DKK_per_kWh
        self.cap = {t: k.capacity_limit_kW[t] for t in self.T}
        self.x_lo = dict(self.pi_exp)                                       # price bounds of 2.b.i
        self.x_up = {t: self.pi_imp[t] + self.alpha for t in self.T}
        # dual big-M: every multiplier is bounded by a few times the largest price (2.b.ii); checked after solving
        self.M_D = M_D if M_D is not None else 4 * max(self.x_up.values())

        self.m = gp.Model(f"DP_{variant}")
        self.m.Params.OutputFlag = 0
        self.m.Params.TimeLimit = time_limit
        self.m.Params.MIPGap = mip_gap
        self.m.Params.Threads = threads          # Gurobi uses every core by default; keep the machine usable
        self.build()

    def build(self):
        com, m, T = self.com, self.m, self.T
        ids = com.member_ids

        # ---- prices: one per hour, or one per member and hour (discrimination)
        if self.cfg["disc"]:
            self.x = m.addVars(ids, T, lb={(i, t): self.x_lo[t] for i in ids for t in T},
                               ub={(i, t): self.x_up[t] for i in ids for t in T}, name="x")
            x_of = {i: {t: self.x[i, t] for t in T} for i in ids}
        else:
            self.x = m.addVars(T, lb=self.x_lo, ub=self.x_up, name="x")
            x_of = {i: {t: self.x[t] for t in T} for i in ids}

        # ---- lower levels: Xi_i in BR_i(x) of (DP^cap), replaced by member i's KKT system (Steps 1-3 of 2.b.ii)
        self.members = [MemberKKT(d, m, x_of[d.consumer_id], self.M_D, self.complementarity) for d in com.members]

        # ---- upper level, constraints of (DP^cap) in 2.b.i: internal balance, import split at the cap, x bounds above
        P_imp = self.P_imp = m.addVars(T, lb=0, name="P_imp")
        P_exp = self.P_exp = m.addVars(T, lb=0, name="P_exp")
        P_le = self.P_le = m.addVars(T, lb=0, ub=self.cap, name="P_imp_le")
        P_gt = self.P_gt = m.addVars(T, lb=0, name="P_imp_gt")
        m.addConstrs((P_imp[t] - P_exp[t] == gp.quicksum(c.q[t] for c in self.members) for t in T), name="balance")
        m.addConstrs((P_imp[t] == P_le[t] + P_gt[t] for t in T), name="split_cap")

        # ---- upper-level objective: max W = -C^PCC(P) - sum_i [PV cost + disutility]  (payments cancel in W)
        self.C_PCC = gp.quicksum(self.pi_imp[t] * P_imp[t] - self.pi_exp[t] * P_exp[t] + self.alpha * P_gt[t]
                                 for t in T)
        self.cost = self.C_PCC + gp.quicksum(c.PV + c.dis for c in self.members)      # = -W

        # ---- requirements, linear thanks to the strong-duality payment pi_i (Step 3)
        #      budget balance:          sum_i pi_i = C^PCC(P)
        #      individual rationality:  D_i (= member's total cost at its best response) <= benchmark_i (+ slack_i)
        if self.cfg["bb"]:
            m.addConstr(gp.quicksum(c.payment for c in self.members) == self.C_PCC, name="budget_balance")
        self.slack = {}
        if self.cfg["ir"] is not None:
            for c in self.members:
                i = c.data.consumer_id
                self.slack[i] = m.addVar(lb=0, ub=GRB.INFINITY, name=f"irslack_{i}")
                m.addConstr(c.D <= float(self.benchmark[i]) + self.slack[i], name=f"IR_{i}")

    # ------------------------------------------------------------------ solving
    class NoSolution(Exception):
        """The time limit was reached before any feasible point was found: feasibility unknown."""

    def _stage(self, expr, name):
        """Minimize expr, then hold it at its optimum for the following stages (lexicographic).
        Returns the optimum, or None if infeasible; raises NoSolution if the time limit ends without a point."""
        m = self.m
        m.setObjective(expr, GRB.MINIMIZE)
        m.optimize()
        if m.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
            return None
        if m.SolCount == 0:
            raise DPModel.NoSolution(f"{m.ModelName} ({name}): no solution, Gurobi status {m.Status}")
        val = m.ObjVal
        self.gaps[name] = m.MIPGap if m.IsMIP else 0.0
        m.addConstr(expr <= val + max(1e-5, 1e-6 * abs(val)), name=f"hold_{name}")
        return val

    def active_set(self):
        """After solving: the binary of every complementarity pair (1.0: constraint binds, multiplier free;
        0.0: multiplier zero), as in the solution. Taken from the binaries themselves, not re-derived from the
        slacks, so that fixing them keeps the current solution feasible (a time-limited MILP can leave a slack
        of ~1e-6 on a binding pair)."""
        binds = {name: (slack.getValue() if hasattr(slack, "getValue") else slack.X) <= 1e-6
                 for c in self.members for _, slack, name in c.pairs}
        if self.complementarity != "bigM":
            return {name: float(b) for name, b in binds.items()}
        # z = 1 where the constraint binds (multiplier left free: the widest set of supporting prices) or where the
        # solution already has z = 1 (keeps the solution feasible); z = 0 only where it is slack and z was 0
        return {name: 1.0 if (binds[name] or z.X > 0.5) else 0.0 for c in self.members for name, z in c.z.items()}

    def _fix(self, active):
        """Fix every binary to an active set (None: free them again). With the binaries fixed, (2) is an LP:
        a binding constraint may keep any multiplier (z = 1), a slack one must have a zero multiplier (z = 0)."""
        for c in self.members:
            for name, z in c.z.items():
                z.LB, z.UB = (active[name], active[name]) if active is not None else (0.0, 1.0)

    def solve(self, start=None):
        """Stages (lexicographic): [IR slacks (IR variants)] -> welfare -> price selection (2.b.iii).
        Returns True (solved), False (infeasible) or None (time limit without a feasible point: unknown).

        start: (active set, welfare cost) of a solved DP^cap, i.e. of the dispatch of C. Each stage is first
        solved as an LP with that active set fixed. If the LP reaches the stage's lower bound (0 for the IR
        slacks, the cost of C for the welfare, which no price can beat), the result is optimal and the MILP is
        skipped. Otherwise the LP solution, if any, is passed to the MILP as a starting point."""
        T, t0 = self.T, time.time()
        self.gaps, self.proven_by_lp, self.selection_fallback = {}, [], False
        self.feasible = None
        stages = []
        if self.cfg["ir"] is not None:
            stages.append(("slack", gp.quicksum(self.slack.values()), 0.0))
        stages.append(("welfare", self.cost, start[1] if start else None))
        fixed = start is not None and self.complementarity == "bigM"
        try:
            for name, expr, bound in stages:
                val = None
                if fixed:
                    self._fix(start[0])
                    self.m.setObjective(expr, GRB.MINIMIZE)
                    self.m.optimize()
                    if self.m.Status == GRB.OPTIMAL and self.m.ObjVal <= bound + 1e-4:
                        val = self._stage(expr, name)                 # LP at its bound: optimal, keep it fixed
                        self.proven_by_lp.append(name)
                    else:
                        warm = ({v: v.X for v in self.m.getVars()} if self.m.Status == GRB.OPTIMAL else None)
                        self._fix(None)
                        fixed = False
                        if warm:
                            for v, x in warm.items():
                                v.Start = x
                if val is None:
                    val = self._stage(expr, name)
                    if val is None:
                        self.feasible = False
                        self.solve_time = time.time() - t0
                        return False
                if name == "welfare":
                    self.welfare_cost = val
        except DPModel.NoSolution:
            self.solve_time = time.time() - t0
            return None
        if self.select_prices:
            # r_t: the meter price of the hour's regime in the welfare-optimal dispatch (import price if no exchange)
            self.r = {t: self.pi_exp[t] if self.P_exp[t].X > TOL and self.P_imp[t].X <= TOL else self.pi_imp[t]
                      for t in T}
            # The selection keeps the welfare-optimal dispatch's active set (see _fix), so it is an LP over the
            # prices and multipliers that support this dispatch, instead of a second MILP of the same size
            # (which did not close in 300 s on the base case).
            incumbent = {v: v.X for v in self.m.getVars()}            # welfare-optimal point, kept as a fallback
            rounded = {name: float(round(z.X)) for c in self.members for name, z in c.z.items()}
            dx = self.m.addVar(lb=0, name="dx")
            xs = ([(self.x[i, t], t) for i in self.com.member_ids for t in T] if self.cfg["disc"]
                  else [(self.x[t], t) for t in T])
            for k, (xv, t) in enumerate(xs):
                self.m.addConstr(xv - self.r[t] <= dx, name=f"sel_up_{k}")
                self.m.addConstr(self.r[t] - xv <= dx, name=f"sel_lo_{k}")
            # Fallbacks, in order: (a) widest active set (LP), (b) the solution's own binaries rounded (LP),
            # (c) binaries free again, MILP started from the welfare-optimal point (always has a solution).
            # (a)/(b) can fail on a time-limited incumbent whose binaries/slacks are only integral/zero to tolerance.
            attempts = [self.active_set(), rounded] if self.complementarity == "bigM" else [None]
            done = False
            for active in attempts:
                self._fix(active)
                if self._stage(dx, "selection") is not None:
                    done = True
                    break
            if not done:
                self._fix(None)
                for v, x in incumbent.items():
                    v.Start = x
                dx.Start = max(abs(xv.Start - self.r[t]) for xv, t in xs)
                if self._stage(dx, "selection") is None:
                    raise RuntimeError(f"{self.m.ModelName}: price selection infeasible")
                self.selection_fallback = True
        self.feasible = True
        self.solve_time = time.time() - t0
        return True

    # ------------------------------------------------------------------ results
    def results(self):
        """(total, meter, members, hourly) - the same four tables as CommunityModel.solve() plus the payments.
        total    cost (= -W), C_PCC, penalty, collected, budget surplus [DKK/day]
        meter    per hour: x (mean over members if discriminating), r, P_imp, P_exp, P_gt, cap
        members  per member: payment pi_i, PV, disutility, cost D_i, benchmark, IR slack
        hourly   per member and hour: x, q, l, g, p_ch, p_dis
        """
        T = self.T
        hourly = pd.concat({c.data.consumer_id: c.hourly() for c in self.members}, names=["member"])
        x_mean = hourly["x"].groupby("t").mean()
        meter = pd.DataFrame({
            "x": x_mean, "r": [self.r[t] for t in T] if self.select_prices else float("nan"),
            "P_imp": [self.P_imp[t].X for t in T], "P_exp": [self.P_exp[t].X for t in T],
            "P_gt": [self.P_gt[t].X for t in T], "cap": [self.cap[t] for t in T],
        }, index=pd.Index(T, name="t"))
        rows = {}
        for c in self.members:
            i = c.data.consumer_id
            rows[i] = {"archetype": c.data.archetype, "payment": c.payment.getValue(), "PV": c.PV.getValue(),
                       "D_L": c.dis.getValue(), "cost": c.D.getValue(),
                       "benchmark": float(self.benchmark[i]) if self.benchmark is not None else float("nan"),
                       "IR_slack": self.slack[i].X if i in self.slack else 0.0}
        members = pd.DataFrame(rows).T
        for col in ("payment", "PV", "D_L", "cost", "benchmark", "IR_slack"):
            members[col] = members[col].astype(float)
        C_PCC = self.C_PCC.getValue()
        collected = members["payment"].sum()
        total = {"cost": self.cost.getValue(), "C_PCC": C_PCC,
                 "penalty": sum(self.alpha * self.P_gt[t].X for t in T),
                 "collected": collected, "budget_surplus": collected - C_PCC,
                 "solve_time_s": self.solve_time, "binaries": self.m.NumBinVars}
        return total, meter, members, hourly

    def indifference(self):
        """All indifferent member-hours (see MemberKKT.indifference), with the member's archetype."""
        df = pd.concat([c.indifference() for c in self.members], ignore_index=True)
        df.insert(1, "archetype", df["member"].map({c.data.consumer_id: c.data.archetype for c in self.members}))
        return df

    def checks(self):
        """Validation of 2.b.ii: strong duality, big-M not reached, meter consistent, members' best responses."""
        T = self.T
        total, meter, members, hourly = self.results()
        sd = max(abs(c.D.getValue() - sum(c.x[t].X * c.q[t].X for t in T) - c.PV.getValue() - c.dis.getValue())
                 for c in self.members)
        max_mult = max(u.X for c in self.members for u, _, _ in c.pairs)
        comp = max(u.X * slack.getValue() if hasattr(slack, "getValue") else u.X * slack.X
                   for c in self.members for u, slack, _ in c.pairs)
        exc = (meter["P_gt"] - (meter["P_imp"] - meter["cap"]).clip(lower=0)).abs().max()
        both = pd.concat([meter["P_imp"], meter["P_exp"]], axis=1).min(axis=1).max()
        # each member re-solved alone at its posted prices: its cost must equal D_i (it is a best response)
        br = 0.0
        for c in self.members:
            alone = FlexibleConsumer(c.data, prices=[c.x[t].X for t in T])
            alone.solve()
            br = max(br, abs(alone.results()[0]["total"] - c.D.getValue()))
        return {"strong duality residual": sd, "complementarity residual": comp,
                f"largest multiplier (M_D = {self.M_D:.1f})": max_mult,
                "fictitious exceedance": exc, "simultaneous import/export": both,
                "best-response cost gap": br}


def cap_start(com: CommunityData, threads: int = 1, time_limit: float = 300):
    """Solve DP^cap (welfare only) and return (active set, welfare cost): the start of the other variants."""
    dp = DPModel(com, "cap", select_prices=False, threads=threads, time_limit=time_limit)
    if not dp.solve():
        raise RuntimeError("DP^cap did not solve")
    return dp.active_set(), dp.welfare_cost


if __name__ == "__main__":
    import argparse
    from src.q1.model_C import CommunityModel
    from src.q1.model_R_I import solve_members

    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="*", default=list(DPModel.VARIANTS), help="DP variants to solve (default: all)")
    ap.add_argument("--threads", type=int, default=1, help="Gurobi threads (default 1)")
    ap.add_argument("--time-limit", type=float, default=300, help="seconds per solve stage (default 300)")
    args = ap.parse_args()

    com = load_community("base", day="d1")
    cost_R = solve_members(com)[0]["total"]
    cost_I = solve_members(com, contract=com.contract)[0]["total"]
    cost_C = CommunityModel(com).solve()[0]["total"]
    print(f"Reference: R {cost_R.sum():.2f}   I {cost_I.sum():.2f}   C {cost_C:.2f} DKK\n")
    start = cap_start(com, args.threads, args.time_limit)

    for v in args.variants:
        bench = {"I": cost_I, "R": cost_R, "min": pd.concat([cost_R, cost_I], axis=1).min(axis=1)}.get(
            DPModel.VARIANTS[v]["ir"])
        dp = DPModel(com, v, benchmark=bench, threads=args.threads, time_limit=args.time_limit)
        ok = dp.solve(start=None if v == "cap" else start)
        if not ok:
            what = "infeasible" if ok is False else "no feasible point within the time limit (unknown)"
            print(f"DP^{v:<11} {what} ({dp.solve_time:.1f} s)\n")
            continue
        total, meter, members, _ = dp.results()
        worse_I = members.index[members["cost"] > cost_I[members.index] + 1e-4].tolist()
        worse_R = members.index[members["cost"] > cost_R[members.index] + 1e-4].tolist()
        print(f"DP^{v:<11} cost {total['cost']:.2f} (C {cost_C:.2f}, gap {total['cost'] - cost_C:+.2f})"
              f"   budget surplus {total['budget_surplus']:+.2f}   {total['binaries']} binaries"
              f"   {total['solve_time_s']:.1f} s   proven by LP: {dp.proven_by_lp or 'no'}   gaps {dp.gaps}")
        print(f"   worse off than I: {worse_I or 'none'}")
        print(f"   worse off than R: {worse_R or 'none'}")
        if dp.cfg["ir"] is not None:
            blocking = members.loc[members["IR_slack"] > 1e-4, ["archetype", "IR_slack"]]
            print(f"   blocking members (IR slack, DKK): {blocking.round(2).to_dict('index') or 'none'}")
        print("   checks: " + ", ".join(f"{k} {val:.1e}" for k, val in dp.checks().items()))
        print()
