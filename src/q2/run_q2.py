"""Question 2 experiments: every command writes its tables (.csv) and figures (.png) to results/q2/.

    python -m src.q2.run_q2 base       # base case (d1): the three-step study cap -> +BB -> +IR, per-member impact,
                                # posted prices against the duals of C, indifferent member-hours, checks
    python -m src.q2.run_q2 sweep      # sensitivity on the cap tightness f: feasibility, efficiency cost and
                                # blocking members of each requirement along the sweep
    python -m src.q2.run_q2 all        # both

The script lowers its own priority and runs Gurobi on 1 thread by default (--threads N to change), so the
machine stays usable. Solve stages are capped by --time-limit seconds (default 300).

Models compared (names as in the report):
    R                 no contract, each member alone at full tariffs (Q1)
    I                 individual contracts, sum over members (Q1)
    C                 central dispatch, settled at its dual prices lambda (Q1)
    DP^cap            dynamic pricing, cap only
    DP^BB             + budget balance
    DP^BB,IR(min)     + individual rationality against min(R, I), the best stand-alone option (main)
    DP^BB,IR(R)       + individual rationality against R            DP^BB,IR(I)  + IR against I
    DP^BB,IR(min) with x_{i,t}: per-member prices (price discrimination)
    Every IR variant has one slack per member, minimized first: IR holds exactly when the total slack is 0.
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data_loader import load_community
from src.q1.contract import with_contract
from src.q1.model_C import CommunityModel
from src.q2.model_DP import DPModel, cap_start
from src.q1.model_R_I import feeder, solve_members
from src.q1.settlement import budget, settlement

OUT = Path(__file__).resolve().parents[2] / "results" / "q2"
BASE_VARIANTS = ["cap", "BB", "BB_IR_min", "BB_IR_R", "BB_IR_I", "BB_IR_min_disc"]
SWEEP_VARIANTS = ["cap", "BB", "BB_IR_min", "BB_IR_min_disc"]
SWEEP_F = [1.0, 1.15, 1.2, 1.3, 1.4, 1.5, 1.8, 2.0, 2.5, 3.0, 4.0, 4.5, 5.0, 6.0, 7.0]          # cap energy factor f (base case 1.3)
EPS = 1e-4                                    # DKK: below this a gain or a slack counts as zero

# one colour and one label per model, the same in every figure (categorical order of the dataviz palette)
COLOR = {"C": "#191919", "cap": "#257de0", "BB": "#f47230", "BB_IR_min": "#00b894",
         "BB_IR_R": "#f2a600", "BB_IR_I": "#ee7fac", "BB_IR_min_disc": "#6a4ce2"}
LABEL = {"R": r"$\mathcal{R}$", "I": r"$\mathcal{I}$", "C": r"$\mathcal{C}$",
         "cap": r"$\mathcal{DP}^{cap}$", "BB": r"$\mathcal{DP}^{BB}$",
         "BB_IR_min": r"$\mathcal{DP}^{BB,IR(\min)}$", "BB_IR_R": r"$\mathcal{DP}^{BB,IR(\mathcal{R})}$",
         "BB_IR_I": r"$\mathcal{DP}^{BB,IR(\mathcal{I})}$", "BB_IR_min_disc": r"$\mathcal{DP}^{BB,IR(\min)}_{x_{i,t}}$"}
GREY = "#666666"


# ---------------------------------------------------------------------------------------------- models
def benchmarks(com):
    """The Q1 models on the same community and contract: R, I (member tables + hourly) and C."""
    m_R, h_R = solve_members(com)
    m_I, h_I = solve_members(com, contract=com.contract)
    t_C, meter_C, m_C, h_C = CommunityModel(com).solve()
    s_C = settlement(meter_C["lambda"], h_C, m_C, m_R, m_I)
    b_C = budget(meter_C["lambda"], meter_C["P_imp"], meter_C["P_exp"], t_C["bill"] + t_C["P"])
    return dict(R=m_R, I=m_I, h_R=h_R, h_I=h_I, h_C=h_C, t_C=t_C, meter_C=meter_C, settle_C=s_C, budget_C=b_C)


def shifted(hourly, com):
    """Energy shifted [kWh/day]: sum over members and hours of |l - l_ref| (the flexibility the members provide)."""
    ref = {m.consumer_id: m.reference_load for m in com.members}
    return float(sum(abs(hourly.loc[i, "l"].values - ref[i]).sum() for i in ref))


def metrics(model, cost, member_cost, P_imp, cap, surplus, b, **extra):
    """One row of the comparison table. Reference points: C for efficiency, R for the value of the community,
    R and I member by member for individual rationality (gain > 0: better off than the benchmark)."""
    cost_R, cost_C = b["R"]["total"].sum(), b["t_C"]["total"]
    gain_I = b["I"]["total"] - member_cost
    gain_R = b["R"]["total"] - member_cost
    return {"model": model, "feasible": True, "cost_DKK": cost,
            "loss_vs_C_DKK": cost - cost_C,
            "value_recovered_pct": 100 * (cost_R - cost) / (cost_R - cost_C),
            "exceedance_kWh": float((P_imp - cap).clip(lower=0).sum()), "peak_kW": float(P_imp.max()),
            "budget_surplus_DKK": surplus,
            "n_worse_than_I": int((gain_I < -EPS).sum()), "n_worse_than_R": int((gain_R < -EPS).sum()),
            "max_loss_vs_I_DKK": max(0.0, -gain_I.min()), "max_loss_vs_R_DKK": max(0.0, -gain_R.min()),
            **extra}


def reference_rows(com, b):
    cap = pd.Series(com.contract.capacity_limit_kW, index=range(24))
    rows, members = [], []
    for name, m, h in (("R", b["R"], b["h_R"]), ("I", b["I"], b["h_I"])):
        f = feeder(h, cap.values)
        rows.append(metrics(name, m["total"].sum(), m["total"], f["P_imp"], cap, float("nan"), b,
                            shifted_kWh=shifted(h, com)))
        members.append(member_table(name, m["total"], b, payment=float("nan")))
    s, meter = b["settle_C"], b["meter_C"]
    # IR bound: with BB, sum_i D_i = community cost >= cost of C, so no pricing scheme (uniform or per member)
    # can bring the IR gap below max(0, cost of C - sum_i min(R_i, I_i))
    best_alone = pd.concat([b["R"]["total"], b["I"]["total"]], axis=1).min(axis=1).sum()
    rows.append(metrics("C", b["t_C"]["total"], s["cost"], meter["P_imp"], cap,
                        b["budget_C"]["surplus"], b, shifted_kWh=shifted(b["h_C"], com),
                        sum_min_RI_DKK=best_alone, IR_bound_DKK=max(0.0, b["t_C"]["total"] - best_alone)))
    members.append(member_table("C", s["cost"], b, payment=s["payment"]))
    return rows, members


def member_table(model, member_cost, b, payment, slack=0.0):
    return pd.DataFrame({"model": model, "archetype": b["R"]["archetype"], "cost_DKK": member_cost,
                         "payment_DKK": payment, "gain_vs_I_DKK": b["I"]["total"] - member_cost,
                         "gain_vs_R_DKK": b["R"]["total"] - member_cost, "IR_slack_DKK": slack})


def run_dp(com, variant, b, args, start):
    """Solve one DP variant; returns (row, member table, DPModel), the last two None if not solved.
    start: cap_start() of the same community, the LP start of every variant but cap."""
    ir = DPModel.VARIANTS[variant]["ir"]
    bench = {"I": b["I"]["total"], "R": b["R"]["total"],
             "min": pd.concat([b["R"]["total"], b["I"]["total"]], axis=1).min(axis=1)}.get(ir)
    dp = DPModel(com, variant, benchmark=bench, threads=args.threads, time_limit=args.time_limit)
    print(f"  DP^{variant:<13}", end=" ", flush=True)
    try:
        ok = dp.solve(start=None if variant == "cap" else start)
    except Exception as e:                      # record the failure and go on with the next variant
        print(f"error: {e}", flush=True)
        return {"model": variant, "feasible": None, "status": f"error: {e}"}, None, None
    if not ok:
        status = "infeasible" if ok is False else "unknown (time limit, no feasible point)"
        print(f"{status} ({dp.solve_time:.1f} s)", flush=True)
        return {"model": variant, "feasible": False if ok is False else None, "status": status,
                "solve_time_s": dp.solve_time}, None, None
    total, meter, members, hourly = dp.results()
    # IR gap of a member: how much it would have to be compensated to be as well off as its benchmark,
    # max(0, cost - benchmark). (Not the slack variable itself: only the SUM of slacks is held at its optimum,
    # so a single slack can exceed the member's real gap in the welfare stage.)
    if ir is not None:
        members["IR_slack"] = (members["cost"] - members["benchmark"]).clip(lower=0)
    blocking = members.index[members["IR_slack"] > EPS].tolist()
    row = metrics(variant, total["cost"], members["cost"], meter["P_imp"], meter["cap"],
                  total["budget_surplus"], b, IR_slack_total_DKK=members["IR_slack"].sum(),
                  status="solved", shifted_kWh=shifted(hourly.reset_index().set_index(["member", "t"]), com),
                  blocking_members=" ".join(blocking), n_indifferent=len(dp.indifference()),
                  proven_by_LP=" ".join(dp.proven_by_lp),
                  solve_time_s=total["solve_time_s"], binaries=total["binaries"],
                  welfare_mip_gap=dp.gaps.get("welfare", 0.0))
    print(f"cost {total['cost']:.2f}  surplus {total['budget_surplus']:+.2f}  "
          f"worse than I/R {row['n_worse_than_I']}/{row['n_worse_than_R']}  {total['solve_time_s']:.0f} s",
          flush=True)
    return row, member_table(variant, members["cost"], b, members["payment"], members["IR_slack"]), dp


# ---------------------------------------------------------------------------------------------- base case
def base(args):
    out = OUT / "base"
    out.mkdir(parents=True, exist_ok=True)
    com = load_community("base", day="d1")
    print("Base case (d1): Q1 benchmarks", flush=True)
    b = benchmarks(com)
    rows, members = reference_rows(com, b)
    start = cap_start(com, args.threads, args.time_limit)

    meter_C = b["meter_C"]
    prices = pd.DataFrame({"p_DA": com.energy_price, "pi_imp": None, "pi_exp": None,
                           "lambda_C": meter_C["lambda"].values, "gamma_C": meter_C["gamma"].values},
                          index=pd.Index(range(24), name="t"))
    imports = pd.DataFrame({"cap_limit": com.contract.capacity_limit_kW, "R": feeder(b["h_R"], 0)["P_imp"].values,
                            "C": meter_C["P_imp"].values}, index=prices.index)
    checks, indiff = {}, []
    print("DP variants", flush=True)
    for v in args.variants or BASE_VARIANTS:
        row, mt, dp = run_dp(com, v, b, args, start)
        rows.append(row)
        if dp is None:
            continue
        members.append(mt)
        _, meter, _, hourly = dp.results()
        prices["pi_imp"], prices["pi_exp"] = list(dp.pi_imp.values()), list(dp.pi_exp.values())
        prices[f"x_{v}"] = meter["x"].values
        imports[v] = meter["P_imp"].values
        checks[v] = dp.checks()
        ind = dp.indifference()
        ind.insert(0, "model", v)
        indiff.append(ind)
        if DPModel.VARIANTS[v]["disc"]:
            hourly["x"].unstack("t").to_csv(out / f"prices_per_member_{v}.csv", float_format="%.4f")
        pd.DataFrame(rows).to_csv(out / "summary.csv", index=False, float_format="%.4f")   # saved as it goes

    summary = pd.DataFrame(rows)
    members = pd.concat(members).rename_axis("member").reset_index()
    summary.to_csv(out / "summary.csv", index=False, float_format="%.4f")
    members.to_csv(out / "members.csv", index=False, float_format="%.4f")
    prices.to_csv(out / "prices.csv", float_format="%.4f")
    imports.to_csv(out / "imports.csv", float_format="%.4f")
    pd.DataFrame(checks).T.to_csv(out / "checks.csv", float_format="%.3e")
    if indiff:
        pd.concat(indiff, ignore_index=True).to_csv(out / "indifference.csv", index=False, float_format="%.4f")

    fig_prices(prices, imports, out / "fig_q2_prices.png")
    if "x_cap" in prices:
        fig_prices_cap(prices, imports, out / "fig_q2_prices_cap.png")      # no labels: see the grid
    if indiff:
        fig_indifference(pd.concat(indiff, ignore_index=True), list(com.member_ids), out / "fig_q2_indifference.png")
    fig_members(members, out / "fig_q2_members.png")
    fig_steps(summary, out / "fig_q2_steps.png")
    disc = out / "prices_per_member_BB_IR_min_disc.csv"
    if disc.exists() and "lambda_C" in prices:
        fig_prices_per_member(pd.read_csv(disc, index_col="member"), prices, out / "fig_q2_prices_per_member.png")
    print(f"\nwritten to {out}")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary.drop(columns=["blocking_members"], errors="ignore").round(2).to_string(index=False))


# ---------------------------------------------------------------------------------------------- sweep
def sweep(args):
    out = OUT / "sweep_cap"
    out.mkdir(parents=True, exist_ok=True)
    base_com = load_community("base", day="d1")
    rows = []
    for f in args.f or SWEEP_F:
        com = with_contract(base_com, cap_factor=f)
        print(f"f = {f}: Q1 benchmarks", flush=True)
        b = benchmarks(com)
        ref, _ = reference_rows(com, b)
        start = cap_start(com, args.threads, args.time_limit)
        for r in ref:
            rows.append({"f": f, **r})
        for v in args.variants or SWEEP_VARIANTS:
            row, _, _ = run_dp(com, v, b, args, start)
            rows.append({"f": f, **row})
        pd.DataFrame(rows).to_csv(out / "sweep.csv", index=False, float_format="%.4f")   # saved as it goes
    df = pd.DataFrame(rows)
    fig_sweep(df, out / "fig_q2_sweep_cap.png", f_slack=cap_slack_factor(base_com))
    print(f"\nwritten to {out}")


# ---------------------------------------------------------------------------------------------- figures
def style(ax):
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors="#444444")
    ax.set_axisbelow(True)                       # grid behind the bars


def shade_binding(axes, imports, model="C", tol=1e-4):
    """Light band over the hours where the import of `model` sits at the cap (hour t spans t-0.5..t+0.5)."""
    hours = imports.index[imports[model] >= imports["cap_limit"] - tol]
    for ax in axes:
        for h in hours:
            ax.axvspan(h - 0.5, h + 0.5, color="#f1f1f1", lw=0, zorder=0)
    return len(hours)


def fig_prices(prices, imports, path, steps=("cap", "BB", "BB_IR_min")):
    """The three steps: posted prices (top) and the import at the meter against the cap (bottom)."""
    t = prices.index
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    a.step(t, prices["pi_imp"], where="mid", color=GREY, ls="--", lw=1.2, label="discounted import price")
    a.step(t, prices["pi_exp"], where="mid", color=GREY, ls=":", lw=1.2, label="discounted export price")
    for v in [v for v in steps if f"x_{v}" in prices]:          # cap on top, dashed: it equals BB outside 19-20
        a.step(t, prices[f"x_{v}"], where="mid", color=COLOR[v], lw=1.6 if v == "cap" else 2,
               ls=(0, (3, 2)) if v == "cap" else "-", zorder=3 if v == "cap" else 2, label=LABEL[v])
    a.set_ylabel("price [DKK/kWh]")
    a.legend(fontsize=8, ncol=5, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    b.step(t, imports["cap_limit"], where="mid", color=GREY, ls="--", lw=1.2, label="cap")
    for v in [v for v in steps if v in imports]:
        b.step(t, imports[v], where="mid", color=COLOR[v], lw=2, label=LABEL[v])
    b.set_ylabel("import at the meter [kW]")
    b.set_xlabel("hour")
    b.set_xticks(range(0, 24, 2))
    shade_binding((a, b), imports)
    b.fill_between([], [], color="#f1f1f1", label=r"cap binds in $\mathcal{C}$")
    b.legend(fontsize=8, ncol=5, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    for ax in (a, b):
        style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


MARGINAL = {12: "L4", 10: "L3", 11: "L3", 13: "L3", 14: "L3", 15: "L2", 9: "L1", 16: "L1", 17: "L1"}


def fig_prices_cap(prices, imports, path, indiff=None):
    """Step 3: DP^cap against C only. Top: the posted price on the duals of C, with the meter prices as
    references. Bottom: same import as C, against the cap and the no-contract import R."""
    t = prices.index
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    a.step(t, prices["pi_imp"], where="mid", color=GREY, ls="--", lw=1.2, label="discounted import price")
    a.step(t, prices["pi_exp"], where="mid", color=GREY, ls=":", lw=1.2, label="discounted export price")
    a.step(t, prices["lambda_C"], where="mid", color=COLOR["C"], lw=3, alpha=0.35,
           label=r"$\lambda^{\mathcal{C}}$ (duals of $\mathcal{C}$)")
    a.step(t, prices["x_cap"], where="mid", color=COLOR["cap"], lw=1.8,
           label=r"$x_t$ posted by $\mathcal{DP}^{cap}$")
    a.set_ylabel("price [DKK/kWh]")
    a.set_ylim(top=prices["x_cap"].max() + 0.4)
    a.legend(fontsize=8, frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    b.step(t, imports["cap_limit"], where="mid", color=GREY, ls="--", lw=1.2, label="cap")
    b.step(t, imports["R"], where="mid", color=GREY, ls=":", lw=1.4, label=r"no contract ($\mathcal{R}$)")
    b.step(t, imports["C"], where="mid", color=COLOR["C"], lw=3, alpha=0.35, label=r"$\mathcal{C}$")
    b.step(t, imports["cap"], where="mid", color=COLOR["cap"], lw=1.8, label=r"$\mathcal{DP}^{cap}$")
    b.set_ylabel("import at the meter [kW]")
    b.set_xlabel("hour")
    b.set_xticks(range(0, 24, 2))
    shade_binding((a, b), imports)
    b.fill_between([], [], color="#f1f1f1", label=r"cap binds in $\mathcal{C}$")
    b.legend(fontsize=8, frameon=False, ncol=5, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    for ax in (a, b):
        style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_indifference(indiff, members_order, path, model="cap"):
    """Step 3: where the members are indifferent at the posted prices of `model` (member x hour map).
    A cell is filled when at least one of the member's assets has a non-unique best response in that hour."""
    from matplotlib.colors import ListedColormap
    d = indiff[indiff["model"] == model]
    cells = set(zip(d["member"], d["t"]))
    grid = pd.DataFrame(0, index=members_order, columns=range(24))
    for m, t in cells:
        grid.loc[m, t] = 1
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.imshow(grid.values, cmap=ListedColormap(["#f2f2f2", COLOR["cap"]]), vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(24), range(24), fontsize=8)
    ax.set_yticks(range(len(members_order)), members_order, fontsize=8)
    ax.set_xticks([x - 0.5 for x in range(1, 24)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(members_order))], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for y in (3.5, 7.5, 11.5):                                           # separate the slope classes
        ax.axhline(y, color="#444444", lw=1)
    ax.set_xlabel("hour")
    for s_ in ax.spines.values():
        s_.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_members(members, path):
    """Who gains: every member's gain against its IR benchmark min(R_i, I_i) [DKK/day] under C's dual
    settlement and the DP steps (member x model heat map; > 0 better off, < 0 blocks IR)."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    models = [m for m in ("C", "cap", "BB", "BB_IR_min", "BB_IR_min_disc") if m in set(members["model"])]
    order = list(dict.fromkeys(members["member"]))              # Table 9 order: slope, then assets
    g = pd.DataFrame({m: members[members["model"] == m].set_index("member")
                      .loc[order, ["gain_vs_I_DKK", "gain_vs_R_DKK"]].min(axis=1) for m in models})
    lim = float(g.abs().max().max())
    cmap = LinearSegmentedColormap.from_list("div", ["#d6423a", "#efefef", "#257de0"])
    fig, ax = plt.subplots(figsize=(6.4, 6.8))
    im = ax.imshow(g.values, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for y in range(len(order)):                                 # the gain in every cell; < 0 blocks IR
        for x in range(len(models)):
            v = g.values[y, x]
            ax.text(x, y, f"{v:+.1f}" if abs(v) >= 0.05 else "0", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 * lim else "#191919")
    ax.set_xticks(range(len(models)), [LABEL[m] for m in models], fontsize=8, rotation=20, ha="right")
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.set_xticks([x - 0.5 for x in range(1, len(models))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(order))], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for y in (3.5, 7.5, 11.5):                                           # separate the slope classes
        ax.axhline(y, color="#444444", lw=1)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label(r"gain vs $\min(\mathcal{R}_i, \mathcal{I}_i)$ [DKK/day]", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_steps(summary, path):
    """The three-step decomposition: what each requirement costs and what it buys."""
    steps = [m for m in ("C", "cap", "BB", "BB_IR_min", "BB_IR_R", "BB_IR_I", "BB_IR_min_disc")
             if m in set(summary["model"])]
    s = summary.set_index("model").loc[steps]
    labels = [LABEL[m] for m in steps]
    colors = [COLOR[m] for m in steps]
    panels = [("loss_vs_C_DKK", r"welfare loss vs $\mathcal{C}$ [DKK/day]"),
              ("budget_surplus_DKK", "manager's budget surplus [DKK/day]"),
              ("n_worse_than_I", r"members worse off than $\mathcal{I}$"),
              ("n_worse_than_R", r"members worse off than $\mathcal{R}$")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, (col, title) in zip(axes, panels):
        v = s[col].fillna(0)
        ax.bar(range(len(steps)), v, color=colors, width=0.6)
        for k, val in enumerate(v):                               # zero or invisible bars: write the value
            if abs(val) < 0.02 * max(v.abs().max(), 1e-9):
                ax.text(k, 0, "0" if abs(val) < 0.005 else f"{val:.2f}", ha="center", va="bottom", fontsize=8,
                        color="#444444")
        ax.set_xticks(range(len(steps)), labels, rotation=30, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9, loc="left")
        ax.axhline(0, color=GREY, lw=0.8)
        style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def cap_slack_factor(base_com):
    """Cap factor above which the cap no longer binds: the peak import of C without a binding cap,
    divided by the cap per unit of f (the cap scales linearly with f)."""
    loose = with_contract(base_com, cap_factor=100.0)
    peak = float(pd.Series(CommunityModel(loose).solve()[1]["P_imp"]).max())
    per_f = float(pd.Series(with_contract(base_com, cap_factor=1.0).contract.capacity_limit_kW).max())
    return peak / per_f


def break_even(df):
    """Cap factor at which the contract starts to pay: cost of C = sum_i min(R_i, I_i), linear in between."""
    if "sum_min_RI_DKK" not in df:
        return None
    c = df[df["model"] == "C"].sort_values("f")
    m = (c["sum_min_RI_DKK"] - c["cost_DKK"]).to_numpy()
    f = c["f"].to_numpy()
    for k in range(len(f) - 1):
        if m[k] < 0 <= m[k + 1]:
            return f[k] + (f[k + 1] - f[k]) * (-m[k]) / (m[k + 1] - m[k])
    return None


def fig_prices_per_member(xi, prices, path):
    """Per-member prices x_{i,t} of BB_IR_min_disc against the uniform price that reproduces C (the duals of C):
    member x hour heat map of x_{i,t} - lambda^C_t [DKK/kWh]; > 0 the member pays more than under C's duals."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    xi.columns = xi.columns.astype(int)
    d = xi.sub(prices["lambda_C"], axis=1)
    lim = float(d.abs().max().max())
    cmap = LinearSegmentedColormap.from_list("div", ["#d6423a", "#efefef", "#257de0"])   # same as fig_members: blue > 0
    fig, ax = plt.subplots(figsize=(9, 4.8))
    im = ax.imshow(d.values, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_xticks(range(24), range(24), fontsize=8)
    ax.set_yticks(range(len(d)), d.index, fontsize=8)
    ax.set_xticks([x - 0.5 for x in range(1, 24)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(d))], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    for y in (3.5, 7.5, 11.5):                                           # separate the slope classes
        ax.axhline(y, color="#444444", lw=1)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.set_xlabel("hour")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label(r"$x_{i,t}-\lambda^{\mathcal{C}}_t$ [DKK/kWh]", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def uniform_ir_threshold(df, tol=1e-3):
    """Smallest f from which the uniform-price IR variant meets IR (zero IR gap) at every larger f too."""
    u = df[(df["model"] == "BB_IR_min") & (df["status"] == "solved")].sort_values("f")
    f_ir = None
    for f, gap in zip(u["f"][::-1], u["IR_slack_total_DKK"][::-1]):
        if gap > tol:
            break
        f_ir = f
    return f_ir


def fig_sweep(df, path, f_slack=None):
    """Along the cap tightness: what each requirement costs, and how far IR is from feasible."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
    for v in [m for m in ("cap", "BB", "BB_IR_min", "BB_IR_min_disc") if m in set(df["model"])]:
        d = df[(df["model"] == v) & (df["status"] == "solved")].sort_values("f")
        kw = dict(color=COLOR[v], marker="o", ms=5, lw=2, label=LABEL[v])
        axes[0].plot(d["f"], d["loss_vs_C_DKK"], **kw)
        if DPModel.VARIANTS[v]["ir"] is not None:
            axes[1].plot(d["f"], d["IR_slack_total_DKK"], **kw)
            axes[2].plot(d["f"], d["blocking_members"].fillna("").str.split().str.len(), **kw)
        if v == "cap":
            axes[0].plot([], [], " ", label="")                        # keep legend order stable
    if "IR_bound_DKK" in df:
        c = df[df["model"] == "C"].sort_values("f")
        axes[1].plot(c["f"], c["IR_bound_DKK"], color=GREY, ls="--", lw=1.2,
                     label="lower bound, any prices")
        axes[1].legend(fontsize=8, frameon=False)
    axes[0].set_title(r"welfare loss vs $\mathcal{C}$ [DKK/day]", fontsize=9, loc="left")
    axes[1].set_title("IR gap [DKK/day]", fontsize=9, loc="left")
    axes[2].set_title("number of blocking members", fontsize=9, loc="left")
    f_star = break_even(df)
    f_ir = uniform_ir_threshold(df)
    fs = sorted(set(df["f"]))
    ticks = [f for f in (1.0, 1.3, 1.5, 2, 3, 5, 7, 10) if fs[0] <= f <= fs[-1]]
    for ax in axes:
        ax.axvline(1.3, color=GREY, ls="--", lw=0.8)
        if f_star is not None:
            ax.axvline(f_star, color=GREY, ls=":", lw=1.2)
        if f_slack is not None and f_slack <= fs[-1]:
            ax.axvspan(f_slack, fs[-1] * 1.05, color="#f1f1f1", lw=0, zorder=0)
        if f_ir is not None:
            ax.axvline(f_ir, color=COLOR["BB_IR_min"], ls="-.", lw=1.0)
        if fs[-1] / fs[0] > 2.5:                             # wide sweep: log axis keeps 1.0-1.3 readable
            ax.set_xscale("log")
            ax.set_xticks(ticks, [f"{f:g}" for f in ticks])
            ax.minorticks_off()
        ax.set_xlim(fs[0] * 0.97, fs[-1] * 1.05)
        ax.set_xlabel(r"cap energy factor $f^{cap}$")
        style(ax)
    for ax in axes:                                          # after autoscaling: write the labels at the top
        y = ax.get_ylim()[1]
        ax.text(1.3, y, " base", fontsize=7, color=GREY, va="top")
        if f_star is not None:                               # one line lower, so it clears the base label
            ax.text(f_star, y - 0.07 * (y - ax.get_ylim()[0]), f" $f^{{*}}$={f_star:.2f}", fontsize=7,
                    color=GREY, va="top")
        if f_ir is not None:
            ax.text(f_ir, y - 0.07 * (y - ax.get_ylim()[0]), f"uniform IR met ", fontsize=7,
                    color=COLOR["BB_IR_min"], va="top", ha="right")
        if f_slack is not None and f_slack <= fs[-1]:
            ax.text(f_slack, y, f" cap slack\n $f^{{cap}}\\geq${f_slack:.1f}", fontsize=7, color=GREY, va="top")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=["base", "sweep", "all"])
    ap.add_argument("--variants", nargs="*", help="DP variants to run (default: all for base, 4 for sweep)")
    ap.add_argument("--f", nargs="*", type=float, help=f"cap factors of the sweep (default {SWEEP_F})")
    ap.add_argument("--threads", type=int, default=1, help="Gurobi threads (default 1)")
    ap.add_argument("--time-limit", type=float, default=300, help="seconds per solve stage (default 300)")
    ap.add_argument("--fast", action="store_true", help="all cores (Gurobi's default), normal priority")
    ap.add_argument("--out", type=Path, help=f"output folder (default {OUT})")
    args = ap.parse_args()
    if args.out:
        OUT = args.out
    import gurobipy as gp
    if args.fast:
        args.threads = 0                # 0 = Gurobi picks: every core
    else:
        try:
            os.nice(15)                 # low priority: the machine stays responsive
        except (AttributeError, OSError):
            pass
    gp.setParam("Threads", args.threads)   # also for the Q1 LPs (R, I, C) and the best-response checks
    if args.experiment in ("base", "all"):
        base(args)
    if args.experiment in ("sweep", "all"):
        sweep(args)
