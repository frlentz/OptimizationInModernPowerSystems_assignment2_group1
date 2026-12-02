from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.data_loader import load_community
from src.q1.model_C import CommunityModel
from src.q1.model_R_I import feeder, solve_members
from src.q1.settlement import budget, settlement

OUT = Path(__file__).resolve().parents[2] / "results" / "q1" / "base"
COL = {"R": "#8a8984", "I": "#eb6834", "C": "#2a78d6"}          
ASSETS = ["none", "PV", "BAT", "PV+BAT"]


def solve_base():
    # Solve R, I and C on the base case and return everything the tables and the figure need
    com = load_community("base", day="d1")
    cap = com.contract.capacity_limit_kW
    mR, hR = solve_members(com)
    mI, hI = solve_members(com, contract=com.contract)
    total_C, meter, mC, hC = CommunityModel(com).solve()
    imports = pd.DataFrame({"R": feeder(hR, cap)["P_imp"], "I": feeder(hI, cap)["P_imp"], "C": meter["P_imp"],
                            "cap": meter["cap"]})
    return com, mR, mI, total_C, meter, mC, hC, imports


def summary_table(mR, mI, total_C, mC, imports):
    # Table 1: community cost and its parts (DKK/day) and what the DSO meters (kWh, kW), for R, I and C.
    exc = lambda P: (P - imports["cap"]).clip(lower=0)
    t = pd.DataFrame({
        "R": [mR["total"].sum(), mR["C"].sum(), mR["P"].sum(), mR["D_L"].sum()],
        "I": [mI["total"].sum(), mI["C"].sum(), mI["P"].sum(), mI["D_L"].sum()],
        "C": [total_C["total"], total_C["bill"] + mC["C"].sum(), total_C["P"], mC["D_L"].sum()],
    }, index=["community cost [DKK/day]", "  energy + tariffs + PV cost", "  penalty", "  disutility"])
    t.loc["gain vs R [DKK/day]"] = t.loc["community cost [DKK/day]", "R"] - t.loc["community cost [DKK/day]"]
    for m in ["R", "I", "C"]:
        t.loc["import [kWh/day]", m] = imports[m].sum()
        t.loc["peak import [kW]", m] = imports[m].max()
        t.loc["exceedance above the cap [kWh]", m] = exc(imports[m]).sum()
        t.loc["hours above the cap", m] = (exc(imports[m]) > 1e-6).sum()
    return t


def by_type(st, column):
    # The member values of `column` as a 4 x 4 grid: load slope (rows) x assets (columns).
    slope = st["archetype"].str.split("+").str[0]
    assets = st["archetype"].apply(lambda a: "+".join(a.split("+")[1:]) or "none")
    return st.assign(slope=slope, assets=assets).pivot(index="slope", columns="assets", values=column)[ASSETS]


def hourly_figure(imports):
    # Figure: the import the DSO meters under R, I and C, hour by hour, against the cap.
    fig, ax = plt.subplots(figsize=(6.5, 3.2), constrained_layout=True)
    t = imports.index
    for m, label in [("R", "R: no contract"), ("I", "I: individual contracts"), ("C", "C: community contract")]:
        ax.plot(t, imports[m], color=COL[m], lw=2, label=label)
    ax.plot(t, imports["cap"], color="#0b0b0b", lw=1.2, ls=(0, (4, 3)), zorder=5)   # on top: C runs along it
    ax.text(18.2, imports["cap"].iloc[0] + 0.5, f"cap {imports['cap'].iloc[0]:.2f} kW", fontsize=8, color="#0b0b0b")
    ax.set_xlabel("hour of the day")
    ax.set_ylabel("import at the feeder [kW]")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlim(0, 23)
    ax.set_ylim(0, None)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e5e4e0", lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("The contract flattens the midday peak: C holds the import exactly at the cap",
                 loc="left", fontsize=9)
    fig.savefig(OUT / "fig_q1_hourly_import.png", dpi=200)
    fig.savefig(OUT / "fig_q1_hourly_import.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    com, mR, mI, total_C, meter, mC, hC, imports = solve_base()

    t1 = summary_table(mR, mI, total_C, mC, imports)
    t1.to_csv(OUT / "base_summary.csv")
    print("Table 1 - base case, R vs I vs C")
    print(t1.round(2).to_string())

    st = settlement(meter["lambda"], hC, mC, mR, mI)
    gR, gI = by_type(st, "gain_vs_R"), by_type(st, "gain_vs_I")
    pd.concat({"gain vs R": gR, "gain vs I": gI}).to_csv(OUT / "settlement_by_type.csv")
    bd = budget(meter["lambda"], meter["P_imp"], meter["P_exp"], total_C["bill"] + total_C["P"])
    bd["congestion rent sum_t gamma_t P_imp_t"] = (meter["gamma"] * meter["P_imp"]).sum()   # Q1: is the surplus the rent?
    bd = pd.Series(bd, name="DKK/day")
    bd.to_csv(OUT / "budget.csv")
    print("\nTable 2 - settlement of C: gain of each member [DKK/day] (> 0: better off in C)")
    print("vs R (no contract)\n" + gR.round(2).to_string())
    print("vs I (own contract)\n" + gI.round(2).to_string())
    print(f"better off than R: {(st.gain_vs_R > 1e-6).sum()} of 16; better off than I: {(st.gain_vs_I > 1e-6).sum()} of 16")
    print("\nManager's budget [DKK/day]\n" + bd.round(2).to_string())

    hourly_figure(imports)
    print(f"\nwrote fig_q1_hourly_import, base_summary, settlement_by_type, budget to {OUT}")
