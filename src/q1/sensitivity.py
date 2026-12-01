from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from src.data_loader import load_community
from src.q1.contract import with_contract
from src.q1.model_C import CommunityModel
from src.q1.model_R_I import feeder, solve_members

OUT = Path(__file__).resolve().parents[2] / "results" / "q1" / "sensitivity"
BETAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0]       # 0.75 = base case
FACTORS = [0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]
DIVERGING = LinearSegmentedColormap.from_list("gain", ["#c0392b", "#e98b84", "#f0efec", "#86b6ef", "#1c5cab"])

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def dso_revenue_members(com, hourly, members, factor):
    """Tariffs (x factor) on every member's own import / export, plus penalties (R: factor 1, I: 1 - beta)."""
    tariffs = factor * (com.import_tariff * hourly["p_im"] + com.export_tariff * hourly["p_ex"]).sum()
    return tariffs + members["P"].sum()


def run_point(com, mR, hR):
    """Metrics of R, I and C for one contract (R is passed in: it does not depend on the contract)."""
    k = com.contract
    cap = k.capacity_limit_kW
    mI, hI = solve_members(com, contract=k)
    total_C, meter, _, _ = CommunityModel(com).solve()
    fR, fI = feeder(hR, cap), feeder(hI, cap)
    costR = mR["total"].sum()
    revR = dso_revenue_members(com, hR, mR, 1.0)
    revI = dso_revenue_members(com, hI, mI, 1.0 - k.tariff_discount_ratio)
    revC = ((1.0 - k.tariff_discount_ratio) * (com.import_tariff * meter["P_imp"] + com.export_tariff * meter["P_exp"]).sum()
            + total_C["P"])
    return {
        "beta": k.tariff_discount_ratio, "f": k.capacity_limit_daily_energy_factor, "cap_kW": cap[0],
        "cost_R": costR, "cost_I": mI["total"].sum(), "cost_C": total_C["total"],
        "gain_I": costR - mI["total"].sum(), "gain_C": costR - total_C["total"],
        "exc_R": fR["exceedance"].sum(), "exc_I": fI["exceedance"].sum(), "exc_C": meter["E"].sum(),
        "peak_R": fR["P_imp"].max(), "peak_I": fI["P_imp"].max(), "peak_C": meter["P_imp"].max(),
        "rev_R": revR, "drev_I": revI - revR, "drev_C": revC - revR,
    }


def run_grid(betas=BETAS, factors=FACTORS):
    base = load_community("base", day="d1")
    mR, hR = solve_members(base)                       # R: no contract, the same for every grid point
    rows = [run_point(with_contract(base, beta=b, cap_factor=f), mR, hR) for f in factors for b in betas]
    return pd.DataFrame(rows)


def gain_map(df):
    # Heat maps (C, I) of the community gain vs R over beta x f, with the break-even line and the base case marked.
    betas, fs = sorted(df.beta.unique()), sorted(df.f.unique())
    lim = np.abs(df[["gain_C", "gain_I"]].values).max()
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, constrained_layout=True)
    for ax, model, title in zip(axes, ["C", "I"], ["C: community contract", "I: individual contracts"]):
        Z = df.pivot(index="f", columns="beta", values=f"gain_{model}").loc[fs, betas].values
        x, y = np.arange(len(betas)), np.arange(len(fs))
        im = ax.pcolormesh(x, y, Z, cmap=DIVERGING, norm=norm, shading="nearest")
        cs = ax.contour(x, y, Z, levels=[0.0], colors="#0b0b0b", linewidths=1.4)
        ax.clabel(cs, fmt={0.0: "break-even"}, fontsize=7)
        ax.plot(betas.index(0.75), fs.index(1.3), marker="o", ms=7, mfc="white", mec="#0b0b0b", mew=1.4)
        ax.annotate("base case", (betas.index(0.75), fs.index(1.3)), xytext=(6, 6), textcoords="offset points",
                    fontsize=7)
        ax.set_xticks(x, [f"{b:g}" for b in betas], rotation=90)
        ax.set_yticks(y, [f"{f:g}" for f in fs])
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel(r"tariff discount $\beta^{DSO}$")
    axes[0].set_ylabel(r"cap energy factor $f$ (smaller = tighter)")
    cb = fig.colorbar(im, ax=axes, shrink=0.9)
    cb.set_label("community gain vs R [DKK/day]\n(> 0: worth signing)")
    fig.suptitle("Signing together pays from a discount of about 0.5 at the base cap; signing alone needs a much looser cap",
                 fontsize=9, x=0.02, ha="left")
    fig.savefig(OUT / "fig_q1_gain_map.png", dpi=200)
    fig.savefig(OUT / "fig_q1_gain_map.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    df = run_grid()
    df.to_csv(OUT / "sensitivity.csv", index=False)
    gain_map(df)
    print(f"wrote {OUT / 'sensitivity.csv'} ({len(df)} contracts) and fig_q1_gain_map (.png, .pdf)")

    # checks: C never costs more than I; base point reproduces the base case
    print(f"check C <= I everywhere: {(df['cost_C'] <= df['cost_I'] + 1e-6).all()}")
    base = df[(df.beta == 0.75) & (df.f == 1.3)].iloc[0]
    print(f"check base point (beta 0.75, f 1.3): gain_C {base.gain_C:.2f} (model_C: 26.08), "
          f"gain_I {base.gain_I:.2f} (-82.43), exc_R {base.exc_R:.2f} (66.70)")
    print("\nCommunity gain vs R [DKK/day] - C (rows f, columns beta)")
    print(df.pivot(index="f", columns="beta", values="gain_C").round(1).to_string())
    print("\nCommunity gain vs R [DKK/day] - I")
    print(df.pivot(index="f", columns="beta", values="gain_I").round(1).to_string())
    # --- DSO point of view at the base contract (reference R); peak and exceedance are in Table 1 (base_case.py)
    dso = pd.DataFrame({
        "DSO revenue change vs R [DKK/day]": [0.0, base.drev_I, base.drev_C],
        "DSO cost per kWh of congestion removed [DKK/kWh]":
            [np.nan, -base.drev_I / (base.exc_R - base.exc_I), -base.drev_C / (base.exc_R - base.exc_C)],
    }, index=["R", "I", "C"]).T
    dso.to_csv(OUT / "dso_table.csv")
    print(f"\nDSO view at the base contract (beta 0.75, f 1.3, cap {base.cap_kW:.2f} kW) -> {OUT / 'dso_table.csv'}")
    print(dso.round(2).to_string())
    d = df[df.f == 1.3].sort_values("beta")
    slope = np.polyfit(d.beta, d.drev_C, 1)[0] / 10
    print(f"  along beta at the base cap: each extra 0.1 of discount changes the DSO's revenue under C by "
          f"{slope:.1f} DKK/day")
