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
ALPHAS = [0, 1, 2, 3, 4, 5, 10, 20]                                       # penalty sweep; 10 = base case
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
    for ax, model in zip(axes, ["C", "I"]):
        Z = df.pivot(index="f", columns="beta", values=f"gain_{model}").loc[fs, betas].values
        x, y = np.arange(len(betas)), np.arange(len(fs))
        im = ax.pcolormesh(x, y, Z, cmap=DIVERGING, norm=norm, shading="nearest")
        ax.contour(x, y, Z, levels=[0.0], colors="#0b0b0b", linewidths=1.4)
        ax.plot(betas.index(0.75), fs.index(1.3), marker="o", ms=7, mfc="white", mec="#0b0b0b", mew=1.4)
        ax.set_xticks(x, [f"{b:g}" for b in betas], rotation=90)
        ax.set_yticks(y, [f"{f:g}" for f in fs])
        ax.set_title(rf"$\mathcal{{{model}}}$", loc="left", fontsize=10)
        ax.set_xlabel(r"discount $\beta^{DSO}$")
    axes[0].set_ylabel(r"cap factor $f^{cap}$")
    cb = fig.colorbar(im, ax=axes, shrink=0.9)
    cb.set_label(r"gain against $\mathcal{R}$ [DKK/day]")
    fig.savefig(OUT / "fig_q1_gain_map.png", dpi=200)
    fig.savefig(OUT / "fig_q1_gain_map.pdf")
    plt.close(fig)


def break_even(d, col):
    # Smallest discount at which the gain in column `col` is >= 0, interpolated between grid points (nan: never).
    d = d.sort_values("beta")
    pays = (d[col] >= 0).values
    if not pays.any():
        return np.nan
    k = pays.argmax()
    if k == 0:
        return d.beta.iloc[0]
    b0, b1, g0, g1 = d.beta.iloc[k - 1], d.beta.iloc[k], d[col].iloc[k - 1], d[col].iloc[k]
    return b0 - g0 * (b1 - b0) / (g1 - g0)


def break_even_table(df):
    # Table: per cap, the break-even discount of C and I, and the DSO's cost per kWh removed under C at that discount.
    rows = []
    for f, d in df.groupby("f"):
        d = d.sort_values("beta")
        b = break_even(d, "gain_C")
        drev = np.interp(b, d.beta, d.drev_C)                    # nan if C never pays
        exc = d.exc_R.iloc[0]
        rows.append({"f": f, "cap_kW": d.cap_kW.iloc[0], "exc_R": exc, "beta_C": b, "beta_I": break_even(d, "gain_I"),
                     "drev_C": drev, "cost_per_kWh_C": -drev / exc if exc > 0 else np.nan})
    return pd.DataFrame(rows)


def run_penalty(alphas=ALPHAS):
    # R, I and C at the base discount and cap, for each penalty alpha [DKK/kWh]
    base = load_community("base", day="d1")
    mR, hR = solve_members(base)
    rows = [run_point(with_contract(base, alpha=a), mR, hR) for a in alphas]
    return pd.DataFrame(rows).assign(alpha=alphas)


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
    for m in ["C", "I"]:
        print(f"  along beta at the base cap: each extra 0.1 of discount adds "
              f"{np.polyfit(d.beta, d['gain_' + m], 1)[0] / 10:.1f} DKK/day to the gain of {m}")

    # Other numbers quoted in the text of Section 1.d
    pool = (df.cost_I - df.cost_C).groupby(df.f).agg(["min", "max"])
    print("\nValue of signing together, D_I - D_C [DKK/day], per cap factor (min and max over beta)")
    print(pool.round(1).to_string())
    print(f"\nlargest exceedance in any contract: C {df.exc_C.max():.2f} kWh, I {df.exc_I.max():.1f} kWh")
    print(f"peak at f = 4: R {df.peak_R.max():.1f} kW, C up to {df[df.f == 4].peak_C.max():.1f} kW")
    base_com = load_community("base", day="d1")
    for f in [0.85, 0.9]:          # how tight can the cap be before C must go above it?
        _, meter, _, _ = CommunityModel(with_contract(base_com, cap_factor=f)).solve()
        print(f"f = {f}: the cap allows {meter['cap'].sum():.1f} kWh/day, C imports {meter['P_imp'].sum():.1f} kWh, "
              f"{meter['E'].sum():.2f} kWh above the cap")

    be = break_even_table(df)
    be.to_csv(OUT / "break_even.csv", index=False)
    print(f"\nBreak-even discount per cap -> {OUT / 'break_even.csv'}")
    print(be.round(2).to_string(index=False))

    pen = run_penalty()
    pen.to_csv(OUT / "penalty.csv", index=False)
    _, meter, _, _ = CommunityModel(base_com).solve()
    print(f"\nPenalty sweep at the base discount and cap -> {OUT / 'penalty.csv'}")
    print(f"largest value of the cap in C at the base case: max_t zeta_t = {meter['gamma'].max():.2f} DKK/kWh")
    cols = ["alpha", "gain_I", "gain_C", "exc_I", "exc_C", "peak_I", "peak_C", "drev_I", "drev_C"]
    print(pen[cols].round(2).to_string(index=False))
    alpha_I = np.interp(0.0, -pen.gain_I, pen.alpha)             # gain_I falls as alpha rises
    print(f"I pays only below alpha = {alpha_I:.2f} DKK/kWh (interpolated between the rows above)")
