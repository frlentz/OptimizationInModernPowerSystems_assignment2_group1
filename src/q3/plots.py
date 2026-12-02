"""Question 3 - figures of the report, from the csv files in results/q3/, written to results/q3/figures/.

    python -m src.q3.plots
"""
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_loader import DATA_DIR
from src.q3.experiments import OUT

FIG = OUT / "figures"
COLOR = {"DP^det": "#257de0", "SDP^E": "#f47230", "SDP^CVaR": "#00b894", "SDP^CC": "#6a4ce2",
         "SDP^All": "#f2a600", "SDP^CVaR-obj": "#ee7fac", "SDP^cap": "#008a17"}
NEUTRAL = "#6b6b6b"
INK = "#191919"
LABEL = {"DP^det": r"$\mathcal{DP}^{det}$", "SDP^E": r"$\mathcal{SDP}^{E}$", "SDP^CC": r"$\mathcal{SDP}^{CC}$",
         "SDP^CVaR": r"$\mathcal{SDP}^{CVaR}$", "SDP^All": r"$\mathcal{SDP}^{All}$", "SDP^CVaR-obj": r"$\mathcal{SDP}^{E,CVaR}$"}

plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2,
                     "axes.edgecolor": "#444444", "text.color": INK, "axes.labelcolor": INK,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False})


def save(fig, name):
    """Write the figure to results/q3/figures/<name>.pdf and .png."""
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


def fig_step1():
    """Share of unseen days above the cap per hour (DP^det against SDP^E), and the sensitivity of the profile to theta."""
    det = pd.read_csv(OUT / "step1_oos_optimistic.csv")
    sdp = pd.read_csv(OUT / "models_oos_SDP^E.csv")
    hours = np.arange(24)
    f_det = np.array([(det[f"exc_{t + 1}"] > 1e-4).mean() for t in hours])
    f_sdp = np.array([(sdp[f"exc_{t + 1}"] > 1e-4).mean() for t in hours])
    week = json.load(open(DATA_DIR / "weekly_profiles.json"))
    rho = np.array(week["days"]["d1"]["reference_load_capacity_factor"])
    sens = 3.0 * np.abs(np.where(rho > 0, rho * np.log(np.where(rho > 0, rho, 1.0)), 0.0))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 3.9), sharex=True, height_ratios=[1.5, 1])
    bw = 0.38
    a1.bar(hours - bw / 2 - 0.02, 100 * f_det, width=bw, color=COLOR["DP^det"], label=LABEL["DP^det"] + r" ($x_8=1.91$)")
    a1.bar(hours + bw / 2 + 0.02, 100 * f_sdp, width=bw, color=COLOR["SDP^E"], label=LABEL["SDP^E"] + r", $N=10$ ($x_8=2.41$)")
    for t in np.flatnonzero(f_det > 0):
        a1.annotate(f"{100 * f_det[t]:.0f}%", (t - bw / 2, 100 * f_det[t]), textcoords="offset points", xytext=(0, 2),
                    ha="center", fontsize=8, color=INK)
    a1.set_ylabel("unseen days above\nthe cap in hour $t$ (%)")
    a1.set_ylim(0, 72)
    a1.legend(loc="upper right", fontsize=8.5)
    a2.bar(hours, sens, width=0.7, color=NEUTRAL)
    a2.set_ylabel(r"$|\partial \ell^{ref}_{i,t}/\partial\theta_i|$" + "\n(kWh)")
    a2.set_xlabel("hour $t$")
    a2.set_xticks(hours[::2])
    a2.set_xlim(-0.7, 23.7)
    save(fig, "fig_q3_step1")


def fig_models():
    """Empirical CDF of the out-of-sample regret; models that post the same prices share a curve."""
    groups = []
    for name in ("DP^det", "SDP^E", "SDP^CC", "SDP^CVaR-obj", "SDP^CVaR", "SDP^All"):
        d = pd.read_csv(OUT / f"models_oos_{name}.csv")
        v = (d["cost"] - d["PI"]).to_numpy()
        for g in groups:
            if np.allclose(g["v"], v, atol=1e-6):
                g["names"].append(name)
                break
        else:
            groups.append(dict(v=v, names=[name]))
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for g in groups:
        v = np.sort(g["v"])
        c = COLOR[g["names"][0]]
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=c,
                label=" = ".join(LABEL[n] for n in g["names"]) + f"   (mean {v.mean():.2f})")
        ax.plot(v.mean(), 0.0, marker="v", ms=8, color=c, clip_on=False, zorder=5)
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xticks([0, 0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(["0", "0.5", "1", "2", "5", "10", "20"])
    ax.set_xlim(-0.03, 30)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"regret $C^n-C^{PI,n}$ on an unseen day (DKK/day; linear below 1, log above)")
    ax.set_ylabel("share of the 100 unseen days")
    ax.legend(loc="lower left", fontsize=8.5, bbox_to_anchor=(0.0, 1.0), ncol=1)
    save(fig, "fig_q3_models_ecdf")


def fig_nstudy():
    """SDP^E against N: mean regret in and out of sample, out-of-sample deficit days, solve time."""
    df = pd.read_csv(OUT / "nstudy.csv")
    s1 = df[df["seed"] == 1].sort_values("N")
    s2 = df[df["seed"] == 2].sort_values("N")
    c = COLOR["SDP^E"]
    hollow = dict(ls="none", marker="s", ms=7, mfc="white", mew=1.5, color=c)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.2, 2.6))
    a1.plot(s1["N"], s1["in_regret_mean"], color=c, ls="--", marker="o", ms=4, lw=1.6, label="in sample, seed 1")
    a1.plot(s1["N"], s1["out_regret_mean"], color=c, marker="o", ms=4, lw=1.6, label="out of sample, seed 1")
    a1.plot(s2["N"], s2["out_regret_mean"], label="out of sample, seed 2", **hollow)
    a1.set_title("mean regret (DKK/day)", fontsize=9, loc="left")
    a2.plot(s1["N"], 100 * s1["out_deficit_freq"], color=c, marker="o", ms=4, lw=1.6)
    a2.plot(s2["N"], 100 * s2["out_deficit_freq"], **hollow)
    a2.set_title("unseen days with a deficit (%)", fontsize=9, loc="left")
    a2.set_ylim(0, 90)
    a3.plot(s1["N"], s1["time"], color=c, marker="o", ms=4, lw=1.6)
    a3.plot(s2["N"], s2["time"], **hollow)
    a3.set_yscale("log")
    a3.set_title("solve time (s)", fontsize=9, loc="left")
    for a in (a1, a2, a3):
        a.set_xlabel("in-sample scenarios $N$")
        a.set_xticks(s1["N"])
    fig.legend(*a1.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, "fig_q3_nstudy")


def fig_eps():
    """Out of sample: member-days worse off than alone against days with a manager deficit, one point per eps."""
    df = pd.read_csv(OUT / "epsstudy.csv")
    base = df[df["model"] == "SDP^E"].iloc[0]
    offsets = {("SDP^CC", 0.1): (-4, 8), ("SDP^CC", 0.2): (8, -4), ("SDP^CC", 0.3): (8, -4), ("SDP^CC", 0.5): (-20, 6),
               ("SDP^CVaR", 0.1): (-62, 5), ("SDP^CVaR", 0.2): (-10, -14), ("SDP^CVaR", 0.3): (-6, 7),
               ("SDP^CVaR", 0.5): (2, -13), ("SDP^CVaR", 1.0): (5, -12)}
    fig, ax = plt.subplots(figsize=(6.0, 3.9))
    for name in ("SDP^CC", "SDP^CVaR"):
        d = df[df["model"] == name].sort_values("level")
        x, y = 100 * d["out_ir_freq_member"].to_numpy(), 100 * d["out_deficit_freq"].to_numpy()
        ax.plot(x, y, color=COLOR[name], lw=1.5, label=LABEL[name])
        dearer = (d["out_cost_mean"] > base["out_cost_mean"] + 0.1).to_numpy()
        ax.plot(x[~dearer], y[~dearer], ls="none", marker="o", ms=6, color=COLOR[name])
        ax.plot(x[dearer], y[dearer], ls="none", marker="o", ms=7.5, mfc="white", mew=1.8, color=COLOR[name])
        for (_, row), xi, yi in zip(d.iterrows(), x, y):
            lvl = round(float(row["level"]), 2)
            txt = rf"$\varepsilon$={lvl:g}" + (" (= All)" if name == "SDP^CVaR" and lvl == 0.1 else "")
            ax.annotate(txt, (xi, yi), textcoords="offset points", xytext=offsets.get((name, lvl), (6, 4)), fontsize=8,
                        color="#333333")
    ax.plot(100 * base["out_ir_freq_member"], 100 * base["out_deficit_freq"], ls="none", marker="D", ms=8, mfc="white",
            mew=1.8, color=COLOR["SDP^E"], label=LABEL["SDP^E"])
    dear = df[df["out_cost_mean"] > base["out_cost_mean"] + 0.1]["out_cost_mean"]
    if len(dear):
        ax.plot([], [], ls="none", marker="o", ms=7.5, mfc="white", mew=1.8, color=NEUTRAL,
                label=f"hollow: other prices, +{dear.mean() - base['out_cost_mean']:.2f} DKK/day")
    ax.set_xlabel("member-days worse off than alone (%)")
    ax.set_ylabel("unseen days with a manager deficit (%)")
    ax.set_ylim(0, 82)
    ax.legend(fontsize=8.5, loc="upper left")
    save(fig, "fig_q3_eps_frontier")


def fig_value():
    """VSS and share of unseen days above the cap, against the penalty and against the width of the uncertainty."""
    studies = [("penalty", "alpha", r"penalty $\alpha^{DSO}$ (DKK/kWh)"),
               ("uncertainty", "width", r"width $w$: $\theta_i\sim U(1-w,\,1+w)$")]
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.2), sharex="col")
    for k, (name, col, label) in enumerate(studies):
        df = pd.read_csv(OUT / f"{name}.csv")
        d = df[df["model"] == "DP^det"].sort_values(col)
        s_ = df[df["model"] == "SDP^E"].sort_values(col)
        a1, a2 = axes[0, k], axes[1, k]
        vss = d["out_cost_mean"].to_numpy() - s_["out_cost_mean"].to_numpy()
        a1.plot(d[col], vss, color=NEUTRAL, marker="o", ms=5)
        for xv, yv in zip(d[col], vss):
            a1.annotate(f"{(0.0 if abs(yv) < 0.005 else yv):.2f}", (xv, yv), textcoords="offset points", xytext=(4, 4), fontsize=8)
        a1.set_ylim(-0.5, 11 if k == 0 else 7.5)
        for frame, m in ((d, "DP^det"), (s_, "SDP^E")):
            a2.plot(frame[col], 100 * frame["out_exceed_freq"], color=COLOR[m], marker="o", ms=5, label=LABEL[m])
        a2.set_ylim(-4, 105)
        a2.set_xlabel(label)
        a2.set_xticks(d[col])
    axes[0, 0].set_ylabel("VSS (DKK/day)")
    axes[1, 0].set_ylabel("unseen days above\nthe cap (%)")
    axes[1, 1].legend(fontsize=8.5, loc="center right")
    fig.tight_layout()
    save(fig, "fig_q3_value")


def fig_cap():
    """Chance-constrained cap: share of days above the cap targeted in sample against achieved out of sample."""
    df = pd.read_csv(OUT / "capstudy.csv")
    alphas = sorted(df["alpha"].unique())
    fig, axes = plt.subplots(1, len(alphas), figsize=(2.6 * len(alphas), 3.0), sharey=True)
    for ax, a in zip(np.atleast_1d(axes), alphas):
        d = df[(df["alpha"] == a) & (df["model"] != "SDP^E")].sort_values("level")
        e = df[(df["alpha"] == a) & (df["model"] == "SDP^E")].iloc[0]
        ax.plot(d["level"], 100 * d["level"], color=NEUTRAL, ls=":", lw=1.2, label=r"target $\varepsilon$")
        ax.plot(d["level"], 100 * d["in_exceed_freq"], color=COLOR["SDP^cap"], ls="--", marker="o", ms=5, label="in sample")
        ax.plot(d["level"], 100 * d["out_exceed_freq"], color=COLOR["SDP^cap"], marker="o", ms=5, label="out of sample")
        ax.axhline(100 * e["out_exceed_freq"], color=COLOR["SDP^E"], lw=1.5, label=r"$\mathcal{SDP}^{E}$ (soft cap), out of sample")
        ax.set_title(rf"$\alpha^{{DSO}}$ = {a:g} DKK/kWh", loc="left", fontsize=9)
        ax.set_xlabel(r"$\varepsilon$ (0 = cap in every scenario)")
    np.atleast_1d(axes)[0].set_ylabel("days above cap (%)")
    np.atleast_1d(axes)[-1].legend(fontsize=7, loc="upper right")
    save(fig, "fig_q3_cap")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_step1, fig_models, fig_nstudy, fig_eps, fig_value, fig_cap):
        try:
            f()
            print("saved", f.__name__)
        except FileNotFoundError as e:
            print("skipped", f.__name__, "-", e.filename)
