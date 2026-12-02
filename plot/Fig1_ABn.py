"""
Figure 1 (revision): A/B/n test with one new, smaller arm.

Setting (fully specified in the main text of the revision)
-----------------------------------------------------------
A company tests p = 10 arms and rolls out the top k = 2.
  * Nine established arms with n = 400 users each, and one new arm (arm 10)
    with n = 100 users. Outcome SD = 1.
  * T_j = mean outcome of arm j, so T ~ N_p(mu, diag(1 / n_j)): exactly
    Gaussian with known variances. SE = 0.05 for established arms and
    0.10 for the new arm.
  * True effects mu = (0.20, 0.15, 0.10, 0.05 x 6, 0):
    population winners Top_2(mu) = {1, 2}; the new arm has no effect.
  * Standard rule: Top_2(T). Ours: exponential mechanism with the sum
    utility and regret budget q = 1 (epsilon = 1 / tau = log C(10, 2)).
  * Target: mu_j for each selected arm j.

Implementation note: the data generator draws n_obs i.i.d. rows
X_i ~ N_p(mu, Sigma) with a common n_obs. Unequal arm sizes are encoded
through Sigma: with n_obs = 400, Sigma_jj = 400 / n_j gives
Var(T_j) = Sigma_jj / n_obs = 1 / n_j, i.e. Sigma_jj = 1 for established
arms and 4 for the new arm.

Panels
------
(a) Selection quality: share of runs selecting the population winners
    Top_2(mu), for every method (also those that use plain top-k);
    mean standardized regret is printed and saved to the summary CSV.
(b) Coverage: averaged over selected arms (marginal) and, for the new arm,
    the fraction of runs covering mu_10 among runs where arm 10 is
    selected (conditional). The latter is implied by the per-winner
    guarantee because {10 in S} is a union of events {S = S_o} with
    10 in S_o.
(c) Interval length: median length for established arms and for the new arm
    (no mean polyhedral length, Kivaranovic & Leeb 2019).
Error bars: +/- 2 Monte Carlo standard errors.

Run from the repository root:
    python3 -m plot.Fig1_ABn            # B = 2000, ~1 minute
    python3 -m plot.Fig1_ABn --B 200    # quick check
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

# np.trapz was removed in NumPy 2.4; the inference code still calls it.
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulation.Combined_Sim import simulate_multiple_parameter_settings_compare_hat
from plot.Plot_Function import (
    build_selection_utility_df_from_compare,
    _attach_snoise_to_regret_df,
)

# ============================================================
# Setting
# ============================================================
P = 10
K = 2
N_ESTABLISHED = 400
N_NEW = 100
NEW_ARM = P - 1                       # 0-based index of arm 10

MU = np.array([0.20, 0.15, 0.10] + [0.05] * 6 + [0.00])
N_ARM = np.array([N_ESTABLISHED] * (P - 1) + [N_NEW])
N_OBS = N_ESTABLISHED
SIGMA = np.diag(N_OBS / N_ARM)        # Var(T_j) = 1 / n_j

Q = 1.0
EPSILON = Q * math.log(math.comb(P, K))    # epsilon = 1 / tau = q^{-1} log C(p, k)
ALPHA = 0.05
SEED = 2026
GRID_SIZE = 500
SPAN = 6.0
# Zoom uses one common SE (the mean of the arm SEs), as in the original Fig. 1.
# It attains marginal coverage but not conditional coverage for the noisy new
# arm: the intended illustration that marginal (simultaneous) validity does not
# imply conditional validity. "max" gives a conservative variant for checks.
ZOOM_SIGMA_MODE = "mean"

METHODS = ["Standard", "Zoom Correction", "Polyhedral PSI",
           "Data Splitting", "Randomized PSI"]
LABELS = {
    "Standard": "Naive",
    "Zoom Correction": "Zoom",  # common (mean) SE
    "Polyhedral PSI": "Polyhedral",
    "Data Splitting": "Split 50/50",
    "Randomized PSI": "Ours",
}
COLORS = {
    "Standard": "#7A7A7A",
    "Zoom Correction": "#E6550D",
    "Polyhedral PSI": "#9467BD",
    "Data Splitting": "#2CA02C",
    "Randomized PSI": "#1F77B4",
}


def run(B, zoom_sigma_mode=ZOOM_SIGMA_MODE):
    eps = EPSILON
    setting = dict(setting_id=0, label="A/B/n", setting_label="A/B/n",
                   mu=MU, Sigma=SIGMA)
    out = simulate_multiple_parameter_settings_compare_hat(
        parameter_settings=[setting],
        n_obs=N_OBS,
        data_type="gaussian",
        k=K, B=B, epsilon_list=[eps], methods=METHODS, alpha=ALPHA,
        seed=SEED, grid_size=GRID_SIZE, span=SPAN, verbose=False,
        share_same_data_across_methods=True, sigma="known",
        zoom_sigma_mode=zoom_sigma_mode,
    )
    return out, eps


def _mc_se_prop(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    return np.sqrt(x.mean() * (1 - x.mean()) / n) if n > 0 else np.nan


def _mc_se_median(x, n_boot=500, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    rng = np.random.default_rng(seed)
    meds = [np.median(rng.choice(x, len(x))) for _ in range(n_boot)]
    return float(np.std(meds))


def summarize(out, eps):
    ci = out["all_ci_df"].copy()
    sub = out["all_subset_df"].copy()
    true_set = tuple(sorted(int(i) for i in np.argsort(-MU)[:K]))

    def as_tuple(s):
        if isinstance(s, str):
            s = s.strip("()[] ").replace(" ", "")
            return tuple(sorted(int(v) for v in s.split(",") if v != ""))
        return tuple(sorted(int(v) for v in s))

    sub["hit"] = sub["selected_subset"].map(as_tuple) == true_set

    # standardized regret, as in the paper's Fig. 1 (regret / sigma_s(T))
    try:
        reg = build_selection_utility_df_from_compare(
            out, epsilon_to_plot=eps, collapse_selection_rules=False,
            deduplicate=True)
        reg = _attach_snoise_to_regret_df(reg, out)
        reg["std_regret"] = reg["regret"] / reg["snoise"]
        regret_by_method = reg.groupby("method")["std_regret"].agg(["mean", "sem"])
    except Exception as exc:  # keep the figure even if the helper changes
        print("regret helper failed:", repr(exc))
        regret_by_method = pd.DataFrame(columns=["mean", "sem"])

    rows = []
    for m in METHODS:
        c = ci[ci["method"] == m]
        s = sub[sub["method"] == m].drop_duplicates("rep")
        new = c[c["idx"] == NEW_ARM]
        est = c[c["idx"] != NEW_ARM]
        rows.append(dict(
            method=m,
            label=LABELS[m],
            p_select_true=s["hit"].mean(),
            p_select_true_se=_mc_se_prop(s["hit"]),
            p_select_new=(c.groupby("rep")["idx"].apply(lambda v: NEW_ARM in set(v))).mean(),
            std_regret=regret_by_method["mean"].get(m, np.nan),
            std_regret_se=regret_by_method["sem"].get(m, np.nan),
            marg_cov=c["covered"].mean(),
            marg_cov_se=_mc_se_prop(c["covered"]),
            cond_cov_new=new["covered"].mean(),
            cond_cov_new_se=_mc_se_prop(new["covered"]),
            n_new_selected=len(new),
            med_len_established=np.nanmedian(est["length"]),
            med_len_established_se=_mc_se_median(est["length"]),
            med_len_new=np.nanmedian(new["length"]),
            med_len_new_se=_mc_se_median(new["length"]),
            n_failed_ci=int(c["length"].isna().sum()),
        ))
    return pd.DataFrame(rows)


def plot(summ, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    x = np.arange(len(summ))
    cols = [COLORS[m] for m in summ["method"]]

    # (a) selection quality
    ax = axes[0]
    ax.bar(x, summ["p_select_true"], yerr=2 * summ["p_select_true_se"],
           color=cols, capsize=3)
    ax.set_xticks(x, summ["label"], rotation=30, ha="right")
    ax.set_ylabel("share of runs")
    ax.set_title("(a) Picks the true top 2 arms")
    ax.set_ylim(0, max(0.8, summ["p_select_true"].max() + 0.1))
    for xi, r in zip(x, summ["std_regret"]):
        if np.isfinite(r):
            ax.text(xi, 0.02, f"regret\n{r:.2f}", ha="center", va="bottom",
                    fontsize=7, color="white")

    # (b) coverage
    ax = axes[1]
    w = 0.38
    ax.bar(x - w / 2, summ["marg_cov"], w, yerr=2 * summ["marg_cov_se"],
           color=cols, alpha=0.45, capsize=2, label="averaged over selected arms")
    ax.bar(x + w / 2, summ["cond_cov_new"], w, yerr=2 * summ["cond_cov_new_se"],
           color=cols, capsize=2, label="given the new arm is selected")
    ax.axhline(1 - ALPHA, ls="--", color="red", lw=1)
    ax.set_xticks(x, summ["label"], rotation=30, ha="right")
    ymin = 0.4
    ax.set_ylim(ymin, 1.0)
    # label any bar that falls below the axis floor so it stays readable
    for xi, v in zip(x, summ["cond_cov_new"]):
        if v < ymin:
            ax.annotate(f"{v:.2f}", xy=(xi + w / 2, ymin), xytext=(xi + w / 2, ymin + 0.07),
                        ha="center", va="bottom", fontsize=9, fontweight="bold",
                        color=COLORS[summ["method"].iloc[int(xi)]],
                        arrowprops=dict(arrowstyle="->", color="black", lw=1))
    ax.set_title("(b) Coverage")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.28),
              ncol=2, frameon=False)

    # (c) length
    ax = axes[2]
    ax.bar(x - w / 2, summ["med_len_established"], w,
           yerr=2 * summ["med_len_established_se"], color=cols, alpha=0.45,
           capsize=2, label="established arms")
    ax.bar(x + w / 2, summ["med_len_new"], w, yerr=2 * summ["med_len_new_se"],
           color=cols, capsize=2, label="new arm")
    ax.set_xticks(x, summ["label"], rotation=30, ha="right")
    ax.set_title("(c) Median interval length")
    ax.legend(fontsize=7, loc="upper left", frameon=False)

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=300)
    fig.savefig(Path(path).with_suffix(".png"), bbox_inches="tight", dpi=200)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--zoom-sigma-mode", default=ZOOM_SIGMA_MODE,
                    choices=["mean", "pooled", "max", "min"])
    ap.add_argument("--outdir", type=str,
                    default=str(Path(__file__).resolve().parent / "figures"))
    args = ap.parse_args()

    out, eps = run(args.B, zoom_sigma_mode=args.zoom_sigma_mode)
    summ = summarize(out, eps)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string(index=False))
    summ.to_csv(outdir / "Fig1_ABn_summary.csv", index=False)
    out["all_ci_df"].to_csv(outdir / "Fig1_ABn_intervals.csv", index=False)
    plot(summ, outdir / "Fig1_ABn.pdf")
    print("saved to", outdir)


if __name__ == "__main__":
    main()
