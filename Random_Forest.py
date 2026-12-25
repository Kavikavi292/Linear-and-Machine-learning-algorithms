import os
import matplotlib

# ==========================================
# SETTINGS
# ==========================================
SHOW_PLOTS = False
TARGET_NAME = "SA"          # Change if needed, e.g. "BP"
SEED = 42
PCT_CAP = None                # None = show true percentage errors

# Random Forest hyperparameters (all 12 descriptors kept)
N_ESTIMATORS = 300
MAX_FEATURES = 4
MAX_DEPTH = None
MIN_SAMPLES_SPLIT = 2
MIN_SAMPLES_LEAF = 1
N_JOBS = -1

# ==========================================
# PLOT COLORS
# ==========================================
PALE_LAVENDER = "#D8C6E8"

HIST_COLOR = PALE_LAVENDER
HIST_EDGE = "#111111"

LINE_5 = "#00e5ff"
LINE_10 = "#ff9800"

BAR_COLOR = PALE_LAVENDER
IDEAL_LINE_COLOR = "#111111"
BOX_EDGE_COLOR = "#0000ff"

OUT = "plots_rf"
os.makedirs(OUT, exist_ok=True)

if not SHOW_PLOTS:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. DATA: 21 DRUGS x 12 DESCRIPTORS
# ==========================================
feature_names = [
    "KM", "B2", "R1", "R2", "RSO", "HR1",
    "ReZG3", "HB1", "HB2", "Y", "S", "D"
]

X = np.array([

#KM
    [754, 388, 336, 674, 500, 292, 746, 540, 308, 728, 1680, 772, 440, 604, 504, 340, 258, 2398, 340, 200, 396, 292, 444, 360],
    # B2
    [498, 290, 243, 568, 430, 206, 506, 318, 250, 586, 965, 704, 310, 286, 294, 248, 160, 1536, 266, 160, 238, 224, 250, 270],
    # R1
    [148, 78, 69, 114, 90, 58, 148, 114, 58, 134, 353, 136, 90, 146, 102, 68, 58, 454, 66, 40, 82, 56, 94, 70],
    # R2
    [177, 64, 58, 114, 68, 43, 176, 143, 44, 104, 438, 97, 74, 194, 121, 55, 73, 508, 52, 32, 98, 43, 117, 53],
    # RSO
    [108.5024, 57.339, 50.5265, 86.6893, 66.1225, 43.8289, 108.9913, 83.1941, 43.1165, 97.9445, 257.8696, 101.6658, 66.1225, 107.2273, 75.2164, 50.0028, 43.1313, 336.6984, 48.7733, 29.7001, 60.7744, 41.5175, 68.8114, 52.3142],
    # HR1
    [762, 278, 249, 540, 298, 202, 770, 610, 198, 446, 1879, 448, 322, 834, 530, 240, 324, 2268, 230, 144, 434, 192, 502, 242],
    # ReZG3
    [1028, 584, 488, 1214, 892, 392, 1054, 638, 506, 1200, 1916, 1458, 616, 522, 568, 496, 322, 3032, 538, 326, 462, 448, 490, 532],
    # HB1
    [2052, 1182, 989, 2368, 1754, 844, 2094, 1308, 1022, 2382, 3969, 2886, 1262, 1182, 1212, 1010, 668, 6346, 1086, 656, 986, 914, 1028, 1104],
    # HB2
    [5510, 2230, 1785, 8616, 3858, 1434, 6046, 3058, 2106, 4766, 8847, 6724, 2226, 2274, 2674, 1856, 1952, 15752, 2170, 1404, 2350, 1760, 2302, 2074],
    # Y
    [1304, 682, 565, 1658, 1006, 522, 1364, 826, 602, 1342, 2505, 1712, 730, 822, 794, 584, 472, 4196, 634, 392, 666, 536, 662, 662],
    # S
    [4220, 1846, 1505, 6112, 2818, 1444, 4470, 2564, 1686, 3654, 7581, 4950, 1942, 2662, 2500, 1570, 1612, 13626, 1750, 1104, 2162, 1474, 2076, 1832],
    # D
    [14312, 5146, 4141, 23186, 8062, 4098, 15212, 8386, 4826, 10222, 23937, 14504, 5338, 9414, 8258, 4352, 5752, 46076, 4954, 3176, 7338, 4160, 6926, 5198],

], dtype=float).T

y = np.array([
    
142.313, 138.230, 113.526, 118.370, 156.857, 105.580, 170.325, 121.535, 104.641, 227.940, 380.536, 240.479, 147.321, 168.579, 109.313, 108.586, 68.531, 486.513, 114.112, 68.612, 93.173, 89.233, 98.578, 122.083

], dtype=float)

n_samples, n_features = X.shape

assert X.shape[0] == len(y), (
    f"X has {X.shape[0]} drugs but y has {len(y)}"
)
assert n_features == len(feature_names) == 12
assert np.isfinite(X).all()
assert np.isfinite(y).all()
assert np.all(y > 0)

print(
    f"Drugs: {n_samples} | "
    f"Descriptors kept: {n_features} (all)"
)


# ==========================================
# 2. MODEL: RANDOM FOREST REGRESSOR
#    OOB SCORE ONLY
# ==========================================
def build_rf_model(seed=SEED):

    return RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        criterion="squared_error",
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SAMPLES_SPLIT,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        max_features=MAX_FEATURES,
        bootstrap=True,
        oob_score=True,
        random_state=seed,
        n_jobs=N_JOBS,
    )


def calc_ccc(y_true, y_pred):

    mt, mp = np.mean(y_true), np.mean(y_pred)

    cov = np.mean(
        (y_true - mt) * (y_pred - mp)
    )

    denom = (
        np.var(y_true)
        + np.var(y_pred)
        + (mt - mp) ** 2
    )

    return float(2.0 * cov / denom) if denom != 0 else 0.0


def safe_corr(a, b):

    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan

    return float(np.corrcoef(a, b)[0, 1])


def eval_predictions(y_true, y_pred):

    pct = np.abs(y_true - y_pred) / y_true * 100.0

    return {
        "R": safe_corr(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        ),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "CCC": calc_ccc(y_true, y_pred),
        "Avg_PctErr": float(np.mean(pct)),
        "Med_PctErr": float(np.median(pct)),
        "Max_PctErr": float(np.max(pct)),
    }


# ==========================================
# 3. FIT RANDOM FOREST
#    TRAINING FIT + OOB SCORE
# ==========================================
print(
    "\nFitting Random Forest model "
    "(all 12 descriptors, OOB score enabled) ..."
)

rf_model = build_rf_model(SEED).fit(X, y)

# Training predictions only
y_pred = rf_model.predict(X).ravel()

# OOB R² score only
# No OOB prediction values or OOB plots are generated.
oob_score = float(rf_model.oob_score_)

pct_train = np.abs(y - y_pred) / y * 100.0

train_summary = {
    "Validation": "Training",
    **eval_predictions(y, y_pred),
    "OOB_Score": oob_score,
}

# Feature importance
importance = rf_model.feature_importances_.ravel()

imp_sum = importance.sum()

importance = (
    importance / imp_sum
    if imp_sum > 0
    else np.zeros_like(importance)
)


# ==========================================
# 4. SAVE CSVs & PRINT SUMMARY
# ==========================================
val_df = pd.DataFrame([train_summary])

val_df.to_csv(
    f"{OUT}/RandomForest_Training_Summary.csv",
    index=False
)

# Training predictions only
pd.DataFrame({
    "Drug": np.arange(1, n_samples + 1),
    f"Actual_{TARGET_NAME}": y,
    "Train_Pred": y_pred,
    "Train_PctErr": pct_train,
}).to_csv(
    f"{OUT}/RandomForest_Training_Predictions.csv",
    index=False
)

# Feature importance
pd.DataFrame({
    "Descriptor": feature_names,
    "Relative_Importance": importance,
}).sort_values(
    "Relative_Importance",
    ascending=False
).to_csv(
    f"{OUT}/RandomForest_Importance.csv",
    index=False
)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 170)

print(
    f"\n=== MODEL SUMMARY "
    f"(Random Forest, n_estimators = {N_ESTIMATORS}, "
    f"max_features = {MAX_FEATURES}, "
    f"all {n_features} descriptors) ==="
)

print(val_df.round(4).to_string(index=False))

print(
    f"\nRandom Forest OOB R² score: {oob_score:.4f}"
)


# ==========================================
# 5. TRAINING ERROR TABLE
# ==========================================
def error_table(actual, pred, label, tag, show=True):

    pct = np.abs(actual - pred) / actual * 100.0

    long_df = pd.DataFrame({
        "Drug": np.arange(1, len(actual) + 1),
        "Actual": actual,
        "Predicted": pred,
        "Error_%": pct,
    })

    if show:

        print(
            f"\n=== {label}: "
            f"ACTUAL vs PREDICTED vs ERROR (%) ==="
        )

        print(long_df.round(2).to_string(index=False))

        print(
            f"Average error = {pct.mean():.2f}% "
            f"| median = {np.median(pct):.2f}% "
            f"| drugs >10% error: "
            f"{int((pct > 10).sum())}/{len(actual)}"
        )

    wide = pd.DataFrame(
        [actual, pred, pct],
        index=["Actual", "Predicted", "Error (%)"],
        columns=[
            f"C{i}"
            for i in range(1, len(actual) + 1)
        ],
    ).round(2)

    wide.to_csv(
        f"{OUT}/Error_Table_{tag}.csv"
    )


error_table(
    y,
    y_pred,
    "TRAINING FIT",
    "Training"
)


# ==========================================
# 6. DASHBOARD
# ==========================================
def finish(fname):

    plt.savefig(
        f"{OUT}/{fname}",
        dpi=600,
        bbox_inches="tight"
    )

    if SHOW_PLOTS:
        plt.show()

    plt.close()


def plot_dashboard(
    pred,
    title,
    subtitle,
    stats_lines,
    hyper_text,
    fname
):

    pct = np.abs(y - pred) / y * 100.0

    n_over10 = int(np.sum(pct > 10))

    mae_val = float(mean_absolute_error(y, pred))

    fig = plt.figure(figsize=(13, 9.5))

    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1.45, 1.0],
        height_ratios=[1.25, 0.85],
        wspace=0.28,
        hspace=0.42,
    )

    ax = fig.add_subplot(gs[0, 0])
    axh = fig.add_subplot(gs[0, 1])
    axf = fig.add_subplot(gs[1, :])

    lo = min(y.min(), pred.min())
    hi = max(y.max(), pred.max())

    pad = 0.05 * (hi - lo)

    lo, hi = lo - pad, hi + pad

    # Ideal prediction line
    ax.plot(
        [lo, hi],
        [lo, hi],
        "--",
        color=IDEAL_LINE_COLOR,
        lw=1.6,
        zorder=1
    )

    # Training-fit scatter plot in pale lavender
    capped = PCT_CAP is not None and pct.max() > PCT_CAP

    ax.scatter(
        y,
        pred,
        color=PALE_LAVENDER,
        s=95,
        edgecolors="black",
        linewidths=1.0,
        zorder=3,
    )

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)

    ax.set_xlabel(
        f"Actual {TARGET_NAME}",
        fontsize=11
    )

    ax.set_ylabel(
        f"Predicted {TARGET_NAME}",
        fontsize=11
    )

    ax.set_title(
        f"{title}\n{subtitle}",
        fontsize=12.5,
        pad=10
    )

    # Training statistics
    ax.text(
        0.03,
        0.96,
        "\n".join(
            stats_lines + [f"MAE = {mae_val:.2f}"]
        ),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        bbox=dict(
            boxstyle="square,pad=0.45",
            facecolor="white",
            edgecolor=BOX_EDGE_COLOR,
            linewidth=1.0,
            alpha=0.95,
        ),
    )

    ax.text(
        0.97,
        0.04,
        f"Model: Random Forest\n{hyper_text}\n"
        f"Samples: {n_samples}\n"
        f"Avg Error: {pct.mean():.2f}% "
        f"(median {np.median(pct):.2f}%)\n"
        f"Drugs >10% Error: {n_over10}/{n_samples}",
        transform=ax.transAxes,
        va="bottom",
        ha="right",
        fontsize=8.5,
        bbox=dict(
            boxstyle="square,pad=0.45",
            facecolor="white",
            edgecolor=BOX_EDGE_COLOR,
            linewidth=1.0,
            alpha=0.95,
        ),
    )

    # ======================================
    # Error distribution in pale lavender
    # ======================================
    upper = (
        PCT_CAP
        if capped
        else max(pct.max(), 12.0)
    )

    bins = np.linspace(0, upper, 11)

    axh.hist(
        np.minimum(pct, upper),
        bins=bins,
        color=PALE_LAVENDER,
        edgecolor=HIST_EDGE,
        linewidth=1.0
    )

    axh.axvline(
        5,
        color=LINE_5,
        linestyle="--",
        lw=1.5,
        label="5% Error"
    )

    axh.axvline(
        10,
        color=LINE_10,
        linestyle="--",
        lw=1.5,
        label="10% Error"
    )

    axh.set_xlim(0, upper)

    axh.set_xlabel(
        "Percentage Error (%)"
        + (
            f"\n(errors above {PCT_CAP:g}% are in the last bin)"
            if capped else ""
        ),
        fontsize=10.5,
    )

    axh.set_ylabel(
        "Drugs",
        fontsize=10.5
    )

    axh.set_title(
        "Error Distribution",
        fontsize=12
    )

    axh.legend(
        fontsize=8.5,
        loc="upper right"
    )

    axh.yaxis.set_major_locator(
        matplotlib.ticker.MaxNLocator(integer=True)
    )

    # ======================================
    # Feature importance in pale lavender
    # ======================================
    order = np.argsort(importance)[::-1]

    axf.barh(
        range(n_features),
        importance[order],
        color=PALE_LAVENDER,
        edgecolor="black",
        height=0.72
    )

    axf.set_yticks(range(n_features))

    axf.set_yticklabels(
        [feature_names[i] for i in order],
        fontsize=9.5
    )

    axf.invert_yaxis()

    for pos, i in enumerate(order):

        axf.text(
            importance[i] + 0.002,
            pos,
            f"{importance[i]:.3f}",
            va="center",
            fontsize=8.5
        )

    axf.set_xlim(
        0,
        max(importance.max() * 1.12, 0.05)
    )

    axf.set_xlabel(
        "Relative Importance (normalised impurity reduction)",
        fontsize=10.5
    )

    axf.set_title(
        "Feature Importance ",
        fontsize=12
    )

    finish(fname)


# ==========================================
# 7. MODEL HYPERPARAMETERS
# ==========================================
depth_label = (
    "None"
    if MAX_DEPTH is None
    else str(MAX_DEPTH)
)

hyper_str = (
    f"trees = {N_ESTIMATORS}, "
    f"m_feat = {MAX_FEATURES}, "
    f"depth = {depth_label}, "
    f"leaf = {MIN_SAMPLES_LEAF}, "
    f"k = {n_features}"
)


# ==========================================
# 8. TRAINING DASHBOARD
# ==========================================
plot_dashboard(
    y_pred,
    f"{TARGET_NAME} Prediction Using Random Forest",
    f"Training Fit ",
    [
        f" R² = {train_summary['R2']:.4f}",
        f"OOB score = {oob_score:.4f}",
        f" RMSE = {train_summary['RMSE']:.2f}",
    ],
    hyper_str,
    "RandomForest_dashboard_training.png",
)


# ==========================================
# 9. FINISHED
# ==========================================
print(
    f"\nAll results and plots saved to '{OUT}/'."
)
