import os
import matplotlib

# ===================== SETTINGS =====================
SHOW_PLOTS = False        # True to display plots interactively
N_REPEATS = 10            # repeats for repeated K-fold CV
SEED = 42
OUT = "KM vs SA"
MODEL_NAMES = ["Linear", "Ridge", "Lasso"]

os.makedirs(OUT, exist_ok=True)
if not SHOW_PLOTS:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Alpha grids are for STANDARDISED X (so they are comparable across datasets).
RIDGE_ALPHAS = np.logspace(-3, 3, 50)
LASSO_ALPHAS = np.logspace(-3, 1.4, 50)

created_files = []

# ===================== DATA =====================
X = np.array([
 
# KM
    754, 388, 336, 674, 500, 292, 746, 540, 308, 728, 1680, 772, 440, 604, 504, 340, 258, 2398, 340, 200, 396, 292, 444, 360
    # B2
    #498, 290, 243, 568, 430, 206, 506, 318, 250, 586, 965, 704, 310, 286, 294, 248, 160, 1536, 266, 160, 238, 224, 250, 270
    # R1
    #148, 78, 69, 114, 90, 58, 148, 114, 58, 134, 353, 136, 90, 146, 102, 68, 58, 454, 66, 40, 82, 56, 94, 70
    # R2
    #177, 64, 58, 114, 68, 43, 176, 143, 44, 104, 438, 97, 74, 194, 121, 55, 73, 508, 52, 32, 98, 43, 117, 53
    # RSO
    #108.5024, 57.339, 50.5265, 86.6893, 66.1225, 43.8289, 108.9913, 83.1941, 43.1165, 97.9445, 257.8696, 101.6658, 66.1225, 107.2273, 75.2164, 50.0028, 43.1313, 336.6984, 48.7733,29.7001, 60.7744, 41.5175, 68.8114, 52.3142
    # HR1
    #762, 278, 249, 540, 298, 202, 770, 610, 198, 446, 1879, 448, 322, 834, 530, 240, 324, 2268, 230, 144, 434, 192, 502, 242
    # ReZG3
    #1028, 584, 488, 1214, 892, 392, 1054, 638, 506, 1200, 1916, 1458, 616, 522, 568, 496, 322, 3032, 538, 326, 462, 448, 490, 532
    # HB1
    #2052, 1182, 989, 2368, 1754, 844, 2094, 1308, 1022, 2382, 3969, 2886, 1262, 1182, 1212, 1010, 668, 6346, 1086, 656, 986, 914, 1028, 1104
    # HB2
    #5510, 2230, 1785, 8616, 3858, 1434, 6046, 3058, 2106, 4766, 8847, 6724, 2226, 2274, 2674, 1856, 1952, 15752, 2170, 1404, 2350, 1760, 2302, 2074
    # Y
    #1304, 682, 565, 1658, 1006, 522, 1364, 826, 602, 1342, 2505, 1712, 730, 822, 794, 584, 472, 4196, 634, 392, 666, 536, 662, 662
    # S
    #4220, 1846, 1505, 6112, 2818, 1444, 4470, 2564, 1686, 3654, 7581, 4950, 1942, 2662, 2500, 1570, 1612, 13626, 1750, 1104, 2162, 1474, 2076, 1832
    # D
    #14312, 5146, 4141, 23186, 8062, 4098, 15212, 8386, 4826, 10222, 23937, 14504, 5338, 9414, 8258, 4352, 5752, 46076, 4954, 3176, 7338, 4160, 6926, 5198



], dtype=float)
y = np.array([
   142.313, 138.230, 113.526, 118.370, 156.857, 105.580, 170.325, 121.535, 104.641, 227.940, 380.536, 240.479, 147.321, 168.579, 109.313, 108.586, 68.531, 486.513, 114.112, 68.612, 93.173, 89.233, 98.578, 122.083
   

], dtype=float)
n = len(y)
if len(X) != n:
    raise ValueError("X and y must have equal lengths.")
assert np.isfinite(X).all() and np.isfinite(y).all()
print(f"Number of compounds: {n}\nNumber of descriptors: 1 (X)")


# ===================== METRICS =====================
def safe_corr(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def ccc(y_true, y_pred):
    mt, mp = np.mean(y_true), np.mean(y_pred)
    cov = np.mean((y_true - mt) * (y_pred - mp))
    denom = np.var(y_true) + np.var(y_pred) + (mt - mp) ** 2
    return float(2 * cov / denom) if denom != 0 else np.nan


def fit_metrics(y_true, y_pred):
    return {
        "R": safe_corr(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "CCC": ccc(y_true, y_pred),
    }


# ===================== OLS ANOVA / SUMMARY STATISTICS =====================
# F, p, and SE (standard error of the regression) for unpenalised OLS (df = 1, n - 2).
def ols_f_p_se(y_arr, y_pred):
    n_ = len(y_arr)
    df_model, df_resid = 1, n_ - 2
    rss = np.sum((y_arr - y_pred) ** 2)
    tss = np.sum((y_arr - y_arr.mean()) ** 2)
    se_reg = np.sqrt(rss / df_resid)
    f_stat = ((tss - rss) / df_model) / (rss / df_resid)
    p_val = stats.f.sf(f_stat, df_model, df_resid)
    return {
        "F": float(f_stat),
        "p": float(p_val),
        "SE": float(se_reg),
    }


# ===================== MODELS =====================
def make_model(name):
    if name == "Linear":
        return LinearRegression()
    if name == "Ridge":
        reg = RidgeCV(alphas=RIDGE_ALPHAS)
    elif name == "Lasso":
        reg = LassoCV(alphas=LASSO_ALPHAS,
                      cv=KFold(5, shuffle=True, random_state=0),
                      max_iter=100000)
    else:
        raise ValueError(name)
    return Pipeline([("scaler", StandardScaler()), ("regression", reg)])


def fit_model(name, X_arr, y_arr):
    return make_model(name).fit(X_arr.reshape(-1, 1), y_arr)


def predict(model, X_arr):
    return model.predict(X_arr.reshape(-1, 1)).ravel()


def get_coefficients(model, name):
    """Intercept, slope in ORIGINAL X units, and chosen alpha (if any)."""
    if name == "Linear":
        return float(model.intercept_), float(model.coef_[0]), np.nan
    scaler = model.named_steps["scaler"]
    reg = model.named_steps["regression"]
    slope = float(reg.coef_[0] / scaler.scale_[0])
    intercept = float(reg.intercept_ - slope * scaler.mean_[0])
    return intercept, slope, float(reg.alpha_)


# ===================== CROSS-VALIDATION =====================
def oof_predict(name, X_arr, y_arr, splitter):
    oof = np.empty(len(y_arr))
    tm = np.empty(len(y_arr))
    for tr, te in splitter.split(X_arr):
        m = fit_model(name, X_arr[tr], y_arr[tr])
        oof[te] = predict(m, X_arr[te])
        tm[te] = y_arr[tr].mean()
    return oof, tm


def cv_metrics(y_true, oof, tm):
    """Q2 uses each sample's own fold-training mean as the baseline."""
    denom = np.sum((y_true - tm) ** 2)
    q2 = float(1 - np.sum((y_true - oof) ** 2) / denom) if denom != 0 else np.nan
    return {
        "Q2": q2,
        "R": safe_corr(y_true, oof),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, oof))),
        "MAE": float(mean_absolute_error(y_true, oof)),
    }


def repeated_kfold(name, X_arr, y_arr, k, n_repeats):
    rows, first = [], None
    for rep in range(n_repeats):
        splitter = KFold(k, shuffle=True, random_state=SEED + rep)
        oof, tm = oof_predict(name, X_arr, y_arr, splitter)
        rows.append(cv_metrics(y_arr, oof, tm))
        if rep == 0:
            first = (oof.copy(), tm.copy())
    return rows, first


def summarise_cv(model_name, label, rows, r2_train):
    df_ = pd.DataFrame(rows)
    out = {"Model": model_name, "Validation": label}
    for c in ["Q2", "RMSE", "MAE"]:
        out[c] = df_[c].mean()
        out[c + "_SD"] = df_[c].std(ddof=1) if len(df_) > 1 else np.nan
    out["R2_minus_Q2"] = r2_train - out["Q2"]
    return out


# ===================== FIT ALL MODELS =====================
fitted, preds, train_rows, cv_rows, oof_store = {}, {}, [], [], {}
ols_stats = None

print("\nFitting models and running cross-validation ")

for name in MODEL_NAMES:
    model = fit_model(name, X, y)
    intercept, slope, alpha = get_coefficients(model, name)
    pred = predict(model, X)
    fitted[name], preds[name] = model, pred

    fm = fit_metrics(y, pred)
    if name == "Linear":
        ols_stats = ols_f_p_se(y, pred)
        f_val, p_val, se_val = ols_stats["F"], ols_stats["p"], ols_stats["SE"]
    else:
        f_val, p_val, se_val = np.nan, np.nan, np.nan

    train_rows.append({
        "Model": name,
        "Alpha": alpha,
        "Intercept": intercept,
        "Slope": slope,
        **fm,
        "F": f_val,
        "p": p_val,
        "SE": se_val,
    })

    oof_loo, tm_loo = oof_predict(name, X, y, LeaveOneOut())
    rows5, first5 = repeated_kfold(name, X, y, 5, N_REPEATS)
    rows10, first10 = repeated_kfold(name, X, y, 10, N_REPEATS)
    oof_store[name] = {"LOO": oof_loo, "5Fold": first5[0], "10Fold": first10[0]}

    cv_rows += [
        summarise_cv(name, f"5-Fold x{N_REPEATS}", rows5, fm["R2"]),
        summarise_cv(name, f"10-Fold x{N_REPEATS}", rows10, fm["R2"]),
        summarise_cv(name, "LOO", [cv_metrics(y, oof_loo, tm_loo)], fm["R2"]),
    ]

train_df = pd.DataFrame(train_rows)
cv_df = pd.DataFrame(cv_rows)
ols_df = pd.DataFrame([ols_stats])

# ===================== REPORT =====================
print("\n========== TRAINING RESULTS ==========\n")
print(train_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

print("\n========== OLS ANOVA SUMMARY (Linear) ==========\n")
print(ols_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

print("\n========== CROSS-VALIDATION ==========\n")
print(cv_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

train_df.to_csv(f"{OUT}/training_results.csv", index=False)
cv_df.to_csv(f"{OUT}/cross_validation_results.csv", index=False)
ols_df.to_csv(f"{OUT}/ols_f_p_se.csv", index=False)
created_files += ["training_results.csv", "cross_validation_results.csv", "ols_f_p_se.csv"]

# ===================== PREDICTION TABLE =====================
table = pd.DataFrame({"Compound": np.arange(1, n + 1), "X": X, "Actual": y})
for name in MODEL_NAMES:
    table[f"{name}_Train_Pred"] = preds[name]
    table[f"{name}_Train_Resid"] = y - preds[name]
    for v in ["LOO", "5Fold", "10Fold"]:
        table[f"{name}_{v}_Pred"] = oof_store[name][v]
        table[f"{name}_{v}_Resid"] = y - oof_store[name][v]
table.to_csv(f"{OUT}/all_model_predictions.csv", index=False)
created_files.append("all_model_predictions.csv")
print(f"\nPredictions for all models saved to {OUT}/all_model_predictions.csv "
      "(K-fold columns = repeat 1).")

# ===================== PLOTS (4 combined plots) =====================
STYLE = {  # colour, linestyle, marker, marker size
    "Linear": ("blue", "-", "o", 80),
    "Ridge": ("green", "-", "s", 80),
    "Lasso": ("black", "-", "^", 80),
}


def save_fig(fname):
    plt.tight_layout()
    plt.savefig(f"{OUT}/{fname}", dpi=300, bbox_inches="tight")
    created_files.append(fname)
    if SHOW_PLOTS:
        plt.show()
    plt.close()


x_grid = np.linspace(X.min(), X.max(), 200)


def draw_regression(ax):
    ax.scatter(X, y, color="Red", edgecolors="Red", s=60, alpha=0.8,
               label="Observed data", zorder=3)
    for name in MODEL_NAMES:
        colour, ls, _, _ = STYLE[name]
        b0, b1, _ = get_coefficients(fitted[name], name)
        ax.plot(x_grid, predict(fitted[name], x_grid), color=colour,
                linestyle=ls, linewidth=2,
                label=f"{name}: SA = {b0:.2f} + {b1:.4f}[KM]")
    ax.set_xlabel("KM")
    ax.set_ylabel("SA")
    ax.legend(fontsize=8)


# Plot 1: regression plot, all three models
fig, ax = plt.subplots(figsize=(8, 6))
draw_regression(ax)
ax.set_title("KM vs SA")
save_fig("KM vs SA.png")


# ===================== DONE =====================
print("\n========== ANALYSIS COMPLETED ==========")
print(f"Files created by this run (in '{OUT}/'):")
for f in sorted(created_files):
    print("  ", f)
