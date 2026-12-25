import os
import matplotlib

# =========================================================
# SETTINGS
# =========================================================

SHOW_PLOTS = True
TARGET_NAME = "SA"
SEED = 42

N_REPEATS = 20

PCT_CAP = None  # None = TRUE percentage errors

# MANUAL HYPERPARAMETERS
C_VALUE = 20.0
EPS_VALUE = 0.05

# PLOT COLOR: PALE LAVENDER
PALE_LAVENDER = "#D8C6E8"

OUT = (
    f"plots_LinearSVR_C{C_VALUE:g}_eps{EPS_VALUE:g}"
    
)

os.makedirs(OUT, exist_ok=True)

if not SHOW_PLOTS:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import (
    KFold,
    LeaveOneOut,
    RepeatedKFold
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


# =========================================================
# 1. DATA: No of DRUGS x No of DESCRIPTORS
# =========================================================

feature_names = [
    "KM", "B2", "R1", "R2", "RSO", "HR1",
    "ReZG3", "HB1", "HB2", "Y", "S", "D"
]

X = np.array([

    
# KM
    [754, 388, 336, 674, 500, 292, 746, 540, 308, 728, 1680, 772, 440, 604, 504, 340, 258, 2398, 340, 200, 396, 292, 444, 360],
    # B2
    [498, 290, 243, 568, 430, 206, 506, 318, 250, 586, 965, 704, 310, 286, 294, 248, 160, 1536, 266, 160, 238, 224, 250, 270],
    # R1
    [148, 78, 69, 114, 90, 58, 148, 114, 58, 134, 353, 136, 90, 146, 102, 68, 58, 454, 66, 40, 82, 56, 94, 70],
    # R2
    [177, 64, 58, 114, 68, 43, 176, 143, 44, 104, 438, 97, 74, 194, 121, 55, 73, 508, 52, 32, 98, 43, 117, 53],
    # RSO
    [108.5024, 57.339, 50.5265, 86.6893, 66.1225, 43.8289, 108.9913, 83.1941, 43.1165, 97.9445, 257.8696, 101.6658, 66.1225, 107.2273,
     75.2164, 50.0028, 43.1313, 336.6984, 48.7733, 29.7001, 60.7744, 41.5175, 68.8114, 52.3142],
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


# Actual E values
y = np.array([
   142.313, 138.230, 113.526, 118.370, 156.857, 105.580, 170.325, 121.535, 104.641,
   227.940, 380.536, 240.479, 147.321, 168.579, 109.313, 108.586, 68.531, 486.513, 114.112, 68.612, 93.173, 89.233, 98.578, 122.083], dtype=float)


# =========================================================
# 2. DATA VALIDATION
# =========================================================

n_samples, n_features = X.shape

assert X.shape[0] == len(y), (
    f"X has {X.shape[0]} drugs but y has {len(y)}"
)

assert n_features == len(feature_names) == 12

assert C_VALUE > 0
assert EPS_VALUE >= 0
assert N_REPEATS >= 1

assert PCT_CAP is None or PCT_CAP > 0

assert np.isfinite(X).all()
assert np.isfinite(y).all()
assert np.all(y > 0)

drug_ids = np.arange(1, n_samples + 1)

print("\nDATA VALIDATION")
print("--------------------------------")
print("Drugs:", n_samples)
print("Descriptors:", n_features)
print("Manual C:", C_VALUE)
print("Manual epsilon:", EPS_VALUE)
print("Repeated 5-fold repetitions:", N_REPEATS)


# =========================================================
# 3. LINEAR SVR MODEL
# =========================================================

def build_model(C, epsilon):

    pipeline = make_pipeline(
        StandardScaler(),
        SVR(
            kernel="linear",
            C=C,
            epsilon=epsilon
        )
    )

    return TransformedTargetRegressor(
        regressor=pipeline,
        transformer=StandardScaler()
    )


def fit_model(X_fit, y_fit):

    model = build_model(C_VALUE, EPS_VALUE)
    model.fit(X_fit, y_fit)

    return model


# =========================================================
# 4. CONCORDANCE CORRELATION COEFFICIENT
# =========================================================

def calculate_ccc(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mean_actual = np.mean(actual)
    mean_predicted = np.mean(predicted)

    covariance = np.mean(
        (actual - mean_actual) *
        (predicted - mean_predicted)
    )

    denominator = (
        np.var(actual)
        + np.var(predicted)
        + (mean_actual - mean_predicted) ** 2
    )

    return (
        np.nan if denominator == 0
        else 2 * covariance / denominator
    )


# =========================================================
# 5. METRICS AND Q2
# =========================================================

def calculate_metrics(
    actual,
    predicted,
    training_means=None
):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    residuals = actual - predicted

    percentage_error = (
        np.abs(residuals) / actual * 100
    )

    if (
        np.std(actual) == 0
        or np.std(predicted) == 0
    ):
        correlation = np.nan

    else:
        correlation = np.corrcoef(
            actual, predicted
        )[0, 1]

    if training_means is None:

        r2 = r2_score(actual, predicted)
        q2 = np.nan

    else:

        training_means = np.asarray(
            training_means, dtype=float
        )

        denominator = np.sum(
            (actual - training_means) ** 2
        )

        numerator = np.sum(
            (actual - predicted) ** 2
        )

        q2 = (
            np.nan if denominator == 0
            else 1 - numerator / denominator
        )

        r2 = np.nan

    return {

        "R": correlation,
        "R2": r2,
        "Q2": q2,

        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),

        "MAE": mean_absolute_error(
            actual, predicted
        ),

        "CCC": calculate_ccc(
            actual, predicted
        ),

        "Avg_PctErr": np.mean(
            percentage_error
        ),

        "Med_PctErr": np.median(
            percentage_error
        ),

        "Max_PctErr": np.max(
            percentage_error
        )
    }


# =========================================================
# 6. CROSS-VALIDATION PREDICTIONS
# =========================================================

def cross_validation_predictions(
    X_data,
    y_data,
    splitter
):

    predictions = np.empty(len(y_data))
    training_means = np.empty(len(y_data))

    for train_index, test_index in splitter.split(X_data):

        X_train = X_data[train_index]
        X_test = X_data[test_index]

        y_train = y_data[train_index]

        model = build_model(
            C_VALUE,
            EPS_VALUE
        )

        model.fit(X_train, y_train)

        predictions[test_index] = (
            model.predict(X_test).ravel()
        )

        training_means[test_index] = np.mean(y_train)

    assert np.isfinite(predictions).all()
    assert np.isfinite(training_means).all()

    return predictions, training_means


# =========================================================
# 7. FULL TRAINING MODEL
# =========================================================

print("\nFITTING LINEAR SVR MODEL")

model_full = fit_model(X, y)

final_C = C_VALUE
final_eps = EPS_VALUE

y_pred = model_full.predict(X).ravel()

assert len(y_pred) == n_samples

train_metrics = calculate_metrics(y, y_pred)

train_summary = {

    "Validation": "Training",
    "C_Value": final_C,
    "Epsilon_Value": final_eps,
    "Descriptors_Kept": n_features,
    "Drugs": n_samples,

    **train_metrics
}


# =========================================================
# 8. LOO CROSS-VALIDATION
# =========================================================

print("\nRUNNING LOO CROSS-VALIDATION")

pred_loo, tm_loo = cross_validation_predictions(
    X,
    y,
    LeaveOneOut()
)

loo_metrics = calculate_metrics(
    y,
    pred_loo,
    tm_loo
)

loo_summary = {

    "Validation": "LOO CV",
    "C_Value": final_C,
    "Epsilon_Value": final_eps,
    "Descriptors_Kept": n_features,
    "Drugs": n_samples,

    **loo_metrics
}


# =========================================================
# 9. 5-FOLD CROSS-VALIDATION
# =========================================================

print("\nRUNNING 5-FOLD CROSS-VALIDATION")

kf5 = KFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

pred_5f, tm_5f = cross_validation_predictions(
    X,
    y,
    kf5
)

f5_metrics = calculate_metrics(
    y,
    pred_5f,
    tm_5f
)

f5_summary = {

    "Validation": "5-Fold CV",
    "C_Value": final_C,
    "Epsilon_Value": final_eps,
    "Descriptors_Kept": n_features,
    "Drugs": n_samples,

    **f5_metrics
}


# =========================================================
# 10. 10-FOLD CROSS-VALIDATION
# =========================================================

print("\nRUNNING 10-FOLD CROSS-VALIDATION")

kf10 = KFold(
    n_splits=10,
    shuffle=True,
    random_state=SEED
)

pred_10f, tm_10f = cross_validation_predictions(
    X,
    y,
    kf10
)

f10_metrics = calculate_metrics(
    y,
    pred_10f,
    tm_10f
)

f10_summary = {

    "Validation": "10-Fold CV",
    "C_Value": final_C,
    "Epsilon_Value": final_eps,
    "Descriptors_Kept": n_features,
    "Drugs": n_samples,

    **f10_metrics
}


# =========================================================
# 11. REPEATED 5-FOLD CROSS-VALIDATION
# =========================================================

print("\nRUNNING REPEATED 5-FOLD CROSS-VALIDATION")

repeated_cv = RepeatedKFold(
    n_splits=5,
    n_repeats=N_REPEATS,
    random_state=SEED
)

repeated_splits = list(repeated_cv.split(X))

repeated_results = []
repeated_prediction_records = []

for repeat in range(N_REPEATS):

    predictions = np.empty(n_samples)
    training_means = np.empty(n_samples)

    for fold in range(5):

        split_number = repeat * 5 + fold

        train_index, test_index = (
            repeated_splits[split_number]
        )

        model = build_model(
            C_VALUE,
            EPS_VALUE
        )

        model.fit(
            X[train_index],
            y[train_index]
        )

        predictions[test_index] = (
            model.predict(X[test_index]).ravel()
        )

        training_means[test_index] = np.mean(
            y[train_index]
        )

    metrics = calculate_metrics(
        y,
        predictions,
        training_means
    )

    repeated_results.append({
        "Repeat": repeat + 1,
        **metrics
    })

    for i in range(n_samples):

        repeated_prediction_records.append({

            "Repeat": repeat + 1,
            "Drug": i + 1,
            "Actual": y[i],
            "Predicted": predictions[i],
            "Training_Mean": training_means[i],

            "Error_Percent": (
                abs(y[i] - predictions[i]) / y[i] * 100
            )
        })


repeated_df = pd.DataFrame(repeated_results)

repeated_prediction_df = pd.DataFrame(
    repeated_prediction_records
)

repeated_summary = pd.DataFrame({

    "Metric": [
        "Q2",
        "RMSE",
        "MAE",
        "CCC",
        "Avg_PctErr"
    ],

    "Mean": [
        repeated_df["Q2"].mean(),
        repeated_df["RMSE"].mean(),
        repeated_df["MAE"].mean(),
        repeated_df["CCC"].mean(),
        repeated_df["Avg_PctErr"].mean()
    ],

    "SD": [
        repeated_df["Q2"].std(ddof=1),
        repeated_df["RMSE"].std(ddof=1),
        repeated_df["MAE"].std(ddof=1),
        repeated_df["CCC"].std(ddof=1),
        repeated_df["Avg_PctErr"].std(ddof=1)
    ]
})

print("\nREPEATED 5-FOLD RESULTS")
print("--------------------------------")

print(
    repeated_summary.round(4).to_string(index=False)
)


# =========================================================
# 12. COLLECT Q2 VALUES
# =========================================================

q2_values = {

    "LOO Q2": loo_metrics["Q2"],
    "5-Fold Q2": f5_metrics["Q2"],
    "10-Fold Q2": f10_metrics["Q2"]

}

print("\nCROSS-VALIDATION Q2 VALUES")
print("--------------------------------")

for name, value in q2_values.items():
    print(f"{name}: {value:.4f}")


# =========================================================
# 13. FEATURE IMPORTANCE
# =========================================================

svr_model = (
    model_full
    .regressor_
    .named_steps["svr"]
)

weights = svr_model.coef_.ravel()

absolute_weights = np.abs(weights)

weight_sum = absolute_weights.sum()

importance = (
    absolute_weights / weight_sum
    if weight_sum > 0
    else np.zeros_like(absolute_weights)
)

assert len(weights) == n_features
assert len(importance) == n_features

assert (
    np.isclose(importance.sum(), 1.0)
    or np.isclose(importance.sum(), 0.0)
)


# =========================================================
# 14. SAVE VALIDATION SUMMARY
# =========================================================

validation_df = pd.DataFrame([
    train_summary,
    loo_summary,
    f5_summary,
    f10_summary
])

validation_df.to_csv(
    f"{OUT}/LinearSVR_Validation_Summary.csv",
    index=False
)


# =========================================================
# 15. SAVE ALL PREDICTIONS
# =========================================================

prediction_df = pd.DataFrame({

    "Drug": drug_ids,
    f"Actual_{TARGET_NAME}": y,

    "C_Value": final_C,
    "Epsilon_Value": final_eps,

    "Descriptors_Kept": n_features,

    "Training_Predicted": y_pred,

    "Training_Error_Percent": (
        np.abs(y - y_pred) / y * 100
    ),

    "LOO_Predicted": pred_loo,

    "LOO_Error_Percent": (
        np.abs(y - pred_loo) / y * 100
    ),

    "FiveFold_Predicted": pred_5f,

    "FiveFold_Error_Percent": (
        np.abs(y - pred_5f) / y * 100
    ),

    "TenFold_Predicted": pred_10f,

    "TenFold_Error_Percent": (
        np.abs(y - pred_10f) / y * 100
    )

})

prediction_df.to_csv(
    f"{OUT}/LinearSVR_Predictions.csv",
    index=False
)


# =========================================================
# 16. SAVE TRAINING PLOT DATA
# =========================================================

for label, predictions in [
    ("Training", y_pred)
]:

    plot_df = pd.DataFrame({

        "Drug": drug_ids,
        "Actual": y,
        "Predicted": predictions,

        "Error_Percent": (
            np.abs(y - predictions) / y * 100
        ),

        "C_Value": final_C,
        "Epsilon_Value": final_eps,
        "Descriptors_Kept": n_features

    })

    plot_df.to_csv(
        f"{OUT}/LinearSVR_PlotData_{label}.csv",
        index=False
    )


# =========================================================
# 17. FEATURE IMPORTANCE CSV
# =========================================================

importance_df = pd.DataFrame({

    "Descriptor": feature_names,
    "Standardised_Weight": weights,
    "Relative_Importance": importance

}).sort_values(
    "Relative_Importance",
    ascending=False
)

importance_df.to_csv(
    f"{OUT}/LinearSVR_Importance.csv",
    index=False
)


# =========================================================
# 18. REPEATED CV CSV FILES
# =========================================================

repeated_df.to_csv(
    f"{OUT}/LinearSVR_Repeated5Fold_Results.csv",
    index=False
)

repeated_summary.to_csv(
    f"{OUT}/LinearSVR_Repeated5Fold_Summary.csv",
    index=False
)

repeated_prediction_df.to_csv(
    f"{OUT}/LinearSVR_Repeated5Fold_Predictions.csv",
    index=False
)


# =========================================================
# 19. PRINT MODEL SUMMARY
# =========================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)

print("\n==============================================")
print("LINEAR SVR MODEL SUMMARY")
print("==============================================")

print(f"C = {final_C}")
print(f"Epsilon = {final_eps}")
print(f"Drugs = {n_samples}")
print(f"Descriptors = {n_features}")

print("\nVALIDATION METRICS")
print("----------------------------------------------")

print(
    validation_df.round(4).to_string(index=False)
)

print("\nREPEATED 5-FOLD VALIDATION")
print("----------------------------------------------")

print(
    repeated_summary.round(4).to_string(index=False)
)


# =========================================================
# 20. PRINT AND SAVE ERROR TABLES
# =========================================================

def save_error_table(actual, predicted, label):

    percentage_error = (
        np.abs(actual - predicted) / actual * 100
    )

    error_df = pd.DataFrame({

        "Drug": np.arange(
            1, len(actual) + 1
        ),

        "Actual": actual,
        "Predicted": predicted,
        "Error_Percent": percentage_error

    })

    print(f"\n{label.upper()} ERROR TABLE")
    print("----------------------------------------------")

    print(
        error_df.round(3).to_string(index=False)
    )

    print(
        f"Average error: {percentage_error.mean():.2f}%"
    )

    print(
        f"Median error: {np.median(percentage_error):.2f}%"
    )

    print(
        f"Drugs >10% error: "
        f"{np.sum(percentage_error > 10)}/{len(actual)}"
    )

    error_df.to_csv(
        f"{OUT}/Error_Table_{label}.csv",
        index=False
    )


save_error_table(y, y_pred, "Training")


# =========================================================
# 21. DASHBOARD PLOTTING FUNCTION
# =========================================================

def plot_dashboard(
    predictions,
    metrics,
    title,
    subtitle,
    filename,
    include_cv_q2=False
):

    percentage_error = (
        np.abs(y - predictions) / y * 100
    )

    fig = plt.figure(figsize=(15, 11))

    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.45, 1],
        height_ratios=[1.2, 0.85],
        wspace=0.30,
        hspace=0.42
    )

    ax = fig.add_subplot(gs[0, 0])
    axh = fig.add_subplot(gs[0, 1])
    axf = fig.add_subplot(gs[1, :])

    # -----------------------------------------------------
    # ACTUAL VS PREDICTED: PALE LAVENDER
    # -----------------------------------------------------

    low = min(
        y.min(),
        predictions.min()
    )

    high = max(
        y.max(),
        predictions.max()
    )

    padding = 0.05 * (high - low)

    low -= padding
    high += padding

    ax.plot(
        [low, high],
        [low, high],
        "k--",
        linewidth=1.5,
        label="Ideal prediction"
    )

    ax.scatter(
        y,
        predictions,
        color=PALE_LAVENDER,
        s=95,
        edgecolors="black",
        linewidths=1
    )

    for i, (actual, predicted) in enumerate(
        zip(y, predictions),
        start=1
    ):

        ax.annotate(
            str(i),
            (actual, predicted),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8
        )

    ax.set_xlim(low, high)
    ax.set_ylim(low, high)

    ax.set_xlabel(f"Actual {TARGET_NAME}")
    ax.set_ylabel(f"Predicted {TARGET_NAME}")

    ax.set_title(
        f"{title}\n{subtitle}"
    )

    # -----------------------------------------------------
    # METRIC BOX: PALE LAVENDER BORDER
    # -----------------------------------------------------

    if include_cv_q2:

        stats_text = (

            f"R2 = {train_metrics['R2']:.4f}\n"

            f"LOO Q2 = {loo_metrics['Q2']:.4f}\n"

            f"5-Fold Q2 = {f5_metrics['Q2']:.4f}\n"

            f"10-Fold Q2 = {f10_metrics['Q2']:.4f}\n"

            f"RMSE = {train_metrics['RMSE']:.2f}\n"

            f"MAE = {train_metrics['MAE']:.2f}"

        )

    else:

        metric_name = (
            "R2"
            if np.isfinite(metrics["R2"])
            else "Q2"
        )

        metric_value = (
            metrics["R2"]
            if metric_name == "R2"
            else metrics["Q2"]
        )

        stats_text = (

            f"R = {metrics['R']:.4f}\n"

            f"{metric_name} = {metric_value:.4f}\n"

            f"RMSE = {metrics['RMSE']:.4f}\n"

            f"MAE = {metrics['MAE']:.4f}"

            

        )

    ax.text(
        0.03,
        0.97,
        stats_text,
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox=dict(
            facecolor="white",
            edgecolor=PALE_LAVENDER,
            alpha=0.95
        )
    )

    # -----------------------------------------------------
    # MODEL INFORMATION: PALE LAVENDER BORDER
    # -----------------------------------------------------

    model_text = (

        f"Model: Linear SVR\n"

        f"C = {final_C:g}, eps = {final_eps:g}\n"

        f"Descriptors = {n_features}\n"

        f"Samples = {n_samples}\n"

        f"Average error = {percentage_error.mean():.2f}%\n"

        f"Median error = {np.median(percentage_error):.2f}%\n"

        f"Drugs>10% error = "
        f"{np.sum(percentage_error > 10)}/{n_samples}"

    )

    ax.text(
        0.97,
        0.03,
        model_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox=dict(
            facecolor="white",
            edgecolor=PALE_LAVENDER,
            alpha=0.95
        )
    )

    # -----------------------------------------------------
    # ERROR DISTRIBUTION: PALE LAVENDER
    # -----------------------------------------------------

    if PCT_CAP is None:

        histogram_values = percentage_error

        histogram_max = max(
            percentage_error.max(),
            12
        )

    else:

        histogram_values = np.minimum(
            percentage_error,
            PCT_CAP
        )

        histogram_max = max(
            PCT_CAP,
            12
        )

    axh.hist(
        histogram_values,
        bins=np.linspace(
            0,
            histogram_max,
            11
        ),
        color=PALE_LAVENDER,
        edgecolor="black"
    )

    axh.axvline(
        5,
        color="cyan",
        linestyle="--",
        label="5% Error"
    )

    axh.axvline(
        10,
        color="orange",
        linestyle="--",
        label="10% Error"
    )

    axh.set_xlabel("Percentage Error (%)")
    axh.set_ylabel("Drugs")
    axh.set_title("Error Distribution")

    axh.legend()

    # -----------------------------------------------------
    # FEATURE IMPORTANCE: PALE LAVENDER
    # -----------------------------------------------------

    order = np.argsort(importance)[::-1]

    axf.barh(
        range(n_features),
        importance[order],
        color=PALE_LAVENDER,
        edgecolor="black"
    )

    axf.set_yticks(range(n_features))

    axf.set_yticklabels([
        feature_names[i]
        for i in order
    ])

    axf.invert_yaxis()

    for position, index in enumerate(order):

        axf.text(
            importance[index] + 0.002,
            position,
            f"{importance[index]:.3f}",
            va="center"
        )

    axf.set_xlabel(
        "Relative Importance "
        "(normalised absolute coefficient)"
    )

    axf.set_title("Feature Importance")

    axf.set_xlim(
        0,
        max(importance.max() * 1.15, 0.05)
    )

    # -----------------------------------------------------
    # SAVE FIGURE
    # -----------------------------------------------------

    fig.savefig(
        f"{OUT}/{filename}",
        dpi=600,
        bbox_inches="tight"
    )

    if SHOW_PLOTS:
        plt.show()

    plt.close(fig)


# =========================================================
# 22. DASHBOARD PLOTS
# =========================================================

plot_dashboard(
    y_pred,
    train_metrics,
    f"{TARGET_NAME} Prediction Using Linear SVR",
    "Training Fit",
    "LinearSVR_dashboard_training.png",
    include_cv_q2=True
)


# =========================================================
# 23. FINAL CONSISTENCY CHECKS
# =========================================================

print("\nRUNNING FINAL CONSISTENCY CHECKS")

saved_predictions = pd.read_csv(
    f"{OUT}/LinearSVR_Predictions.csv"
)

saved_training_plot = pd.read_csv(
    f"{OUT}/LinearSVR_PlotData_Training.csv"
)

saved_summary = pd.read_csv(
    f"{OUT}/LinearSVR_Validation_Summary.csv"
)

saved_importance = pd.read_csv(
    f"{OUT}/LinearSVR_Importance.csv"
)

saved_repeated = pd.read_csv(
    f"{OUT}/LinearSVR_Repeated5Fold_Results.csv"
)


# Prediction checks
assert np.allclose(
    saved_training_plot["Actual"], y
)

assert np.allclose(
    saved_training_plot["Predicted"], y_pred
)

assert np.allclose(
    saved_predictions["Training_Predicted"], y_pred
)

assert np.allclose(
    saved_predictions["LOO_Predicted"], pred_loo
)

assert np.allclose(
    saved_predictions["FiveFold_Predicted"], pred_5f
)

assert np.allclose(
    saved_predictions["TenFold_Predicted"], pred_10f
)


# Hyperparameter checks
assert final_C == C_VALUE
assert final_eps == EPS_VALUE

assert np.allclose(
    saved_summary["C_Value"],
    C_VALUE
)

assert np.allclose(
    saved_summary["Epsilon_Value"],
    EPS_VALUE
)


# Dataset checks
assert len(saved_predictions) == n_samples
assert len(saved_importance) == n_features
assert len(saved_repeated) == N_REPEATS


# Q2 checks
assert np.isclose(
    loo_metrics["Q2"],
    1 - np.sum((y - pred_loo) ** 2)
    / np.sum((y - tm_loo) ** 2)
)

assert np.isclose(
    f5_metrics["Q2"],
    1 - np.sum((y - pred_5f) ** 2)
    / np.sum((y - tm_5f) ** 2)
)

assert np.isclose(
    f10_metrics["Q2"],
    1 - np.sum((y - pred_10f) ** 2)
    / np.sum((y - tm_10f) ** 2)
)


# Training R2 check
assert np.isclose(
    train_metrics["R2"],
    r2_score(y, y_pred)
)


# Feature importance checks
assert (
    np.isclose(importance.sum(), 1.0)
    or np.isclose(importance.sum(), 0.0)
)

assert np.all(
    importance >= 0
)


# Repeated CV checks
assert len(repeated_df) == N_REPEATS

assert len(repeated_prediction_df) == (
    N_REPEATS * n_samples
)

print("All consistency checks passed.")


# =========================================================
# 24. SAVE RUN SETTINGS
# =========================================================

with open(
    f"{OUT}/RUN_SETTINGS.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("LINEAR SVR RUN SETTINGS\n")
    file.write("=======================\n")

    file.write(f"C_VALUE = {final_C}\n")
    file.write(f"EPS_VALUE = {final_eps}\n")

    file.write(f"Drugs = {n_samples}\n")
    file.write(f"Descriptors = {n_features}\n")

    file.write("Hyperparameter mode = MANUAL\n")
    file.write("Feature selection = NONE\n")
    file.write("All 12 descriptors\n")

    file.write("X scaling = StandardScaler\n")
    file.write("Y scaling = StandardScaler\n")
    file.write("SVR kernel = linear\n")

    file.write(
        "Q2 definition = Fold-specific training mean\n"
    )

    file.write(
        f"Repeated 5-fold repetitions = {N_REPEATS}\n"
    )

    file.write(f"Random seed = {SEED}\n\n")

    file.write("CROSS-VALIDATION Q2 VALUES\n")

    for name, value in q2_values.items():
        file.write(f"{name} = {value:.6f}\n")

    file.write(
        f"\nRepeated 5-fold mean Q2 = "
        f"{repeated_df['Q2'].mean():.6f}\n"
    )

    file.write(
        f"Repeated 5-fold SD Q2 = "
        f"{repeated_df['Q2'].std(ddof=1):.6f}\n"
    )


# =========================================================
# 25. FINAL COMPLETION
# =========================================================

print("\n==============================================")
print("ALL ANALYSES COMPLETED SUCCESSFULLY")
print("==============================================")

print(f"C = {final_C}")
print(f"Epsilon = {final_eps}")
print(f"Drugs = {n_samples}")
print(f"Descriptors = {n_features}")

print("\nFINAL Q2 VALUES")
print("--------------------------------")

print(f"LOO Q2 = {loo_metrics['Q2']:.4f}")
print(f"5-Fold Q2 = {f5_metrics['Q2']:.4f}")
print(f"10-Fold Q2 = {f10_metrics['Q2']:.4f}")

print("\nREPEATED 5-FOLD VALIDATION")
print("--------------------------------")

print(
    f"Mean Q2 = {repeated_df['Q2'].mean():.4f}"
)

print(
    f"SD Q2 = {repeated_df['Q2'].std(ddof=1):.4f}"
)

print("\nTRAINING R2")
print("--------------------------------")

print(
    f"Training R2 = {train_metrics['R2']:.4f}"
)

print("\nOUTPUT DIRECTORY:")
print(os.path.abspath(OUT))

print("\n==============================================")
