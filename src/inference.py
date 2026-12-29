import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_prepare_preprocessor(data_path):
    """Load dataset and fit the training scaler and expected dummy schema for inference."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            "Dataset not found. Please run `python src/fetch_data.py`."
        )

    df = pd.read_csv(data_path)
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna(subset=['TotalCharges'])
    X = df.drop('Churn', axis=1)

    categorical_cols = X.select_dtypes(include=['object', 'string']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

    # Match the exact train split used by load_and_preprocess_data so scaler statistics align
    if len(X) >= 2:
        X_train, _ = train_test_split(X, test_size=0.2, random_state=42)
    else:
        X_train = X

    scaler = StandardScaler()
    scaler.fit(X_train[numerical_cols])

    X_dummy = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
    expected_cols = X_dummy.columns.tolist()

    return scaler, categorical_cols, numerical_cols, expected_cols, X


def preprocess_input(
    input_df,
    scaler,
    categorical_cols,
    numerical_cols,
    expected_cols,
    template_df=None,
):
    """Preprocess inference rows without drop_first baseline drift."""
    _ = template_df  # Kept for backwards-compatible signature
    processed = input_df.copy()
    processed[numerical_cols] = scaler.transform(processed[numerical_cols])

    # Expand all present categories with drop_first=False, then reindex to exact training columns
    processed_dummy = pd.get_dummies(
        processed, columns=categorical_cols, drop_first=False
    )
    return processed_dummy.reindex(columns=expected_cols, fill_value=0)


def fit_platt_calibrator(X_train, y_train, cv: int = 5) -> tuple[float, float]:
    """Fit post-hoc Platt sigmoid scaling on out-of-fold balanced LR logits."""
    y_arr = np.asarray(y_train)
    unique_classes, counts = np.unique(y_arr, return_counts=True)
    if len(unique_classes) < 2 or counts.min() < 2:
        return 1.0, 0.0

    n_splits = min(cv, int(counts.min()))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    base_lr = LogisticRegression(
        random_state=42, class_weight="balanced", max_iter=1000
    )
    oof_logits = cross_val_predict(
        base_lr, X_train, y_arr, cv=skf, method="decision_function"
    )
    calibrator = LogisticRegression(random_state=42, max_iter=1000)
    calibrator.fit(oof_logits.reshape(-1, 1), y_arr)
    return float(calibrator.coef_[0][0]), float(calibrator.intercept_[0])


def save_model_json(
    model: LogisticRegression,
    json_path: str,
    platt_params: tuple[float, float] | None = None,
    feature_means: list[float] | None = None,
) -> None:
    """Serialize fitted LogisticRegression, Platt calibration, and feature means to JSON."""
    payload = {
        "classes": model.classes_.tolist(),
        "coef": model.coef_.tolist(),
        "intercept": model.intercept_.tolist(),
        "n_features_in": int(model.n_features_in_),
    }
    if hasattr(model, "feature_names_in_"):
        payload["feature_names_in"] = model.feature_names_in_.tolist()
    if platt_params is not None:
        payload["platt_coef"] = float(platt_params[0])
        payload["platt_intercept"] = float(platt_params[1])
    if feature_means is not None:
        payload["feature_means"] = [float(v) for v in feature_means]
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_model_json(json_path: str) -> LogisticRegression:
    """Reconstruct a fitted LogisticRegression (plus calibration metadata) from JSON."""
    if not os.path.exists(json_path):
        raise FileNotFoundError(
            "Trained model artifact not found. Please run `python src/train_model.py`."
        )
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    model = LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)
    model.classes_ = np.array(payload["classes"])
    model.coef_ = np.array(payload["coef"], dtype=float)
    model.intercept_ = np.array(payload["intercept"], dtype=float)
    model.n_features_in_ = int(payload["n_features_in"])
    if "feature_names_in" in payload:
        model.feature_names_in_ = np.array(payload["feature_names_in"], dtype=object)
    if "platt_coef" in payload and "platt_intercept" in payload:
        model.platt_coef_ = float(payload["platt_coef"])
        model.platt_intercept_ = float(payload["platt_intercept"])
    if "feature_means" in payload:
        model.feature_means_ = np.array(payload["feature_means"], dtype=float)
    return model


def predict_calibrated_proba(model: LogisticRegression, X_processed) -> float:
    """Return Platt-calibrated positive-class churn probability when available."""
    if hasattr(model, "platt_coef_") and hasattr(model, "platt_intercept_"):
        logit = float(model.decision_function(X_processed)[0])
        cal_logit = float(np.clip(model.platt_coef_ * logit + model.platt_intercept_, -500.0, 500.0))
        return float(1.0 / (1.0 + np.exp(-cal_logit)))
    return float(model.predict_proba(X_processed)[0][1])


def explain_instance_contributions(
    model: LogisticRegression,
    X_processed: pd.DataFrame,
    expected_cols: list[str],
) -> pd.DataFrame:
    """Compute cohort-centered additive log-odds contributions grouped by base feature."""
    x_vec = X_processed.iloc[0].to_numpy(dtype=float)
    if hasattr(model, "feature_means_") and len(model.feature_means_) == len(expected_cols):
        means = np.asarray(model.feature_means_, dtype=float)
    else:
        means = np.zeros(len(expected_cols), dtype=float)

    raw_contribs = model.coef_[0] * (x_vec - means)
    grouped: dict[str, float] = {}
    for col, val in zip(expected_cols, raw_contribs):
        base_feature = col.split("_", 1)[0] if "_" in col else col
        grouped[base_feature] = grouped.get(base_feature, 0.0) + float(val)

    rows = [
        {
            "feature": feat,
            "contribution": round(val, 4),
            "direction": "Increases risk" if val > 0 else "Protective",
        }
        for feat, val in grouped.items()
    ]
    df_out = pd.DataFrame(rows)
    return df_out.reindex(
        df_out["contribution"].abs().sort_values(ascending=False).index
    ).reset_index(drop=True)


def compute_exploratory_stats(data_path: str) -> pd.DataFrame:
    """Compute inferential hypothesis tests (Chi-Square & Mann-Whitney U) against Churn."""
    if not os.path.exists(data_path):
        raise FileNotFoundError("Dataset not found. Please run `python src/fetch_data.py`.")

    df = pd.read_csv(data_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"])
    churn_mask = df["Churn"] == "Yes"

    results = []
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        churn_vals = df.loc[churn_mask, col].astype(float)
        stay_vals = df.loc[~churn_mask, col].astype(float)
        if len(churn_vals) == 0 or len(stay_vals) == 0:
            continue
        u_stat, p_val = stats.mannwhitneyu(churn_vals, stay_vals, alternative="two-sided")
        # Rank-biserial correlation r = 1 - (2U) / (n1 * n2)
        n1, n2 = len(churn_vals), len(stay_vals)
        rb_corr = 1.0 - (2.0 * u_stat) / (n1 * n2)
        results.append(
            {
                "Feature": col,
                "Test": "Mann-Whitney U",
                "Comparison (Churned vs. Retained)": (
                    f"Median {churn_vals.median():.1f} vs. {stay_vals.median():.1f}"
                ),
                "Effect Size": f"r = {rb_corr:+.3f}",
                "p-value": "< 0.001" if p_val < 0.001 else f"{p_val:.4f}",
            }
        )

    for col in ["Contract", "InternetService", "PaymentMethod", "TechSupport"]:
        if col not in df.columns:
            continue
        ct = pd.crosstab(df[col], df["Churn"])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            continue
        chi2, p_val, _, _ = stats.chi2_contingency(ct)
        n = ct.to_numpy().sum()
        min_dim = min(ct.shape) - 1
        cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if min_dim > 0 and n > 0 else 0.0
        churn_rates = ct["Yes"] / ct.sum(axis=1)
        top_group = churn_rates.idxmax()
        low_group = churn_rates.idxmin()
        results.append(
            {
                "Feature": col,
                "Test": "Chi-Square",
                "Comparison (Churned vs. Retained)": (
                    f"{top_group}: {churn_rates[top_group]:.1%} vs. {low_group}: {churn_rates[low_group]:.1%}"
                ),
                "Effect Size": f"V = {cramers_v:.3f}",
                "p-value": "< 0.001" if p_val < 0.001 else f"{p_val:.4f}",
            }
        )

    return pd.DataFrame(results)


def ensure_runtime_artifacts(data_path: str, model_json_path: str) -> None:
    """Download dataset and train balanced Logistic Regression JSON artifact if missing."""
    try:
        from src.data_preprocessing import load_and_preprocess_data
        from src.fetch_data import main as fetch_data_main
    except ImportError:  # pragma: no cover
        from data_preprocessing import load_and_preprocess_data
        from fetch_data import main as fetch_data_main

    if not os.path.exists(data_path):
        fetch_data_main()

    if os.path.exists(data_path) and not os.path.exists(model_json_path):
        X_train, _, y_train, _ = load_and_preprocess_data(data_path)
        model = LogisticRegression(
            random_state=42, class_weight="balanced", max_iter=1000
        )
        model.fit(X_train, y_train)
        platt_params = fit_platt_calibrator(X_train, y_train)
        feature_means = X_train.mean().to_numpy(dtype=float).tolist()
        os.makedirs(os.path.dirname(os.path.abspath(model_json_path)), exist_ok=True)
        save_model_json(
            model,
            model_json_path,
            platt_params=platt_params,
            feature_means=feature_means,
        )
