import html
import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from pydantic import ValidationError

from src.inference import (
    compute_exploratory_stats,
    ensure_runtime_artifacts,
    explain_instance_contributions,
    load_and_prepare_preprocessor,
    load_model_json,
    predict_calibrated_proba,
    preprocess_input,
)
from src.schemas import CustomerProfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "telco_customer_churn.csv")
MODEL_JSON_PATH = os.path.join(BASE_DIR, "models", "lr_model.json")

PRESETS = {
    "Custom Profile": {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.0,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
    },
    "High Risk: New Fiber Month-to-Month": {
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 94.5,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
    },
    "Watch List: 1-Yr DSL Electronic Check": {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 18,
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 58.0,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
    },
    "Stable: 4-Yr Two-Year Contract": {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 54,
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 64.0,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
    },
}


@st.cache_data
def _cached_preprocessor(data_path: str):
    return load_and_prepare_preprocessor(data_path)


@st.cache_data
def _cached_exploratory_stats(data_path: str):
    return compute_exploratory_stats(data_path)


@st.cache_resource
def _cached_model(model_path: str):
    return load_model_json(model_path)


def classify_risk(prob_churn: float) -> tuple[str, str]:
    """Return CSS class and human-readable risk label for a churn score."""
    if prob_churn > 0.6:
        return "risk-high", "HIGH RISK"
    if prob_churn > 0.4:
        return "risk-medium", "MEDIUM RISK"
    return "risk-low", "LOW RISK"


def _render_driver_chart(contrib_df: pd.DataFrame):
    """Render top cohort-centered log-odds drivers as a compact diverging bar chart."""
    top = contrib_df.head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    bar_colors = ["#b91c1c" if v > 0 else "#1d4ed8" for v in top["contribution"]]
    ax.barh(top["feature"], top["contribution"], color=bar_colors)
    ax.axvline(0.0, color="#6b7280", linewidth=1)
    ax.set_xlabel("Log-Odds Shift vs. Cohort Mean (+ Risk / - Protective)")
    ax.set_title("Top Customer Feature Contributions")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def main():
    """Render the Streamlit customer churn prediction application."""
    st.set_page_config(
        page_title="Customer Churn Prediction",
        page_icon="📉",
        layout="wide",
    )

    st.markdown(
        """
        <style>
            .metric-card {
                background-color: var(--secondary-background-color, #f8fafc);
                color: var(--text-color, #0f172a);
                border: 1px solid rgba(128, 128, 128, 0.25);
                border-radius: 0.625rem;
                padding: 1.15rem 1.25rem;
                margin-bottom: 0.75rem;
            }
            .metric-kicker {
                font-size: 0.82rem;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                opacity: 0.8;
                margin: 0 0 0.25rem 0;
            }
            .metric-value {
                font-size: 2.35rem;
                font-weight: 700;
                font-variant-numeric: tabular-nums;
                line-height: 1.15;
                margin: 0.15rem 0 0.5rem 0;
            }
            .risk-pill {
                display: inline-block;
                padding: 0.22rem 0.65rem;
                border-radius: 9999px;
                font-size: 0.78rem;
                font-weight: 700;
                letter-spacing: 0.03em;
                color: #ffffff;
            }
            .risk-high { background-color: #b91c1c; }
            .risk-medium { background-color: #b45309; }
            .risk-low { background-color: #15803d; }
            .metric-sub {
                font-size: 0.88rem;
                font-variant-numeric: tabular-nums;
                margin: 0.6rem 0 0 0;
                opacity: 0.9;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if os.environ.get("CHURN_SKIP_AUTO_BOOTSTRAP") != "1" and (
        not os.path.exists(DATA_PATH) or not os.path.exists(MODEL_JSON_PATH)
    ):
        try:
            with st.spinner("Preparing dataset and model..."):
                ensure_runtime_artifacts(DATA_PATH, MODEL_JSON_PATH)
        except Exception:
            st.error(
                "Unable to prepare dataset or model artifacts. Please retry or check server logs."
            )
            st.stop()
            return

    try:
        scaler, cat_cols, num_cols, expected_cols, template_X = _cached_preprocessor(
            DATA_PATH
        )
    except FileNotFoundError:
        st.error(
            "Required dataset is unavailable. Run `python src/fetch_data.py` on the server."
        )
        st.stop()
        return

    try:
        model = _cached_model(MODEL_JSON_PATH)
    except FileNotFoundError:
        st.error(
            "Trained model artifact is unavailable. Run `python src/train_model.py` on the server."
        )
        st.stop()
        return

    st.title("📉 Customer Churn Prediction")
    st.caption(
        "Balanced Logistic Regression (79.1% recall) paired with Platt probability calibration, cohort-centered feature attribution, and retention ROI decisioning."
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "🔮 Predict Individual Churn",
            "📊 Model Comparison & Calibration",
            "📈 Statistical Data Explorer",
        ]
    )

    with tab1:
        preset_name = st.selectbox(
            "Quick Customer Preset",
            list(PRESETS.keys()),
            help="Load a representative customer profile or customize every field below.",
        )
        preset = PRESETS[preset_name]
        key_prefix = preset_name.replace(" ", "_")

        col_inputs, col_results = st.columns([1.05, 1.35], gap="large")

        with col_inputs:
            st.markdown("### Customer Profile")

            with st.expander("Account & Billing", expanded=True):
                c1, c2 = st.columns(2)
                with c1:
                    tenure = st.slider(
                        "Tenure (Months)",
                        0,
                        72,
                        int(preset["tenure"]),
                        key=f"{key_prefix}_tenure",
                        help="Months the customer has stayed with the carrier.",
                    )
                    contract_opts = ["Month-to-month", "One year", "Two year"]
                    contract = st.selectbox(
                        "Contract Type",
                        contract_opts,
                        index=contract_opts.index(preset["Contract"]),
                        key=f"{key_prefix}_contract",
                    )
                    paperless_opts = ["Yes", "No"]
                    paperless = st.selectbox(
                        "Paperless Billing",
                        paperless_opts,
                        index=paperless_opts.index(preset["PaperlessBilling"]),
                        key=f"{key_prefix}_paperless",
                    )
                with c2:
                    monthly_charges = st.number_input(
                        "Monthly Charges ($)",
                        18.0,
                        120.0,
                        float(preset["MonthlyCharges"]),
                        key=f"{key_prefix}_monthly",
                    )
                    payment_opts = [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)",
                    ]
                    payment = st.selectbox(
                        "Payment Method",
                        payment_opts,
                        index=payment_opts.index(preset["PaymentMethod"]),
                        key=f"{key_prefix}_payment",
                    )
                    default_total = float(tenure * monthly_charges)
                    custom_total = st.checkbox(
                        "Override Total Charges",
                        value=False,
                        key=f"{key_prefix}_override_total",
                    )
                    if custom_total:
                        total_charges = st.number_input(
                            "Total Charges ($)",
                            0.0,
                            120000.0,
                            default_total,
                            key=f"{key_prefix}_total",
                        )
                    else:
                        total_charges = default_total
                        st.caption(f"Estimated Total Charges: ${total_charges:,.2f}")

            with st.expander("Services", expanded=True):
                s1, s2 = st.columns(2)
                with s1:
                    phone_opts = ["Yes", "No"]
                    phoneservice = st.selectbox(
                        "Phone Service",
                        phone_opts,
                        index=phone_opts.index(preset["PhoneService"]),
                        key=f"{key_prefix}_phone",
                    )
                    if phoneservice == "No":
                        multiplelines = "No phone service"
                        st.caption("Multiple Lines: No phone service")
                    else:
                        ml_opts = ["Yes", "No"]
                        ml_default = (
                            preset["MultipleLines"]
                            if preset["MultipleLines"] in ml_opts
                            else "No"
                        )
                        multiplelines = st.selectbox(
                            "Multiple Lines",
                            ml_opts,
                            index=ml_opts.index(ml_default),
                            key=f"{key_prefix}_ml",
                        )

                    inet_opts = ["Fiber optic", "DSL", "No"]
                    internet = st.selectbox(
                        "Internet Service",
                        inet_opts,
                        index=inet_opts.index(preset["InternetService"]),
                        key=f"{key_prefix}_inet",
                    )

                with s2:
                    if internet == "No":
                        onlinesecurity = "No internet service"
                        onlinebackup = "No internet service"
                        deviceprotection = "No internet service"
                        techsupport = "No internet service"
                        streamingtv = "No internet service"
                        streamingmovies = "No internet service"
                        st.caption("Internet add-ons set to No internet service.")
                    else:
                        addon_opts = ["Yes", "No"]
                        onlinesecurity = st.selectbox(
                            "Online Security",
                            addon_opts,
                            index=addon_opts.index(
                                preset["OnlineSecurity"]
                                if preset["OnlineSecurity"] in addon_opts
                                else "No"
                            ),
                            key=f"{key_prefix}_sec",
                        )
                        onlinebackup = st.selectbox(
                            "Online Backup",
                            addon_opts,
                            index=addon_opts.index(
                                preset["OnlineBackup"]
                                if preset["OnlineBackup"] in addon_opts
                                else "No"
                            ),
                            key=f"{key_prefix}_bkp",
                        )
                        deviceprotection = st.selectbox(
                            "Device Protection",
                            addon_opts,
                            index=addon_opts.index(
                                preset["DeviceProtection"]
                                if preset["DeviceProtection"] in addon_opts
                                else "No"
                            ),
                            key=f"{key_prefix}_dev",
                        )
                        techsupport = st.selectbox(
                            "Tech Support",
                            addon_opts,
                            index=addon_opts.index(
                                preset["TechSupport"]
                                if preset["TechSupport"] in addon_opts
                                else "No"
                            ),
                            key=f"{key_prefix}_tech",
                        )
                        streamingtv = st.selectbox(
                            "Streaming TV",
                            addon_opts,
                            index=addon_opts.index(
                                preset["StreamingTV"]
                                if preset["StreamingTV"] in addon_opts
                                else "No"
                            ),
                            key=f"{key_prefix}_tv",
                        )
                        streamingmovies = st.selectbox(
                            "Streaming Movies",
                            addon_opts,
                            index=addon_opts.index(
                                preset["StreamingMovies"]
                                if preset["StreamingMovies"] in addon_opts
                                else "No"
                            ),
                            key=f"{key_prefix}_mov",
                        )

            with st.expander("Demographics", expanded=False):
                d1, d2 = st.columns(2)
                with d1:
                    gender_opts = ["Male", "Female"]
                    gender = st.selectbox(
                        "Gender",
                        gender_opts,
                        index=gender_opts.index(preset["gender"]),
                        key=f"{key_prefix}_gender",
                    )
                    senior_opts = [0, 1]
                    senior = st.selectbox(
                        "Senior Citizen",
                        senior_opts,
                        index=senior_opts.index(int(preset["SeniorCitizen"])),
                        key=f"{key_prefix}_senior",
                    )
                with d2:
                    partner_opts = ["Yes", "No"]
                    partner = st.selectbox(
                        "Partner",
                        partner_opts,
                        index=partner_opts.index(preset["Partner"]),
                        key=f"{key_prefix}_partner",
                    )
                    dep_opts = ["Yes", "No"]
                    dependents = st.selectbox(
                        "Dependents",
                        dep_opts,
                        index=dep_opts.index(preset["Dependents"]),
                        key=f"{key_prefix}_dep",
                    )

        raw_input = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phoneservice,
            "MultipleLines": multiplelines,
            "InternetService": internet,
            "OnlineSecurity": onlinesecurity,
            "OnlineBackup": onlinebackup,
            "DeviceProtection": deviceprotection,
            "TechSupport": techsupport,
            "StreamingTV": streamingtv,
            "StreamingMovies": streamingmovies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        try:
            validated_input = CustomerProfile(**raw_input).model_dump()
        except ValidationError:
            st.error("Invalid customer profile input provided.")
            st.stop()
            return

        input_df = pd.DataFrame([validated_input])
        X_processed = preprocess_input(
            input_df, scaler, cat_cols, num_cols, expected_cols, template_X
        )

        prob_balanced = float(model.predict_proba(X_processed)[0][1])
        prob_calibrated = predict_calibrated_proba(model, X_processed)

        with col_results:
            st.markdown("### Risk Assessment & Retention Decision")
            risk_class, risk_label = classify_risk(prob_balanced)
            safe_risk_class = html.escape(risk_class, quote=True)
            safe_risk_label = html.escape(risk_label)
            safe_cal_prob = html.escape(f"{prob_calibrated:.1%}")
            safe_bal_prob = html.escape(f"{prob_balanced:.1%}")

            st.markdown(
                f"""
                <div class="metric-card" role="status" aria-live="polite">
                    <p class="metric-kicker">Calibrated Churn Probability (Platt-Scaled)</p>
                    <div class="metric-value">{safe_cal_prob}</div>
                    <span class="risk-pill {safe_risk_class}">{safe_risk_label}</span>
                    <p class="metric-sub">
                        Balanced Recall Score: <b>{safe_bal_prob}</b> &middot; Cohort Base Rate: <b>26.6%</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("Retention Economics Settings", expanded=False):
                e1, e2, e3 = st.columns(3)
                with e1:
                    ltv = st.number_input("Saved LTV ($)", 100.0, 5000.0, 780.0, step=20.0)
                with e2:
                    outreach_cost = st.number_input("Outreach Cost ($)", 5.0, 500.0, 50.0, step=5.0)
                with e3:
                    save_rate = st.slider("Save Rate (%)", 10, 80, 35) / 100.0

            expected_net_value = (prob_calibrated * save_rate * float(ltv)) - float(outreach_cost)
            decision_label = "Target for Retention" if expected_net_value > 0 else "Monitor Only"
            k1, k2 = st.columns(2)
            with k1:
                st.metric("Expected Net Value", f"${expected_net_value:+,.2f}")
            with k2:
                st.metric("Campaign Decision", decision_label)

            if prob_balanced > 0.6:
                st.error(
                    "**Immediate Action:** Elevated churn risk. Prioritize proactive outreach or contract-upgrade incentive."
                )
            elif prob_balanced > 0.4:
                st.warning(
                    "**Watch List:** Above-baseline churn signal. Include in standard retention engagement."
                )
            else:
                st.success(
                    "**Stable:** Low churn signal. Focus on service expansion rather than discount incentives."
                )

            if hasattr(model, "coef_"):
                contrib_df = explain_instance_contributions(model, X_processed, expected_cols)
                st.markdown("#### Cohort-Centered Log-Odds Drivers")
                fig = _render_driver_chart(contrib_df)
                st.pyplot(fig)
                plt.close(fig)

    with tab2:
        st.markdown("### 📊 Model Comparison & Calibration")
        st.write(
            "Balanced Logistic Regression maximizes recall (79.1%) on churning accounts, while post-hoc Platt sigmoid scaling calibrates its probability outputs back to the true 26.6% cohort prevalence."
        )
        st.markdown(
            """
            | Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |
            |---|---|---|---|---|---|---|---|
            | Random Forest (Baseline) | 78.5% | 0.63 | 47.3% | 0.54 | 0.815 | 0.605 | 0.148 |
            | Logistic Regression (Balanced) | 73.1% | 0.50 | 79.1% | 0.61 | 0.832 | 0.628 | 0.173 |
            | Deep Learning (MLP) | 78.0% | 0.63 | 43.3% | 0.51 | 0.829 | 0.637 | 0.143 |
            """
        )

        diag_plots = [
            ("roc_curve.png", "ROC Curve Comparison"),
            ("pr_curve.png", "Precision-Recall Curve Comparison"),
            ("lr_coef.png", "Top 10 LR Log-Odds Coefficients"),
        ]
        available_diag = [
            (os.path.join(BASE_DIR, "plots", fname), caption)
            for fname, caption in diag_plots
            if os.path.exists(os.path.join(BASE_DIR, "plots", fname))
        ]
        if available_diag:
            col_d1, col_d2 = st.columns(2)
            for idx, (img_path, caption) in enumerate(available_diag):
                target_col = col_d1 if idx % 2 == 0 else col_d2
                with target_col:
                    st.image(img_path, caption=caption)
        else:
            st.write(
                "Model comparison plots not found. Run `python src/generate_report.py` first."
            )

    with tab3:
        st.markdown("### 📈 Statistical Data Explorer (`n = 7,032`)")
        st.write(
            "Non-parametric and categorical association tests evaluated across usable IBM Telco records."
        )
        stats_df = _cached_exploratory_stats(DATA_PATH)
        st.dataframe(stats_df, use_container_width=True, hide_index=True)

        plots_dir = os.path.join(BASE_DIR, "plots")
        plot_files = [
            "churn_distribution.png",
            "monthly_charges_vs_churn.png",
            "contract_vs_churn.png",
            "tenure_vs_churn.png",
        ]
        if any(os.path.exists(os.path.join(plots_dir, name)) for name in plot_files):
            col_a, col_b = st.columns(2)
            with col_a:
                for name in plot_files[:2]:
                    path = os.path.join(plots_dir, name)
                    if os.path.exists(path):
                        st.image(path)
            with col_b:
                for name in plot_files[2:]:
                    path = os.path.join(plots_dir, name)
                    if os.path.exists(path):
                        st.image(path)
        else:
            st.write("EDA plots not found. Run `python src/eda.py` first.")


if __name__ == "__main__":
    main()
