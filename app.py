import streamlit as st
import pandas as pd
import numpy as np
from data_generator import load_or_create_data
from model_engine import FraudDetectionEngine, FEATURE_COLS

st.set_page_config(
    page_title="SentinelPay | Explainable UPI Fraud Detection",
    page_icon="🛡️",
    layout="wide"
)

@st.cache_resource
def init_system():
    df = load_or_create_data()
    engine = FraudDetectionEngine()
    engine.train(df)
    return df, engine

df, engine = init_system()

# Header
st.title("🛡️ SentinelPay: Hybrid Explainable UPI Fraud Detection System")
st.caption("Final Year Innovative Project • Real-Time Behavioral Risk Scoring (Random Forest + Isolation Forest + Explainable AI)")

# Top KPI Bar
col1, col2, col3, col4 = st.columns(4)
col1.metric("Dataset Transactions", f"{len(df):,}")
col2.metric("Model Test Accuracy", f"{engine.metrics['accuracy']}%")
col3.metric("ROC-AUC Score", f"{engine.metrics['roc_auc']}%")
col4.metric("Fraud Recall Rate", f"{engine.metrics['recall']}%")

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Live Transaction Simulator",
    "📂 Batch Scanner & Audit Log",
    "📊 Behavioral Analytics",
    "🧠 Model Metrics & Architecture (Viva)"
])

# ==========================================
# TAB 1: LIVE TRANSACTION SIMULATOR
# ==========================================
with tab1:
    st.subheader("Real-Time Transaction Risk Inspector")

    preset = st.radio(
        "Select a Demo Scenario Preset (or customize sliders below):",
        [
            "Custom Input",
            "Scenario A: Normal Grocery Payment (Legitimate)",
            "Scenario B: Unusual Late-Night Shopping (Step-Up OTP)",
            "Scenario C: Compromised Device Account Takeover (High-Risk Fraud)"
        ],
        horizontal=True
    )

    if preset == "Scenario A: Normal Grocery Payment (Legitimate)":
        defaults = dict(amt=650.0, hr=18, vel=1, dist=2.5, ratio=0.9, merch=0, dev=0, pin=0)
    elif preset == "Scenario B: Unusual Late-Night Shopping (Step-Up OTP)":
        defaults = dict(amt=8000.0, hr=1, vel=2, dist=25.0, ratio=3.1, merch=1, dev=0, pin=1)
    elif preset == "Scenario C: Compromised Device Account Takeover (High-Risk Fraud)":
        defaults = dict(amt=68000.0, hr=3, vel=8, dist=420.0, ratio=8.5, merch=1, dev=1, pin=3)
    else:
        defaults = dict(amt=2500.0, hr=14, vel=2, dist=5.0, ratio=1.2, merch=0, dev=0, pin=0)

    left_col, right_col = st.columns([1.1, 1])

    with left_col:
        st.markdown("#### Transaction Telemetry Input")
        c1, c2 = st.columns(2)
        with c1:
            amount_inr = st.number_input("Transaction Amount (₹)", min_value=1.0, max_value=100000.0, value=defaults["amt"], step=500.0)
            hour_of_day = st.slider("Hour of Day (0 = Midnight, 23 = 11 PM)", 0, 23, defaults["hr"])
            tx_count_last_1hr = st.slider("Transactions in Last 1 Hour (Velocity)", 1, 20, defaults["vel"])
            distance_from_home_km = st.number_input("Distance from Home Zone (km)", min_value=0.0, max_value=2000.0, value=defaults["dist"], step=5.0)
        with c2:
            amount_ratio_to_avg = st.slider("Ratio to User Average Spend (x)", 0.1, 15.0, defaults["ratio"], step=0.1)
            failed_pin_attempts = st.slider("Failed PIN Attempts Prior", 0, 5, defaults["pin"])
            is_new_merchant = st.selectbox("First-Time / Unknown Merchant?", [0, 1], index=defaults["merch"], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
            device_changed = st.selectbox("Recent New Device / SIM Swap?", [0, 1], index=defaults["dev"], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")

    tx_input = {
        "amount_inr": amount_inr,
        "hour_of_day": hour_of_day,
        "tx_count_last_1hr": tx_count_last_1hr,
        "distance_from_home_km": distance_from_home_km,
        "amount_ratio_to_avg": amount_ratio_to_avg,
        "is_new_merchant": is_new_merchant,
        "device_changed": device_changed,
        "failed_pin_attempts": failed_pin_attempts,
    }

    res = engine.evaluate_transaction(tx_input)

    with right_col:
        st.markdown("#### Hybrid AI Risk Assessment")
        if res["tier_color"] == "green":
            st.success(f"### Verdict: {res['verdict']}")
        elif res["tier_color"] == "orange":
            st.warning(f"### Verdict: {res['verdict']}")
        else:
            st.error(f"### Verdict: {res['verdict']}")

        st.progress(int(min(res["hybrid_risk_pct"], 100)))

        m1, m2, m3 = st.columns(3)
        m1.metric("Hybrid Risk Score", f"{res['hybrid_risk_pct']}%")
        m2.metric("Random Forest Prob", f"{res['rf_prob_pct']}%")
        m3.metric("Isolation Anomaly", f"{res['iso_score_pct']}%")

        st.info(f"**Automated Gateway Action:** {res['recommended_action']}")

        st.markdown("#### Explainable AI (XAI) Risk Breakdown")
        for r in res["reasons"]:
            st.write(f"• {r}")

# ==========================================
# TAB 2: BATCH SCANNER & AUDIT LOG
# ==========================================
with tab2:
    st.subheader("Live Stream Batch Audit & CSV Scanner")
    st.write("Simulate a live batch of 50 incoming UPI transactions or upload your own CSV file to audit high-risk payments.")

    uploaded_file = st.file_uploader("Optional: Upload Custom Transaction CSV", type=["csv"])

    if uploaded_file is not None:
        sample_df = pd.read_csv(uploaded_file)
    else:
        sample_df = df.sample(50, random_state=42).reset_index(drop=True)

    scored_df = engine.score_batch(sample_df)

    b1, b2, b3 = st.columns(3)
    b1.metric("Approved", int((scored_df["status"] == "APPROVED").sum()))
    b2.metric("Step-Up OTP Challenge", int((scored_df["status"] == "OTP_CHALLENGE").sum()))
    b3.metric("Blocked Fraud", int((scored_df["status"] == "BLOCKED").sum()))

    status_filter = st.multiselect(
        "Filter by Security Decision:",
        ["BLOCKED", "OTP_CHALLENGE", "APPROVED"],
        default=["BLOCKED", "OTP_CHALLENGE", "APPROVED"]
    )

    filtered_view = scored_df[scored_df["status"].isin(status_filter)].sort_values(
        by="risk_score_pct", ascending=False
    )
    st.dataframe(filtered_view)

    csv_bytes = filtered_view.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Audited Transaction Report (CSV)",
        data=csv_bytes,
        file_name="sentinelpay_audit_report.csv",
        mime="text/csv"
    )

# ==========================================
# TAB 3: BEHAVIORAL ANALYTICS
# ==========================================
with tab3:
    st.subheader("Transaction Behavioral Patterns & Feature Importance")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### Feature Importance (Random Forest)")
        imp_chart_df = engine.feature_importances.set_index("Feature")
        st.bar_chart(imp_chart_df)

    with col_b:
        st.markdown("#### Hourly Fraud Incidence (00:00 to 23:00 hrs)")
        hourly_fraud = df.groupby("hour_of_day")["is_fraud"].mean() * 100
        hourly_df = pd.DataFrame({"Fraud Rate (%)": np.round(hourly_fraud, 2)})
        st.line_chart(hourly_df)

    st.markdown("#### Dataset Comparison: Legitimate vs. Fraud Averages")
    summary_table = df.groupby("is_fraud")[FEATURE_COLS].mean().T
    summary_table.columns = ["Legitimate Avg (0)", "Fraud Avg (1)"]
    st.dataframe(summary_table.round(2))

# ==========================================
# TAB 4: MODEL METRICS & ARCHITECTURE
# ==========================================
with tab4:
    st.subheader("Model Evaluation & System Architecture (For Panel Viva)")

    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("Accuracy", f"{engine.metrics['accuracy']}%")
    mc2.metric("Precision", f"{engine.metrics['precision']}%")
    mc2_recall = engine.metrics['recall']
    mc3.metric("Recall", f"{mc2_recall}%")
    mc4.metric("F1-Score", f"{engine.metrics['f1']}%")
    mc5.metric("ROC-AUC", f"{engine.metrics['roc_auc']}%")

    st.markdown("#### Confusion Matrix (20% Holdout Test Set)")
    cm_df = pd.DataFrame(
        [
            [engine.metrics["tn"], engine.metrics["fp"]],
            [engine.metrics["fn"], engine.metrics["tp"]]
        ],
        index=["Actual Legitimate (0)", "Actual Fraud (1)"],
        columns=["Predicted Legitimate (0)", "Predicted Fraud (1)"]
    )
    st.table(cm_df)

    st.markdown("""
    #### Why a Hybrid Architecture?
    1. **Random Forest Classifier (75% Weight):** Excels at learning non-linear combinations of known fraud features (e.g., high velocity + odd hour + device swap) with high precision.
    2. **Isolation Forest (25% Weight):** An unsupervised anomaly detection algorithm that isolates rare statistical outliers even if a fraud pattern was never seen during training.
    3. **Three-Tier Friction Control:** Instead of a rigid binary block that frustrates genuine users, borderline scores (35%–70%) trigger a **Step-Up OTP / Biometric check**, reducing false-positive customer drop-off.
    """)
