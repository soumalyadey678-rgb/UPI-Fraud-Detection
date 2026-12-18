# UPI-Fraud-Detection
# SentinelPay: Hybrid Explainable UPI Fraud & Behavioral Anomaly Detection System

## 1. Problem Statement
With the rapid surge of real-time digital payment rails like UPI, traditional static rule-based banking engines suffer from two critical flaws:
1. **High False Positives:** Blocking genuine emergency or high-value user transactions based on rigid daily limits.
2. **False Negatives:** Failing to detect sophisticated behavioral anomalies such as midnight micro-draining, sudden geo-velocity jumps, or compromised SIM/device takeovers.
Furthermore, conventional black-box ML models output a binary decision without explaining *why* a payment was flagged.

## 2. Proposed Solution
**SentinelPay** is a real-time Hybrid Machine Learning & Explainable Risk Engine that:
- Evaluates 8 behavioral and telemetry features in milliseconds.
- Combines **Supervised Learning (Random Forest - 75% weight)** for known fraud signatures with **Unsupervised Learning (Isolation Forest - 25% weight)** for zero-day outlier detection.
- Implements a **Three-Tier Adaptive Security Gate**:
  - **< 35% Risk:** Instant Approval (Zero friction)
  - **35% â€“ 70% Risk:** Step-Up OTP / Biometric Challenge
  - **>= 70% Risk:** Immediate Block & Account Freeze Alert
- Generates **Explainable AI (XAI)** root-cause attributions for every transaction.

## 3. How to Run
### Option A: One-Click Run (Windows)
Double-click `run_windows.bat`

### Option B: Terminal Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

