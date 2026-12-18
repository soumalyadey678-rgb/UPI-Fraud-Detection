import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from data_generator import load_or_create_data

FEATURE_COLS = [
    "amount_inr",
    "hour_of_day",
    "tx_count_last_1hr",
    "distance_from_home_km",
    "amount_ratio_to_avg",
    "is_new_merchant",
    "device_changed",
    "failed_pin_attempts",
]

class FraudDetectionEngine:
    def __init__(self):
        self.rf_model = RandomForestClassifier(
            n_estimators=120,
            max_depth=8,
            random_state=42,
            class_weight="balanced"
        )
        self.iso_model = IsolationForest(
            n_estimators=100,
            contamination=0.14,
            random_state=42
        )
        self.metrics = {}
        self.feature_importances = pd.DataFrame()
        self.is_trained = False

    def train(self, df: pd.DataFrame):
        X = df[FEATURE_COLS]
        y = df["is_fraud"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        # Train Supervised Random Forest
        self.rf_model.fit(X_train, y_train)

        # Train Unsupervised Isolation Forest
        self.iso_model.fit(X_train)

        # Evaluate on Test Split
        y_pred = self.rf_model.predict(X_test)
        y_prob = self.rf_model.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)

        self.metrics = {
            "accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
            "precision": round(precision_score(y_test, y_pred) * 100, 2),
            "recall": round(recall_score(y_test, y_pred) * 100, 2),
            "f1": round(f1_score(y_test, y_pred) * 100, 2),
            "roc_auc": round(roc_auc_score(y_test, y_prob) * 100, 2),
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
            "test_size": len(X_test),
        }

        self.feature_importances = pd.DataFrame({
            "Feature": FEATURE_COLS,
            "Importance": np.round(self.rf_model.feature_importances_ * 100, 2)
        }).sort_values(by="Importance", ascending=False).reset_index(drop=True)

        self.is_trained = True

    def evaluate_transaction(self, tx_dict: dict) -> dict:
        input_df = pd.DataFrame([tx_dict])[FEATURE_COLS]

        # 1. Supervised Probability (0 to 1)
        rf_prob = float(self.rf_model.predict_proba(input_df)[0, 1])

        # 2. Unsupervised Anomaly Score (normalized to 0 to 1)
        raw_iso = float(self.iso_model.decision_function(input_df)[0])
        iso_anomaly_score = float(np.clip(0.5 - raw_iso, 0.0, 1.0))

        # 3. Hybrid Risk Score (0 to 100)
        hybrid_risk = round(((0.75 * rf_prob) + (0.25 * iso_anomaly_score)) * 100, 1)
        hybrid_risk = float(np.clip(hybrid_risk, 0.0, 100.0))

        # 4. Decision Tier
        if hybrid_risk < 35.0:
            verdict = "APPROVED"
            tier_color = "green"
            action = "Transaction cleared immediately with zero friction."
        elif hybrid_risk < 70.0:
            verdict = "STEP-UP OTP CHALLENGE"
            tier_color = "orange"
            action = "Hold payment for 30s and trigger biometric / Secondary OTP verification."
        else:
            verdict = "BLOCKED (HIGH FRAUD RISK)"
            tier_color = "red"
            action = "Block transaction immediately and alert user of suspicious attempt."

        # 5. Explainable AI (XAI) Reasons
        reasons = []
        if tx_dict["amount_ratio_to_avg"] >= 3.0:
            reasons.append(f"Spending Spike: Amount is {tx_dict['amount_ratio_to_avg']}x higher than user average.")
        if tx_dict["hour_of_day"] in [0, 1, 2, 3, 4, 5]:
            reasons.append(f"Odd-Hour Activity: Transaction initiated at {tx_dict['hour_of_day']:02d}:00 hrs.")
        if tx_dict["tx_count_last_1hr"] >= 5:
            reasons.append(f"High Velocity: {tx_dict['tx_count_last_1hr']} transactions within the last 1 hour.")
        if tx_dict["distance_from_home_km"] >= 50.0:
            reasons.append(f"Geo-Location Anomaly: {tx_dict['distance_from_home_km']} km away from primary zone.")
        if tx_dict["device_changed"] == 1:
            reasons.append("Hardware Alert: Recent new device / SIM change detected.")
        if tx_dict["failed_pin_attempts"] >= 2:
            reasons.append(f"Authentication Warning: {tx_dict['failed_pin_attempts']} failed PIN attempts prior to payment.")
        if tx_dict["is_new_merchant"] == 1 and tx_dict["amount_inr"] >= 10000:
            reasons.append(f"Unverified Payee: High transfer (INR {tx_dict['amount_inr']:,.0f}) to a first-time merchant.")

        if not reasons:
            reasons.append("Normal Behavioral Profile: All parameters match historical user baseline.")

        return {
            "hybrid_risk_pct": hybrid_risk,
            "rf_prob_pct": round(rf_prob * 100, 1),
            "iso_score_pct": round(iso_anomaly_score * 100, 1),
            "verdict": verdict,
            "tier_color": tier_color,
            "recommended_action": action,
            "reasons": reasons,
        }

    def score_batch(self, batch_df: pd.DataFrame) -> pd.DataFrame:
        results = batch_df.copy()
        X = results[FEATURE_COLS]
        rf_probs = self.rf_model.predict_proba(X)[:, 1]
        raw_iso = self.iso_model.decision_function(X)
        iso_scores = np.clip(0.5 - raw_iso, 0.0, 1.0)

        risk_scores = np.round(((0.75 * rf_probs) + (0.25 * iso_scores)) * 100, 1)
        results["risk_score_pct"] = np.clip(risk_scores, 0.0, 100.0)
        results["status"] = np.where(
            results["risk_score_pct"] >= 70.0,
            "BLOCKED",
            np.where(results["risk_score_pct"] >= 35.0, "OTP_CHALLENGE", "APPROVED")
        )
        return results
