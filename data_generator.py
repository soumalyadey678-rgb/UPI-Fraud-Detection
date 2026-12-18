import os
import numpy as np
import pandas as pd

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "upi_transactions.csv")

def generate_dataset(n_samples: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Generates a realistic synthetic UPI transaction dataset for training and demo."""
    rng = np.random.default_rng(seed)

    # 86% legitimate, 14% fraud
    n_fraud = int(n_samples * 0.14)
    n_legit = n_samples - n_fraud

    # --- Legitimate Transactions ---
    legit_amount = np.round(rng.lognormal(mean=6.5, sigma=1.0, size=n_legit), 2)
    legit_amount = np.clip(legit_amount, 20.0, 45000.0)
    legit_hour_weights = np.array([
        0.01, 0.005, 0.005, 0.005, 0.005, 0.01,
        0.03, 0.05, 0.07, 0.08, 0.08, 0.07,
        0.07, 0.06, 0.06, 0.06, 0.06, 0.07,
        0.08, 0.07, 0.05, 0.03, 0.015, 0.015
    ])
    legit_hour_probs = legit_hour_weights / legit_hour_weights.sum()
    legit_hour = rng.choice(np.arange(24), size=n_legit, p=legit_hour_probs)

    legit_velocity = rng.poisson(lam=1.2, size=n_legit) + 1
    legit_distance = np.round(rng.exponential(scale=4.5, size=n_legit), 1)
    legit_ratio = np.round(rng.normal(loc=1.1, scale=0.45, size=n_legit), 2)
    legit_ratio = np.clip(legit_ratio, 0.1, 3.5)
    legit_new_merchant = rng.binomial(1, 0.22, size=n_legit)
    legit_device_changed = rng.binomial(1, 0.03, size=n_legit)
    legit_failed_pin = rng.choice([0, 1, 2], size=n_legit, p=[0.90, 0.08, 0.02])
    legit_label = np.zeros(n_legit, dtype=int)

    # --- Fraudulent Transactions ---
    fraud_amount = np.round(rng.uniform(4500.0, 95000.0, size=n_fraud), 2)
    fraud_hour_weights = np.array([
        0.12, 0.14, 0.15, 0.14, 0.10, 0.04,
        0.02, 0.02, 0.02, 0.02, 0.02, 0.02,
        0.02, 0.02, 0.02, 0.02, 0.02, 0.02,
        0.02, 0.02, 0.02, 0.02, 0.03, 0.04
    ])
    fraud_hour_probs = fraud_hour_weights / fraud_hour_weights.sum()
    fraud_hour = rng.choice(np.arange(24), size=n_fraud, p=fraud_hour_probs)

    fraud_velocity = rng.integers(3, 14, size=n_fraud)
    fraud_distance = np.round(rng.uniform(25.0, 850.0, size=n_fraud), 1)
    fraud_ratio = np.round(rng.uniform(2.8, 12.0, size=n_fraud), 2)
    fraud_new_merchant = rng.binomial(1, 0.85, size=n_fraud)
    fraud_device_changed = rng.binomial(1, 0.65, size=n_fraud)
    fraud_failed_pin = rng.choice([0, 1, 2, 3, 4], size=n_fraud, p=[0.15, 0.20, 0.25, 0.25, 0.15])
    fraud_label = np.ones(n_fraud, dtype=int)

    # Combine and shuffle
    df = pd.DataFrame({
        "amount_inr": np.concatenate([legit_amount, fraud_amount]),
        "hour_of_day": np.concatenate([legit_hour, fraud_hour]),
        "tx_count_last_1hr": np.concatenate([legit_velocity, fraud_velocity]),
        "distance_from_home_km": np.concatenate([legit_distance, fraud_distance]),
        "amount_ratio_to_avg": np.concatenate([legit_ratio, fraud_ratio]),
        "is_new_merchant": np.concatenate([legit_new_merchant, fraud_new_merchant]),
        "device_changed": np.concatenate([legit_device_changed, fraud_device_changed]),
        "failed_pin_attempts": np.concatenate([legit_failed_pin, fraud_failed_pin]),
        "is_fraud": np.concatenate([legit_label, fraud_label]),
    })

    # Add realistic label noise (1.5%) so metrics look authentic (~97% accuracy)
    noise_mask = rng.random(len(df)) < 0.015
    df.loc[noise_mask, "is_fraud"] = 1 - df.loc[noise_mask, "is_fraud"]

    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, "transaction_id", [f"UPI{100000 + i}" for i in range(len(df))])
    df.to_csv(DATA_FILE, index=False)
    return df

def load_or_create_data() -> pd.DataFrame:
    if not os.path.exists(DATA_FILE):
        return generate_dataset()
    return pd.read_csv(DATA_FILE)

if __name__ == "__main__":
    df = generate_dataset()
    print(f"Dataset generated successfully: {len(df)} rows saved to {DATA_FILE}")
