"""Synthetic customer dataset generator with realistic segments and outliers."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


CLUSTERING_FEATURES = [
    "Age",
    "Annual_Income_k",
    "Spending_Score",
    "Purchase_Frequency",
    "Avg_Order_Value",
]


def generate_customer_dataset(
    output_path: str | Path = "data/customers.csv",
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a realistic customer dataset with 5 latent segments and outliers.

    Args:
        output_path: Destination CSV path.
        random_state: Seed for reproducibility.

    Returns:
        Generated DataFrame saved to `output_path`.
    """
    rng = np.random.default_rng(random_state)

    # Five distinct customer archetypes (50 customers each = 250 baseline rows)
    archetypes = [
        # (n, age_mean, age_sd, inc_mean, inc_sd, spend_mean, spend_sd, freq_mean, freq_sd, aov_mean, aov_sd)
        (50, 32, 4.0, 88, 8.0, 82, 6.0, 18, 2.5, 210, 20.0),  # VIP High-Value Loyalists
        (50, 45, 5.5, 90, 8.5, 20, 6.0, 6, 1.5, 160, 18.0),   # Affluent Careful Spenders
        (50, 24, 3.0, 28, 5.0, 80, 6.5, 15, 2.2, 75, 12.0),   # Young Trendsetters
        (50, 38, 5.0, 55, 6.0, 50, 5.5, 10, 1.8, 115, 14.0),  # Balanced Mainstream
        (50, 52, 5.5, 26, 5.0, 22, 6.0, 4, 1.2, 50, 10.0),    # Budget-Conscious
    ]

    frames: list[pd.DataFrame] = []
    for n, age_m, age_s, inc_m, inc_s, sp_m, sp_s, fr_m, fr_s, aov_m, aov_s in archetypes:
        df_seg = pd.DataFrame(
            {
                "Gender": rng.choice(["Male", "Female"], size=n),
                "Age": np.clip(rng.normal(age_m, age_s, n), 18, 70).round().astype(int),
                "Annual_Income_k": np.clip(rng.normal(inc_m, inc_s, n), 15, 130).round(1),
                "Spending_Score": np.clip(rng.normal(sp_m, sp_s, n), 1, 99).round(1),
                "Purchase_Frequency": np.clip(rng.normal(fr_m, fr_s, n), 1, 30).round().astype(int),
                "Avg_Order_Value": np.clip(rng.normal(aov_m, aov_s, n), 20, 320).round(2),
            }
        )
        frames.append(df_seg)

    # Inject 12 realistic anomalies / outliers across attributes so IQR detection removes them
    outliers = pd.DataFrame(
        [
            {"Gender": "Male", "Age": 35, "Annual_Income_k": 245.0, "Spending_Score": 95.0, "Purchase_Frequency": 22, "Avg_Order_Value": 240.0},
            {"Gender": "Female", "Age": 41, "Annual_Income_k": 280.0, "Spending_Score": 15.0, "Purchase_Frequency": 5, "Avg_Order_Value": 190.0},
            {"Gender": "Male", "Age": 29, "Annual_Income_k": 310.0, "Spending_Score": 88.0, "Purchase_Frequency": 24, "Avg_Order_Value": 265.0},
            {"Gender": "Female", "Age": 96, "Annual_Income_k": 48.0, "Spending_Score": 45.0, "Purchase_Frequency": 8, "Avg_Order_Value": 95.0},
            {"Gender": "Male", "Age": 102, "Annual_Income_k": 52.0, "Spending_Score": 30.0, "Purchase_Frequency": 4, "Avg_Order_Value": 70.0},
            {"Gender": "Female", "Age": 34, "Annual_Income_k": 65.0, "Spending_Score": 78.0, "Purchase_Frequency": 58, "Avg_Order_Value": 120.0},
            {"Gender": "Male", "Age": 28, "Annual_Income_k": 72.0, "Spending_Score": 85.0, "Purchase_Frequency": 64, "Avg_Order_Value": 135.0},
            {"Gender": "Female", "Age": 44, "Annual_Income_k": 85.0, "Spending_Score": 65.0, "Purchase_Frequency": 14, "Avg_Order_Value": 780.0},
            {"Gender": "Male", "Age": 39, "Annual_Income_k": 92.0, "Spending_Score": 70.0, "Purchase_Frequency": 16, "Avg_Order_Value": 860.0},
            {"Gender": "Female", "Age": 31, "Annual_Income_k": 260.0, "Spending_Score": 52.0, "Purchase_Frequency": 52, "Avg_Order_Value": 690.0},
            {"Gender": "Male", "Age": 94, "Annual_Income_k": 230.0, "Spending_Score": 12.0, "Purchase_Frequency": 3, "Avg_Order_Value": 55.0},
            {"Gender": "Female", "Age": 27, "Annual_Income_k": 42.0, "Spending_Score": 91.0, "Purchase_Frequency": 49, "Avg_Order_Value": 640.0},
        ]
    )

    df = pd.concat([*frames, outliers], ignore_index=True)
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    df.insert(0, "CustomerID", np.arange(1001, 1001 + len(df)))

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)
    return df
