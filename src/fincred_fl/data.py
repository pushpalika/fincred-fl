"""Dataset loading.

Supports the public Kaggle "Credit Risk Dataset" (laotse/credit-risk-dataset)
and a synthetic generator with the same schema, so the toolkit runs end to end
without downloading anything (useful for tests, CI and teaching).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "loan_status"

NUMERIC_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

# Fixed vocabularies keep one-hot columns identical across clients without
# any client having to reveal which categories it holds.
CATEGORICAL_FEATURES = {
    "person_home_ownership": ["RENT", "OWN", "MORTGAGE", "OTHER"],
    "loan_intent": [
        "EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT",
    ],
    "loan_grade": ["A", "B", "C", "D", "E", "F", "G"],
    "cb_person_default_on_file": ["N", "Y"],
}

ALL_COLUMNS = NUMERIC_FEATURES + list(CATEGORICAL_FEATURES) + [TARGET]


def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    labels = set(pd.unique(df[TARGET].dropna()))
    if not labels <= {0, 1}:
        raise ValueError(f"{TARGET} must be binary 0/1, found {sorted(labels)}")


def load_credit_risk(path: str | Path) -> pd.DataFrame:
    """Load the Kaggle credit risk CSV and apply row-level cleaning.

    Only row-wise rules that need no statistics are applied here (dropping
    impossible values), so nothing learned from test data leaks into training.
    Imputation and scaling happen later, per client, on training data only.
    """
    df = pd.read_csv(path)
    validate_schema(df)
    df = df[ALL_COLUMNS].copy()
    df = df[(df["person_age"].between(18, 100))]
    emp = df["person_emp_length"]
    df = df[emp.isna() | emp.between(0, 41)]  # same valid range as the paper
    df[TARGET] = df[TARGET].astype(int)
    return df.reset_index(drop=True)


def make_synthetic_credit_risk(n: int = 20000, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic dataset with the Kaggle credit-risk schema.

    The default probability follows a logistic model of realistic drivers
    (loan-to-income, grade, prior default, renting, short history), giving a
    default rate of roughly 20%, similar to the public dataset. Some values
    are set missing to exercise the imputation path.
    """
    rng = np.random.default_rng(seed)
    age = np.clip(rng.gamma(2.2, 3.5, n) + 20, 20, 80).round()  # median ~26, like the real data
    income = np.clip(rng.lognormal(10.95, 0.55, n), 4000, 1_500_000).round(-2)
    emp_len = np.clip(rng.poisson(np.clip((age - 20) / 5, 0.5, 15)), 0, 41).astype(float)
    hist = np.clip((age - 18) * rng.uniform(0.2, 0.6, n), 2, 30).round()

    home = rng.choice(CATEGORICAL_FEATURES["person_home_ownership"], n, p=[0.50, 0.08, 0.41, 0.01])
    intent = rng.choice(CATEGORICAL_FEATURES["loan_intent"], n)
    grade_idx = np.clip(rng.poisson(1.2, n), 0, 6)
    grade = np.array(CATEGORICAL_FEATURES["loan_grade"])[grade_idx]
    prior_default = np.where(rng.random(n) < 0.08 + 0.05 * grade_idx, "Y", "N")

    loan_amnt = np.clip(rng.lognormal(8.9, 0.6, n), 500, 35000).round(-1)
    int_rate = np.clip(7.5 + 2.3 * grade_idx + rng.normal(0, 1.0, n), 5.0, 23.0).round(2)
    pct_income = np.clip(loan_amnt / income, 0, 0.83).round(2)

    logit = (
        -3.1
        + 6.0 * pct_income
        + 0.45 * grade_idx
        + 0.6 * (prior_default == "Y")
        + 0.7 * (home == "RENT")
        - 0.4 * (home == "MORTGAGE")
        - 0.02 * emp_len
        - 0.25 * (np.log(income) - 10.9)
        + 0.25 * (intent == "MEDICAL")
        + 0.2 * (intent == "DEBTCONSOLIDATION")
        - 0.3 * (intent == "VENTURE")
        + rng.normal(0, 0.4, n)
    )
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    df = pd.DataFrame(
        {
            "person_age": age,
            "person_income": income,
            "person_emp_length": emp_len,
            "loan_amnt": loan_amnt,
            "loan_int_rate": int_rate,
            "loan_percent_income": pct_income,
            "cb_person_cred_hist_length": hist,
            "person_home_ownership": home,
            "loan_intent": intent,
            "loan_grade": grade,
            "cb_person_default_on_file": prior_default,
            TARGET: y,
        }
    )
    # Missingness like the real data (emp_length ~3%, int_rate ~10%).
    df.loc[rng.random(n) < 0.03, "person_emp_length"] = np.nan
    df.loc[rng.random(n) < 0.10, "loan_int_rate"] = np.nan
    return df


def load_dataset(source: str, synthetic_rows: int = 20000, seed: int = 42) -> pd.DataFrame:
    if source == "synthetic":
        return make_synthetic_credit_risk(synthetic_rows, seed)
    return load_credit_risk(source)
