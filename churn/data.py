"""Load, clean and split the IBM Telco churn data."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "telco_churn.csv"
SEED = 42

NUMERIC = ["tenure", "MonthlyCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]  # fmt: skip
# TotalCharges is left out on purpose: it is almost exactly tenure * MonthlyCharges.
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Churn"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Blank TotalCharges belong to brand-new customers (tenure 0) who have not been billed yet.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip().replace("", "0"))
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})
    if df[[*FEATURES, TARGET]].isna().any().any():
        raise ValueError("Unexpected missing or unmapped values in the churn data")
    return df


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """80/20 split with the same churn rate in both parts."""
    return train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=SEED)
