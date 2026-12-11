from pathlib import Path
import pandas as pd

DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "heart.csv"

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]
CATEGORICAL_COLUMNS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
NUMERIC_COLUMNS = ["age", "trestbps", "chol", "thalach", "oldpeak"]


def load_heart_data() -> pd.DataFrame:
    """Load a local CSV if present; otherwise download the UCI Cleveland dataset."""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        df = pd.read_csv(DATA_URL, names=COLUMNS, na_values="?")
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(DATA_PATH, index=False)

    # A user-provided CSV may contain the original target or already-binary target.
    if "target" not in df.columns:
        raise ValueError("Dataset must contain a 'target' column.")
    df = df.copy()
    df["target"] = pd.to_numeric(df["target"], errors="coerce")
    df = df.dropna(subset=["target"])
    df["target"] = (df["target"] > 0).astype(int)

    for col in COLUMNS[:-1]:
        if col not in df.columns:
            raise ValueError(f"Dataset is missing required column: {col}")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df[COLUMNS].reset_index(drop=True)
