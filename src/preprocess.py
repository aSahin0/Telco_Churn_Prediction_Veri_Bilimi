import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
import joblib
import os


# Modele katkısı olmayan ya da leakage riski taşıyan sütunlar
DROP_COLS = [
    "CustomerID", "Count", "Country", "State", "City",
    "Zip Code", "Lat Long", "Latitude", "Longitude",
    "Churn Label", "Churn Score", "CLTV", "Churn Reason"
]

TARGET = "Churn Value"

# Evet/Hayır → 1/0 dönüşümü yapılacak sütunlar
BINARY_MAP  = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
BINARY_COLS = [
    "Gender", "Senior Citizen", "Partner", "Dependents",
    "Phone Service", "Paperless Billing",
]

# Birden fazla kategorisi olan — OHE uygulanacak
OHE_COLS = [
    "Multiple Lines", "Internet Service",
    "Online Security", "Online Backup", "Device Protection", "Tech Support",
    "Streaming TV", "Streaming Movies",
    "Contract", "Payment Method",
]

NUM_COLS = ["Tenure Months", "Monthly Charges", "Total Charges"]


def load_data(path: str) -> pd.DataFrame:
    return pd.read_excel(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Total Charges string olarak geliyor, bazı satırlarda boşluk var
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
    df["Total Charges"].fillna(df["Total Charges"].median(), inplace=True)

    drop = [c for c in DROP_COLS if c in df.columns]
    df.drop(columns=drop, inplace=True)
    return df


def encode_binary(df: pd.DataFrame) -> pd.DataFrame:
    """Yes/No ve Gender sütunlarını 0/1'e çevirir."""
    df = df.copy()
    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = df[col].map(BINARY_MAP).fillna(0).astype(int)
    return df


def build_preprocessor() -> ColumnTransformer:
    """
    Sayısal → median impute + StandardScaler
    Binary  → passthrough (zaten 0/1, impute güvenliği için median)
    Kategorik → OneHotEncoder drop_first (dummy trap önlemi)
    """
    num_pipe = SkPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    bin_pipe = SkPipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUM_COLS),
            ("bin", bin_pipe, BINARY_COLS),
            ("ohe", OneHotEncoder(drop="first", sparse_output=False,
                                  handle_unknown="ignore"), OHE_COLS),
        ],
        remainder="drop",
    )


def prepare_data(path: str, artifacts_dir: str = "models"):
    df = load_data(path)
    df = clean(df)
    df = encode_binary(df)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    os.makedirs(artifacts_dir, exist_ok=True)
    return X_train, X_test, y_train, y_test


def preprocess_single(raw: dict) -> pd.DataFrame:
    """
    API'den gelen ham dict → pipeline'a girebilecek temiz DataFrame.
    Pipeline zaten OHE ve scaling'i uygular, burada sadece
    temizlik ve binary encoding yapılır.
    """
    df = pd.DataFrame([raw])

    df["Total Charges"] = pd.to_numeric(
        df["Total Charges"] if "Total Charges" in df.columns else [0],
        errors="coerce"
    ).fillna(0)

    df = encode_binary(df)

    # eğer bazı sütunlar yoksa varsayılanla doldur
    for col in OHE_COLS:
        if col not in df.columns:
            df[col] = "No"
    for col in NUM_COLS:
        if col not in df.columns:
            df[col] = 0
    for col in BINARY_COLS:
        if col not in df.columns:
            df[col] = 0

    return df
