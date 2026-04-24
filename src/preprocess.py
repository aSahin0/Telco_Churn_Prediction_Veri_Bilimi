import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os


# Lokasyon sütunlarının modele katkısı yok, müşteri ID'si zaten anlamsız
# Churn Score / CLTV / Churn Reason → bunlar zaten churn oldu mu olduktan sonra
# oluşturulan bilgiler, prediction anında elimizde olmaz — data leakage olur
DROP_COLS = [
    "CustomerID", "Count", "Country", "State", "City",
    "Zip Code", "Lat Long", "Latitude", "Longitude",
    "Churn Label", "Churn Score", "CLTV", "Churn Reason"
]

TARGET = "Churn Value"


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Total Charges object geliyor, bazı satırlarda " " (boşluk) var
    # pd.to_numeric ile coerce yapınca NaN oluyor, onları median ile kapatıyoruz
    # 11 satır civarında — çok az, mean de olurdu ama median daha güvenli
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
    tc_median = df["Total Charges"].median()
    df["Total Charges"].fillna(tc_median, inplace=True)

    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    df.drop(columns=cols_to_drop, inplace=True)

    return df


def encode_features(df: pd.DataFrame, fit=True, encoders=None):
    df = df.copy()

    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    # hedef sütun buraya girmemeli
    if TARGET in cat_cols:
        cat_cols.remove(TARGET)

    if encoders is None:
        encoders = {}

    for col in cat_cols:
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            # TODO: unseen label durumu için daha iyi bir strateji düşünülebilir
            df[col] = le.transform(df[col].astype(str))

    return df, encoders


def scale_features(X_train, X_test, scaler=None):
    num_cols = X_train.select_dtypes(include=["float64", "int64"]).columns.tolist()

    if scaler is None:
        scaler = StandardScaler()
        X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    else:
        X_train[num_cols] = scaler.transform(X_train[num_cols])

    X_test[num_cols] = scaler.transform(X_test[num_cols])
    return X_train, X_test, scaler


def prepare_data(path: str, save_artifacts=True, artifacts_dir="models"):
    df = load_data(path)
    df = clean(df)
    df, encoders = encode_features(df, fit=True)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # stratify önemli — %26 churn var, rastgele bölünce dağılım bozulabilir
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train, X_test, scaler = scale_features(X_train.copy(), X_test.copy())

    if save_artifacts:
        os.makedirs(artifacts_dir, exist_ok=True)
        joblib.dump(encoders, os.path.join(artifacts_dir, "encoders.pkl"))
        joblib.dump(scaler, os.path.join(artifacts_dir, "scaler.pkl"))
        print(f"  preprocessing artifact'ları kaydedildi ({artifacts_dir}/)")

    return X_train, X_test, y_train, y_test, encoders, scaler


def preprocess_single(raw: dict, encoders: dict, scaler, feature_cols: list) -> pd.DataFrame:
    """API'den gelen tek satır input için aynı pipeline'ı uygular."""
    df = pd.DataFrame([raw])

    df["Total Charges"] = pd.to_numeric(
        df["Total Charges"] if "Total Charges" in df.columns else [0],
        errors="coerce"
    ).fillna(0)

    for col, le in encoders.items():
        if col not in df.columns:
            continue
        try:
            df[col] = le.transform(df[col].astype(str))
        except ValueError:
            # eğitim setinde görülmeyen değer gelirse ilk sınıfla doldur
            df[col] = le.transform([le.classes_[0]])[0]

    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0

    df = df[feature_cols]

    num_cols = df.select_dtypes(include=["float64", "int64", "float32"]).columns.tolist()
    df[num_cols] = scaler.transform(df[num_cols])

    # numpy değil DataFrame döndür — model feature isimlerini tanımlı tutmak için
    return df
