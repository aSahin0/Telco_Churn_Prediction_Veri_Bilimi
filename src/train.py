# Birden fazla model dener, karşılaştırır, en iyisini kaydeder.
# Çalıştır: python src/train.py

import os, sys, warnings, joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocess import prepare_data

DATA_PATH = "data/Telco_customer_churn.xlsx"
MODELS_DIR = "models"


def get_metrics(name, model, X_test, y_test):
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "Model": name,
        "Accuracy":  round(accuracy_score(y_test, preds), 4),
        "Precision": round(precision_score(y_test, preds), 4),
        "Recall":    round(recall_score(y_test, preds), 4),
        "F1":        round(f1_score(y_test, preds), 4),
        "ROC-AUC":   round(roc_auc_score(y_test, proba), 4),
    }


def main():
    print("=" * 60)
    print("   Telco Churn — Model Karşılaştırma & Seçim")
    print("=" * 60)

    print("\n>> Veri hazırlanıyor...")
    X_train, X_test, y_train, y_test, encoders, scaler = prepare_data(
        DATA_PATH, save_artifacts=True, artifacts_dir=MODELS_DIR
    )
    joblib.dump(X_train.columns.tolist(), os.path.join(MODELS_DIR, "feature_cols.pkl"))

    print(f"   train: {len(X_train)} satır  |  test: {len(X_test)} satır")
    print(f"   churn oranı (train): {y_train.mean():.1%}  —  sınıf dengesizliği var, F1 & AUC'a bak\n")

    # --- model tanımları ---
    # LR: hızlı baseline, yorumlanabilir katsayılar
    # RF:  genellikle iyi çalışıyor tabular veride, overfitting'e dayanıklı
    # GB:  RF'den biraz daha yavaş ama çoğunlukla daha iyi
    # XGB: en çok bilinen boosting, hiperparametre hassas
    # LGBM: XGB'den hızlı, büyük veri setlerinde fark hissedilir
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=0.5, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=4,
            random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.08, max_depth=4,
            random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", random_state=42, verbosity=0
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=40,
            min_child_samples=20, random_state=42, verbose=-1
        ),
    }

    # --- eğit & değerlendir ---
    print(">> Modeller eğitiliyor...\n")
    all_results = []
    trained_models = {}

    for name, clf in models.items():
        print(f"   [{name}] ...", end=" ", flush=True)
        clf.fit(X_train, y_train)
        m = get_metrics(name, clf, X_test, y_test)
        all_results.append(m)
        trained_models[name] = clf
        print(f"F1={m['F1']}   AUC={m['ROC-AUC']}")

    # --- karşılaştırma tablosu ---
    df_res = pd.DataFrame(all_results).set_index("Model").sort_values("ROC-AUC", ascending=False)

    print("\n>> Sonuçlar (ROC-AUC sırasıyla):\n")
    print(df_res.to_string())

    # --- en iyi modeli seç ve kaydet ---
    best_name = df_res.index[0]
    best = trained_models[best_name]

    print(f"\n>> Seçilen: {best_name}  (AUC={df_res.loc[best_name,'ROC-AUC']})\n")
    print(classification_report(
        y_test, best.predict(X_test),
        target_names=["Kalıyor", "Churn"]
    ))

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(best, os.path.join(MODELS_DIR, "best_model.pkl"))
    joblib.dump(
        df_res.reset_index().to_dict("records"),
        os.path.join(MODELS_DIR, "comparison.pkl")
    )
    print(f"Model kaydedildi -> {MODELS_DIR}/best_model.pkl\n")


if __name__ == "__main__":
    main()
