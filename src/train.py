# 3 model, SMOTE, GridSearchCV ile en iyi modeli bulup kaydeder.
# Çalıştır: python src/train.py

import os, sys, warnings, joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report
)
from sklearn.base import clone
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocess import prepare_data, build_preprocessor

DATA_PATH  = "data/Telco_customer_churn.xlsx"
MODELS_DIR = "models"


def get_metrics(name, pipeline, X_test, y_test):
    preds = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]
    return {
        "Model":     name,
        "Accuracy":  round(accuracy_score(y_test, preds),     4),
        "Precision": round(precision_score(y_test, preds),    4),
        "Recall":    round(recall_score(y_test, preds),       4),
        "F1":        round(f1_score(y_test, preds),           4),
        "ROC-AUC":   round(roc_auc_score(y_test, proba),      4),
    }


def main():
    print("=" * 62)
    print("   Telco Churn — SMOTE + GridSearchCV + 3 Model")
    print("=" * 62)

    print("\n>> Veri hazırlanıyor...")
    X_train, X_test, y_train, y_test = prepare_data(DATA_PATH, MODELS_DIR)

    print(f"   train: {len(X_train)} satır  |  test: {len(X_test)} satır")
    print(f"   churn oranı (train): {y_train.mean():.1%}\n")

    preprocessor = build_preprocessor()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # ── model tanımları + GridSearch grid'leri ──────────────────────────
    # SMOTE + ImbPipeline: resampler sadece fit sırasında çalışır,
    # predict/predict_proba sırasında pas geçilir → inference güvenli
    model_configs = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=42),
            {
                "classifier__C":            [0.01, 0.1, 1, 10],
                "classifier__penalty":      ["l2"],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {
                "classifier__n_estimators":  [100, 200],
                "classifier__max_depth":     [5, 10, None],
                "classifier__class_weight":  [None, "balanced"],
            },
        ),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", random_state=42, verbosity=0),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth":    [3, 5],
                "classifier__learning_rate":[0.05, 0.1, 0.2],
            },
        ),
    }

    print(">> GridSearchCV + SMOTE ile modeller eğitiliyor...\n")
    results      = []
    best_models  = {}

    for name, (clf, param_grid) in model_configs.items():
        print(f"   [{name}] grid aranıyor...", end=" ", flush=True)

        pipeline = ImbPipeline([
            ("preprocessor", clone(preprocessor)),
            ("smote",        SMOTE(random_state=42)),
            ("classifier",   clf),
        ])

        gs = GridSearchCV(
            pipeline, param_grid,
            cv=cv, scoring="roc_auc",
            n_jobs=-1, refit=True
        )
        gs.fit(X_train, y_train)

        best_pipeline = gs.best_estimator_
        metrics       = get_metrics(name, best_pipeline, X_test, y_test)
        results.append(metrics)
        best_models[name] = best_pipeline

        print(f"F1={metrics['F1']}  AUC={metrics['ROC-AUC']}  "
              f"best_params={gs.best_params_}")

    # ── karşılaştırma ────────────────────────────────────────────────────
    df_res = (
        pd.DataFrame(results)
        .set_index("Model")
        .sort_values("ROC-AUC", ascending=False)
    )

    print("\n>> Sonuçlar:\n")
    print(df_res.to_string())

    best_name     = df_res.index[0]
    best_pipeline = best_models[best_name]

    print(f"\n>> Seçilen: {best_name}  (AUC={df_res.loc[best_name,'ROC-AUC']})\n")
    print(classification_report(
        y_test, best_pipeline.predict(X_test),
        target_names=["Kalıyor", "Churn"]
    ))

    # ── kaydet ────────────────────────────────────────────────────────────
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(best_pipeline, os.path.join(MODELS_DIR, "pipeline.pkl"))
    joblib.dump(
        df_res.reset_index().to_dict("records"),
        os.path.join(MODELS_DIR, "comparison.pkl"),
    )
    print(f"Pipeline kaydedildi → {MODELS_DIR}/pipeline.pkl\n")


if __name__ == "__main__":
    main()
