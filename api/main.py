import os
import sys
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocess import preprocess_single

MODELS_DIR   = os.environ.get("MODELS_DIR", "models")
FRONTEND_DIR = os.environ.get("FRONTEND_DIR", "frontend")

app = FastAPI(
    title="Telco Churn Prediction API",
    description=(
        "Telco müşteri verisi alır, müşterinin yakın vadede "
        "hizmeti bırakıp bırakmayacağını tahmin eder."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_encoders = None
_scaler = None
_feature_cols = None
_comparison = None


def _load():
    global _model, _encoders, _scaler, _feature_cols, _comparison
    _model        = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
    _encoders     = joblib.load(os.path.join(MODELS_DIR, "encoders.pkl"))
    _scaler       = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    _feature_cols = joblib.load(os.path.join(MODELS_DIR, "feature_cols.pkl"))
    _comparison   = joblib.load(os.path.join(MODELS_DIR, "comparison.pkl"))


@app.on_event("startup")
def startup():
    try:
        _load()
        print("Model yüklendi, servis hazır.")
    except FileNotFoundError as e:
        print(f"UYARI: model dosyası bulunamadı — {e}")
        print("  -> önce 'python src/train.py' çalıştırın")

    # frontend klasörü varsa statik dosya olarak sun
    if os.path.isdir(FRONTEND_DIR):
        app.mount("/ui", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
        print(f"Arayüz: http://localhost:8000/ui")


# ---- input / output modelleri ----

class CustomerInput(BaseModel):
    Gender:           str   = Field(..., example="Male")
    Senior_Citizen:   str   = Field(..., alias="Senior Citizen",   example="No")
    Partner:          str   = Field(..., example="Yes")
    Dependents:       str   = Field(..., example="No")
    Tenure_Months:    int   = Field(..., alias="Tenure Months",    example=24)
    Phone_Service:    str   = Field(..., alias="Phone Service",    example="Yes")
    Multiple_Lines:   str   = Field(..., alias="Multiple Lines",   example="No")
    Internet_Service: str   = Field(..., alias="Internet Service", example="Fiber optic")
    Online_Security:  str   = Field(..., alias="Online Security",  example="No")
    Online_Backup:    str   = Field(..., alias="Online Backup",    example="Yes")
    Device_Protection:str   = Field(..., alias="Device Protection",example="No")
    Tech_Support:     str   = Field(..., alias="Tech Support",     example="No")
    Streaming_TV:     str   = Field(..., alias="Streaming TV",     example="Yes")
    Streaming_Movies: str   = Field(..., alias="Streaming Movies", example="Yes")
    Contract:         str   = Field(..., example="Month-to-month")
    Paperless_Billing:str   = Field(..., alias="Paperless Billing",example="Yes")
    Payment_Method:   str   = Field(..., alias="Payment Method",   example="Electronic check")
    Monthly_Charges:  float = Field(..., alias="Monthly Charges",  example=85.5)
    Total_Charges:    float = Field(..., alias="Total Charges",    example=2000.0)

    class Config:
        populate_by_name = True


class PredictionOut(BaseModel):
    churn: bool
    churn_probability: float
    risk_level: str
    message: str


# ---- endpoint'ler ----

@app.get("/", tags=["Genel"])
def root():
    if os.path.isdir(FRONTEND_DIR):
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))
    return {"service": "Telco Churn API", "docs": "/docs", "ui": "/ui"}


@app.get("/health", tags=["Genel"])
def health():
    if _model is None:
        raise HTTPException(503, detail="Model yüklü değil")
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOut, tags=["Tahmin"])
def predict(customer: CustomerInput):
    """
    Müşteri özelliklerini alır, churn tahminini döner.

    `risk_level`: Düşük (<0.30) / Orta (0.30–0.60) / Yüksek (>0.60)
    """
    if _model is None:
        raise HTTPException(503, detail="Model henüz yüklenmedi")

    raw = customer.model_dump(by_alias=True)

    try:
        X = preprocess_single(raw, _encoders, _scaler, _feature_cols)
    except Exception as exc:
        raise HTTPException(422, detail=f"Ön işleme hatası: {exc}")

    prob  = float(_model.predict_proba(X)[0][1])
    # 0.40 eşiği — churn tespitinde recall daha önemli, 0.5 çok muhafazakar kalıyordu
    churn = prob >= 0.40

    if prob < 0.30:
        risk = "Düşük"
    elif prob < 0.60:
        risk = "Orta"
    else:
        risk = "Yüksek"

    msg = (
        "Bu müşteri hizmeti bırakabilir. Tutma kampanyası önerilebilir."
        if churn else
        "Müşteri mevcut aboneliğine devam edecek gibi görünüyor."
    )

    return PredictionOut(
        churn=churn,
        churn_probability=round(prob, 4),
        risk_level=risk,
        message=msg,
    )


@app.get("/model-info", tags=["Model"])
def model_info():
    """5 modelin karşılaştırma tablosunu ve seçilen modeli döner."""
    if _model is None:
        raise HTTPException(503, detail="Model yüklü değil")
    return {
        "selected_model": type(_model).__name__,
        "comparison": _comparison or [],
    }


if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
