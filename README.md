# Telco Müşteri Kaybı (Churn) Tahmin Projesi

Kaggle'daki **Telco Customer Churn** veri seti üzerinde makine öğrenmesi modelleri geliştirip REST API ve web arayüzü olarak sunan uçtan uca bir proje.

---

## Proje Yapısı

```
.
├── data/
│   └── Telco_customer_churn.xlsx   # ham veri seti
├── notebooks/
│   └── eda.ipynb                   # keşifsel veri analizi (çalıştırılmış)
├── src/
│   ├── preprocess.py               # veri temizleme, encoding, scaling
│   └── train.py                    # 5 model eğitimi & karşılaştırma
├── api/
│   └── main.py                     # FastAPI uygulaması
├── frontend/
│   └── index.html                  # tahmin arayüzü (vanilla JS)
├── models/                         # eğitim sonrası oluşur (git'te yok)
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## Kurulum

```bash
pip install -r requirements.txt
```

---

## Kullanım

### Adım 1 — Modeli Eğit

```bash
python src/train.py
```

5 model (Logistic Regression, Random Forest, Gradient Boosting, XGBoost, LightGBM) eğitilir, ROC-AUC'a göre en iyisi `models/` altına kaydedilir.

### Adım 2 — API'yi Başlat

```bash
uvicorn api.main:app --reload
```

- Arayüz: `http://localhost:8000`
- API dokümantasyonu: `http://localhost:8000/docs`

---

## Docker ile Tek Komut

```bash
docker compose up -d
```

Container'ı build sırasında modeli kendi eğitir. Servis `http://localhost:8080` adresinde başlar.
Diğer Docker projeleriyle çakışmaz — ayrı network (`telco-churn-net`) ve port kullanır.

```bash
docker compose down   # kapat
```

---

## API Endpoint'leri

| Endpoint | Metod | Açıklama |
|---|---|---|
| `/` | GET | Ana sayfa (arayüz) |
| `/predict` | POST | Churn tahmini |
| `/model-info` | GET | Model karşılaştırma tablosu |
| `/health` | GET | Servis durumu |
| `/docs` | GET | Swagger dokümantasyonu |

### `/predict` Örnek İstek

```json
{
  "Gender": "Male",
  "Senior Citizen": "Yes",
  "Partner": "No",
  "Dependents": "No",
  "Tenure Months": 3,
  "Phone Service": "Yes",
  "Multiple Lines": "No",
  "Internet Service": "Fiber optic",
  "Online Security": "No",
  "Online Backup": "No",
  "Device Protection": "No",
  "Tech Support": "No",
  "Streaming TV": "Yes",
  "Streaming Movies": "Yes",
  "Contract": "Month-to-month",
  "Paperless Billing": "Yes",
  "Payment Method": "Electronic check",
  "Monthly Charges": 92.0,
  "Total Charges": 276.0
}
```

**Yanıt:**
```json
{
  "churn": true,
  "churn_probability": 0.7267,
  "risk_level": "Yüksek",
  "message": "Bu müşteri hizmeti bırakabilir. Tutma kampanyası önerilebilir."
}
```

---

## Model Sonuçları

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| **Random Forest** ✓ | 0.8091 | 0.5967 | **0.8527** |
| Gradient Boosting | 0.8020 | 0.5915 | 0.8497 |
| XGBoost | 0.7984 | 0.5920 | 0.8483 |
| Logistic Regression | 0.8027 | 0.6096 | 0.8479 |
| LightGBM | 0.7892 | 0.5689 | 0.8371 |

Tahmin eşiği: **0.40** (churn tespitinde recall önceliklendirildi)

---

## EDA Notları

`notebooks/eda.ipynb` dosyasında detaylı analiz mevcut. Öne çıkan bulgular:

- **Kontrat tipi** en güçlü churn sinyali: month-to-month müşterilerde oran ~%43, iki yıllıkta ~%3
- **İlk 12 ay** kritik: bu dönemde churn oranı %48'e çıkıyor
- **Fiber optic** kullanıcıları DSL'e göre ~2× daha fazla ayrılıyor
- `Total Charges` sütununda ~11 satır boş değer vardı, median ile dolduruldu
