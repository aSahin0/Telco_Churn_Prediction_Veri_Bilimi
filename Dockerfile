# ---- build aşaması: sadece train ----
FROM python:3.11-slim AS trainer

WORKDIR /app

# LightGBM ve XGBoost OpenMP gerektirir
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY data/      ./data/
COPY src/       ./src/
COPY src/__init__.py ./src/__init__.py

# container build sırasında modeli eğit, artifact'ları /app/models'e yaz
RUN python src/train.py


# ---- servis aşaması: sadece runtime kütüphaneleri ----
FROM python:3.11-slim AS api

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/       ./src/
COPY api/       ./api/
COPY frontend/  ./frontend/

# eğitilmiş model artifact'larını trainer aşamasından al
COPY --from=trainer /app/models ./models

ENV MODELS_DIR=models
ENV FRONTEND_DIR=frontend

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
