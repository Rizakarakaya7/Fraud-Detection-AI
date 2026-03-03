from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
from app.schemas import TransactionInput, PredictionOutput

app = FastAPI(title="Pro-Level Fraud Detection API")

# Başlangıçta modelleri yükle
try:
    model = joblib.load('models/fraud_model.joblib')
    scaler = joblib.load('models/scaler.joblib')
except:
    print("⚠️ UYARI: Model dosyaları bulunamadı! Lütfen önce train.py çalıştırın.")

@app.get("/")
def health_check():
    return {"status": "active", "model_version": "2.0 (SMOTE + TimeFeatures)"}

@app.post("/predict", response_model=PredictionOutput)
def predict(data: TransactionInput):
    try:
        # 1. Scaler artık [Amount, Hour] şeklinde 2 sütun bekliyor
        scaled_vars = scaler.transform([[data.amount, data.hour]])
        s_amount = scaled_vars[0][0]
        s_hour = scaled_vars[0][1]
        
        # 2. Giriş verisini oluştur: V1-V28 + s_amount + s_hour
        input_data = np.array(data.features + [s_amount, s_hour]).reshape(1, -1)
        
        # 3. Tahmin
        prob = float(model.predict_proba(input_data)[0, 1])
        
        # 4. Karar Mekanizması
        if prob > 0.8:
            decision = "BLOCK"
            risk = "HIGH"
        elif prob > 0.4:
            decision = "REVIEW"
            risk = "MEDIUM"
        else:
            decision = "ALLOW"
            risk = "LOW"
            
        return {
            "fraud_probability": round(prob, 4),
            "decision": decision,
            "risk_level": risk
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))