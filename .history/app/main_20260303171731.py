from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
from app.schemas import TransactionInput, PredictionOutput

app = FastAPI(title="Ensemble Fraud Detection System")

# Modelleri ve Scaler'ı yükle
try:
    xgb_model = joblib.load('models/xgb_model.joblib')
    lgb_model = joblib.load('models/lgb_model.joblib')
    scaler = joblib.load('models/scaler.joblib')
except Exception as e:
    print(f"⚠️ Hata: Modeller yüklenemedi! {e}")

@app.post("/predict", response_model=PredictionOutput)
def predict(data: TransactionInput):
    try:
        # 1. Veri Hazırlama
        scaled_vars = scaler.transform([[data.amount, data.hour]])
        s_amount, s_hour = scaled_vars[0][0], scaled_vars[0][1]
        input_data = np.array(data.features + [s_amount, s_hour]).reshape(1, -1)
        
        # 2. Modellerden Skor Al
        xgb_prob = float(xgb_model.predict_proba(input_data)[0, 1])
        lgb_prob = float(lgb_model.predict_proba(input_data)[0, 1])
        
        # 3. Recall Odaklı Karar (Maksimum Riski Al)
        # Fraud yakalama şansımızı artırmak için iki modelden yüksek olanı seçiyoruz
        final_prob = max(xgb_prob, lgb_prob)
        
        if final_prob > 0.75:
            decision = "BLOCK"
            risk = "CRITICAL"
        elif final_prob > 0.45:
            decision = "REVIEW"
            risk = "MEDIUM"
        else:
            decision = "ALLOW"
            risk = "LOW"
            
        return {
            "fraud_probability": round(final_prob, 4),
            "decision": decision,
            "risk_level": risk,
            "model_consensus": {
                "xgboost_score": round(xgb_prob, 4),
                "lightgbm_score": round(lgb_prob, 4)
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))