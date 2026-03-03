from fastapi import FastAPI
import joblib
import numpy as np
from app.schemas import TransactionInput, PredictionOutput

app = FastAPI(title="Real-Time Fraud Detection AI")

# Modelleri yükleyelim (Dükkan açılırken bir kez yüklenir)
model = joblib.load('models/fraud_model.joblib')
scaler = joblib.load('models/scaler.joblib')

@app.get("/")
def home():
    return {"message": "Fraud Detection API is Running!"}

@app.post("/predict", response_model=PredictionOutput)
def predict(data: TransactionInput):
    # 1. Gelen Amount'u ölçeklendir (Model eğitimdeki gibi bekliyor)
    scaled_amount = scaler.transform([[data.amount]])[0][0]
    
    # 2. Tüm feature'ları birleştir (V1-V28 + Scaled Amount)
    full_features = data.features + [scaled_amount]
    final_input = np.array(full_features).reshape(1, -1)
    
    # 3. Tahmin yap (Olasılık alalım)
    prob = model.predict_proba(final_input)[0, 1]
    
    # 4. Karar ver (Threshold: 0.7 olsun)
    if prob > 0.7:
        decision = "BLOCK"
    elif prob > 0.4:
        decision = "REVIEW"
    else:
        decision = "ALLOW"
    
    return {
        "fraud_probability": float(prob),
        "decision": decision
    }