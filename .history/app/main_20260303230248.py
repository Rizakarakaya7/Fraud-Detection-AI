from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
import pandas as pd
from app.schemas import TransactionInput, PredictionOutput

app = FastAPI(title="Explainable Ensemble Fraud AI")

# Modelleri, Scaler'ı ve Explainer'ı yükle
try:
    xgb_model = joblib.load('models/xgb_model.joblib')
    lgb_model = joblib.load('models/lgb_model.joblib')
    scaler = joblib.load('models/scaler.joblib')
    lgb_explainer = joblib.load('models/lgb_explainer.joblib')
except Exception as e:
    print(f"⚠️ Kritik Hata: Modeller yüklenemedi! {e}")

# Özellik isimleri (Raporlama için)
FEATURE_NAMES = [f'V{i}' for i in range(1, 29)] + ['Amount', 'Hour']

@app.post("/predict", response_model=PredictionOutput)
def predict(data: TransactionInput):
    try:
        # 1. Veri Hazırlama (İsimlendirilmiş DataFrame ile SHAP uyumu)
        scaled_vars = scaler.transform([[data.amount, data.hour]])
        full_row = data.features + [scaled_vars[0][0], scaled_vars[0][1]]
        input_df = pd.DataFrame([full_row], columns=FEATURE_NAMES)
        
        # 2. Çift Model Tahmini
        xgb_prob = float(xgb_model.predict_proba(input_df)[0, 1])
        lgb_prob = float(lgb_model.predict_proba(input_df)[0, 1])
        final_prob = max(xgb_prob, lgb_prob)
        
        # 3. SHAP ile Karar Gerekçelendirme
        risk_reasons = []
        if final_prob > 0.3: # Belirli bir risk eşiği geçilince nedenleri bul
            shap_values = lgb_explainer.shap_values(input_df)
            
            # SHAP 2.0+ sürümlerinde output yapısı değişebilir, kontrol ediyoruz
            if isinstance(shap_values, list): # Multi-class veya eski yapı
                impacts = shap_values[1][0]
            else: # Binary veya yeni yapı
                impacts = shap_values[0]
            
            # En çok artıran (Fraud'u tetikleyen) ilk 3 özelliği bul
            top_indices = np.argsort(impacts)[-3:][::-1]
            risk_reasons = [f"{FEATURE_NAMES[i]} (Etki: {impacts[i]:.2f})" for i in top_indices if impacts[i] > 0]

        # 4. Karar Mantığı
        if final_prob > 0.75:
            decision = "BLOCK"
        elif final_prob > 0.40:
            decision = "REVIEW"
        else:
            decision = "ALLOW"
            
        return {
            "fraud_probability": round(final_prob, 4),
            "decision": decision,
            "risk_factors": risk_reasons,
            "model_consensus": {
                "xgboost": round(xgb_prob, 4),
                "lightgbm": round(lgb_prob, 4)
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))