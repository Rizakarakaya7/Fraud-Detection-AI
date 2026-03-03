import joblib
import logging
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from app.schemas import TransactionInput, PredictionOutput

# Global configuration for logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

app = FastAPI(
    title="Explainable Fraud Detection API",
    description="A hybrid ensemble service (XGBoost & LightGBM) with SHAP-based interpretability.",
    version="1.0.0"
)

# Global variables for model persistence
try:
    xgb_model = joblib.load('models/xgb_model.joblib')
    lgb_model = joblib.load('models/lgb_model.joblib')
    scaler = joblib.load('models/scaler.joblib')
    lgb_explainer = joblib.load('models/lgb_explainer.joblib')
    logging.info("Inference assets loaded successfully.")
except Exception as e:
    logging.critical(f"Failed to load machine learning assets: {str(e)}")

# Metadata for feature engineering
FEATURE_NAMES = [f'V{i}' for i in range(1, 29)] + ['Amount', 'Hour']

@app.get("/health")
def health_check():
    """Service health check endpoint."""
    return {"status": "healthy", "version": "1.0.0"}

@app.post("/predict", response_model=PredictionOutput)
def predict(data: TransactionInput):
    """
    Performs real-time fraud detection using an ensemble of models.
    Provides local explanations via SHAP for riskier transactions.
    """
    try:
        # 1. Feature Preprocessing
        scaled_features = scaler.transform([[data.amount, data.hour]])
        standardized_amount, standardized_hour = scaled_features[0][0], scaled_features[0][1]
        
        # Assemble full feature vector
        raw_features = data.features + [standardized_amount, standardized_hour]
        input_df = pd.DataFrame([raw_features], columns=FEATURE_NAMES)
        
        # 2. Hybrid Model Inference (Ensemble)
        xgb_score = float(xgb_model.predict_proba(input_df)[0, 1])
        lgb_score = float(lgb_model.predict_proba(input_df)[0, 1])
        
        # Final decision based on the maximum risk score (Recall-oriented approach)
        final_probability = max(xgb_score, lgb_score)
        
        # 3. Decision Logic & Model Explainability
        risk_factors = []
        if final_probability > 0.35:
            logging.info(f"High risk detected ({final_probability:.2f}). Generating SHAP explanations.")
            shap_values = lgb_explainer.shap_values(input_df)
            
            # Handling SHAP versioning consistency
            impacts = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]
            
            # Extract top 3 features contributing to the fraud score
            top_contributors = np.argsort(impacts)[-3:][::-1]
            risk_factors = [
                f"{FEATURE_NAMES[idx]} (Impact: {impacts[idx]:.2f})" 
                for idx in top_contributors if impacts[idx] > 0
            ]

        # 4. Classification Thresholding
        if final_probability > 0.75:
            decision = "BLOCK"
        elif final_probability > 0.45:
            decision = "REVIEW"
        else:
            decision = "ALLOW"
            
        return {
            "fraud_probability": round(final_probability, 4),
            "decision": decision,
            "risk_factors": risk_factors,
            "model_consensus": {
                "xgboost": round(xgb_score, 4),
                "lightgbm": round(lgb_score, 4)
            }
        }
        
    except Exception as e:
        logging.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal inference error.")