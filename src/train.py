import os
import joblib
import logging
import shap
import numpy as np
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import recall_score, classification_report
from imblearn.over_sampling import SMOTE
from preprocess import load_and_prep

# Set up professional logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def train_models():
    """
    Main training pipeline. Handles data loading, class balancing via SMOTE,
    ensemble model training (XGBoost & LightGBM), and SHAP explainer generation.
    """
    if not os.path.exists('models'):
        os.makedirs('models')

    logging.info("Starting data preparation and feature engineering...")
    X_train, X_test, y_train, y_test = load_and_prep()
    
    # Balancing the minority class (Fraud) using SMOTE
    logging.info(f"Original fraud cases: {sum(y_train == 1)}. Generating synthetic samples...")
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    logging.info(f"Balanced fraud cases: {sum(y_resampled == 1)}")
    
    # Training Model A: XGBoost
    logging.info("Training XGBoost Classifier...")
    xgb_model = XGBClassifier(
        n_estimators=100, 
        max_depth=6, 
        learning_rate=0.1, 
        eval_metric='logloss',
        random_state=42
    )
    xgb_model.fit(X_resampled, y_resampled)
    
    # Training Model B: LightGBM (Primary Model for Interpretability)
    logging.info("Training LightGBM Classifier...")
    lgb_model = LGBMClassifier(
        n_estimators=100, 
        learning_rate=0.1, 
        importance_type='gain', 
        verbose=-1,
        random_state=42
    )
    lgb_model.fit(X_resampled, y_resampled)
    
    # Generating SHAP Explainer for model transparency
    logging.info("Initializing SHAP Explainer (TreeExplainer)...")
    explainer = shap.TreeExplainer(lgb_model)
    
    # Model Persistence
    logging.info("Saving models and explainer to local storage...")
    joblib.dump(xgb_model, 'models/xgb_model.joblib')
    joblib.dump(lgb_model, 'models/lgb_model.joblib')
    joblib.dump(explainer, 'models/lgb_explainer.joblib')
    
    # Evaluation
    xgb_preds = xgb_model.predict(X_test)
    lgb_preds = lgb_model.predict(X_test)
    
    xgb_recall = recall_score(y_test, xgb_preds)
    lgb_recall = recall_score(y_test, lgb_preds)
    
    logging.info("Model Training Cycle Completed Successfully.")
    logging.info(f"Performance Metrics - XGBoost Recall: {xgb_recall:.4f}, LightGBM Recall: {lgb_recall:.4f}")

if __name__ == "__main__":
    try:
        train_models()
    except Exception as e:
        logging.error(f"Training pipeline crashed: {str(e)}")