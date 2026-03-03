import numpy as np
import joblib
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import recall_score
from imblearn.over_sampling import SMOTE
from preprocess import load_and_prep

def train_models():
    X_train, X_test, y_train, y_test = load_and_prep()
    
    # SMOTE ile dengeleme
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    
    # 1. XGBoost Eğitimi
    print("🚀 XGBoost eğitiliyor...")
    xgb_model = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, eval_metric='logloss')
    xgb_model.fit(X_res, y_res)
    xgb_recall = recall_score(y_test, xgb_model.predict(X_test))
    
    # 2. LightGBM Eğitimi
    print("🚀 LightGBM eğitiliyor...")
    lgb_model = LGBMClassifier(n_estimators=100, learning_rate=0.1, importance_type='gain')
    lgb_model.fit(X_res, y_res)
    lgb_recall = recall_score(y_test, lgb_model.predict(X_test))
    
    # Modelleri kaydet
    joblib.dump(xgb_model, 'models/xgb_model.joblib')
    joblib.dump(lgb_model, 'models/lgb_model.joblib')
    
    print(f"\n✅ Eğitim Tamamlandı!")
    print(f"XGBoost Recall: {xgb_recall:.4f}")
    print(f"LightGBM Recall: {lgb_recall:.4f}")

if __name__ == "__main__":
    train_models()