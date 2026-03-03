import numpy as np
import joblib
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import recall_score, classification_report
from imblearn.over_sampling import SMOTE
from preprocess import load_and_prep
import os

def train_models():
    if not os.path.exists('models'):
        os.makedirs('models')

    print("🚀 Veri yükleniyor...")
    X_train, X_test, y_train, y_test = load_and_prep()
    
    # SMOTE ile veri dengeleme
    print("📈 SMOTE ile sentetik fraud verileri üretiliyor...")
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    
    # 1. XGBoost Eğitimi
    print("🧠 XGBoost eğitiliyor...")
    xgb_model = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, eval_metric='logloss')
    xgb_model.fit(X_res, y_res)
    xgb_preds = xgb_model.predict(X_test)
    xgb_recall = recall_score(y_test, xgb_preds)
    
    # 2. LightGBM Eğitimi
    print("🧠 LightGBM eğitiliyor...")
    lgb_model = LGBMClassifier(n_estimators=100, learning_rate=0.1, importance_type='gain', verbose=-1)
    lgb_model.fit(X_res, y_res)
    lgb_preds = lgb_model.predict(X_test)
    lgb_recall = recall_score(y_test, lgb_preds)
    
    # Modelleri kaydet
    joblib.dump(xgb_model, 'models/xgb_model.joblib')
    joblib.dump(lgb_model, 'models/lgb_model.joblib')
    
    print("\n✅ EĞİTİM TAMAMLANDI!")
    print(f"XGBoost Recall: {xgb_recall:.4f}")
    print(f"LightGBM Recall: {lgb_recall:.4f}")
    print("\n--- XGBoost Detaylı Rapor ---")
    print(classification_report(y_test, xgb_preds))
    print("\n--- LightGBM Detaylı Rapor ---")
    print(classification_report(y_test, lgb_preds))

if __name__ == "__main__":
    train_models()