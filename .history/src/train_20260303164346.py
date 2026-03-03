import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import joblib
from preprocess import load_and_prep

def train_model():
    print("🚀 Veri yükleniyor ve işleniyor...")
    X_train, X_test, y_train, y_test = load_and_prep()
    
    print(f"📊 Orijinal Fraud sayısı: {sum(y_train == 1)}")
    
    # --- SMOTE (Sentetik Veri Üretimi) ---
    print("📈 SMOTE ile veri dengeleniyor (Bu işlem biraz sürebilir)...")
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    
    print(f"✅ Yeni dengeli Fraud sayısı: {sum(y_res == 1)}")
    
    # --- MODEL EĞİTİMİ ---
    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        eval_metric='logloss',
        random_state=42
    )
    
    print("🧠 XGBoost eğitiliyor...")
    model.fit(X_res, y_res)
    
    # Değerlendirme
    preds = model.predict(X_test)
    print("\n--- GÜNCEL MODEL RAPORU (SMOTE + HOUR) ---")
    print(classification_report(y_test, preds))
    
    # Kaydet
    joblib.dump(model, 'models/fraud_model.joblib')
    print("\n💾 Model 'models/fraud_model.joblib' olarak güncellendi.")

if __name__ == "__main__":
    train_model()