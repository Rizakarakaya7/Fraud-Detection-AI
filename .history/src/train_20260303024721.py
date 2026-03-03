import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib
from preprocess import load_and_prep # Kendi yazdığımız fonksiyonu çağırıyoruz

def train_model():
    print("🚀 Veri hazırlanıyor...")
    X_train, X_test, y_train, y_test = load_and_prep()
    
    # Fraud verisi çok az olduğu için denge kurmamız lazım (Imbalanced Data)
    # scale_pos_weight = (Normal İşlem Sayısı / Fraud İşlem Sayısı)
    ratio = float(np.sum(y_train == 0)) / np.sum(y_train == 1)
    
    print(f"📈 Model eğitiliyor (Denge Katsayısı: {ratio:.2f})...")
    
    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=ratio, # Bu satır "Senior" dokunuşudur, hayat kurtarır.
        use_label_encoder=False,
        eval_metric='logloss'
    )
    
    model.fit(X_train, y_train)
    
    # Test sonuçlarını görelim
    preds = model.predict(X_test)
    print("\n✅ EĞİTİM TAMAMLANDI!")
    print("\n--- Model Raporu ---")
    print(classification_report(y_test, preds))
    
    # Modeli 'models/' klasörüne kaydet
    joblib.dump(model, 'models/fraud_model.joblib')
    print("\n💾 Model 'models/fraud_model.joblib' olarak kaydedildi.")

if __name__ == "__main__":
    train_model()