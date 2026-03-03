import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

def load_and_prep():
    # Veriyi oku
    path = 'data/creditcard.csv'
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} bulunamadı! Lütfen veriyi data klasörüne koyun.")
    
    df = pd.read_csv(path)
    
    # --- TIME BASED FEATURES ---
    # Saniyeyi günün saatine (0-23) çeviriyoruz
    df['Hour'] = (df['Time'] // 3600) % 24
    df = df.drop(['Time'], axis=1)
    
    # --- SCALING ---
    # Artık hem Amount hem Hour ölçeklenmeli
    scaler = StandardScaler()
    df[['Amount', 'Hour']] = scaler.fit_transform(df[['Amount', 'Hour']])
    
    # Modeller klasörüne scaler'ı kaydet
    if not os.path.exists('models'):
        os.makedirs('models')
    joblib.dump(scaler, 'models/scaler.joblib')
    
    # X (Özellikler) ve y (Hedef) ayır
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    # Eğitim ve Test setlerine böl (%80 - %20)
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_prep()
    print(f"✅ Veri Hazır: {X_train.shape[0]} eğitim satırı, {X_test.shape[0]} test satırı.")