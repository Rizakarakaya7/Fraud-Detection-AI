import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib

def load_and_prep():
    # Veriyi oku
    df = pd.read_csv('data/creditcard.csv')
    
    # 'Time' gereksiz, 'Amount' ise ölçeklenmeli
    scaler = StandardScaler()
    df['Amount'] = scaler.fit_transform(df[['Amount']])
    df = df.drop(['Time'], axis=1)
    
    # X (veriler) ve y (sonuçlar/etiketler) ayır
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    # Scaler'ı ilerde API'da kullanmak için kaydet
    joblib.dump(scaler, 'models/scaler.joblib')
    
    # Veriyi Eğitim (%80) ve Test (%20) olarak böl
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)