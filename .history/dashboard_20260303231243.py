import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Sayfa Ayarları
st.set_page_config(page_title="Fraud AI Dashboard", layout="wide", page_icon="🛡️")

st.title("🛡️ Real-Time Fraud Detection AI Panel")
st.markdown("---")

# Modelleri Yükle
@st.cache_resource
def load_models():
    xgb = joblib.load('models/xgb_model.joblib')
    lgb = joblib.load('models/lgb_model.joblib')
    scaler = joblib.load('models/scaler.joblib')
    explainer = joblib.load('models/lgb_explainer.joblib')
    return xgb, lgb, scaler, explainer

xgb_model, lgb_model, scaler, lgb_explainer = load_models()
FEATURE_NAMES = [f'V{i}' for i in range(1, 29)] + ['Amount', 'Hour']

# --- YAN PANEL (INPUT) ---
st.sidebar.header("💳 İşlem Parametreleri")
st.sidebar.subheader("Ana Değerler")
input_amount = st.sidebar.number_input("İşlem Tutarı ($)", min_value=0.0, value=150.0)
input_hour = st.sidebar.slider("İşlem Saati", 0, 23, 14)

st.sidebar.subheader("PCA Bileşenleri (V1-V28)")
# Varsayılan olarak 0.0 olan 28 adet giriş kutusu
v_inputs = []
for i in range(1, 29):
    val = st.sidebar.number_input(f"V{i} Değeri", value=0.0, step=0.1, format="%.2f")
    v_inputs.append(val)

# --- ANA PANEL (ANALİZ) ---
if st.sidebar.button("🔍 İŞLEMİ ANALİZ ET", use_container_width=True):
    # 1. Veriyi Hazırla
    scaled_vars = scaler.transform([[input_amount, input_hour]])
    full_row = v_inputs + [scaled_vars[0][0], scaled_vars[0][1]]
    input_df = pd.DataFrame([full_row], columns=FEATURE_NAMES)
    
    # 2. Tahminler
    xgb_prob = xgb_model.predict_proba(input_df)[0, 1]
    lgb_prob = lgb_model.predict_proba(input_df)[0, 1]
    final_prob = max(xgb_prob, lgb_prob)
    
    # 3. Skor Göstergeleri
    col1, col2, col3 = st.columns(3)
    col1.metric("XGBoost Risk Skoru", f"%{xgb_prob*100:.2f}")
    col2.metric("LightGBM Risk Skoru", f"%{lgb_prob*100:.2f}")
    
    # Karar Kutusu
    if final_prob > 0.75:
        col3.error(f"KARAR: BLOCK (Risk: %{final_prob*100:.1f})")
    elif final_prob > 0.40:
        col3.warning(f"KARAR: REVIEW (Risk: %{final_prob*100:.1f})")
    else:
        col3.success(f"KARAR: ALLOW (Risk: %{final_prob*100:.1f})")

    st.markdown("---")
    
    # --- SHAP GÖRSELLEŞTİRME ---
    st.subheader("🔬 Kararın Nedenleri (Açıklanabilirlik)")
    
    shap_values = lgb_explainer.shap_values(input_df)
    # Binary classification için SHAP yapısını düzeltelim
    impacts = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]
    
    # DataFrame oluştur ve sırala
    shap_df = pd.DataFrame({'Özellik': FEATURE_NAMES, 'EtkiSkoru': impacts})
    shap_df = shap_df.sort_values(by='EtkiSkoru', ascending=False).head(10)
    
    # Grafik Çizimi
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ['red' if x > 0 else 'blue' for x in shap_df['EtkiSkoru']]
    ax.barh(shap_df['Özellik'], shap_df['EtkiSkoru'], color=colors)
    ax.set_xlabel('SHAP Değeri (Fraud İhtimaline Etkisi)')
    ax.invert_yaxis() # En etkili en üstte
    st.pyplot(fig)
    
    st.info("💡 Kırmızı barlar fraud ihtimalini artıran, mavi barlar ise azaltan faktörleri gösterir.")

else:
    st.info("Analiz başlatmak için sol paneldeki parametreleri girin ve butona basın.")
    # Örnek bir resim veya grafik buraya gelebilir