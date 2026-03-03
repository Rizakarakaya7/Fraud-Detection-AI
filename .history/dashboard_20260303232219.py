import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import logging

# Page Configuration
st.set_page_config(
    page_title="Fraud AI Analytics Dashboard",
    layout="wide",
    page_icon="🛡️"
)

# Custom Styling
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    </style>
    """, unsafe_allow_index=True)

@st.cache_resource
def load_inference_assets():
    """Load machine learning models and scalers into cache."""
    try:
        xgb = joblib.load('models/xgb_model.joblib')
        lgb = joblib.load('models/lgb_model.joblib')
        scaler = joblib.load('models/scaler.joblib')
        explainer = joblib.load('models/lgb_explainer.joblib')
        return xgb, lgb, scaler, explainer
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None, None, None

# Load assets
xgb_model, lgb_model, scaler, lgb_explainer = load_inference_assets()
FEATURE_NAMES = [f'V{i}' for i in range(1, 29)] + ['Amount', 'Hour']

# --- SIDEBAR: Transaction Parameters ---
st.sidebar.header("💳 Transaction Input")
st.sidebar.markdown("Provide transaction details for real-time risk assessment.")

with st.sidebar.expander("Primary Indicators", expanded=True):
    input_amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=150.0, step=10.0)
    input_hour = st.slider("Transaction Hour (0-23)", 0, 23, 14)

with st.sidebar.expander("PCA Features (V1-V28)"):
    v_inputs = []
    for i in range(1, 29):
        val = st.number_input(f"Feature V{i}", value=0.0, step=0.1, format="%.2f")
        v_inputs.append(val)

# --- MAIN PANEL ---
st.title("🛡️ Fraud Detection Analytics System")
st.info("This dashboard utilizes an Ensemble of XGBoost and LightGBM with SHAP Explainability.")

if st.sidebar.button("RUN RISK ANALYSIS", use_container_width=True):
    if xgb_model is None:
        st.error("Inference assets are missing. Please run the training pipeline first.")
    else:
        # 1. Feature Preprocessing
        scaled_values = scaler.transform([[input_amount, input_hour]])
        standardized_features = v_inputs + [scaled_values[0][0], scaled_values[0][1]]
        input_df = pd.DataFrame([standardized_features], columns=FEATURE_NAMES)
        
        # 2. Model Inference
        xgb_prob = xgb_model.predict_proba(input_df)[0, 1]
        lgb_prob = lgb_model.predict_proba(input_df)[0, 1]
        final_risk_score = max(xgb_prob, lgb_prob)
        
        # 3. Metrics Display
        m1, m2, m3 = st.columns(3)
        m1.metric("XGBoost Risk Score", f"{xgb_prob*100:.1f}%")
        m2.metric("LightGBM Risk Score", f"{lgb_prob*100:.1f}%")
        
        if final_risk_score > 0.75:
            m3.error(f"DECISION: BLOCK (High Risk: {final_risk_score*100:.1f}%)")
        elif final_risk_score > 0.45:
            m3.warning(f"DECISION: REVIEW (Medium Risk: {final_risk_score*100:.1f}%)")
        else:
            m3.success(f"DECISION: ALLOW (Low Risk: {final_risk_score*100:.1f}%)")

        st.markdown("---")
        
        # --- SHAP INTERPRETABILITY ---
        st.subheader("🔬 Local Explanation (Interpretability Report)")
        st.write("The chart below identifies the key features driving this specific prediction.")
        
        shap_values = lgb_explainer.shap_values(input_df)
        impacts = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]
        
        # Data processing for visualization
        shap_df = pd.DataFrame({'Feature': FEATURE_NAMES, 'Impact': impacts})
        shap_df = shap_df.sort_values(by='Impact', ascending=False).head(10)
        
        # Plotting
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ['#ff4b4b' if x > 0 else '#0068c9' for x in shap_df['Impact']]
        ax.barh(shap_df['Feature'], shap_df['Impact'], color=colors)
        ax.set_xlabel('SHAP Value (Contribution to Fraud Score)')
        ax.set_title('Top 10 Risk Factors for Current Transaction')
        ax.invert_yaxis()
        
        st.pyplot(fig)
        st.caption("Note: Red bars indicate features that increase fraud risk; blue bars indicate features that decrease it.")

else:
    st.write("### 👈 Configure the transaction parameters on the left to start.")
    st.markdown("""
        **Operational Manual:**
        1. Enter the transaction amount and time.
        2. Provide the latent PCA features (V1-V28).
        3. Click **'Run Risk Analysis'** to view the ensemble results and SHAP insights.
    """)