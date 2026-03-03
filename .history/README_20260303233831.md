# 🛡️ Real-Time Fraud Detection System (Ensemble & Explainable AI)

A production-grade fraud detection pipeline designed to identify fraudulent credit card transactions in real-time. This system leverages **Ensemble Learning (XGBoost + LightGBM)**, handles extreme class imbalance via **SMOTE**, and provides local interpretability using **SHAP**.



## 🚀 Key Features

* **Hybrid Ensemble Architecture:** Combines XGBoost and LightGBM to maximize **Recall** while maintaining high precision.
* **Explainable AI (XAI):** Integrated **SHAP (SHapley Additive exPlanations)** to provide transparent reasoning for every "BLOCK" decision.
* **Real-Time API:** High-performance inference engine built with **FastAPI**.
* **Interactive Dashboard:** A professional **Streamlit** control panel for manual transaction auditing and risk visualization.
* **Advanced Feature Engineering:** Transformation of temporal data into cyclic "Hour of Day" features to capture time-based fraud patterns.
* **Class Imbalance Handling:** Implementation of **SMOTE** (Synthetic Minority Over-sampling Technique) to address the 0.17% fraud ratio.

## 🛠️ Tech Stack

* **Language:** Python 3.10+
* **ML Frameworks:** Scikit-Learn, XGBoost, LightGBM, Imbalanced-Learn
* **Explainability:** SHAP
* **API:** FastAPI, Uvicorn, Pydantic
* **Visualization:** Streamlit, Matplotlib, Pandas
* **Persistence:** Joblib

## 📂 Project Structure

```text
.
├── app/               # FastAPI microservice
│   ├── main.py        # API endpoints and inference logic
│   └── schemas.py     # Pydantic data validation models
├── data/              # Dataset directory (contains creditcard.csv)
├── models/            # Serialized models, scalers, and SHAP explainers
├── src/               # Core ML pipeline
│   ├── preprocess.py  # Feature engineering and scaling
│   └── train.py       # SMOTE-assisted ensemble training
├── dashboard.py       # Streamlit visual analytics interface
└── requirements.txt   # Project dependencies


## 📊 Dataset Information

Due to GitHub's file size limitations, the original dataset (`creditcard.csv`) is not included in this repository. 

To run this project, please:
1. Download the **Credit Card Fraud Detection** dataset from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
2. Extract the `creditcard.csv` file.
3. Place it inside the `data/` directory of this project.

The directory structure should look like this:
```text
RealTimeFraudAI/
└── data/
    └── creditcard.csv