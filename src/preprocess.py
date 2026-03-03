import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os
import logging

# Configure logging for professional tracking
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_and_prep(file_path='data/creditcard.csv', target_column='Class'):
    """
    Loads raw transaction data, performs feature engineering on time,
    scales numerical features, and splits the dataset for training.
    """
    if not os.path.exists(file_path):
        logging.error(f"Data source not found at {file_path}")
        raise FileNotFoundError(f"Dataset missing: {file_path}")
    
    logging.info("Loading dataset...")
    df = pd.read_csv(file_path)
    
    # Feature Engineering: Convert seconds to hour of day (0-23)
    df['Hour'] = (df['Time'] // 3600) % 24
    df = df.drop(['Time'], axis=1)
    
    # Feature Scaling: Standardize Amount and Hour
    scaler = StandardScaler()
    df[['Amount', 'Hour']] = scaler.fit_transform(df[['Amount', 'Hour']])
    
    # Persistence: Save scaler for inference consistency
    if not os.path.exists('models'):
        os.makedirs('models')
    joblib.dump(scaler, 'models/scaler.joblib')
    logging.info("Scaler saved to models/scaler.joblib")
    
    # Data Splitting: Stratified split to maintain class balance
    X = df.drop(target_column, axis=1)
    y = df[target_column]
    
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

if __name__ == "__main__":
    try:
        X_train, X_test, y_train, y_test = load_and_prep()
        logging.info(f"Preprocessing complete. Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
    except Exception as e:
        logging.error(f"Preprocessing failed: {str(e)}")