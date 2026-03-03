from pydantic import BaseModel, Field
from typing import List, Dict

class TransactionInput(BaseModel):
    """
    Standardized input schema for credit card transactions.
    """
    features: List[float] = Field(
        ..., 
        min_items=28, 
        max_items=28, 
        description="The 28 PCA-transformed features (V1-V28)."
    )
    amount: float = Field(..., gt=0, description="The transaction amount in currency units.")
    hour: int = Field(..., ge=0, le=23, description="The hour of the day when the transaction occurred.")

class PredictionOutput(BaseModel):
    """
    Standardized output schema for fraud analysis results.
    """
    fraud_probability: float = Field(..., description="The calculated probability of fraud (0.0 to 1.0).")
    decision: str = Field(..., description="Actionable decision: ALLOW, REVIEW, or BLOCK.")
    risk_factors: List[str] = Field(..., description="Key features contributing to the risk score via SHAP analysis.")
    model_consensus: Dict[str, float] = Field(..., description="Individual scores from ensemble models (XGBoost, LightGBM).")