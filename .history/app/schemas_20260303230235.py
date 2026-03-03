from pydantic import BaseModel, Field
from typing import List, Dict

class TransactionInput(BaseModel):
    features: List[float] = Field(..., min_items=28, max_items=28)
    amount: float
    hour: int = Field(..., ge=0, le=23)

class PredictionOutput(BaseModel):
    fraud_probability: float
    decision: str
    risk_factors: List[str] # SHAP'tan gelen kararın nedenleri
    model_consensus: Dict[str, float]