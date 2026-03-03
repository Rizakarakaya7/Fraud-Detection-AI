from pydantic import BaseModel, Field
from typing import List

class TransactionInput(BaseModel):
    # V1-V28 arası PCA bileşenleri
    features: List[float] = Field(..., min_items=28, max_items=28)
    amount: float
    hour: int = Field(..., ge=0, le=23) # 0 ile 23 arası tam sayı

class PredictionOutput(BaseModel):
    fraud_probability: float
    decision: str
    risk_level: str