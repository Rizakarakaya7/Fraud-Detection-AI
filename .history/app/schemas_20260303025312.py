from pydantic import BaseModel
from typing import List

class TransactionInput(BaseModel):
    # Kaggle verisindeki V1'den V28'e kadar olan özellikler ve Amount
    # Basitlik olması için hepsini bir liste olarak alalım
    features: List[float]
    amount: float

class PredictionOutput(BaseModel):
    fraud_probability: float
    decision: str