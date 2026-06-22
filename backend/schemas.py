from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

# --- AI Layer Schemas ---
class ReviewAnalysisRequest(BaseModel):
    review_text: str = Field(..., description="The raw review text to analyze")

class AspectDetail(BaseModel):
    label: str = Field(..., description="Sentiment label: positive, negative, neutral")
    score: float = Field(..., description="Probability confidence score")

class ReviewAnalysisResponse(BaseModel):
    review_text: str
    aspect_sentiment: Dict[str, AspectDetail]

class GenerateResponseRequest(BaseModel):
    aspect_sentiment: Dict[str, AspectDetail]
    customer_name: Optional[str] = "Valued Customer"

class GenerateResponseResponse(BaseModel):
    generated_email: str
    recommended_incentives: List[str]

# --- ML Layer Schemas ---
class CLVRequest(BaseModel):
    age: int = Field(35, ge=18, le=100)
    region: str = Field("South")
    segment: str = Field("Occasional")
    recency: float = Field(30.0, description="Days since last purchase")
    frequency: int = Field(5, description="Total number of transactions in feature window")
    monetary: float = Field(200.0, description="Total spent in feature window")
    avg_quantity: float = Field(1.5, description="Average quantity per transaction")
    avg_discount: float = Field(0.1, description="Average discount rate received")
    total_sessions: int = Field(10, description="Total browse sessions in feature window")
    avg_duration: float = Field(8.0, description="Average session duration in minutes")
    cart_addition_rate: float = Field(0.3, description="Added to cart rate in sessions")
    conversion_rate: float = Field(0.1, description="Checkout completed rate in sessions")

class CLVResponse(BaseModel):
    predicted_clv_90d: float

class PriceOptimizeRequest(BaseModel):
    category: str = Field(..., description="Product category (Electronics, Apparel, etc.)")
    base_price: float = Field(..., gt=0.0)
    cost_price: float = Field(..., gt=0.0)
    day_of_week: Optional[int] = Field(None, ge=0, le=6)
    month: Optional[int] = Field(None, ge=1, le=12)

class PriceOption(BaseModel):
    discount_rate: float
    final_price: float
    predicted_volume: float
    revenue: float
    profit: float
    margin: float

class StrategyDetail(BaseModel):
    discount_rate: float
    final_price: float
    predicted_volume: float
    revenue: float
    profit: float

class PriceOptimizeResponse(BaseModel):
    category: str
    base_price: float
    cost_price: float
    max_revenue_strategy: StrategyDetail
    max_profit_strategy: StrategyDetail
    all_options: List[PriceOption]

class PersonalizeDiscountRequest(BaseModel):
    base_price: float
    cost_price: float
    customer_sentiment: Dict[str, AspectDetail]
    churn_risk: Optional[float] = 0.5
    clv: Optional[float] = 1000.0

class PersonalizeDiscountResponse(BaseModel):
    base_price: float
    personalized_price: float
    discount_rate: float
    reasons: List[str]
    margin_preserved: float
