from fastapi import APIRouter, Request, HTTPException
from backend.schemas import CLVRequest, CLVResponse, PriceOptimizeRequest, PriceOptimizeResponse, PersonalizeDiscountRequest, PersonalizeDiscountResponse

router = APIRouter(prefix="/ml", tags=["ML Layer"])

@router.post("/predict-clv", response_model=CLVResponse)
async def predict_clv(request: Request, payload: CLVRequest):
    pricing_engine = request.app.state.pricing_engine
    if pricing_engine is None:
        raise HTTPException(status_code=500, detail="Pricing/CLV engine is not loaded.")
        
    try:
        profile = payload.dict()
        clv_90d = pricing_engine.predict_customer_clv(profile)
        return CLVResponse(predicted_clv_90d=clv_90d)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"CLV inference error: {str(e)}")

@router.post("/optimize-price", response_model=PriceOptimizeResponse)
async def optimize_price(request: Request, payload: PriceOptimizeRequest):
    pricing_engine = request.app.state.pricing_engine
    if pricing_engine is None:
        raise HTTPException(status_code=500, detail="Pricing/CLV engine is not loaded.")
        
    try:
        opt = pricing_engine.optimize_price(
            category=payload.category,
            base_price=payload.base_price,
            cost_price=payload.cost_price,
            day_of_week=payload.day_of_week,
            month=payload.month
        )
        return PriceOptimizeResponse(
            category=payload.category,
            base_price=payload.base_price,
            cost_price=payload.cost_price,
            max_revenue_strategy=opt["max_revenue_strategy"],
            max_profit_strategy=opt["max_profit_strategy"],
            all_options=opt["all_options"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Price optimization error: {str(e)}")

@router.post("/personalize-discount", response_model=PersonalizeDiscountResponse)
async def personalize_discount(request: Request, payload: PersonalizeDiscountRequest):
    pricing_engine = request.app.state.pricing_engine
    if pricing_engine is None:
        raise HTTPException(status_code=500, detail="Pricing/CLV engine is not loaded.")
        
    try:
        # Convert aspect sentiment schema back to raw dictionary for pricing engine
        sentiment_dict = {
            aspect: {"label": detail.label, "score": detail.score}
            for aspect, detail in payload.customer_sentiment.items()
        }
        
        opt = pricing_engine.personalize_discount(
            base_price=payload.base_price,
            cost_price=payload.cost_price,
            customer_sentiment=sentiment_dict,
            churn_risk=payload.churn_risk,
            clv=payload.clv
        )
        return PersonalizeDiscountResponse(
            base_price=payload.base_price,
            personalized_price=opt["personalized_price"],
            discount_rate=opt["discount_rate"],
            reasons=opt["reasons"],
            margin_preserved=opt["margin_preserved"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Personalized discount calculation error: {str(e)}")
