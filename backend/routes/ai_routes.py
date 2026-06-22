from fastapi import APIRouter, Request, HTTPException
from backend.schemas import ReviewAnalysisRequest, ReviewAnalysisResponse, GenerateResponseRequest, GenerateResponseResponse, AspectDetail

router = APIRouter(prefix="/ai", tags=["AI Layer"])

@router.post("/analyze-sentiment", response_model=ReviewAnalysisResponse)
async def analyze_sentiment(request: Request, payload: ReviewAnalysisRequest):
    classifier = request.app.state.classifier
    if classifier is None:
        raise HTTPException(status_code=500, detail="Aspect Sentiment Classifier model is not loaded.")
    
    try:
        raw_results = classifier.analyze(payload.review_text)
        
        # Format to schema
        aspect_sentiment = {}
        for aspect, data in raw_results.items():
            aspect_sentiment[aspect] = AspectDetail(
                label=data["label"],
                score=data["score"]
            )
            
        return ReviewAnalysisResponse(
            review_text=payload.review_text,
            aspect_sentiment=aspect_sentiment
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

@router.post("/generate-response", response_model=GenerateResponseResponse)
async def generate_response(request: Request, payload: GenerateResponseRequest):
    responder = request.app.state.responder
    if responder is None:
        raise HTTPException(status_code=500, detail="Incentive Generator component is not loaded.")
        
    try:
        # Convert aspect sentiment schema back to raw dictionary for responder
        aspect_dict = {
            aspect: {"label": detail.label, "score": detail.score}
            for aspect, detail in payload.aspect_sentiment.items()
        }
        
        email_text = responder.generate_response(aspect_dict, customer_name=payload.customer_name)
        
        # Calculate recommended incentives list from aspects
        recommended_incentives = []
        for aspect, detail in payload.aspect_sentiment.items():
            if detail.label == "negative":
                if aspect == "shipping_speed":
                    recommended_incentives.append("Free Express Shipping")
                elif aspect == "product_quality":
                    recommended_incentives.append("20% Off Coupon or Replacement")
                elif aspect == "customer_service":
                    recommended_incentives.append("$15 Store Credit + Manager Call")
                elif aspect == "price_value":
                    recommended_incentives.append("15% Off Code or Price Match")
                    
        if not recommended_incentives:
            recommended_incentives.append("VIP Event Early Access (Code: NEXUSVIP)")
            
        return GenerateResponseResponse(
            generated_email=email_text,
            recommended_incentives=recommended_incentives
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation error: {str(e)}")
