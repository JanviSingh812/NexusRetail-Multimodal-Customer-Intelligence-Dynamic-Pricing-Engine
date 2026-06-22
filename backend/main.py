import os
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Import local modules
from models.ai.classifier import AspectSentimentClassifier
from models.ai.generator import IncentiveResponder
from models.ml.pricing import DynamicPricingEngine
from backend.routes import ai_routes, ml_routes, analytics_routes

app = FastAPI(
    title="NexusRetail API",
    description="Multimodal Customer Intelligence & Dynamic Pricing Engine API Service",
    version="1.0.0"
)

# Enable CORS for frontend clients (e.g. Streamlit or browsers)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    print("Initializing NexusRetail Backend Services...")
    
    # Initialize models and cache them in application state
    # This keeps models in memory for low-latency serving
    model_dir = os.path.join(os.getcwd(), "models", "saved_models")
    
    app.state.classifier = AspectSentimentClassifier(model_dir=model_dir)
    app.state.responder = IncentiveResponder()
    app.state.pricing_engine = DynamicPricingEngine(model_dir=model_dir)
    
    print("All models and components loaded successfully.")

@app.get("/")
async def root():
    return {
        "status": "healthy",
        "service": "NexusRetail Customer Intelligence & Revenue Optimization Engine",
        "version": "1.0.0"
    }

# Register Routers
app.include_router(ai_routes.router, prefix="/api/v1")
app.include_router(ml_routes.router, prefix="/api/v1")
app.include_router(analytics_routes.router, prefix="/api/v1")

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
