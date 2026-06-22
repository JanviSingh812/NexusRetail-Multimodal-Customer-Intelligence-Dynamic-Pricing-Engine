import os
import time
import subprocess
import requests
import sys

# Add current path to python path to import local modules directly
sys.path.append(os.getcwd())

from models.ai.classifier import AspectSentimentClassifier
from models.ai.generator import IncentiveResponder
from models.ml.pricing import DynamicPricingEngine

def test_local_components():
    print("====================================================")
    # 1. Test Sentiment Classifier
    print("Testing Aspect Sentiment Classifier...")
    classifier = AspectSentimentClassifier()
    review = "Great quality product! However, support was unhelpful and shipping was slow."
    sentiment = classifier.analyze(review)
    print(f"Input: {review}")
    print(f"Output Sentiment: {sentiment}\n")
    
    # 2. Test Response Generator
    print("Testing GenAI Incentive Responder...")
    responder = IncentiveResponder()
    response_email = responder.generate_response(sentiment, customer_name="John Doe")
    print("Generated Email:")
    print("-" * 50)
    print(response_email)
    print("-" * 50 + "\n")
    
    # 3. Test Pricing Engine
    print("Testing Dynamic Pricing Engine...")
    pricing = DynamicPricingEngine()
    optimize = pricing.optimize_price("Electronics", 200.0, 90.0)
    print(f"Optimize Price Recommendations (Max Profit): {optimize['max_profit_strategy']}")
    
    personalize = pricing.personalize_discount(
        base_price=200.0, 
        cost_price=90.0, 
        customer_sentiment=sentiment, 
        churn_risk=0.85, 
        clv=1800.0
    )
    print(f"Personalized Price Recommendation: {personalize}\n")
    print("Local Component Tests: SUCCESS!")
    print("====================================================")


def test_api_endpoints():
    print("\nStarting FastAPI Server for Integration Testing...")
    
    # Start FastAPI server as a subprocess, redirecting pipes to avoid buffering blockages
    server_process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8005"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    
    # Wait for the server to spin up using a retry loop
    print("Waiting for server to become responsive...")
    base_url = "http://127.0.0.1:8005/api/v1"
    
    server_ready = False
    for attempt in range(15):
        try:
            r_root = requests.get("http://127.0.0.1:8005/", timeout=1)
            if r_root.status_code == 200:
                server_ready = True
                print("Server is responsive and ready!")
                break
        except requests.exceptions.RequestException:
            pass
        time.sleep(1)
        
    if not server_ready:
        print("Error: FastAPI server failed to start within 15 seconds.")
        server_process.terminate()
        sys.exit(1)
        
    try:
        # Test root health check
        print("GET http://127.0.0.1:8005/")
        r_root = requests.get("http://127.0.0.1:8005/", timeout=3)
        assert r_root.status_code == 200, "Health check failed"
        print(f"Status Code: {r_root.status_code}, Response: {r_root.json()}\n")
        
        # Test Sentiment Endpoint
        print("POST /ai/analyze-sentiment")
        r_sent = requests.post(
            f"{base_url}/ai/analyze-sentiment",
            json={"review_text": "The delivery was delayed but customer support was very nice and resolved the issues."}
        )
        assert r_sent.status_code == 200, "Sentiment API failed"
        print(f"Status Code: {r_sent.status_code}, Response: {r_sent.json()}\n")
        
        aspects = r_sent.json()["aspect_sentiment"]
        
        # Test Responder Endpoint
        print("POST /ai/generate-response")
        r_resp = requests.post(
            f"{base_url}/ai/generate-response",
            json={"aspect_sentiment": aspects, "customer_name": "Alice Smith"}
        )
        assert r_resp.status_code == 200, "Responder API failed"
        print(f"Status Code: {r_resp.status_code}, Response: {r_resp.json()}\n")
        
        # Test CLV Prediction Endpoint
        print("POST /ml/predict-clv")
        r_clv = requests.post(
            f"{base_url}/ml/predict-clv",
            json={
                "age": 28,
                "region": "West",
                "segment": "Frequent Shopper",
                "recency": 12.0,
                "frequency": 14,
                "monetary": 550.0,
                "avg_quantity": 2.1,
                "avg_discount": 0.15,
                "total_sessions": 30,
                "avg_duration": 12.4,
                "cart_addition_rate": 0.45,
                "conversion_rate": 0.35
            }
        )
        assert r_clv.status_code == 200, "CLV prediction API failed"
        print(f"Status Code: {r_clv.status_code}, Response: {r_clv.json()}\n")
        
        # Test Pricing Optimization Endpoint
        print("POST /ml/optimize-price")
        r_opt = requests.post(
            f"{base_url}/ml/optimize-price",
            json={"category": "Apparel", "base_price": 80.0, "cost_price": 30.0}
        )
        assert r_opt.status_code == 200, "Price optimization API failed"
        print(f"Status Code: {r_opt.status_code}, Response: {r_opt.json().keys()}\n")
        
        # Test Analytics Funnel Endpoint
        print("GET /analytics/funnel")
        r_fun = requests.get(f"{base_url}/analytics/funnel")
        assert r_fun.status_code == 200, "Funnel stats API failed"
        print(f"Status Code: {r_fun.status_code}, Response: {r_fun.json().keys()}\n")
        
        # Test Analytics Summary Endpoint
        print("GET /analytics/summary")
        r_sum = requests.get(f"{base_url}/analytics/summary")
        assert r_sum.status_code == 200, "Summary stats API failed"
        print(f"Status Code: {r_sum.status_code}, Response: {r_sum.json()}\n")
        
        print("API Integration Tests: SUCCESS!")
        
    except AssertionError as ae:
        print(f"API Integration Tests FAILED: {ae}")
        sys.exit(1)
    except Exception as e:
        print(f"Error during API testing: {e}")
        sys.exit(1)
    finally:
        # Shut down FastAPI subprocess
        print("Shutting down FastAPI testing server...")
        server_process.terminate()
        server_process.wait()
        print("FastAPI server shut down successfully.")


if __name__ == "__main__":
    test_local_components()
    test_api_endpoints()
    print("\nALL INTEGRATION AND COMPONENT TESTS COMPLETED SUCCESSFULLY!")
