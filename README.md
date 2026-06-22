# 🚀 NexusRetail: Multimodal Customer Intelligence & Dynamic Pricing Engine

NexusRetail is a next-generation customer intelligence and revenue optimization platform designed for modern e-commerce. It combines **Aspect-Based NLP Sentiment Analysis**, **GenAI Customer Recovery**, and **Machine Learning Price Elasticity Models** to drive retention and optimize margins.

---

## 📊 Architecture Overview

The system consists of a high-performance **FastAPI backend** that serves machine learning pipelines and AI models, paired with an interactive **Streamlit frontend** dashboard for executive decision-making.

```mermaid
graph TD
    Client[Streamlit Dashboard] <--> |REST API / JSON| API[FastAPI Gateway]
    
    subgraph AI Hub
        API <--> Classifier[Aspect Sentiment Classifier]
        API <--> Responder[GenAI Incentive Responder]
    end
    
    subgraph ML Pricing Engine
        API <--> Pricing[Dynamic Pricing Engine]
        API <--> CLV[CLV & Churn Predictor]
    end
    
    subgraph Data Analytics
        API <--> Funnel[Funnel & Cohorts Simulator]
    end
```

---

## 🔑 Key Features

### 1. 📊 Revenue Analytics Dashboard
- **Executive KPI Monitoring**: Track simulated annual revenue, completed transactions, Average Order Value (AOV), and customer review counts.
- **Interactive Funnel Simulator**: Live sliders to analyze how category price adjustments affect transaction drop-off rates and overall sales funnel performance.
- **Customer Retention Cohorts**: Interactive Heatmaps illustrating month-over-month customer retention.
- **Operational Aspect Friction**: Aggregated visualization of customer friction points (shipping speed, product quality, service, price) from NLP insights.

### 2. 🧠 AI Sentiment Hub
- **Aspect-Based Sentiment Extraction**: Automatically categorizes customer feedback (reviews, support tickets) into specific operational aspects (Product Quality, Shipping Speed, Customer Service, Price Value) and assigns positive/negative/neutral labels with confidence scores.
- **GenAI Customer Recovery**: Creates tailored, context-aware email responses with automated retention incentives (e.g., free shipping, credit, refunds) based on detected customer pain points.

### 3. 💸 ML Pricing Playground
- **Category Price Optimization**: Models demand curves to suggest pricing strategies for maximizing total revenue or net profit margin.
- **Personalized Retention Discounting**: Evaluates churn risk, customer lifetime value (CLV), and historical review sentiment to calculate individual, margin-preserving discount recommendations.

---

## 🛠️ Tech Stack

- **Backend Gateway**: FastAPI, Uvicorn, Pydantic
- **Frontend Dashboard**: Streamlit, Plotly
- **Data & Modeling**: Pandas, NumPy, Scikit-Learn, LightGBM, Joblib, PyTorch
- **Visualizations**: Plotly Express, Streamlit Custom CSS KPI Cards

---

## 🚀 Getting Started

### 📋 Prerequisites

Ensure you have **Python 3.9+** installed.

### 📥 Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/JanviSingh812/NexusRetail-Multimodal-Customer-Intelligence-Dynamic-Pricing-Engine.git
   cd NexusRetail
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### ⚙️ Running the Services

You need to run both the FastAPI backend and the Streamlit frontend.

1. **Start the FastAPI Backend**:
   ```bash
   python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
   *The backend documentation will be available at `http://127.0.0.1:8000/docs`.*

2. **Start the Streamlit Frontend**:
   ```bash
   streamlit run dashboard/app.py
   ```
   *The dashboard will launch in your default web browser at `http://localhost:8501`.*

---

## 🧪 Running Integration Tests

To verify that the complete end-to-end flow is working correctly:

```bash
python test_system.py
```

This test suite executes local component tests for the NLP and pricing engines, spins up a temporary FastAPI server, and tests all API endpoints (`/ai/analyze-sentiment`, `/ai/generate-response`, `/ml/predict-clv`, `/ml/optimize-price`, `/analytics/funnel`, `/analytics/summary`).
