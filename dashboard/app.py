import os
import requests
import streamlit as st
import pandas as pd
from datetime import datetime

# Import plotting components
from components.visuals import plot_funnel, plot_cohort_heatmap, plot_elasticity_curve, plot_sentiment_breakdown

# Page Configuration
st.set_page_config(
    page_title="NexusRetail | Multimodal Intelligence & Pricing Engine",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API endpoint URL
API_URL = "http://127.0.0.1:8000/api/v1"

# Utility function for API requests with local mock fallbacks
def api_request(method, endpoint, json_data=None):
    try:
        url = f"{API_URL}/{endpoint}"
        if method == "GET":
            response = requests.get(url, timeout=2.0)
        else:
            response = requests.post(url, json=json_data, timeout=2.0)
            
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        # Backend is offline, print warning or log
        pass
    return None

# Local fallback simulation logic if API is offline
def get_mock_summary():
    return {
        "total_revenue": 1054320.50,
        "total_orders": 10244,
        "avg_order_value": 102.92,
        "total_reviews": 1000,
        "negative_counts": {
            "shipping_speed": 185,
            "product_quality": 142,
            "customer_service": 218,
            "price_value": 312
        }
    }

def get_mock_funnel():
    return {
        "visited_home": 12500,
        "visited_search": 10250,
        "visited_detail": 7800,
        "added_to_cart": 3200,
        "started_checkout": 1900,
        "completed_purchase": 1150
    }

def get_mock_cohorts():
    # Generate static mock cohort matrix (Jan to May 2026)
    months = ["2025-06", "2025-07", "2025-08", "2025-09", "2025-10", "2025-11"]
    records = []
    for i, m in enumerate(months):
        row = {"cohort_month": m}
        for j in range(12 - i):
            if j == 0:
                row[str(j)] = 1.0
            else:
                # Decay pattern
                row[str(j)] = round(max(0.05, 0.40 / j - 0.02 * i + (0.01 * (j%2))), 4)
        records.append(row)
        
    return {
        "cohort_sizes": {m: 100 for m in months},
        "retention_matrix": records
    }

def get_mock_sentiment_analysis(text):
    text_lower = text.lower()
    results = {}
    aspects = ["shipping_speed", "product_quality", "customer_service", "price_value"]
    
    # Simple rule based fallback
    keywords = {
        "shipping_speed": (["ship", "delivery", "arrive", "fast", "quick"], ["slow", "delay", "late", "weeks"]),
        "product_quality": (["quality", "work", "durable", "premium"], ["break", "cheap", "poor", "flimsy"]),
        "customer_service": (["service", "support", "agent", "help"], ["rude", "ignore", "useless", "unhelpful"]),
        "price_value": (["price", "value", "cheap", "worth", "discount"], ["expensive", "cost", "costly", "rip"])
    }
    
    for aspect in aspects:
        pos_kw, neg_kw = keywords[aspect]
        pos_hits = sum(1 for kw in pos_kw if kw in text_lower)
        neg_hits = sum(1 for kw in neg_kw if kw in text_lower)
        
        if pos_hits > neg_hits:
            results[aspect] = {"label": "positive", "score": 0.85}
        elif neg_hits > pos_hits:
            results[aspect] = {"label": "negative", "score": 0.90}
        else:
            results[aspect] = {"label": "neutral", "score": 1.00}
            
    return {"review_text": text, "aspect_sentiment": results}

def get_mock_generate_response(aspect_sentiment, customer_name):
    negatives = [k for k, v in aspect_sentiment.items() if v["label"] == "negative"]
    positives = [k for k, v in aspect_sentiment.items() if v["label"] == "positive"]
    
    incentives = []
    for neg in negatives:
        if neg == "shipping_speed": incentives.append("Free Express Shipping")
        elif neg == "product_quality": incentives.append("20% Off Coupon or Replacement")
        elif neg == "customer_service": incentives.append("$15 Store Credit + Manager Call")
        elif neg == "price_value": incentives.append("15% Off Code or Price Match")
        
    greeting = f"Dear {customer_name},\n\n"
    if negatives:
        body = (
            f"Thank you for sharing your feedback. We are truly sorry to hear that your experience "
            f"with our {' and '.join(negatives).replace('_', ' ')} did not meet your expectations. "
            f"We are committed to providing top service, and we would like to make this right. "
            f"To compensate for the issue, we've credited your account with: {', '.join(incentives)}.\n\n"
            f"Please reach out directly if there is anything else we can do."
        )
    else:
        body = (
            f"Thank you so much for your wonderful review! We are glad you enjoyed our "
            f"{' and '.join(positives).replace('_', ' ') if positives else 'store'}.\n\n"
            f"Here is a code (NEXUSVIP) to access early customer rewards on your next visit!\n\n"
        )
    email = greeting + body + "\n\nWarmly,\nCustomer Operations\nNexusRetail"
    return {"generated_email": email, "recommended_incentives": incentives if incentives else ["VIP Early Access"]}

def get_mock_optimize_price(category, base_price, cost_price):
    discount_options = [round(d, 2) for d in pd.np.arange(0.0, 0.65, 0.05)]
    results = []
    # simple elasticity mock
    for d in discount_options:
        final_p = round(base_price * (1.0 - d), 2)
        # Demand boosts as discount rate increases
        qty = max(1, int(20 * (1.0 + 3.0 * d) * max(0.1, 1.0 - final_p / 250.0)))
        revenue = round(final_p * qty, 2)
        profit = round((final_p - cost_price) * qty, 2)
        results.append({
            "discount_rate": d,
            "final_price": final_p,
            "predicted_volume": float(qty),
            "revenue": revenue,
            "profit": profit,
            "margin": round(final_p - cost_price, 2)
        })
        
    df_res = pd.DataFrame(results)
    idx_rev = df_res["revenue"].idxmax()
    idx_prof = df_res[df_res["final_price"] >= cost_price]["profit"].idxmax()
    
    return {
        "category": category,
        "base_price": base_price,
        "cost_price": cost_price,
        "max_revenue_strategy": results[idx_rev],
        "max_profit_strategy": results[idx_prof],
        "all_options": results
    }

def get_mock_personalize_discount(base_price, cost_price, customer_sentiment, churn_risk, clv):
    reasons = []
    discount = 0.0
    if churn_risk > 0.8:
        discount += 0.20
        reasons.append("High Churn Risk (>80%)")
    elif churn_risk > 0.5:
        discount += 0.10
        reasons.append("Moderate Churn Risk (>50%)")
        
    neg_price = customer_sentiment.get("price_value", {}).get("label") == "negative"
    neg_other = any(v.get("label") == "negative" for k, v in customer_sentiment.items() if k != "price_value")
    
    if neg_price:
        discount += 0.15
        reasons.append("Negative Price Sentiment")
    elif neg_other:
        discount += 0.08
        reasons.append("Operational Sentiment Issue")
        
    if clv > 1500.0:
        discount += 0.05
        reasons.append("VIP High-CLV retention bump")
        
    discount = min(discount, 0.5)
    final_p = base_price * (1.0 - discount)
    if final_p < cost_price:
        final_p = cost_price
        discount = 1.0 - (final_p / base_price)
        reasons.append("Discount capped at cost price boundary")
        
    return {
        "base_price": base_price,
        "personalized_price": round(final_p, 2),
        "discount_rate": round(discount, 2),
        "reasons": reasons if reasons else ["Standard Price Applied"],
        "margin_preserved": round(final_p - cost_price, 2)
    }

# ----------------------------------------------------
# Dashboard Layout
# ----------------------------------------------------
st.markdown("""
    <style>
    .kpi-card {
        background-color: #1e1e1e;
        border: 1px solid #2d2d2d;
        border-radius: 8px;
        padding: 20px;
        text-align: center;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.3);
    }
    .kpi-val {
        font-size: 32px;
        font-weight: bold;
        color: #6C63FF;
        margin-bottom: 5px;
    }
    .kpi-lbl {
        font-size: 14px;
        color: #888;
    }
    </style>
""", unsafe_allow_html=True)

# Main Title Header
st.markdown("# 🚀 NexusRetail Dashboard")
st.markdown("### Multimodal Customer Intelligence & Dynamic Revenue Engine")
st.markdown("---")

# Check backend status
backend_live = False
try:
    health_resp = requests.get("http://127.0.0.1:8000/", timeout=0.5)
    if health_resp.status_code == 200:
        backend_live = True
except:
    pass

# Status indicator
st.sidebar.markdown("### Service Integration Status")
if backend_live:
    st.sidebar.success("🟢 FastAPI Backend Live")
else:
    st.sidebar.warning("🟡 Backend Offline (Running in Standalone Simulator)")
    
# Sidebar Tabs
menu = ["📊 Revenue Analytics", "🧠 AI Sentiment Hub", "💸 ML Pricing Playground"]
choice = st.sidebar.radio("Navigation Menu", menu)

if choice == "📊 Revenue Analytics":
    st.subheader("Executive Dashboard & Cohorts")
    
    # Load data from API or fallbacks
    summary = api_request("GET", "analytics/summary") or get_mock_summary()
    funnel_data = api_request("GET", "analytics/funnel")
    if funnel_data:
        funnel_data = funnel_data["overall_funnel"]
    else:
        funnel_data = get_mock_funnel()
        
    cohorts_data = api_request("GET", "analytics/cohorts") or get_mock_cohorts()
    
    # KPI Grid
    kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
    
    with kpi_col1:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-val">${summary['total_revenue']:,.2f}</div>
                <div class="kpi-lbl">Total Simulated Annual Revenue</div>
            </div>
        """, unsafe_allow_html=True)
        
    with kpi_col2:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-val">{summary['total_orders']:,}</div>
                <div class="kpi-lbl">Completed Transactions</div>
            </div>
        """, unsafe_allow_html=True)
        
    with kpi_col3:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-val">${summary['avg_order_value']:.2f}</div>
                <div class="kpi-lbl">Average Ticket Size (AOV)</div>
            </div>
        """, unsafe_allow_html=True)
        
    with kpi_col4:
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-val">{summary['total_reviews']}</div>
                <div class="kpi-lbl">Ingested Support Logs & Reviews</div>
            </div>
        """, unsafe_allow_html=True)
        
    st.markdown(" ")
    
    # Visual splits
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.markdown("#### Funnel Price Elasticity Playground")
        price_slider = st.slider("Simulated Category Price Level", 0.70, 1.40, 1.00, 0.05, 
                                 help="Slide price upwards to simulate user drop-offs due to higher pricing, or downwards to simulate cheaper options.")
        fig_funnel = plot_funnel(funnel_data, price_adjustment=price_slider)
        st.plotly_chart(fig_funnel, use_container_width=True)
        
    with col_right:
        st.markdown("#### Customer Retention Cohorts")
        fig_cohort = plot_cohort_heatmap(cohorts_data)
        st.plotly_chart(fig_cohort, use_container_width=True)
        
    # Sentiment breakdown
    st.markdown("---")
    st.markdown("#### operational Aspect Friction Breakdown")
    fig_sent = plot_sentiment_breakdown(summary["negative_counts"])
    st.plotly_chart(fig_sent, use_container_width=True)

elif choice == "🧠 AI Sentiment Hub":
    st.subheader("Aspect-Based Sentiment Extraction & GenAI Retention Responder")
    
    left_col, right_col = st.columns([1, 1])
    
    with left_col:
        st.markdown("#### Input Customer Review or Support Ticket")
        review_input = st.text_area(
            "Customer Review Text:",
            "The product quality is absolutely premium and highly durable. However, shipping took almost three weeks to arrive, and customer service completely ignored my three emails about it.",
            height=150
        )
        
        customer_name = st.text_input("Customer Name (Optional)", "Jane Doe")
        
        analyze_btn = st.button("Run Aspect Extraction & Generate Recovery", type="primary")
        
        # Display simulated historic reviews list below
        st.markdown("#### Pre-Loaded Operational Reviews (For testing)")
        sample_reviews = [
            "Extremely overpriced items. Not worth the money at all. Customer service was rude when asking for returns.",
            "Delivery was incredibly fast, arrived two days early! High grade materials, will buy again.",
            "The support agent resolved my shipping issue immediately. Highly recommend their care team.",
            "Quality is poor. Broke after two days of use. Delivery was delayed too."
        ]
        for sr in sample_reviews:
            if st.button(sr[:80] + "...", key=sr):
                st.session_state["review_input"] = sr
                st.experimental_rerun()
                
    # Handle state rerun updates
    if "review_input" in st.session_state:
        review_input = st.session_state.pop("review_input")
        
    with right_col:
        if analyze_btn or "last_analysis" in st.session_state:
            # Execute analysis
            if analyze_btn:
                if backend_live:
                    analysis = api_request("POST", "ai/analyze-sentiment", {"review_text": review_input})
                    if analysis:
                        resp = api_request("POST", "ai/generate-response", {
                            "aspect_sentiment": analysis["aspect_sentiment"],
                            "customer_name": customer_name
                        })
                    else:
                        resp = None
                else:
                    analysis = get_mock_sentiment_analysis(review_input)
                    resp = get_mock_generate_response(analysis["aspect_sentiment"], customer_name)
                    
                st.session_state["last_analysis"] = analysis
                st.session_state["last_resp"] = resp
            else:
                analysis = st.session_state["last_analysis"]
                resp = st.session_state["last_resp"]
                
            if analysis and resp:
                st.markdown("#### Labeled Sentiment per Aspect")
                
                # Render aspects beautifully
                aspect_cols = st.columns(4)
                for i, (aspect, details) in enumerate(analysis["aspect_sentiment"].items()):
                    lbl = details["label"]
                    score = details["score"]
                    color = "red" if lbl == "negative" else ("green" if lbl == "positive" else "grey")
                    aspect_title = aspect.replace("_", " ").title()
                    
                    with aspect_cols[i]:
                        st.markdown(f"**{aspect_title}**")
                        st.markdown(f"<span style='color:{color};font-weight:bold;'>{lbl.upper()}</span> ({score:.0%})", unsafe_allow_html=True)
                
                st.markdown("#### Recommended Incentives")
                st.write(", ".join(resp["recommended_incentives"]))
                
                st.markdown("#### Auto-Generated Retention Response")
                st.text_area("Generated Email draft:", resp["generated_email"], height=280)
                
                if st.button("Approve & Send Incentive Email"):
                    st.success("✉️ Response approved and dispatched to customer outreach queue.")
            else:
                st.error("Model analysis failed. Please verify API server.")

elif choice == "💸 ML Pricing Playground":
    st.subheader("Price Elasticity & Personalized Retention Discounts")
    
    st.markdown("#### Pillar A: Category Price Optimization Engine")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        category = st.selectbox("Product Category", ["Electronics", "Apparel", "Home & Kitchen", "Beauty", "Sports"])
        base_price = st.number_input("Standard Retail Price ($)", 50.0, 2000.0, 150.0, 5.0)
    with col2:
        cost_price = st.number_input("Product Unit Cost ($)", 20.0, 1000.0, 60.0, 5.0)
    with col3:
        day_of_week = st.selectbox("Day of Week Focus", [("Weekday (Tuesday)", 1), ("Weekend (Saturday)", 5)])
        
    optimize_btn = st.button("Run Price Elasticity simulation", type="primary")
    
    if optimize_btn or "last_pricing" in st.session_state:
        if optimize_btn:
            if backend_live:
                opt_res = api_request("POST", "ml/optimize-price", {
                    "category": category,
                    "base_price": base_price,
                    "cost_price": cost_price,
                    "day_of_week": day_of_week[1]
                })
            else:
                opt_res = get_mock_optimize_price(category, base_price, cost_price)
            st.session_state["last_pricing"] = opt_res
        else:
            opt_res = st.session_state["last_pricing"]
            
        if opt_res:
            p_col1, p_col2 = st.columns([2, 3])
            with p_col1:
                st.markdown("##### Optimization Recommendations")
                
                max_rev = opt_res["max_revenue_strategy"]
                max_prof = opt_res["max_profit_strategy"]
                
                st.markdown(f"""
                <div style='background-color:#1e1e1e;border-left:5px solid #6C63FF;padding:15px;margin-bottom:15px;'>
                    <strong style='color:#6C63FF;font-size:16px;'>Strategy A: Maximize Revenue</strong><br/>
                    Discount Rate: <strong>{max_rev['discount_rate']:.0%}</strong><br/>
                    Optimized Price: <strong>${max_rev['final_price']:.2f}</strong><br/>
                    Predicted daily units: <strong>{max_rev['predicted_volume']:.1f}</strong><br/>
                    Estimated Revenue: <strong>${max_rev['revenue']:.2f}/day</strong>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown(f"""
                <div style='background-color:#1e1e1e;border-left:5px solid #2E7D32;padding:15px;margin-bottom:15px;'>
                    <strong style='color:#2E7D32;font-size:16px;'>Strategy B: Maximize Net Margin (Profit)</strong><br/>
                    Discount Rate: <strong>{max_prof['discount_rate']:.0%}</strong><br/>
                    Optimized Price: <strong>${max_prof['final_price']:.2f}</strong><br/>
                    Predicted daily units: <strong>{max_prof['predicted_volume']:.1f}</strong><br/>
                    Estimated Net Profit: <strong>${max_prof['profit']:.2f}/day</strong> (Margin: ${max_prof['final_price']-cost_price:.2f}/unit)
                </div>
                """, unsafe_allow_html=True)
                
            with p_col2:
                fig_el = plot_elasticity_curve(
                    opt_res["all_options"], 
                    max_rev["final_price"], 
                    max_prof["final_price"]
                )
                st.plotly_chart(fig_el, use_container_width=True)
                
        else:
            st.error("Failed to run price optimization service.")
            
    st.markdown("---")
    st.markdown("#### Pillar B: Personalized Retention Incentives Router")
    st.markdown("Evaluate price discounts dynamically to retain at-risk users based on their ML CLV scores & NLP reviews.")
    
    col_a, col_b = st.columns(2)
    with col_a:
        inp_base = st.number_input("Retail Retail Price ($)", 10.0, 1000.0, 100.0, 10.0, key="pb_base")
        inp_cost = st.number_input("Unit Cost ($)", 5.0, 500.0, 45.0, 5.0, key="pb_cost")
        inp_churn = st.slider("ML Churn Risk Probability (%)", 0, 100, 75) / 100.0
        inp_clv = st.number_input("ML Predicted 90-day CLV ($)", 100.0, 5000.0, 1200.0)
        
    with col_b:
        st.markdown("**Recent Review Complaints (Extracting aspects)**")
        check_shipping = st.checkbox("Shipping Delay Complaint", value=True)
        check_quality = st.checkbox("Product Damage/Quality Complaint", value=False)
        check_service = st.checkbox("Bad Customer Support Complaint", value=True)
        check_price = st.checkbox("Overpriced Complaint", value=False)
        
        calc_discount = st.button("Calculate Personalized Discount Threshold", type="primary")
        
    if calc_discount:
        # Build aspect sentiment payload
        sent = {
            "shipping_speed": {"label": "negative" if check_shipping else "neutral", "score": 0.90},
            "product_quality": {"label": "negative" if check_quality else "neutral", "score": 0.90},
            "customer_service": {"label": "negative" if check_service else "neutral", "score": 0.90},
            "price_value": {"label": "negative" if check_price else "neutral", "score": 0.90}
        }
        
        if backend_live:
            pers = api_request("POST", "ml/personalize-discount", {
                "base_price": inp_base,
                "cost_price": inp_cost,
                "customer_sentiment": sent,
                "churn_risk": inp_churn,
                "clv": inp_clv
            })
        else:
            pers = get_mock_personalize_discount(inp_base, inp_cost, sent, inp_churn, inp_clv)
            
        if pers:
            st.markdown("##### Personalized Price Calculation Result")
            res_col1, res_col2, res_col3 = st.columns(3)
            with res_col1:
                st.metric("Suggested Price", f"${pers['personalized_price']:.2f}", f"-{pers['discount_rate']:.0%}")
            with res_col2:
                st.metric("Offered Discount Rate", f"{pers['discount_rate']:.0%}")
            with res_col3:
                st.metric("Net Margin Preserved", f"${pers['margin_preserved']:.2f}")
                
            st.markdown("##### Optimization Audit Trail (Rationales):")
            for r in pers["reasons"]:
                st.markdown(f"- ℹ️ {r}")
        else:
            st.error("Failed to calculate personalized pricing.")
