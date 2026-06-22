import os
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_datasets(output_dir="data/raw", num_customers=500, num_reviews=1000):
    os.makedirs(output_dir, exist_ok=True)
    random.seed(42)
    np.random.seed(42)
    
    print(f"Generating synthetic datasets in '{output_dir}'...")

    # ----------------------------------------------------
    # 1. Customer Profiles
    # ----------------------------------------------------
    regions = ["Northeast", "Midwest", "South", "West", "International"]
    segments = ["High-Value", "Bargain Hunter", "Frequent Shopper", "Occasional"]
    
    customers = []
    start_date = datetime(2025, 1, 1)
    
    for i in range(num_customers):
        cust_id = f"CUST_{i:04d}"
        age = int(np.clip(np.random.normal(38, 12), 18, 80))
        region = random.choice(regions)
        segment = np.random.choice(segments, p=[0.15, 0.30, 0.35, 0.20])
        # Random signup date in the first half of 2025
        signup_days = random.randint(0, 180)
        signup_date = start_date + timedelta(days=signup_days)
        
        customers.append({
            "customer_id": cust_id,
            "age": age,
            "region": region,
            "segment": segment,
            "signup_date": signup_date.strftime("%Y-%m-%d")
        })
        
    df_customers = pd.DataFrame(customers)
    df_customers.to_csv(os.path.join(output_dir, "customers.csv"), index=False)
    print(f"- Saved {num_customers} customer profiles.")

    # ----------------------------------------------------
    # 2. Transaction History
    # ----------------------------------------------------
    categories = ["Electronics", "Apparel", "Home & Kitchen", "Beauty", "Sports"]
    category_prices = {
        "Electronics": (50.0, 500.0),
        "Apparel": (15.0, 120.0),
        "Home & Kitchen": (20.0, 250.0),
        "Beauty": (10.0, 90.0),
        "Sports": (25.0, 300.0)
    }
    
    transactions = []
    transaction_id_counter = 1
    
    # 365 days of transactions starting from mid 2025 to mid 2026
    start_tx_date = datetime(2025, 6, 22)
    
    for cust in customers:
        cust_id = cust["customer_id"]
        segment = cust["segment"]
        
        # Segment behavioral parameters
        if segment == "High-Value":
            num_tx = np.random.randint(15, 35)
            price_sensitivity = 0.2
            base_qty_lambda = 2.0
        elif segment == "Frequent Shopper":
            num_tx = np.random.randint(20, 45)
            price_sensitivity = 0.5
            base_qty_lambda = 1.5
        elif segment == "Bargain Hunter":
            num_tx = np.random.randint(8, 25)
            price_sensitivity = 1.8
            base_qty_lambda = 1.2
        else: # Occasional
            num_tx = np.random.randint(2, 10)
            price_sensitivity = 1.0
            base_qty_lambda = 1.0
            
        for _ in range(num_tx):
            # Generate random date
            tx_days = random.randint(0, 365)
            tx_date = start_tx_date + timedelta(days=tx_days)
            
            category = random.choice(categories)
            min_p, max_p = category_prices[category]
            base_price = round(random.uniform(min_p, max_p), 2)
            
            # Bargain hunters buy more if discount is high
            discount_rate = 0.0
            if random.random() < (0.8 if segment == "Bargain Hunter" else 0.3):
                discount_rate = round(random.choice([0.1, 0.15, 0.2, 0.3, 0.4, 0.5]), 2)
                
            # Elasticity formula: higher discount increases purchases
            qty_multiplier = 1.0 + (price_sensitivity * discount_rate * 5.0)
            # Add seasonality factor (Nov/Dec holiday spikes)
            seasonality = 1.3 if tx_date.month in [11, 12] else 1.0
            # Weekend sales boost
            day_boost = 1.15 if tx_date.weekday() >= 5 else 1.0
            
            qty = int(np.random.poisson(base_qty_lambda * qty_multiplier * seasonality * day_boost))
            qty = max(1, qty)
            
            final_price = round(base_price * (1 - discount_rate), 2)
            total_revenue = round(final_price * qty, 2)
            
            transactions.append({
                "transaction_id": f"TX_{transaction_id_counter:06d}",
                "customer_id": cust_id,
                "date": tx_date.strftime("%Y-%m-%d"),
                "category": category,
                "base_price": base_price,
                "discount_rate": discount_rate,
                "final_price": final_price,
                "quantity": qty,
                "total_revenue": total_revenue
            })
            transaction_id_counter += 1
            
    df_transactions = pd.DataFrame(transactions)
    df_transactions.to_csv(os.path.join(output_dir, "transactions.csv"), index=False)
    print(f"- Saved {len(transactions)} transaction records.")

    # ----------------------------------------------------
    # 3. User Browsing Activity (Web Funnel Session Logs)
    # ----------------------------------------------------
    sessions = []
    session_id_counter = 1
    
    # Generate sessions corresponding to customer activity
    devices = ["Mobile", "Desktop", "Tablet"]
    
    for cust in customers:
        cust_id = cust["customer_id"]
        segment = cust["segment"]
        
        # Decide conversion rates based on segments
        # Step conversion rates:
        # Home -> Search -> Detail -> Cart -> Checkout -> Purchase
        if segment == "High-Value":
            p_search = 0.90
            p_detail = 0.85
            p_cart = 0.60
            p_checkout = 0.80
            p_purchase = 0.85
        elif segment == "Bargain Hunter":
            p_search = 0.85
            p_detail = 0.70
            p_cart = 0.40 # Needs a discount to add to cart
            p_checkout = 0.50
            p_purchase = 0.45
        elif segment == "Frequent Shopper":
            p_search = 0.85
            p_detail = 0.80
            p_cart = 0.50
            p_checkout = 0.70
            p_purchase = 0.75
        else: # Occasional
            p_search = 0.70
            p_detail = 0.55
            p_cart = 0.30
            p_checkout = 0.50
            p_purchase = 0.40
            
        num_sessions = np.random.randint(5, 30)
        for _ in range(num_sessions):
            sess_days = random.randint(0, 365)
            sess_date = start_tx_date + timedelta(days=sess_days)
            device = random.choice(devices)
            
            # Price elastic conversions (simulate discount influence)
            has_discount = random.random() < 0.35
            discount_boost = 1.35 if has_discount else 1.0
            
            v_home = 1
            v_search = 1 if random.random() < p_search else 0
            v_detail = 1 if (v_search and random.random() < p_detail) else 0
            
            # Cart addition is boosted by discount
            effective_p_cart = min(0.95, p_cart * discount_boost)
            a_cart = 1 if (v_detail and random.random() < effective_p_cart) else 0
            
            s_checkout = 1 if (a_cart and random.random() < p_checkout) else 0
            
            effective_p_purchase = min(0.95, p_purchase * discount_boost)
            c_purchase = 1 if (s_checkout and random.random() < effective_p_purchase) else 0
            
            # Session duration in minutes
            duration = round(float(np.random.exponential(5.0 if not c_purchase else 15.0)), 1)
            duration = max(0.5, duration)
            
            sessions.append({
                "session_id": f"SESS_{session_id_counter:06d}",
                "customer_id": cust_id,
                "date": sess_date.strftime("%Y-%m-%d"),
                "device": device,
                "duration_minutes": duration,
                "visited_home": v_home,
                "visited_search": v_search,
                "visited_detail": v_detail,
                "added_to_cart": a_cart,
                "started_checkout": s_checkout,
                "completed_purchase": c_purchase,
                "has_discount_viewed": 1 if has_discount else 0
            })
            session_id_counter += 1
            
    df_sessions = pd.DataFrame(sessions)
    df_sessions.to_csv(os.path.join(output_dir, "sessions.csv"), index=False)
    print(f"- Saved {len(sessions)} session funnel logs.")

    # ----------------------------------------------------
    # 4. Aspect-Based Reviews & Support Logs
    # ----------------------------------------------------
    # Phrases per aspect & sentiment
    templates = {
        "shipping_speed": {
            "positive": [
                "shipping was incredibly fast", "arrived two days early", "fast delivery",
                "delivered quickly", "super fast shipping", "arrived in perfect time"
            ],
            "negative": [
                "shipping took forever", "delayed package", "slow delivery",
                "arrived late", "took two weeks to deliver", "delivery was delayed"
            ]
        },
        "product_quality": {
            "positive": [
                "excellent quality", "works perfectly", "very durable", "high-grade materials",
                "feels premium", "best item I have owned", "exceeded my expectations"
            ],
            "negative": [
                "cheap material", "broke after two days", "poor quality", "defective item",
                "felt cheap", "stopped working", "flimsy build"
            ]
        },
        "customer_service": {
            "positive": [
                "customer support was helpful", "support agent resolved my issue", "friendly staff",
                "excellent customer service", "responsive support team", "care team was amazing"
            ],
            "negative": [
                "terrible customer support", "agent was rude", "no response from service",
                "unhelpful staff", "could not get in touch with support", "support was useless"
            ]
        },
        "price_value": {
            "positive": [
                "great price", "excellent value for money", "cheap and affordable",
                "worth every penny", "got a good discount", "great bargain"
            ],
            "negative": [
                "overpriced", "expensive", "not worth the money", "waste of money",
                "too costly for the quality", "rip off"
            ]
        }
    }
    
    general_filler = [
        "I bought this last week.", "Overall it was okay.", "Here is my honest review.",
        "Just wanted to share my experience.", "Will update in a few weeks.", "Decent purchase."
    ]
    
    aspects_list = ["shipping_speed", "product_quality", "customer_service", "price_value"]
    reviews = []
    
    for r in range(num_reviews):
        review_id = f"REV_{r:04d}"
        cust_id = f"CUST_{random.randint(0, num_customers-1):04d}"
        
        # Pick 1 to 3 aspects to write about
        num_aspects = random.randint(1, 3)
        chosen_aspects = random.sample(aspects_list, num_aspects)
        
        sentence_parts = []
        labels = {asp: 0 for asp in aspects_list} # 1 = positive, -1 = negative, 0 = neutral/unmentioned
        
        for asp in chosen_aspects:
            # Select sentiment for this aspect
            sent = random.choice(["positive", "negative"])
            labels[asp] = 1 if sent == "positive" else -1
            phrase = random.choice(templates[asp][sent])
            sentence_parts.append(phrase)
            
        # Maybe add a general filler sentence
        if random.random() < 0.5:
            sentence_parts.append(random.choice(general_filler))
            
        # Connect sentences
        random.shuffle(sentence_parts)
        text = ". ".join(sentence_parts).capitalize() + "."
        # Clean double dots
        text = text.replace("..", ".").replace(" .", "")
        
        # Format labels as multi-label target
        reviews.append({
            "review_id": review_id,
            "customer_id": cust_id,
            "review_text": text,
            "shipping_speed_label": labels["shipping_speed"],
            "product_quality_label": labels["product_quality"],
            "customer_service_label": labels["customer_service"],
            "price_value_label": labels["price_value"]
        })
        
    df_reviews = pd.DataFrame(reviews)
    df_reviews.to_csv(os.path.join(output_dir, "reviews.csv"), index=False)
    print(f"- Saved {num_reviews} customer reviews with multi-label aspect sentiment annotations.")
    print("Dataset generation completed successfully!")

if __name__ == "__main__":
    generate_datasets()
