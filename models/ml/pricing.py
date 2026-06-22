import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime

class DynamicPricingEngine:
    def __init__(self, model_dir="models/saved_models"):
        self.model_dir = model_dir
        self.elasticity_model = None
        self.clv_model = None
        
        self._load_models()
        
    def _load_models(self):
        elasticity_path = os.path.join(self.model_dir, "volume_elasticity_pipeline.joblib")
        if os.path.exists(elasticity_path):
            try:
                self.elasticity_payload = joblib.load(elasticity_path)
                self.elasticity_model = self.elasticity_payload["model"]
                self.le_category = self.elasticity_payload["le_category"]
                print("Elasticity pricing model loaded successfully.")
            except Exception as e:
                print(f"Error loading elasticity model: {e}")
                
        clv_path = os.path.join(self.model_dir, "clv_pipeline.joblib")
        if os.path.exists(clv_path):
            try:
                self.clv_payload = joblib.load(clv_path)
                self.clv_model = self.clv_payload["model"]
                self.le_region = self.clv_payload["le_region"]
                self.le_segment = self.clv_payload["le_segment"]
                print("CLV model loaded successfully.")
            except Exception as e:
                print(f"Error loading CLV model: {e}")
                
    def predict_volume(self, category, final_price, discount_rate, day_of_week=None, month=None):
        if self.elasticity_model is None:
            # Fallback simple rule-based demand model (elasticity)
            # Higher price -> lower demand. Higher discount -> higher demand.
            # Base daily demand is ~20 units.
            base_demands = {"Electronics": 15, "Apparel": 25, "Home & Kitchen": 18, "Beauty": 22, "Sports": 12}
            base = base_demands.get(category, 15)
            # Elasticity formula: demand drops as final price increases, but increases with discount
            # Let's say elasticity coefficient is -1.5 for price and +2.0 for discount rate
            discount_boost = 1.0 + (3.0 * discount_rate)
            price_factor = max(0.1, 1.0 - (final_price / 300.0)) # relative price factor
            predicted = int(base * discount_boost * price_factor)
            return max(1, predicted)
            
        # Get time values if not provided
        if day_of_week is None or month is None:
            today = datetime.now()
            day_of_week = today.weekday() if day_of_week is None else day_of_week
            month = today.month if month is None else month
            
        try:
            # Encode category
            if category in self.le_category.classes_:
                cat_encoded = self.le_category.transform([category])[0]
            else:
                cat_encoded = 0 # Default fallback class
                
            features = pd.DataFrame([{
                "category_encoded": cat_encoded,
                "avg_final_price": float(final_price),
                "avg_discount_rate": float(discount_rate),
                "day_of_week": int(day_of_week),
                "month": int(month)
            }])
            
            # Predict
            pred = self.elasticity_model.predict(features[self.elasticity_payload["feature_cols"]])[0]
            return max(1.0, float(pred))
        except Exception as e:
            print(f"Volume prediction failed: {e}. Using simple fallback.")
            return 10.0

    def optimize_price(self, category, base_price, cost_price, day_of_week=None, month=None):
        # Range of discount rates to evaluate: 0% to 60% with 5% increments
        discount_options = np.arange(0.0, 0.65, 0.05)
        
        results = []
        for disc in discount_options:
            final_p = round(base_price * (1.0 - disc), 2)
            # Prevent pricing below cost_price in normal circumstances, but still calculate it for completeness
            qty = self.predict_volume(category, final_p, disc, day_of_week, month)
            
            revenue = round(final_p * qty, 2)
            margin = round(final_p - cost_price, 2)
            profit = round(margin * qty, 2)
            
            results.append({
                "discount_rate": round(float(disc), 2),
                "final_price": final_p,
                "predicted_volume": round(float(qty), 1),
                "revenue": revenue,
                "profit": profit,
                "margin": margin
            })
            
        df_res = pd.DataFrame(results)
        
        # 1. Max Revenue Strategy
        idx_rev = df_res["revenue"].idxmax()
        best_rev = results[idx_rev]
        
        # 2. Max Profit Strategy (filtered to ensure final price >= cost_price)
        profitable_res = df_res[df_res["final_price"] >= cost_price]
        if not profitable_res.empty:
            idx_prof = profitable_res["profit"].idxmax()
            best_prof = results[idx_prof]
        else:
            # If cost price is extremely high, select the one with minimum loss
            idx_prof = df_res["profit"].idxmax()
            best_prof = results[idx_prof]
            
        return {
            "all_options": results,
            "max_revenue_strategy": {
                "discount_rate": best_rev["discount_rate"],
                "final_price": best_rev["final_price"],
                "predicted_volume": best_rev["predicted_volume"],
                "revenue": best_rev["revenue"],
                "profit": best_rev["profit"]
            },
            "max_profit_strategy": {
                "discount_rate": best_prof["discount_rate"],
                "final_price": best_prof["final_price"],
                "predicted_volume": best_prof["predicted_volume"],
                "revenue": best_prof["revenue"],
                "profit": best_prof["profit"]
            }
        }

    def predict_customer_clv(self, customer_profile):
        """
        Predicts 90-day CLV for a customer.
        customer_profile dict must contain:
        'age', 'region', 'segment', 'recency', 'frequency', 'monetary',
        'avg_quantity', 'avg_discount', 'total_sessions', 'avg_duration',
        'cart_addition_rate', 'conversion_rate'
        """
        if self.clv_model is None:
            # Simple heuristic CLV model if model not loaded
            # High-Value segment: base 1500, Frequent: 800, Occasional: 200, Bargain: 300
            seg = customer_profile.get("segment", "Occasional")
            monetary = customer_profile.get("monetary", 100.0)
            base_clv = 1500.0 if seg == "High-Value" else (800.0 if seg == "Frequent Shopper" else (300.0 if seg == "Bargain Hunter" else 200.0))
            return round(base_clv + (0.2 * monetary), 2)
            
        try:
            # Encode categories using loaded label encoders
            region = customer_profile.get("region", "South")
            if region in self.le_region.classes_:
                reg_enc = self.le_region.transform([region])[0]
            else:
                reg_enc = 0
                
            segment = customer_profile.get("segment", "Occasional")
            if segment in self.le_segment.classes_:
                seg_enc = self.le_segment.transform([segment])[0]
            else:
                seg_enc = 0
                
            feat_dict = {
                "age": customer_profile.get("age", 35),
                "region_encoded": reg_enc,
                "segment_encoded": seg_enc,
                "recency": customer_profile.get("recency", 30),
                "frequency": customer_profile.get("frequency", 5),
                "monetary": customer_profile.get("monetary", 200.0),
                "avg_quantity": customer_profile.get("avg_quantity", 1.5),
                "avg_discount": customer_profile.get("avg_discount", 0.1),
                "total_sessions": customer_profile.get("total_sessions", 10),
                "avg_duration": customer_profile.get("avg_duration", 8.0),
                "cart_addition_rate": customer_profile.get("cart_addition_rate", 0.3),
                "conversion_rate": customer_profile.get("conversion_rate", 0.1)
            }
            
            features = pd.DataFrame([feat_dict])
            pred_clv = self.clv_model.predict(features[self.clv_payload["feature_cols"]])[0]
            return max(0.0, round(float(pred_clv), 2))
        except Exception as e:
            print(f"CLV prediction failed: {e}. Returning simple estimate.")
            return round(customer_profile.get("monetary", 100.0) * 1.2, 2)

    def personalize_discount(self, base_price, cost_price, customer_sentiment, churn_risk=0.5, clv=1000.0):
        """
        Dynamically adjusts pricing discount thresholds to retain customers who are at-risk
        or have expressed negative sentiment, without eroding unit margins below cost.
        """
        # Determine maximum acceptable discount to protect margin
        max_discount_rate = 0.50
        min_acceptable_price = max(cost_price, base_price * (1.0 - max_discount_rate))
        
        # Rationale logs
        reasons = []
        discount_rate = 0.0
        
        # 1. Base discount based on churn risk
        if churn_risk > 0.8:
            discount_rate += 0.20
            reasons.append("High Churn Risk (>80%)")
        elif churn_risk > 0.5:
            discount_rate += 0.10
            reasons.append("Moderate Churn Risk (>50%)")
            
        # 2. Add sentiment-based adjustments
        # check if sentiment includes negative aspects
        # customer_sentiment is expected to be aspect-level sentiment dict
        negative_price = customer_sentiment.get("price_value", {}).get("label") == "negative"
        negative_other = any(
            data.get("label") == "negative" 
            for aspect, data in customer_sentiment.items() 
            if aspect != "price_value"
        )
        
        if negative_price:
            discount_rate += 0.15
            reasons.append("Negative Price-Value Sentiment")
        elif negative_other:
            discount_rate += 0.08
            reasons.append("Negative Sentiment on Operations/Quality")
            
        # 3. Add high CLV boost (willing to invest more to retain)
        if clv > 1500.0 and (churn_risk > 0.4 or negative_other or negative_price):
            discount_rate += 0.05
            reasons.append("High Value Customer Retention Boost")
            
        # Bound discount rate
        discount_rate = min(discount_rate, max_discount_rate)
        
        # Calculate final price
        personalized_price = base_price * (1.0 - discount_rate)
        
        # Enforce minimum floor price
        if personalized_price < min_acceptable_price:
            personalized_price = min_acceptable_price
            discount_rate = 1.0 - (personalized_price / base_price)
            reasons.append("Discount capped to preserve product unit cost margin")
            
        if discount_rate == 0.0:
            reasons.append("Standard pricing applied")
            
        return {
            "base_price": base_price,
            "personalized_price": round(personalized_price, 2),
            "discount_rate": round(discount_rate, 2),
            "reasons": reasons,
            "margin_preserved": round(personalized_price - cost_price, 2)
        }
