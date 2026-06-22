import os
import pandas as pd
import numpy as np
from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/analytics", tags=["Analytics Layer"])

DATA_DIR = "data/raw"

def get_db_path(filename):
    return os.path.join(DATA_DIR, filename)

@router.get("/funnel")
async def get_funnel_stats():
    sessions_file = get_db_path("sessions.csv")
    if not os.path.exists(sessions_file):
        raise HTTPException(status_code=404, detail="Sessions dataset not found.")
        
    try:
        df_sess = pd.read_csv(sessions_file)
        
        # Calculate overall funnel counts
        funnel_cols = [
            "visited_home", 
            "visited_search", 
            "visited_detail", 
            "added_to_cart", 
            "started_checkout", 
            "completed_purchase"
        ]
        
        overall = {col: int(df_sess[col].sum()) for col in funnel_cols}
        
        # Calculate by device
        by_device = {}
        for device, group in df_sess.groupby("device"):
            by_device[device] = {col: int(group[col].sum()) for col in funnel_cols}
            
        # Conversion rates
        total_sessions = len(df_sess)
        
        return {
            "total_sessions": total_sessions,
            "overall_funnel": overall,
            "by_device": by_device
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing funnel stats: {str(e)}")

@router.get("/cohorts")
async def get_cohort_retention():
    cust_file = get_db_path("customers.csv")
    tx_file = get_db_path("transactions.csv")
    
    if not (os.path.exists(cust_file) and os.path.exists(tx_file)):
        raise HTTPException(status_code=404, detail="Customers or Transactions dataset not found.")
        
    try:
        df_cust = pd.read_csv(cust_file)
        df_tx = pd.read_csv(tx_file)
        
        # Convert date columns
        df_cust["signup_date"] = pd.to_datetime(df_cust["signup_date"])
        df_tx["date"] = pd.to_datetime(df_tx["date"])
        
        # Cohort signup month
        df_cust["cohort_month"] = df_cust["signup_date"].dt.to_period("M")
        
        # Merge customers with transactions
        df_merged = pd.merge(df_tx, df_cust, on="customer_id", how="inner")
        
        # Transaction month
        df_merged["tx_month"] = df_merged["date"].dt.to_period("M")
        
        # Calculate month difference
        df_merged["cohort_index"] = (df_merged["tx_month"] - df_merged["cohort_month"]).apply(lambda x: x.n if pd.notnull(x) else np.nan)
        
        # Filter negative index (just in case)
        df_merged = df_merged[df_merged["cohort_index"] >= 0]
        
        # Group by cohort and index, count unique customers
        cohort_data = df_merged.groupby(["cohort_month", "cohort_index"])["customer_id"].nunique().reset_index()
        
        # Pivot table
        cohort_pivot = cohort_data.pivot(index="cohort_month", columns="cohort_index", values="customer_id")
        
        # Get cohort sizes
        cohort_sizes = df_cust.groupby("cohort_month")["customer_id"].nunique()
        
        # Divide by cohort size to get percentage retention
        retention = cohort_pivot.divide(cohort_sizes, axis=0)
        
        # Reset index for JSON response
        retention_matrix = retention.round(4).fillna(0.0).reset_index()
        retention_matrix["cohort_month"] = retention_matrix["cohort_month"].astype(str)
        
        # Cohort sizes conversion
        sizes_dict = {str(k): int(v) for k, v in cohort_sizes.items()}
        
        return {
            "cohort_sizes": sizes_dict,
            "retention_matrix": retention_matrix.to_dict(orient="records")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error computing cohort analysis: {str(e)}")

@router.get("/summary")
async def get_business_summary():
    tx_file = get_db_path("transactions.csv")
    reviews_file = get_db_path("reviews.csv")
    
    if not (os.path.exists(tx_file) and os.path.exists(reviews_file)):
        raise HTTPException(status_code=404, detail="Transactions or Reviews dataset not found.")
        
    try:
        df_tx = pd.read_csv(tx_file)
        df_rev = pd.read_csv(reviews_file)
        
        total_revenue = float(df_tx["total_revenue"].sum())
        total_orders = int(df_tx["transaction_id"].nunique())
        avg_order_value = float(df_tx.groupby("transaction_id")["total_revenue"].sum().mean())
        
        # Sentiment summary
        total_reviews = len(df_rev)
        
        shipping_neg = int((df_rev["shipping_speed_label"] == -1).sum())
        quality_neg = int((df_rev["product_quality_label"] == -1).sum())
        service_neg = int((df_rev["customer_service_label"] == -1).sum())
        price_neg = int((df_rev["price_value_label"] == -1).sum())
        
        return {
            "total_revenue": round(total_revenue, 2),
            "total_orders": total_orders,
            "avg_order_value": round(avg_order_value, 2),
            "total_reviews": total_reviews,
            "negative_counts": {
                "shipping_speed": shipping_neg,
                "product_quality": quality_neg,
                "customer_service": service_neg,
                "price_value": price_neg
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error calculating business summary: {str(e)}")
