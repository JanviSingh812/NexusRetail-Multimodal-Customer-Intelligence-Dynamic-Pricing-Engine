import os
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

def train_clv_model(df_cust, df_tx, df_sess, model_dir):
    print("\n--- Training CLV Prediction Model ---")
    
    # 1. Split transaction history into features and target windows
    # Transaction dates are between 2025-06-22 and 2026-06-22
    df_tx = df_tx.copy()
    df_tx["date"] = pd.to_datetime(df_tx["date"])
    
    max_date = df_tx["date"].max()
    split_date = max_date - pd.Timedelta(days=90)
    
    print(f"Features observation window: {df_tx['date'].min().strftime('%Y-%m-%d')} to {split_date.strftime('%Y-%m-%d')}")
    print(f"Target prediction window (next 90 days): {(split_date + pd.Timedelta(days=1)).strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}")
    
    df_tx_features = df_tx[df_tx["date"] <= split_date]
    df_tx_target = df_tx[df_tx["date"] > split_date]
    
    # Calculate RFM Features
    rfm = df_tx_features.groupby("customer_id").agg(
        recency_date=("date", "max"),
        frequency=("transaction_id", "nunique"),
        monetary=("total_revenue", "sum"),
        avg_quantity=("quantity", "mean"),
        avg_discount=("discount_rate", "mean")
    ).reset_index()
    
    rfm["recency"] = (split_date - rfm["recency_date"]).dt.days
    rfm = rfm.drop(columns=["recency_date"])
    
    # Target values (revenue in next 90 days)
    target_rev = df_tx_target.groupby("customer_id")["total_revenue"].sum().reset_index()
    target_rev.columns = ["customer_id", "target_clv_90d"]
    
    # Merge demographics
    features = pd.merge(df_cust, rfm, on="customer_id", how="left")
    
    # Merge session counts from the feature window
    df_sess = df_sess.copy()
    df_sess["date"] = pd.to_datetime(df_sess["date"])
    df_sess_features = df_sess[df_sess["date"] <= split_date]
    
    sess_features = df_sess_features.groupby("customer_id").agg(
        total_sessions=("session_id", "nunique"),
        avg_duration=("duration_minutes", "mean"),
        cart_addition_rate=("added_to_cart", "mean"),
        conversion_rate=("completed_purchase", "mean")
    ).reset_index()
    
    features = pd.merge(features, sess_features, on="customer_id", how="left")
    
    # Merge target
    dataset = pd.merge(features, target_rev, on="customer_id", how="left")
    dataset["target_clv_90d"] = dataset["target_clv_90d"].fillna(0.0)
    
    # Fill missing values for users who didn't buy or browse in features window
    dataset["recency"] = dataset["recency"].fillna(275) # max possible recency
    dataset["frequency"] = dataset["frequency"].fillna(0)
    dataset["monetary"] = dataset["monetary"].fillna(0.0)
    dataset["avg_quantity"] = dataset["avg_quantity"].fillna(0.0)
    dataset["avg_discount"] = dataset["avg_discount"].fillna(0.0)
    
    dataset["total_sessions"] = dataset["total_sessions"].fillna(0)
    dataset["avg_duration"] = dataset["avg_duration"].fillna(0.0)
    dataset["cart_addition_rate"] = dataset["cart_addition_rate"].fillna(0.0)
    dataset["conversion_rate"] = dataset["conversion_rate"].fillna(0.0)
    
    # Label encode categorical attributes
    le_region = LabelEncoder()
    dataset["region_encoded"] = le_region.fit_transform(dataset["region"])
    
    le_segment = LabelEncoder()
    dataset["segment_encoded"] = le_segment.fit_transform(dataset["segment"])
    
    # Select features
    feature_cols = [
        "age", "region_encoded", "segment_encoded", 
        "recency", "frequency", "monetary", "avg_quantity", "avg_discount",
        "total_sessions", "avg_duration", "cart_addition_rate", "conversion_rate"
    ]
    
    X = dataset[feature_cols]
    y = dataset["target_clv_90d"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model (LightGBM if installed, otherwise RandomForest)
    model = None
    model_name = ""
    try:
        import lightgbm as lgb
        print("Training LightGBM model for CLV...")
        model = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.05, random_state=42, verbose=-1)
        model.fit(X_train, y_train)
        model_name = "lightgbm"
    except ImportError:
        print("LightGBM not installed. Training RandomForestRegressor instead...")
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        model_name = "random_forest"
        
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    print(f"CLV Model Performance (R2 Score): {r2:.4f}")
    print(f"CLV Model Performance (MAE): ${mae:.2f}")
    
    # Save the model and label encoders
    clv_payload = {
        "model": model,
        "model_name": model_name,
        "feature_cols": feature_cols,
        "le_region": le_region,
        "le_segment": le_segment
    }
    
    model_path = os.path.join(model_dir, "clv_pipeline.joblib")
    joblib.dump(clv_payload, model_path)
    print(f"CLV model pipeline saved to: {model_path}")


def train_elasticity_model(df_tx, model_dir):
    print("\n--- Training Transaction Volume (Elasticity) Model ---")
    
    df_tx = df_tx.copy()
    df_tx["date"] = pd.to_datetime(df_tx["date"])
    
    # Group by date and category to get daily transaction summaries
    # This represents overall category sales at a specific price / discount rate
    daily_sales = df_tx.groupby(["date", "category"]).agg(
        total_quantity=("quantity", "sum"),
        avg_base_price=("base_price", "mean"),
        avg_discount_rate=("discount_rate", "mean"),
        avg_final_price=("final_price", "mean"),
        num_transactions=("transaction_id", "count")
    ).reset_index()
    
    # Add time features
    daily_sales["day_of_week"] = daily_sales["date"].dt.dayofweek
    daily_sales["month"] = daily_sales["date"].dt.month
    
    # Label encode category
    le_category = LabelEncoder()
    daily_sales["category_encoded"] = le_category.fit_transform(daily_sales["category"])
    
    # Predict total quantity (demand volume)
    feature_cols = ["category_encoded", "avg_final_price", "avg_discount_rate", "day_of_week", "month"]
    X = daily_sales[feature_cols]
    y = daily_sales["total_quantity"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = None
    model_name = ""
    try:
        import lightgbm as lgb
        print("Training LightGBM model for Transaction Volume...")
        model = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, random_state=42, verbose=-1)
        model.fit(X_train, y_train)
        model_name = "lightgbm"
    except ImportError:
        print("LightGBM not installed. Training RandomForestRegressor instead...")
        model = RandomForestRegressor(n_estimators=150, random_state=42)
        model.fit(X_train, y_train)
        model_name = "random_forest"
        
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    print(f"Demand Volume Model Performance (R2 Score): {r2:.4f}")
    print(f"Demand Volume Model Performance (MAE): {mae:.2f} items/day")
    
    # Save the model
    elasticity_payload = {
        "model": model,
        "model_name": model_name,
        "feature_cols": feature_cols,
        "le_category": le_category
    }
    
    model_path = os.path.join(model_dir, "volume_elasticity_pipeline.joblib")
    joblib.dump(elasticity_payload, model_path)
    print(f"Demand Elasticity model pipeline saved to: {model_path}")


if __name__ == "__main__":
    cust_file = "data/raw/customers.csv"
    tx_file = "data/raw/transactions.csv"
    sess_file = "data/raw/sessions.csv"
    model_dir = "models/saved_models"
    
    os.makedirs(model_dir, exist_ok=True)
    
    if not (os.path.exists(cust_file) and os.path.exists(tx_file) and os.path.exists(sess_file)):
        print("Error: Raw datasets missing. Generating datasets first...")
        from data.generator import generate_datasets
        generate_datasets()
        
    df_cust = pd.read_csv(cust_file)
    df_tx = pd.read_csv(tx_file)
    df_sess = pd.read_csv(sess_file)
    
    train_clv_model(df_cust, df_tx, df_sess, model_dir)
    train_elasticity_model(df_tx, model_dir)
    print("\nMachine Learning training completed successfully!")
