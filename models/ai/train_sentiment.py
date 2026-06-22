import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import classification_report

def train_sklearn_sentiment(df_reviews, model_dir):
    print("Training Fallback Machine Learning Model (TF-IDF + LogisticRegression MultiOutput)...")
    
    # Preprocessing: convert -1 to 0 (negative), 1 to 2 (positive), 0 to 1 (neutral/not mentioned)
    # Actually, let's keep -1, 0, 1 or map to 0 (Negative), 1 (Neutral/Absent), 2 (Positive)
    # Standard classification targets must be non-negative for some metrics/scalers
    # Let's map -1 -> 0, 0 -> 1, 1 -> 2
    y = df_reviews[[
        "shipping_speed_label", 
        "product_quality_label", 
        "customer_service_label", 
        "price_value_label"
    ]].copy()
    
    for col in y.columns:
        y[col] = y[col].map({-1: 0, 0: 1, 1: 2})
        
    X = df_reviews["review_text"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    clf = MultiOutputClassifier(LogisticRegression(class_weight="balanced", C=1.0))
    clf.fit(X_train_vec, y_train)
    
    # Evaluate
    y_pred = clf.predict(X_test_vec)
    aspects = ["shipping_speed", "product_quality", "customer_service", "price_value"]
    
    print("\n--- Model Evaluation Results ---")
    for idx, aspect in enumerate(aspects):
        print(f"\nAspect: {aspect.replace('_', ' ').title()}")
        print(classification_report(y_test.iloc[:, idx], y_pred[:, idx], target_names=["Negative", "Neutral", "Positive"], zero_division=0))
        
    # Save components
    model_path = os.path.join(model_dir, "sklearn_sentiment.joblib")
    joblib.dump({"vectorizer": vectorizer, "classifier": clf}, model_path)
    print(f"Fallback model successfully saved to: {model_path}")


def train_bert_sentiment(df_reviews, model_dir):
    """
    Fine-tunes a DistilBERT model for multi-label aspect classification.
    To avoid failing if PyTorch/Transformers are not fully installed or if CUDA is unavailable,
    this function is written to be executed optionally.
    """
    print("\n[BERT Training Mode] Checking dependencies for PyTorch & Transformers...")
    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
        
        print("Dependencies found! Setting up DistilBERT fine-tuning pipeline...")
    except ImportError as e:
        print(f"Skipping BERT training: {e}. PyTorch or Transformers not installed in this environment.")
        return False
        
    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using training device: {device}")
    
    # 4 aspects, each aspect has 3 classes (0: negative, 1: neutral, 2: positive)
    # To treat this as a standard classification task, we can format it as multi-label binary
    # or run independent classifiers. For Transformers, we can treat it as a multi-label classification problem
    # with 4 binary aspects, or multi-label with 12 outputs (4 aspects * 3 classes).
    # Let's frame it as a multi-label binary problem where we map:
    # shipping_speed_neg, shipping_speed_pos, product_quality_neg, product_quality_pos, etc.
    # Total outputs = 8 (2 classes for each of the 4 aspects: negative, positive. If both 0, it's neutral).
    
    # Setup columns
    aspects = ["shipping_speed", "product_quality", "customer_service", "price_value"]
    labels_cols = []
    
    df_bert = df_reviews.copy()
    for asp in aspects:
        df_bert[f"{asp}_neg"] = (df_bert[f"{asp}_label"] == -1).astype(float)
        df_bert[f"{asp}_pos"] = (df_bert[f"{asp}_label"] == 1).astype(float)
        labels_cols.extend([f"{asp}_neg", f"{asp}_pos"])
        
    X = df_bert["review_text"].tolist()
    Y = df_bert[labels_cols].values
    
    # Train test split
    X_train, X_val, y_train, y_val = train_test_split(X, Y, test_size=0.15, random_state=42)
    
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    class ReviewsDataset(Dataset):
        def __init__(self, texts, labels, tokenizer, max_len=128):
            self.texts = texts
            self.labels = labels
            self.tokenizer = tokenizer
            self.max_len = max_len
            
        def __len__(self):
            return len(self.texts)
            
        def __getitem__(self, idx):
            text = str(self.texts[idx])
            inputs = self.tokenizer(
                text,
                max_length=self.max_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )
            item = {key: val.squeeze(0) for key, val in inputs.items()}
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float)
            return item
            
    train_dataset = ReviewsDataset(X_train, y_train, tokenizer)
    val_dataset = ReviewsDataset(X_val, y_val, tokenizer)
    
    # Load model with 8 output labels
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, 
        num_labels=len(labels_cols),
        problem_type="multi_label_classification"
    )
    
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=1, # 1 epoch for quick validation/running
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_dir="./logs",
        logging_steps=10,
        learning_rate=3e-5,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="loss"
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset
    )
    
    print("Starting DistilBERT fine-tuning...")
    trainer.train()
    
    # Save the model
    bert_save_path = os.path.join(model_dir, "bert_sentiment_model")
    model.save_pretrained(bert_save_path)
    tokenizer.save_pretrained(bert_save_path)
    print(f"DistilBERT model fine-tuned and saved to: {bert_save_path}")
    return True


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="sklearn", choices=["sklearn", "bert", "all"])
    args = parser.parse_args()
    
    reviews_file = "data/raw/reviews.csv"
    model_dir = "models/saved_models"
    
    if not os.path.exists(reviews_file):
        print(f"Error: Reviews file not found at '{reviews_file}'. Running generator...")
        from data.generator import generate_datasets
        generate_datasets()
        
    df_reviews = pd.read_csv(reviews_file)
    
    if args.mode == "sklearn":
        train_sklearn_sentiment(df_reviews, model_dir)
    elif args.mode == "bert":
        train_bert_sentiment(df_reviews, model_dir)
    elif args.mode == "all":
        train_sklearn_sentiment(df_reviews, model_dir)
        train_bert_sentiment(df_reviews, model_dir)
