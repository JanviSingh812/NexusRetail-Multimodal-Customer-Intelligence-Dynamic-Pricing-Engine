import os
import joblib
import numpy as np

class AspectSentimentClassifier:
    def __init__(self, model_dir="models/saved_models"):
        self.model_dir = model_dir
        self.model_type = None
        self.sklearn_model = None
        self.bert_model = None
        self.bert_tokenizer = None
        self.aspects = ["shipping_speed", "product_quality", "customer_service", "price_value"]
        
        self._load_model()
        
    def _load_model(self):
        # 1. Try to load fine-tuned BERT model if folder exists and imports succeed
        bert_path = os.path.join(self.model_dir, "bert_sentiment_model")
        if os.path.exists(bert_path):
            try:
                import torch
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                
                print("Loading fine-tuned DistilBERT model for Aspect Sentiment...")
                self.bert_tokenizer = AutoTokenizer.from_pretrained(bert_path)
                self.bert_model = AutoModelForSequenceClassification.from_pretrained(bert_path)
                self.bert_model.eval()
                self.model_type = "bert"
                print("BERT model loaded successfully.")
                return
            except Exception as e:
                print(f"Failed to load BERT model: {e}. Falling back to Scikit-learn.")
                
        # 2. Try to load Fallback Sklearn Model
        sklearn_path = os.path.join(self.model_dir, "sklearn_sentiment.joblib")
        if os.path.exists(sklearn_path):
            try:
                print("Loading Scikit-learn fallback classifier...")
                data = joblib.load(sklearn_path)
                self.vectorizer = data["vectorizer"]
                self.sklearn_model = data["classifier"]
                self.model_type = "sklearn"
                print("Scikit-learn model loaded successfully.")
                return
            except Exception as e:
                print(f"Failed to load Scikit-learn model: {e}. Using rule-based analyzer.")
                
        # 3. Fallback to rule-based analyzer
        print("Using rule-based aspect sentiment analyzer fallback.")
        self.model_type = "rules"
        
    def analyze(self, text):
        if not text or not isinstance(text, str):
            return {asp: {"label": "neutral", "score": 1.0} for asp in self.aspects}
            
        if self.model_type == "bert":
            return self._analyze_bert(text)
        elif self.model_type == "sklearn":
            return self._analyze_sklearn(text)
        else:
            return self._analyze_rules(text)
            
    def _analyze_sklearn(self, text):
        # Transform text
        vec = self.vectorizer.transform([text])
        # Predict probabilities: list of arrays of shape (1, 3) for each aspect
        prob_list = self.sklearn_model.predict_proba(vec)
        
        results = {}
        # Class labels mapping: 0 -> negative, 1 -> neutral, 2 -> positive
        label_map = {0: "negative", 1: "neutral", 2: "positive"}
        
        for idx, aspect in enumerate(self.aspects):
            probs = prob_list[idx][0] # probabilities for the 3 classes
            pred_idx = int(np.argmax(probs))
            label = label_map[pred_idx]
            score = float(probs[pred_idx])
            
            results[aspect] = {
                "label": label,
                "score": round(score, 4)
            }
        return results

    def _analyze_bert(self, text):
        import torch
        
        inputs = self.bert_tokenizer(
            text, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=128
        )
        
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
            # Logits of shape (1, 8) representing pairs (neg, pos) for each of the 4 aspects
            logits = outputs.logits[0].cpu().numpy()
            
        # Apply sigmoid to get probabilities
        probs = 1 / (1 + np.exp(-logits))
        
        results = {}
        # Our aspects are in order, each having two indices: 2*i for negative, 2*i+1 for positive
        for idx, aspect in enumerate(self.aspects):
            neg_prob = float(probs[2 * idx])
            pos_prob = float(probs[2 * idx + 1])
            
            # If both are very low, or within a close range, it's neutral/unmentioned
            threshold = 0.40
            if neg_prob < threshold and pos_prob < threshold:
                label = "neutral"
                score = round(1.0 - max(neg_prob, pos_prob), 4)
            elif neg_prob > pos_prob:
                label = "negative"
                score = round(neg_prob, 4)
            else:
                label = "positive"
                score = round(pos_prob, 4)
                
            results[aspect] = {
                "label": label,
                "score": score
            }
        return results

    def _analyze_rules(self, text):
        # A simple keyword based matching fallback
        keywords = {
            "shipping_speed": {
                "positive": ["ship", "delivery", "arrive", "fast", "quick", "speedy", "early"],
                "negative": ["slow", "delay", "late", "weeks", "package", "lost"]
            },
            "product_quality": {
                "positive": ["quality", "work", "durable", "premium", "perfect", "good", "great", "love"],
                "negative": ["break", "cheap", "poor", "flimsy", "defect", "stop", "garbage", "trash", "bad"]
            },
            "customer_service": {
                "positive": ["service", "support", "agent", "staff", "help", "resolved", "friendly", "kind"],
                "negative": ["rude", "ignore", "support", "agent", "useless", "unhelpful", "terrible", "worst"]
            },
            "price_value": {
                "positive": ["price", "value", "cheap", "worth", "discount", "deal", "affordable"],
                "negative": ["expensive", "cost", "costly", "overprice", "waste", "rip"]
            }
        }
        
        text_lower = text.lower()
        results = {}
        
        for aspect in self.aspects:
            pos_hits = sum(1 for kw in keywords[aspect]["positive"] if kw in text_lower)
            neg_hits = sum(1 for kw in keywords[aspect]["negative"] if kw in text_lower)
            
            if pos_hits > neg_hits:
                label = "positive"
                score = 0.5 + (0.5 * (pos_hits / (pos_hits + neg_hits)))
            elif neg_hits > pos_hits:
                label = "negative"
                score = 0.5 + (0.5 * (neg_hits / (pos_hits + neg_hits)))
            else:
                label = "neutral"
                score = 1.0
                
            results[aspect] = {
                "label": label,
                "score": round(score, 2)
            }
            
        return results
