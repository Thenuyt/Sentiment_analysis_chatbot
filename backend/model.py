# backend/model.py

from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

# Load fine-tuned model
model_path = "../model_training/sentiment_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

sentiment_pipeline = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)

def predict_sentiment(text):
    result = sentiment_pipeline(text)[0]
    label = result["label"].lower()  # "positive" or "negative"
    return label
