# step3_predict.py
# ─────────────────────────────────────────────────────────────────
# PURPOSE : Load saved model and run predictions on the full
#           clean dataset. Saves results to
#           data/reviews_with_sentiment.csv
#
# RUN     : python step3_predict.py
# BEFORE  : Must run step2_train_model.py first
# ─────────────────────────────────────────────────────────────────

import pandas as pd
import torch
from transformers import (DistilBertTokenizer,
                          DistilBertForSequenceClassification)
from tqdm import tqdm
import os

# ── CONFIG ────────────────────────────────────────────────────────
MODEL_PATH = 'models/sentiment_model'
DATA_PATH  = 'data/clean_reviews.csv'
OUT_PATH   = 'data/reviews_with_sentiment.csv'
BATCH_SIZE = 32

# ── DEVICE ────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ── 1. CHECK FILES EXIST ──────────────────────────────────────────
if not os.path.exists(MODEL_PATH):
    print("ERROR: Model not found at models/sentiment_model/")
    print("Please run step2_train_model.py first.")
    exit()

if not os.path.exists(DATA_PATH):
    print("ERROR: data/clean_reviews.csv not found!")
    print("Please run step1_load_data.py first.")
    exit()

# ── 2. LOAD MODEL & TOKENIZER ─────────────────────────────────────
print("Loading model...")
tokenizer = DistilBertTokenizer.from_pretrained(MODEL_PATH)
model     = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()
print("Model loaded!")
print()

# ── 3. LOAD DATA ──────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df):,} reviews to predict")

# ── 4. BATCH PREDICTION FUNCTION ──────────────────────────────────
label_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}

def predict_batch(texts, batch_size=BATCH_SIZE):
    all_sentiments  = []
    all_confidences = []

    for i in tqdm(range(0, len(texts), batch_size), 
                  desc="Predicting"):
        batch_texts = texts[i:i+batch_size]

        inputs = tokenizer(
            batch_texts,
            return_tensors='pt',
            truncation=True,
            padding=True,
            max_length=128
        )

        # Move to device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        probs = torch.softmax(outputs.logits, dim=1)
        preds = torch.argmax(probs, dim=1).tolist()
        confs = probs.max(dim=1).values.tolist()

        all_sentiments.extend([label_map[p] for p in preds])
        all_confidences.extend([round(c * 100, 2) for c in confs])

    return all_sentiments, all_confidences

# ── 5. RUN PREDICTIONS ────────────────────────────────────────────
sentiments, confidences = predict_batch(df['reviewText'].tolist())

df['predicted_sentiment'] = sentiments
df['confidence']          = confidences

# ── 6. QUICK SUMMARY ──────────────────────────────────────────────
print()
print("="*60)
print("PREDICTION SUMMARY")
print("="*60)
print(df['predicted_sentiment'].value_counts())
print()
print(f"Average confidence: {df['confidence'].mean():.1f}%")
print()

# ── 7. SAVE ───────────────────────────────────────────────────────
df.to_csv(OUT_PATH, index=False)
print(f"Saved → {OUT_PATH}")
print()

# ── 8. SAMPLE PREDICTIONS ─────────────────────────────────────────
print("="*60)
print("SAMPLE PREDICTIONS")
print("="*60)
sample = df[['reviewText', 'rating', 
             'predicted_sentiment', 'confidence']].sample(5)
for _, row in sample.iterrows():
    print(f"Review     : {row['reviewText'][:80]}...")
    print(f"Rating     : {row['rating']} stars")
    print(f"Prediction : {row['predicted_sentiment']} "
          f"({row['confidence']}% confident)")
    print("-"*60)

# ── 9. ALSO TEST CUSTOM SENTENCES ────────────────────────────────
print()
print("="*60)
print("TESTING CUSTOM SENTENCES")
print("="*60)

test_sentences = [
    "This product is absolutely amazing, best purchase ever!",
    "Terrible quality, broke after one day. Complete waste.",
    "It's okay I guess, nothing special about it.",
    "Not bad actually, works as described.",
    "Do NOT buy this. Horrible product and worse customer service."
]

for sentence in test_sentences:
    inputs = tokenizer(sentence, return_tensors='pt',
                       truncation=True, padding=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1)
    pred  = torch.argmax(probs, dim=1).item()
    conf  = probs[0][pred].item() * 100

    print(f"Text       : {sentence}")
    print(f"Sentiment  : {label_map[pred]} ({conf:.1f}% confident)")
    print()

print("NEXT STEP: Run python step4_bertopic.py")