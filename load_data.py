# step1_load_data.py
# ─────────────────────────────────────────────────────────────────
# PURPOSE : Load the Amazon Product Reviews CSV, explore it,
#           clean it, and save a clean version for next steps.
#
# DATASET : https://www.kaggle.com/datasets/yasserh/amazon-product-reviews-dataset
#           Download manually and place inside the data/ folder as:
#           data/amazon_product_reviews.csv
#
# RUN     : python step1_load_data.py
# ─────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ── 1. LOAD ───────────────────────────────────────────────────────
CSV_PATH = 'data/7817_1.csv'

if not os.path.exists(CSV_PATH):
    print("="*60)
    print("ERROR: CSV file not found!")
    print("Please download from Kaggle and place it at:")
    print(f"  {CSV_PATH}")
    print("="*60)
    exit()

df = pd.read_csv(CSV_PATH)

print("="*60)
print("DATASET LOADED")
print("="*60)
print(f"Shape        : {df.shape}")
print(f"Columns      : {df.columns.tolist()}")
print()

# ── 2. UNDERSTAND THE DATA ────────────────────────────────────────
print("="*60)
print("FIRST 3 ROWS")
print("="*60)
print(df.head(3))
print()

print("="*60)
print("COLUMN DATA TYPES")
print("="*60)
print(df.dtypes)
print()

print("="*60)
print("MISSING VALUES")
print("="*60)
print(df.isnull().sum())
print()

# ── 3. IDENTIFY KEY COLUMNS ───────────────────────────────────────
# The dataset has these important columns:
# 'reviews.text'   → the actual review written by customer
# 'reviews.rating' → star rating (1.0 to 5.0)
# 'reviews.date'   → when review was written
# 'name'           → product name (used as category proxy)

print("="*60)
print("RATING DISTRIBUTION")
print("="*60)
print(df['reviews.rating'].value_counts().sort_index())
print()

# ── 4. MAP RATINGS TO SENTIMENT LABELS ───────────────────────────
# 1-2 stars → Negative (label 0)
# 3 stars   → Neutral  (label 1)
# 4-5 stars → Positive (label 2)

def map_sentiment(rating):
    if rating <= 2:
        return 0   # Negative
    elif rating == 3:
        return 1   # Neutral
    else:
        return 2   # Positive

df['label'] = df['reviews.rating'].apply(map_sentiment)

print("="*60)
print("SENTIMENT LABEL DISTRIBUTION (before cleaning)")
print("="*60)
label_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
print(df['label'].map(label_map).value_counts())
print()

# ── 5. CLEAN THE DATA ─────────────────────────────────────────────
original_len = len(df)

# Remove rows where review text is missing
df = df.dropna(subset=['reviews.text', 'reviews.rating'])

# Remove empty strings
df = df[df['reviews.text'].str.strip() != '']

# Remove very short reviews (less than 10 characters — not useful)
df = df[df['reviews.text'].str.len() >= 10]

# Remove duplicates
df = df.drop_duplicates(subset=['reviews.text'])

# Reset index
df = df.reset_index(drop=True)

print("="*60)
print("AFTER CLEANING")
print("="*60)
print(f"Rows before  : {original_len}")
print(f"Rows after   : {len(df)}")
print(f"Rows removed : {original_len - len(df)}")
print()

print("="*60)
print("FINAL SENTIMENT DISTRIBUTION")
print("="*60)
counts = df['label'].map(label_map).value_counts()
print(counts)
print()

# ── 6. VISUALISE CLASS DISTRIBUTION ──────────────────────────────
os.makedirs('outputs', exist_ok=True)

plt.figure(figsize=(8, 5))
colors = ['#e74c3c', '#f39c12', '#2ecc71']
bars = plt.bar(counts.index, counts.values, color=colors, edgecolor='black')

for bar, val in zip(bars, counts.values):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 100,
             f'{val:,}', ha='center', fontsize=11, fontweight='bold')

plt.title('Sentiment Class Distribution\n(Class Imbalance Visible)', 
          fontsize=14, fontweight='bold')
plt.xlabel('Sentiment', fontsize=12)
plt.ylabel('Number of Reviews', fontsize=12)
plt.tight_layout()
plt.savefig('outputs/class_distribution.png', dpi=150)
plt.show()
print("Chart saved → outputs/class_distribution.png")

# ── 7. SAVE CLEAN DATA ────────────────────────────────────────────
# Keep only columns we need
clean_df = df[['reviews.text', 'reviews.rating', 
               'reviews.date', 'name', 'label']].copy()

# Rename for easier use in next steps
clean_df.columns = ['reviewText', 'rating', 'date', 'product', 'label']

clean_df.to_csv('data/clean_reviews.csv', index=False)

print()
print("="*60)
print("CLEAN DATA SAVED → data/clean_reviews.csv")
print(f"Final shape  : {clean_df.shape}")
print("="*60)
print()
print("NEXT STEP: Run python step2_train_model.py")