# step5_nps.py
# ─────────────────────────────────────────────────────────────────
# PURPOSE : Calculate monthly NPS trend per product category
#           using pandas resample. Saves to outputs/nps_trend.csv
#
# RUN     : python step5_nps.py
# BEFORE  : Must run step3_predict.py first
# ─────────────────────────────────────────────────────────────────

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ── CONFIG ────────────────────────────────────────────────────────
DATA_PATH = 'data/reviews_with_sentiment.csv'

# ── 1. LOAD DATA ──────────────────────────────────────────────────
if not os.path.exists(DATA_PATH):
    print("ERROR: data/reviews_with_sentiment.csv not found!")
    print("Please run step3_predict.py first.")
    exit()

df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df):,} reviews")

# ── 2. PARSE DATES ────────────────────────────────────────────────
df['date'] = pd.to_datetime(df['date'], errors='coerce')

# Drop rows where date couldn't be parsed
before = len(df)
df = df.dropna(subset=['date'])
print(f"Dropped {before - len(df)} rows with unparseable dates")
print(f"Date range: {df['date'].min().date()} "
      f"to {df['date'].max().date()}")
print()

# ── 3. CREATE MONTH COLUMN ────────────────────────────────────────
df['month'] = df['date'].dt.to_period('M')

# ── 4. NPS FORMULA ────────────────────────────────────────────────
# Promoters  = rating 4 or 5
# Detractors = rating 1 or 2
# Passives   = rating 3
# NPS = (Promoters - Detractors) / Total * 100

def calculate_nps(ratings):
    total      = len(ratings)
    if total == 0:
        return None
    promoters  = (ratings >= 4).sum()
    detractors = (ratings <= 2).sum()
    nps        = ((promoters - detractors) / total) * 100
    return round(nps, 2)

# ── 5. OVERALL MONTHLY NPS ────────────────────────────────────────
monthly_nps = (df.groupby('month')['rating']
                 .apply(calculate_nps)
                 .reset_index())
monthly_nps.columns = ['month', 'nps']
monthly_nps['month_str'] = monthly_nps['month'].astype(str)

print("="*60)
print("OVERALL MONTHLY NPS")
print("="*60)
print(monthly_nps[['month_str', 'nps']].to_string(index=False))
print()

# ── 6. NPS PER PRODUCT CATEGORY ───────────────────────────────────
# Use top 5 most reviewed products as categories
top_products = df['product'].value_counts().head(5).index.tolist()
df_top = df[df['product'].isin(top_products)]

category_nps = (df_top.groupby(['month', 'product'])['rating']
                       .apply(calculate_nps)
                       .reset_index())
category_nps.columns = ['month', 'product', 'nps']
category_nps['month_str'] = category_nps['month'].astype(str)

print("="*60)
print("NPS BY PRODUCT (top 5 products)")
print("="*60)
pivot = category_nps.pivot(
    index='month_str', columns='product', values='nps'
)
print(pivot.tail(6).to_string())
print()

# ── 7. SAVE ───────────────────────────────────────────────────────
os.makedirs('outputs', exist_ok=True)
monthly_nps.to_csv('outputs/nps_trend.csv', index=False)
category_nps.to_csv('outputs/nps_by_product.csv', index=False)
print("Saved → outputs/nps_trend.csv")
print("Saved → outputs/nps_by_product.csv")
print()

# ── 8. VISUALISE OVERALL NPS TREND ───────────────────────────────
plt.figure(figsize=(12, 5))
plt.plot(monthly_nps['month_str'],
         monthly_nps['nps'],
         marker='o', linewidth=2, color='steelblue')

# Colour areas above/below zero
plt.axhline(0, color='black', linewidth=0.8, linestyle='--')
plt.fill_between(monthly_nps['month_str'],
                 monthly_nps['nps'], 0,
                 where=(monthly_nps['nps'] >= 0),
                 alpha=0.2, color='green', label='Positive NPS')
plt.fill_between(monthly_nps['month_str'],
                 monthly_nps['nps'], 0,
                 where=(monthly_nps['nps'] < 0),
                 alpha=0.2, color='red', label='Negative NPS')

plt.xticks(rotation=45, ha='right')
plt.xlabel('Month')
plt.ylabel('NPS Score')
plt.title('Monthly NPS Trend — All Products', 
          fontsize=14, fontweight='bold')
plt.legend()
plt.tight_layout()
plt.savefig('outputs/nps_trend.png', dpi=150)
plt.show()
print("Chart saved → outputs/nps_trend.png")

# ── 9. VISUALISE NPS BY PRODUCT ───────────────────────────────────
if len(top_products) > 1:
    fig, ax = plt.subplots(figsize=(13, 6))
    for product in top_products:
        prod_data = category_nps[category_nps['product'] == product]
        ax.plot(prod_data['month_str'], prod_data['nps'],
                marker='o', label=product[:40], linewidth=1.5)

    ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.set_xlabel('Month')
    ax.set_ylabel('NPS Score')
    ax.set_title('Monthly NPS by Product', 
                 fontsize=14, fontweight='bold')
    ax.legend(loc='lower left', fontsize=8)
    plt.tight_layout()
    plt.savefig('outputs/nps_by_product.png', dpi=150)
    plt.show()
    print("Chart saved → outputs/nps_by_product.png")

print()
print("NEXT STEP: Run streamlit run app.py")