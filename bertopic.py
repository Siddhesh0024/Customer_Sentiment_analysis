# step4_bertopic.py
# ─────────────────────────────────────────────────────────────────
# PURPOSE : Run BERTopic on negative reviews to surface
#           recurring complaint themes automatically.
#           Saves topic summary to outputs/topic_summary.csv
#
# RUN     : python step4_bertopic.py
# BEFORE  : Must run step3_predict.py first
# ─────────────────────────────────────────────────────────────────

import pandas as pd
import matplotlib.pyplot as plt
import os
from bertopic import BERTopic

# ── CONFIG ────────────────────────────────────────────────────────
DATA_PATH = 'data/reviews_with_sentiment.csv'
N_TOPICS  = 8    # number of complaint themes to find

# ── 1. LOAD DATA ──────────────────────────────────────────────────
if not os.path.exists(DATA_PATH):
    print("ERROR: data/reviews_with_sentiment.csv not found!")
    print("Please run step3_predict.py first.")
    exit()

df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df):,} reviews")

# ── 2. FILTER ONLY NEGATIVE REVIEWS ──────────────────────────────
negative_df = df[df['predicted_sentiment'] == 'Negative'].copy()
print(f"Negative reviews: {len(negative_df):,}")
print()

if len(negative_df) < 50:
    print("WARNING: Very few negative reviews found.")
    print("Try using the full dataset (set SAMPLE_SIZE = None "
          "in step2_train_model.py)")

negative_reviews = negative_df['reviewText'].tolist()

# ── 3. RUN BERTOPIC ───────────────────────────────────────────────
print("Running BERTopic — this may take a few minutes...")
print("(It downloads a sentence transformer model first time)")
print()

topic_model = BERTopic(
    nr_topics=N_TOPICS,
    language='english',
    calculate_probabilities=True,
    verbose=True
)

topics, probs = topic_model.fit_transform(negative_reviews)

# ── 4. SHOW TOPIC SUMMARY ─────────────────────────────────────────
print()
print("="*60)
print(f"TOP {N_TOPICS} COMPLAINT THEMES FOUND")
print("="*60)

topic_info = topic_model.get_topic_info()
print(topic_info[['Topic', 'Count', 'Name']].to_string(index=False))
print()

# ── 5. SHOW TOP WORDS PER TOPIC ───────────────────────────────────
print("="*60)
print("TOP WORDS PER TOPIC")
print("="*60)

for topic_id in range(N_TOPICS):
    words = topic_model.get_topic(topic_id)
    if words:
        word_list = [w[0] for w in words[:8]]
        print(f"Topic {topic_id}: {' | '.join(word_list)}")

print()

# ── 6. ADD TOPIC TO NEGATIVE DATAFRAME ───────────────────────────
negative_df = negative_df.copy()
negative_df['topic'] = topics

# ── 7. CALCULATE % OF NEGATIVES EACH TOPIC COVERS ────────────────
topic_counts = negative_df['topic'].value_counts()
topic_pct    = (topic_counts / len(negative_df) * 100).round(2)

topic_summary = pd.DataFrame({
    'topic_id'   : topic_counts.index,
    'count'      : topic_counts.values,
    'percentage' : topic_pct.values
})

# Add topic name/keywords
def get_topic_keywords(tid):
    words = topic_model.get_topic(tid)
    if words:
        return ', '.join([w[0] for w in words[:5]])
    return 'Miscellaneous'

topic_summary['keywords'] = topic_summary['topic_id'].apply(
    get_topic_keywords
)

# Remove outlier topic (-1 means BERTopic couldn't assign)
topic_summary = topic_summary[topic_summary['topic_id'] != -1]

print("="*60)
print("COMPLAINT THEME BREAKDOWN")
print("="*60)
print(topic_summary.to_string(index=False))
print()

# ── 8. SAVE TOPIC SUMMARY ─────────────────────────────────────────
os.makedirs('outputs', exist_ok=True)
topic_summary.to_csv('outputs/topic_summary.csv', index=False)
print("Topic summary saved → outputs/topic_summary.csv")

# ── 9. VISUALISE ──────────────────────────────────────────────────
plt.figure(figsize=(10, 6))
colors = plt.cm.Reds(
    [0.4 + 0.6 * i / len(topic_summary) 
     for i in range(len(topic_summary))]
)

bars = plt.barh(
    topic_summary['keywords'],
    topic_summary['percentage'],
    color=colors,
    edgecolor='black'
)

for bar, pct in zip(bars, topic_summary['percentage']):
    plt.text(bar.get_width() + 0.3,
             bar.get_y() + bar.get_height()/2,
             f'{pct}%', va='center', fontsize=10)

plt.xlabel('% of Negative Reviews', fontsize=12)
plt.title('Top Complaint Themes in Negative Reviews\n(BERTopic)',
          fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/complaint_themes.png', dpi=150, 
            bbox_inches='tight')
plt.show()
print("Chart saved → outputs/complaint_themes.png")

# ── 10. SAVE MODEL FOR DASHBOARD ──────────────────────────────────
topic_model.save('models/bertopic_model')
print("BERTopic model saved → models/bertopic_model/")
print()
print("NEXT STEP: Run python step5_nps.py")