# app.py
# ─────────────────────────────────────────────────────────────────
# PURPOSE : Streamlit dashboard for non-technical stakeholders.
#           Shows NPS trend, sentiment breakdown, complaint themes.
#           Filters by product and date range.
#
# RUN     : streamlit run app.py
# BEFORE  : Must run all 5 steps first
# ─────────────────────────────────────────────────────────────────

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

# ── PAGE CONFIG ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment & NPS Dashboard",
    page_icon="📊",
    layout="wide"
)

# ── LOAD DATA ─────────────────────────────────────────────────────
@st.cache_data
def load_data():
    reviews_path = 'data/reviews_with_sentiment.csv'
    nps_path     = 'outputs/nps_trend.csv'
    topics_path  = 'outputs/topic_summary.csv'

    missing = []
    if not os.path.exists(reviews_path): missing.append(reviews_path)
    if not os.path.exists(nps_path):     missing.append(nps_path)
    if not os.path.exists(topics_path):  missing.append(topics_path)

    if missing:
        return None, None, None, missing

    df       = pd.read_csv(reviews_path)
    nps_df   = pd.read_csv(nps_path)
    topic_df = pd.read_csv(topics_path)

    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date'])

    return df, nps_df, topic_df, []

df, nps_df, topic_df, missing_files = load_data()

# ── MISSING FILES WARNING ─────────────────────────────────────────
if missing_files:
    st.error("Some output files are missing. Run all steps first:")
    for f in missing_files:
        st.code(f)
    st.info("Run steps in order:\n"
            "1. python step1_load_data.py\n"
            "2. python step2_train_model.py\n"
            "3. python step3_predict.py\n"
            "4. python step4_bertopic.py\n"
            "5. python step5_nps.py\n"
            "6. streamlit run app.py")
    st.stop()

# ── HEADER ────────────────────────────────────────────────────────
st.title("📊 Customer Sentiment & NPS Dashboard")
st.markdown("*Powered by DistilBERT sentiment analysis + BERTopic*")
st.divider()

# ── SIDEBAR FILTERS ───────────────────────────────────────────────
st.sidebar.header("🔧 Filters")

# Product filter
all_products = ['All Products'] + sorted(df['product'].dropna()
                                           .unique().tolist())
selected_product = st.sidebar.selectbox("Product", all_products)

# Date filter
min_date = df['date'].min().date()
max_date = df['date'].max().date()
date_range = st.sidebar.date_input(
    "Date Range",
    value=[min_date, max_date],
    min_value=min_date,
    max_value=max_date
)

# Confidence filter
min_conf = st.sidebar.slider(
    "Minimum Confidence %", 
    min_value=0, max_value=100, value=0
)

# ── APPLY FILTERS ─────────────────────────────────────────────────
filtered = df.copy()

if selected_product != 'All Products':
    filtered = filtered[filtered['product'] == selected_product]

if len(date_range) == 2:
    filtered = filtered[
        (filtered['date'].dt.date >= date_range[0]) &
        (filtered['date'].dt.date <= date_range[1])
    ]

filtered = filtered[filtered['confidence'] >= min_conf]

# ── ROW 1: KPI METRICS ───────────────────────────────────────────
st.subheader("📈 Key Metrics")

col1, col2, col3, col4 = st.columns(4)

total_reviews = len(filtered)
pct_positive  = (filtered['predicted_sentiment'] == 'Positive').mean() * 100
pct_negative  = (filtered['predicted_sentiment'] == 'Negative').mean() * 100

promoters  = (filtered['rating'] >= 4).sum()
detractors = (filtered['rating'] <= 2).sum()
nps_score  = round(((promoters - detractors) / max(total_reviews, 1)) * 100, 1)

col1.metric("Total Reviews",    f"{total_reviews:,}")
col2.metric("NPS Score",        f"{nps_score}",
            help="Net Promoter Score: % Promoters − % Detractors")
col3.metric("Positive Reviews", f"{pct_positive:.1f}%")
col4.metric("Negative Reviews", f"{pct_negative:.1f}%",
            delta=f"{pct_negative:.1f}%", delta_color="inverse")

st.divider()

# ── ROW 2: SENTIMENT PIE + NPS TREND ─────────────────────────────
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("🍕 Sentiment Breakdown")
    sentiment_counts = filtered['predicted_sentiment'].value_counts()

    fig_pie = px.pie(
        values=sentiment_counts.values,
        names=sentiment_counts.index,
        color=sentiment_counts.index,
        color_discrete_map={
            'Positive': '#2ecc71',
            'Neutral':  '#f39c12',
            'Negative': '#e74c3c'
        },
        hole=0.4
    )
    fig_pie.update_layout(margin=dict(t=20, b=20))
    st.plotly_chart(fig_pie, use_container_width=True)

with col_right:
    st.subheader("📉 Monthly NPS Trend")

    # Recalculate NPS from filtered data
    filtered['month'] = filtered['date'].dt.to_period('M').astype(str)

    def calc_nps(group):
        total = len(group)
        if total == 0: return None
        p = (group['rating'] >= 4).sum()
        d = (group['rating'] <= 2).sum()
        return round(((p - d) / total) * 100, 2)

    monthly = filtered.groupby('month')['rating'].apply(calc_nps).reset_index()
    monthly.columns = ['month', 'nps']
    monthly = monthly.dropna()

    fig_nps = go.Figure()
    fig_nps.add_trace(go.Scatter(
        x=monthly['month'],
        y=monthly['nps'],
        mode='lines+markers',
        line=dict(color='steelblue', width=2),
        marker=dict(size=6),
        fill='tozeroy',
        fillcolor='rgba(70,130,180,0.15)'
    ))
    fig_nps.add_hline(y=0, line_dash='dash', line_color='gray')
    fig_nps.update_layout(
        xaxis_title='Month',
        yaxis_title='NPS Score',
        margin=dict(t=20, b=20)
    )
    st.plotly_chart(fig_nps, use_container_width=True)

st.divider()

# ── ROW 3: COMPLAINT THEMES ───────────────────────────────────────
st.subheader("🔍 Top Complaint Themes (from Negative Reviews)")

if os.path.exists('outputs/topic_summary.csv'):
    topic_df_display = topic_df[topic_df['topic_id'] != -1].copy()
    topic_df_display = topic_df_display.sort_values(
        'percentage', ascending=True
    )

    fig_topics = px.bar(
        topic_df_display,
        x='percentage',
        y='keywords',
        orientation='h',
        color='percentage',
        color_continuous_scale='Reds',
        labels={'percentage': '% of Negative Reviews',
                'keywords': 'Theme Keywords'}
    )
    fig_topics.update_layout(
        margin=dict(t=20, b=20),
        coloraxis_showscale=False
    )
    st.plotly_chart(fig_topics, use_container_width=True)

    st.caption(
        "Topics automatically discovered by BERTopic. "
        "Each bar shows what % of all negative reviews fall into that theme."
    )
else:
    st.info("Run step4_bertopic.py to see complaint themes.")

st.divider()

# ── ROW 4: RATING DISTRIBUTION ───────────────────────────────────
st.subheader("⭐ Rating Distribution")

rating_counts = filtered['rating'].value_counts().sort_index()
fig_rating = px.bar(
    x=rating_counts.index,
    y=rating_counts.values,
    labels={'x': 'Star Rating', 'y': 'Number of Reviews'},
    color=rating_counts.index,
    color_continuous_scale='RdYlGn'
)
fig_rating.update_layout(
    margin=dict(t=20, b=20),
    showlegend=False,
    coloraxis_showscale=False
)
st.plotly_chart(fig_rating, use_container_width=True)

st.divider()

# ── ROW 5: SAMPLE REVIEWS TABLE ──────────────────────────────────
st.subheader("📝 Sample Reviews")

sentiment_filter = st.radio(
    "Show reviews by sentiment:",
    ['All', 'Positive', 'Neutral', 'Negative'],
    horizontal=True
)

table_data = filtered.copy()
if sentiment_filter != 'All':
    table_data = table_data[
        table_data['predicted_sentiment'] == sentiment_filter
    ]

table_data = table_data[['reviewText', 'rating',
                          'predicted_sentiment',
                          'confidence']].head(20)
table_data.columns = ['Review Text', 'Rating', 
                       'Sentiment', 'Confidence %']

st.dataframe(table_data, use_container_width=True, height=300)

# ── FOOTER ────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Built with DistilBERT (fine-tuned) + BERTopic + Streamlit | "
    "Data: Amazon Product Reviews (Kaggle)"
)