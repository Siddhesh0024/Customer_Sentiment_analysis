# 📊 Customer Sentiment & NPS Analysis Pipeline

End-to-end sentiment analysis pipeline on Amazon Product Reviews using
DistilBERT fine-tuning, BERTopic complaint theme discovery, and a
Streamlit dashboard for non-technical stakeholders.

---

## 🗂️ Project Structure

```
sentiment_project/
│
├── data/
│   ├── amazon_product_reviews.csv       ← you download this from Kaggle
│   ├── clean_reviews.csv                ← created by step1
│   └── reviews_with_sentiment.csv       ← created by step3
│
├── models/
│   ├── sentiment_model/                 ← saved DistilBERT model (step2)
│   └── bertopic_model/                  ← saved BERTopic model  (step4)
│
├── outputs/
│   ├── class_distribution.png           ← created by step1
│   ├── confusion_matrix.png             ← created by step2
│   ├── loss_curve.png                   ← created by step2
│   ├── complaint_themes.png             ← created by step4
│   ├── nps_trend.png                    ← created by step5
│   ├── nps_by_product.png               ← created by step5
│   ├── topic_summary.csv                ← created by step4
│   ├── nps_trend.csv                    ← created by step5
│   └── nps_by_product.csv              ← created by step5
│
├── step1_load_data.py                   ← load, clean, label data
├── step2_train_model.py                 ← fine-tune DistilBERT
├── step3_predict.py                     ← predict on full dataset
├── step4_bertopic.py                    ← complaint theme discovery
├── step5_nps.py                         ← NPS trend calculation
├── app.py                               ← Streamlit dashboard
├── requirements.txt                     ← all dependencies
└── README.md                            ← this file
```

---

## ⚙️ Setup — Do This Once

### Step 1 — Create a Virtual Environment

```bash
# Create environment
python -m venv sentiment_env

# Activate it
# Windows:
sentiment_env\Scripts\activate

# Mac/Linux:
source sentiment_env/bin/activate
```

### Step 2 — Install PyTorch First (separately)

```bash
# CPU version (works on any laptop)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

> **If you have an NVIDIA GPU:**
> Check your CUDA version with `nvidia-smi`, then visit
> https://pytorch.org/get-started/locally/ for the correct command.

### Step 3 — Install Everything Else

```bash
pip install -r requirements.txt
```

### Step 4 — Verify Installation

```bash
python -c "import torch; import transformers; import bertopic; print('All good! Torch:', torch.__version__)"
```

---

## 📥 Download the Dataset

1. Go to: https://www.kaggle.com/datasets/yasserh/amazon-product-reviews-dataset
2. Click **Download** (you need a free Kaggle account)
3. Unzip the downloaded file
4. Rename the CSV to `amazon_product_reviews.csv`
5. Place it inside the `data/` folder

```
sentiment_project/
└── data/
    └── amazon_product_reviews.csv   ← it must be exactly here
```

---

## 🚀 Running the Project — Step by Step

Run each file **in order**. Each step saves output that the next step needs.

---

### Step 1 — Load & Clean Data

```bash
python step1_load_data.py
```

**What it does:**
- Loads the raw CSV
- Shows you column names, missing values, rating distribution
- Maps star ratings → sentiment labels (0=Negative, 1=Neutral, 2=Positive)
- Removes empty/duplicate reviews
- Saves `data/clean_reviews.csv`
- Saves `outputs/class_distribution.png`

**Expected output:**
```
Shape        : (34660, 21)
Positive     : 28000
Negative     :  4200
Neutral      :  2460
Clean data saved → data/clean_reviews.csv
```

---

### Step 2 — Train DistilBERT Model

```bash
python step2_train_model.py
```

**What it does:**
- Loads `data/clean_reviews.csv`
- Splits data into train (80%) and validation (20%)
- Creates WeightedRandomSampler to fix class imbalance
- Fine-tunes DistilBERT for 3 epochs
- Prints classification report (precision, recall, F1 per class)
- Saves confusion matrix and loss curve charts
- Saves trained model to `models/sentiment_model/`

> ⚠️ **This is the slowest step.**
> On CPU it takes approximately 30–90 minutes depending on sample size.
> Default `SAMPLE_SIZE = 5000` to keep it fast on a laptop.
> Change to `SAMPLE_SIZE = None` in the file to train on full data.

**Expected output:**
```
Epoch 1 | Train Loss: 0.8432 | Val Loss: 0.7891
Epoch 2 | Train Loss: 0.6234 | Val Loss: 0.6102
Epoch 3 | Train Loss: 0.4891 | Val Loss: 0.5234

              precision    recall  f1-score
    Negative     0.74      0.72      0.73
     Neutral     0.68      0.66      0.67
    Positive     0.88      0.91      0.89
```

---

### Step 3 — Predict on Full Dataset

```bash
python step3_predict.py
```

**What it does:**
- Loads the saved model from `models/sentiment_model/`
- Runs predictions on all reviews in `data/clean_reviews.csv`
- Adds `predicted_sentiment` and `confidence` columns
- Tests 5 custom sentences so you can see it working
- Saves `data/reviews_with_sentiment.csv`

**Expected output:**
```
Negative    4318
Neutral     2156
Positive   28186

Text: This product is absolutely amazing!
Sentiment: Positive (97.3% confident)
```

---

### Step 4 — BERTopic Complaint Themes

```bash
python step4_bertopic.py
```

**What it does:**
- Filters only `Negative` reviews
- Runs BERTopic to automatically find 8 recurring complaint themes
- Shows top keywords per theme
- Calculates what % of negative reviews each theme covers
- Saves `outputs/topic_summary.csv`
- Saves `outputs/complaint_themes.png`
- Saves BERTopic model to `models/bertopic_model/`

> ⚠️ First run downloads a sentence-transformer model (~90MB).
> Needs internet connection.

**Expected output:**
```
Topic 0: battery, life, charge, dies, hours     → 28%
Topic 1: shipping, delay, arrived, late, days   → 19%
Topic 2: quality, broke, cheap, plastic, loose  → 14%
Topic 3: size, fit, small, large, wrong         → 11%
...
```

---

### Step 5 — NPS Trend

```bash
python step5_nps.py
```

**What it does:**
- Parses review dates
- Calculates monthly NPS score overall
- Calculates monthly NPS per top 5 products
- Saves `outputs/nps_trend.csv` and `outputs/nps_by_product.csv`
- Saves trend charts

**NPS Formula:**
```
NPS = (% Promoters − % Detractors) × 100

Promoters  = rating 4 or 5
Detractors = rating 1 or 2
Range      = −100 to +100
```

---

### Step 6 — Run the Dashboard

```bash
streamlit run app.py
```

**What it does:**
- Opens a browser at http://localhost:8501
- Shows KPI cards: Total Reviews, NPS Score, % Positive, % Negative
- Sentiment pie chart
- Monthly NPS trend line
- Complaint themes bar chart
- Rating distribution
- Filterable reviews table

**Filters available:**
- Product dropdown
- Date range picker
- Minimum confidence threshold

---

## 🎯 Interview-Ready Talking Points

| Question | Answer |
|---|---|
| Why DistilBERT over VADER? | VADER is rule-based and fails on negations like "not bad". DistilBERT understands full sentence context. |
| How did you handle class imbalance? | WeightedRandomSampler — rare classes get higher sample weight so the model sees balanced batches during training. |
| What does NPS mean to a business? | Tracks customer loyalty trend over time. A sudden NPS drop signals a problem before sales are affected. |
| What did BERTopic find? | Automatically surfaced 8 complaint themes — biggest was battery issues at ~28% of all negatives. |
| Why not just use average rating? | Average hides extremes. 50% fives and 50% ones gives the same average as all threes — completely different problems. |

---

## 🛠️ Common Errors & Fixes

| Error | Fix |
|---|---|
| `No module named torch` | Run the PyTorch install command separately first |
| `df is not defined` | You skipped step1 — run it first |
| `Model not found` | You skipped step2 — run it first |
| `BERTopic import error` | Run `pip install bertopic umap-learn hdbscan` |
| `streamlit: command not found` | Run `pip install streamlit` |
| Training is very slow | Reduce `SAMPLE_SIZE` in step2 (default is 5000) |
| Date parsing errors in step5 | Normal — some reviews have missing dates, they are dropped |

---

## 📦 Tech Stack

| Tool | Purpose |
|---|---|
| DistilBERT (HuggingFace) | Sentiment classification |
| BERTopic | Unsupervised complaint theme discovery |
| WeightedRandomSampler | Fixing class imbalance during training |
| pandas resample | Monthly NPS trend calculation |
| Plotly + Streamlit | Interactive dashboard |
| scikit-learn | Train/val split, metrics |

---

*Built as part of Data Analyst portfolio — Siddhesh Hirve*