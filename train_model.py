# step2_train_model.py
# ─────────────────────────────────────────────────────────────────
# PURPOSE : Fine-tune DistilBERT on clean_reviews.csv for
#           3-class sentiment classification.
#           Handles class imbalance with WeightedRandomSampler.
#           Saves trained model to models/sentiment_model/
#
# RUN     : python step2_train_model.py
# BEFORE  : Must run step1_load_data.py first
# ─────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from transformers import (DistilBertTokenizer,
                          DistilBertForSequenceClassification)
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
from tqdm import tqdm

# ── CONFIG ────────────────────────────────────────────────────────
MAX_LEN     = 128      # max tokens per review
BATCH_SIZE  = 16       # reviews per batch
EPOCHS      = 3        # training rounds
LR          = 2e-5     # learning rate
MODEL_NAME  = 'distilbert-base-uncased'
SAVE_PATH   = 'models/sentiment_model'
DATA_PATH   = 'data/clean_reviews.csv'

# For faster testing on your laptop use a smaller sample
# Set to None to use ALL data (slow on CPU)
SAMPLE_SIZE = 5000     # change to None for full dataset

# ── DEVICE ────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if device.type == 'cpu':
    print("TIP: Training on CPU is slow. Consider Google Colab for GPU.")
print()

# ── 1. LOAD CLEAN DATA ────────────────────────────────────────────
if not os.path.exists(DATA_PATH):
    print("ERROR: data/clean_reviews.csv not found!")
    print("Please run step1_load_data.py first.")
    exit()

df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df):,} reviews")

# Optional: use a sample for faster testing
if SAMPLE_SIZE and SAMPLE_SIZE < len(df):
    # Stratified sample — keeps class balance
    df = df.groupby('label', group_keys=False).apply(
        lambda x: x.sample(min(len(x), SAMPLE_SIZE // 3), 
                           random_state=42)
    ).reset_index(drop=True)
    print(f"Using sample of {len(df):,} reviews for training")

print("Label distribution:")
label_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
print(df['label'].map(label_map).value_counts())
print()

# ── 2. TRAIN / VAL SPLIT ──────────────────────────────────────────
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['reviewText'].tolist(),
    df['label'].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df['label']   # keeps class ratio same in both splits
)

print(f"Train size : {len(train_texts):,}")
print(f"Val size   : {len(val_texts):,}")
print()

# ── 3. TOKENIZER ──────────────────────────────────────────────────
print("Loading tokenizer...")
tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)

# ── 4. PYTORCH DATASET ────────────────────────────────────────────
class ReviewDataset(Dataset):
    def __init__(self, texts, labels):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=MAX_LEN
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx])
                for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

print("Creating datasets...")
train_dataset = ReviewDataset(train_texts, train_labels)
val_dataset   = ReviewDataset(val_texts,   val_labels)

# ── 5. WEIGHTED RANDOM SAMPLER (fix class imbalance) ─────────────
# Count how many samples per class
class_counts = np.bincount(train_labels)
print(f"Class counts in training set:")
for i, count in enumerate(class_counts):
    print(f"  {label_map[i]}: {count:,}")

# Rare class gets higher weight → sampled more often
class_weights  = 1.0 / class_counts
sample_weights = torch.tensor(
    [class_weights[label] for label in train_labels],
    dtype=torch.float
)

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

# ── 6. DATALOADERS ────────────────────────────────────────────────
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler        # sampler replaces shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# ── 7. MODEL ──────────────────────────────────────────────────────
print()
print("Loading DistilBERT model...")
model = DistilBertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3
)
model.to(device)

optimizer = AdamW(model.parameters(), lr=LR)

# ── 8. TRAINING LOOP ──────────────────────────────────────────────
print()
print("="*60)
print("STARTING TRAINING")
print("="*60)

train_losses = []
val_losses   = []

for epoch in range(EPOCHS):
    # ── Train ──
    model.train()
    total_train_loss = 0
    train_bar = tqdm(train_loader, 
                     desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")

    for batch in train_bar:
        optimizer.zero_grad()

        input_ids      = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels         = batch['labels'].to(device)

        outputs = model(input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels)

        loss = outputs.loss
        loss.backward()
        optimizer.step()

        total_train_loss += loss.item()
        train_bar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_train_loss = total_train_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    # ── Validate ──
    model.eval()
    total_val_loss = 0
    val_bar = tqdm(val_loader, 
                   desc=f"Epoch {epoch+1}/{EPOCHS} [Val]  ")

    with torch.no_grad():
        for batch in val_bar:
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels         = batch['labels'].to(device)

            outputs = model(input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels)

            total_val_loss += outputs.loss.item()

    avg_val_loss = total_val_loss / len(val_loader)
    val_losses.append(avg_val_loss)

    print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} "
          f"| Val Loss: {avg_val_loss:.4f}")
    print()

# ── 9. EVALUATION ─────────────────────────────────────────────────
print("="*60)
print("EVALUATING ON VALIDATION SET")
print("="*60)

model.eval()
all_preds  = []
all_labels = []

with torch.no_grad():
    for batch in tqdm(val_loader, desc="Evaluating"):
        input_ids      = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels         = batch['labels'].to(device)

        outputs = model(input_ids=input_ids,
                        attention_mask=attention_mask)

        preds = torch.argmax(outputs.logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

print()
print(classification_report(
    all_labels,
    all_preds,
    target_names=['Negative', 'Neutral', 'Positive']
))

# ── 10. CONFUSION MATRIX ──────────────────────────────────────────
os.makedirs('outputs', exist_ok=True)

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm,
            annot=True,
            fmt='d',
            xticklabels=['Negative', 'Neutral', 'Positive'],
            yticklabels=['Negative', 'Neutral', 'Positive'],
            cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix — Sentiment Classification')
plt.tight_layout()
plt.savefig('outputs/confusion_matrix.png', dpi=150)
plt.show()
print("Confusion matrix saved → outputs/confusion_matrix.png")

# ── 11. TRAINING LOSS CURVE ───────────────────────────────────────
plt.figure(figsize=(8, 5))
plt.plot(range(1, EPOCHS+1), train_losses, 
         marker='o', label='Train Loss', color='blue')
plt.plot(range(1, EPOCHS+1), val_losses,   
         marker='o', label='Val Loss',   color='orange')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training vs Validation Loss')
plt.legend()
plt.tight_layout()
plt.savefig('outputs/loss_curve.png', dpi=150)
plt.show()
print("Loss curve saved → outputs/loss_curve.png")

# ── 12. SAVE MODEL ────────────────────────────────────────────────
os.makedirs(SAVE_PATH, exist_ok=True)
model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)
print()
print(f"Model saved → {SAVE_PATH}/")
print()
print("NEXT STEP: Run python step3_predict.py")