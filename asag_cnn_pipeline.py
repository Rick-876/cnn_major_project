# Step 1 — Load Dataset & Preprocess Text
from datasets import load_dataset
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset, DataLoader
import re

# Load ASAG2024 dataset
# If HuggingFace loading fails, fallback to local train.parquet
try:
    dataset = load_dataset("Meyerger/ASAG2024")
    train_df = dataset["train"].to_pandas()
except Exception:
    train_df = pd.read_parquet("datasets--Meyerger--ASAG2024/snapshots/9a7a179de4e227f5e78625bc9ded2d8761f1ff09/train.parquet")

# Keep relevant columns
train_df = train_df[["question", "reference_answer", "provided_answer", "normalized_grade"]]

# Fill missing text and grade values
train_df = train_df.fillna({"question": "", "reference_answer": "", "provided_answer": "", "normalized_grade": 0.0})

# Combine text for input
train_df["text"] = (
    "Question: " + train_df["question"] + " "
    "Reference: " + train_df["reference_answer"] + " "
    "Student: " + train_df["provided_answer"]
)

# Fill missing grades if any
train_df["normalized_grade"] = train_df["normalized_grade"].fillna(0.0)

# Train/Test Split
train_texts, test_texts, train_labels, test_labels = train_test_split(
    train_df["text"].tolist(),
    train_df["normalized_grade"].tolist(),
    test_size=0.2,
    random_state=42
)

# Save test set to CSV
import csv
with open("test_set.csv", "w", newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(["text", "normalized_grade"])
    for text, label in zip(test_texts, test_labels):
        writer.writerow([text, label])

# Step 2 — Tokenization / Encoding for CNN
from collections import Counter
import numpy as np

def tokenize(text):
    return re.findall(r"\w+", text.lower())

all_texts = train_texts + test_texts
words = [word for text in all_texts for word in tokenize(text)]
vocab = {word: i+1 for i, (word, _) in enumerate(Counter(words).most_common())}  # 0 for padding

vocab_size = len(vocab) + 1
max_len = 100  # max words per input

def encode_text(text):
    tokens = tokenize(text)
    ids = [vocab.get(token, 0) for token in tokens]
    if len(ids) < max_len:
        ids += [0] * (max_len - len(ids))
    else:
        ids = ids[:max_len]
    return ids

train_inputs = [encode_text(text) for text in train_texts]
test_inputs = [encode_text(text) for text in test_texts]

# Step 3 — Create PyTorch Dataset
class ASAGDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = torch.tensor(texts, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]

train_dataset = ASAGDataset(train_inputs, train_labels)
test_dataset = ASAGDataset(test_inputs, test_labels)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32)

# Step 4 — Define CNN Model
import torch.nn as nn
import torch.nn.functional as F

class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, num_filters=100, filter_sizes=[3,4,5], output_dim=1, dropout=0.5):
        super(TextCNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (fs, embed_dim)) for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(filter_sizes), output_dim)

    def forward(self, x):
        x = self.embedding(x)  # [batch, seq_len, embed_dim]
        x = x.unsqueeze(1)  # [batch, 1, seq_len, embed_dim]
        conv_x = [F.relu(conv(x)).squeeze(3) for conv in self.convs]  # list of [batch, num_filters, seq_len-filter+1]
        pooled_x = [F.max_pool1d(c, c.size(2)).squeeze(2) for c in conv_x]  # max over seq_len
        cat = torch.cat(pooled_x, 1)  # [batch, num_filters*len(filter_sizes)]
        cat = self.dropout(cat)
        out = self.fc(cat)
        return out.squeeze(1)  # [batch]

# Step 5 — Initialize Model, Loss, Optimizer
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = TextCNN(vocab_size=vocab_size).to(device)
criterion = nn.MSELoss()  # Regression
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Step 6 — Training Loop
from tqdm import tqdm

epochs = 5

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch_x, batch_y in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1} | Train Loss: {total_loss/len(train_loader):.4f}")

# Step 7 — Evaluation (Regression + QWK)
from sklearn.metrics import mean_squared_error, cohen_kappa_score

model.eval()
preds, trues = [], []

with torch.no_grad():
    for batch_x, batch_y in test_loader:
        batch_x = batch_x.to(device)
        outputs = model(batch_x)
        preds.extend(outputs.cpu().numpy())
        trues.extend(batch_y.numpy())

mse = mean_squared_error(trues, preds)
print("Test MSE:", mse)

# Optional: discretize for QWK
import numpy as np
pred_classes = np.round(np.array(preds) * 3).astype(int)  # assuming normalized grade 0-1
true_classes = np.round(np.array(trues) * 3).astype(int)

qwk = cohen_kappa_score(true_classes, pred_classes, weights="quadratic")
print("Quadratic Weighted Kappa:", qwk)
