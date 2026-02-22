"""
backend.py
FastAPI backend for the ASAG CNN grading system.
Exposes POST /predict — accepts a question + student answer,
returns predicted score, confidence, and AI feedback.

Run with:
    C:/Users/fsmith/Documents/cnn_project/.venv/Scripts/uvicorn backend:app --reload --port 8000
"""

import re
import os
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter
from sklearn.model_selection import train_test_split
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Config (must match training) ───────────────────────────────────────────────
FULL_DATA    = os.path.join(os.path.dirname(__file__), "asag2024_all.csv")
MODEL_FILE   = os.path.join(os.path.dirname(__file__), "textcnn_model.pth")
MAX_LEN      = 100
EMBED_DIM    = 300
NUM_FILTERS  = 128
FILTER_SIZES = [2, 3, 4, 5]
RANDOM_SEED  = 42

# ── Build vocabulary (same procedure as training) ──────────────────────────────
print("Loading dataset and building vocabulary…")
df = pd.read_csv(FULL_DATA)
df.columns = ["question", "provided_answer", "reference_answer", "normalized_grade"]
df = df.fillna({"question": "", "reference_answer": "", "provided_answer": "", "normalized_grade": 0.0})
df["text"] = (
    "Question: " + df["question"] + " "
    "Reference: " + df["reference_answer"] + " "
    "Student: " + df["provided_answer"]
)

def tokenize(text: str):
    return re.findall(r"\w+", text.lower())

all_words  = [w for t in df["text"] for w in tokenize(t)]
vocab      = {w: i + 1 for i, (w, _) in enumerate(Counter(all_words).most_common())}
vocab_size = len(vocab) + 1
print(f"Vocabulary size: {vocab_size}")

def encode_text(text: str):
    ids = [vocab.get(tok, 0) for tok in tokenize(text)]
    ids = ids[:MAX_LEN] if len(ids) >= MAX_LEN else ids + [0] * (MAX_LEN - len(ids))
    return ids

# ── Model definition ───────────────────────────────────────────────────────────
class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=EMBED_DIM, num_filters=NUM_FILTERS,
                 filter_sizes=FILTER_SIZES, output_dim=1, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (fs, embed_dim)) for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(filter_sizes), output_dim)

    def forward(self, x):
        x = self.embedding(x)
        x = x.unsqueeze(1)
        conv_x = [F.relu(conv(x)).squeeze(3) for conv in self.convs]
        pooled = [F.max_pool1d(c, c.size(2)).squeeze(2) for c in conv_x]
        return self.fc(self.dropout(torch.cat(pooled, 1))).squeeze(1)

# ── Load model ─────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = TextCNN(vocab_size=vocab_size).to(device)
model.load_state_dict(torch.load(MODEL_FILE, map_location=device))
model.eval()
print(f"Model loaded from {MODEL_FILE} on {device}")

# ── Feedback templates ─────────────────────────────────────────────────────────
FEEDBACK = {
    "high": [
        "Your answer demonstrates a strong understanding of the concept. Key terms and ideas are well addressed.",
        "Excellent response. You have clearly explained the core idea with accurate details.",
        "Well done! Your answer covers the main points accurately and concisely.",
    ],
    "mid": [
        "Your answer shows some understanding but is missing key details. Try to expand on the core concept.",
        "Partially correct. Consider including more specific terminology or examples.",
        "Good start, but your answer could be more precise. Review the reference material for additional detail.",
    ],
    "low": [
        "Your answer does not address the question adequately. Please review the topic and try again.",
        "The response lacks key concepts required for this question. Consider revising your understanding.",
        "Insufficient detail. Try to address the specific mechanisms or processes asked about.",
    ],
}

def get_feedback(score_norm: float, question: str) -> str:
    import hashlib
    # deterministic selection based on question text so same question → same feedback
    idx = int(hashlib.md5(question.encode()).hexdigest(), 16) % 3
    if score_norm >= 0.67:
        return FEEDBACK["high"][idx]
    elif score_norm >= 0.33:
        return FEEDBACK["mid"][idx]
    else:
        return FEEDBACK["low"][idx]

# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(title="ASAG CNN Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # allow React dev server at any port
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictRequest(BaseModel):
    question: str
    answer: str

class PredictResponse(BaseModel):
    score: float
    confidence: float
    feedback: str

@app.get("/")
def root():
    return {"status": "ASAG backend running", "endpoint": "POST /predict"}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    # Build combined text the same way as training
    combined = (
        f"Question: {req.question} "
        f"Reference:  "          # no reference at inference time — blank
        f"Student: {req.answer}"
    )
    input_ids = torch.tensor([encode_text(combined)], dtype=torch.long).to(device)

    with torch.no_grad():
        raw_output = model(input_ids)          # shape [1]

    score_norm = float(torch.clamp(raw_output, 0.0, 1.0).item())

    # Derive a confidence score from how far the prediction is from 0.5
    # (a score near 0 or 1 is more certain than one near 0.5)
    confidence = round(0.5 + abs(score_norm - 0.5), 3)
    confidence = min(confidence, 0.99)

    # Round to nearest 0.5 for display (half-mark grading)
    score_display = round(score_norm * 2) / 2

    feedback = get_feedback(score_norm, req.question)

    return PredictResponse(
        score=score_display,
        confidence=confidence,
        feedback=feedback,
    )
