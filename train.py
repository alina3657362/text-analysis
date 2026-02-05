# train_models.py
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import joblib
import torch

device = "cuda:0" if torch.cuda.is_available() else "cpu"

model_name = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
targets = ["integrity", "factuality", "truthfulness"]

df = pd.read_parquet("train.parquet")

encoder = SentenceTransformer(model_name, device=device)
texts = df["text"].tolist()
embeddings = encoder.encode(texts, batch_size=32, show_progress_bar=True, device=device)

models = {}
thresholds = {}

for target in targets:
    sub_df = df[[target]].copy()
    sub_df["embedding"] = list(embeddings)

    mask = sub_df[target] != 0.5
    sub_df = sub_df[mask]

    X = np.vstack(sub_df["embedding"].values)
    y = sub_df[target].values.astype(int)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = LogisticRegression(max_iter=2000, class_weight='balanced')
    clf.fit(X_train, y_train)

    proba = clf.predict_proba(X_val)[:, 1]

    best_f1 = 0
    best_threshold = 0.5
    for t in np.arange(0.3, 0.8, 0.05):
        preds_t = (proba > t).astype(int)
        f1 = f1_score(y_val, preds_t)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t

    print(f"{target} best F1: {best_f1:.4f}, optimal threshold: {best_threshold:.2f}")

    thresholds[target] = best_threshold
    models[target] = clf
    joblib.dump(clf, f"{target}_model.pkl")

import json
with open("thresholds.json", "w") as f:
    json.dump(thresholds, f)
