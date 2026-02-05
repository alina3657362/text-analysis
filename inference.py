# predict_submission.py
import pandas as pd
import joblib
from sentence_transformers import SentenceTransformer
import numpy as np
import json

model_name = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
targets = ["integrity", "factuality", "truthfulness"]

df = pd.read_parquet("test.parquet")
encoder = SentenceTransformer(model_name)
embeddings = encoder.encode(df["text"].tolist(), batch_size=32, show_progress_bar=True)

sample = pd.read_csv("sample_submission.csv")
submission = pd.DataFrame()
submission["uuid"] = sample["uuid"]

with open("thresholds.json", "r") as f:
    thresholds = json.load(f)

for target in targets:
    clf = joblib.load(f"{target}_model.pkl")
    proba = clf.predict_proba(embeddings)[:, 1]
    submission[target] = (proba > thresholds[target]).astype(int)

submission.to_csv("submission.csv", index=False)
