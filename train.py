import pandas as pd
import numpy as np
import joblib
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
TARGETS = ["integrity", "factuality", "truthfulness"]
RANDOM_STATE = 42

df = pd.read_parquet("train.parquet")

encoder = SentenceTransformer(MODEL_NAME)
embeddings = encoder.encode(df["text"].tolist(), batch_size=32, show_progress_bar=True)

for target in TARGETS:
    mask = df[target] != 0.5
    X = embeddings[mask]
    y = df.loc[mask, target].astype(int).values

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])

    clf.fit(X_train, y_train)
    preds = clf.predict(X_val)
    f1 = f1_score(y_val, preds)
    print(f"{target} F1: {f1:.4f}")
    joblib.dump(clf, f"{target}_model.pkl")
