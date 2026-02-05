import pandas as pd
import joblib
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
TARGETS = ["integrity", "factuality", "truthfulness"]

df = pd.read_parquet("test.parquet")
sample = pd.read_csv("sample_submission.csv")

encoder = SentenceTransformer(MODEL_NAME)
embeddings = encoder.encode(df["text"].tolist(), batch_size=32, show_progress_bar=True)

submission = pd.DataFrame()
submission["uuid"] = sample["uuid"].values

for target in TARGETS:
    clf = joblib.load(f"{target}_model.pkl")
    submission[target] = clf.predict(embeddings)

submission.to_csv("submission.csv", index=False)
