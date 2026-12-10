import os
import json
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

os.makedirs("chroma_store", exist_ok=True) # Keep folder name for consistency
print("Building custom TF-IDF retrieval index...")

# Load data
with open("data/help_center.json", "r") as f:
    docs = json.load(f)

texts = [f"{d['doc_id']}: {d['text']}" for d in docs]
ids = [d["doc_id"] for d in docs]
metadatas = [{"category": d["doc_id"].split("-")[1]} for d in docs]

# TF-IDF Embedding
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(texts).toarray()

# Normalize to unit length (cosine similarity requirement)
norms = np.linalg.norm(tfidf_matrix, axis=1, keepdims=True)
norms[norms == 0] = 1e-9
embeddings = tfidf_matrix / norms

# Save the index to disk
index_data = {
    "vectorizer": vectorizer,
    "embeddings": embeddings,
    "ids": ids,
    "texts": texts,
    "metadatas": metadatas
}
joblib.dump(index_data, "chroma_store/tfidf_index.joblib")

print(f"Index built with {len(texts)} documents and saved to chroma_store/tfidf_index.joblib")