"""Create local multilingual embeddings and a reproducible top-k ranking."""
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from common import CORPUS

MODEL_ID = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

def main():
    model = SentenceTransformer(MODEL_ID, device=os.getenv("EMBED_DEVICE", "cpu"))
    texts = [d.text for d in CORPUS]
    vectors = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    query = model.encode(["Как оформить отпуск?"], normalize_embeddings=True, convert_to_numpy=True)[0]
    scores = vectors @ query
    for idx in np.argsort(scores)[::-1][:3]:
        print(f"{scores[idx]:.4f}\t{CORPUS[idx].id}\t{CORPUS[idx].text}")
    np.savez("hr_vectors.npz", ids=np.array([d.id for d in CORPUS]), vectors=vectors)

if __name__ == "__main__":
    main()
