"""Persistent Chroma collection with explicit embeddings and source metadata."""
import os
import chromadb
from sentence_transformers import SentenceTransformer
from common import CORPUS

MODEL_ID = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
DB_PATH = os.getenv("CHROMA_PATH", "./data/chroma")
COLLECTION = os.getenv("CHROMA_COLLECTION", "hr_policies")

def main():
    model = SentenceTransformer(MODEL_ID, device="cpu")
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(COLLECTION)
    vectors = model.encode([d.text for d in CORPUS], normalize_embeddings=True).tolist()
    collection.upsert(ids=[d.id for d in CORPUS], documents=[d.text for d in CORPUS],
        metadatas=[{"source":d.source,"version":d.version,"department":d.department} for d in CORPUS],
        embeddings=vectors)
    q = model.encode(["Как оформить отпуск?"], normalize_embeddings=True)[0].tolist()
    result = collection.query(query_embeddings=[q], n_results=3,
        where={"department":"HR"}, include=["documents","metadatas","distances"])
    for doc_id, text, meta, distance in zip(result["ids"][0], result["documents"][0],
                                             result["metadatas"][0], result["distances"][0]):
        print(doc_id, round(distance,4), meta, text)

if __name__ == "__main__":
    main()
