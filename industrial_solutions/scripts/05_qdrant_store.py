"""Persistent local Qdrant collection, payload and filtered nearest-neighbor query."""
import os
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from common import CORPUS

MODEL_ID = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
PATH = os.getenv("QDRANT_PATH", "./data/qdrant")
COLLECTION = os.getenv("QDRANT_COLLECTION", "hr_policies")

def main():
    embedder = SentenceTransformer(MODEL_ID, device="cpu")
    vectors = embedder.encode([d.text for d in CORPUS], normalize_embeddings=True)
    query = embedder.encode(["Как оформить отпуск?"], normalize_embeddings=True)[0]
    client = QdrantClient(path=PATH)
    if not client.collection_exists(COLLECTION):
        client.create_collection(COLLECTION, vectors_config=models.VectorParams(
            size=len(vectors[0]), distance=models.Distance.COSINE))
    client.upsert(COLLECTION, points=[models.PointStruct(id=i+1, vector=v.tolist(),
        payload={"doc_id":d.id,"text":d.text,"source":d.source,"department":d.department,"version":d.version})
        for i,(d,v) in enumerate(zip(CORPUS,vectors))])
    result = client.query_points(COLLECTION, query=query.tolist(), limit=3,
        query_filter=models.Filter(must=[models.FieldCondition(key="department",match=models.MatchValue(value="HR"))]))
    for point in result.points:
        print(point.payload["doc_id"], round(point.score,4), point.payload["text"])
    client.close()

if __name__ == "__main__":
    main()
