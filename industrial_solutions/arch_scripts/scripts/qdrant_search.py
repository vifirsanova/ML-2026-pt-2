"""Store and query HR policy embeddings with local Qdrant mode."""

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

# HR-политики и запрос для демонстрации semantic search.
hr_docs = [
    "Заявление на отпуск подается через кадровый портал.",
    "Заявку на отпуск согласует руководитель.",
    "Компенсация командировки требует чеков и отчета.",
]
query = "Как оформить отпуск?"

# Кодируем тексты одной моделью и нормализуем vectors.
model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
doc_vectors = model.encode(hr_docs, normalize_embeddings=True)
query_vector = model.encode([query], normalize_embeddings=True)[0]

# In-memory Qdrant не требует отдельного сервера.
client = QdrantClient(":memory:")
client.create_collection(
    collection_name="hr_policies",
    vectors_config=models.VectorParams(
        size=len(doc_vectors[0]),
        distance=models.Distance.COSINE,
    ),
)

# Каждая точка содержит vector и payload для последующей цитаты.
client.upsert(
    collection_name="hr_policies",
    points=[
        models.PointStruct(
            id=index + 1,
            vector=vector.tolist(),
            payload={
                "doc_id": f"hr-0{index + 1}",
                "text": document,
                "department": "HR",
            },
        )
        for index, (document, vector) in enumerate(zip(hr_docs, doc_vectors))
    ],
)

# Возвращаем два ближайших документа к embedding вопроса.
hits = client.query_points(
    collection_name="hr_policies",
    query=query_vector.tolist(),
    limit=2,
).points

for hit in hits:
    print(hit.payload["doc_id"], round(hit.score, 3), hit.payload["text"])
