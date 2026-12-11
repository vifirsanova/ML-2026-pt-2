"""Store HR policy embeddings in an in-memory Chroma collection."""

import chromadb
from sentence_transformers import SentenceTransformer

# HR-политики образуют небольшой демонстрационный корпус.
hr_docs = [
    "Заявление на отпуск подается через кадровый портал.",
    "Заявку на отпуск согласует руководитель.",
    "Компенсация командировки требует чеков и отчета.",
]
doc_ids = ["hr-01", "hr-02", "hr-03"]
query = "Как оформить отпуск?"

# Та же embedding-модель кодирует документы и вопрос.
model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
doc_vectors = model.encode(hr_docs, normalize_embeddings=True)
query_vector = model.encode([query], normalize_embeddings=True)[0]

# EphemeralClient хранит коллекцию в памяти до завершения процесса.
client = chromadb.EphemeralClient()
collection = client.get_or_create_collection("hr_policies")

# Записываем IDs, тексты, версии документов и готовые embeddings.
collection.add(
    ids=doc_ids,
    documents=hr_docs,
    metadatas=[
        {"department": "HR", "version": "2026-01"},
        {"department": "HR", "version": "2026-01"},
        {"department": "HR", "version": "2026-02"},
    ],
    embeddings=doc_vectors.tolist(),
)

# Запрашиваем два ближайших документа к embedding вопроса.
results = collection.query(
    query_embeddings=[query_vector.tolist()],
    n_results=2,
)

for doc_id, document in zip(results["ids"][0], results["documents"][0]):
    print(f"{doc_id}: {document}")
