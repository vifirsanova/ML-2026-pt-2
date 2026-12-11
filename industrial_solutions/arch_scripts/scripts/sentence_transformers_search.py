"""Rank HR policy documents by multilingual embedding similarity."""

from sentence_transformers import SentenceTransformer

# HR-документы — корпус, по которому выполняем поиск.
hr_docs = [
    "Заявление на отпуск подается через кадровый портал.",
    "Заявку на отпуск согласует руководитель.",
    "Компенсация командировки требует чеков и отчета.",
]

# Запрос сформулирован иначе, чем текст документа.
query = "Как оформить отпуск?"

# Модель кодирует документы и вопрос vectors одинаковой размерности.
model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
doc_vectors = model.encode(hr_docs, normalize_embeddings=True)
query_vector = model.encode([query], normalize_embeddings=True)[0]

# Для нормализованных vectors dot product равен cosine similarity.
scores = doc_vectors @ query_vector
ranked_results = sorted(
    zip(scores.tolist(), hr_docs),
    reverse=True,
)

for score, document in ranked_results:
    print(f"{score:.3f} — {document}")
