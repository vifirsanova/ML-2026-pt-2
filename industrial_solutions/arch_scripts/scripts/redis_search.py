"""Run vector search against an already running Redis Stack instance."""

import numpy as np
import redis
from redis.commands.search.field import TagField, TextField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from sentence_transformers import SentenceTransformer

# Redis Stack must be running locally with the Search module enabled.
client = redis.Redis.from_url("redis://localhost:6379")
client.ping()

# Encode HR documents and query into the same normalized vector space.
hr_docs = [
    "Заявление на отпуск подается через кадровый портал.",
    "Заявку на отпуск согласует руководитель.",
    "Компенсация командировки требует чеков и отчета.",
]
query = "Как оформить отпуск?"
model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
doc_vectors = model.encode(hr_docs, normalize_embeddings=True)
query_vector = model.encode([query], normalize_embeddings=True)[0]

# Define text, department tag, and FLOAT32 cosine-vector fields.
schema = [
    TextField("text"),
    TagField("department"),
    VectorField(
        "vector",
        "HNSW",
        {
            "TYPE": "FLOAT32",
            "DIM": len(doc_vectors[0]),
            "DISTANCE_METRIC": "COSINE",
        },
    ),
]

# Recreate the index so this standalone example can be run repeatedly.
try:
    client.ft("hr_idx").dropindex()
except redis.exceptions.ResponseError as error:
    if "Unknown Index name" not in str(error):
        raise

# Index HR hashes with the hr: key prefix.
client.ft("hr_idx").create_index(
    schema,
    definition=IndexDefinition(prefix=["hr:"], index_type=IndexType.HASH),
)

# Store each document and its vector as a Redis hash.
for index, (document, vector) in enumerate(zip(hr_docs, doc_vectors)):
    client.hset(
        f"hr:doc-{index}",
        mapping={
            "text": document,
            "department": "HR",
            "vector": np.asarray(vector, dtype=np.float32).tobytes(),
        },
    )

# KNN query filters for the HR department and returns two nearest matches.
knn_query = (
    Query("@department:{HR}=>[KNN 2 @vector $query_vector AS score]")
    .return_field("text")
    .return_field("score")
    .dialect(2)
)
query_vector_bytes = np.asarray(query_vector, dtype=np.float32).tobytes()
results = client.ft("hr_idx").search(
    knn_query,
    query_params={"query_vector": query_vector_bytes},
)

for result in results.docs:
    print(result.text, result.score)
