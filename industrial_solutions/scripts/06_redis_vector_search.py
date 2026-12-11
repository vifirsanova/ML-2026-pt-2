"""Redis Stack vector search with hash records and float32 vectors."""
import os
import numpy as np
import redis
from redis.commands.search.field import TextField, TagField, VectorField
from redis.commands.search.indexDefinition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from sentence_transformers import SentenceTransformer
from common import CORPUS

MODEL_ID = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
INDEX = os.getenv("REDIS_INDEX", "hr_idx")

def main():
    r = redis.Redis.from_url(os.getenv("REDIS_URL", "redis://127.0.0.1:6379"), decode_responses=False)
    r.ping()
    model = SentenceTransformer(MODEL_ID, device="cpu")
    vectors = model.encode([d.text for d in CORPUS], normalize_embeddings=True)
    query_vec = model.encode(["Как оформить отпуск?"], normalize_embeddings=True)[0]
    schema=(TextField("text"),TagField("source"),TagField("department"),
            VectorField("vec","HNSW",{"TYPE":"FLOAT32","DIM":len(vectors[0]),"DISTANCE_METRIC":"COSINE"}))
    try:
        r.ft(INDEX).info()
    except redis.exceptions.ResponseError:
        r.ft(INDEX).create_index(schema,definition=IndexDefinition(prefix=["hr:"],index_type=IndexType.HASH))
    pipe=r.pipeline(transaction=False)
    for d,v in zip(CORPUS,vectors):
        pipe.hset(f"hr:{d.id}",mapping={"text":d.text,"source":d.source,
            "department":d.department,"vec":np.asarray(v,dtype=np.float32).tobytes()})
    pipe.execute()
    query=Query("@department:{HR}=>[KNN 3 @vec $qvec AS distance]").return_field("text").return_field("source").return_field("distance").dialect(2)
    hits=r.ft(INDEX).search(query,query_params={"qvec":np.asarray(query_vec,dtype=np.float32).tobytes()})
    for hit in hits.docs: print(hit.id,hit.source,hit.distance,hit.text)

if __name__ == "__main__":
    main()
