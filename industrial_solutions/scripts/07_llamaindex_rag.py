"""LlamaIndex RAG using local Ollama generation and embedding models."""
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from common import CORPUS

LLM_MODEL="qwen3:4b"
EMBED_MODEL="nomic-embed-text"

def main():
    Settings.llm=Ollama(model=LLM_MODEL,request_timeout=120)
    Settings.embed_model=OllamaEmbedding(model_name=EMBED_MODEL)
    docs=[Document(text=d.text,metadata={"doc_id":d.id,"source":d.source,"version":d.version}) for d in CORPUS]
    index=VectorStoreIndex.from_documents(docs)
    response=index.as_query_engine(similarity_top_k=3).query("Какие документы нужны для компенсации командировки?")
    print(response)
    for node in response.source_nodes:
        print("SOURCE",node.metadata.get("doc_id"),node.score)

if __name__ == "__main__":
    main()
