"""Build a local RAG query engine with LlamaIndex and Ollama."""

from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

# Configure local models; ollama.service must already be running.
Settings.llm = Ollama(model="qwen3:1.7b", request_timeout=600)
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")

# Store each HR policy as a document with citation metadata.
hr_docs = [
    "Заявление на отпуск подается через кадровый портал.",
    "Заявку на отпуск согласует руководитель.",
    "Компенсация командировки требует чеков и отчета.",
]
documents = [
    Document(
        text=text,
        metadata={"doc_id": f"hr-0{index + 1}", "department": "HR"},
    )
    for index, text in enumerate(hr_docs)
]

# Build the vector index and retrieve the two most relevant sources.
index = VectorStoreIndex.from_documents(documents)
response = index.as_query_engine(similarity_top_k=2).query("Как запросить отпуск?")

print(response)
print(
    [
        (source.node.metadata.get("doc_id"), source.score)
        for source in response.source_nodes
    ]
)
