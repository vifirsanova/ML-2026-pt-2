# Lesson 3 — Industrial Standards Toolkit

Standalone Python scripts corresponding to the library examples in the notebook. Each script is intended to be launched independently. The examples use local inference and local storage; hosted paid model APIs are not required.

## Requirements and setup

- Recommended: Python 3.11+ (DeepAgents may require it; verify current package metadata).
- Install Python packages:
  ```bash
  python -m venv .venv
  source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
  python -m pip install -r requirements.txt
  ```
- Local Ollama examples:
  - Install Ollama: https://ollama.com/download
  - `ollama pull qwen3:4b`
  - `ollama pull nomic-embed-text`
  - `ollama pull mistral` for RAGAS local judge.
- llama.cpp example:
  - Build/install llama.cpp and get a compatible GGUF model.
  - Start server: `llama-server -m ./model.gguf --host 127.0.0.1 --port 8080`
- Redis example:
  - Run Redis Stack: `docker run -d --name redis-stack -p 6379:6379 redis/redis-stack:latest`
- Chroma and Qdrant local mode create local data files/directories. The scripts write to `./data/`.
- No API keys are needed for local inference. Optional hosted API docs/keys are linked in the notebook; they are not used by these scripts.

## Scripts

Run each from this directory:

| Script | What it demonstrates | Local dependency |
|---|---|---|
| `00_benchmark_metrics.py` | Precision@k, Recall@k, MRR@k on a labeled set | None |
| `01_ollama_api.py` | Native HTTP request, timeout, response metadata | Ollama + `qwen3:4b` |
| `02_llamacpp_api.py` | OpenAI-compatible local server client | llama.cpp server |
| `03_sentence_transformers.py` | CPU embeddings and top-k ranking | Hugging Face model download |
| `04_chroma_store.py` | Persistent Chroma collection, metadata filter | Local filesystem |
| `05_qdrant_store.py` | Persistent Qdrant local mode and payload filter | Local filesystem |
| `06_redis_vector_search.py` | Redis Search HNSW index and KNN query | Redis Stack |
| `07_llamaindex_rag.py` | Local LlamaIndex RAG with source nodes | Ollama + qwen3 + nomic embed |
| `08_langchain_local.py` | Prompt chain with local ChatOllama | Ollama + qwen3 |
| `09_langgraph_workflow.py` | Typed state and conditional routing | None |
| `10_deepagents_local.py` | Local tool-using DeepAgent | Ollama + tool-calling model |
| `11_ragas_local.py` | Faithfulness evaluation with local judge | Ollama + mistral |

Configuration is through environment variables where appropriate (`OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `LLAMACPP_BASE_URL`, `EMBED_MODEL`, `CHROMA_PATH`, `QDRANT_PATH`, `REDIS_URL`). Scripts log concise failures or raise a service/validation error; they do not silently replace a failed API call with mock output.

## Assignments

The detailed assignment remains in the Colab/Jupyter notebook. The shared theme is a small HR policy assistant. For each library task, extend its starter example and consult the linked official documentation. Typical extensions include:

- Add department/date metadata and filter to currently active HR policies.
- Add source IDs and evaluate Recall@3 / MRR@3 against a small gold set.
- Add LangGraph checkpointing and thread IDs.
- Add a DeepAgents subagent or filesystem backend.
- Add a Redis hybrid query or RAGAS custom metric.

## Documentation references

- Ollama API: https://docs.ollama.com/api
- llama.cpp server: https://github.com/ggml-org/llama.cpp/tree/master/tools/server
- LlamaIndex: https://developers.llamaindex.ai/python/framework/
- Sentence Transformers: https://sbert.net/docs/quickstart.html
- Chroma: https://docs.trychroma.com/
- Qdrant: https://qdrant.tech/documentation/
- Redis vector search: https://redis.io/docs/latest/develop/clients/redis-py/vecsearch/
- LangChain: https://docs.langchain.com/oss/python/langchain/overview
- LangGraph: https://docs.langchain.com/oss/python/langgraph/quickstart
- DeepAgents: https://docs.langchain.com/oss/python/deepagents/quickstart
- RAGAS: https://docs.ragas.io/en/stable/
