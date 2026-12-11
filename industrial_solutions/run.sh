#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$ROOT_DIR/.venv"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "Existing virtual environment not found: $VENV_DIR" >&2
    exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required and was not found in PATH." >&2
    exit 1
fi

install_arch_package() {
    local package="$1"
    if ! pacman -Q "$package" >/dev/null 2>&1; then
        command -v sudo >/dev/null 2>&1 || {
            echo "sudo is required to install $package." >&2
            exit 1
        }
        sudo pacman -S --needed "$package"
    fi
}

# Install Ollama and its GPU runtime if either is missing.
if ! command -v ollama >/dev/null 2>&1; then
    echo "Choose the Ollama package matching your GPU:"
    echo "  1) NVIDIA CUDA  (ollama-cuda)"
    echo "  2) AMD ROCm     (ollama-rocm)"
    echo "  3) Vulkan       (ollama-vulkan)"
    read -r -p "Selection [1-3]: " ollama_choice
    case "$ollama_choice" in
        1) install_arch_package ollama-cuda ;;
        2) install_arch_package ollama-rocm ;;
        3) install_arch_package ollama-vulkan ;;
        *) echo "Invalid choice." >&2; exit 1 ;;
    esac
fi

# llama-cli is separate from Ollama: install the CLI plus its selected backend.
if ! command -v llama-cli >/dev/null 2>&1; then
    echo "Choose the llama.cpp backend matching your GPU:"
    echo "  1) NVIDIA CUDA  (ggml-cuda)"
    echo "  2) AMD HIP/ROCm (ggml-hip)"
    echo "  3) Vulkan       (ggml-vulkan)"
    echo "  4) CPU only     (no GPU backend)"
    read -r -p "Selection [1-4]: " llama_choice
    install_arch_package llama-cpp
    case "$llama_choice" in
        1) install_arch_package ggml-cuda ;;
        2) install_arch_package ggml-hip ;;
        3) install_arch_package ggml-vulkan ;;
        4) ;;
        *) echo "Invalid choice." >&2; exit 1 ;;
    esac
fi

source "$VENV_DIR/bin/activate"
cd "$ROOT_DIR/arch_scripts"

uv pip install -r requirements/metrics.txt
python scripts/benchmark_metrics.py

uv pip install -r requirements/ollama.txt
python scripts/ollama_chat.py

uv pip install -r requirements/llama_cpp.txt
python scripts/llama_cpp_chat.py

uv pip install -r requirements/embeddings.txt
python scripts/sentence_transformers_search.py

uv pip install -r requirements/chroma.txt
python scripts/chroma_search.py

uv pip install -r requirements/qdrant.txt
python scripts/qdrant_search.py

# Redis vector search needs Redis Stack (RediSearch module), not plain Redis.
if ! command -v docker >/dev/null 2>&1; then
    install_arch_package docker
fi
sudo systemctl enable --now docker.service
if ! sudo docker container inspect lesson-redis-stack >/dev/null 2>&1; then
    sudo docker run -d --name lesson-redis-stack \
        -p 127.0.0.1:6379:6379 \
        redis/redis-stack-server:latest
elif [[ "$(sudo docker inspect -f '{{.State.Running}}' lesson-redis-stack)" != "true" ]]; then
    sudo docker start lesson-redis-stack
fi

uv pip install -r requirements/redis.txt
python scripts/redis_search.py

uv pip install -r requirements/llamaindex.txt
python scripts/llamaindex_rag.py

uv pip install -r requirements/langchain.txt
python scripts/langchain_chat_demo.py

uv pip install -r requirements/langgraph.txt
python scripts/langgraph_routing.py

uv pip install -r requirements/deepagents.txt
python scripts/deepagents_hr.py

uv pip install -r requirements/ragas.txt
python scripts/ragas_faithfulness.py
