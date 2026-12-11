# Занятие 3 — Arch Linux: тексты в notebook, запуск в скриптах

Notebook содержит объяснения и команды запуска. Python-код для примеров хранится в `scripts/`; отдельные примеры запускаются независимо, без Jupyter и без фонового старта сервера из notebook.

## 1. Установить Ollama в Arch Linux

В системном терминале выберите вариант под свой GPU:

```bash
# NVIDIA
sudo pacman -Syu ollama-cuda

# AMD
sudo pacman -Syu ollama-rocm

# Intel / Vulkan
sudo pacman -Syu ollama-vulkan
```

Скрипт `scripts/ollama_chat.py` сам запустит `ollama serve` в отдельном процессе, если локальный API ещё не работает. Альтернативно можно запустить службу systemd вручную:

```bash
sudo systemctl enable --now ollama.service
```

Перезапустите Jupyter kernel после установки, чтобы он получил обновлённый `PATH`. Скрипт Ollama скачает демонстрационную LLM и embedding-модель при первом запуске. Проверить модели вручную можно так:

```bash
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
ollama list
```

Проверить GPU во время работающего inference: `ollama ps`. Для NVIDIA дополнительно проверьте драйвер командой `nvidia-smi`; для AMD — `rocminfo`.

## 2. Установить llama.cpp для Arch Linux

В системном терминале установите `llama-cpp` и один backend по GPU: `ggml-cuda` (NVIDIA), `ggml-hip` (AMD) или `ggml-vulkan` (Vulkan/Intel). Скрипт llama.cpp скачивает GGUF и запускает inference через `llama-cli`, без API-сервера.

## 3. Запустить пример из notebook

Переходите в каталог `lesson3_industrial_standards_arch_scripts` и устанавливайте только зависимости выбранного примера. Каждой паре script/requirements соответствует один пример:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/ollama.txt
python scripts/ollama_chat.py
```

Для любого другого скрипта замените `ollama` соответствующим именем файла из папки `requirements/`. Не устанавливайте все requirements-файлы в одну среду: у стека есть независимые зависимости и возможны конфликты.

## 3. Скрипты

- `benchmark_metrics.py` — Precision@k, Recall@k, MRR@k.
- `ollama_chat.py` — HTTP API локальной службы Ollama.
- `llama_cpp_chat.py` — скачивает GGUF из Hugging Face в локальный кэш и запускает модель напрямую через `llama-cli`; сервер не нужен.
- `sentence_transformers_search.py` — semantic search на Sentence Transformers.
- `chroma_search.py` — in-memory Chroma collection.
- `qdrant_search.py` — in-memory Qdrant collection.
- `redis_search.py` — Redis Search vector index; требует отдельный Redis Stack с модулем Search на localhost:6379.
- `llamaindex_rag.py` — LlamaIndex + локальные модели Ollama.
- `langchain_ollama.py` — prompt chain на локальной Ollama.
- `langgraph_routing.py` — простая маршрутизация HR-вопросов.
- `deepagents_hr.py` — DeepAgents с локальной моделью и HR lookup tool.
- `ragas_faithfulness.py` — RAGAS Faithfulness с локальной Ollama как judge.

Некоторые примеры скачивают модель Sentence Transformers при первом запуске; после скачивания модель кэшируется. Ollama local API не требует ключа.
