# Занятие по индустриальным решениям — материалы

## Arch Linux: объяснения + запускаемые скрипты

- `lesson3_industrial_standards_arch.ipynb` — текстовый notebook: понятия, сценарии, объяснения библиотек, мини-задания и ссылки. В нём нет запускаемых Python-ячеек.
- `arch_scripts/scripts/` — запускаемые примеры с поясняющими комментариями.
- `arch_scripts/requirements/` — отдельный dependency-файл на каждый пример. Устанавливайте только выбранный файл, чтобы не собирать все зависимости в одну среду.
- `arch_scripts/README.md` — установка Ollama в Arch, порядок запуска служб и команды для скриптов.

Для последовательной установки requirements и запуска всех примеров используйте `./run.sh` из корня распакованного архива. Скрипт использует уже существующий `.venv` и не создаёт новый. Если Ollama ещё не установлен, `run.sh` предложит выбрать GPU backend и установит соответствующий Arch-пакет через `sudo pacman -S --needed` (`ollama-cuda`, `ollama-rocm` или `ollama-vulkan`). Для примера llama.cpp скрипт отдельно установит `llama-cpp` и предложит backend `ggml-cuda`, `ggml-hip`, `ggml-vulkan` или CPU-only. Затем Если Ollama ещё не установлен, `run.sh` предложит выбрать GPU backend и установит соответствующий Arch-пакет через `sudo pacman -S --needed` (`ollama-cuda`, `ollama-rocm` или `ollama-vulkan`). Для примера llama.cpp скрипт отдельно установит `llama-cpp` и предложит backend `ggml-cuda`, `ggml-hip`, `ggml-vulkan` или CPU-only. Затем Ollama-скрипт поднимает локальный сервер при необходимости и скачивает обе модели, используемые примерами.

Пример ручного запуска из каталога `arch_scripts`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/ollama.txt
python scripts/ollama_chat.py
```

Ollama/Redis и llama.cpp server запускаются отдельно как системный сервис/процесс; notebook их не стартует в фоне.

## Прочие материалы

