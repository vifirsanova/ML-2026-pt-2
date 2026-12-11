"""Download a GGUF model locally and run it directly with llama-cli."""

import shutil
import subprocess

from huggingface_hub import hf_hub_download

# Download a small Q4 GGUF file into the Hugging Face local cache.
model_path = hf_hub_download(
    repo_id="bartowski/Qwen2.5-0.5B-Instruct-GGUF",
    filename="Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
)

# llama-cli is provided by the Arch llama-cpp package and selected GPU backend.
llama_cli = shutil.which("llama-cli")
assert llama_cli is not None, (
    "Не найдена команда llama-cli. Установите llama-cpp и GPU backend "
    "из предыдущих инструкций."
)

# Run local inference directly; this does not start llama-server or use an API.
subprocess.run(
    [
        llama_cli,
        "-m",
        model_path,
        "--jinja",
        "--single-turn",
        "--system-prompt",
        "Отвечай по HR-источнику кратко и укажи ID документа.",
        "--prompt",
        "Как запросить отпуск? Источник [hr-01]: "
        "Заявление подается через кадровый портал.",
        "-n",
        "128",
    ],
    check=True,
)
