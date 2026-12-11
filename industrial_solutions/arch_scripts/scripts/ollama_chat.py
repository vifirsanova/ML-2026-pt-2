"""Start local Ollama if needed, then send an HR question to its API."""

import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import requests

# The Arch GPU package must provide this command: ollama-cuda, rocm, or vulkan.
ollama_executable = shutil.which("ollama")
assert ollama_executable is not None, (
    "Не найдена команда ollama. Установите Arch-пакет "
    "ollama-cuda / ollama-rocm / ollama-vulkan."
)

# Check whether systemd or another Ollama process already serves the local API.
server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server_socket.settimeout(1)
server_status = server_socket.connect_ex(("127.0.0.1", 11434))
server_socket.close()

# If nothing listens yet, start Ollama as a detached child process.
if server_status != 0:
    log_path = Path(tempfile.gettempdir()) / "ollama-serve.log"
    with log_path.open("w", encoding="utf-8") as server_log:
        subprocess.Popen(
            [ollama_executable, "serve"],
            stdout=server_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    # Wait for the API socket; report the server log path if it never opens.
    for _ in range(60):
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_socket.settimeout(1)
        server_status = server_socket.connect_ex(("127.0.0.1", 11434))
        server_socket.close()
        if server_status == 0:
            break
        time.sleep(1)

    assert (
        server_status == 0
    ), f"Ollama API did not start. Check the server log: {log_path}"

# Download the local LLM and embedding model used by later RAG examples.
subprocess.run([ollama_executable, "pull", "qwen3:1.7b"], check=True)
subprocess.run([ollama_executable, "pull", "nomic-embed-text"], check=True)

# Send one grounded HR question to the local API.
payload = {
    "model": "qwen3:1.7b",
    "messages": [
        {
            "role": "system",
            "content": "Отвечай по источнику кратко и укажи ID документа.",
        },
        {
            "role": "user",
            "content": (
                "Вопрос: Как оформить отпуск?\n"
                "Источник [hr-01]: Заявление подается через кадровый портал."
            ),
        },
    ],
    "stream": False,
    "think": False,
    "options": {"num_predict": 96},
}

response = requests.post(
    "http://127.0.0.1:11434/api/chat",
    json=payload,
    timeout=600,
)
response.raise_for_status()
print("\nВопрос: Как оформить отпуск?")
print("Ответ модели:")
print(response.json()["message"]["content"])

# During model execution, check GPU allocation with: ollama ps
