"""Local Ollama API call with configurable endpoint, model, timeout and errors."""
import logging, os, requests
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("ollama-demo")
BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")

def main():
    payload = {"model": MODEL, "prompt": "Как подать заявление на отпуск? Ответь кратко.", "stream": False}
    try:
        response = requests.post(f"{BASE_URL}/api/generate", json=payload, timeout=(5, 120))
        response.raise_for_status()
    except requests.RequestException as exc:
        raise SystemExit(f"Ollama API недоступен: {exc}. Запустите Ollama и загрузите {MODEL}.")
    data = response.json()
    print(data["response"])
    print("model=", data.get("model"), "duration_ns=", data.get("total_duration"))

if __name__ == "__main__":
    main()
