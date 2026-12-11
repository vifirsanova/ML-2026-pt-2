# Run in a Google Colab cell. Local model use does not require an API key.
# First install Ollama in the runtime and start `ollama serve`, then pull qwen3:1.7b.
import requests
payload={"model":"qwen3:1.7b","messages":[{"role":"user","content":"Источник: Заявление на отпуск подается через кадровый портал. Как запросить отпуск?"}],"stream":False}
response=requests.post("http://127.0.0.1:11434/api/chat",json=payload,timeout=120)
response.raise_for_status()
print(response.json()["message"]["content"])
