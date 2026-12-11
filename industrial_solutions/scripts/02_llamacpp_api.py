"""Call a local llama.cpp OpenAI-compatible server."""
import os
from openai import OpenAI

client = OpenAI(
    base_url=os.getenv("LLAMACPP_BASE_URL", "http://127.0.0.1:8080/v1"),
    api_key=os.getenv("LLAMACPP_API_KEY", "local"),
    timeout=float(os.getenv("LLAMACPP_TIMEOUT", "120")),
    max_retries=1,
)

def main():
    response = client.chat.completions.create(
        model=os.getenv("LLAMACPP_MODEL", "local-model"),
        messages=[{"role":"user", "content":"Какие документы приложить к отчету о командировке? Ответь кратко."}],
        temperature=0,
    )
    print(response.choices[0].message.content)

if __name__ == "__main__":
    main()
