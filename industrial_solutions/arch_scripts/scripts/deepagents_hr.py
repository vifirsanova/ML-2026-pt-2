"""Give a local DeepAgent a small HR-policy lookup tool."""

from deepagents import create_deep_agent
from langchain_ollama import ChatOllama

# This tiny in-memory collection is the agent's source of HR information.
hr_docs = {
    "hr-01": "Заявление на отпуск подается через кадровый портал.",
    "hr-02": "Заявку на отпуск согласует руководитель.",
    "hr-03": "Компенсация командировки требует чеков и отчета.",
}


# The agent can call this tool to inspect the available policy excerpts.
def search_hr(query: str) -> str:
    """Find HR policy excerpts that contain words from the query."""
    query_words = query.lower().split()
    matches = [
        f"[{doc_id}] {text}"
        for doc_id, text in hr_docs.items()
        if any(word in text.lower() for word in query_words)
    ]
    return "\n".join(matches)


# Use the local model; the systemd Ollama service must be running.
agent = create_deep_agent(
    model=ChatOllama(
        model="qwen3:1.7b",
        temperature=0,
        timeout=600,
    ),
    tools=[search_hr],
    system_prompt="Ищи в HR-правилах и цитируй ID документа.",
)

# The agent decides when to call the HR lookup tool.
result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Найди порядок подачи заявления на отпуск.",
            }
        ]
    }
)
print(result["messages"][-1].content)
