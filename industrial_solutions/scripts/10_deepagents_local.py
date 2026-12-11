"""DeepAgents local research agent with a bounded HR-policy search tool."""
from deepagents import create_deep_agent
from langchain_ollama import ChatOllama
from common import CORPUS

def search_hr_policy(query: str) -> str:
    """Return matching policy excerpts with stable source IDs."""
    tokens=set(query.lower().split())
    hits=[d for d in CORPUS if any(t in d.text.lower() for t in tokens)]
    return "\n".join(f"[{d.id}] {d.text}" for d in hits[:3]) or "No matching policy found."

def main():
    agent=create_deep_agent(model=ChatOllama(model="qwen3:4b",temperature=0),
        tools=[search_hr_policy],system_prompt="Search the supplied HR policies and cite source IDs.")
    result=agent.invoke({"messages":[{"role":"user","content":"Найди порядок оформления отпуска."}]})
    print(result["messages"][-1].content)

if __name__ == "__main__":
    main()
