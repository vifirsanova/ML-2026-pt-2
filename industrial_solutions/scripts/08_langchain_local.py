"""LangChain prompt + local Ollama chat model."""
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from common import CORPUS

def main():
    prompt=ChatPromptTemplate.from_messages([
        ("system","Answer only from the supplied context. Cite the document id."),
        ("human","Question: {question}\nDocument [{doc_id}]: {context}")])
    chain=prompt | ChatOllama(model="qwen3:4b",temperature=0)
    doc=CORPUS[0]
    result=chain.invoke({"question":"Как запросить отпуск?","doc_id":doc.id,"context":doc.text})
    print(result.content)

if __name__ == "__main__":
    main()
