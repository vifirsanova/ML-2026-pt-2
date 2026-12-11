"""Format an HR question with LangChain and send it to local Ollama."""

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

# The prompt keeps the instruction, user question, and cited context separate.
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Отвечай по фрагменту и укажи ID источника."),
        ("human", "Вопрос: {question}\nИсточник [{doc_id}]: {context}"),
    ]
)

# The pipe operator connects the prompt template to a local chat model.
chain = prompt | ChatOllama(
    model="qwen3:1.7b",
    temperature=0,
    timeout=600,
)

# invoke fills in the template values and makes one model request.
answer = chain.invoke(
    {
        "question": "Как подать заявление на отпуск?",
        "doc_id": "hr-01",
        "context": "Заявление на отпуск подается через кадровый портал.",
    }
)
print(answer.content)
