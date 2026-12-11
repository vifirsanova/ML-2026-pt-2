"""RAGAS Faithfulness evaluation with a local Ollama judge."""
import os
from openai import OpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

def main():
    client=OpenAI(api_key="ollama",base_url=os.getenv("OLLAMA_OPENAI_BASE_URL","http://127.0.0.1:11434/v1"))
    judge=llm_factory(os.getenv("RAGAS_JUDGE_MODEL","mistral"),provider="openai",client=client)
    metric=Faithfulness(llm=judge)
    result=metric.score(user_input="Как подать заявление на отпуск?",
        response="Подайте заявку через портал; согласование всегда занимает один день.",
        retrieved_contexts=["Сотрудник подает заявление на отпуск через кадровый портал."])
    print({"faithfulness":result.value,"reason":result.reason})

if __name__ == "__main__":
    main()
