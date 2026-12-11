"""Evaluate whether an HR answer is supported by its retrieved context."""

from openai import OpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

# Ollama exposes an OpenAI-compatible local endpoint without an API key.
client = OpenAI(
    api_key="ollama",
    base_url="http://127.0.0.1:11434/v1",
    timeout=600,
)
judge = llm_factory(
    "qwen3:1.7b",
    provider="openai",
    client=client,
    temperature=0,
    max_tokens=4096,
    reasoning_effort="none",
)
metric = Faithfulness(llm=judge)

# This answer includes an unsupported approval deadline for the judge to detect.
score = metric.score(
    user_input="Как подать заявление на отпуск?",
    response="Заявку подают через кадровый портал и согласуют за один день.",
    retrieved_contexts=["Заявление на отпуск подается через кадровый портал."],
)
print(score.value)
print(score.reason)
