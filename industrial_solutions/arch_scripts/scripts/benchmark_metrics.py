"""HR retrieval metrics: Precision@k, Recall@k and MRR@k."""

import numpy as np

# qrels задаёт gold-документы для каждого тестового запроса.
qrels = {
    "leave": {"hr-01", "hr-02"},
    "travel": {"hr-03"},
}

# runs содержит результаты поиска в порядке убывания релевантности.
runs = {
    "leave": ["hr-01", "hr-04", "hr-02"],
    "travel": ["hr-04", "hr-03", "hr-02"],
}

# Оцениваем только первые три результата.
k = 3
precision_at_k = []
recall_at_k = []
reciprocal_ranks = []

# Считаем метрики отдельно для каждого запроса.
for query, relevant_docs in qrels.items():
    # Обрезаем выдачу до top-k.
    ranked_docs = runs[query][:k]

    # Сохраняем позиции документов из gold-набора.
    relevant_ranks = [
        rank
        for rank, doc_id in enumerate(ranked_docs, start=1)
        if doc_id in relevant_docs
    ]

    precision_at_k.append(len(relevant_ranks) / k)
    recall_at_k.append(len(relevant_ranks) / len(relevant_docs))
    reciprocal_ranks.append(1 / relevant_ranks[0] if relevant_ranks else 0.0)

# Показываем средние значения по всем запросам.
print(
    {
        "precision@3": float(np.mean(precision_at_k)),
        "recall@3": float(np.mean(recall_at_k)),
        "mrr@3": float(np.mean(reciprocal_ranks)),
    }
)
