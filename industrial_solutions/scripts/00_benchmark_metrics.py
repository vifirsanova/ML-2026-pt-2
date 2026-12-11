"""Compute retrieval metrics on a tiny labeled HR set."""
from statistics import mean
from common import CORPUS

QRELS = {"leave": {"hr-01", "hr-02"}, "travel": {"hr-03"}, "income": {"hr-04"}}
RUNS = {"leave": ["hr-01", "hr-04", "hr-02"],
        "travel": ["hr-04", "hr-03", "hr-02"],
        "income": ["hr-04", "hr-01", "hr-03"]}

def score(qrels, runs, k=3):
    p, r, rr = [], [], []
    for query, relevant in qrels.items():
        ranked = runs[query][:k]
        hits = [i + 1 for i, doc_id in enumerate(ranked) if doc_id in relevant]
        p.append(len(hits) / k)
        r.append(len(hits) / len(relevant))
        rr.append(1 / hits[0] if hits else 0.0)
    return {f"precision@{k}": mean(p), f"recall@{k}": mean(r), f"mrr@{k}": mean(rr)}

if __name__ == "__main__":
    print("n_docs:", len(CORPUS))
    print(score(QRELS, RUNS, k=3))
