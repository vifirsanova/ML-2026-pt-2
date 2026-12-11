import numpy as np
qrels={"leave":{"hr-01","hr-02"},"travel":{"hr-03"}}
runs={"leave":["hr-01","hr-04","hr-02"],"travel":["hr-04","hr-03","hr-02"]}
k=3
precision=[]; recall=[]; reciprocal_rank=[]
for query,relevant in qrels.items():
    ranked=runs[query][:k]
    ranks=[i+1 for i,doc in enumerate(ranked) if doc in relevant]
    precision.append(len(ranks)/k)
    recall.append(len(ranks)/len(relevant))
    reciprocal_rank.append(1/ranks[0] if ranks else 0.0)
print({"precision@3":float(np.mean(precision)),"recall@3":float(np.mean(recall)),"mrr@3":float(np.mean(reciprocal_rank))})
