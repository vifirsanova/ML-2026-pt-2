"""LangGraph routing skeleton for HR queries; deterministic policy routing."""
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

class HRState(TypedDict):
    question: str
    route: str
    answer: str
    source_ids: list[str]

def classify(state: HRState):
    text=state["question"].lower()
    if "отпуск" in text: return {"route":"leave"}
    if "командиров" in text: return {"route":"travel"}
    return {"route":"human_review"}

def leave(state: HRState): return {"answer":"См. кадровый портал.","source_ids":["hr-01","hr-02"]}
def travel(state: HRState): return {"answer":"Приложите чеки и отчет.","source_ids":["hr-03"]}
def human_review(state: HRState): return {"answer":"Передать кадровому специалисту.","source_ids":[]}

def build_app():
    graph=StateGraph(HRState)
    graph.add_node("classify",classify);graph.add_node("leave",leave);graph.add_node("travel",travel);graph.add_node("human_review",human_review)
    graph.add_edge(START,"classify")
    graph.add_conditional_edges("classify",lambda state:state["route"],
        {"leave":"leave","travel":"travel","human_review":"human_review"})
    for node in ("leave","travel","human_review"): graph.add_edge(node,END)
    return graph.compile()

if __name__ == "__main__":
    app=build_app()
    print(app.invoke({"question":"Как оформить отпуск?","route":"","answer":"","source_ids":[]}))
