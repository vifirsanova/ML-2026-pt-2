"""Route HR questions through a small LangGraph state machine."""

from typing_extensions import TypedDict
from langgraph.graph import END, START, StateGraph


# The graph carries the question, selected route, and final answer.
class HRState(TypedDict):
    question: str
    route: str
    answer: str


# Choose a route from simple keyword rules for this teaching example.
def classify(state: HRState) -> dict[str, str]:
    question = state["question"].lower()
    if "отпуск" in question:
        route = "leave"
    elif "командиров" in question:
        route = "travel"
    else:
        route = "review"
    return {"route": route}


# Each route returns a concise answer with a source ID where available.
def leave_node(state: HRState) -> dict[str, str]:
    return {"answer": "Подайте заявление через портал. Источник: hr-01."}


def travel_node(state: HRState) -> dict[str, str]:
    return {"answer": "Приложите чеки и отчет. Источник: hr-03."}


def review_node(state: HRState) -> dict[str, str]:
    return {"answer": "Передано кадровому специалисту."}


# Connect the classifier to its matching answer node.
graph = StateGraph(HRState)
graph.add_node("classify", classify)
graph.add_node("leave", leave_node)
graph.add_node("travel", travel_node)
graph.add_node("review", review_node)
graph.add_edge(START, "classify")
graph.add_conditional_edges(
    "classify",
    lambda state: state["route"],
    {"leave": "leave", "travel": "travel", "review": "review"},
)
for node_name in ("leave", "travel", "review"):
    graph.add_edge(node_name, END)

# Compile the graph and run one HR request.
app = graph.compile()
result = app.invoke({"question": "Как оформить отпуск?", "route": "", "answer": ""})
print(result)
