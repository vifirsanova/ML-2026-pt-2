"""Shared, deterministic fixture data for the industrial standards lesson."""
from dataclasses import dataclass
from typing import List

@dataclass(frozen=True)
class Document:
    id: str
    text: str
    source: str
    version: str
    department: str = "HR"

CORPUS: List[Document] = [
    Document("hr-01", "Сотрудник подает заявление на отпуск через кадровый портал.", "hr-handbook", "2026-01"),
    Document("hr-02", "Заявку на отпуск согласует руководитель подразделения.", "hr-handbook", "2026-01"),
    Document("hr-03", "Для компенсации командировки приложите чеки и отчет.", "travel-policy", "2026-02"),
    Document("hr-04", "Запрос справки о доходах направляется в кадровую службу.", "hr-handbook", "2026-03"),
]

def records():
    return [d.__dict__.copy() for d in CORPUS]
