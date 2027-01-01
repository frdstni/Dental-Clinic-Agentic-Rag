"""Plan adaptive ranking on the same filtered candidates as the chat pipeline."""

from dental_rag.application.jina import ClinicRanking
from dental_rag.evaluation.metrics import Case
from dental_rag.ingestion.clinic_terms import split_hours_and_detail
from dental_rag.reranking.base import Reranker
from dental_rag.reranking.online import needs_llm
from dental_rag.retrieval.models import RetrievalResult
from dental_rag.retrieval.pipeline import RetrievalPipeline


class RoutePlan:
    def __init__(self) -> None:
        self.routes: list[str] = []

    def rerank(
        self, query: str, results: list[RetrievalResult], limit: int = 5
    ) -> list[RetrievalResult]:
        self.routes.append("llm" if needs_llm(results) else "jina")
        return results[:limit]


def plan_routes(pipe: RetrievalPipeline, cases: list[Case]) -> dict[str, list[str]]:
    plan = RoutePlan()
    dry_run = RetrievalPipeline(pipe.retriever, ClinicRanking(plan))
    routes = {}
    for case in cases:
        plan.routes = []
        for part in split_hours_and_detail(case.question):
            dry_run.retrieve(part, limit=5)
        routes[case.id] = plan.routes
    return routes


class CappedRanker:
    def __init__(self, provider: Reranker, budget: int) -> None:
        self.provider = provider
        self.budget = budget
        self.calls = 0

    def rerank(
        self, query: str, results: list[RetrievalResult], limit: int = 5
    ) -> list[RetrievalResult]:
        if self.calls >= self.budget:
            raise RuntimeError("Adaptive ranking request budget exhausted")
        self.calls += 1
        return self.provider.rerank(query, results, limit)
