import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import ceil
from statistics import fmean
from time import perf_counter
from typing import Annotated, Self

from openai import APIConnectionError, APIStatusError
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, model_validator

from dental_rag.agent.answer import AnswerGenerator
from dental_rag.application.rag_service import RagService
from dental_rag.retrieval.models import RetrievalResult

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_LETTERS = str.maketrans("يك۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "یک01234567890123456789", "ـ")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_LETTERS).casefold()
    text = re.sub(r"[\u064b-\u065f\u0670]", "", text)
    return " ".join(re.findall(r"\w+", text))


def contains(text: str, phrase: str) -> bool:
    return f" {normalize(phrase)} " in f" {normalize(text)} "


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    source: Text
    phrase: Text

    def matches(self, item: RetrievalResult) -> bool:
        content = item.payload.get("content")
        return (
            self.source == item.payload.get("source")
            and isinstance(content, str)
            and contains(content, self.phrase)
        )


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: Text
    question: Text
    evidence: list[Evidence]
    answer_terms: list[Text] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_labels(self) -> Self:
        if bool(self.evidence) != bool(self.answer_terms):
            raise ValueError("Supply answer_terms exactly for cases with evidence")
        if len(set(self.evidence)) != len(self.evidence):
            raise ValueError("Duplicate evidence")
        if any(not normalize(t) for t in self.answer_terms + [e.phrase for e in self.evidence]):
            raise ValueError("Labels must include words or numbers")
        return self


def parse_cases(data: bytes) -> list[Case]:
    cases = TypeAdapter(list[Case]).validate_json(data)
    if not cases or len({c.id for c in cases}) != len(cases):
        raise ValueError("Expected a nonempty list of cases with unique IDs")
    return cases


@dataclass
class Result:
    id: str
    accepted: bool
    sources: list[str]
    relevant_ranks: list[int]
    evidence_count: int
    matched_count: int
    retrieval_ms: float
    generation_ms: float | None = None
    answer_terms_passed: bool | None = None
    generation_error: str | None = None
    complete_at_rank: int | None = None

    @property
    def retrieval_failure(self) -> str | None:
        if self.accepted and not self.evidence_count:
            return "accepted_without_evidence"
        if not self.accepted and self.evidence_count:
            return "rejected_answerable"
        if self.matched_count < self.evidence_count:
            return "missing_evidence"
        return None

    @property
    def failure(self) -> str | None:
        if failure := self.retrieval_failure:
            return failure
        if self.generation_error is not None:
            return "generation_unavailable"
        if self.answer_terms_passed is False:
            return "missing_answer_terms"
        return None

    @property
    def passed(self) -> bool:
        return self.failure is None


def evaluate(
    case: Case,
    service: RagService,
    k: int,
    *,
    generator: AnswerGenerator | None = None,
    refine: bool = False,
    observe: Callable[[Case, Sequence[RetrievalResult]], None] | None = None,
) -> Result:
    if k < 1:
        raise ValueError("k must be positive")
    retrieve = service.retrieve_with_refinement if refine else service.retrieve_with_quality
    start = perf_counter()
    context = retrieve(case.question, limit=k)
    retrieval_ms = (perf_counter() - start) * 1000
    # Query expansion can return more than k chunks. Evaluate a single ranked prefix.
    items = context.results[:k]
    if observe is not None:
        observe(case, items)
    quality = context.quality
    if len(context.results) > k:
        quality = service.quality_checker.check(items)
    passages = [
        text
        for item in items
        if isinstance(text := item.payload.get("content"), str) and text.strip()
    ]
    ranks: list[int] = []
    matched: set[Evidence] = set()
    complete_at_rank = None
    for rank, item in enumerate(items, 1):
        hits = {label for label in case.evidence if label.matches(item)}
        if hits:
            ranks.append(rank)
            matched.update(hits)
            if complete_at_rank is None and len(matched) == len(case.evidence):
                complete_at_rank = rank
    result = Result(
        id=case.id,
        accepted=quality.passed and bool(passages),
        sources=[str(item.payload.get("source", "")) for item in items],
        relevant_ranks=ranks,
        evidence_count=len(case.evidence),
        matched_count=len(matched),
        complete_at_rank=complete_at_rank,
        retrieval_ms=retrieval_ms,
    )
    if generator is not None and case.evidence:
        if not result.accepted:
            result.answer_terms_passed = False
        else:
            start = perf_counter()
            try:
                answer = generator.run({"query": case.question, "context": passages})["answer"]
            except APIStatusError as exc:
                result.generation_error = f"http_{exc.status_code}"
            except APIConnectionError:
                result.generation_error = "connection_error"
            else:
                result.generation_ms = (perf_counter() - start) * 1000
                result.answer_terms_passed = all(contains(answer, t) for t in case.answer_terms)
    return result


def summarize(rows: Sequence[Result], k: int) -> dict[str, int | float | None]:
    if not rows or k < 1:
        raise ValueError("Expected results and positive k")
    positives = [r for r in rows if r.evidence_count]
    negatives = [r for r in rows if not r.evidence_count]
    answers = [r.answer_terms_passed for r in rows if r.answer_terms_passed is not None]
    times = sorted(r.retrieval_ms for r in rows)
    generated = [r.generation_ms for r in rows if r.generation_ms is not None]
    return {
        "cases": len(rows),
        "passed": sum(r.passed for r in rows),
        "retrieval_passed": sum(r.retrieval_failure is None for r in rows),
        "answerable": len(positives),
        "unanswerable": len(negatives),
        "precision_at_k": fmean(len(r.relevant_ranks) / k for r in positives)
        if positives
        else None,
        "recall_at_k": fmean(r.matched_count / r.evidence_count for r in positives)
        if positives
        else None,
        "mrr_at_k": fmean(1 / r.relevant_ranks[0] if r.relevant_ranks else 0 for r in positives)
        if positives
        else None,
        "false_accept_rate": fmean(r.accepted for r in negatives) if negatives else None,
        "false_reject_rate": fmean(not r.accepted for r in positives) if positives else None,
        "answer_term_pass_rate": fmean(answers) if answers else None,
        "answer_terms_scored": len(answers),
        "generation_unavailable": sum(r.generation_error is not None for r in rows),
        "retrieval_mean_ms": fmean(times),
        "retrieval_p95_ms": times[ceil(0.95 * len(times)) - 1],
        "generation_mean_ms": fmean(generated) if generated else None,
    }
