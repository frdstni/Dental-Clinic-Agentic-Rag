import json
from unittest.mock import Mock, patch

import pytest

from dental_rag.application.models import RetrievalContext
from dental_rag.embeddings.openai_embedding import OpenAIEmbeddingModel
from dental_rag.evaluation.metrics import Case, Evidence, contains, evaluate, parse_cases, summarize
from dental_rag.llm.openai_llm import OpenAILLM
from dental_rag.retrieval.models import RetrievalQuality, RetrievalResult
from dental_rag.retrieval.quality_checker import RetrievalQualityChecker
from dental_rag.usage import TokenUsage


def question() -> Case:
    return Case(
        id="schedule",
        question="hours",
        evidence=[
            Evidence(source="hours.txt", phrase="شنبه"),
            Evidence(source="hours.txt", phrase="جمعه"),
        ],
        answer_terms=["شنبه", "جمعه"],
    )


def service(*contents: str, passed: bool = True) -> Mock:
    rag = Mock()
    rag.quality_checker = RetrievalQualityChecker()
    rag.retrieve_with_quality.return_value = RetrievalContext(
        results=tuple(
            RetrievalResult(str(i), 0.9, {"content": text, "source": "hours.txt"})
            for i, text in enumerate(contents)
        ),
        quality=RetrievalQuality(passed, "test"),
    )
    return rag


def test_at_k_counts_evidence_once_and_ignores_later_results() -> None:
    row = evaluate(question(), service("دوشنبه", "شنبه", "شنبه", "جمعه"), 3)
    assert row.failure == "missing_evidence"
    assert row.relevant_ranks == [2, 3]
    scores = summarize([row], 3)
    assert scores["precision_at_k"] == pytest.approx(2 / 3)
    assert scores["recall_at_k"] == 0.5
    assert scores["mrr_at_k"] == 0.5
    assert scores["false_accept_rate"] is None
    assert scores["answer_term_pass_rate"] is None


def test_wrong_file_is_not_evidence_and_farsi_numbers_are_normalized() -> None:
    label = Evidence(source="hours.txt", phrase="ساعت ۹")
    assert not label.matches(RetrievalResult("x", 1, {"source": "a", "content": "ساعت ۹"}))
    assert contains("ساعت 9، جرم گيري", "ساعت ۹ جرم‌گیری")
    assert not contains("ساعت ۱۹", "۹")


def test_gate_errors_and_answer_coverage_are_distinct() -> None:
    generator = Mock()
    generator.run.return_value = {"answer": "شنبه"}
    positive = evaluate(question(), service("شنبه و جمعه"), 1, generator=generator)
    rejected = evaluate(question(), service("شنبه و جمعه", passed=False), 1, generator=generator)
    unknown = Case(id="absent", question="parking", evidence=[])
    negative = evaluate(unknown, service("شنبه"), 1, generator=generator)
    abstain = evaluate(unknown, service(passed=False), 1, generator=generator)
    generator.run.assert_called_once()
    assert positive.failure == "missing_answer_terms"
    assert rejected.failure == "rejected_answerable"
    assert negative.failure == "accepted_without_evidence"
    assert abstain.passed
    scores = summarize([positive, rejected, negative, abstain], 1)
    assert scores["false_accept_rate"] == scores["false_reject_rate"] == 0.5
    assert scores["answer_term_pass_rate"] == 0
    assert scores["recall_at_k"] == 1
    assert scores["passed"] == 1


def test_refinement_and_positive_generation() -> None:
    rag = service()
    rag.retrieve_with_refinement.return_value = service("شنبه و جمعه").retrieve_with_quality()
    generator = Mock()
    generator.run.return_value = {"answer": "شنبه و جمعه"}
    row = evaluate(question(), rag, 1, generator=generator, refine=True)
    rag.retrieve_with_quality.assert_not_called()
    assert row.passed and row.answer_terms_passed


@pytest.mark.parametrize(
    "data",
    [
        [],
        [{"id": "a", "question": "q"}],
        [{"id": "a", "question": "q", "evidence": []}] * 2,
        [{"id": "a", "question": "q", "evidence": [], "answer_terms": ["x"]}],
        [{"id": "a", "question": "q", "evidence": [], "typo": 1}],
    ],
)
def test_invalid_benchmark_rejected(data: object) -> None:
    with pytest.raises(ValueError):
        parse_cases(json.dumps(data).encode())


def test_usage_and_unknown_cost() -> None:
    usage = TokenUsage()
    assert usage.cost(None) == 0
    with (
        patch("dental_rag.llm.openai_llm.OpenAI") as chat,
        patch("dental_rag.embeddings.openai_embedding.OpenAI") as embed,
    ):
        response = chat.return_value.chat.completions.create.return_value
        response.usage = Mock(prompt_tokens=100, completion_tokens=20)
        response.choices = [Mock(message=Mock(content="answer"))]
        OpenAILLM(usage=usage).generate("test")
        embedding = embed.return_value.embeddings.create.return_value
        embedding.data = [Mock(embedding=[0.1])]
        embedding.usage = Mock(prompt_tokens=50)
        model = OpenAIEmbeddingModel(usage=usage)
        model.embed(["test"])
        assert usage.cost(None) is None
        assert usage.cost((1, 2, 3)) == pytest.approx(290 / 1_000_000)
        assert usage.chat_calls == usage.embedding_calls == 1
        embedding.usage = None
        model.embed(["test"])
        assert usage.cost((1, 2, 3)) is None
