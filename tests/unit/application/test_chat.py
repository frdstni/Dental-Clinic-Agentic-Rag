from unittest.mock import Mock

from dental_rag.agent.answer import AnswerGenerator
from dental_rag.agent.general_dental import GeneralDentalAgent
from dental_rag.agent.models import AgentDecision, AgentIntent
from dental_rag.agent.router import AgentRouter
from dental_rag.application.chat import NO_ANSWER, NO_WEB_ANSWER, create_chat_handler
from dental_rag.application.models import RetrievalContext
from dental_rag.application.rag_service import RagService
from dental_rag.retrieval.models import RetrievalQuality, RetrievalResult
from dental_rag.web_search.models import WebSearchResult


def test_chat_answers_with_source_and_skips_generation_for_low_quality() -> None:
    service = Mock(spec=RagService)
    generator = Mock(spec=AnswerGenerator)
    generator.run.return_value = {"answer": "کلینیک شنبه باز است."}
    document = RetrievalResult(
        id="opening-hours",
        score=0.9,
        payload={"content": "کلینیک شنبه باز است.", "source": "hours.md"},
    )
    service.retrieve_with_quality.side_effect = [
        RetrievalContext(results=(document,), quality=RetrievalQuality(True, "sufficient")),
        RetrievalContext(results=(document,), quality=RetrievalQuality(False, "weak match")),
    ]
    respond = create_chat_handler(service, generator)

    assert "hours.md" in respond("شنبه باز هستید؟", [])
    assert respond("هزینهٔ ویزیت چقدر است؟", []) == NO_ANSWER
    generator.run.assert_called_once_with(
        {"query": "شنبه باز هستید؟", "context": ["کلینیک شنبه باز است."]},
    )


def test_general_dental_question_returns_web_link() -> None:
    service = Mock(spec=RagService)
    generator = Mock(spec=AnswerGenerator)
    generator.run.return_value = {"answer": "پاسخ آموزشی"}
    router = Mock(spec=AgentRouter)
    router.route.return_value = AgentDecision(
        intent=AgentIntent.GENERAL_DENTAL, confidence=1.0, reasoning="General topic",
    )
    general_agent = Mock(spec=GeneralDentalAgent)
    general_agent.run.return_value = {
        "query": "بیماری لثه چیست؟",
        "web_results": [
            WebSearchResult("Gum Disease", "Educational summary", "https://medlineplus.gov/gumdisease.html"),
        ],
    }

    answer = create_chat_handler(service, generator, router, general_agent)(
        "بیماری لثه چیست؟", [],
    )

    assert "پاسخ آموزشی" in answer
    assert "https://medlineplus.gov/gumdisease.html" in answer
    service.retrieve_with_quality.assert_not_called()

    general_agent.run.return_value = {"web_results": []}
    no_result = create_chat_handler(service, generator, router, general_agent)(
        "بیماری لثه چیست؟", [],
    )
    assert no_result == NO_WEB_ANSWER
    generator.run.assert_called_once()
