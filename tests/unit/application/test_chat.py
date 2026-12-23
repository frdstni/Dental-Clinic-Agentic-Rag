from unittest.mock import Mock

import pytest

from dental_rag.agent.answer import AnswerGenerator
from dental_rag.agent.general_dental import GeneralDentalAgent
from dental_rag.agent.models import AgentDecision, AgentIntent
from dental_rag.agent.router import AgentRouter
from dental_rag.application.chat import NO_ANSWER, NO_WEB_ANSWER, create_chat_handler
from dental_rag.application.memory import RedisChatMemory
from dental_rag.application.models import RetrievalContext
from dental_rag.application.rag_service import RagService
from dental_rag.retrieval.models import RetrievalQuality, RetrievalResult
from dental_rag.web_search.models import WebSearchResult


@pytest.mark.parametrize(
    ("query", "label", "expected_text"),
    [
        ("سلام، حالتون چطوره؟", "check_in", "خوبم"),
        ("آفرین! 👏", "out_of_scope", "خواهش می‌کنم"),
        ("مرسی", "out_of_scope", "خواهش می‌کنم"),
        ("خداحافظ", "out_of_scope", "روز خوبی"),
        ("پایتخت فرانسه کجاست؟", "out_of_scope", "دستیار دندان‌پزشکی"),
    ],
)
def test_direct_replies_skip_retrieval(
    query: str,
    label: str,
    expected_text: str,
) -> None:
    service = Mock(spec=RagService)
    generator = Mock(spec=AnswerGenerator)
    general_agent = Mock(spec=GeneralDentalAgent)
    llm = Mock()
    llm.generate.return_value = label
    respond = create_chat_handler(service, generator, AgentRouter(llm), general_agent)

    assert expected_text in respond(query, [])
    service.retrieve_with_quality.assert_not_called()
    general_agent.run.assert_not_called()
    generator.run.assert_not_called()


def test_acknowledgment_with_question_still_uses_rag() -> None:
    service = Mock(spec=RagService)
    service.retrieve_with_quality.return_value = RetrievalContext(
        results=(),
        quality=RetrievalQuality(False, "No results"),
    )
    llm = Mock()
    llm.generate.return_value = "clinic"
    respond = create_chat_handler(
        service, Mock(spec=AnswerGenerator), AgentRouter(llm), Mock(spec=GeneralDentalAgent),
    )

    query = "آفرین! پنجشنبه‌ها تا چه ساعتی بازید؟"
    assert respond(query, []) == NO_ANSWER
    service.retrieve_with_quality.assert_called_once_with(query)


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


def test_follow_up_uses_the_named_conversation_only() -> None:
    service = Mock(spec=RagService)
    service.retrieve_with_quality.return_value = RetrievalContext(
        results=(),
        quality=RetrievalQuality(False, "No results"),
    )
    memory = Mock(spec=RedisChatMemory)
    memory.recent.side_effect = [("ساعت کاری پنجشنبه کلینیک",), ()]
    llm = Mock()
    llm.generate.return_value = "follow_up_clinic\nکلینیک جمعه‌ها باز است؟"
    respond = create_chat_handler(
        service,
        Mock(spec=AnswerGenerator),
        AgentRouter(llm),
        Mock(spec=GeneralDentalAgent),
        memory,
    )

    assert respond("جمعه چطور؟", [], "first") == NO_ANSWER
    assert "کمی کامل‌تر" in respond("جمعه چطور؟", [], "second")
    service.retrieve_with_quality.assert_called_once_with("کلینیک جمعه‌ها باز است؟")
    memory.remember.assert_called_once_with("first", "کلینیک جمعه‌ها باز است؟")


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
