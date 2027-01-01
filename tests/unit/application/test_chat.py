from unittest.mock import Mock

import pytest
from redis.exceptions import RedisError

from dental_rag.agent.answer import AnswerGenerator
from dental_rag.agent.general_dental import GeneralDentalAgent
from dental_rag.agent.models import AgentDecision, AgentIntent
from dental_rag.agent.router import AgentRouter
from dental_rag.application import chat
from dental_rag.application.chat import NO_ANSWER, NO_WEB_ANSWER, create_chat_handler
from dental_rag.application.memory import RedisChatMemory
from dental_rag.application.models import RetrievalContext
from dental_rag.application.rag_service import RagService
from dental_rag.config.settings import settings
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
        service,
        Mock(spec=AnswerGenerator),
        AgentRouter(llm),
        Mock(spec=GeneralDentalAgent),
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
        intent=AgentIntent.GENERAL_DENTAL,
        confidence=1.0,
        reasoning="General topic",
    )
    general_agent = Mock(spec=GeneralDentalAgent)
    general_agent.run.return_value = {
        "query": "بیماری لثه چیست؟",
        "web_results": [
            WebSearchResult(
                "Gum Disease", "Educational summary", "https://medlineplus.gov/gumdisease.html"
            ),
        ],
    }

    answer = create_chat_handler(service, generator, router, general_agent)(
        "بیماری لثه چیست؟",
        [],
    )

    assert "پاسخ آموزشی" in answer
    assert "https://medlineplus.gov/gumdisease.html" in answer
    service.retrieve_with_quality.assert_not_called()

    general_agent.run.return_value = {"web_results": []}
    no_result = create_chat_handler(service, generator, router, general_agent)(
        "بیماری لثه چیست؟",
        [],
    )
    assert no_result == NO_WEB_ANSWER
    generator.run.assert_called_once()


def test_chat_filters_contacts_before_routing_and_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "chat_include_last_answer", True)
    monkeypatch.setattr(settings, "chat_max_chars", 100)
    service = Mock(spec=RagService)
    service.retrieve_with_quality.return_value = RetrievalContext(
        results=(),
        quality=RetrievalQuality(False, "empty"),
    )
    llm = Mock()
    llm.generate.return_value = "clinic"
    memory = Mock(spec=RedisChatMemory)
    memory.recent.return_value = ("خدمات",)
    respond = create_chat_handler(
        service,
        Mock(),
        AgentRouter(llm),
        Mock(spec=GeneralDentalAgent),
        memory,
    )
    respond("x" * 101, [])
    llm.generate.assert_not_called()
    history = [{"role": "assistant", "content": "معاینه و ترمیم"}]
    assert respond("نوبت ۰۹۱۲۱۲۳۴۵۶۷ a@example.com", history, "id") == NO_ANSWER
    prompt = llm.generate.call_args.args[0]
    assert "معاینه و ترمیم" in prompt
    for text in (
        prompt,
        memory.remember.call_args.args[1],
        service.retrieve_with_quality.call_args.args[0],
    ):
        assert "۰۹۱۲۱۲۳۴۵۶۷" not in text
        assert "example.com" not in text


def test_chat_uses_optional_refinement_and_rechecks_quality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "hyde_enabled", True)
    service = Mock(spec=RagService)
    service.refiner = Mock()
    service.retrieve_with_refinement.return_value = RetrievalContext(
        results=(RetrievalResult("one", 0.01, {"content": "unrelated"}),),
        quality=RetrievalQuality(False, "weak"),
    )
    generator = Mock()
    assert create_chat_handler(service, generator)("clinic hours", []) == NO_ANSWER
    service.retrieve_with_refinement.assert_called_once_with("clinic hours")
    generator.run.assert_not_called()


def test_chat_starts_without_memory_when_redis_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "fake")
    monkeypatch.setattr(settings, "redis_url", "redis://localhost")
    monkeypatch.setattr(settings, "bm25_documents_directory", None)
    monkeypatch.setattr(settings, "chat_free_rerank", False)
    monkeypatch.setattr(chat, "create_rag_service", Mock())
    monkeypatch.setattr(chat, "OpenAILLM", Mock())
    redis = Mock()
    redis.from_url.return_value.ping.side_effect = RedisError()
    monkeypatch.setattr(chat, "Redis", redis)
    launch = Mock()
    monkeypatch.setattr(chat, "launch_chat", launch)
    chat.main()
    assert launch.call_args.args[-1] is None

def test_free_chat_ranks_bm25_candidates(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "jina_api_key", "")
    (tmp_path / "docs.txt").write_text("clinic hours. clinic services.")
    for key, value in {
        "bm25_documents_directory": tmp_path, "chat_free_rerank": True,
        "openai_base_url": "https://openrouter.ai/api/v1", "openai_chat_model": "test:free",
        "openai_api_key": "fake", "redis_url": None,
    }.items():
        monkeypatch.setattr(settings, key, value)
    launch, llm = Mock(), Mock()
    monkeypatch.setattr(chat, "launch_chat", launch)
    monkeypatch.setattr(chat, "OpenAILLM", lambda: llm)
    chat.main()
    service = launch.call_args.args[0]
    assert service.retriever.reranker.llm is llm
    monkeypatch.setattr(settings, "openai_chat_model", "paid")
    with pytest.raises(SystemExit):
        chat.main()
