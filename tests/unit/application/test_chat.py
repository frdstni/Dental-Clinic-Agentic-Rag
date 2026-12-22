from unittest.mock import Mock

from dental_rag.agent.answer import AnswerGenerator
from dental_rag.application.chat import NO_ANSWER, create_chat_handler
from dental_rag.application.models import RetrievalContext
from dental_rag.application.rag_service import RagService
from dental_rag.retrieval.models import RetrievalQuality, RetrievalResult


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
