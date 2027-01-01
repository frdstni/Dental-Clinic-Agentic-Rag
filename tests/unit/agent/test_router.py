import pytest

from dental_rag.agent.models import (
    AgentIntent,
)
from dental_rag.agent.router import (
    AgentRouter,
)


class FakeLLM:
    def __init__(
        self,
        response: str,
    ) -> None:
        self.response = response
        self.last_prompt = ""

    def generate(
        self,
        prompt: str,
    ) -> str:
        self.last_prompt = prompt
        return self.response


@pytest.mark.parametrize(
    (
        "response",
        "expected",
    ),
    [
        (
            "clinic",
            AgentIntent.CLINIC,
        ),
        (
            "general_dental",
            AgentIntent.GENERAL_DENTAL,
        ),
    ],
)
def test_router_returns_correct_intent(
    response: str,
    expected: AgentIntent,
) -> None:
    router = AgentRouter(
        llm=FakeLLM(response),
    )

    decision = router.route(
        "What services do you provide?",
    )

    assert decision.intent == expected


@pytest.mark.parametrize(
    "response",
    [
        "",
        " ",
        "unknown",
        "clinic something else",
    ],
)
def test_router_rejects_invalid_llm_response(
    response: str,
) -> None:
    router = AgentRouter(
        llm=FakeLLM(response),
    )

    with pytest.raises(ValueError):
        router.route(
            "Dental question",
        )


@pytest.mark.parametrize(
    "query",
    [
        "",
        " ",
        "\n",
        "\t",
    ],
)
def test_router_rejects_empty_query(
    query: str,
) -> None:
    router = AgentRouter(
        llm=FakeLLM("clinic"),
    )

    with pytest.raises(ValueError):
        router.route(query)


def test_router_sends_query_inside_prompt() -> None:
    llm = FakeLLM(
        "clinic",
    )

    router = AgentRouter(
        llm=llm,
    )

    router.route(
        "Does your clinic offer implants?",
    )

    assert (
        "Does your clinic offer implants?"
        in llm.last_prompt
    )


@pytest.mark.parametrize("question", ["جمعه چطور؟", "و پنج‌شنبه‌ها چی؟"])
def test_weekday_follow_up_without_history_asks_for_clarification(question: str) -> None:
    llm = FakeLLM("clinic")
    router = AgentRouter(llm)

    decision = router.route(question, previous_queries=[])

    assert decision.intent is AgentIntent.CLARIFY
    assert not llm.last_prompt


def test_weekday_follow_up_with_history_is_resolved() -> None:
    llm = FakeLLM("follow_up_clinic\nکلینیک جمعه‌ها باز است؟")

    decision = AgentRouter(llm).route(
        "جمعه چطور؟", previous_queries=["پنجشنبه‌ها کلینیک باز است؟"],
    )

    assert decision.intent is AgentIntent.CLINIC
    assert decision.resolved_query == "کلینیک جمعه‌ها باز است؟"
