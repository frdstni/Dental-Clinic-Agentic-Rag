from dental_rag.agent.answer import AnswerGenerator
from dental_rag.agent.clinic import ClinicAgent
from dental_rag.agent.general_dental import (
    GeneralDentalAgent,
)
from dental_rag.agent.models import DIRECT_REPLIES, NO_ANSWER, NO_WEB_ANSWER, AgentIntent
from dental_rag.agent.router import AgentRouter
from dental_rag.agent.state import AgentState


class AgentNodes:
    """
    LangGraph node implementations.
    """

    def __init__(
        self,
        router: AgentRouter | None,
        clinic_agent: ClinicAgent,
        general_dental_agent: GeneralDentalAgent | None,
        answer_generator: AnswerGenerator,
    ) -> None:
        self.router = router
        self.clinic_agent = clinic_agent
        self.general_dental_agent = (
            general_dental_agent
        )
        self.answer_generator = answer_generator

    def route_query(
        self,
        state: AgentState,
    ) -> AgentState:
        if self.router is None:
            return {**state, "intent": AgentIntent.CLINIC}
        decision = self.router.route(
            state["query"],
            previous_queries=state.get("previous_queries"),
            last_answer=state.get("last_answer"),
        )

        return {
            **state,
            "query": decision.resolved_query or state["query"],
            "intent": decision.intent,
            "confidence": decision.confidence,
            "reasoning": decision.reasoning,
        }

    def clinic_node(
        self,
        state: AgentState,
    ) -> AgentState:
        return self.clinic_agent.run(
            state,
        )

    def general_dental_node(
        self,
        state: AgentState,
    ) -> AgentState:
        if self.general_dental_agent is None:
            raise ValueError("General dental agent is required for web searches")
        return self.general_dental_agent.run(
            state,
        )

    def answer_node(
        self,
        state: AgentState,
    ) -> AgentState:
        evidence: AgentState = {"query": state["query"]}
        if state["intent"] == AgentIntent.CLINIC:
            if not state.get("context"):
                return {**state, "answer": NO_ANSWER}
            evidence["query"] = state.get("answer_query", state["query"])
            evidence["context"] = state["context"]
        else:
            if not state.get("web_results"):
                return {**state, "answer": NO_WEB_ANSWER}
            evidence["web_results"] = state["web_results"]
        answer = self.answer_generator.run(evidence)["answer"]
        if unanswered := state.get("unanswered_queries"):
            missing = "، ".join(f"«{query}»" for query in unanswered)
            answer += f"\n\nبرای {missing} اطلاعات کافی در اسناد کلینیک پیدا نشد."
        return {**state, "answer": answer}


    def direct_answer_node(self, state: AgentState) -> AgentState:
        return {**state, "answer": DIRECT_REPLIES[state["intent"]]}


def route_condition(
    state: AgentState,
) -> str:
    """
    Decide next graph node based on intent.
    """

    intent = state.get(
        "intent",
    )

    if intent == AgentIntent.CLINIC:
        return "clinic"

    if intent == AgentIntent.GENERAL_DENTAL:
        return "general_dental"

    if intent in DIRECT_REPLIES:
        return "direct_answer"

    raise ValueError(
        "Unknown agent intent",
    )
