from dental_rag.agent.state import AgentState
from dental_rag.application.rag_service import RagService


class ClinicAgent:
    """
    Agent responsible for clinic-specific questions.
    """

    def __init__(
        self,
        rag_service: RagService,
        *,
        refine: bool = False,
    ) -> None:
        self.rag_service = rag_service
        self.refine = refine

    def run(
        self,
        state: AgentState,
    ) -> AgentState:
        query = state.get("query")

        if query is None or not query.strip():
            raise ValueError(
                "query cannot be empty",
            )

        context = (
            self.rag_service.retrieve_with_refinement(query)
            if self.refine else self.rag_service.retrieve_with_quality(query)
        )
        if not context.quality.passed:
            return {**state, "context": [], "sources": []}

        documents: list[str] = []
        sources: dict[str, None] = {}

        for passage in context.results:
            content = passage.payload.get(
                "content",
            )

            if isinstance(content, str) and content.strip():
                documents.append(
                    content,
                )
                source = passage.payload.get("source")
                if isinstance(source, str) and source:
                    sources[source] = None

        result: AgentState = {
            **state,
            "context": documents,
            "sources": list(sources),
        }
        answer_query = getattr(context, "answer_query", None)
        if answer_query:
            result["answer_query"] = answer_query
            result["unanswered_queries"] = context.unanswered_queries
        return result
