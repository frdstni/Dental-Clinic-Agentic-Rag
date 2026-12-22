import logging
from collections.abc import Callable

from dental_rag.agent.answer import AnswerGenerator
from dental_rag.agent.general_dental import GeneralDentalAgent
from dental_rag.agent.models import DIRECT_REPLIES, AgentIntent
from dental_rag.agent.router import AgentRouter
from dental_rag.application.factory import create_rag_service
from dental_rag.application.rag_service import RagService
from dental_rag.config.settings import settings
from dental_rag.llm.openai_llm import OpenAILLM
from dental_rag.web_search.medlineplus import MedlinePlusSearch

LOGGER = logging.getLogger(__name__)
NO_ANSWER = "اطلاعات کافی برای پاسخ به این سؤال در اسناد کلینیک پیدا نشد."
NO_WEB_ANSWER = "برای پاسخ به این سؤال، منبع کافی در MedlinePlus پیدا نشد."


def create_chat_handler(
    service: RagService,
    generator: AnswerGenerator,
    router: AgentRouter | None = None,
    general_agent: GeneralDentalAgent | None = None,
) -> Callable[[str, list[dict[str, object]]], str]:
    if (router is None) != (general_agent is None):
        raise ValueError("Supply both the router and the general dental agent.")

    def respond(message: str, history: list[dict[str, object]]) -> str:
        query = message.strip()
        if not query:
            return "لطفاً سؤال‌تان را بنویسید."

        try:
            if router is not None and general_agent is not None:
                decision = router.route(query)
                if decision.intent in DIRECT_REPLIES:
                    return DIRECT_REPLIES[decision.intent]
                if decision.intent is AgentIntent.GENERAL_DENTAL:
                    state = general_agent.run({"query": query})
                    web_sources = state.get("web_results", [])
                    if not web_sources:
                        return NO_WEB_ANSWER
                    answer = generator.run(state)["answer"]
                    links = "\n".join(
                        f"- [MedlinePlus — {index}](<{source.url}>)"
                        for index, source in enumerate(web_sources, start=1)
                    )
                    return f"{answer}\n\n**منابع وب بررسی‌شده**\n\n{links}"

            result = service.retrieve_with_quality(query)
            if not result.quality.passed:
                return NO_ANSWER

            context: list[str] = []
            sources: dict[str, None] = {}
            for item in result.results:
                content = item.payload.get("content")
                if isinstance(content, str) and content.strip():
                    context.append(content)
                    source = item.payload.get("source")
                    if isinstance(source, str) and source:
                        sources[source] = None

            if not context:
                return NO_ANSWER

            answer = generator.run({"query": query, "context": context})["answer"]
        except Exception as exc:
            LOGGER.error("Clinic chat request failed (%s)", type(exc).__name__)
            return "در پاسخ‌گویی مشکلی پیش آمد. لطفاً دوباره تلاش کنید."

        if sources:
            answer += "\n\n**اسناد بررسی‌شده**\n\n" + "\n".join(
                f"- {name}" for name in sources
            )
        return answer

    return respond


def launch_chat(
    service: RagService,
    generator: AnswerGenerator,
    router: AgentRouter | None = None,
    general_agent: GeneralDentalAgent | None = None,
) -> None:
    import gradio as gr

    demo = gr.ChatInterface(
        fn=create_chat_handler(service, generator, router, general_agent),
        type="messages",
        title="دستیار کلینیک دندان‌پزشکی",
        chatbot=gr.Chatbot(type="messages", rtl=True),
        textbox=gr.Textbox(placeholder="دربارهٔ کلینیک یا دندان‌پزشکی بپرسید", rtl=True),
        examples=["ساعت کاری کلینیک چیست؟", "بیماری لثه چیست؟"],
        cache_examples=False,
    )
    demo.launch()


def main() -> None:
    if not settings.openai_api_key:
        raise SystemExit("Set OPENAI_API_KEY before starting the clinic chat.")

    llm = OpenAILLM()
    launch_chat(
        create_rag_service(),
        AnswerGenerator(llm),
        AgentRouter(llm),
        GeneralDentalAgent(MedlinePlusSearch(llm)),
    )
