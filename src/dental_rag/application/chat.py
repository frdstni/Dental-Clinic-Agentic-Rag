import logging
from collections.abc import Callable

from redis import Redis
from redis.exceptions import RedisError

from dental_rag.agent.answer import AnswerGenerator
from dental_rag.agent.general_dental import GeneralDentalAgent
from dental_rag.agent.models import DIRECT_REPLIES, AgentIntent
from dental_rag.agent.router import AgentRouter
from dental_rag.application.factory import create_bm25_rag_service, create_rag_service
from dental_rag.application.memory import RedisChatMemory
from dental_rag.application.rag_service import RagService
from dental_rag.config.settings import settings
from dental_rag.llm.openai_llm import OpenAILLM
from dental_rag.web_search.medlineplus import MedlinePlusSearch

LOGGER = logging.getLogger(__name__)
NO_ANSWER = "اطلاعات کافی برای پاسخ به این سؤال در اسناد کلینیک پیدا نشد."
NO_WEB_ANSWER = "برای پاسخ به این سؤال، منبع کافی در MedlinePlus پیدا نشد."
_BROWSER_CONVERSATION = """
() => {
    const key = "dental-rag:conversation-id";
    let id = sessionStorage.getItem(key);
    if (!id) {
        id = crypto.randomUUID();
        sessionStorage.setItem(key, id);
    }
    return id;
}
"""
_NEW_BROWSER_CONVERSATION = """
() => {
    const id = crypto.randomUUID();
    sessionStorage.setItem("dental-rag:conversation-id", id);
    return id;
}
"""


def create_chat_handler(
    service: RagService,
    generator: AnswerGenerator,
    router: AgentRouter | None = None,
    general_agent: GeneralDentalAgent | None = None,
    memory: RedisChatMemory | None = None,
) -> Callable[..., str]:
    if (router is None) != (general_agent is None):
        raise ValueError("Supply both the router and the general dental agent.")

    def respond(
        message: str,
        history: list[dict[str, object]],
        conversation_id: str = "",
    ) -> str:
        query = message.strip()
        if not query:
            return "لطفاً سؤال‌تان را بنویسید."

        try:
            if router is not None and general_agent is not None:
                if memory is None:
                    decision = router.route(query)
                else:
                    try:
                        previous_queries = memory.recent(conversation_id)
                    except RedisError as exc:
                        LOGGER.warning("Chat memory read failed (%s)", type(exc).__name__)
                        previous_queries = ()
                    decision = router.route(query, previous_queries=previous_queries)
                if decision.intent in DIRECT_REPLIES:
                    return DIRECT_REPLIES[decision.intent]
                query = decision.resolved_query or query
                if memory is not None:
                    try:
                        memory.remember(conversation_id, query)
                    except RedisError as exc:
                        LOGGER.warning("Chat memory write failed (%s)", type(exc).__name__)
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
    memory: RedisChatMemory | None = None,
) -> None:
    import gradio as gr

    examples = ["ساعت کاری کلینیک چیست؟", "بیماری لثه چیست؟"]
    with gr.Blocks() as demo:
        conversation_id = gr.Textbox(visible=False) if memory is not None else None
        chat = gr.ChatInterface(
            fn=create_chat_handler(service, generator, router, general_agent, memory),
            type="messages",
            title="دستیار کلینیک دندان‌پزشکی",
            chatbot=gr.Chatbot(type="messages", rtl=True),
            textbox=gr.Textbox(placeholder="دربارهٔ کلینیک یا دندان‌پزشکی بپرسید", rtl=True),
            examples=[[question] for question in examples] if memory is not None else examples,
            cache_examples=False,
            additional_inputs=[conversation_id] if conversation_id is not None else None,
        )
        if memory is not None and conversation_id is not None:
            demo.load(fn=None, js=_BROWSER_CONVERSATION, outputs=[conversation_id], queue=False)
            chat.chatbot.clear(
                fn=memory.clear, inputs=[conversation_id], queue=False, api_name=False,
            ).then(fn=None, js=_NEW_BROWSER_CONVERSATION, outputs=[conversation_id], queue=False)

    demo.launch(server_port=settings.gradio_server_port)


def main() -> None:
    if not settings.openai_api_key:
        raise SystemExit("Set OPENAI_API_KEY before starting the clinic chat.")

    if settings.bm25_documents_directory is None:
        service = create_rag_service()
    else:
        try:
            service = create_bm25_rag_service(settings.bm25_documents_directory)
        except (OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from None

    llm = OpenAILLM()
    memory = None
    if settings.redis_url:
        redis = Redis.from_url(settings.redis_url, decode_responses=True, socket_timeout=2)
        try:
            redis.ping()
        except RedisError:
            raise SystemExit(
                "Redis is unavailable. Start it with docker compose up -d redis."
            ) from None
        memory = RedisChatMemory(redis, settings.chat_memory_ttl_seconds)
    launch_chat(
        service,
        AnswerGenerator(llm),
        AgentRouter(llm),
        GeneralDentalAgent(MedlinePlusSearch(llm)),
        memory,
    )
