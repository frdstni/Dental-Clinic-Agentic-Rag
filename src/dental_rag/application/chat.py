import logging
import re
from collections.abc import Callable

from redis import Redis
from redis.exceptions import RedisError

from dental_rag.agent.answer import AnswerGenerator
from dental_rag.agent.clinic import ClinicAgent
from dental_rag.agent.general_dental import GeneralDentalAgent
from dental_rag.agent.models import DIRECT_REPLIES
from dental_rag.agent.models import NO_ANSWER as NO_ANSWER
from dental_rag.agent.models import NO_WEB_ANSWER as NO_WEB_ANSWER
from dental_rag.agent.nodes import AgentNodes
from dental_rag.agent.router import AgentRouter
from dental_rag.agent.state import AgentState
from dental_rag.agent.workflow import create_agent_graph
from dental_rag.application.factory import create_bm25_rag_service, create_rag_service
from dental_rag.application.jina import jina_services
from dental_rag.application.memory import RedisChatMemory
from dental_rag.application.rag_service import RagService
from dental_rag.config.settings import settings
from dental_rag.llm.openai_llm import OpenAILLM
from dental_rag.reranking.online import OnlineReranker
from dental_rag.retrieval.pipeline import RetrievalPipeline
from dental_rag.web_search.medlineplus import MedlinePlusSearch

LOGGER = logging.getLogger(__name__)
_CONTACT = re.compile(r"[\w.+-]+@[\w.-]+\.\w+|(?<!\d)\+?(?:\d[ ()-]*){7,14}\d(?!\d)")


def _redact_contacts(text: str) -> str:
    return _CONTACT.sub("[حذف شد]", text)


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
    refine = settings.hyde_enabled and getattr(service, "refiner", None) is not None
    graph = create_agent_graph(
        AgentNodes(router, ClinicAgent(service, refine=refine), general_agent, generator)
    )

    def respond(
        message: str,
        history: list[dict[str, object]],
        conversation_id: str = "",
    ) -> str:
        if len(message) > settings.chat_max_chars:
            return f"لطفاً سؤال‌تان را در حداکثر {settings.chat_max_chars} نویسه بنویسید."
        if not message.strip():
            return "لطفاً سؤال‌تان را بنویسید."
        query = _redact_contacts(message.strip())

        try:
            state: AgentState = {"query": query}
            if memory is not None:
                try:
                    state["previous_queries"] = tuple(
                        _redact_contacts(q) for q in memory.recent(conversation_id)
                    )
                except RedisError as exc:
                    LOGGER.warning("Chat memory read failed (%s)", type(exc).__name__)
                    state["previous_queries"] = ()
                if settings.chat_include_last_answer and state["previous_queries"] and history:
                    last = history[-1]
                    content = last.get("content")
                    if last.get("role") == "assistant" and isinstance(content, str):
                        state["last_answer"] = _redact_contacts(content[:1000])

            result = graph.invoke(state)
            if memory is not None and result["intent"] not in DIRECT_REPLIES:
                try:
                    memory.remember(conversation_id, _redact_contacts(result["query"]))
                except RedisError as exc:
                    LOGGER.warning("Chat memory write failed (%s)", type(exc).__name__)

            answer: str = result["answer"]
            sources = result.get("sources", [])
            if web_sources := result.get("web_results"):
                links = "\n".join(
                    f"- [MedlinePlus — {index}](<{source.url}>)"
                    for index, source in enumerate(web_sources, start=1)
                )
                return f"{answer}\n\n**منابع وب بررسی‌شده**\n\n{links}"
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

    llm = OpenAILLM()
    if settings.chat_free_rerank and (
        settings.bm25_documents_directory is None
        or settings.openai_base_url != "https://openrouter.ai/api/v1"
        or not settings.openai_chat_model.endswith(":free")
    ):
        raise SystemExit("CHAT_FREE_RERANK requires BM25 and a free OpenRouter chat model.")
    if settings.jina_api_key and settings.bm25_documents_directory is not None:
        with jina_services(settings.bm25_documents_directory) as services:
            start_chat(services[settings.jina_chat_stage], llm)
        return
    if settings.bm25_documents_directory is None:
        service = create_rag_service()
    else:
        try:
            service = create_bm25_rag_service(settings.bm25_documents_directory)
        except (OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from None

        if settings.chat_free_rerank:
            service.retriever = RetrievalPipeline(
                service.retriever,
                reranker=OnlineReranker(llm, settings.mmr_lambda if settings.mmr_enabled else None),
            )
    start_chat(service, llm)


def start_chat(service: RagService, llm: OpenAILLM) -> None:
    memory = None
    if settings.redis_url:
        redis = Redis.from_url(settings.redis_url, decode_responses=True, socket_timeout=2)
        try:
            redis.ping()
        except RedisError:
            LOGGER.warning("Redis unavailable. Starting without chat memory.")
            redis.close()
        else:
            memory = RedisChatMemory(redis, settings.chat_memory_ttl_seconds)
    launch_chat(
        service,
        AnswerGenerator(llm),
        AgentRouter(llm),
        GeneralDentalAgent(MedlinePlusSearch(llm)),
        memory,
    )
