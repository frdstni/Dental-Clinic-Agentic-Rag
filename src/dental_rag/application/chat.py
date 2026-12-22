import logging
from collections.abc import Callable

from dental_rag.agent.answer import AnswerGenerator
from dental_rag.application.factory import create_rag_service
from dental_rag.application.rag_service import RagService
from dental_rag.config.settings import settings
from dental_rag.llm.openai_llm import OpenAILLM

LOGGER = logging.getLogger(__name__)
NO_ANSWER = "اطلاعات کافی برای پاسخ به این سؤال در اسناد کلینیک پیدا نشد."


def create_chat_handler(
    service: RagService,
    generator: AnswerGenerator,
) -> Callable[[str, list[dict[str, object]]], str]:
    def respond(message: str, history: list[dict[str, object]]) -> str:
        query = message.strip()
        if not query:
            return "لطفاً سؤال‌تان را بنویسید."

        try:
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


def launch_chat(service: RagService, generator: AnswerGenerator) -> None:
    import gradio as gr

    demo = gr.ChatInterface(
        fn=create_chat_handler(service, generator),
        type="messages",
        title="دستیار کلینیک دندان‌پزشکی",
        chatbot=gr.Chatbot(type="messages", rtl=True),
        textbox=gr.Textbox(placeholder="سؤال‌تان دربارهٔ کلینیک چیست؟", rtl=True),
        examples=["ساعت کاری کلینیک چیست؟", "چطور نوبت بگیرم؟"],
        cache_examples=False,
    )
    demo.launch()


def main() -> None:
    if not settings.openai_api_key:
        raise SystemExit("Set OPENAI_API_KEY before starting the clinic chat.")

    launch_chat(create_rag_service(), AnswerGenerator(OpenAILLM()))
