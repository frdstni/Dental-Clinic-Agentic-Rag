from collections.abc import Sequence

from openai import OpenAI

from dental_rag.config.settings import settings
from dental_rag.embeddings.base import EmbeddingModel
from dental_rag.usage import TokenUsage


class OpenAIEmbeddingModel(EmbeddingModel):
    """
    OpenAI implementation of embedding generation.
    """

    def __init__(self, *, usage: TokenUsage | None = None) -> None:
        self.usage = usage
        self.client = OpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )

    def embed(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        """
        Generate embeddings for a list of texts.
        """

        inputs = list(texts)

        if not inputs:
            return []

        response = self.client.embeddings.create(
            model=settings.openai_embedding_model,
            input=inputs,
        )

        if self.usage is not None:
            self.usage.embedding_calls += 1
            if response.usage is None:
                self.usage.missing_usage += 1
            else:
                self.usage.embedding_tokens += response.usage.prompt_tokens

        return [item.embedding for item in response.data]
