from dataclasses import dataclass


@dataclass
class TokenUsage:
    """One run's provider-reported usage, excluding retries hidden by the SDK."""

    chat_calls: int = 0
    embedding_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0
    missing_usage: int = 0

    def cost(self, rates: tuple[float, float, float] | None) -> float | None:
        if not self.chat_calls and not self.embedding_calls:
            return 0.0
        if self.missing_usage or rates is None:
            return None
        return (
            self.input_tokens * rates[0]
            + self.output_tokens * rates[1]
            + self.embedding_tokens * rates[2]
        ) / 1_000_000
