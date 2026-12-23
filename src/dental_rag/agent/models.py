from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class AgentIntent(StrEnum):
    """
    Supported routing destinations for agent workflow.
    """

    CLINIC = "clinic"

    GENERAL_DENTAL = "general_dental"
    GREETING = "greeting"
    CHECK_IN = "check_in"
    ACKNOWLEDGMENT = "acknowledgment"
    FAREWELL = "farewell"
    OUT_OF_SCOPE = "out_of_scope"
    CLARIFY = "clarify"


NO_ANSWER = "اطلاعات کافی برای پاسخ به این سؤال در اسناد کلینیک پیدا نشد."
NO_WEB_ANSWER = "برای پاسخ به این سؤال، منبع کافی در MedlinePlus پیدا نشد."

DIRECT_REPLIES = {
    AgentIntent.GREETING: "سلام! خوش اومدید. چطور می‌تونم کمکتون کنم؟",
    AgentIntent.CHECK_IN: "سلام! ممنون، خوبم. شما چطورید؟",
    AgentIntent.ACKNOWLEDGMENT: "خواهش می‌کنم، خوشحالم که کمک کرد!",
    AgentIntent.FAREWELL: "خداحافظ! روز خوبی داشته باشید.",
    AgentIntent.CLARIFY: "منظورتون کدوم موضوعه؟ لطفاً سؤال رو کمی کامل‌تر بنویسید.",
    AgentIntent.OUT_OF_SCOPE: (
        "من دستیار دندان‌پزشکی‌ام و می‌تونم به سؤال‌های مربوط به "
        "دندان‌پزشکی یا اطلاعات کلینیک پاسخ بدم."
    ),
}


class AgentDecision(BaseModel):
    """
    Decision returned by the agent router.
    """

    model_config = {
        "frozen": True,
    }

    intent: AgentIntent

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    reasoning: str
    resolved_query: str | None = None

    @field_validator("reasoning")
    @classmethod
    def validate_reasoning(
        cls,
        value: str,
    ) -> str:
        if not value.strip():
            raise ValueError(
                "Reasoning cannot be empty",
            )

        return value
