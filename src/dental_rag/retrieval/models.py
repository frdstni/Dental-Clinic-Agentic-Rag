from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class HybridScores:
    dense: float
    sparse: float


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    id: str
    score: float
    payload: dict[str, object]
    hybrid_scores: HybridScores | None = None
    embedding: list[float] | None = field(default=None, repr=False, compare=False)
    query_embedding: list[float] | None = field(default=None, repr=False, compare=False)
    mmr_relevance: float | None = None
    matched_terms: frozenset[str] = frozenset()
    rerank_score: float | None = None
    llm_rank: int | None = None

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError(
                "id cannot be blank"
            )

        if self.score < 0:
            raise ValueError(
                "score cannot be negative"
            )

@dataclass(frozen=True, slots=True)
class RetrievalQuality:
    passed: bool
    reason: str

    def __post_init__(self) -> None:
        if not self.reason.strip():
            raise ValueError(
                "reason cannot be blank"
            )
