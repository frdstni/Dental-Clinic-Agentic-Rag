"""Opt-in paired study of the two online ranking paths with a bounded LLM budget."""

import json
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from time import perf_counter

from dental_rag.application.jina import ClinicRanking, jina_services
from dental_rag.application.rag_service import RagService
from dental_rag.config.settings import settings
from dental_rag.evaluation.metrics import Case, Result, evaluate, parse_cases, summarize
from dental_rag.ingestion.clinic_terms import split_hours_and_detail
from dental_rag.llm.openai_llm import OpenAILLM
from dental_rag.reranking.base import Reranker
from dental_rag.reranking.online import LLMReranker
from dental_rag.retrieval.models import RetrievalResult
from dental_rag.retrieval.pipeline import RetrievalPipeline
from dental_rag.retrieval.quality_checker import RetrievalQualityChecker
from dental_rag.usage import TokenUsage


class FixedPool:
    def __init__(self, results: list[RetrievalResult]) -> None:
        self.results = results

    def retrieve(self, query: str, limit: int = 5) -> list[RetrievalResult]:
        return self.results[:limit]


class MeasuredRanker:
    """One question per instance. Reuse its response when switching MMR on."""

    def __init__(self, provider: Reranker) -> None:
        self.provider = provider
        self.inputs: list[str] = []
        self.ranked: list[RetrievalResult] = []
        self.ms = 0.0

    def rerank(
        self, query: str, results: list[RetrievalResult], limit: int = 5
    ) -> list[RetrievalResult]:
        ids = [r.id for r in results]
        if self.inputs:
            if ids != self.inputs:
                raise ValueError("Candidate order changed between runs")
        else:
            self.inputs = ids
            start = perf_counter()
            self.ranked = self.provider.rerank(query, results, len(results))
            self.ms = (perf_counter() - start) * 1000
        return self.ranked[:limit]


def check_case(
    case: Case, pool: FixedPool, vector_path: RetrievalPipeline, jina: Reranker, llm: Reranker
) -> tuple[dict[str, Result], dict]:
    rows = {}
    timings = {}
    inputs = None
    gate = RetrievalQualityChecker()
    for name, provider in (("rules", None), ("jina", jina), ("llm", llm)):
        measured = MeasuredRanker(provider) if provider else None
        rank = ClinicRanking(measured)
        for diversify in (False, True):
            pipeline = RetrievalPipeline(
                pool,
                rank,
                vector_path.embedding_model if diversify else None,
                vector_path.mmr_selector if diversify else None,
            )
            label = name + ("_mmr" if diversify else "")
            rows[label] = evaluate(case, RagService(pipeline, gate), 5)
        if measured is not None:
            if inputs is not None and inputs != measured.inputs:
                raise ValueError("Rerankers received different candidates")
            inputs = measured.inputs
            if inputs:
                timings[name] = round(measured.ms, 1)
                rows[name + "_raw"] = evaluate(
                    case, RagService(FixedPool(measured.ranked), gate), 5
                )
    return rows, {"inputs": inputs, "remote_ms": timings}


def paired_summary(rows: list[Result]) -> dict:
    summary = summarize(rows, 5)
    # Retrieval runs share a fixed pool and reuse ranking responses for MMR.
    # Report only the independently measured provider times.
    del summary["retrieval_mean_ms"], summary["retrieval_p95_ms"]
    summary["complete_in_top_two"] = sum(
        r.complete_at_rank is not None and r.complete_at_rank <= 2 for r in rows
    )
    return summary


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--documents", type=Path, default=Path("clinic_docs"))
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose a new report file")
    all_cases = {
        c.id: c
        for file in ("cases", "additional", "ranking", "paraphrases", "regression", "holdout")
        for c in parse_cases(Path(f"evaluation/{file}.json").read_bytes())
    }
    if len(set(args.ids)) != len(args.ids) or not set(args.ids) <= all_cases.keys():
        parser.error("Supply unique known question IDs")
    cases = [all_cases[i] for i in args.ids]
    if any(len(split_hours_and_detail(c.question)) != 1 for c in cases):
        parser.error("Choose single retrieval queries to bound provider calls")
    llm = OpenAILLM.free_ranker()
    llm.usage = TokenUsage()
    by_stage: dict[str, list[Result]] = {}
    timings: dict[str, list[float]] = {}
    details = {}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with jina_services(args.documents, benchmark=True) as s:
        pipe = s["mmr"].retriever
        assert isinstance(pipe, RetrievalPipeline) and isinstance(pipe.reranker, ClinicRanking)
        jina = pipe.reranker.api
        assert jina is not None
        for case in cases:
            pool = FixedPool(pipe.retriever.retrieve(case.question, 10))
            rows, meta = check_case(case, pool, pipe, jina, LLMReranker(llm))
            for name, ms in meta["remote_ms"].items():
                timings.setdefault(name, []).append(ms)
            for key, row in rows.items():
                by_stage.setdefault(key, []).append(row)
            details[case.id] = {
                **meta,
                "ranks": {k: r.relevant_ranks for k, r in rows.items()},
                "complete_at": {k: r.complete_at_rank for k, r in rows.items()},
                "failures": [k for k, r in rows.items() if not r.passed],
            }
            report = {
                "requested": args.ids,
                "model": settings.openai_chat_model,
                "llm_usage": asdict(llm.usage),
                "jina_tokens": getattr(jina, "tokens", None),
                "mean_remote_ms": {k: fmean(v) for k, v in timings.items()},
                "summary": {k: paired_summary(v) for k, v in by_stage.items()},
                "results": details,
            }
            args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(case.id, meta["remote_ms"], details[case.id]["complete_at"], flush=True)


if __name__ == "__main__":
    main()
