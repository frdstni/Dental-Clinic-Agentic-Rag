"""Compare Jina stages on identical labeled questions and sentence boundaries."""

import json
from argparse import ArgumentParser
from collections.abc import Sequence
from pathlib import Path

from dental_rag.agent.answer import AnswerGenerator
from dental_rag.agent.state import AgentState
from dental_rag.application.jina import ClinicRanking, jina_services
from dental_rag.application.rag_service import RagService
from dental_rag.config.settings import settings
from dental_rag.evaluation.adaptive import CappedRanker, plan_routes
from dental_rag.evaluation.metrics import Case, evaluate, parse_cases, summarize
from dental_rag.ingestion.clinic_terms import split_hours_and_detail
from dental_rag.llm.openai_llm import OpenAILLM
from dental_rag.reranking.online import AdaptiveReranker, LLMReranker
from dental_rag.retrieval.models import RetrievalResult
from dental_rag.retrieval.pipeline import RetrievalPipeline
from dental_rag.retrieval.retriever import Retriever


class SampleAnswers(AnswerGenerator):
    def run(self, state: AgentState) -> AgentState:
        result = super().run(state)
        print(json.dumps(result["answer"], ensure_ascii=True), flush=True)
        return result


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--documents", type=Path, default=Path("clinic_docs"))
    parser.add_argument("--answer-ids", nargs="+", default=[])
    parser.add_argument("--clinic-only", action="store_true")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--cases", type=Path)
    sources.add_argument("--suite", action="store_true", help="Use all development cases")
    parser.add_argument(
        "--cached-only",
        action="store_true",
        help="Compare BM25 with rule-based ranking and stored passage vectors",
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--adaptive-max-calls",
        type=int,
        help="Opt into adaptive evaluation. Zero only plans routes (uses Jina embeddings).",
    )
    args = parser.parse_args()
    budget = args.adaptive_max_calls
    if budget is not None and (
        budget < 0 or args.cached_only or args.answer_ids or args.clinic_only
    ):
        parser.error("Use a nonnegative adaptive budget without generation or restricted stages")
    if args.cached_only and (args.answer_ids or args.clinic_only):
        parser.error("--cached-only cannot use generation or --clinic-only")
    if not args.cached_only and not settings.jina_api_key:
        parser.error("Set JINA_API_KEY in .env")
    if args.report and args.report.exists():
        parser.error("Choose a new report filename")
    names = ["cases", "additional"]
    if args.suite:
        names.extend(["ranking", "paraphrases", "regression"])
    cases = (
        parse_cases(args.cases.read_bytes())
        if args.cases
        else [
            c for name in names for c in parse_cases(Path(f"evaluation/{name}.json").read_bytes())
        ]
    )
    if len({c.id for c in cases}) != len(cases):
        parser.error("Duplicate IDs across case files")
    generator = None
    if args.answer_ids:
        if not set(args.answer_ids) <= {c.id for c in cases if c.evidence}:
            parser.error("Choose answerable case IDs")
        if (
            settings.openai_base_url != "https://openrouter.ai/api/v1"
            or not settings.openai_chat_model.endswith(":free")
        ):
            parser.error("Answer sampling requires a free OpenRouter model")
        generator = SampleAnswers(OpenAILLM())
    report: dict[str, dict] = {}
    traces: dict[str, list[dict[str, object]]] = {}

    def observe(case: Case, items: Sequence[RetrievalResult]) -> None:
        # Record score transitions without persisting patient questions, text or vectors.
        traces[case.id] = [
            {
                "id": item.id,
                "score": item.score,
                "dense": item.hybrid_scores.dense if item.hybrid_scores else None,
                "sparse": item.hybrid_scores.sparse if item.hybrid_scores else None,
                "jina": item.rerank_score,
                "llm_rank": item.llm_rank,
                "mmr_relevance": item.mmr_relevance,
            }
            for item in items
        ]

    with jina_services(args.documents, benchmark=True, cached_only=args.cached_only) as services:
        if not args.cached_only and isinstance(dense := services["dense"].retriever, Retriever):
            dense.embedding_model.embed(
                [part for case in cases for part in split_hours_and_detail(case.question)]
            )
        capped = None
        if budget is not None:
            base = services["mmr"]
            pipe = base.retriever
            assert isinstance(pipe, RetrievalPipeline) and isinstance(pipe.reranker, ClinicRanking)
            jina = pipe.reranker.api
            assert jina is not None
            routes = plan_routes(pipe, cases)
            needed = sum(v.count("llm") for v in routes.values())
            plan = {
                "routes": routes,
                "llm_calls": needed,
                "jina_calls": sum(v.count("jina") for v in routes.values()),
            }
            print("adaptive plan", json.dumps(plan), flush=True)
            if budget == 0:
                if args.report:
                    args.report.parent.mkdir(parents=True, exist_ok=True)
                    args.report.write_text(json.dumps(plan, indent=2), encoding="utf-8")
                return
            if needed > budget:
                parser.error(f"Plan needs {needed} LLM calls. No OpenRouter requests sent.")
            capped = CappedRanker(LLMReranker(OpenAILLM.free_ranker()), budget)
            services["adaptive_mmr"] = RagService(
                RetrievalPipeline(
                    pipe.retriever,
                    ClinicRanking(AdaptiveReranker(jina, capped)),
                    pipe.embedding_model,
                    pipe.mmr_selector,
                ),
                base.quality_checker,
                split_query=base.split_query,
            )
        for stage, service in services.items():
            if args.clinic_only and stage not in {"bm25", "clinic"}:
                continue
            traces = {}
            rows = []
            for case in cases:
                sample = stage in {"bm25", "clinic"} and case.id in args.answer_ids
                row = evaluate(
                    case,
                    service,
                    5,
                    generator=generator if sample else None,
                    observe=observe if args.report else None,
                )
                if row.generation_error:
                    raise SystemExit(f"Generation stopped: {row.generation_error}")
                rows.append(row)
            summary = summarize(rows, 5)
            summary["complete_in_top_two"] = sum(
                r.complete_at_rank is not None and r.complete_at_rank <= 2 for r in rows
            )
            report[stage] = {
                "cached_only": args.cached_only,
                "jina_mmr_lambda": settings.jina_mmr_lambda,
                "summary": summary,
                "failures": [r.id for r in rows if not r.passed],
                "ranks": {r.id: r.relevant_ranks for r in rows},
                "complete_at_rank": {r.id: r.complete_at_rank for r in rows},
                "top_hits": traces,
                "accepted": [r.id for r in rows if r.accepted],
                "sample": {r.id: r.answer_terms_passed for r in rows if r.id in args.answer_ids},
            }
            if stage == "adaptive_mmr" and capped is not None:
                report[stage]["plan"] = plan
                report[stage]["llm_calls"] = capped.calls
                report[stage]["model"] = settings.openai_chat_model
            print(stage, json.dumps(summary), flush=True)
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
