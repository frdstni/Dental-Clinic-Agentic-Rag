import json
from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import asdict
from math import isfinite
from pathlib import Path

from dental_rag.agent.answer import AnswerGenerator
from dental_rag.application.factory import create_bm25_rag_service, create_rag_service
from dental_rag.config.settings import settings
from dental_rag.evaluation.metrics import Result, evaluate, parse_cases, summarize
from dental_rag.llm.openai_llm import OpenAILLM
from dental_rag.usage import TokenUsage
from dental_rag.vector_store.qdrant_store import QdrantVectorStore

_STOP_GENERATION_ERRORS = {"http_401", "http_402", "http_403", "http_429", "connection_error"}


def main(argv: list[str] | None = None) -> None:
    parser = ArgumentParser(description="Evaluate clinic retrieval against labeled questions.")
    parser.add_argument("--cases", type=Path, default=Path("evaluation/cases.json"))
    parser.add_argument("--documents", type=Path, default=Path("clinic_docs"))
    parser.add_argument(
        "--mode",
        choices=["bm25", "dense", "hybrid"],
        default="bm25",
        help="Dense and hybrid use the configured embedding API and Qdrant.",
    )
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Send answerable, accepted questions and passages to the chat API.",
    )
    parser.add_argument(
        "--rates",
        type=float,
        nargs=3,
        metavar=("INPUT", "OUTPUT", "EMBED"),
        help="Prices in USD per million tokens for the configured models.",
    )
    parser.add_argument("--report", type=Path, help="Write a new JSON file with per-case results.")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any case fails.")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("k must be positive")
    if args.report and args.report.exists():
        parser.error("Report already exists. Choose a new filename.")
    rates = None
    if args.rates:
        if any(not isfinite(rate) or rate < 0 for rate in args.rates):
            parser.error("Prices must be finite and nonnegative")
        rates = (args.rates[0], args.rates[1], args.rates[2])

    vector_mode = args.mode != "bm25"
    if (vector_mode or args.generate) and not settings.openai_api_key:
        parser.error("Set OPENAI_API_KEY for live evaluation")
    usage = TokenUsage()
    refine = vector_mode and settings.hyde_enabled
    generation_blocked = None
    try:
        cases = parse_cases(args.cases.read_bytes())
        with ExitStack() as stack:
            if vector_mode:
                if not settings.qdrant_path.is_dir():
                    parser.error("Index the clinic documents first")
                store = QdrantVectorStore(
                    settings.qdrant_collection_name,
                    path=settings.qdrant_path,
                    include_vectors=settings.mmr_enabled,
                )
                stack.callback(store.client.close)
                if not store.client.collection_exists(store.collection_name):
                    parser.error("The selected Qdrant collection does not exist")
                service = create_rag_service(hybrid=args.mode == "hybrid", store=store, usage=usage)
            else:
                service = create_bm25_rag_service(args.documents)
            generator = AnswerGenerator(OpenAILLM(usage=usage)) if args.generate else None
            rows: list[Result] = []
            for case in cases:
                row = evaluate(case, service, args.k, generator=generator, refine=refine)
                if generation_blocked and case.evidence:
                    if row.accepted:
                        row.generation_error = "skipped_after_provider_error"
                    else:
                        row.answer_terms_passed = False
                if row.generation_error in _STOP_GENERATION_ERRORS:
                    generation_blocked = row.generation_error
                    generator = None
                rows.append(row)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    summary = summarize(rows, args.k)
    report = {
        "mode": args.mode,
        "k": args.k,
        "generate": args.generate,
        "hyde": refine,
        "embedding_model": settings.openai_embedding_model if vector_mode else None,
        "chat_model": settings.openai_chat_model if args.generate or refine else None,
        "reranker": settings.reranker_model_name
        if vector_mode and settings.reranker_enabled
        else None,
        "mmr": vector_mode and settings.mmr_enabled,
        "summary": summary,
        "generation_blocked": generation_blocked,
        "usage": asdict(usage),
        "rates_usd_per_million": rates,
        "estimated_usd": usage.cost(rates),
        "failures": [r.id for r in rows if not r.passed],
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        details = [{**asdict(r), "passed": r.passed, "failure": r.failure} for r in rows]
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump({**report, "results": details}, stream, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2))
    if args.strict and report["failures"]:
        raise SystemExit(1)
