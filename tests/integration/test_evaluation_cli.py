import json
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from openai import APIStatusError

from dental_rag.config.settings import settings
from dental_rag.evaluation import cli


def test_offline_evaluation_writes_metrics_without_clinic_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(settings, "hybrid_enabled", True)
    monkeypatch.setattr(settings, "hyde_enabled", True)
    monkeypatch.setattr(cli, "OpenAILLM", Mock(side_effect=AssertionError))
    monkeypatch.setattr(cli, "create_rag_service", Mock(side_effect=AssertionError))
    report = tmp_path / "reports" / "summary.json"
    cli.main(["--documents", "evaluation/sample", "--report", str(report)])
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["estimated_usd"] == 0
    assert data["summary"]["answerable"] == 16
    assert data["summary"]["unanswerable"] == 8
    assert data["summary"]["answer_term_pass_rate"] is None
    assert len(data["results"]) == 24
    assert all("question" not in row and "content" not in row for row in data["results"])


def test_strict_mode_and_report_protection(tmp_path: Path) -> None:
    cases = tmp_path / "cases.json"
    cases.write_text('[{"id":"wrong","question":"پنجشنبه","evidence":[]}]', encoding="utf-8")
    report = tmp_path / "results.json"
    args = ["--documents", "evaluation/sample", "--cases", str(cases), "--report", str(report)]
    with pytest.raises(SystemExit) as error:
        cli.main([*args, "--strict"])
    assert error.value.code == 1
    assert json.loads(report.read_text(encoding="utf-8"))["failures"] == ["wrong"]
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2


def test_provider_denial_still_writes_full_retrieval_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "test")
    response = httpx.Response(403, request=httpx.Request("POST", "https://example.com"))
    llm = Mock()
    llm.generate.side_effect = APIStatusError("private response", response=response, body=None)
    monkeypatch.setattr(cli, "OpenAILLM", Mock(return_value=llm))
    report = tmp_path / "blocked.json"

    with pytest.raises(SystemExit) as error:
        cli.main(["--documents", "evaluation/sample", "--generate", "--report", str(report),
                  "--strict"])

    assert error.value.code == 1
    raw_report = report.read_text(encoding="utf-8")
    data = json.loads(raw_report)
    llm.generate.assert_called_once()
    assert data["generation_blocked"] == "http_403"
    assert data["summary"]["retrieval_passed"] == 24
    assert data["summary"]["generation_unavailable"] == 16
    assert data["summary"]["answer_term_pass_rate"] is None
    assert data["results"][1]["generation_error"] == "skipped_after_provider_error"
    assert "private response" not in raw_report


@pytest.mark.parametrize("args", [["-k", "0"], ["--rates", "1", "-1", "2"], ["--generate"]])
def test_invalid_or_unconfigured_live_run(args: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "")
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_vector_evaluation_with_simulated_api_usage(
    mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "qdrant_path", tmp_path / "db")
    monkeypatch.setattr(settings, "qdrant_collection_name", "evaluation")
    monkeypatch.setattr(settings, "openai_api_key", "test")
    monkeypatch.setattr(settings, "hybrid_enabled", mode == "dense")
    for feature in ("reranker_enabled", "mmr_enabled", "hyde_enabled"):
        monkeypatch.setattr(settings, feature, False)
    store = cli.QdrantVectorStore("evaluation", path=settings.qdrant_path)
    try:
        store.create_collection(2)
        store.add(
            [[1.0, 0.0]],
            [
                {
                    "source_path": (tmp_path / "hours.txt").as_posix(),
                    "source": "hours.txt",
                    "content": "open Saturday",
                    "chunk_index": 0,
                }
            ],
        )
    finally:
        store.client.close()

    chat = Mock()
    chat.return_value.chat.completions.create.return_value = Mock(
        choices=[Mock(message=Mock(content="open Saturday"))],
        usage=Mock(prompt_tokens=100, completion_tokens=5),
    )
    embed = Mock()
    embed.return_value.embeddings.create.return_value = Mock(
        data=[Mock(embedding=[1.0, 0.0])], usage=Mock(prompt_tokens=10)
    )
    monkeypatch.setattr("dental_rag.llm.openai_llm.OpenAI", chat)
    monkeypatch.setattr("dental_rag.embeddings.openai_embedding.OpenAI", embed)
    cases = tmp_path / "questions.json"
    cases.write_text(
        '[{"id":"hours","question":"are you open Saturday",'
        '"evidence":[{"source":"hours.txt","phrase":"open Saturday"}],'
        '"answer_terms":["Saturday"]}]',
        encoding="utf-8",
    )
    report = tmp_path / "report.json"
    cli.main(
        [
            "--mode",
            mode,
            "--cases",
            str(cases),
            "--generate",
            "--strict",
            "--report",
            str(report),
            "--rates",
            "1",
            "2",
            "3",
        ]
    )
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["summary"]["answer_term_pass_rate"] == 1.0
    assert result["estimated_usd"] == pytest.approx(140 / 1_000_000)
    assert result["usage"]["embedding_calls"] == 1
