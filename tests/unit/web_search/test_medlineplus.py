from io import BytesIO
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

from dental_rag.llm.base import LLM
from dental_rag.web_search.medlineplus import MedlinePlusSearch
from dental_rag.web_search.models import WebSearchResult


def test_search_uses_translated_terms_and_reads_medlineplus_results() -> None:
    llm = Mock(spec=LLM)
    llm.generate.return_value = "Gum disease"
    response = BytesIO(b"""
        <nlmSearchResult><list>
            <document url="https://medlineplus.gov/gumdisease.html">
                <content name="title"><span>Gum</span> Disease</content>
                <content name="FullSummary">&lt;p&gt;Educational summary.&lt;/p&gt;</content>
            </document>
            <document url="https://example.com/other">
                <content name="title">Other source</content>
                <content name="snippet">External content.</content>
            </document>
        </list></nlmSearchResult>
    """)
    with patch("dental_rag.web_search.medlineplus.urlopen", return_value=response) as urlopen:
        results = MedlinePlusSearch(llm).search("بیماری لثه چیست؟")

    url = urlsplit(urlopen.call_args.args[0])
    assert url.netloc == "wsearch.nlm.nih.gov"
    assert parse_qs(url.query)["term"] == ["Gum disease"]
    assert results == [
        WebSearchResult("Gum Disease", "Educational summary.", "https://medlineplus.gov/gumdisease.html"),
    ]
