import re
from html import unescape
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen
from xml.etree import ElementTree

from dental_rag.llm.base import LLM
from dental_rag.web_search.models import WebSearchResult

_ENDPOINT = "https://wsearch.nlm.nih.gov/ws/query"


def _plain_text(element: ElementTree.Element) -> str:
    text = " ".join(element.itertext())
    return " ".join(unescape(re.sub(r"<[^>]*>", " ", text)).split())


class MedlinePlusSearch:
    """Search the National Library of Medicine's English health topics."""

    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    def search(self, query: str, limit: int = 5) -> list[WebSearchResult]:
        if not query.strip() or limit <= 0:
            raise ValueError("Provide a search query and a positive result limit.")

        terms = self.llm.generate(
            "Convert the question into two to four short English search terms "
            "for the MedlinePlus consumer health index. Prefer broad dental topic "
            "names. Omit names and personal details. Return only the search terms.\n\n"
            f"Question: {query}"
        )
        terms = " ".join(re.findall(r"[a-zA-Z]+", terms)[:8])
        if not terms:
            return []

        params = urlencode({
            "db": "healthTopics",
            "term": terms,
            "retmax": limit,
            "tool": "dental_clinic_rag",
        })
        with urlopen(f"{_ENDPOINT}?{params}", timeout=12) as response:
            root = ElementTree.fromstring(response.read())

        if root.tag != "nlmSearchResult" or root.find("error") is not None:
            raise ValueError("MedlinePlus returned an invalid search response.")

        results: list[WebSearchResult] = []
        seen: set[str] = set()
        for document in root.findall("./list/document"):
            url = document.get("url", "")
            parsed_url = urlsplit(url)
            if parsed_url.scheme != "https" or parsed_url.netloc != "medlineplus.gov":
                continue
            if url in seen:
                continue
            fields = {
                element.get("name", "").lower(): _plain_text(element)
                for element in document.findall("content")
            }
            title = fields.get("title", "")
            content = fields.get("fullsummary") or fields.get("snippet", "")
            if title and content:
                results.append(WebSearchResult(title=title, content=content, url=url))
                seen.add(url)
        return results[:limit]
