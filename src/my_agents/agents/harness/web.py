"""Local SearXNG search with page access scoped to one agent run."""

import asyncio
from typing import Annotated
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup
from markdownify import MarkdownConverter
from pydantic import BaseModel, Field
from pydantic_ai import FunctionToolset
from pydantic_ai.models import safe_download

from my_agents import timing
from my_agents.validation import NonEmpty, Timeout

PageSize = Annotated[int, Field(ge=1, le=20000)]


class _Result(BaseModel):
    url: str
    title: str = ""
    content: str | None = None


class _SearchResponse(BaseModel):
    results: list[_Result]


def _extract(body: bytes, encoding: str | None, url: str, markdown: bool) -> str:
    soup = BeautifulSoup(body, "html.parser", from_encoding=encoding)
    for tag in soup.select("script, style, noscript, template"):
        tag.decompose()
    if markdown:
        for link in soup.select("a[href]"):
            link["href"] = urljoin(url, str(link["href"]))
        return MarkdownConverter().convert_soup(soup).strip()
    main = soup.find("main") or soup.find("article") or soup
    return main.get_text("\n", strip=True)


def _failure(message: str) -> str:
    timing.mark_failure()
    return message


def web_tools(port: int) -> FunctionToolset:
    tools = FunctionToolset()
    returned: set[str] = set()

    @tools.tool_plain
    async def search(
        query: NonEmpty,
        timeout_sec: Timeout,
        language: str = "ja",
        limit: Annotated[int, Field(ge=1)] = 5,
        page: Annotated[int, Field(ge=1)] = 1,
    ) -> list[dict[str, str]] | str:
        """Search public keywords only with a positive timeout in seconds, without an upper limit."""
        params = {"q": query, "language": language, "format": "json", "pageno": str(page)}
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=timeout_sec) as client:
                response = await client.post(f"http://127.0.0.1:{port}/search", data=params)
                response.raise_for_status()
                results = _SearchResponse.model_validate_json(response.content).results
            hits = [
                {"url": item.url, "title": item.title, "snippet": item.content or ""}
                for item in results[:limit]
                if item.url
            ]
        except (httpx.HTTPError, ValueError):
            return _failure("Search failed. Check the local SearXNG service and JSON format.")
        for hit in hits:
            returned.add(hit["url"])
        return hits

    async def fetch(url: str, timeout_sec: int, offset: int, max_chars: int, markdown: bool) -> dict | str:
        if url not in returned:
            return _failure("URL not returned by search in this run. Search again first.")
        try:
            response = await safe_download(url, max_bytes=4 * 1024 * 1024, max_redirects=5, timeout=timeout_sec)
            media_type = response.headers.get("content-type", "").split(";")[0].lower()
            if media_type not in {"text/html", "application/xhtml+xml", "text/plain"}:
                return _failure("Not a text page.")
            if media_type == "text/plain":
                text = response.text
            else:
                text = await asyncio.to_thread(_extract, response.content, response.charset_encoding, url, markdown)
        except (httpx.HTTPError, ValueError, OSError, RecursionError):
            return _failure("Page unavailable or blocked.")
        end = offset + max_chars
        return {"markdown" if markdown else "text": text[offset:end], "next_offset": end if end < len(text) else None}

    @tools.tool_plain
    async def read_page(
        url: str, timeout_sec: Timeout, offset: Annotated[int, Field(ge=0)] = 0, max_chars: PageSize = 4000
    ) -> dict | str:
        """Read text from a search result in this run with a positive timeout in seconds, without an upper limit."""
        return await fetch(url, timeout_sec, offset, max_chars, False)

    @tools.tool_plain
    async def scrape_page(
        url: str, timeout_sec: Timeout, offset: Annotated[int, Field(ge=0)] = 0, max_chars: PageSize = 4000
    ) -> dict | str:
        """Read Markdown with links from a search result in this run.

        timeout_sec is a positive number of seconds without an upper limit.
        """
        return await fetch(url, timeout_sec, offset, max_chars, True)

    return tools
