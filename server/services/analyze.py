import asyncio
import logging
import re

import numpy as np

from models.schemas import AnalyzeResponse, PaperResult, TopicResult
from services.doaj import search_doaj
from services.embedding import score
from services.openalex import search_openalex
from services.semantic_scholar import search_s2

log = logging.getLogger(__name__)

RESULTS_PER_SOURCE = 40
SOURCES = (search_doaj, search_openalex, search_s2)


async def search_all(topic: str) -> list[dict]:
    """Query every source concurrently; a source that crashes is logged and skipped."""
    results = await asyncio.gather(*(s(topic, RESULTS_PER_SOURCE) for s in SOURCES), return_exceptions=True)
    papers = []
    for source, result in zip(SOURCES, results):
        if isinstance(result, Exception):
            log.warning("%s crashed: %r", source.__name__, result)
        else:
            papers += result
    return papers


async def _search_and_score(topic: str, lang: str | None = None) -> list[PaperResult]:
    # encoding is CPU-bound, keep it off the event loop
    return await asyncio.to_thread(score, topic, await search_all(topic), lang)


async def analyze(topic: str) -> AnalyzeResponse:
    return _summarize(await _search_and_score(topic))


async def analyze_bilingual(topics: TopicResult) -> AnalyzeResponse:
    results = await asyncio.gather(_search_and_score(topics.topic_id, "id"), _search_and_score(topics.topic_en, "en"))
    return _summarize(results[0] + results[1])


def _summarize(papers: list[PaperResult]) -> AnalyzeResponse:
    papers = dedupe(sorted(papers, key=lambda p: p.similarity, reverse=True))
    average = float(np.mean([p.similarity for p in papers])) if papers else 0.0
    return AnalyzeResponse(average_similarity=average, results=papers)


def _keys(paper: PaperResult):
    yield "t:" + re.sub(r"[^a-z0-9]", "", paper.title.lower())
    if "doi.org/" in paper.link:
        yield "d:" + paper.link.split("doi.org/", 1)[1].lower()


def dedupe(results: list[PaperResult]) -> list[PaperResult]:
    """Drop papers already seen by normalized title or DOI. Expects results sorted by similarity, so the best score stays."""
    seen, out = set(), []
    for paper in results:
        keys = set(_keys(paper))
        if keys & seen:
            continue
        seen |= keys
        out.append(paper)
    return out
