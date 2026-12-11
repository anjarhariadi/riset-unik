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
    return AnalyzeResponse(summarize_similarity=summarize_similarity([p.similarity for p in papers]), results=papers)


# summarize_similarity knobs; the 0.60/0.75 edges match web/src/features/analyze/bands.ts
TOP_K = 10
CROWD_WEIGHT = 0.5
CROWD_LOW, CROWD_HIGH = 0.60, 0.75


def summarize_similarity(sims: list[float]) -> float:
    """S = s1 + (1 - s1) * beta * c, from similarities sorted high to low.

    Anchored on the closest paper: one near-duplicate is enough to make a topic unsafe, and the
    many loosely related titles can't dilute it like a mean would. c is how crowded the top k are
    (0 below CROWD_LOW, 1 above CROWD_HIGH, linear between), so many close papers push it higher.
    """
    if not sims:
        return 0.0
    top = sims[0]
    crowd = float(np.mean(np.clip((np.array(sims[:TOP_K]) - CROWD_LOW) / (CROWD_HIGH - CROWD_LOW), 0, 1)))
    return top + (1 - top) * CROWD_WEIGHT * crowd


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
