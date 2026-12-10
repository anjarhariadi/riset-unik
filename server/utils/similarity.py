import re
import numpy as np
from models.schemas import PaperResult


def get_avg_similarity_score(titles: list[PaperResult]):
    return np.mean([item.similarity for item in titles]) if titles else 0.0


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
