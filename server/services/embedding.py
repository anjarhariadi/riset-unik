from functools import cache

from model2vec import StaticModel

from config import config
from models.schemas import PaperResult


@cache
def model() -> StaticModel:
    return StaticModel.from_pretrained(config.get_settings().m2v_model_id)


def score(topic: str, papers: list[dict], lang: str | None = None) -> list[PaperResult]:
    """Cosine similarity of each paper title to the topic (potion embeddings are unit-length, so a dot product)."""
    if not papers:
        return []
    embeddings = model().encode([topic] + [p["title"] for p in papers])
    sims = embeddings[1:] @ embeddings[0]
    return [PaperResult(**p, similarity=float(s), lang=lang) for p, s in zip(papers, sims)]
