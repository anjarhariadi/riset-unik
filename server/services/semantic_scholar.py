from config import config
from services.http import get_json


async def search_s2(topic: str, limit: int) -> list[dict]:
    data = await get_json(
        "https://api.semanticscholar.org/graph/v1/paper/search",
        {"query": topic, "limit": limit, "fields": "title,year,venue"},
        {"x-api-key": config.get_settings().s2_api_key},
    )
    return [
        {
            "title": item["title"], "link": f"https://www.semanticscholar.org/paper/{item.get('paperId', '')}",
            "source": "Semantic Scholar", "year": item.get("year"), "venue": item.get("venue") or None,
        }
        for item in data.get("data", []) if item.get("title")
    ]
