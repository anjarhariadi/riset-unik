from config import config
from services.http import get_json


async def search_openalex(topic: str, limit: int) -> list[dict]:
    data = await get_json("https://api.openalex.org/works", {
        "search": topic, "per_page": limit, "api_key": config.get_settings().openalex_api_key,
    })
    results = []
    for item in data.get("results", []):
        if not item.get("title"):
            continue
        source = (item.get("primary_location") or {}).get("source") or {}
        results.append({
            "title": item["title"],
            # OpenAlex already returns the DOI as a full https://doi.org/ URL
            "link": item.get("doi") or f"https://openalex.org/{item.get('id', '').split('/')[-1]}",
            "source": "OpenAlex",
            "year": item.get("publication_year"),
            "venue": source.get("display_name"),
        })
    return results
