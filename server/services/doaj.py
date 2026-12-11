from urllib.parse import quote

from services.http import get_json


async def search_doaj(topic: str, limit: int) -> list[dict]:
    # DOAJ takes the query as a path segment, so "/" must be escaped too
    data = await get_json(f"https://doaj.org/api/v2/search/articles/{quote(topic, safe='')}", {"pageSize": limit})
    results = []
    for item in data.get("results", []):
        bib = item.get("bibjson", {})
        if not bib.get("title"):
            continue
        links = bib.get("link", [])
        year = bib.get("year")
        results.append({
            "title": bib["title"], "link": links[0]["url"] if links else "#", "source": "DOAJ",
            "year": int(year) if str(year).isdigit() else None,
            "venue": bib.get("journal", {}).get("title"),
        })
    return results
