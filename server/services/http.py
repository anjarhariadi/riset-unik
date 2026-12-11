import logging

import httpx

log = logging.getLogger(__name__)


async def get_json(url: str, params: dict | None = None, headers: dict | None = None) -> dict:
    """GET a JSON API; a paper source that fails just contributes nothing, so errors become {}."""
    try:
        async with httpx.AsyncClient(headers={"User-Agent": "Mozilla/5.0", **(headers or {})}) as client:
            r = await client.get(url, params=params)
            r.raise_for_status()
            return r.json()
    except httpx.HTTPStatusError as e:
        # not str(e): it contains the full URL, query string and api_key included
        log.warning("%s failed: HTTP %s", url, e.response.status_code)
    except (httpx.HTTPError, ValueError) as e:
        log.warning("%s failed: %r", url, e)
    return {}
