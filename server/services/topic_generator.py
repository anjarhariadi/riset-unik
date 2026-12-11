import logging

import httpx

from config import config
from models.schemas import TopicResult

log = logging.getLogger(__name__)

# name -> (OpenAI-compatible base URL, Settings field for the key, Settings field for the model)
PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "groq_api_key", "groq_model"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "google_api_key", "gemini_model"),
}

PROMPT = """
Berikut ini adalah sebuah deskripsi mengenai sebuah ide topik penelitian:
{topic_desc}

Berdasarkan deskripsi tersebut, susunlah sebuah topik penelitian yang padat berdasarkan kata kunci yang ada di deskripsi tersebut.
Topik yang kamu buat haruslah sedemikian sehingga bisa dipakai pakai search engine penelitian seperti google scholar, semantic scholar, dll sehingga bisa mencari referensi penelitian dari topik tersebut.

Kamu harus memberikan respon berupa topik penelitian yang tepat dan padat dan dalam dua bahasa yakni bahasa indonesia dan bahasa inggris.
Jawab hanya dengan JSON berbentuk: {{"topic_id": "<topik bahasa indonesia>", "topic_en": "<topik bahasa inggris>"}}
"""


async def generate_topic(topic_desc: str) -> TopicResult | None:
    """Try each provider in LLM_PROVIDERS order; fall through on rate limit or any failure."""
    settings = config.get_settings()
    async with httpx.AsyncClient(timeout=30) as client:
        for name in (n.strip() for n in settings.llm_providers.split(",")):
            if name not in PROVIDERS:
                log.warning("unknown provider: %s", name)
                continue
            base_url, key_field, model_field = PROVIDERS[name]
            api_key = getattr(settings, key_field)
            if not api_key:
                continue
            try:
                r = await client.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": getattr(settings, model_field),
                        "messages": [{"role": "user", "content": PROMPT.format(topic_desc=topic_desc)}],
                        "response_format": {"type": "json_object"},
                    },
                )
                r.raise_for_status()
                return TopicResult.model_validate_json(r.json()["choices"][0]["message"]["content"])
            # pydantic's ValidationError is a ValueError
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as e:
                log.warning("%s failed: %r", name, e)
    return None
