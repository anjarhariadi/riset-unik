import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from services import topic_generator

SETTINGS = SimpleNamespace(
    llm_providers="groq, bogus, gemini",
    groq_api_key="k", groq_model="m",
    google_api_key="k", gemini_model="m",
)
REAL_CLIENT = httpx.AsyncClient


def client_with(handler):
    return lambda **kw: REAL_CLIENT(transport=httpx.MockTransport(handler), **kw)


def ok(content):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


class GenerateTopicTest(unittest.IsolatedAsyncioTestCase):
    async def run_with(self, handler, settings=SETTINGS):
        with patch.object(topic_generator.config, "get_settings", return_value=settings), \
             patch.object(topic_generator.httpx, "AsyncClient", client_with(handler)):
            return await topic_generator.generate_topic("deskripsi")

    async def test_falls_back_to_next_provider_on_rate_limit(self):
        hosts = []

        def handler(req):
            hosts.append(req.url.host)
            if "groq" in req.url.host:
                return httpx.Response(429)
            return ok(json.dumps({"topic_id": "a", "topic_en": "b"}))

        result = await self.run_with(handler)
        self.assertEqual((result.topic_id, result.topic_en), ("a", "b"))
        self.assertEqual(hosts, ["api.groq.com", "generativelanguage.googleapis.com"])

    async def test_provider_without_key_is_skipped(self):
        hosts = []

        def handler(req):
            hosts.append(req.url.host)
            return ok(json.dumps({"topic_id": "a", "topic_en": "b"}))

        await self.run_with(handler, SimpleNamespace(**{**vars(SETTINGS), "groq_api_key": ""}))
        self.assertEqual(hosts, ["generativelanguage.googleapis.com"])

    async def test_bad_json_or_empty_topic_falls_through_to_none(self):
        replies = iter([ok("not json"), ok(json.dumps({"topic_id": "", "topic_en": "b"}))])
        self.assertIsNone(await self.run_with(lambda req: next(replies)))


if __name__ == "__main__":
    unittest.main()
