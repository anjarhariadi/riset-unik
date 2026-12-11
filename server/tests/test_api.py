import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import main
from services import analyze

client = TestClient(main.app)  # not used as a context manager, so the model is never loaded


class ValidationTest(unittest.TestCase):
    def test_bad_input_is_400_with_plain_message(self):
        r = client.post("/analyze-topic", json={"topic": "terlalu pendek"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json(), {"detail": "Topik harus terdiri dari minimal 5 kata."})

    def test_yapping_needs_15_words(self):
        r = client.post("/generate-topic", json={"topic": "  satu dua tiga  "})
        self.assertEqual(r.status_code, 400)
        self.assertIn("minimal 15 kata", r.json()["detail"])


class SearchAllTest(unittest.IsolatedAsyncioTestCase):
    async def test_crashing_source_is_skipped(self):
        async def ok(topic, limit):
            return [{"title": "t", "link": "#"}]

        async def boom(topic, limit):
            raise KeyError("url")

        with patch.object(analyze, "SOURCES", (ok, boom, ok)):
            self.assertEqual(len(await analyze.search_all("x")), 2)


if __name__ == "__main__":
    unittest.main()
