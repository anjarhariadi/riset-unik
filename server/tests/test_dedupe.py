import unittest

from models.schemas import PaperResult
from utils.similarity import dedupe


def paper(title, link, sim):
    return PaperResult(title=title, link=link, similarity=sim)


class DedupeTest(unittest.TestCase):
    def test_drops_same_title_or_doi_keeps_first(self):
        results = [
            paper("Causal Returns to Education", "https://doi.org/10.1/ABC", 0.9),
            paper("causal returns to education.", "https://ssrn.com/x", 0.8),
            paper("Other title", "https://doi.org/10.1/abc", 0.7),
            paper("Different paper", "https://openalex.org/W1", 0.6),
        ]
        self.assertEqual([p.similarity for p in dedupe(results)], [0.9, 0.6])


if __name__ == "__main__":
    unittest.main()
