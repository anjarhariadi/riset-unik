import unittest

from services.analyze import summarize_similarity


class SummarizeSimilarityTest(unittest.TestCase):
    def test_one_near_duplicate_is_not_diluted(self):
        self.assertGreaterEqual(summarize_similarity([0.82] + [0.3] * 119), 0.82)

    def test_crowd_of_close_papers_raises_score(self):
        crowded = summarize_similarity([0.72] * 8 + [0.3] * 100)
        lonely = summarize_similarity([0.72] + [0.3] * 100)
        self.assertGreater(crowded, 0.75)
        self.assertLess(lonely, 0.75)

    def test_nothing_close_returns_top(self):
        self.assertAlmostEqual(summarize_similarity([0.55, 0.5, 0.3]), 0.55)

    def test_bounds(self):
        self.assertEqual(summarize_similarity([]), 0.0)
        self.assertLessEqual(summarize_similarity([1.0] * 20), 1.0)


if __name__ == "__main__":
    unittest.main()
