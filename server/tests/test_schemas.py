import unittest

from models.schemas import PaperResult


def title(t):
    return PaperResult(title=t, link="#", similarity=0).title


class TitleCaseTest(unittest.TestCase):
    def test_capitalizes_each_word_keeping_acronyms(self):
        self.assertEqual(
            title("dampak  COVID-19 terhadap IPM di jawa timur"),
            "Dampak COVID-19 Terhadap IPM Di Jawa Timur",
        )

    def test_lowers_all_caps_first(self):
        self.assertEqual(title("PENGARUH MEDIA SOSIAL"), "Pengaruh Media Sosial")

    def test_apostrophe_not_split(self):
        self.assertEqual(title("children's health"), "Children's Health")


if __name__ == "__main__":
    unittest.main()
