import unittest

from sentiment import LENGTH, VOCAB, encode


class EncodingTest(unittest.TestCase):
    def test_padding_and_case(self):
        self.assertEqual(encode("Good!", {"good": 4}), [0] * (LENGTH - 2) + [1, 7])

    def test_unknown_and_rare_words(self):
        ids = encode("lost rare last", {"rare": VOCAB - 3, "last": VOCAB - 4})
        self.assertEqual(ids[-4:], [1, 2, 2, VOCAB - 1])

    def test_keep_most_recent_tokens(self):
        ids = encode("word " * (LENGTH + 1), {"word": 1})
        self.assertEqual(ids, [4] * LENGTH)

    def test_empty_review(self):
        with self.assertRaises(ValueError):
            encode("... ", {})


if __name__ == "__main__":
    unittest.main()
