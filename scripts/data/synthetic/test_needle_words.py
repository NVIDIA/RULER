# SPDX-License-Identifier: Apache-2.0

import random
import unittest

from needle_words import NeedleWords


class NeedleWordsTest(unittest.TestCase):
    def test_injective_and_overlapping_prefixes(self):
        # "blue" + "eyed-cat" and "blue-eyed" + "cat" are the same key.
        adjectives = ["old", "blue-eyed", "blue", "blue", "blue-eyed-dark", "fast"]
        nouns = ["zebra", "cat", "eyed-cat", "dark-cat", "ant", "cat"]
        expected = sorted({f"{adj}-{noun}" for adj in adjectives for noun in nouns})
        words = NeedleWords(adjectives, nouns)
        self.assertEqual(len(words), len(expected))
        self.assertEqual(list(words), expected)
        self.assertEqual(words[-1], expected[-1])
        with self.assertRaises(IndexError):
            _ = words[len(words)]

        reference = random.Random(42)
        indexed = random.Random(42)
        for _ in range(100):
            self.assertEqual(reference.choice(expected), indexed.choice(words))
        self.assertEqual(reference.getstate(), indexed.getstate())

    def test_empty_input(self):
        for words in (NeedleWords([], ["cat"]), NeedleWords(["blue"], [])):
            self.assertEqual(len(words), 0)
            with self.assertRaises(IndexError):
                random.choice(words)
