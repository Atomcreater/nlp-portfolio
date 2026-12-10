import unittest

from data_split import prepare_training


class TrainingSplitTests(unittest.TestCase):
    def test_removes_cross_split_and_in_split_duplicates(self):
        rows = [(" Seen  Text ", 0), ("Good", 1), ("good", 1), ("Bad", 0), ("Fine", 1)]
        train = prepare_training(rows, [("seen text", 0)], size=3, seed=42)
        self.assertEqual(len(train), 3)
        self.assertEqual({text.casefold() for text, _ in train}, {"good", "bad", "fine"})

    def test_excludes_conflicting_duplicate_labels(self):
        rows = [("ambiguous", 0), ("Ambiguous", 1), ("good", 1), ("bad", 0)]
        self.assertEqual(set(prepare_training(rows, [], 2, 42)), {("good", 1), ("bad", 0)})

    def test_sampling_is_repeatable(self):
        rows = [(f"sample {i}", i % 2) for i in range(50)]
        self.assertEqual(prepare_training(rows, [], 10, 42), prepare_training(rows, [], 10, 42))
