import json
import tempfile
import unittest
from pathlib import Path

from scripts.make_dataset_split import build_split, load_indices


class DatasetSplitTest(unittest.TestCase):
    def test_build_split_is_seeded_and_disjoint(self) -> None:
        split = build_split(length=10, train_count=6, eval_count=2, seed=123)
        repeat = build_split(length=10, train_count=6, eval_count=2, seed=123)

        self.assertEqual(split, repeat)
        self.assertEqual(len(split["train_indices"]), 6)
        self.assertEqual(len(split["eval_indices"]), 2)
        self.assertFalse(set(split["train_indices"]) & set(split["eval_indices"]))

    def test_build_split_rejects_oversized_request(self) -> None:
        with self.assertRaises(ValueError):
            build_split(length=5, train_count=4, eval_count=2, seed=123)

    def test_load_indices_reads_named_index_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "split.json"
            path.write_text(json.dumps({"train_indices": [2, 0], "eval_indices": [1]}), encoding="utf-8")

            self.assertEqual(load_indices(path, "train_indices"), [2, 0])
            self.assertEqual(load_indices(path, "eval_indices"), [1])


if __name__ == "__main__":
    unittest.main()
