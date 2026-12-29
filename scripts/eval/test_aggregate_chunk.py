import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "argv", ["evaluate.py", "--data_dir", "."]), patch("nltk.data.find"):
    import evaluate


class AggregateChunkTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "qa.jsonl"
        self.output.write_text('{"index": 0}\n', encoding="utf-8")
        for index in (1, 2, 10):
            path = self.root / f"qa-{index}.jsonl"
            path.write_text(json.dumps({"index": index}) + "\n", encoding="utf-8")

    def snapshot(self):
        return {p.name: p.read_bytes() for p in self.root.iterdir()}

    def test_failed_write_preserves_input_and_previous_result(self):
        def fail(path, rows):
            Path(path).write_text("partial", encoding="utf-8")
            raise OSError("write failed")

        before = self.snapshot()
        with patch.object(evaluate, "write_manifest", side_effect=fail):
            with self.assertRaises(OSError):
                evaluate.aggregate_chunk(self.root)
        self.assertEqual(self.snapshot(), before)

    def test_publish_in_numeric_chunk_order(self):
        evaluate.aggregate_chunk(self.root)
        self.assertEqual(list(self.root.iterdir()), [self.output])
        rows = self.output.read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(row)["index"] for row in rows], [1, 2, 10])
