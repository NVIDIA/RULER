# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import csv
from pathlib import Path
import tempfile
import unittest

import yaml

from summarize_lengths import LENGTHS, TASK_CONFIG, summarize


class SummaryTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.tasks = list(yaml.safe_load(TASK_CONFIG.read_text(encoding="utf-8")))

    def write(self, length, tasks, scores):
        path = self.root / str(length) / "pred" / "summary.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(range(len(tasks) + 1))
            writer.writerow(["Tasks", *tasks])
            writer.writerow(["Score", *scores])
            writer.writerow(["Nulls", *(["0/500"] * len(tasks))])

    def test_readme_length_weights(self):
        # Llama 3.1 8B row, using the displayed per-length scores.
        values = [95.5, 93.8, 91.6, 87.4, 84.7, 77.0]
        for length, value in reversed(list(zip(LENGTHS, values))):
            self.write(length, self.tasks, [value] * len(self.tasks))
        report = summarize(self.root)
        self.assertEqual(list(report["scores"].values()), values)
        self.assertEqual(round(report["avg"], 1), 88.3)
        self.assertEqual(round(report["wavg_inc"], 1), 85.4)
        self.assertEqual(round(report["wavg_dec"], 1), 91.3)

    def test_task_order_does_not_affect_scores(self):
        for i, length in enumerate(LENGTHS):
            tasks = self.tasks[i:] + self.tasks[:i]
            self.write(length, tasks, [100 if name == "qa_1" else 0 for name in tasks])
        report = summarize(self.root)
        self.assertAlmostEqual(report["wavg_inc"], 100 / len(self.tasks))
        self.assertAlmostEqual(report["wavg_dec"], report["avg"])

    def test_rejects_unbalanced_context_grid(self):
        with self.assertRaises(FileNotFoundError):
            summarize(self.root)
        for names, values in [
            (self.tasks[:-1], [80] * (len(self.tasks) - 1)),
            (self.tasks + [self.tasks[0]], [80] * (len(self.tasks) + 1)),
            (self.tasks, [80]),
            (self.tasks, ["nan"] * len(self.tasks)),
        ]:
            self.write(LENGTHS[0], names, values)
            with self.assertRaisesRegex(ValueError, "4096"):
                summarize(self.root)
