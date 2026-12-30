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

"""Summarize the six standard RULER v1 context lengths from saved CSV files."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import yaml

LENGTHS = (4096, 8192, 16384, 32768, 65536, 131072)
TASK_CONFIG = Path(__file__).resolve().parents[1] / "synthetic.yaml"


def read_scores(path, tasks):
    """Read evaluate.py's column-oriented CSV, matching scores by task name."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        # pandas writes numeric column headers before Tasks, Score and Nulls.
        next(reader, None)
        labels = next(reader, [])
        scores = next(reader, [])
    if labels[:1] != ["Tasks"] or scores[:1] != ["Score"] or len(scores) != len(labels):
        raise ValueError(f"{path}: expected aligned Tasks and Score rows")
    names = labels[1:]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicate task names")
    if set(names) != set(tasks):
        missing = sorted(set(tasks) - set(names))
        extra = sorted(set(names) - set(tasks))
        raise ValueError(f"{path}: missing tasks {missing}, unexpected tasks {extra}")
    result = {}
    for task, value in zip(names, scores[1:]):
        try:
            score = float(value)
        except ValueError as exc:
            raise ValueError(f"{path}: invalid score for {task}") from exc
        if not math.isfinite(score) or not 0 <= score <= 100:
            raise ValueError(f"{path}: expected a score in [0, 100] for {task}")
        result[task] = score
    return result


def summarize(root):
    """Apply equal task weights, then increasing and decreasing length weights."""
    tasks = yaml.safe_load(TASK_CONFIG.read_text(encoding="utf-8"))
    by_length = {}
    for length in LENGTHS:
        scores = read_scores(root / str(length) / "pred" / "summary.csv", tasks)
        by_length[length] = mean(scores.values())

    def weighted(values):
        weights = range(1, len(LENGTHS) + 1)
        return math.fsum(w * v for w, v in zip(weights, values)) / sum(weights)

    values = list(by_length.values())
    return {
        "task_count": len(tasks),
        "scores": by_length,
        "avg": mean(values),
        "wavg_inc": weighted(values),
        "wavg_dec": weighted(reversed(values)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing the six context-length directories")
    args = parser.parse_args()
    try:
        report = summarize(args.root)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
