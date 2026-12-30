# SPDX-License-Identifier: Apache-2.0

from bisect import bisect_right


class NeedleWords:
    """Index the sorted unique adjective-noun pairs used by random.choice."""

    def __init__(self, adjectives, nouns):
        nouns = sorted(set(nouns))
        groups = []
        for prefix in sorted({adj + "-" for adj in adjectives}):
            # A prefix and its extensions are contiguous in lexical order.
            if not groups or not prefix.startswith(groups[-1][0]):
                groups.append([])
            groups[-1].append(prefix)

        self._groups = []
        self._ends = []
        for group in groups:
            prefix = group[0]
            suffixes = nouns
            if len(group) > 1:
                # "blue-" and "blue-eyed-" can interleave or yield the
                # same word. Only these groups need an explicit sorted union.
                suffixes = sorted({
                    part[len(prefix):] + noun
                    for part in group
                    for noun in nouns
                })
            self._ends.append(len(self) + len(suffixes))
            self._groups.append((prefix, suffixes))

    def __len__(self):
        return self._ends[-1] if self._ends else 0

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        group = bisect_right(self._ends, index)
        start = self._ends[group - 1] if group else 0
        prefix, suffixes = self._groups[group]
        return prefix + suffixes[index - start]
