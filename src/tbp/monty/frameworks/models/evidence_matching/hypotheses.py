# Copyright 2025-2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass
class Hypotheses:
    """Set of hypotheses consisting of evidence, locations, and poses.

    The arrays are expected to have the same length. Each index corresponds to a
    hypothesis.
    """

    evidence: npt.NDArray[np.float64]
    locations: npt.NDArray[np.float64]
    poses: npt.NDArray[np.float64]
    possible: npt.NDArray[np.bool_]
    ids: npt.NDArray[np.int64]
    """Identifies each hypothesis from its creation to its deletion.

    The index of a hypothesis changes when hypotheses are deleted, its id does not.
    Ids are unique within an object, so hypotheses of different objects may share
    an id.
    """

    @staticmethod
    def empty() -> Hypotheses:
        """Return a Hypotheses with all arrays shaped for zero hypotheses."""
        return Hypotheses(
            evidence=np.empty((0,), dtype=np.float64),
            locations=np.empty((0, 3), dtype=np.float64),
            poses=np.empty((0, 3, 3), dtype=np.float64),
            possible=np.empty((0,), dtype=np.bool_),
            ids=np.empty((0,), dtype=np.int64),
        )

    @staticmethod
    def concatenate(hyps: list[Hypotheses]) -> Hypotheses:
        """Concatenate multiple Hypotheses into a single unified Hypotheses.

        Returns:
            A single Hypotheses with all arrays concatenated.
        """
        return Hypotheses(
            evidence=np.hstack([h.evidence for h in hyps]),
            locations=np.vstack([h.locations for h in hyps]),
            poses=np.vstack([h.poses for h in hyps]),
            possible=np.hstack([h.possible for h in hyps]),
            ids=np.hstack([h.ids for h in hyps]),
        )

    @property
    def count(self):
        """Return the number of hypotheses."""
        return self.evidence.shape[0]


class HypothesisIds:
    """Hands out hypothesis ids that are never reused within an object."""

    def __init__(self) -> None:
        self._next_id: dict[str, int] = {}

    def allocate(self, graph_id: str, count: int) -> npt.NDArray[np.int64]:
        """Allocate ids for newly created hypotheses of an object.

        Args:
            graph_id: ID of the graph the hypotheses belong to.
            count: Number of ids to allocate.

        Returns:
            The allocated ids, none of which was returned for this graph before.
        """
        first_id = self._next_id.get(graph_id, 0)
        self._next_id[graph_id] = first_id + count
        return np.arange(first_id, first_id + count, dtype=np.int64)
