# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, Self

__all__ = ["AnyLMsMatch", "MatchCriterion", "NamedLMsMatch"]


class MatchCriterion(Protocol):
    """Decides whether learning modules have collectively matched the target.

    Each learning module reports the output confidence of its most likely
    hypothesis. The match criterion turns those per-LM confidences into the single
    system-level decision of whether Monty has recognized the object.
    """

    def __call__(self: Self, confidences: Mapping[str, float]) -> bool:
        """Evaluate the criterion against the given output confidences.

        Args:
            confidences: A mapping of learning module names to their output
                confidence, in [0, 1].

        Returns:
            True if the criterion is met, False otherwise.
        """
        ...

    def matched_lms(self: Self, confidences: Mapping[str, float]) -> frozenset[str]:
        """Find the learning modules that reached the criterion's threshold.

        A learning module can reach the threshold without the criterion being met,
        and the criterion can be met by a subset of the learning modules returned.

        Args:
            confidences: A mapping of learning module names to their output
                confidence, in [0, 1].

        Returns:
            The names of the learning modules at or above the threshold.
        """
        ...


class AnyLMsMatch(MatchCriterion):
    """Satisifed once any `count` of learning modules have reached `threshold`."""

    _count: int
    _threshold: float

    def __init__(self: Self, count: int, threshold: float) -> None:
        """Initialize the criterion.

        Args:
            count: The number of learning modules that must reach `threshold` for
                the criterion to be satisfied.
            threshold: The output confidence a learning module must reach.

        Raises:
            ValueError: If `count` is not positive or `threshold` is outside (0, 1].
        """
        if count <= 0:
            raise ValueError("count must be positive")
        _validate_threshold(threshold)
        self._count = count
        self._threshold = threshold

    def __call__(self: Self, confidences: Mapping[str, float]) -> bool:
        return len(self.matched_lms(confidences)) >= self._count

    def matched_lms(self: Self, confidences: Mapping[str, float]) -> frozenset[str]:
        return _at_or_above(confidences, self._threshold)


class NamedLMsMatch(MatchCriterion):
    """Satisifed once all learning modules with the given IDs reach `threshold`."""

    _ids: frozenset[str]
    _threshold: float

    def __init__(self: Self, ids: list[str], threshold: float) -> None:
        """Initialize the criterion.

        Args:
            ids: The IDs of the learning modules that must reach `threshold` for
                the criterion to be satisfied.
            threshold: The output confidence a learning module must reach.

        Raises:
            ValueError: If `ids` is empty or `threshold` is outside (0, 1].
        """
        if not ids:
            raise ValueError("ids must not be empty")
        _validate_threshold(threshold)
        self._ids = frozenset(ids)
        self._threshold = threshold

    def __call__(self: Self, confidences: Mapping[str, float]) -> bool:
        return self._ids <= self.matched_lms(confidences)

    def matched_lms(self: Self, confidences: Mapping[str, float]) -> frozenset[str]:
        return _at_or_above(confidences, self._threshold)


def _at_or_above(confidences: Mapping[str, float], threshold: float) -> frozenset[str]:
    return frozenset(
        lm_id for lm_id, confidence in confidences.items() if confidence >= threshold
    )


def _validate_threshold(threshold: float) -> None:
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
