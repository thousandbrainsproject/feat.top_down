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

import numpy as np
import numpy.typing as npt

from tbp.monty.frameworks.models.evidence_matching.hypotheses import Hypotheses


class ConfidenceTracker:
    """Turns the evidence of a learning module's hypotheses into confidence.

    A hypothesis has the weight `2^(evidence / temperature)`. The total weight is the
    weight of the best hypothesis of each object plus the weight of a baseline. Only
    the best hypothesis of an object enters the total, so the poses of one object do
    not split its confidence. The raw confidence of a hypothesis is its share of the
    total.

    The temperature is relative to the best evidence. A hypothesis that is the fraction
    `relative_temperature` of the best evidence below the best has half the weight of
    the best, however much evidence has accumulated.

    Raw confidence alone is high as soon as one hypothesis leads, also when the lead
    changes on every step. We therefore track the top set, the hypotheses of the most
    likely object with a raw confidence of at least `top_set_confidence_threshold`.
    The persistence count is the number of consecutive updates in which the top set
    overlapped with the previous one. The output confidence is the raw confidence
    multiplied by a discount that grows linearly with the persistence count and reaches
    1 after `settling_steps`.

    There is one persistence count per learning module. It discounts the hypotheses of
    every object.

    The properties describe the most likely hypothesis as of the last `update`.
    Evidence that changes after it, e.g. from votes, shows in them at the next
    `update`.
    """

    def __init__(
        self,
        relative_temperature: float,
        baseline_evidence: float,
        top_set_confidence_threshold: float,
        top_set_overlap_threshold: float,
        settling_steps: int,
    ) -> None:
        """Initializes the ConfidenceTracker.

        Args:
            relative_temperature: Fraction of the best evidence by which a hypothesis
                has to be below the best to have half its weight. The best evidence
                counts as at least 1.
            baseline_evidence: Evidence of the baseline that the hypotheses compete
                with. It stands for none of the known objects being present.
            top_set_confidence_threshold: Raw confidence a hypothesis of the most
                likely object needs to be in the top set.
            top_set_overlap_threshold: The persistence count increases when the
                overlap of the top set with the previous one is strictly above this.
                The overlap is the number of shared hypotheses divided by the number
                of hypotheses in either set.
            settling_steps: Persistence count at which the discount reaches 1.

        Raises:
            ValueError: If `relative_temperature` or `settling_steps` is not positive,
                `top_set_confidence_threshold` is not in (0, 1] or
                `top_set_overlap_threshold` is not in [0, 1).
        """
        if relative_temperature <= 0:
            raise ValueError("relative_temperature must be > 0")
        if not 0 < top_set_confidence_threshold <= 1:
            raise ValueError("top_set_confidence_threshold must be in (0, 1]")
        if not 0 <= top_set_overlap_threshold < 1:
            raise ValueError("top_set_overlap_threshold must be in [0, 1)")
        if settling_steps <= 0:
            raise ValueError("settling_steps must be > 0")

        self._relative_temperature = relative_temperature
        self._baseline_evidence = baseline_evidence
        self._top_set_confidence_threshold = top_set_confidence_threshold
        self._top_set_overlap_threshold = top_set_overlap_threshold
        self._settling_steps = settling_steps
        self._top_set_ids: npt.NDArray[np.int64] = np.empty((0,), dtype=np.int64)
        self._top_set_graph_id: str | None = None
        self._persistence_count = 0
        self._raw_confidence = 0.0

    @property
    def output_confidence(self) -> float:
        """Raw confidence of the most likely hypothesis multiplied by the discount."""
        return self._raw_confidence * self.discount

    @property
    def raw_confidence(self) -> float:
        """Share of the most likely hypothesis in the total weight.

        This is 0 when there are no hypotheses.
        """
        return self._raw_confidence

    @property
    def persistence_count(self) -> int:
        """Number of consecutive updates in which the top set persisted."""
        return self._persistence_count

    @property
    def top_set_graph_id(self) -> str | None:
        """Object of the top set, or None when there are no hypotheses."""
        return self._top_set_graph_id

    @property
    def top_set_ids(self) -> npt.NDArray[np.int64]:
        """Ids of the hypotheses of the most likely object in the top set."""
        return self._top_set_ids

    @property
    def top_set_size(self) -> int:
        """Number of hypotheses of the most likely object in the top set."""
        return len(self._top_set_ids)

    @property
    def discount(self) -> float:
        """Factor in [0, 1] that grows until the top set has settled."""
        return min(self._persistence_count, self._settling_steps) / self._settling_steps

    def reset(self) -> None:
        """Forget the top set and return every property to its initial value."""
        self._top_set_ids = np.empty((0,), dtype=np.int64)
        self._top_set_graph_id = None
        self._persistence_count = 0
        self._raw_confidence = 0.0

    def update(self, hypotheses: Mapping[str, Hypotheses]) -> None:
        """Compute the confidence of the current step.

        This is the only method besides `reset` that changes the tracker. We call it
        once per step, after the evidence of all hypotheses is updated.

        Args:
            hypotheses: Hypotheses of each object, keyed by graph ID.
        """
        best_evidence = self._best_evidence(hypotheses)
        if not best_evidence:
            self.reset()
            return

        # On a tie, the object listed first is the most likely one.
        most_likely_graph_id = max(best_evidence, key=lambda g: best_evidence[g])
        object_hypotheses = hypotheses[most_likely_graph_id]
        raw_confidences = self._raw_confidences(
            object_hypotheses.evidence, best_evidence
        )
        # The top set uses raw confidence on purpose. With discounted confidence it
        # would be empty while the count is 0, and the count could never start.
        top_set_ids = object_hypotheses.ids[
            raw_confidences >= self._top_set_confidence_threshold
        ]

        if (
            len(top_set_ids) == 0
            or len(self._top_set_ids) == 0
            # Ids are only unique within an object, so the top sets of two objects
            # can share ids without sharing a hypothesis.
            or most_likely_graph_id != self._top_set_graph_id
        ):
            self._persistence_count = 0
        else:
            num_shared = len(
                np.intersect1d(self._top_set_ids, top_set_ids, assume_unique=True)
            )
            overlap = num_shared / (
                len(self._top_set_ids) + len(top_set_ids) - num_shared
            )
            if overlap > self._top_set_overlap_threshold:
                self._persistence_count += 1
            else:
                self._persistence_count = 0

        self._top_set_graph_id = most_likely_graph_id
        self._top_set_ids = top_set_ids
        self._raw_confidence = float(np.max(raw_confidences))

    def output_confidences(
        self, hypotheses: Mapping[str, Hypotheses]
    ) -> dict[str, npt.NDArray[np.float64]]:
        """Return the output confidence of every hypothesis.

        Args:
            hypotheses: Hypotheses of each object, keyed by graph ID.

        Returns:
            For each graph ID, the output confidence of each of its hypotheses, in
            the order of the hypotheses and with the discount of the last `update`.
        """
        best_evidence = self._best_evidence(hypotheses)
        if not best_evidence:
            return {
                graph_id: np.empty((0,), dtype=np.float64) for graph_id in hypotheses
            }
        return {
            graph_id: self._raw_confidences(object_hypotheses.evidence, best_evidence)
            * self.discount
            for graph_id, object_hypotheses in hypotheses.items()
        }

    def _best_evidence(self, hypotheses: Mapping[str, Hypotheses]) -> dict[str, float]:
        """Return the highest evidence of each object that has hypotheses."""
        return {
            graph_id: float(np.max(object_hypotheses.evidence))
            for graph_id, object_hypotheses in hypotheses.items()
            if object_hypotheses.count > 0
        }

    def _raw_confidences(
        self,
        evidence: npt.NDArray[np.float64],
        best_evidence: Mapping[str, float],
    ) -> npt.NDArray[np.float64]:
        """Return the share of the total weight that the given evidence has.

        The raw confidence of a hypothesis with evidence `E` is:

            weight = 2^(E / temperature)
            total  = 2^(baseline_evidence / temperature)
                     + sum over objects of 2^(best evidence of the object / temperature)
            raw    = weight / total

        A float overflows above about `2^1024`, so we cannot compute the weights
        directly when the evidence is large compared to the temperature. We compute
        the same result from the exponents `e = E / temperature` instead. With `m`
        the largest exponent that enters the total:

            total       = 2^m * sum of 2^(e - m)
            log2(total) = m + log2(sum of 2^(e - m))
            raw         = 2^(E / temperature - log2(total))

        Every `e - m` is at most 0, so each term of the sum is at most 1. The exponent
        in the last line is at most 0 as well, because no hypothesis has more evidence
        than the best one. We therefore never raise 2 to a positive power.

        Args:
            evidence: Evidence to return the raw confidence of.
            best_evidence: Highest evidence of each object, keyed by graph ID. Must
                not be empty.

        Returns:
            The raw confidence of each entry of `evidence`.
        """
        temperature = self._relative_temperature * max(1.0, *best_evidence.values())
        exponents = (
            np.array([self._baseline_evidence, *best_evidence.values()]) / temperature
        )
        max_exponent = np.max(exponents)
        log2_total_weight = max_exponent + np.log2(
            np.sum(np.power(2.0, exponents - max_exponent))
        )
        return np.power(2.0, evidence / temperature - log2_total_weight)
