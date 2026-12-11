# Copyright 2026 - 2026 Aegiq Ltd.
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

"""
Storage of probability distributions as arrays, which avoids creating a State
for each output until a dictionary of the distribution is required.
"""

import gc
from collections.abc import Generator
from contextlib import contextmanager
from itertools import chain

import numpy as np
from numpy.typing import NDArray

from lightworks.sdk.state import State

# The number of states converted into lists at a time when creating a
# dictionary from a distribution.
CONVERSION_CHUNK = 2**14


class ArrayDistribution:
    """
    Stores a probability distribution as an array of states and an array of
    the corresponding probabilities. These arrays should not be modified once
    the distribution is created.

    Args:

        states (np.ndarray) : The photon number in each mode, with one state
            per row.

        probabilities (np.ndarray) : The probability of each state.

    """

    __slots__ = ["__as_dict", "probabilities", "states"]

    def __init__(
        self, states: NDArray[np.integer], probabilities: NDArray[np.float64]
    ) -> None:
        if len(states) != len(probabilities):
            raise ValueError(
                "Number of states and probabilities should be equal."
            )
        self.states = states
        self.probabilities = probabilities
        self.__as_dict: dict[State, float] | None = None

    def __len__(self) -> int:
        return len(self.probabilities)

    @classmethod
    def from_dict(
        cls, distribution: dict[State, float], n_modes: int
    ) -> "ArrayDistribution":
        """
        Creates an ArrayDistribution from a dictionary of states and their
        probabilities.

        Args:

            distribution (dict) : The probability of each state.

            n_modes (int) : The number of modes in each state.

        Returns:

            ArrayDistribution : The distribution stored as arrays.

        """
        states = np.array(
            [list(s) for s in distribution], dtype=np.int64
        ).reshape(len(distribution), n_modes)
        probabilities = np.fromiter(
            distribution.values(), dtype=float, count=len(distribution)
        )
        return cls(states, probabilities)

    def to_dict(self) -> dict[State, float]:
        """
        Returns the distribution as a dictionary of states and probabilities,
        in the order they are stored. This is created on the first call, and
        the same dictionary is returned on later calls, so it should not be
        modified.
        """
        if self.__as_dict is None:
            rows = chain.from_iterable(
                self.states[i : i + CONVERSION_CHUNK].astype(np.int64).tolist()
                for i in range(0, len(self.states), CONVERSION_CHUNK)
            )
            with gc_paused():
                self.__as_dict = dict(
                    zip(map(State, rows), self.probabilities, strict=True)
                )
        return self.__as_dict

    def sample_states(self, indices: NDArray[np.intp]) -> list[State]:
        """
        Returns the states at the provided positions of the distribution.
        """
        return [
            State(s) for s in self.states[indices].astype(np.int64).tolist()
        ]


def sequential_sum(values: NDArray[np.float64]) -> float:
    """
    Sums an array by adding each value in turn, so that the result matches
    that from summing the values with a Python loop.
    """
    if not len(values):
        return 0.0
    return float(np.cumsum(values)[-1])


def combine_states(
    states: NDArray[np.integer], probabilities: NDArray[np.float64]
) -> ArrayDistribution:
    """
    Combines repeated states in a distribution, summing their probabilities
    in order. The combined states are kept in the order they first occur.

    Args:

        states (np.ndarray) : The photon number in each mode, with one state
            per row.

        probabilities (np.ndarray) : The probability of each state.

    Returns:

        ArrayDistribution : The distribution containing each unique state.

    """
    if len(states) == 0:
        return ArrayDistribution(states, probabilities)
    _, first, inverse = np.unique(
        _state_keys(states), axis=0, return_index=True, return_inverse=True
    )
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    totals = np.bincount(
        rank[inverse.ravel()], weights=probabilities, minlength=len(order)
    )
    return ArrayDistribution(states[first[order]], totals)


def _state_keys(states: NDArray[np.integer]) -> NDArray[np.integer]:
    """
    Finds a value for each state which is unique to that state, as a single
    integer where possible, or otherwise the full state.
    """
    n_modes = states.shape[1]
    if n_modes == 0:
        return states
    base = int(states.max()) + 1
    if base**n_modes >= 2**63:
        return states
    powers = base ** np.arange(n_modes, dtype=np.int64)
    return states.astype(np.int64) @ powers


@contextmanager
def gc_paused() -> Generator[None]:
    """
    Pauses garbage collection, which would otherwise repeatedly scan the large
    number of objects created for a distribution, restoring it once complete.
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()
