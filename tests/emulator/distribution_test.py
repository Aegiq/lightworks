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

import gc

import numpy as np
import pytest

from lightworks import State
from lightworks.emulator.utils.distribution import (
    ArrayDistribution,
    combine_states,
    sequential_sum,
)


def reference_combine(states, probabilities):
    """
    Combines repeated states by adding each probability in turn to a
    dictionary.
    """
    combined = {}
    for s, p in zip(states.tolist(), probabilities, strict=True):
        key = tuple(s)
        if key in combined:
            combined[key] += p
        else:
            combined[key] = p
    return combined


class TestArrayDistribution:
    """
    Unit tests for storing probability distributions as arrays.
    """

    def test_to_dict(self):
        """
        Checks the dictionary created contains each state and probability in
        the order they are stored.
        """
        states = np.array([[2, 0], [1, 1], [0, 2]], dtype=np.uint8)
        probs = np.array([0.5, 0.2, 0.3])
        dist = ArrayDistribution(states, probs).to_dict()
        assert list(dist) == [State([2, 0]), State([1, 1]), State([0, 2])]
        assert list(dist.values()) == [0.5, 0.2, 0.3]
        assert all(isinstance(n, int) for s in dist for n in s)

    def test_to_dict_reused(self):
        """
        Checks the same dictionary is returned when to_dict is called multiple
        times.
        """
        dist = ArrayDistribution(np.array([[1, 0]]), np.array([1.0]))
        assert dist.to_dict() is dist.to_dict()

    @pytest.mark.parametrize("enabled", [True, False])
    def test_to_dict_garbage_collection_restored(self, enabled):
        """
        Checks garbage collection is returned to its original state after a
        dictionary is created.
        """
        initial = gc.isenabled()
        try:
            if enabled:
                gc.enable()
            else:
                gc.disable()
            ArrayDistribution(np.array([[1, 0]]), np.array([1.0])).to_dict()
            assert gc.isenabled() == enabled
        finally:
            if initial:
                gc.enable()

    def test_from_dict(self):
        """
        Checks a dictionary is converted to arrays with the same order.
        """
        dist = {State([0, 1, 1]): 0.25, State([2, 0, 0]): 0.75}
        arrays = ArrayDistribution.from_dict(dist, 3)
        assert arrays.states.tolist() == [[0, 1, 1], [2, 0, 0]]
        assert arrays.probabilities.tolist() == [0.25, 0.75]
        assert arrays.to_dict() == dist

    def test_from_empty_dict(self):
        """
        Checks an empty dictionary creates arrays with the correct shape.
        """
        arrays = ArrayDistribution.from_dict({}, 4)
        assert arrays.states.shape == (0, 4)
        assert len(arrays) == 0

    def test_length_mismatch(self):
        """
        Checks an error is raised when the number of states and probabilities
        differ.
        """
        with pytest.raises(ValueError):
            ArrayDistribution(np.zeros((2, 3), dtype=int), np.ones(3))

    def test_sample_states(self):
        """
        Checks the states at a set of positions are returned in order.
        """
        states = np.array([[2, 0], [1, 1], [0, 2]], dtype=np.uint8)
        dist = ArrayDistribution(states, np.full(3, 1 / 3))
        assert dist.sample_states(np.array([2, 0])) == [
            State([0, 2]),
            State([2, 0]),
        ]


class TestCombineStates:
    """
    Unit tests for combining repeated states in a distribution.
    """

    @pytest.mark.parametrize(
        ("n_modes", "max_photons"), [(4, 2), (6, 1), (70, 2), (3, 300)]
    )
    def test_matches_reference(self, n_modes, max_photons):
        """
        Checks combined states and probabilities match those found by adding
        each probability to a dictionary in turn, including the order of the
        states. This includes cases where states cannot be stored as a single
        integer.
        """
        rng = np.random.default_rng(5)
        unique = rng.integers(0, max_photons + 1, size=(12, n_modes))
        states = unique[rng.integers(0, len(unique), size=200)]
        probs = rng.random(200)
        result = combine_states(states, probs)
        expected = reference_combine(states, probs)
        assert [tuple(s) for s in result.states.tolist()] == list(expected)
        assert result.probabilities.tolist() == list(expected.values())

    def test_dtype_retained(self):
        """
        Checks the data type of the states is not changed.
        """
        states = np.array([[1, 0], [0, 1], [1, 0]], dtype=np.uint8)
        result = combine_states(states, np.array([0.1, 0.2, 0.3]))
        assert result.states.dtype == np.uint8

    def test_empty(self):
        """
        Checks an empty distribution can be combined.
        """
        result = combine_states(np.zeros((0, 3), dtype=int), np.zeros(0))
        assert len(result) == 0


class TestSequentialSum:
    """
    Unit tests for the sequential summation of arrays.
    """

    def test_matches_python_sum(self):
        """
        Checks the total is identical to that from adding each numpy value in
        turn.
        """
        values = np.random.default_rng(3).random(10001) * 1e-3
        assert sequential_sum(values) == sum(values)

    def test_empty(self):
        """
        Checks an empty array sums to zero.
        """
        assert sequential_sum(np.zeros(0)) == 0
