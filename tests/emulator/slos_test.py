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

from itertools import product

import numba
import numpy as np
import pytest

from lightworks import random_permutation, random_unitary, settings
from lightworks.emulator.backends import PermanentBackend
from lightworks.emulator.utils import slos as slos_module
from lightworks.emulator.utils.slos import (
    combined_probabilities,
    fock_states,
    output_amplitudes,
)


def reference_states(n_modes, n_photons):
    """
    Finds all states of a number of photons across a number of modes, in
    descending lexicographic order.
    """
    states = [
        list(s)
        for s in product(range(n_photons + 1), repeat=n_modes)
        if sum(s) == n_photons
    ]
    return sorted(states, reverse=True)


def reference_combined(probabilities, states, n_measured, threshold):
    """
    Combines the probabilities of states with the same photon numbers across
    the measured modes, after removing those not above the threshold.
    """
    combined = {}
    for state, p in zip(states, probabilities, strict=True):
        if p > threshold:
            key = tuple(state[:n_measured])
            combined[key] = combined.get(key, 0) + p
    return combined


class TestFockStates:
    """
    Unit tests for the generation of the states used in SLOS calculations.
    """

    @pytest.mark.parametrize(
        ("n_modes", "n_photons"),
        [(1, 0), (1, 4), (2, 3), (3, 2), (4, 3), (5, 4), (6, 1), (3, 0)],
    )
    def test_states(self, n_modes, n_photons):
        """
        Checks all states are found once, in descending lexicographic order.
        """
        states = fock_states(n_modes, n_photons)
        assert states.tolist() == reference_states(n_modes, n_photons)

    def test_state_counts(self):
        """
        Checks the number of states is correct for each number of photons and
        modes.
        """
        counts = slos_module.state_counts(5, 4)
        for n_modes in range(1, 6):
            for n_photons in range(5):
                assert counts[n_photons, n_modes] == len(
                    reference_states(n_modes, n_photons)
                )


class TestOutputAmplitudes:
    """
    Unit tests for the calculation of output amplitudes with SLOS.
    """

    @pytest.mark.parametrize(
        "input_state",
        [
            [1, 0, 1, 0, 0],
            [1, 1, 1, 1, 1],
            [0, 3, 0, 1, 0],
            [2, 0, 2, 0, 1],
            [0, 0, 0, 0, 5],
            [0, 0, 0, 0, 0],
        ],
    )
    def test_permanent_equivalence(self, input_state):
        """
        Checks the amplitudes of all outputs match those found with the
        permanent, including inputs with multiple photons per mode.
        """
        unitary = random_unitary(5, seed=41)
        amplitudes = output_amplitudes(unitary, input_state)
        outputs = fock_states(5, sum(input_state))
        backend = PermanentBackend()
        expected = [
            backend.probability_amplitude(unitary, input_state, list(out))
            for out in outputs
        ]
        assert amplitudes == pytest.approx(expected)

    @pytest.mark.parametrize("n_photons", [1, 4])
    def test_single_mode(self, n_photons):
        """
        Checks the amplitude for a single mode is the phase applied to each
        photon.
        """
        phase = np.exp(0.3j)
        amplitudes = output_amplitudes(np.array([[phase]]), [n_photons])
        assert amplitudes == pytest.approx([phase**n_photons])

    @pytest.mark.parametrize(
        "input_state",
        [[13, 13], [20, 20], [0, 400, 0], [3, 0, 2, 1, 0, 4]],
    )
    def test_normalised(self, input_state):
        """
        Checks the output probabilities sum to 1, including for inputs where
        the factorial of the photon numbers are too large to be represented.
        """
        unitary = random_unitary(len(input_state), seed=42)
        amplitudes = output_amplitudes(unitary, input_state)
        assert np.sum(np.abs(amplitudes) ** 2) == pytest.approx(1)

    @pytest.mark.parametrize("input_state", [[13, 13], [0, 400, 0]])
    def test_permutation_many_photons(self, input_state):
        """
        Checks a permutation moves all photons to the expected modes with an
        amplitude of 1, when there are many photons in a single mode.
        """
        n_modes = len(input_state)
        unitary = random_permutation(n_modes, seed=43)
        expected = np.abs(unitary) @ np.array(input_state)
        amplitudes = output_amplitudes(unitary, input_state)
        outputs = fock_states(n_modes, sum(input_state)).tolist()
        index = outputs.index(expected.round().astype(int).tolist())
        assert amplitudes[index] == pytest.approx(1)
        assert np.sum(np.abs(amplitudes) ** 2) == pytest.approx(1)


class TestCombinedProbabilities:
    """
    Unit tests for the combination of output probabilities across unmeasured
    modes.
    """

    @pytest.mark.parametrize(
        ("n_modes", "n_photons", "n_measured"),
        [(4, 3, 4), (5, 3, 3), (6, 4, 2), (3, 2, 1), (4, 2, 3)],
    )
    @pytest.mark.parametrize("threshold", [-1, 0.01, 0.05])
    def test_combination(self, n_modes, n_photons, n_measured, threshold):
        """
        Checks the combined states, their order and probabilities match a
        reference calculation.
        """
        states = reference_states(n_modes, n_photons)
        rng = np.random.default_rng(44)
        probabilities = rng.random(len(states))
        probabilities[rng.random(len(states)) < 0.3] = 0
        combined, totals = combined_probabilities(
            probabilities, n_modes, n_photons, n_measured, threshold
        )
        expected = reference_combined(
            probabilities, states, n_measured, threshold
        )
        assert [tuple(s) for s in combined.tolist()] == list(expected)
        assert totals.tolist() == list(expected.values())

    def test_none_above_threshold(self):
        """
        Checks no states are returned when all probabilities are below the
        threshold.
        """
        combined, totals = combined_probabilities(
            np.full(10, 1e-12), 4, 2, 2, 1e-9
        )
        assert combined.shape == (0, 2)
        assert totals.shape == (0,)

    def test_many_photons(self):
        """
        Checks states are correct when there are more photons than can be
        stored in the smallest integer type.
        """
        n_photons = 300
        probabilities = np.full(n_photons + 1, 1 / (n_photons + 1))
        combined, _ = combined_probabilities(probabilities, 2, n_photons, 1, 0)
        assert combined[:, 0].tolist() == list(range(n_photons, -1, -1))


class TestThreads:
    """
    Unit tests for the use of multiple threads in SLOS calculations, which is
    controlled by the max_threads setting.
    """

    @pytest.fixture(autouse=True)
    def force_parallel(self, monkeypatch):
        """
        Lowers the size of calculation for which threads are used, so this
        applies to all of the calculations in these tests.
        """
        monkeypatch.setattr(slos_module, "PARALLEL_TERMS", 0)

    @pytest.mark.parametrize(
        "input_state",
        [[1, 1, 1, 1, 0, 0, 0, 0], [2, 0, 1, 0, 3, 0, 0, 1], [0, 0, 0, 4]],
    )
    @pytest.mark.parametrize("chunk_size", [1, 7, 4096])
    def test_independent_of_threads(self, input_state, chunk_size, monkeypatch):
        """
        Checks amplitudes are identical for any number of threads, and are
        not changed by how the states are divided between these.
        """
        unitary = random_unitary(len(input_state), seed=45)
        monkeypatch.setattr(settings, "max_threads", 1)
        expected = output_amplitudes(unitary, input_state)
        monkeypatch.setattr(slos_module, "CHUNK_SIZE", chunk_size)
        for max_threads in [2, None]:
            monkeypatch.setattr(settings, "max_threads", max_threads)
            assert (output_amplitudes(unitary, input_state) == expected).all()

    def test_threads_restored(self, monkeypatch):
        """
        Checks the number of threads used by numba is not changed by a
        calculation.
        """
        monkeypatch.setattr(settings, "max_threads", 2)
        initial = numba.get_num_threads()
        output_amplitudes(random_unitary(6, seed=46), [1, 1, 1, 0, 0, 0])
        assert numba.get_num_threads() == initial

    def test_small_calculation_single_thread(self, monkeypatch):
        """
        Checks the serial calculation is used for small calculations, even
        when more threads are allowed.
        """
        monkeypatch.setattr(slos_module, "PARALLEL_TERMS", 10**6)
        monkeypatch.setattr(settings, "max_threads", None)

        def fail(*_):
            raise AssertionError("Parallel calculation should not be used.")

        monkeypatch.setattr(slos_module, "_amplitudes_parallel", fail)
        output_amplitudes(random_unitary(4, seed=47), [1, 1, 0, 0])
