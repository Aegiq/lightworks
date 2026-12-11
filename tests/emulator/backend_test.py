# Copyright 2024 - 2026 Aegiq Ltd.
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
from math import comb

import numpy as np
import pytest

from lightworks import (
    Analyzer,
    PhotonicCircuit,
    Sampler,
    Simulator,
    State,
    Unitary,
    random_unitary,
)
from lightworks.emulator import Backend, BackendError
from lightworks.emulator.backends import (
    FockBackend,
    PermanentBackend,
    SLOSBackend,
)
from lightworks.emulator.utils.distribution import ArrayDistribution
from lightworks.emulator.utils.state import fock_basis, fock_basis_array
from lightworks.sdk.circuit.photonic_compiler import CompiledPhotonicCircuit
from lightworks.sdk.circuit.photonic_components import Loss, UnitaryMatrix


class SinglePairBackend(PermanentBackend):
    """
    Version of the permanent backend which uses the default methods from the
    FockBackend for calculating multiple values, meaning each input/output pair
    is evaluated individually.
    """

    probabilities = FockBackend.probabilities
    probability_amplitudes = FockBackend.probability_amplitudes


FIXED_DISTRIBUTION = {State([1, 0, 0]): 0.25, State([0, 0, 1]): 0.75}


def fixed_backend(parent):
    """
    Creates a version of the provided backend which always returns the same
    full probability distribution.
    """

    class FixedBackend(parent):
        def full_probability_distribution(
            self, _circuit: CompiledPhotonicCircuit, _input_state: State
        ) -> dict[State, float]:
            return FIXED_DISTRIBUTION

    return FixedBackend


class TestBackend:
    """
    Unit tests for ensuring backend object remains functioning correctly.
    """

    @pytest.mark.parametrize("backend", ["permanent", "slos"])
    def test_valid_backend(self, backend):
        """Checks all currently valid backends can be set."""
        Backend(backend)

    def test_invalid_backends(self):
        """Checks an invalid backend raises a ValueError"""
        with pytest.raises(ValueError):
            Backend("not_a_backend")

    def test_invalid_backend_for_task(self):
        """
        Checks an error is raised when an invalid backend is chosen for a task.
        """
        backend = Backend("slos")
        sim = Simulator(Unitary(random_unitary(4)), State([1, 0, 1, 0]))
        with pytest.raises(BackendError):
            backend.run(sim)

    @pytest.mark.parametrize("backend_type", ["permanent", "slos"])
    def test_full_probability_distribution(self, backend_type):
        """
        Check against a known result for the full probability distribution
        while using the both permanent and slos backends.
        """
        backend = Backend(backend_type)._backend
        unitary = random_unitary(3, seed=2)
        dist = backend.full_probability_distribution(
            Unitary(unitary)._build(), State([1, 1, 0])
        )
        known_dist = {
            State([2, 0, 0]): 0.2600968016733883,
            State([1, 1, 0]): 0.22397644081164791,
            State([0, 2, 0]): 0.13677578896115924,
            State([1, 0, 1]): 0.04763948802896683,
            State([0, 1, 1]): 0.2377381500275615,
            State([0, 0, 2]): 0.09377333049727585,
        }
        for d in dist:
            if d not in known_dist:
                pytest.fail(
                    "State from produced distribution not in known "
                    "distribution."
                )
            assert known_dist[d] == pytest.approx(dist[d], 1e-8)

    def test_permanent_slos_equivalence(self):
        """
        Check permanent and slos backends produce equivalent probability
        distributions.
        """
        circuit = Unitary(random_unitary(6))
        input_state = State([1, 0, 1, 0, 1, 0])
        # Find distributions
        backend_p = PermanentBackend()
        p1 = backend_p.full_probability_distribution(
            circuit._build(), input_state
        )
        backend_s = SLOSBackend()
        p2 = backend_s.full_probability_distribution(
            circuit._build(), input_state
        )
        # Check equivalence
        for s in p1:
            if round(p1[s], 8) != round(p2[s], 8):
                pytest.fail("Methods do not produce equivalent distributions.")

    def test_backend_str_return(self):
        """
        Check that backend value is stored and returned correctly when using
        the str operator.
        """
        backend = Backend("permanent")
        assert str(backend) == "permanent"

    def test_backend_repr_return(self):
        """
        Checks that backend value is correctly included in __repr__ for
        backend.
        """
        backend = Backend("permanent")
        assert "permanent" in repr(backend)

    def test_backend_call(self):
        """
        Checks that a backend can be called directly by providing a target task.
        """
        backend = Backend("permanent")
        sim = Simulator(Unitary(random_unitary(4)), State([1, 0, 1, 0]))
        backend(sim)

    def test_backend_call_equivalance(self):
        """
        Checks that a backend can be called directly and this produces
        equivalent results to run.
        """
        backend = Backend("permanent")
        sim = Simulator(Unitary(random_unitary(4)), State([1, 0, 1, 0]))
        assert backend.run(sim) == backend(sim)


class TestPermanent:
    """
    Specific functions for testing Permanent calculation remains functional
    and consistent.
    """

    def test_single_photon_return(self):
        """
        Confirm elements of unitary are returned by permanent in single photon
        cases.
        """
        unitary = random_unitary(4)
        # Diagonal
        assert unitary[0, 0] == PermanentBackend().probability_amplitude(
            unitary, State([1, 0, 0, 0]), State([1, 0, 0, 0])
        )
        # Off-diagonal
        assert unitary[2, 1] == PermanentBackend().probability_amplitude(
            unitary, State([0, 1, 0, 0]), State([0, 0, 1, 0])
        )

    def test_known_result(self):
        """
        Calculate a permanent value and check it matches a previously
        calculated result.
        """
        unitary = random_unitary(6, seed=23)
        r = PermanentBackend().probability_amplitude(
            unitary, State([1, 0, 1, 0, 1, 0]), State([0, 1, 1, 0, 0, 1])
        )
        assert r == pytest.approx(-0.02042658999324299 - 0.02226528732909283j)

    def test_probability_amplitude(self):
        """
        Confirms that expected elements from the unitary matrix are returned
        for a single photon input.
        """
        backend = PermanentBackend()
        unitary = random_unitary(4)
        # Diagonal
        assert unitary[0, 0] == backend.probability_amplitude(
            unitary, [1, 0, 0, 0], [1, 0, 0, 0]
        )
        # Off-diagonal
        assert unitary[2, 1] == backend.probability_amplitude(
            unitary, [0, 1, 0, 0], [0, 0, 1, 0]
        )

    def test_probability(self):
        """
        Confirms that expected probability is returned for a single photon
        input.
        """
        backend = PermanentBackend()
        unitary = random_unitary(4)
        # Diagonal
        assert abs(unitary[0, 0]) ** 2 == backend.probability(
            unitary, [1, 0, 0, 0], [1, 0, 0, 0]
        )
        # Off-diagonal
        assert abs(unitary[2, 1]) ** 2 == backend.probability(
            unitary, [0, 1, 0, 0], [0, 0, 1, 0]
        )

    def test_probability_amplitude_multi(self):
        """
        Confirms that expected elements from the unitary matrix are returned
        for a multi photon input.
        """
        backend = PermanentBackend()
        unitary = random_unitary(4, seed=10)
        # Diagonal
        pa = backend.probability_amplitude(unitary, [1, 0, 0, 0], [1, 0, 0, 0])
        assert pa == pytest.approx(0.429095917729817 - 0.366263376556379j, 1e-8)
        # Off-diagonal
        pa = backend.probability_amplitude(unitary, [0, 1, 0, 0], [0, 0, 1, 0])
        assert pa == pytest.approx(
            -0.15003076436547 + 0.4696358907386921j, 1e-8
        )

    def test_probability_multi(self):
        """
        Confirms that expected probability is returned for a multi photon
        input.
        """
        backend = PermanentBackend()
        unitary = random_unitary(4, seed=11)
        # Diagonal
        p = backend.probability(unitary, [1, 0, 0, 0], [1, 0, 0, 0])
        assert p == pytest.approx(0.6122546643219795, 1e-8)
        # Off-diagonal
        p = backend.probability(unitary, [0, 1, 0, 0], [0, 0, 1, 0])
        assert p == pytest.approx(0.25051188442720407, 1e-8)


class TestPermanentMultipleOutputs:
    """
    Specific tests for the permanent backend, checking that the calculation of
    values for many outputs at once matches that for individual outputs.
    """

    @pytest.mark.parametrize(
        "input_state",
        [[1, 0, 1, 0, 1], [1, 1, 0, 0, 0], [2, 0, 0, 3, 0], [0, 0, 4, 0, 0]],
    )
    def test_probability_amplitudes(self, input_state):
        """
        Checks probability amplitudes for a set of outputs are equivalent to
        those calculated for each output individually.
        """
        backend = PermanentBackend()
        unitary = random_unitary(5, seed=11)
        outputs = backend.state_generator(5, sum(input_state))
        amplitudes = backend.probability_amplitudes(
            unitary, input_state, outputs
        )
        assert len(amplitudes) == len(outputs)
        for output, amplitude in zip(outputs, amplitudes, strict=True):
            assert amplitude == pytest.approx(
                backend.probability_amplitude(unitary, input_state, output)
            )

    @pytest.mark.parametrize(
        "input_state",
        [[1, 0, 1, 0, 1], [1, 1, 0, 0, 0], [2, 0, 0, 3, 0], [0, 0, 4, 0, 0]],
    )
    def test_probabilities(self, input_state):
        """
        Checks probabilities for a set of outputs are equivalent to those
        calculated for each output individually, and that these sum to 1.
        """
        backend = PermanentBackend()
        unitary = random_unitary(5, seed=12)
        outputs = backend.state_generator(5, sum(input_state))
        probs = backend.probabilities(unitary, input_state, outputs)
        assert sum(probs) == pytest.approx(1)
        for output, prob in zip(outputs, probs, strict=True):
            assert prob == pytest.approx(
                backend.probability(unitary, input_state, output)
            )

    def test_probabilities_no_photons(self):
        """
        Checks the vacuum state is returned with a probability of 1 when the
        input does not contain any photons.
        """
        backend = PermanentBackend()
        probs = backend.probabilities(random_unitary(3), [0] * 3, [[0] * 3])
        assert list(probs) == [1]

    def test_probabilities_subset(self):
        """
        Checks correct values are returned when only some of the possible
        outputs are requested, including when an output is repeated.
        """
        backend = PermanentBackend()
        unitary = random_unitary(4, seed=13)
        outputs = [[0, 2, 1, 0], [1, 1, 1, 0], [0, 2, 1, 0], [0, 0, 0, 3]]
        probs = backend.probabilities(unitary, [1, 1, 0, 1], outputs)
        for output, prob in zip(outputs, probs, strict=True):
            assert prob == pytest.approx(
                backend.probability(unitary, [1, 1, 0, 1], output)
            )

    @pytest.mark.parametrize(("n_modes", "n_photons"), [(3, 2), (5, 3), (4, 5)])
    def test_state_generator(self, n_modes, n_photons):
        """
        Checks the state generator produces all unique states for a number of
        modes and photons.
        """
        states = PermanentBackend().state_generator(n_modes, n_photons)
        assert len(states) == comb(n_modes + n_photons - 1, n_photons)
        assert len({tuple(s) for s in states}) == len(states)
        assert all(len(s) == n_modes for s in states)
        assert all(sum(s) == n_photons for s in states)

    def test_state_generator_ordering(self):
        """
        Checks the ordering of the produced states is as expected, as this
        determines the order of values within a probability distribution.
        """
        assert PermanentBackend().state_generator(3, 2) == [
            [2, 0, 0],
            [1, 1, 0],
            [0, 2, 0],
            [1, 0, 1],
            [0, 1, 1],
            [0, 0, 2],
        ]

    @pytest.mark.parametrize("n_modes", [0, -1])
    def test_state_generator_invalid_modes(self, n_modes):
        """
        Checks an error is raised when the number of modes is not positive.
        """
        with pytest.raises(ValueError):
            PermanentBackend().state_generator(n_modes, 2)

    @pytest.mark.parametrize(
        ("n_modes", "n_photons"),
        [(1, 0), (1, 3), (2, 0), (3, 2), (5, 3), (4, 5), (30, 2), (3, 300)],
    )
    def test_fock_basis_array(self, n_modes, n_photons):
        """
        Checks the array version of the Fock basis contains the same states in
        the same order as the list version, including when the photon number
        cannot be stored in 8 bits.
        """
        states = fock_basis_array(n_modes, n_photons)
        assert states.tolist() == fock_basis(n_modes, n_photons)
        assert states.shape[1] == n_modes

    @pytest.mark.parametrize("n_modes", [0, -1])
    def test_fock_basis_array_invalid_modes(self, n_modes):
        """
        Checks an error is raised when the number of modes is not positive.
        """
        with pytest.raises(ValueError):
            fock_basis_array(n_modes, 2)

    @pytest.mark.parametrize(
        "input_state", [[1, 1, 0, 0], [2, 0, 1, 0], [0, 3, 0, 0]]
    )
    def test_lossy_distribution_order(self, input_state):
        """
        Checks the distribution for a lossy circuit matches that found by
        adding the probability of each output to a dictionary in turn,
        including the order of the states, with the zero photon state last.
        """
        circuit = CompiledPhotonicCircuit(4)
        circuit.add(UnitaryMatrix(0, random_unitary(4, seed=34), ""))
        circuit.add(Loss(0, 0.3))
        circuit.add(Loss(3, 0.5))
        backend = PermanentBackend()
        full_input = input_state + [0] * circuit.loss_modes
        outputs = backend.state_generator(len(full_input), sum(input_state))
        probs = backend.probabilities(circuit.U_full, full_input, outputs)
        expected: dict[State, float] = {}
        for output, p in zip(outputs, probs, strict=True):
            state = State(output[:4])
            expected[state] = expected.get(state, 0) + p
        vacuum = expected.pop(State([0] * 4))
        expected[State([0] * 4)] = vacuum
        dist = backend.full_probability_distribution(
            circuit, State(input_state)
        )
        assert list(dist) == list(expected)
        assert list(dist.values()) == pytest.approx(list(expected.values()))

    def test_all_photons_lost(self):
        """
        Checks only the zero photon state is returned when all photons are
        lost.
        """
        circuit = CompiledPhotonicCircuit(3)
        circuit.add(UnitaryMatrix(0, random_unitary(3, seed=35), ""))
        for mode in range(3):
            circuit.add(Loss(mode, 1))
        dist = PermanentBackend().full_probability_distribution(
            circuit, State([1, 1, 0])
        )
        assert dist == {State([0, 0, 0]): 1}


class TestSlos:
    """
    Specific tests for SLOS function to check for errors in calculation.
    """

    def test_hom(self):
        """Check hom result and ensure returned value is as expected."""
        unitary = np.array([[1, 1j], [1j, 1]]) * 1 / (2**0.5)
        r = SLOSBackend().calculate(unitary, State([1, 1]))
        assert r[1, 1] == 0
        assert r[2, 0] == pytest.approx(0.7071067811865475j)

    def test_known_result(self):
        """
        Check produced output matches a previously calculated result.
        """
        unitary = random_unitary(6, seed=23)
        r = SLOSBackend().calculate(unitary, State([1, 0, 1, 0, 1, 0]))
        assert r[1, 1, 1, 0, 0, 0] == pytest.approx(
            -0.0825807219472892 + 0.0727188703263498j
        )

    @pytest.mark.parametrize(
        "input_state",
        [
            [1, 0, 1, 0],
            [1, 1, 1, 1],
            [0, 2, 0, 1],
            [3, 0, 2, 0],
            [0, 0, 5, 0],
            [4, 0, 0, 3],
            [0, 1, 0, 0],
        ],
    )
    def test_permanent_equivalence(self, input_state):
        """
        Checks the amplitudes calculated for all outputs are equivalent to
        those found with the permanent, including when the input has a number
        of photons in the same mode.
        """
        unitary = random_unitary(4, seed=31)
        r = SLOSBackend().calculate(unitary, State(input_state))
        backend = PermanentBackend()
        outputs = backend.state_generator(4, sum(input_state))
        assert len(r) == len(outputs)
        for output in outputs:
            assert r[tuple(output)] == pytest.approx(
                backend.probability_amplitude(unitary, input_state, output)
            )

    def test_output_ordering(self):
        """
        Checks the ordering of the calculated outputs is as expected, as this
        determines the order of values within a probability distribution.
        """
        r = SLOSBackend().calculate(random_unitary(3), State([1, 0, 1]))
        assert list(r) == [
            (2, 0, 0),
            (1, 1, 0),
            (1, 0, 1),
            (0, 2, 0),
            (0, 1, 1),
            (0, 0, 2),
        ]

    def test_no_photons(self):
        """
        Checks only the vacuum state is returned when the input does not
        contain any photons.
        """
        r = SLOSBackend().calculate(random_unitary(3), State([0, 0, 0]))
        assert r == {(0, 0, 0): 1}

    @pytest.mark.parametrize("input_state", [[1, 1, 0, 0], [2, 0, 1, 0]])
    def test_lossy_permanent_equivalence(self, input_state):
        """
        Checks the probability distribution calculated with a lossy circuit is
        equivalent between the SLOS and permanent backends.
        """
        circuit = CompiledPhotonicCircuit(4)
        circuit.add(UnitaryMatrix(0, random_unitary(4, seed=32), ""))
        circuit.add(Loss(0, 0.2))
        circuit.add(Loss(2, 0.4))
        p1 = PermanentBackend().full_probability_distribution(
            circuit, State(input_state)
        )
        p2 = SLOSBackend().full_probability_distribution(
            circuit, State(input_state)
        )
        assert set(p1) == set(p2)
        for state, prob in p1.items():
            assert p2[state] == pytest.approx(prob)

    def test_many_photons_per_mode(self):
        """
        Checks the amplitude is correct when the product of the factorials of
        the input photon numbers is too large for a 64-bit integer.
        """
        r = SLOSBackend().calculate(np.identity(2), State([13, 13]))
        assert r[13, 13] == pytest.approx(1)

    @pytest.mark.parametrize("enabled", [True, False])
    def test_garbage_collection_restored(self, enabled):
        """
        Checks whether garbage collection is enabled is unchanged after a
        probability distribution is calculated.
        """
        circuit = CompiledPhotonicCircuit(4)
        circuit.add(UnitaryMatrix(0, random_unitary(4, seed=33), ""))
        initial = gc.isenabled()
        try:
            if not enabled:
                gc.disable()
            SLOSBackend().full_probability_distribution(
                circuit, State([1, 0, 1, 0])
            )
            assert gc.isenabled() == enabled
        finally:
            if initial:
                gc.enable()


class TestFockBackend:
    """
    Unit tests for FockBackend baseclass.
    """

    @pytest.mark.parametrize("backend", [PermanentBackend(), SLOSBackend()])
    def test_sampler_results_cached(self, backend):
        """
        Confirms that cached results are used when the same Sampler task is run
        on the backend.
        """
        circuit = Unitary(random_unitary(4))
        # Run initial experiment
        sampler = Sampler(circuit, State([1, 0, 1, 0]), 1000)
        backend.run(sampler)
        # Get data and check if it matches the cache
        results = backend._check_cache(sampler._generate_task())
        assert results is not None

    @pytest.mark.parametrize("parent", [PermanentBackend, SLOSBackend])
    def test_sampler_uses_replaced_distribution(self, parent):
        """
        Checks a Sampler uses the full_probability_distribution method of a
        backend when this is replaced in a subclass of an existing backend.
        """
        sampler = Sampler(Unitary(random_unitary(3)), State([1, 0, 0]), 500)
        results = fixed_backend(parent)().run(sampler)
        assert list(sampler.probability_distribution.items()) == list(
            FIXED_DISTRIBUTION.items()
        )
        assert set(results) <= set(FIXED_DISTRIBUTION)
        assert sum(results.values()) == 500

    @pytest.mark.parametrize("parent", [PermanentBackend, SLOSBackend])
    def test_sampler_uses_replaced_arrays(self, parent):
        """
        Checks a Sampler uses the _probability_arrays method of a backend when
        this is replaced after full_probability_distribution.
        """

        class ArrayBackend(fixed_backend(parent)):
            def _probability_arrays(
                self, _circuit: CompiledPhotonicCircuit, _input_state: State
            ) -> ArrayDistribution:
                return ArrayDistribution(np.array([[0, 1, 0]]), np.ones(1))

        sampler = Sampler(Unitary(random_unitary(3)), State([1, 0, 0]), 500)
        results = ArrayBackend().run(sampler)
        assert dict(results) == {State([0, 1, 0]): 500}

    def test_default_probabilities(self):
        """
        Checks the default methods for calculation of values across multiple
        outputs use the methods for a single output of the backend.
        """
        backend = SinglePairBackend()
        unitary = random_unitary(4, seed=21)
        outputs = [[2, 0, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]]
        probs = backend.probabilities(unitary, [1, 0, 1, 0], outputs)
        amplitudes = backend.probability_amplitudes(
            unitary, [1, 0, 1, 0], outputs
        )
        assert probs.dtype == float
        assert amplitudes.dtype == complex
        for i, output in enumerate(outputs):
            assert probs[i] == backend.probability(
                unitary, [1, 0, 1, 0], output
            )
            assert amplitudes[i] == backend.probability_amplitude(
                unitary, [1, 0, 1, 0], output
            )

    @pytest.mark.parametrize("loss", [0, 0.2])
    def test_analyzer_single_pair_equivalence(self, loss):
        """
        Checks Analyzer results are equivalent when all outputs are calculated
        at once and when each input/output pair is calculated individually.
        """
        circuit = PhotonicCircuit(4)
        circuit.add(Unitary(random_unitary(4, seed=22)))
        for m in range(3):
            circuit.bs(m, reflectivity=0.3 + 0.1 * m, loss=loss)
        circuit.herald(3, 0)
        analyzer = Analyzer(
            circuit,
            [State([1, 1, 0]), State([0, 2, 0])],
            post_selection=lambda s: s[0] <= 1,
        )
        r1 = PermanentBackend().run(analyzer)
        r2 = SinglePairBackend().run(analyzer)
        assert r1.outputs == r2.outputs
        assert r1.array == pytest.approx(r2.array)
        assert r1.performance == pytest.approx(r2.performance)

    @pytest.mark.parametrize("loss", [0, 0.2])
    def test_simulator_single_pair_equivalence(self, loss):
        """
        Checks Simulator results are equivalent when all outputs are calculated
        at once and when each input/output pair is calculated individually.
        """
        circuit = PhotonicCircuit(4)
        circuit.add(Unitary(random_unitary(4, seed=23)))
        for m in range(3):
            circuit.bs(m, reflectivity=0.3 + 0.1 * m, loss=loss)
        circuit.herald(3, 0)
        simulator = Simulator(circuit, [State([1, 1, 0]), State([0, 2, 0])])
        r1 = PermanentBackend().run(simulator)
        r2 = SinglePairBackend().run(simulator)
        assert r1.outputs == r2.outputs
        assert r1.array == pytest.approx(r2.array)
