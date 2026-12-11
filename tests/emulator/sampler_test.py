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

import numpy as np
import pytest

from lightworks import (
    ModeMismatchError,
    Parameter,
    PhotonicCircuit,
    PhotonNumberError,
    PostSelection,
    Sampler,
    State,
    Unitary,
    convert,
    random_unitary,
)
from lightworks.emulator import Backend, Detector, Source
from lightworks.emulator.backends import PermanentBackend
from lightworks.emulator.simulation import SamplerRunner
from lightworks.emulator.simulation.probability_distribution import pdist_calc
from lightworks.emulator.utils.distribution import (
    ArrayDistribution,
    sequential_sum,
)
from lightworks.sdk.circuit.photonic_compiler import CompiledPhotonicCircuit
from lightworks.sdk.circuit.photonic_components import Loss
from lightworks.sdk.results import ProbabilityDistribution

P_BACKEND = Backend("permanent")


class TestSamplerGeneral:
    """
    Unit tests to check non-backend specific functionality of Sampler.
    """

    @pytest.mark.parametrize("n_samples", [1, 20, 5000])
    def test_sample_ordering(self, n_samples):
        """
        Checks that sampled states are counted correctly and are returned in
        the order that they were first sampled from the distribution.
        """
        dist = {
            State([2, 0, 0]): 0.3,
            State([1, 1, 0]): 0.05,
            State([0, 2, 0]): 0.4,
            State([1, 0, 1]): 0.0,
            State([0, 1, 1]): 0.25,
        }
        sampler = Sampler(Unitary(random_unitary(3)), State([1, 1, 0]), 10)
        runner = SamplerRunner(
            sampler._generate_task(),
            PermanentBackend().full_probability_distribution,
        )
        results = runner._gen_samples_from_dist(dist, n_samples, seed=7)
        # Find expected results by counting each of the samples individually
        states = list(dist)
        rng = np.random.default_rng(7)
        samples = rng.choice(len(states), p=list(dist.values()), size=n_samples)
        expected = {}
        for i in samples:
            expected[states[i]] = expected.get(states[i], 0) + 1
        assert results == expected
        assert list(results) == list(expected)

    def test_sample_n_states_seed(self):
        """
        Checks that two successive function calls with a consistent seed
        produce the same result.
        """
        circuit = Unitary(random_unitary(4))
        sampler = Sampler(circuit, State([1, 0, 1, 0]), 5000, random_seed=1)
        results = P_BACKEND.run(sampler)
        results2 = P_BACKEND.run(sampler)
        assert results == results2

    def test_sample_n_states_seed_detector(self):
        """
        Checks that two successive function calls with a consistent seed
        produce the same result when an imperfect detector is used.
        """
        circuit = Unitary(random_unitary(4))
        sampler = Sampler(
            circuit,
            State([1, 0, 1, 0]),
            5000,
            detector=Detector(efficiency=0.5, p_dark=1e-3),
            random_seed=1,
            sampling_mode="input",
        )
        results = P_BACKEND.run(sampler)
        results2 = P_BACKEND.run(sampler)
        assert results == results2

    def test_circuit_update_with_sampler(self):
        """
        Checks that when a circuit is modified then the sampler recalculates
        the probability distribution.
        """
        circuit = Unitary(random_unitary(4))
        sampler = Sampler(circuit, State([1, 0, 1, 0]), 1000)
        P_BACKEND.run(sampler)
        p1 = sampler.probability_distribution
        circuit.bs(0)
        circuit.bs(2)
        P_BACKEND.run(sampler)
        p2 = sampler.probability_distribution
        assert p1 != p2

    def test_circuit_parameter_update_with_sampler(self):
        """
        Checks that when the parameters of a circuit are updated then the
        corresponding probability distribution is modified.
        """
        p = Parameter(0.3)
        circuit = PhotonicCircuit(4)
        circuit.bs(0, reflectivity=p)
        circuit.bs(2, reflectivity=p)
        circuit.bs(1, reflectivity=p)
        sampler = Sampler(circuit, State([1, 0, 1, 0]), 1000)
        P_BACKEND.run(sampler)
        p1 = sampler.probability_distribution
        p.set(0.7)
        P_BACKEND.run(sampler)
        p2 = sampler.probability_distribution
        assert p1 != p2

    def test_input_update_with_sampler(self):
        """
        Confirms that changing the input state to the sampler alters the
        produced results.
        """
        circuit = Unitary(random_unitary(4))
        sampler = Sampler(circuit, State([1, 0, 1, 0]), 1000)
        P_BACKEND.run(sampler)
        p1 = sampler.probability_distribution
        sampler.input_state = State([0, 1, 0, 1])
        P_BACKEND.run(sampler)
        p2 = sampler.probability_distribution
        assert p1 != p2

    def test_circuit_assignment(self):
        """
        Confirms that a PhotonicCircuit cannot be replaced with a
        non-PhotonicCircuit through the circuit attribute.
        """
        circuit = Unitary(random_unitary(4))
        sampler = Sampler(circuit, State([1, 0, 1, 0]), 1000)
        with pytest.raises(TypeError):
            sampler.circuit = random_unitary(4)

    def test_input_assignmnet(self):
        """
        Checks that the input state of the sampler cannot be assigned to a
        non-State value and requires the correct number of modes.
        """
        circuit = Unitary(random_unitary(4))
        sampler = Sampler(circuit, State([1, 0, 1, 0]), 1000)
        # Incorrect type
        with pytest.raises(TypeError):
            sampler.input_state = [1, 2, 3, 4]
        # Incorrect number of modes
        with pytest.raises(ModeMismatchError):
            sampler.input_state = State([1, 2, 3])

    def test_source_assignment(self):
        """
        Confirms that a Source cannot be replaced with a non-source object
        through the source attribute.
        """
        circuit = Unitary(random_unitary(4))
        sampler = Sampler(circuit, State([1, 0, 1, 0]), 1000)
        with pytest.raises(TypeError):
            sampler.source = random_unitary(4)

    def test_detector_assignment(self):
        """
        Confirms that a Detector cannot be replaced with a non-detector object
        through the detector attribute.
        """
        circuit = Unitary(random_unitary(4))
        sampler = Sampler(circuit, State([1, 0, 1, 0]), 1000)
        with pytest.raises(TypeError):
            sampler.detector = random_unitary(4)

    def test_imperfect_source_update_with_sampler(self):
        """
        Checks that updating the parameters of a source will alter the
        calculated probability distribution from the sampler.
        """
        circuit = Unitary(random_unitary(4))
        source = Source(
            brightness=0.9,
            purity=0.9,
            indistinguishability=0.9,
            probability_threshold=1e-6,
        )
        sampler = Sampler(circuit, State([1, 0, 1, 0]), 1000, source=source)
        P_BACKEND.run(sampler)
        p1 = sampler.probability_distribution
        # Indistinguishability
        source.indistinguishability = 0.2
        P_BACKEND.run(sampler)
        p2 = sampler.probability_distribution
        assert p1 != p2
        # Purity (reset previous variable to original value)
        source.indistinguishability = 0.9
        source.purity = 0.7
        P_BACKEND.run(sampler)
        p2 = sampler.probability_distribution
        assert p1 != p2
        # Brightness
        source.purity = 0.9
        source.brightness = 0.4
        P_BACKEND.run(sampler)
        p2 = sampler.probability_distribution
        assert p1 != p2
        # Probability threshold
        source.brightness = 0.9
        source.probability_threshold = 1e-3
        P_BACKEND.run(sampler)
        p2 = sampler.probability_distribution
        assert p1 != p2
        # Return all values to defaults and check this then returns the
        # original distribution
        source.probability_threshold = 1e-6
        P_BACKEND.run(sampler)
        p2 = sampler.probability_distribution
        assert p1 == p2

    def test_slos_equivalence_basic(self):
        """
        Checks probability distribution calculation from a simple unitary is
        nearly equivalent using both permanent and slos calculations.
        """
        circuit = Unitary(random_unitary(4))
        # Permanent
        sampler = Sampler(circuit, State([1, 0, 1, 0]), 1000)
        P_BACKEND.run(sampler)
        p1 = sampler.probability_distribution
        # SLOS
        Backend("slos").run(sampler)
        p2 = sampler.probability_distribution
        for s in p1:
            if round(p1[s], 8) != round(p2[s], 8):
                pytest.fail("Methods do not produce equivalent distributions.")

    def test_slos_equivalence_complex(self):
        """
        Checks probability distribution calculation is nearly equivalent using
        both permanent and slos calculations, when using loss and an imperfect
        source.
        """
        circuit = Unitary(random_unitary(4))
        for i in range(4):
            circuit.loss(i, 1)
        source = Source(indistinguishability=0.9, brightness=0.9, purity=0.9)
        # Permanent
        sampler = Sampler(
            circuit,
            State([1, 0, 1, 0]),
            1000,
            source=source,
        )
        P_BACKEND.run(sampler)
        p1 = sampler.probability_distribution
        # SLOS
        Backend("slos").run(sampler)
        p2 = sampler.probability_distribution
        # Test equivalence
        for s in p1:
            if round(p1[s], 8) != round(p2[s], 8):
                pytest.fail("Methods do not produce equivalent distributions.")

    def test_backend_updated_recalculates(self):
        """
        Checks that updating the backend causes recalculation of the
        probability distribution. This is achieved by checking a cache doesn't
        exist on the new backend.
        """
        circuit = Unitary(random_unitary(4))
        # Get initial distribution
        sampler = Sampler(circuit, State([1, 0, 1, 0]), 1000)
        P_BACKEND.run(sampler)
        b2 = Backend("slos")
        # Check attribute doesn't exist
        assert not hasattr(b2._backend, "_cache")

    def test_output_heralds_too_large(self):
        """
        Confirms a PhotonNumberError is raised when the number of output heralds
        is larger than the number of photons input into the system.
        """
        circuit = Unitary(random_unitary(4))
        circuit.herald(3, (0, 2))
        sampler = Sampler(circuit, State([1, 0, 0]), 1000)
        with pytest.raises(PhotonNumberError):
            sampler._generate_task()


@pytest.mark.parametrize("backend", [Backend("permanent"), Backend("slos")])
class TestSamplerCalculationBackends:
    """
    Unit tests to check results produced by Sampler object in the emulator with
    both SLOS and permanent backends.
    """

    def test_hom(self, backend):
        """
        Checks sampling a basic 2 photon input onto a 50:50 beam splitter,
        which should undergo HOM, producing outputs of |2,0> and |0,2>.
        """
        circuit = PhotonicCircuit(2)
        circuit.bs(0)
        n_sample = 100000
        sampler = Sampler(circuit, State([1, 1]), n_sample, random_seed=21)
        results = backend.run(sampler)
        assert len(results) == 2
        assert 0.49 < results[State([2, 0])] / n_sample < 0.51
        assert 0.49 < results[State([0, 2])] / n_sample < 0.51

    def test_hom_sample_n_outputs(self, backend):
        """
        Checks a lossy hom experiment with sample N outputs produces outputs of
        |2,0> and |0,2>.
        """
        circuit = PhotonicCircuit(2)
        circuit.bs(0, loss=0.1)
        n_sample = 100000
        sampler = Sampler(
            circuit, State([1, 1]), n_sample, random_seed=54, min_detection=2
        )
        results = backend.run(sampler)
        assert sum(results.values()) == n_sample
        assert 0.49 < results[State([2, 0])] / n_sample < 0.51
        assert 0.49 < results[State([0, 2])] / n_sample < 0.51

    def test_known_result(self, backend):
        """
        Builds a circuit which produces a known result and checks this is found
        at the output.
        """
        # Build circuit
        circuit = PhotonicCircuit(4)
        circuit.bs(1)
        circuit.mode_swaps({0: 1, 1: 0, 2: 3, 3: 2})
        circuit.bs(0, 3)
        # And check output counts
        sampler = Sampler(circuit, State([1, 0, 0, 1]), 1000)
        results = backend.run(sampler)
        assert results[State([0, 1, 1, 0])] == 1000

    def test_known_result_single_sample(self, backend):
        """
        Builds a circuit which produces a known result and checks this is found
        at the output, when using the sample method to get a single value.
        """
        # Build circuit
        circuit = PhotonicCircuit(4)
        circuit.bs(1)
        circuit.mode_swaps({0: 1, 1: 0, 2: 3, 3: 2})
        circuit.bs(0, 3)
        # And check output counts
        sampler = Sampler(circuit, State([1, 0, 0, 1]), 1)
        output = next(iter(backend.run(sampler)))
        assert output == State([0, 1, 1, 0])

    def test_sampling_perfect_source(self, backend):
        """
        Checks that the probability distribution calculated by the sampler is
        correct for a perfect source.
        """
        unitary = Unitary(random_unitary(4, seed=20))
        sampler = Sampler(unitary, State([1, 0, 1, 0]), 1000)
        backend.run(sampler)
        p = sampler.probability_distribution[State([0, 1, 1, 0])]
        assert p == pytest.approx(0.112093500, 1e-8)

    def test_sampling_imperfect_source(self, backend):
        """
        Checks that the probability distribution calculated by the sampler is
        correct for an imperfect source.
        """
        unitary = Unitary(random_unitary(4, seed=20))
        source = Source(purity=0.9, brightness=0.9, indistinguishability=0.9)
        sampler = Sampler(unitary, State([1, 0, 1, 0]), 1000, source=source)
        backend.run(sampler)
        p = sampler.probability_distribution[State([0, 0, 1, 0])]
        assert p == pytest.approx(0.0129992654, 1e-8)

    def test_sampling_2photons_in_mode_perfect_source(self, backend):
        """
        Checks that the probability distribution calculated by the sampler is
        correct for a perfect source with 2 photons in single input mode.
        """
        unitary = Unitary(random_unitary(4, seed=20))
        sampler = Sampler(unitary, State([0, 2, 0, 0]), 1000)
        backend.run(sampler)
        p = sampler.probability_distribution[State([0, 1, 1, 0])]
        assert p == pytest.approx(0.2875114938, 1e-8)

    def test_sampling_2photons_in_mode_imperfect_source(self, backend):
        """
        Checks that the probability distribution calculated by the sampler is
        correct for an imperfect source with 2 photons in single input mode.
        """
        unitary = Unitary(random_unitary(4, seed=20))
        source = Source(purity=0.9, brightness=0.9, indistinguishability=0.9)
        sampler = Sampler(unitary, State([0, 2, 0, 0]), 1000, source=source)
        backend.run(sampler)
        p = sampler.probability_distribution[State([0, 0, 1, 0])]
        assert p == pytest.approx(0.09767722765, 1e-8)

    def test_lossy_sampling_perfect_source(self, backend):
        """
        Checks that the probability distribution calculated by the sampler with
        a lossy circuit is correct for a perfect source.
        """
        # Build circuit
        circuit = PhotonicCircuit(4)
        circuit.bs(0, loss=convert.db_loss_to_decimal(1))
        circuit.bs(2, loss=convert.db_loss_to_decimal(2))
        circuit.ps(1, 0.3, loss=convert.db_loss_to_decimal(0.5))
        circuit.ps(3, 0.3, loss=convert.db_loss_to_decimal(0.5))
        circuit.bs(1, loss=convert.db_loss_to_decimal(1))
        circuit.bs(2, loss=convert.db_loss_to_decimal(2))
        circuit.ps(1, 0.3, loss=convert.db_loss_to_decimal(0.5))
        # Sample from circuit
        sampler = Sampler(circuit, State([1, 0, 1, 0]), 1000)
        backend.run(sampler)
        p = sampler.probability_distribution[State([0, 1, 1, 0])]
        assert p == pytest.approx(0.01111424631, 1e-8)
        p = sampler.probability_distribution[State([0, 0, 0, 0])]
        assert p == pytest.approx(0.24688532527, 1e-8)

    def test_lossy_sampling_imperfect_source(self, backend):
        """
        Checks that the probability distribution calculated by the sampler with
        a lossy circuit is correct for an imperfect source.
        """
        # Build circuit
        circuit = PhotonicCircuit(4)
        circuit.bs(0, loss=convert.db_loss_to_decimal(1))
        circuit.bs(2, loss=convert.db_loss_to_decimal(2))
        circuit.ps(1, 0.3, loss=convert.db_loss_to_decimal(0.5))
        circuit.ps(3, 0.3, loss=convert.db_loss_to_decimal(0.5))
        circuit.bs(1, loss=convert.db_loss_to_decimal(1))
        circuit.bs(2, loss=convert.db_loss_to_decimal(2))
        circuit.ps(1, 0.3, loss=convert.db_loss_to_decimal(0.5))
        # Sample from circuit
        source = Source(purity=0.9, brightness=0.9, indistinguishability=0.9)
        sampler = Sampler(circuit, State([1, 0, 1, 0]), 1000, source=source)
        backend.run(sampler)
        p = sampler.probability_distribution[State([0, 0, 1, 0])]
        assert p == pytest.approx(0.03122592963, 1e-8)
        p = sampler.probability_distribution[State([0, 0, 0, 0])]
        assert p == pytest.approx(0.28709359025, 1e-8)

    def test_imperfect_detection(self, backend):
        """Tests the behaviour of detectors with less than ideal efficiency."""
        circuit = Unitary(random_unitary(4))
        # Control
        detector = Detector(efficiency=1)
        sampler = Sampler(
            circuit,
            State([1, 0, 1, 0]),
            1000,
            detector=detector,
            sampling_mode="input",
        )
        results = backend.run(sampler)
        undetected_photons = False
        for s in results:
            if s.n_photons < 2:
                undetected_photons = True
                break
        assert not undetected_photons
        # With lossy detector
        detector = Detector(efficiency=0.5)
        sampler.detector = detector
        results = backend.run(sampler)
        undetected_photons = False
        for s in results:
            if s.n_photons < 2:
                undetected_photons = True
                break
        assert undetected_photons

    def test_detector_dark_counts(self, backend):
        """Confirms detector dark counts are introduced as expected."""
        circuit = Unitary(random_unitary(4))
        # Control
        detector = Detector(p_dark=0)
        sampler = Sampler(
            circuit,
            State([0, 0, 0, 0]),
            1000,
            detector=detector,
            sampling_mode="input",
        )
        results = backend.run(sampler)
        dark_counts = False
        for s in results:
            if s.n_photons > 0:
                dark_counts = True
                break
        assert not dark_counts
        # With dark counts enabled
        detector = Detector(p_dark=0.1)
        sampler.detector = detector
        results = backend.run(sampler)
        dark_counts = False
        for s in results:
            if s.n_photons > 0:
                dark_counts = True
                break
        assert dark_counts

    def test_detector_photon_counting(self, backend):
        """
        Checks that detector photon counting control alters the output states
        as expected after sampling.
        """
        circuit = Unitary(random_unitary(4))
        # Photon number resolving
        detector = Detector(photon_counting=True)
        sampler = Sampler(circuit, State([1, 0, 1, 0]), 1000, detector=detector)
        results = backend.run(sampler)
        all_2_photon_states = True
        for s in results:
            if s.n_photons < 2:
                all_2_photon_states = False
                break
        assert all_2_photon_states
        # Non-photon number resolving
        detector = Detector(photon_counting=False)
        sampler.detector = detector
        results = backend.run(sampler)
        sub_2_photon_states = False
        for s in results:
            if s.n_photons < 2:
                sub_2_photon_states = True
                break
        assert sub_2_photon_states

    @pytest.mark.parametrize("n_output", [0, 1])
    @pytest.mark.flaky(reruns=3)
    def test_herald_equivalent(self, backend, n_output):
        """
        Checks that results are equivalent if a herald is used vs
        post-selection on a non-heralded circuit.
        """
        circuit = Unitary(random_unitary(6))
        # Sampler without built-in heralds
        sampler = Sampler(
            circuit,
            State([1, 1, 0, 1, 0, 0]),
            50000,
            post_selection=lambda s: s[1] == 1 and s[3] == n_output,
        )
        results = backend.run(sampler)
        # Then add and re-sample
        circuit.herald((0, 1), 1)
        circuit.herald((2, 3), (0, n_output))
        sampler = Sampler(circuit, State([1, 1, 0, 0]), 50000)
        results2 = backend.run(sampler)
        # Check all results with outputs greater than 2000
        for s, c in results2.items():
            if c > 2000:
                full_s = (
                    s[0:1] + State([1]) + s[1:2] + State([n_output]) + s[2:]
                )
                # Check results are within 10%
                assert pytest.approx(results[full_s], 0.1) == c

    @pytest.mark.parametrize("n_output", [0, 1])
    @pytest.mark.flaky(reruns=3)
    def test_herald_equivalent_grouped(self, backend, n_output):
        """
        Checks that results are equivalent if a herald is used vs
        post-selection on a non-heralded circuit when a grouped circuit is used.
        """
        circuit = Unitary(random_unitary(6))
        # Sampler without built-in heralds
        sampler = Sampler(
            circuit,
            State([1, 1, 0, 1, 0, 0]),
            50000,
            post_selection=lambda s: s[1] == 1 and s[3] == n_output,
        )
        results = backend.run(sampler)
        # Then add and re-sample
        circuit.herald((0, 1), 1)
        circuit.herald((2, 3), (0, n_output))
        full_circ = PhotonicCircuit(4)
        full_circ.add(circuit)
        sampler = Sampler(full_circ, State([1, 1, 0, 0]), 50000)
        results2 = backend.run(sampler)
        # Check all results with outputs greater than 2000
        for s, c in results2.items():
            if c > 2000:
                full_s = (
                    s[0:1] + State([1]) + s[1:2] + State([n_output]) + s[2:]
                )
                # Check results are within 10%
                assert pytest.approx(results[full_s], 0.1) == c

    @pytest.mark.flaky(reruns=2)
    def test_herald_equivalent_imperfect_source(self, backend):
        """
        Checks that results are equivalent if a herald is used vs
        post-selection on a non-heralded circuit, while also including an
        imperfect photon source.
        """
        circuit = Unitary(random_unitary(6))
        # Define source to use
        source = Source(purity=0.9, brightness=0.9, indistinguishability=0.9)
        # Sampler without built-in heralds
        sampler = Sampler(
            circuit,
            State([1, 1, 0, 1, 0, 0]),
            50000,
            source=source,
            post_selection=lambda s: s[1] == 1 and s[3] == 0,
        )
        results = backend.run(sampler)
        # Then add and re-sample
        circuit.herald((0, 1), 1)
        circuit.herald((2, 3), 0)
        sampler = Sampler(circuit, State([1, 1, 0, 0]), 50000, source=source)
        results2 = backend.run(sampler)
        # Check all results with outputs greater than 2000
        for s, c in results2.items():
            if c > 2000:
                full_s = s[0:1] + State([1]) + s[1:2] + State([0]) + s[2:]
                # Check results are within 10%
                assert pytest.approx(results[full_s], 0.1) == c

    @pytest.mark.flaky(reruns=2)
    def test_herald_equivalent_lossy(self, backend):
        """
        Checks that results are equivalent if a herald is used vs
        post-selection on a non-heralded lossy circuit.
        """
        circuit = Unitary(random_unitary(6))
        for i in range(6):
            circuit.loss(i, (i + 1) / 10)
        # Sampler without built-in heralds
        sampler = Sampler(
            circuit,
            State([1, 1, 0, 1, 0, 0]),
            50000,
            post_selection=lambda s: s[1] == 1 and s[3] == 0,
        )
        results = backend.run(sampler)
        # Then add and re-sample
        circuit.herald((0, 1), 1)
        circuit.herald((2, 3), 0)
        sampler = Sampler(circuit, State([1, 1, 0, 0]), 50000)
        results2 = backend.run(sampler)
        # Check all results with outputs greater than 2000
        for s, c in results2.items():
            if c > 2000:
                full_s = s[0:1] + State([1]) + s[1:2] + State([0]) + s[2:]
                # Check results are within 10%
                assert pytest.approx(results[full_s], 0.1) == c

    @pytest.mark.parametrize("n_output", [0, 1])
    @pytest.mark.flaky(reruns=3)
    def test_herald_equivalent_lossy_imperfect_source(self, backend, n_output):
        """
        Checks that results are equivalent if a herald is used vs
        post-selection on a non-heralded lossy circuit, while also including an
        imperfect photon source.
        """
        circuit = Unitary(random_unitary(6))
        for i in range(6):
            circuit.loss(i, (i + 1) / 10)
        # Define source to use
        source = Source(purity=0.9, brightness=0.9, indistinguishability=0.9)
        # Sampler without built-in heralds
        post_select = PostSelection()
        post_select.add(1, 1)
        post_select.add(3, n_output)
        sampler = Sampler(
            circuit,
            State([1, 1, 0, 1, 0, 0]),
            50000,
            source=source,
            post_selection=post_select,
        )
        results = backend.run(sampler)
        # Then add and re-sample
        circuit.herald((0, 1), 1)
        circuit.herald((2, 3), (0, n_output))
        sampler = Sampler(circuit, State([1, 1, 0, 0]), 50000, source=source)
        results2 = backend.run(sampler)
        # Check all results with outputs greater than 2000
        for s, c in results2.items():
            if c > 2000:
                full_s = (
                    s[0:1] + State([1]) + s[1:2] + State([n_output]) + s[2:]
                )
                # Check results are within 10%
                assert pytest.approx(results[full_s], 0.1) == c

    def test_hom_imperfect_brightness(self, backend):
        """
        Checks sampling a basic 2 photon input onto a 50:50 beam splitter,
        which should undergo HOM, producing outputs of |2,0> and |0,2>.
        Includes imperfect brightness.
        """
        circuit = PhotonicCircuit(2)
        circuit.bs(0)
        n_sample = 100000
        sampler = Sampler(
            circuit,
            State([1, 1]),
            n_sample,
            source=Source(brightness=0.8),
            random_seed=21,
            min_detection=2,
        )
        results = backend.run(sampler)
        assert len(results) == 2
        assert 0.49 < results[State([2, 0])] / n_sample < 0.51
        assert 0.49 < results[State([0, 2])] / n_sample < 0.51

    def test_loss_variable_value(self, backend):
        """
        Checks that Sampler is able to support number of required loss elements
        changing if these are part of a parameterized circuits.
        """
        loss = Parameter(0)
        circuit = PhotonicCircuit(4)
        circuit.bs(0, loss=loss)
        circuit.bs(2, loss=loss)
        circuit.bs(1, loss=loss)
        # Initially sample
        sampler = Sampler(circuit, State([1, 0, 1, 0]), 10000)
        backend.run(sampler)
        # Add loss and resample
        loss.set(1)
        backend.run(sampler)


def reference_output_samples(sampler, post_select, n_samples, seed):
    """
    Finds the samples expected in output sampling mode, by applying
    the detector, heralding and post-selection to each state of the probability
    distribution in turn and then sampling from the result.
    """
    heralds = sampler.circuit.heralds.output
    counting = sampler.detector is None or sampler.detector.photon_counting
    min_detection = sampler.min_detection or 0
    dist = {}
    for s, p in sampler.probability_distribution.items():
        state = list(s) if counting else [min(n, 1) for n in s]
        if any(state[m] != n for m, n in heralds.items()):
            continue
        reduced = State([n for i, n in enumerate(state) if i not in heralds])
        if reduced.n_photons >= min_detection and post_select(reduced):
            dist[reduced] = dist.get(reduced, 0) + p
    states = list(dist)
    probs = np.array(list(dist.values()))
    probs /= sum(probs)
    samples = np.random.default_rng(seed).choice(
        len(states), p=probs, size=n_samples
    )
    expected = {}
    for i in samples:
        expected[states[i]] = expected.get(states[i], 0) + 1
    return expected


def input_mode_runner(states, probs, n_samples, seed):
    """
    Creates a SamplerRunner in input sampling mode which uses the provided
    states and probabilities as its distribution.
    """
    sampler = Sampler(
        Unitary(random_unitary(3)),
        State([1, 1, 0]),
        n_samples,
        random_seed=seed,
        sampling_mode="input",
    )
    runner = SamplerRunner(
        sampler._generate_task(),
        PermanentBackend().full_probability_distribution,
    )
    runner.distribution_calculator()
    runner.distribution = ArrayDistribution(np.array(states), probs)
    return runner


class TestSamplerDistributionProcessing:
    """
    Unit tests to check the processing of probability distributions by the
    Sampler, which uses arrays of states.
    """

    @pytest.mark.parametrize("backend", ["permanent", "slos"])
    def test_probability_distribution_matches_backend(self, backend):
        """
        Checks the probability distribution of a Sampler is the same as that
        from the backend, including the order of states.
        """
        circuit = Unitary(random_unitary(5, seed=3))
        sampler = Sampler(circuit, State([1, 1, 0, 1, 0]), 100)
        emulator_backend = Backend(backend)
        emulator_backend.run(sampler)
        expected = emulator_backend._backend.full_probability_distribution(
            circuit._build(), State([1, 1, 0, 1, 0])
        )
        dist = sampler.probability_distribution
        assert isinstance(dist, ProbabilityDistribution)
        assert list(dist.items()) == list(expected.items())

    def test_probability_distribution_reused(self):
        """
        Checks the same probability distribution is returned on repeated
        access.
        """
        sampler = Sampler(Unitary(random_unitary(4)), State([1, 0, 1, 0]), 100)
        Backend("slos").run(sampler)
        assert sampler.probability_distribution is (
            sampler.probability_distribution
        )

    def test_probability_distribution_from_cache(self):
        """
        Checks the probability distribution is the same when the cached
        results of a backend are used.
        """
        backend = Backend("slos")
        circuit = Unitary(random_unitary(4))
        sampler = Sampler(circuit, State([1, 0, 1, 0]), 100)
        backend.run(sampler)
        p1 = sampler.probability_distribution
        sampler2 = Sampler(circuit, State([1, 0, 1, 0]), 100)
        backend.run(sampler2)
        p2 = sampler2.probability_distribution
        assert p1 is not p2
        assert list(p1.items()) == list(p2.items())

    @pytest.mark.parametrize("backend", ["permanent", "slos"])
    @pytest.mark.parametrize("seed", range(8))
    def test_probability_distribution_lossy_source(self, backend, seed):
        """
        Checks the combined distribution from an imperfect source in a lossy
        circuit has the vacuum state probability set so that it is
        normalised. Whether the total probability before this is slightly
        above or below 1 depends on rounding, so a number of circuits are
        used.
        """
        circuit = Unitary(random_unitary(4, seed=seed))
        for i in range(4):
            circuit.loss(i, 0.2)
        sampler = Sampler(
            circuit,
            State([1, 1, 1, 0]),
            100,
            source=Source(brightness=0.8),
        )
        Backend(backend).run(sampler)
        dist = sampler.probability_distribution
        assert sum(dist.values()) == pytest.approx(1)
        assert len(set(dist)) == len(dist)
        assert State([0, 0, 0, 0]) in dist

    @pytest.mark.parametrize(
        ("states", "probs"),
        [
            ([[1, 0], [0, 1], [0, 0]], [0.3, 0.6, 0.1]),
            ([[0, 0], [1, 0], [0, 1]], [0.2, 0.7, 0.1]),
        ],
        ids=["vacuum-last", "vacuum-first"],
    )
    def test_vacuum_probability_rounding(self, states, probs):
        """
        Checks an existing vacuum state probability is kept when a normalised
        distribution sums to slightly less than 1 because of rounding, rather
        than being replaced by the small remainder.
        """
        circuit = CompiledPhotonicCircuit(2)
        circuit.add(Loss(0, 0.5))
        dist = ArrayDistribution(np.array(states), np.array(probs))
        assert sequential_sum(dist.probabilities) < 1

        def probability_func(
            _circuit: CompiledPhotonicCircuit, _input_state: State
        ) -> ArrayDistribution:
            return dist

        result = pdist_calc(
            circuit, {State([1, 0]): 1}, probability_func
        ).to_dict()
        vacuum = probs[states.index([0, 0])]
        assert result[State([0, 0])] == pytest.approx(vacuum)
        assert sum(result.values()) == pytest.approx(1)

    @pytest.mark.parametrize(
        ("heralds", "counting", "min_detection"),
        [
            ({}, True, None),
            ({}, False, None),
            ({4: 1, 5: 0}, True, None),
            ({4: 1, 5: 0}, False, None),
            ({4: 0}, True, 2),
            ({4: 0}, False, 1),
        ],
    )
    @pytest.mark.parametrize("loss", [False, True])
    def test_output_samples_match_reference(
        self, heralds, counting, min_detection, loss
    ):
        """
        Checks the samples produced in output mode match those found by
        processing each state of the distribution individually, when using
        heralds, threshold detectors and minimum detection numbers.
        """
        circuit = Unitary(random_unitary(6, seed=4))
        if loss:
            for i in range(6):
                circuit.loss(i, 0.1)
        for mode, n in heralds.items():
            circuit.herald(mode, n)
        n_in = 6 - len(heralds)
        state = State([1, 1, 1] + [0] * (n_in - 3))
        sampler = Sampler(
            circuit,
            state,
            5000,
            detector=Detector(photon_counting=counting),
            min_detection=min_detection,
            random_seed=9,
        )
        results = Backend("slos").run(sampler)
        expected = reference_output_samples(sampler, lambda _: True, 5000, 9)
        assert list(results.items()) == list(expected.items())

    @pytest.mark.parametrize("counting", [True, False])
    def test_post_selection_types_match_reference(self, counting):
        """
        Checks post-selection rules, functions and other post-selection objects
        all produce the samples expected when processing each state of the
        distribution individually.
        """

        def function(s):
            return s[0] + s[1] == 1 and s[3] in {0, 1}

        class CustomPostSelection(PostSelection):
            pass

        rules = PostSelection()
        rules.add((0, 1), 1)
        rules.add(3, (0, 1))
        custom = CustomPostSelection()
        custom.add((0, 1), 1)
        custom.add(3, (0, 1))
        circuit = Unitary(random_unitary(5, seed=8))
        circuit.herald(4, 0)
        expected = None
        for post_selection in [rules, function, custom]:
            sampler = Sampler(
                circuit,
                State([1, 1, 1, 0]),
                5000,
                post_selection=post_selection,
                detector=Detector(photon_counting=counting),
                random_seed=12,
            )
            results = Backend("permanent").run(sampler)
            if expected is None:
                expected = reference_output_samples(sampler, function, 5000, 12)
            assert list(results.items()) == list(expected.items())

    def test_runner_without_array_function(self):
        """
        Checks a SamplerRunner produces the same results when only a function
        for finding a probability distribution as a dictionary is provided.
        """
        backend = PermanentBackend()
        circuit = Unitary(random_unitary(4, seed=6))
        circuit.loss(0, 0.3)
        sampler = Sampler(
            circuit,
            State([1, 1, 0, 0]),
            1000,
            source=Source(brightness=0.9),
            random_seed=4,
        )
        results = []
        for args in [
            (backend.full_probability_distribution,),
            (
                backend.full_probability_distribution,
                backend._probability_arrays,
            ),
        ]:
            runner = SamplerRunner(sampler._generate_task(), *args)
            runner.distribution_calculator()
            results.append(runner.run())
        assert list(results[0].items()) == list(results[1].items())

    def test_input_mode_renormalisation(self):
        """
        Checks a distribution which is slightly away from normalisation is
        re-normalised when sampling in input mode, and that the samples are
        those expected from the normalised distribution.
        """
        states = [[2, 0, 0], [1, 1, 0], [0, 1, 1]]
        probs = np.array([0.3, 0.5, 0.199])
        runner = input_mode_runner(states, probs, 2000, 5)
        results = runner.run()
        normalised = probs / sequential_sum(probs)
        assert runner.distribution.states.tolist() == states
        assert runner.distribution.probabilities.tolist() == normalised.tolist()
        samples = np.random.default_rng(5).choice(3, p=normalised, size=2000)
        expected = {}
        for i in samples:
            state = State(states[i])
            expected[state] = expected.get(state, 0) + 1
        assert list(results.items()) == list(expected.items())

    def test_input_mode_normalisation_error(self):
        """
        Checks an error is raised when sampling in input mode from a
        distribution which is far from normalisation.
        """
        runner = input_mode_runner(
            [[2, 0, 0], [1, 1, 0], [0, 1, 1]], np.array([0.3, 0.5, 0.1]), 100, 5
        )
        with pytest.raises(ValueError, match="normalisation"):
            runner.run()
