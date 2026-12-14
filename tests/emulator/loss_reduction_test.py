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

import numpy as np
import pytest

from lightworks import (
    Analyzer,
    PhotonicCircuit,
    PostSelection,
    Sampler,
    State,
    Unitary,
    interferometers,
    random_unitary,
    settings,
)
from lightworks.emulator import Backend, Detector, Source
from lightworks.emulator.backends import PermanentBackend, SLOSBackend
from lightworks.emulator.simulation.probability_distribution import pdist_calc
from lightworks.emulator.utils.distribution import ArrayDistribution
from lightworks.emulator.utils.loss import equivalent_unitary, reduce_loss_modes
from lightworks.sdk.circuit.photonic_compiler import CompiledPhotonicCircuit
from lightworks.sdk.utils.heralding import add_heralds_to_state

BACKENDS = {"permanent": PermanentBackend, "slos": SLOSBackend}

CASES = [
    (3, [1, 1, 0]),
    (4, [2, 1, 0, 0]),
    (4, [1, 1, 1, 0]),
    (5, [1, 0, 1, 0, 1]),
    (5, [0, 3, 0, 0, 0]),
]


def lossy_circuit(n_modes, seed=1, n_layers=3):
    """
    Creates a circuit with a different loss on every component, which has
    more loss elements than modes.
    """
    rng = np.random.default_rng(seed)
    circuit = PhotonicCircuit(n_modes)
    for layer in range(n_layers):
        for mode in range(layer % 2, n_modes - 1, 2):
            circuit.ps(
                mode, rng.uniform(0, 2 * np.pi), loss=rng.uniform(0, 0.6)
            )
            circuit.bs(
                mode,
                reflectivity=rng.uniform(0.2, 0.8),
                loss=rng.uniform(0, 0.6),
            )
    return circuit


def known_circuit():
    """
    Creates a two mode circuit with unequal losses before and after a 50:50
    beam splitter, for which the output probabilities can be found by hand.
    """
    circuit = PhotonicCircuit(2)
    circuit.loss(0, 0.5)
    circuit.bs(0)
    circuit.loss(0, 0.5)
    circuit.loss(1, 0.2)
    return circuit


KNOWN_PROBABILITIES = {
    State([2, 0]): 0.0625,
    State([1, 1]): 0.0,
    State([1, 0]): 0.25,
    State([0, 2]): 0.16,
    State([0, 1]): 0.28,
    State([0, 0]): 0.2475,
}


def unreduced_distribution(backend, circuit, state, source=None):
    """
    Finds the output distribution from the compiled unitary of a circuit,
    which has a loss mode for every loss element.
    """
    compiled = circuit._build()
    full_state = State(add_heralds_to_state(state, compiled.heralds.input))
    source = Source() if source is None else source
    inputs = source._build_statistics(full_state)
    return pdist_calc(compiled, inputs, backend._probability_arrays).to_dict()


def assert_equivalent(distribution, reference, same_order):
    """
    Checks two distributions have the same probability for every state, and
    optionally that the states are in the same order.
    """
    for state in set(distribution) | set(reference):
        assert distribution.get(state, 0.0) == pytest.approx(
            reference.get(state, 0.0), abs=1e-12
        )
    if same_order:
        assert [s for s, p in distribution.items() if p > 1e-12] == [
            s for s, p in reference.items() if p > 1e-12
        ]


@pytest.fixture
def no_threshold():
    """
    Removes the probability threshold of the sampler, which is otherwise
    applied to each state of the loss modes.
    """
    original = settings.sampler_probability_threshold
    settings.sampler_probability_threshold = 0
    yield
    settings.sampler_probability_threshold = original


class TestEquivalentUnitary:
    """
    Unit tests for creation of a unitary matrix from a lossy transfer matrix.
    """

    @pytest.mark.parametrize(
        "transfer",
        [
            random_unitary(7, seed=1)[:4, :4],
            random_unitary(4, seed=2),
            np.zeros((3, 3), dtype=complex),
            np.diag([1, 0.5**0.5, 0.1]).astype(complex),
            lossy_circuit(4).U,
        ],
        ids=["block", "lossless", "full_loss", "diagonal", "circuit"],
    )
    def test_unitary(self, transfer):
        """
        Checks the matrix created is unitary, with a loss mode for each mode
        of the transfer matrix.
        """
        n_modes = transfer.shape[0]
        unitary = equivalent_unitary(transfer)
        assert unitary.shape == (2 * n_modes, 2 * n_modes)
        assert unitary @ unitary.conj().T == pytest.approx(
            np.identity(2 * n_modes), abs=1e-12
        )

    def test_transfer_matrix_kept(self):
        """
        Checks the transfer matrix is not altered within the unitary created.
        """
        transfer = lossy_circuit(4).U
        unitary = equivalent_unitary(transfer)
        assert (unitary[:4, :4] == transfer).all()


class TestReduceLossModes:
    """
    Unit tests for reducing the number of loss modes of a compiled circuit.
    """

    @pytest.mark.parametrize("n_loss", [0, 2, 3])
    def test_circuit_unchanged(self, n_loss):
        """
        Checks a circuit is returned as provided when it does not have more
        loss modes than modes.
        """
        circuit = PhotonicCircuit(3)
        circuit.bs(0)
        for mode in range(n_loss):
            circuit.loss(mode, 0.3)
        compiled = circuit._build()
        assert reduce_loss_modes(compiled) is compiled

    def test_loss_modes_reduced(self):
        """
        Checks a circuit with more loss modes than modes is replaced by one
        with a loss mode per mode.
        """
        compiled = lossy_circuit(4)._build()
        reduced = reduce_loss_modes(compiled)
        assert compiled.loss_modes == 15
        assert reduced.n_modes == 4
        assert reduced.loss_modes == 4
        assert reduced.U_full.shape == (8, 8)

    def test_transfer_matrix_kept(self):
        """
        Checks the transformation across the circuit modes is the same in the
        reduced circuit, and that the full matrix remains unitary.
        """
        compiled = lossy_circuit(4)._build()
        reduced = reduce_loss_modes(compiled)
        assert (reduced.U_full[:4, :4] == compiled.U_full[:4, :4]).all()
        assert reduced.U_full @ reduced.U_full.conj().T == pytest.approx(
            np.identity(8), abs=1e-12
        )

    def test_heralds_kept(self):
        """
        Checks the heralds of a circuit are included in the reduced circuit.
        """
        circuit = lossy_circuit(4)
        circuit.herald((0, 2), (1, 0))
        compiled = circuit._build()
        reduced = reduce_loss_modes(compiled)
        assert reduced.heralds == compiled.heralds
        assert reduced.input_modes == 3

    def test_original_not_modified(self):
        """
        Checks the provided circuit is not altered when it is reduced.
        """
        compiled = lossy_circuit(4)._build()
        unitary = compiled.U_full.copy()
        reduce_loss_modes(compiled)
        assert compiled.loss_modes == 15
        assert (compiled.U_full == unitary).all()


@pytest.mark.parametrize("backend", list(BACKENDS), ids=list(BACKENDS))
class TestSamplerLossReduction:
    """
    Checks the Sampler finds the same probabilities when the number of loss
    modes of a circuit is reduced. The states of a distribution are also
    required to be in the same order for the SLOS backend. This is not the
    case for the permanent backend, where the order depends on which loss
    modes each state is first found with.
    """

    def test_backend_uses_reduced_circuit(self, backend):
        """
        Checks the distribution is found from a circuit with a loss mode per
        circuit mode, rather than one for each loss element.
        """
        used = []

        class RecordingBackend(BACKENDS[backend]):
            def _probability_arrays(
                self, circuit: CompiledPhotonicCircuit, input_state: State
            ) -> ArrayDistribution:
                used.append((circuit.n_modes, circuit.loss_modes))
                return super()._probability_arrays(circuit, input_state)

        sampler = Sampler(lossy_circuit(4), State([1, 1, 0, 0]), 10)
        RecordingBackend().run(sampler)
        assert used == [(4, 4)]

    def test_known_distribution(self, backend):
        """
        Checks the distribution found for a circuit with unequal losses
        before and after a beam splitter against values found by hand.
        """
        sampler = Sampler(known_circuit(), State([1, 1]), 10)
        Backend(backend).run(sampler)
        distribution = sampler.probability_distribution
        for state, p in KNOWN_PROBABILITIES.items():
            assert distribution.get(state, 0.0) == pytest.approx(p, abs=1e-12)

    @pytest.mark.usefixtures("no_threshold")
    @pytest.mark.parametrize(("n_modes", "state"), CASES)
    def test_matches_unreduced(self, backend, n_modes, state):
        """
        Checks the distribution is the same as that found using a loss mode
        for every loss element, for circuits with a different loss on each
        component.
        """
        circuit = lossy_circuit(n_modes, seed=n_modes)
        sampler = Sampler(circuit, State(state), 10)
        Backend(backend).run(sampler)
        assert_equivalent(
            sampler.probability_distribution,
            unreduced_distribution(BACKENDS[backend](), circuit, State(state)),
            same_order=backend == "slos",
        )

    @pytest.mark.usefixtures("no_threshold")
    def test_matches_unreduced_heralded(self, backend):
        """
        Checks the distribution is the same as that found using a loss mode
        for every loss element when a circuit has heralded modes.
        """
        circuit = lossy_circuit(5)
        circuit.herald((1, 3), (1, 0))
        sampler = Sampler(circuit, State([1, 0, 1, 0]), 10)
        Backend(backend).run(sampler)
        assert_equivalent(
            sampler.probability_distribution,
            unreduced_distribution(
                BACKENDS[backend](), circuit, State([1, 0, 1, 0])
            ),
            same_order=backend == "slos",
        )

    @pytest.mark.usefixtures("no_threshold")
    def test_matches_unreduced_imperfect_source(self, backend):
        """
        Checks the distribution is the same as that found using a loss mode
        for every loss element when the source is imperfect.
        """
        circuit = lossy_circuit(4)
        source = Source(purity=0.95, brightness=0.9, indistinguishability=0.85)
        sampler = Sampler(circuit, State([1, 1, 1, 0]), 10, source=source)
        Backend(backend).run(sampler)
        assert_equivalent(
            sampler.probability_distribution,
            unreduced_distribution(
                BACKENDS[backend](), circuit, State([1, 1, 1, 0]), source
            ),
            same_order=backend == "slos",
        )

    @pytest.mark.usefixtures("no_threshold")
    def test_matches_unreduced_interferometer(self, backend):
        """
        Checks the distribution is the same as that found using a loss mode
        for every loss element, for a circuit mapped onto an interferometer
        with a different loss on each element.
        """
        error_model = interferometers.ErrorModel()
        error_model.loss = interferometers.dists.Gaussian(
            0.1, 0.1, min_value=0, max_value=0.2
        )
        circuit = interferometers.Reck(error_model).map(
            Unitary(random_unitary(5, seed=3)), seed=4
        )
        assert circuit._build().loss_modes == 20
        sampler = Sampler(circuit, State([1, 1, 1, 0, 0]), 10)
        Backend(backend).run(sampler)
        assert_equivalent(
            sampler.probability_distribution,
            unreduced_distribution(
                BACKENDS[backend](), circuit, State([1, 1, 1, 0, 0])
            ),
            same_order=backend == "slos",
        )

    @pytest.mark.usefixtures("no_threshold")
    def test_loss_position_kept(self, backend):
        """
        Checks the distribution depends on where losses act within a circuit,
        so differs from that of a circuit with these moved to the output.
        """
        circuit = PhotonicCircuit(3)
        moved = PhotonicCircuit(3)
        for mode, loss in [(0, 0.3), (1, 0.5), (0, 0.1), (1, 0.7)]:
            circuit.bs(mode, loss=loss)
            moved.bs(mode)
        for mode, loss in [(0, 0.37), (1, 0.9055), (2, 0.85)]:
            moved.loss(mode, loss)
        distributions = []
        for circ in (circuit, moved):
            sampler = Sampler(circ, State([1, 1, 1]), 10)
            Backend(backend).run(sampler)
            distributions.append(sampler.probability_distribution)
        assert_equivalent(
            distributions[0],
            unreduced_distribution(
                BACKENDS[backend](), circuit, State([1, 1, 1])
            ),
            same_order=backend == "slos",
        )
        difference = max(
            abs(p - distributions[1].get(state, 0.0))
            for state, p in distributions[0].items()
        )
        assert difference > 0.01


class TestSeededLossReduction:
    """
    Checks the samples produced by the SLOS backend with a random seed are not
    altered when the number of loss modes of a circuit is reduced.
    """

    @pytest.mark.parametrize("sampling_mode", ["input", "output"])
    def test_seeded_samples_kept(self, sampling_mode, monkeypatch):
        """
        Checks the samples produced with a random seed are identical to those
        found when the loss modes of a circuit are not reduced.
        """
        results = []
        for reduce in (True, False):
            if not reduce:
                monkeypatch.setattr(
                    "lightworks.emulator.simulation.sampler.reduce_loss_modes",
                    lambda circuit: circuit,
                )
            sampler = Sampler(
                lossy_circuit(5),
                State([1, 1, 1, 0, 0]),
                20000,
                detector=Detector(photon_counting=False),
                random_seed=7,
                sampling_mode=sampling_mode,
            )
            results.append(Backend("slos").run(sampler))
        assert list(results[0].items()) == list(results[1].items())


class TestAnalyzerLossReduction:
    """
    Checks the Analyzer produces the same results when the number of loss
    modes of a circuit is reduced.
    """

    def test_backend_uses_reduced_unitary(self):
        """
        Checks probabilities are found from a unitary with a loss mode per
        circuit mode, rather than one for each loss element.
        """
        used = set()

        class RecordingBackend(PermanentBackend):
            def probabilities(self, unitary, input_state, output_states):
                used.add(unitary.shape)
                return super().probabilities(
                    unitary, input_state, output_states
                )

        analyzer = Analyzer(lossy_circuit(4), State([1, 1, 0, 0]))
        RecordingBackend().run(analyzer)
        assert used == {(8, 8)}

    def test_known_probabilities(self):
        """
        Checks the probabilities found for a circuit with unequal losses
        before and after a beam splitter against values found by hand.
        """
        results = Backend("permanent").run(
            Analyzer(known_circuit(), State([1, 1]))
        )
        for state, p in KNOWN_PROBABILITIES.items():
            assert results[State([1, 1]), state] == pytest.approx(p, abs=1e-12)

    @pytest.mark.usefixtures("no_threshold")
    @pytest.mark.parametrize(("n_modes", "state"), CASES)
    def test_matches_unreduced(self, n_modes, state):
        """
        Checks the probability of each output is the same as that found using
        a loss mode for every loss element, for circuits with a different
        loss on each component.
        """
        circuit = lossy_circuit(n_modes, seed=n_modes)
        results = Backend("permanent").run(Analyzer(circuit, State(state)))
        reference = unreduced_distribution(
            PermanentBackend(), circuit, State(state)
        )
        assert len(results.outputs) >= len(reference)
        for output in results.outputs:
            assert results[State(state), output] == pytest.approx(
                reference.get(output, 0.0), abs=1e-12
            )

    @pytest.mark.usefixtures("no_threshold")
    def test_matches_unreduced_heralded(self):
        """
        Checks the probability of each output is the same as that found using
        a loss mode for every loss element, when a circuit has heralded modes
        and post-selection is applied.
        """
        circuit = lossy_circuit(5)
        circuit.herald((1, 3), (1, 0))
        post_selection = PostSelection()
        post_selection.add((0, 1), 1)
        results = Backend("permanent").run(
            Analyzer(
                circuit, State([1, 0, 1, 0]), post_selection=post_selection
            )
        )
        reference = unreduced_distribution(
            PermanentBackend(), circuit, State([1, 0, 1, 0])
        )
        heralds = circuit._build().heralds.output
        assert all(o[0] + o[1] == 1 for o in results.outputs)
        for output in results.outputs:
            full_output = State(add_heralds_to_state(output, heralds))
            assert results[State([1, 0, 1, 0]), output] == pytest.approx(
                reference.get(full_output, 0.0), abs=1e-12
            )
