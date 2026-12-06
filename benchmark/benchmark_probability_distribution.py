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
Benchmarks for output probability distribution calculations.

This is typically the dominant cost of a sampling run, as an amplitude must be
found for every output state compatible with the input. The time is strongly
dependent on the total state space, which grows with both the mode and photon
numbers, and with any loss modes included in a circuit.
"""

import pytest

from lightworks import State, random_unitary
from lightworks.emulator.backends import PermanentBackend, SLOSBackend
from lightworks.emulator.utils.slos import output_amplitudes
from lightworks.sdk.circuit.photonic_compiler import CompiledPhotonicCircuit
from lightworks.sdk.circuit.photonic_components import Loss, UnitaryMatrix


@pytest.fixture(autouse=True)
def benchmark_group(benchmark) -> None:
    """Assigns all benchmarks in this module to a common group."""
    benchmark.group = "probability distribution"


def compiled_circuit(
    n_modes: int, loss_modes: int = 0
) -> CompiledPhotonicCircuit:
    """
    Creates a compiled circuit from a random unitary, optionally with loss.

    Args:

        n_modes (int) : The number of modes in the circuit.

        loss_modes (int, optional) : The number of loss modes to add.

    Returns:

        CompiledPhotonicCircuit : The created circuit.

    """
    circuit = CompiledPhotonicCircuit(n_modes)
    circuit.add(UnitaryMatrix(0, random_unitary(n_modes, seed=1), "U"))
    for mode in range(loss_modes):
        circuit.add(Loss(mode, 0.1))
    return circuit


@pytest.mark.parametrize(
    ("n_modes", "n_photons"),
    [(8, 4), (10, 4)],
    ids=["8m-4p", "10m-4p"],
)
def test_permanent_distribution(benchmark, n_modes, n_photons) -> None:
    """Time calculation of a probability distribution with the permanent."""
    backend = PermanentBackend()
    circuit = compiled_circuit(n_modes)
    state = State([1] * n_photons + [0] * (n_modes - n_photons))
    benchmark(lambda: backend.full_probability_distribution(circuit, state))


def test_permanent_distribution_loss(benchmark) -> None:
    """
    Time the permanent backend when loss modes are included.

    Loss adds an additional mode to the unitary for each component which has
    loss, greatly increasing the number of states which must be considered.
    """
    backend = PermanentBackend()
    circuit = compiled_circuit(8, loss_modes=2)
    state = State([1, 1, 1, 1, 0, 0, 0, 0])
    benchmark(lambda: backend.full_probability_distribution(circuit, state))


@pytest.mark.parametrize(
    ("n_modes", "n_photons"),
    [(8, 4), (10, 6)],
    ids=["8m-4p", "10m-6p"],
)
def test_slos_distribution(benchmark, n_modes, n_photons) -> None:
    """
    Time calculation of a probability distribution with the SLOS method.

    The SLOS backend is intended for larger systems than the permanent
    backend, so is also measured with a higher photon number.
    """
    backend = SLOSBackend()
    circuit = compiled_circuit(n_modes)
    state = State([1] * n_photons + [0] * (n_modes - n_photons))
    benchmark(lambda: backend.full_probability_distribution(circuit, state))


def test_slos_distribution_loss(benchmark) -> None:
    """
    Time the SLOS backend when loss modes are included, which requires the
    probabilities of outputs to be combined across the loss modes.
    """
    backend = SLOSBackend()
    circuit = compiled_circuit(8, loss_modes=2)
    state = State([1, 1, 1, 1, 0, 0, 0, 0])
    benchmark(lambda: backend.full_probability_distribution(circuit, state))


def test_slos_amplitudes(benchmark) -> None:
    """
    Time the calculation of all output amplitudes with the SLOS method, without
    the creation of a probability distribution. For a large number of outputs
    the creation of the distribution can take longer than this calculation.
    """
    unitary = random_unitary(16, seed=1)
    state = [1] * 8 + [0] * 8
    benchmark(lambda: output_amplitudes(unitary, state))
