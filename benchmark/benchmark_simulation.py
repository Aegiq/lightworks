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
Benchmarks for the Analyzer and Simulator tasks.

Both of these find a value for each pairing of the provided inputs with all
possible outputs, so the time is set by the number of permanents which must be
calculated. With a lossy circuit, the Analyzer also needs to include every way
in which photons can be distributed across the loss modes.
"""

import pytest

from lightworks import (
    Analyzer,
    PhotonicCircuit,
    Simulator,
    State,
    Unitary,
    qubit,
    random_unitary,
)
from lightworks.emulator import Backend


@pytest.fixture(autouse=True)
def benchmark_group(benchmark) -> None:
    """Assigns all benchmarks in this module to a common group."""
    benchmark.group = "simulation"


def input_states(n_modes: int, n_photons: int) -> list[State]:
    """
    Creates a pair of input states for the provided system size.

    Args:

        n_modes (int) : The number of modes in each state.

        n_photons (int) : The number of photons in each state.

    Returns:

        list : The created input states.

    """
    first = [1] * n_photons + [0] * (n_modes - n_photons)
    return [State(first), State(first[::-1])]


@pytest.mark.parametrize(
    ("n_modes", "n_photons"),
    [(6, 3), (8, 4)],
    ids=["6m-3p", "8m-4p"],
)
def test_analyzer(benchmark, n_modes, n_photons) -> None:
    """Time calculation of the probability of all outputs for two inputs."""
    backend = Backend("permanent")
    analyzer = Analyzer(
        Unitary(random_unitary(n_modes, seed=1)),
        input_states(n_modes, n_photons),
    )
    benchmark(backend.run, analyzer)


def test_analyzer_lossy(benchmark) -> None:
    """
    Time the Analyzer when the circuit contains a number of lossy components.

    Each lossy component adds a loss mode to the circuit, and the probability
    of an output is then the total across all possible states of these modes.
    """
    circuit = PhotonicCircuit(4)
    for _ in range(2):
        for mode in (0, 2, 1):
            circuit.bs(mode, loss=0.1)
    backend = Backend("permanent")
    analyzer = Analyzer(circuit, input_states(4, 2))
    benchmark(backend.run, analyzer)


def test_analyzer_heralded(benchmark) -> None:
    """
    Time the Analyzer with a heralded gate and post-selection on the outputs.

    This is the typical way in which the performance of a qubit gate is
    assessed, and only requires a small number of outputs to be calculated.
    """
    backend = Backend("permanent")
    analyzer = Analyzer(
        qubit.CNOT_Heralded(),
        [
            State([1, 0, 1, 0]),
            State([1, 0, 0, 1]),
            State([0, 1, 1, 0]),
            State([0, 1, 0, 1]),
        ],
        post_selection=lambda s: s[0] + s[1] == 1 and s[2] + s[3] == 1,
    )
    benchmark(backend.run, analyzer)


@pytest.mark.parametrize(
    ("n_modes", "n_photons"),
    [(6, 3), (8, 4)],
    ids=["6m-3p", "8m-4p"],
)
def test_simulator(benchmark, n_modes, n_photons) -> None:
    """Time calculation of the amplitude of all outputs for two inputs."""
    backend = Backend("permanent")
    simulator = Simulator(
        Unitary(random_unitary(n_modes, seed=1)),
        input_states(n_modes, n_photons),
    )
    benchmark(backend.run, simulator)
