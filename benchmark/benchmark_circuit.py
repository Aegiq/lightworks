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
Benchmarks for circuit creation and compilation.

Every simulation and job begins by compiling a circuit into its unitary
representation, and this is repeated whenever a circuit parameter is updated.
Compilation cost therefore contributes to the total time of all other
operations, and scales poorly with the number of modes and components.
"""

import itertools
from collections.abc import Callable

import numpy as np
import pytest

from lightworks import (
    Parameter,
    PhotonicCircuit,
    Unitary,
    interferometers,
    random_unitary,
)


@pytest.fixture(autouse=True)
def benchmark_group(benchmark) -> None:
    """Assigns all benchmarks in this module to a common group."""
    benchmark.group = "circuit compilation"


CircuitFactory = Callable[[int, int, int], PhotonicCircuit]


@pytest.fixture(scope="session")
def circuit_factory() -> CircuitFactory:
    """Returns a function which builds a circuit from discrete components."""

    def make(n_modes: int, n_layers: int, seed: int = 0) -> PhotonicCircuit:
        """
        Creates a circuit of alternating beam splitters and phase shifters.

        Args:

            n_modes (int) : The number of modes in the circuit.

            n_layers (int) : The number of pairs of beam splitter layers.

            seed (int, optional) : Seed used to generate component values.

        Returns:

            PhotonicCircuit : The created circuit.

        """
        circuit = PhotonicCircuit(n_modes)
        rng = np.random.default_rng(seed)
        for _ in range(n_layers):
            for m in range(0, n_modes - 1, 2):
                circuit.bs(m, reflectivity=float(rng.uniform(0.1, 0.9)))
            for m in range(n_modes):
                circuit.ps(m, phi=float(rng.uniform(0, 2 * np.pi)))
            for m in range(1, n_modes - 1, 2):
                circuit.bs(m, reflectivity=float(rng.uniform(0.1, 0.9)))
        return circuit

    return make


@pytest.mark.parametrize(
    ("n_modes", "n_layers"),
    [(12, 8), (40, 4), (80, 2)],
    ids=["12m", "40m", "80m"],
)
def test_construct_circuit(benchmark, n_modes, n_layers) -> None:
    """
    Time construction of a circuit spec from individual components.

    This is the cost of the user facing beam splitter and phase shifter calls,
    before any compilation takes place.
    """

    def construct() -> PhotonicCircuit:
        circuit = PhotonicCircuit(n_modes)
        for _ in range(n_layers):
            for m in range(0, n_modes - 1, 2):
                circuit.bs(m, reflectivity=0.4)
            for m in range(n_modes):
                circuit.ps(m, phi=0.2)
            for m in range(1, n_modes - 1, 2):
                circuit.bs(m, reflectivity=0.6)
        return circuit

    benchmark(construct)


@pytest.mark.parametrize(
    ("n_modes", "n_layers"),
    [(12, 8), (40, 4), (80, 2)],
    ids=["12m", "40m", "80m"],
)
def test_compile_components(
    benchmark, circuit_factory, n_modes, n_layers
) -> None:
    """Time compilation of a circuit built from discrete components."""
    circuit = circuit_factory(n_modes, n_layers)
    benchmark(lambda: circuit.U_full)


@pytest.mark.parametrize("n_modes", [20, 60], ids=["20m", "60m"])
def test_compile_unitary(benchmark, n_modes) -> None:
    """
    Time compilation of a circuit defined by a single unitary matrix.

    This includes validating the matrix and updating any internal
    representations of the circuit, which do not depend on the component
    count but on the number of modes.
    """
    circuit = Unitary(random_unitary(n_modes, seed=1))
    benchmark(lambda: circuit.U_full)


def test_compile_lossy_interferometer(benchmark) -> None:
    """
    Time compilation of a circuit mapped onto an interferometer in which every
    element has a loss.

    Each loss element is compiled into its own loss mode, so the unitary here
    is across 20 circuit modes and 380 loss modes.
    """
    error_model = interferometers.ErrorModel()
    error_model.loss = interferometers.dists.Gaussian(
        0.1, 0.1, min_value=0, max_value=0.2
    )
    circuit = interferometers.Reck(error_model).map(
        Unitary(random_unitary(20, seed=1)), seed=1
    )
    benchmark(lambda: circuit.U_full)


def test_compile_parameter_update(benchmark) -> None:
    """
    Time recompilation of a circuit after a parameter is updated.

    This is the cost incurred on every iteration of a parameter sweep or
    optimisation loop.
    """
    circuit = Unitary(random_unitary(20, seed=2))
    parameter = Parameter(0.1)
    circuit.ps(0, parameter)
    values = itertools.cycle([0.1, 0.2, 0.3, 0.4, 0.5])

    def update() -> None:
        parameter.set(next(values))
        _ = circuit.U_full

    benchmark(update)
