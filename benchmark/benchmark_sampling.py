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
Benchmarks for sampling output states from a circuit.

These record the time taken to produce a set of samples, which includes
applying the detector response and any heralding or post-selection criteria to
each measured state. The probability distribution itself is excluded by
warming up the backend cache, unless the benchmark states otherwise.
"""

import pytest

from lightworks import (
    PhotonicCircuit,
    Sampler,
    State,
    Unitary,
    interferometers,
    random_unitary,
)
from lightworks.emulator import Backend, Detector, Source

INPUT_STATE = State([1, 1, 0, 0, 0, 0])
N_SAMPLES = 10000


@pytest.fixture(autouse=True)
def benchmark_group(benchmark) -> None:
    """Assigns all benchmarks in this module to a common group."""
    benchmark.group = "sampling"


DETECTORS = {
    "ideal": None,
    "lossy": Detector(efficiency=0.6),
    "dark_counts": Detector(p_dark=1e-3),
    "lossy_dark_counts": Detector(efficiency=0.6, p_dark=1e-3),
    "threshold": Detector(photon_counting=False),
}


def sampling_circuit() -> PhotonicCircuit:
    """Creates the circuit used for the sampling benchmarks."""
    return Unitary(random_unitary(6, seed=1))


@pytest.mark.parametrize("detector", list(DETECTORS), ids=list(DETECTORS))
def test_sample_input_mode(benchmark, detector) -> None:
    """
    Time sampling in input mode, in which N cycles of the system are run.

    Each of the N samples has the detector response applied, so the time here
    scales with the number of samples rather than the number of outputs.
    """
    backend = Backend("permanent")
    sampler = Sampler(
        sampling_circuit(),
        INPUT_STATE,
        N_SAMPLES,
        detector=DETECTORS[detector],
        sampling_mode="input",
        random_seed=1,
    )
    benchmark(backend.run, sampler)


def test_sample_output_mode(benchmark) -> None:
    """
    Time sampling in output mode, in which N valid samples are returned.

    Here only states which meet the assigned criteria are sampled, so the
    per-sample work is a single random draw from the distribution.
    """
    backend = Backend("permanent")
    sampler = Sampler(sampling_circuit(), INPUT_STATE, N_SAMPLES, random_seed=1)
    benchmark(backend.run, sampler)


def test_sample_post_selection(benchmark) -> None:
    """
    Time sampling with post-selection applied to each output state.

    Post-selection is applied to every measured state in input mode, so this
    measures the additional per-sample cost it introduces.
    """
    backend = Backend("permanent")
    sampler = Sampler(
        sampling_circuit(),
        INPUT_STATE,
        N_SAMPLES,
        post_selection=lambda s: s[0] == 1,
        sampling_mode="input",
        random_seed=1,
    )
    benchmark(backend.run, sampler)


def test_sample_grouped_circuit(benchmark) -> None:
    """
    Time sampling from a circuit which contains grouped sub-circuits.

    Groups must be unpacked into their individual components when the circuit
    is compiled, so this measures the additional cost they introduce.
    """
    circuit = PhotonicCircuit(6)
    for _ in range(3):
        circuit.add(sampling_circuit(), group=True)
    backend = Backend("permanent")
    sampler = Sampler(
        circuit, INPUT_STATE, N_SAMPLES, sampling_mode="input", random_seed=1
    )
    benchmark(backend.run, sampler)


def test_sample_heralded(benchmark) -> None:
    """Time sampling from a circuit which uses heralded modes."""
    circuit = sampling_circuit()
    circuit.herald((2, 3), 1)
    backend = Backend("permanent")
    sampler = Sampler(
        circuit,
        State([1, 1, 0, 0, 0]),
        N_SAMPLES,
        sampling_mode="input",
        random_seed=1,
    )
    benchmark(backend.run, sampler)


def test_sample_imperfect_source(benchmark) -> None:
    """
    Time sampling with an imperfect photon source.

    An imperfect source requires the input to be broken down into all possible
    combinations of distinguishable, indistinguishable and multi-photon
    components, with their distributions combined to produce the output. A new
    backend is used for each round so that this is included in the timing
    rather than being served from the cached distribution.
    """
    source = Source(indistinguishability=0.9, purity=0.95)
    sampler = Sampler(
        Unitary(random_unitary(6, seed=1)),
        State([1, 1, 1, 0, 0, 0]),
        100,
        source=source,
    )
    benchmark(lambda: Backend("permanent").run(sampler))


def test_sample_large_distribution(benchmark) -> None:
    """
    Time sampling in output mode from a distribution with many output states,
    using the SLOS backend.

    A new backend is used for each round, so this includes calculating the
    distribution and applying the detector and heralding to every state of it.
    """
    circuit = Unitary(random_unitary(13, seed=1))
    circuit.herald(12, 0)
    sampler = Sampler(
        circuit,
        State([1] * 6 + [0] * 6),
        N_SAMPLES,
        detector=Detector(photon_counting=False),
        random_seed=1,
    )
    benchmark(lambda: Backend("slos").run(sampler))


def test_sample_lossy_brightness(benchmark) -> None:
    """
    Time sampling from a lossy circuit with an imperfect source brightness,
    using the SLOS backend.

    Each combination of input photons produces a separate distribution, which
    must be combined. A new backend is used for each round so that this is
    included in the timing.
    """
    circuit = Unitary(random_unitary(10, seed=1))
    for mode in range(10):
        circuit.loss(mode, 0.1)
    sampler = Sampler(
        circuit,
        State([1] * 5 + [0] * 5),
        N_SAMPLES,
        source=Source(brightness=0.9),
        random_seed=1,
    )
    benchmark(lambda: Backend("slos").run(sampler))


def test_sample_lossy_permanent(benchmark) -> None:
    """
    Time sampling from a lossy circuit using the permanent backend.

    The permanent backend finds the probability of every output across both
    the circuit and loss modes, combining those which are equivalent across
    the circuit modes. A new backend is used for each round so that this is
    included in the timing.
    """
    circuit = Unitary(random_unitary(8, seed=1))
    for mode in range(8):
        circuit.loss(mode, 0.1)
    sampler = Sampler(
        circuit, State([1] * 4 + [0] * 4), N_SAMPLES, random_seed=1
    )
    benchmark(lambda: Backend("permanent").run(sampler))


@pytest.mark.parametrize("backend", ["permanent", "slos"])
def test_sample_lossy_interferometer(benchmark, backend) -> None:
    """
    Time sampling from a circuit mapped onto an interferometer in which every
    element has a different loss.

    The circuit contains many more loss elements than modes, here 56 across 8
    modes, each of which is compiled into its own loss mode. A new backend is
    used for each round so that calculating the distribution is included in
    the timing.
    """
    error_model = interferometers.ErrorModel()
    error_model.loss = interferometers.dists.Gaussian(
        0.1, 0.1, min_value=0, max_value=0.2
    )
    circuit = interferometers.Reck(error_model).map(
        Unitary(random_unitary(8, seed=1)), seed=1
    )
    sampler = Sampler(
        circuit, State([1, 0, 1, 0, 1, 0, 0, 0]), N_SAMPLES, random_seed=1
    )
    benchmark(lambda: Backend(backend).run(sampler))
