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
Benchmarks for the core state object and state generation.

States are stored in dictionaries keyed on the state itself when building and
sampling from probability distributions, so their hashing and comparison cost
is paid repeatedly during every simulation.
"""

import pytest

from lightworks import State
from lightworks.emulator.state import AnnotatedState
from lightworks.emulator.utils.state import fock_basis

N_STATES = 200


@pytest.fixture(autouse=True)
def benchmark_group(benchmark) -> None:
    """Assigns all benchmarks in this module to a common group."""
    benchmark.group = "state"


def states() -> list[State]:
    """Creates a set of states for use in the state benchmarks."""
    return [
        State([i % 3, (i + 1) % 3, 0, 0, i % 2, 0, 1, 0])
        for i in range(N_STATES)
    ]


def test_state_creation(benchmark) -> None:
    """Time creation of a State object from a list of photon numbers."""
    benchmark(State, [1, 0, 2, 0, 1, 0, 0, 1])


def test_state_hash_lookup(benchmark) -> None:
    """
    Time storing and looking up states in a dictionary.

    This mirrors the operations performed when combining the results of
    individual permanents into a probability distribution.
    """
    state_list = states()

    def count() -> dict[State, int]:
        counts: dict[State, int] = {}
        for state in state_list:
            counts[state] = counts.get(state, 0) + 1
        for state in state_list:
            _ = state in counts
        return counts

    benchmark(count)


def test_state_properties(benchmark) -> None:
    """Time access of the photon and mode numbers of a state."""
    state = State([1, 0, 2, 0, 1, 0, 0, 1])

    def access() -> int:
        return state.n_photons + state.n_modes + len(state)

    benchmark(access)


def test_state_merge(benchmark) -> None:
    """Time merging of two states, which sums the photons in each mode."""
    state_1 = State([1, 0, 2, 0, 1, 0, 0, 1])
    state_2 = State([0, 1, 0, 1, 0, 1, 1, 0])
    benchmark(state_1.merge, state_2)


def test_annotated_state_hash(benchmark) -> None:
    """Time hashing of an AnnotatedState, which includes photon labels."""
    annotated_states = [
        AnnotatedState([[i % 2], [0], [], [(i + 1) % 3], [1]])
        for i in range(N_STATES)
    ]
    benchmark(lambda: dict.fromkeys(annotated_states, 1))


@pytest.mark.parametrize(
    ("n_modes", "n_photons"), [(8, 4), (12, 6)], ids=["8m-4p", "12m-6p"]
)
def test_fock_basis(benchmark, n_modes, n_photons) -> None:
    """
    Time generation of the Fock basis for a given number of modes and photons.

    This is called when determining all possible output states of a circuit,
    and also for each input when loss modes are included.
    """
    benchmark(fock_basis, n_modes, n_photons)
