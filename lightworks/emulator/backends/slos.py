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

from math import factorial

import numpy as np
from numpy.typing import NDArray

from lightworks.__settings import settings
from lightworks.sdk.circuit.photonic_compiler import CompiledPhotonicCircuit
from lightworks.sdk.state import State

from .fock_backend import FockBackend


class SLOSBackend(FockBackend):
    """
    Contains calculate function for SLOS method.
    """

    @property
    def name(self) -> str:
        """Returns the name of the backend"""
        return "slos"

    @property
    def compatible_tasks(self) -> tuple[str, ...]:
        """Returns backends which are compatible with the backend."""
        return ("Sampler",)

    def full_probability_distribution(
        self, circuit: CompiledPhotonicCircuit, input_state: State
    ) -> dict[State, float]:
        """
        Finds the output probability distribution for the provided circuit and
        input state.

        Args:

            circuit (CompiledPhotonicCircuit) : The compiled version of the
                circuit which is being simulated. This is created by calling the
                _build method on the target circuit.

            input_state (State) : The input state to the system.

        Returns:

            dict : The calculated full probability distribution for the input.

        """
        # Return empty distribution when 0 photons in input
        if input_state.n_photons == 0:
            return {State([0] * circuit.n_modes): 1.0}

        # Add extra states for loss modes here when included
        if circuit.loss_modes > 0:
            input_state += State([0] * circuit.loss_modes)
        outputs, amplitudes = output_amplitudes(circuit.U_full, input_state.s)
        probs = np.abs(amplitudes) ** 2
        # Remove outputs below the threshold, and the loss modes from the rest
        keep = probs > settings.sampler_probability_threshold
        states = outputs[keep, : circuit.n_modes].tolist()
        probs = probs[keep]
        if not circuit.loss_modes:
            return {State(s): p for s, p in zip(states, probs, strict=True)}
        # Combine results to remove lossy modes
        pdist: dict[tuple[int, ...], float] = {}
        for s, p in zip(map(tuple, states), probs, strict=True):
            if s in pdist:
                pdist[s] += p
            else:
                pdist[s] = p
        return {State(list(s)): p for s, p in pdist.items()}

    def calculate(
        self, unitary: NDArray[np.complex128], input_state: State
    ) -> dict[tuple[int, ...], complex]:
        """
        Performs calculation of full probability distribution given a unitary
        matrix and input state.
        """
        outputs, amplitudes = output_amplitudes(unitary, input_state.s)
        return dict(zip(map(tuple, outputs.tolist()), amplitudes, strict=True))


def output_amplitudes(
    unitary: NDArray[np.complex128], input_state: list[int]
) -> tuple[NDArray[np.intp], NDArray[np.complex128]]:
    """
    Calculates the amplitudes of all possible outputs for an input state on the
    provided unitary with the SLOS method. The photons from the input are added
    one at a time, with all states of k photons found from those of k - 1.

    Args:

        unitary (np.ndarray) : The unitary matrix of the system.

        input_state (list) : The number of photons input into each mode.

    Returns:

        tuple : An array of the output states, containing the photon number in
            each mode for one state per row, and an array with the amplitude of
            each of these states.

    """
    photons = [m for m, n in enumerate(input_state) for _ in range(n)]
    n_modes = unitary.shape[0]
    modes = np.arange(n_modes)
    # Start from the vacuum state, including normalisation of the input
    amplitudes = np.array(
        [1 / np.sqrt(vector_factorial(input_state))], dtype=complex
    )
    # States are stored as the mode of each of their photons in ascending order
    # and are kept sorted by these modes. Alongside this, each photon has the
    # number of photons in its mode (which is 0 for all but the first photon of
    # a mode) and the position of the state which is found when it is removed.
    # All of these arrays have a row per photon and a column per state.
    states = np.zeros((0, 1), dtype=np.intp)
    counts = np.zeros((0, 1))
    sources = np.zeros((0, 1), dtype=np.intp)
    # As states are sorted, all of those in which every photon is in mode m or
    # above are found from position starts[m] onwards.
    starts = prev_starts = np.zeros(n_modes, dtype=np.intp)

    for k, i in enumerate(photons, start=1):
        # Each new state is an existing state (its parent) with a photon added
        # to a mode which is not above any of those already occupied. The new
        # states are created in blocks by the mode of the added photon.
        block_sizes = states.shape[1] - starts
        new_starts = np.cumsum(block_sizes) - block_sizes
        n_states = int(block_sizes.sum())
        added = np.repeat(modes, block_sizes)
        parents = np.arange(n_states) - np.repeat(
            new_starts - starts, block_sizes
        )
        new_states = np.empty((k, n_states), dtype=np.intp)
        new_states[0] = added
        new_states[1:] = states[:, parents]
        # Removing the added photon returns the parent. Removing any other
        # photon is the same as removing it from the parent and then adding the
        # new photon, where this differs in position from the state found for
        # the parent by a fixed amount for each block.
        new_sources = np.empty((k, n_states), dtype=np.intp)
        new_sources[0] = parents
        new_sources[1:] = sources[:, parents] + np.repeat(
            starts - prev_starts, block_sizes
        )
        # When a photon is added to an occupied mode, it becomes the first
        # photon of this mode and so takes on the count.
        new_counts = np.empty((k, n_states))
        new_counts[0] = 1
        new_counts[1:] = counts[:, parents]
        if k > 1:
            occupied = new_states[1] == added
            new_counts[0, occupied] += new_counts[1, occupied]
            new_counts[1, occupied] = 0
        # Apply creation operators for the input photon, the amplitude of a
        # state is the sum over each mode j it has photons in of
        # sqrt(n_j) * U[j, i] * amplitude of state with a photon removed from j
        weights = np.sqrt(new_counts)
        column = unitary[:, i]
        new_amplitudes = np.zeros(n_states, dtype=complex)
        for weight, source, mode in zip(
            weights, new_sources, new_states, strict=True
        ):
            new_amplitudes += weight * amplitudes[source] * column[mode]

        prev_starts, starts = starts, new_starts
        states, counts, sources = new_states, new_counts, new_sources
        amplitudes = new_amplitudes

    # Convert from the mode of each photon into the photon number of each mode
    n_states = states.shape[1]
    index = states + n_modes * np.arange(n_states)
    outputs = np.bincount(index.ravel(), minlength=n_states * n_modes)
    return outputs.reshape(n_states, n_modes), amplitudes


def vector_factorial(vector: list[int]) -> int:
    """Calculates the product of factorials of the elements of the vector v"""
    return int(np.prod([factorial(i) for i in vector]))
