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


from math import factorial, prod

import numpy as np
from numpy.typing import NDArray
from thewalrus import perm

from lightworks.__settings import settings
from lightworks.emulator.utils.state import fock_basis
from lightworks.sdk.circuit.photonic_compiler import CompiledPhotonicCircuit
from lightworks.sdk.state import State

from .fock_backend import FockBackend

# Sets the approximate number of matrix elements which are processed at once
# when finding the probabilities of many output states.
BLOCK_SIZE = 2**15


class PermanentBackend(FockBackend):
    """
    Calculate the permanent for a give unitary matrix and input state. In this
    case, thewalrus module is used for all permanent calculations.
    """

    @property
    def name(self) -> str:
        """Returns the name of the backend"""
        return "permanent"

    @property
    def compatible_tasks(self) -> tuple[str, ...]:
        """Returns backends which are compatible with the backend."""
        return ("Sampler", "Analyzer", "Simulator")

    def state_generator(self, n_modes: int, n_photons: int) -> list[list[int]]:
        """
        Generates all possible photonic states for a given number of modes and
        photons.
        """
        return fock_basis(n_modes, n_photons)

    def probability_amplitude(
        self,
        unitary: NDArray[np.complex128],
        input_state: list[int],
        output_state: list[int],
    ) -> complex:
        """
        Find the probability amplitude between a given input and output state
        for the provided unitary. Note values should be provided as an
        array/list.

        Args:

            unitary (np.ndarray) : The target unitary matrix which represents
                the transformation implemented by a circuit.

            input_state (list) : The input state to the system.

            output_state (list) : The target output state.

        Returns:

            complex : The calculated probability amplitude.

        """
        factor_m = prod([factorial(i) for i in input_state])
        factor_n = prod([factorial(i) for i in output_state])
        # Calculate permanent for given input/output
        return perm(partition(unitary, input_state, output_state)) / (
            np.sqrt(factor_m * factor_n)
        )

    def probability(
        self,
        unitary: NDArray[np.complex128],
        input_state: list[int],
        output_state: list[int],
    ) -> float:
        """
        Calculates the probability of a given output state for a provided
        unitary and input state to the system. Note values should be provided
        as an array/list.

        Args:

            unitary (np.ndarray) : The target unitary matrix which represents
                the transformation implemented by a circuit.

            input_state (list) : The input state to the system.

            output_state (list) : The target output state.

        Returns:

            float : The calculated probability of transition between the input
                and output.

        """
        return (
            abs(self.probability_amplitude(unitary, input_state, output_state))
            ** 2
        )

    def probability_amplitudes(
        self,
        unitary: NDArray[np.complex128],
        input_state: list[int],
        output_states: list[list[int]],
    ) -> NDArray[np.complex128]:
        """
        Find the probability amplitude of each of a set of output states for
        the provided unitary and input state.

        Args:

            unitary (np.ndarray) : The target unitary matrix which represents
                the transformation implemented by a circuit.

            input_state (list) : The input state to the system.

            output_states (list) : The target output states, each of these
                should have the same number of photons as the input.

        Returns:

            np.ndarray : The calculated probability amplitude of each output.

        """
        return output_amplitudes(unitary, input_state, output_states)

    def probabilities(
        self,
        unitary: NDArray[np.complex128],
        input_state: list[int],
        output_states: list[list[int]],
    ) -> NDArray[np.float64]:
        """
        Calculates the probability of each of a set of output states for the
        provided unitary and input state.

        Args:

            unitary (np.ndarray) : The target unitary matrix which represents
                the transformation implemented by a circuit.

            input_state (list) : The input state to the system.

            output_states (list) : The target output states, each of these
                should have the same number of photons as the input.

        Returns:

            np.ndarray : The calculated probability of each output.

        """
        return output_probabilities(unitary, input_state, output_states)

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
        # For a given input work out all possible outputs and their probability
        out_states = fock_basis(len(input_state), input_state.n_photons)
        probs = output_probabilities(circuit.U_full, input_state.s, out_states)
        threshold = settings.sampler_probability_threshold
        n_modes = circuit.n_modes
        # Without loss each output is a unique measured state
        if not circuit.loss_modes:
            return {
                State(ostate): p
                for ostate, p in zip(out_states, probs, strict=True)
                if p > threshold
            }
        # Otherwise only care about non-loss modes, so combine any outputs
        # which are equivalent across these
        combined: dict[tuple[int, ...], float] = {}
        for ostate, p in zip(out_states, probs, strict=True):
            if p > threshold:
                meas_state = tuple(ostate[:n_modes])
                if meas_state in combined:
                    combined[meas_state] += p
                else:
                    combined[meas_state] = p
        # Skip any zero photon states
        combined.pop((0,) * n_modes, None)
        pdist = {State(list(s)): p for s, p in combined.items()}
        # Work out zero photon component before saving to unique results
        total_prob = sum(pdist.values())
        if total_prob < 1:
            pdist[State([0] * n_modes)] = 1 - total_prob

        return pdist


def output_probabilities(
    unitary: NDArray[np.complex128],
    in_state: list[int],
    out_states: list[list[int]],
) -> NDArray[np.float64]:
    """
    Calculates the probability of each of a set of output states for the
    provided unitary and input state.

    Args:

        unitary (np.ndarray) : The target unitary matrix which represents
            the transformation implemented by a circuit.

        in_state (list) : The input state to the system.

        out_states (list) : The output states to find the probability of, each
            of these should have the same number of photons as the input.

    Returns:

        np.ndarray : The calculated probability of each output state.

    """
    return np.abs(output_amplitudes(unitary, in_state, out_states)) ** 2


def output_amplitudes(
    unitary: NDArray[np.complex128],
    in_state: list[int],
    out_states: list[list[int]],
) -> NDArray[np.complex128]:
    """
    Calculates the probability amplitude of each of a set of output states for
    the provided unitary and input state. The permanents required are found for
    many outputs at once, which is significantly faster than calculating the
    amplitude of each output individually.

    Args:

        unitary (np.ndarray) : The target unitary matrix which represents
            the transformation implemented by a circuit.

        in_state (list) : The input state to the system.

        out_states (list) : The output states to find the amplitude of, each
            of these should have the same number of photons as the input.

    Returns:

        np.ndarray : The calculated probability amplitude of each output state.

    """
    n_modes = len(in_state)
    n_photons = sum(in_state)
    # Without photons only the vacuum state is possible
    if not n_photons:
        return np.ones(len(out_states), dtype=complex)
    # The columns of the unitary selected by the input are common to all outputs
    columns = unitary[
        :, [i for i in range(n_modes) for _ in range(in_state[i])]
    ]
    in_factor = prod([factorial(i) for i in in_state])
    factorials = np.array(
        [factorial(i) for i in range(n_photons + 1)], dtype=float
    )
    modes = np.arange(n_modes)
    amplitudes = np.empty(len(out_states), dtype=complex)
    # Outputs are processed in blocks to limit the size of the arrays created
    block = max(BLOCK_SIZE // n_photons**2, 1)
    for start in range(0, len(out_states), block):
        outs = np.array(out_states[start : start + block])
        # Find the mode, and so row of the unitary, for each photon in an output
        rows = np.repeat(np.tile(modes, len(outs)), outs.ravel()).reshape(
            len(outs), n_photons
        )
        out_factor = factorials[outs].prod(axis=1)
        amplitudes[start : start + block] = permanents(
            columns[rows.T]
        ) / np.sqrt(in_factor * out_factor)
    return amplitudes


def permanents(matrices: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """
    Calculates the permanent of a set of matrices using the BBFG formula in
    Gray code ordering, which only requires a single row to be updated on each
    step. This is the same method used by thewalrus, but is applied to all
    matrices at once.

    Args:

        matrices (np.ndarray) : The matrices to find the permanent of. This
            should have shape (n, N, n) for N matrices of dimension n, such
            that matrices[i] contains row i from each of the matrices.

    Returns:

        np.ndarray : The permanent of each of the N matrices.

    """
    n = matrices.shape[0]
    row_comb = matrices.sum(axis=0)
    total = row_comb.prod(axis=1)
    doubled = 2 * matrices
    gray = 0
    for i in range(1, 2 ** (n - 1)):
        # Find which row changes sign on this step and the direction of this
        new_gray = i ^ (i >> 1)
        row = (gray ^ new_gray).bit_length() - 1
        if new_gray > gray:
            row_comb -= doubled[row]
        else:
            row_comb += doubled[row]
        gray = new_gray
        # The sign of the product then alternates between each step
        if i % 2:
            total -= row_comb.prod(axis=1)
        else:
            total += row_comb.prod(axis=1)
    return total / 2 ** (n - 1)


def partition(
    unitary: NDArray[np.complex128], in_state: list[int], out_state: list[int]
) -> NDArray[np.complex128]:
    """
    Converts the unitary matrix into a larger matrix used for in the
    permanent calculation.
    """
    n_modes = len(in_state)  # Number of modes
    # Construct the matrix of indices for the partition
    x = [i for i in range(n_modes) for _ in range(out_state[i])]
    y = [i for i in range(n_modes) for _ in range(in_state[i])]
    # Construct the new matrix with dimension n, where n is photon number
    return unitary[np.array(x, dtype=int)[:, None], np.array(y, dtype=int)]
