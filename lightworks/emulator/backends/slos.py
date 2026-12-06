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
from collections.abc import Generator
from contextlib import contextmanager
from itertools import chain

import numpy as np
from numpy.typing import NDArray

from lightworks.__settings import settings
from lightworks.emulator.utils import slos
from lightworks.sdk.circuit.photonic_compiler import CompiledPhotonicCircuit
from lightworks.sdk.state import State

from .fock_backend import FockBackend

# The number of states converted into lists at a time when creating a
# probability distribution.
CONVERSION_CHUNK = 2**14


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
        amplitudes = slos.output_amplitudes(circuit.U_full, input_state.s)
        # Remove outputs below the threshold, and combine those which only
        # differ in the loss modes
        states, probs = slos.combined_probabilities(
            np.abs(amplitudes) ** 2,
            input_state.n_modes,
            input_state.n_photons,
            circuit.n_modes,
            settings.sampler_probability_threshold,
        )
        # States are converted in chunks to limit the memory required
        rows = chain.from_iterable(
            states[i : i + CONVERSION_CHUNK].astype(np.int64).tolist()
            for i in range(0, len(states), CONVERSION_CHUNK)
        )
        with _gc_paused():
            return dict(zip(map(State, rows), probs, strict=True))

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
    amplitudes = slos.output_amplitudes(unitary, input_state)
    outputs = slos.fock_states(len(input_state), sum(input_state))
    return outputs.astype(np.intp, copy=False), amplitudes


@contextmanager
def _gc_paused() -> Generator[None]:
    """
    Pauses garbage collection, which would otherwise repeatedly scan the large
    number of objects created for a distribution, restoring it once complete.
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()
