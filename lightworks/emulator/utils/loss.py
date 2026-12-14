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
Reduction of the number of loss modes used to represent a lossy circuit.

Each loss element of a circuit is compiled into its own loss mode, so the
unitary of a circuit can be much larger than the circuit itself. As photons
only enter through the circuit modes and the loss modes are not measured, the
outputs of the circuit modes depend only on the block of the unitary across
these modes. This block includes the effect of every loss at the position it
acts in the circuit, and is kept unchanged here, with only the modes which the
lost photons are transferred to being replaced.
"""

import numpy as np
from numpy.typing import NDArray

from lightworks.sdk.circuit.photonic_compiler import CompiledPhotonicCircuit


def equivalent_unitary(
    transfer: NDArray[np.complex128],
) -> NDArray[np.complex128]:
    """
    Creates a unitary matrix which implements a lossy transformation across
    its first modes, using one loss mode for each mode of the transformation.

    Args:

        transfer (np.ndarray) : The transformation implemented across the
            modes of a circuit, including the effect of any losses.

    Returns:

        np.ndarray : A unitary matrix of twice the dimension, in which the
            first block is the provided transformation.

    """
    n_modes = transfer.shape[0]
    left, values, right = np.linalg.svd(transfer)
    values = np.minimum(values, 1)
    lost = np.sqrt(1 - values**2)
    unitary = np.empty((2 * n_modes, 2 * n_modes), dtype=complex)
    unitary[:n_modes, :n_modes] = transfer
    unitary[:n_modes, n_modes:] = left * lost
    unitary[n_modes:, :n_modes] = lost[:, None] * right
    unitary[n_modes:, n_modes:] = np.diag(-values)
    return unitary


def reduce_loss_modes(
    circuit: CompiledPhotonicCircuit,
) -> CompiledPhotonicCircuit:
    """
    Finds a circuit which is equivalent to the one provided across the circuit
    modes, with no more loss modes than circuit modes. This does not alter the
    provided circuit, which is returned when it already meets this.

    Args:

        circuit (CompiledPhotonicCircuit) : The compiled circuit to reduce the
            loss modes of.

    Returns:

        CompiledPhotonicCircuit : The equivalent circuit, containing the
            unitary and heralds of this but not its components.

    """
    n_modes = circuit.n_modes
    if circuit.loss_modes <= n_modes:
        return circuit
    reduced = CompiledPhotonicCircuit(n_modes)
    reduced._unitary = equivalent_unitary(circuit.U_full[:n_modes, :n_modes])
    reduced._loss_modes = n_modes
    heralds = circuit.heralds
    reduced._in_heralds = heralds.input
    reduced._out_heralds = heralds.output
    return reduced
