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

from copy import copy
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from lightworks.sdk.utils.exceptions import ModeRangeError

from .photonic_components import (
    SERIALIZED_COMPONENT,
    Component,
    Group,
    HeraldData,
    Loss,
    UnitaryMatrix,
    serialize_unitary,
)

if TYPE_CHECKING:
    from collections.abc import Callable


class CompiledPhotonicCircuit:
    """
    Builds up the unitary representation of a particular circuit, combining
    provided components from a circuit spec.

    Args:

        n_modes (int) : The number of modes in a circuit. This should not
            include any required loss modes.

        loss_modes (int, optional) : The number of loss modes to create the
            unitary with. Each loss element added to the circuit uses one of
            these, with the unitary being extended once none remain. Defaults
            to 0.

    """

    def __init__(self, n_modes: int, loss_modes: int = 0) -> None:
        self._n_modes = n_modes
        self._loss_modes = loss_modes
        self._unused_loss_modes = loss_modes
        self._unitary = np.identity(n_modes + loss_modes, dtype=complex)
        self._in_heralds: dict[int, int] = {}
        self._out_heralds: dict[int, int] = {}
        self._serialized_spec: list[
            SERIALIZED_COMPONENT | Callable[[], SERIALIZED_COMPONENT]
        ] = []

    @property
    def n_modes(self) -> int:
        """The number of modes in the circuit."""
        return self._n_modes

    @property
    def loss_modes(self) -> int:
        """The current number of loss modes in the circuit."""
        return self._loss_modes

    @property
    def total_modes(self) -> int:
        """The total number of modes, including real and loss modes."""
        return self.n_modes + self.loss_modes

    @property
    def U_full(self) -> NDArray[np.complex128]:  # ruff: ignore[non-lowercase-function-name]
        """Full unitary matrix."""
        return self._unitary

    @property
    def _circuit_spec(self) -> list[SERIALIZED_COMPONENT]:
        """
        The serialized form of all components which have been added to the
        circuit. Any components which had their serialization delayed are
        converted when this is first requested.
        """
        spec = self._serialized_spec
        for i, s in enumerate(spec):
            if callable(s):
                spec[i] = s()
        return spec  # type: ignore[return-value]

    @property
    def heralds(self) -> HeraldData:
        """Returns details of heralds on the input and output."""
        return HeraldData(
            input=copy(self._in_heralds),
            output=copy(self._out_heralds),
        )

    @property
    def input_modes(self) -> int:
        """
        The number of input modes that should be specified, accounting for the
        heralds used in the circuit.
        """
        return self.n_modes - len(self.heralds.input)

    def add(self, spec: Component) -> None:
        """
        Adds elements to the spec. Each component is applied directly to the
        rows of the unitary it acts on, rather than a matrix being created
        across all modes for every component.
        """
        if isinstance(spec, Loss):
            loss_mode = self._next_loss_mode()
            self._serialized_spec.append(spec.serialize())
        if isinstance(spec, Group):
            for s in spec.circuit_spec:
                self.add(s)
        elif isinstance(spec, UnitaryMatrix):
            sub_unitary = spec.sub_unitary()
            self._unitary = spec.apply(self._unitary, sub_unitary)
            # Conversion of a matrix to a serialized form is costly and only
            # needed by a small number of use cases, so the current values are
            # stored and this is delayed until the circuit spec is requested.
            self._serialized_spec.append(
                partial(serialize_unitary, spec.mode, sub_unitary, spec.label)
            )
        elif isinstance(spec, Loss):
            self._unitary = spec.apply(self._unitary, loss_mode)
            self._serialized_spec.append(spec.serialize())
        else:
            self._unitary = spec.apply(self._unitary)
            self._serialized_spec.append(spec.serialize())

    def _next_loss_mode(self) -> int:
        """
        Finds the mode to use for a new loss element. This is one of the loss
        modes the circuit was created with while any are unused, otherwise the
        unitary is extended to include a new loss mode.
        """
        if self._unused_loss_modes:
            self._unused_loss_modes -= 1
        else:
            self._loss_modes += 1
            unitary = np.zeros((self.total_modes, self.total_modes), complex)
            unitary[:-1, :-1] = self._unitary
            unitary[-1, -1] = 1 + 0j
            self._unitary = unitary
        return self.total_modes - self._unused_loss_modes - 1

    def add_herald(
        self, input_mode: int, output_mode: int, in_photon: int, out_photon: int
    ) -> None:
        """
        Add a herald across a selected input/output of the circuit. If only one
        mode is specified then this will be used for both the input and output.

        Args:

            input_mode (int) : The input mode to use for the herald.

            output_mode (int) : The output mode to use for the herald.

            in_photon (int) : The number of photons to use on the heralding
                input.

            out_photon (int) : The number of photons to use on the heralding
                output.

        """
        for n in [in_photon, out_photon]:
            if not isinstance(n, int) or isinstance(n, bool):
                raise TypeError(
                    "Number of photons for herald should be an integer."
                )
        in_photon = int(in_photon)
        out_photon = int(out_photon)
        if output_mode is None:
            output_mode = input_mode
        self._mode_in_range(input_mode)
        self._mode_in_range(output_mode)
        # Check if herald already used on input or output
        if input_mode in self._in_heralds:
            raise ValueError("Heralding already set for chosen input mode.")
        if output_mode in self._out_heralds:
            raise ValueError("Heralding already set for chosen output mode.")
        # If not then update dictionaries
        self._in_heralds[input_mode] = in_photon
        self._out_heralds[output_mode] = out_photon

    def _mode_in_range(self, mode: int) -> None:
        """
        Check a mode exists within the created circuit and also confirm it
        is an integer.
        """
        if not isinstance(mode, int) or isinstance(mode, bool):
            raise TypeError("Mode number should be an integer.")
        if not 0 <= mode < self.n_modes:
            raise ModeRangeError(
                "Selected mode(s) is not within the range of the created "
                "circuit."
            )
