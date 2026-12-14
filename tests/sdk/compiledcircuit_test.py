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

import numpy as np
import pytest
import sympy as sp

from lightworks import ModeRangeError, Parameter, random_unitary
from lightworks.sdk.circuit.photonic_compiler import CompiledPhotonicCircuit
from lightworks.sdk.circuit.photonic_components import (
    Barrier,
    BeamSplitter,
    Component,
    Group,
    Loss,
    ModeSwaps,
    PhaseShifter,
    UnitaryMatrix,
)
from lightworks.sdk.utils.param_unitary import ParameterizedUnitary

COMPONENTS = [
    Barrier(list(range(4))),
    BeamSplitter(1, 3, 0.4, "Rx"),
    BeamSplitter(3, 0, 0.7, "H"),
    BeamSplitter(2, 3, Parameter(0.2), "Rx"),
    Loss(1, 0.5),
    Loss(4, Parameter(0.3)),
    ModeSwaps({0: 2, 2: 1, 1: 0}),
    ModeSwaps({1: 4, 4: 3, 3: 1}),
    PhaseShifter(3, 0.6),
    PhaseShifter(0, Parameter(1.2)),
    UnitaryMatrix(1, random_unitary(4), ""),
    UnitaryMatrix(0, random_unitary(5), ""),
]

LOSSY_SPEC = [
    UnitaryMatrix(0, random_unitary(4), ""),
    Loss(1, 0.5),
    BeamSplitter(1, 3, 0.4, "Rx"),
    Loss(3, Parameter(0.3)),
    Group([PhaseShifter(2, 0.6), Loss(1, 0.2)], "test", 1, 2, {}),
    ModeSwaps({0: 2, 2: 1, 1: 0}),
]


class TestCompiledCircuit:
    """
    Unit tests to confirm correct functioning of the CompiledPhotonicCircuit
    class when various operations are performed.
    """

    def test_creation(self):
        """
        Checks creation of a compiled circuit doesn't raise any issues.
        """
        CompiledPhotonicCircuit(10)

    def test_creation_modes(self):
        """
        Checks number of modes are correct on creation of a circuit.
        """
        c = CompiledPhotonicCircuit(10)
        assert c.n_modes == 10
        assert c.loss_modes == 00
        assert c.n_modes == c.total_modes

    def test_default_array_type(self):
        """
        Checks that default array type is complex.
        """
        c = CompiledPhotonicCircuit(10)
        assert c.U_full.dtype == complex

    @pytest.mark.parametrize(
        "component",
        [
            Barrier(list(range(4))),
            BeamSplitter(1, 3, 0.4, "Rx"),
            Loss(1, 0.5),
            ModeSwaps({0: 2, 2: 1, 1: 0}),
            PhaseShifter(3, 0.6),
            UnitaryMatrix(1, random_unitary(4), ""),
        ],
    )
    def test_component_addition(self, component):
        """
        Confirms each component can be added to a circuit and the configured
        unitary matches that from the component.
        """
        c = CompiledPhotonicCircuit(5)
        c.add(component)
        assert (
            c.U_full.round(8) == component.get_unitary(c.total_modes).round(8)
        ).all()

    def test_component_addition_group(self):
        """
        Confirms a group can be added to the circuit and that the unitary
        matches that which is manually calculated.
        """
        spec = [
            BeamSplitter(1, 2, 0.6, "Rx"),
            PhaseShifter(3, 0.6),
            Loss(1, 0.5),
            ModeSwaps({0: 2, 2: 1, 1: 0}),
        ]
        group = Group(spec, "test", 1, 3, {})
        c = CompiledPhotonicCircuit(5)
        c.add(group)
        # Find expected unitary from components individually
        expected = np.identity(c.total_modes)
        for s in spec:
            expected = s.get_unitary(c.total_modes) @ expected
        assert (c.U_full.round(8) == expected.round(8)).all()

    def test_creation_loss_modes(self):
        """
        Checks a circuit can be created with loss modes, which are included in
        the unitary without any transformation being applied.
        """
        c = CompiledPhotonicCircuit(4, loss_modes=3)
        assert c.n_modes == 4
        assert c.loss_modes == 3
        assert c.total_modes == 7
        assert (c.U_full == np.identity(7)).all()

    def test_loss_uses_created_loss_modes(self):
        """
        Checks loss elements use the loss modes a circuit was created with,
        rather than the unitary being replaced by a larger one.
        """
        c = CompiledPhotonicCircuit(4, loss_modes=3)
        unitary = c.U_full
        for component in LOSSY_SPEC:
            c.add(component)
        assert c.loss_modes == 3
        assert c.U_full is unitary

    @pytest.mark.parametrize("loss_modes", [1, 2, 3])
    def test_created_loss_modes_equivalent(self, loss_modes):
        """
        Checks the unitary is the same when a circuit is created with loss
        modes as when these are added for each loss element, including when
        there are fewer loss modes than loss elements.
        """
        reference = CompiledPhotonicCircuit(4)
        c = CompiledPhotonicCircuit(4, loss_modes=loss_modes)
        for component in LOSSY_SPEC:
            reference.add(component)
            c.add(component)
        assert reference.loss_modes == 3
        assert c.loss_modes == 3
        assert c.U_full == pytest.approx(reference.U_full)

    def test_unused_loss_modes(self):
        """
        Checks loss modes which are not used by a loss element remain in the
        unitary and have no transformation applied.
        """
        reference = CompiledPhotonicCircuit(4)
        c = CompiledPhotonicCircuit(4, loss_modes=5)
        for component in LOSSY_SPEC:
            reference.add(component)
            c.add(component)
        expected = np.identity(9, dtype=complex)
        expected[:7, :7] = reference.U_full
        assert c.loss_modes == 5
        assert c.U_full == pytest.approx(expected)

    def test_parameter_support(self):
        """
        Confirms a parameter can be assigned to a component and it changes the
        produced circuit.
        """
        param = Parameter(0.9)
        bs = BeamSplitter(1, 3, param, "H")
        # Get first unitary
        c = CompiledPhotonicCircuit(4)
        c.add(bs)
        u1 = c.U_full
        # Then update parameter and get second
        param.set(0.3)
        c = CompiledPhotonicCircuit(4)
        c.add(bs)
        u2 = c.U_full
        assert (u1.round(8) != u2.round(8)).any()

    def test_herald(self):
        """
        Confirms that heralding being added to a circuit works as expected and
        is reflected in the heralds attribute.
        """
        circuit = CompiledPhotonicCircuit(4)
        circuit.add_herald(0, 2, 1, 3)
        # Check heralds added
        assert 0 in circuit.heralds.input
        assert 2 in circuit.heralds.output
        # Check photon number is correct
        assert circuit.heralds.input[0] == 1
        assert circuit.heralds.output[2] == 3

    @pytest.mark.parametrize("value", [2.5, "2", True])
    def test_herald_invalid_photon_number(self, value):
        """
        Checks error is raised when a non-integer photon number is provided to
        the herald method.
        """
        circuit = CompiledPhotonicCircuit(4)
        with pytest.raises(TypeError):
            circuit.add_herald(0, 0, value, 0)

    @pytest.mark.parametrize("value", [2.5, 6, True])
    def test_herald_invalid_mode_number(self, value):
        """
        Checks error is raised when a non-integer mode number is provided to
        the herald method.
        """
        circuit = CompiledPhotonicCircuit(4)
        with pytest.raises((TypeError, ModeRangeError)):
            circuit.add_herald(value, 0, 0, 0)

    @pytest.mark.parametrize("value", [2.5, 6, True])
    def test_herald_invalid_mode_number_output(self, value):
        """
        Checks error is raised when a non-integer output mode number is provided
        to the herald method.
        """
        circuit = CompiledPhotonicCircuit(4)
        with pytest.raises((TypeError, ModeRangeError)):
            circuit.add_herald(0, value, 0, 0)

    def test_herald_duplicate_value(self):
        """
        Checks error is raised if a duplicate mode is provided to the herald.
        """
        circuit = CompiledPhotonicCircuit(4)
        circuit.add_herald(0, 0, 0, 0)
        with pytest.raises(ValueError):
            circuit.add_herald(0, 0, 0, 0)

    def test_herald_duplicate_value_output(self):
        """
        Checks error is raised if a duplicate output mode is provided to the
        herald.
        """
        circuit = CompiledPhotonicCircuit(4)
        circuit.add_herald(0, 1, 0, 0)
        with pytest.raises(ValueError):
            circuit.add_herald(1, 1, 0, 0)


class TestComponentApply:
    """
    Unit tests to confirm components produce the same result when they are
    applied directly to a unitary as when their full unitary matrix is used.
    """

    @pytest.mark.parametrize("component", COMPONENTS)
    def test_apply(self, component):
        """
        Checks that applying a component to an existing unitary is equivalent
        to multiplication by the unitary of the component.
        """
        unitary = random_unitary(6)
        expected = component.get_unitary(6) @ unitary
        assert component.apply(unitary) == pytest.approx(expected)

    def test_apply_default(self):
        """
        Checks the default apply method, which is used when a component does
        not define its own, is equivalent to using the component unitary.
        """
        component = BeamSplitter(1, 3, 0.4, "Rx")
        unitary = random_unitary(6)
        expected = component.get_unitary(6) @ unitary
        assert Component.apply(component, unitary) == pytest.approx(expected)

    def test_apply_loss_mode(self):
        """
        Checks a loss can be applied with a chosen loss mode, rather than the
        last mode of the unitary being used.
        """
        unitary = random_unitary(6)
        loss_unitary = np.identity(6, dtype=complex)
        loss_unitary[1, 1] = loss_unitary[4, 4] = 0.7**0.5
        loss_unitary[1, 4] = loss_unitary[4, 1] = 0.3**0.5
        expected = loss_unitary @ unitary
        assert Loss(1, 0.3).apply(unitary, loss_mode=4) == pytest.approx(
            expected
        )

    @pytest.mark.parametrize("component", COMPONENTS)
    def test_addition_to_existing_unitary(self, component):
        """
        Confirms each component is correctly included when it is added to a
        compiled circuit which already contains other components.
        """
        existing = UnitaryMatrix(0, random_unitary(5), "")
        c = CompiledPhotonicCircuit(5)
        c.add(existing)
        c.add(component)
        expected = component.get_unitary(c.total_modes) @ existing.get_unitary(
            c.total_modes
        )
        assert c.U_full == pytest.approx(expected)

    def test_circuit_spec(self):
        """
        Checks the serialized circuit spec matches that from each component,
        including for unitary matrices, which are not serialized until the
        spec is requested.
        """
        components = [
            BeamSplitter(1, 3, 0.4, "Rx"),
            UnitaryMatrix(1, random_unitary(4), "U"),
            PhaseShifter(3, 0.6),
            ModeSwaps({0: 2, 2: 1, 1: 0}),
        ]
        c = CompiledPhotonicCircuit(5)
        for component in components:
            c.add(component)
        expected = [component.serialize() for component in components]
        assert c._circuit_spec == expected
        # Also confirm this is unchanged when retrieved again
        assert c._circuit_spec == expected

    def test_circuit_spec_parameterized_unitary(self):
        """
        Checks the serialized form of a parameterized unitary uses the values
        from when it was added to the circuit, rather than those when the spec
        is requested.
        """
        th = sp.Symbol("theta")
        unitary_mat = sp.Matrix(
            [
                [sp.cos(th / 2), -1j * sp.sin(th / 2)],
                [-1j * sp.sin(th / 2), sp.cos(th / 2)],
            ]
        )
        theta = Parameter(0.1)
        component = UnitaryMatrix(
            1, ParameterizedUnitary(unitary_mat, {"theta": theta}), "U"
        )
        expected = component.serialize()
        c = CompiledPhotonicCircuit(4)
        c.add(component)
        theta.set(0.6)
        assert c._circuit_spec == [expected]
        assert component.serialize() != expected
