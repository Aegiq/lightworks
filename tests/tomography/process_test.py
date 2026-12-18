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

from random import shuffle

import numpy as np
import pytest

from lightworks import PostSelection, Sampler, emulator, qubit
from lightworks.tomography import (
    GateFidelity,
    LIProcessTomography,
    MLEProcessTomography,
    choi_from_unitary,
)
from lightworks.tomography.experiments import (
    ProcessTomographyExperiment,
    ProcessTomographyList,
)
from lightworks.tomography.process_tomography import _ProcessTomography


def run_experiments(experiments, n_qubits):
    """
    Experiment function for testing process tomography. The number of qubits
    should be specified in experiment_args.
    """
    post_select = PostSelection()
    for i in range(n_qubits):
        post_select.add((2 * i, 2 * i + 1), 1)
    results = []
    backend = emulator.Backend("slos")
    for exp in experiments:
        sampler = Sampler(
            exp.circuit,
            exp.input_state,
            20000,
            post_selection=post_select,
            random_seed=99,
        )
        results.append(backend.run(sampler))
    return results


SQ_TEST_GATES = [
    ("I", qubit.I()),
    ("X", qubit.X()),
    ("Y", qubit.Y()),
    ("Z", qubit.Z()),
    ("H", qubit.H()),
    ("S", qubit.S()),
    ("T", qubit.T()),
]
CNOT_MAT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
CNOT_CHOI_EXP = choi_from_unitary(CNOT_MAT)


class TestLIProcessTomography:
    """
    Unit tests for LIProcessTomography routine. This is also used for more
    general testing in instances where datasets are required.
    """

    def setup_class(self):
        """
        Runs process tomography experiments so results can be reused.
        """
        # Single qubit gate topographies
        n_qubits = 1
        self.sq_data = {}
        for gate, circ in SQ_TEST_GATES:
            experiments = LIProcessTomography(n_qubits, circ).get_experiments()
            self.sq_data[gate] = run_experiments(experiments, n_qubits)
        # CNOT tomography
        n_qubits = 2
        circ = qubit.CNOT()
        experiments = LIProcessTomography(n_qubits, circ).get_experiments()
        self.cnot_data = run_experiments(experiments, n_qubits)
        self.cnot_data_dict = {
            (exp.input_basis, exp.measurement_basis): d
            for exp, d in zip(experiments, self.cnot_data, strict=True)
        }

    @pytest.mark.parametrize(("gate", "circ"), SQ_TEST_GATES)
    def test_sq_choi(self, gate, circ):
        """
        Checks process tomography for a single qubit gate produces the expected
        choi matrix.
        """
        tomo = LIProcessTomography(1, qubit.H())
        tomo.process(self.sq_data[gate])
        choi_exp = choi_from_unitary(circ.U)
        assert tomo.choi == pytest.approx(choi_exp, abs=5e-2)

    @pytest.mark.parametrize(("gate", "circ"), SQ_TEST_GATES)
    @pytest.mark.filterwarnings("ignore:.*Matrix is ill-conditioned.")
    def test_sq_fidelity(self, gate, circ):
        """
        Checks fidelity of a single qubit process matrix is close to 1.
        """
        tomo = LIProcessTomography(1, qubit.H())
        tomo.process(self.sq_data[gate])
        choi_exp = choi_from_unitary(circ.U)
        assert tomo.fidelity(choi_exp) == pytest.approx(1, 2e-2)

    def test_cnot_choi(self):
        """
        Checks process tomography of the CNOT gate produces the expected choi
        matrix and the fidelity is calculated to be 1.
        """
        tomo = LIProcessTomography(2, qubit.CNOT())
        tomo.process(self.cnot_data)
        assert tomo.choi == pytest.approx(CNOT_CHOI_EXP, abs=5e-2)

    def test_cnot_fidelity(self):
        """
        Checks fidelity of CNOT gate process matrix is close to 1.
        """
        tomo = LIProcessTomography(2, qubit.CNOT())
        tomo.process(self.cnot_data)
        assert tomo.fidelity(CNOT_CHOI_EXP) == pytest.approx(1, 1e-2)

    def test_cnot_state_fidelity(self):
        """
        Checks that the fidelity of the density matrices for each input is close
        to 1.
        """
        tomo = LIProcessTomography(2, qubit.CNOT())
        fidelity = tomo.process_state_fidelities(self.cnot_data, CNOT_MAT)
        for f in fidelity.values():
            assert f == pytest.approx(1, 1e-3)

    def test_cnot_density_matrices(self):
        """
        Checks that the calculated density matrices for each input is close to
        the expected input.
        """
        tomo = LIProcessTomography(2, qubit.CNOT())
        rhos = tomo.process_density_matrices(self.cnot_data)
        rhos_exp = tomo.get_expected_density_matrices(CNOT_MAT)
        for i in rhos:
            assert rhos[i] == pytest.approx(rhos_exp[i], abs=5e-2)

    def test_dict_processing(self):
        """
        Checks process tomography is successful when the data is provided as a
        dictionary.
        """
        tomo = LIProcessTomography(2, qubit.CNOT())
        tomo.process(self.cnot_data_dict)
        assert tomo.fidelity(CNOT_CHOI_EXP) == pytest.approx(1, 1e-2)
        assert tomo.choi == pytest.approx(CNOT_CHOI_EXP, abs=5e-2)

    def test_dict_processing_shuffled(self):
        """
        Checks process tomography is successful when the data is provided as a
        dictionary and has been shuffled.
        """
        tomo = LIProcessTomography(2, qubit.CNOT())
        shuffled_data = {}
        keys = list(self.cnot_data_dict.keys())
        shuffle(keys)
        for k in keys:
            shuffled_data[k] = self.cnot_data_dict[k]
        tomo.process(shuffled_data)
        assert tomo.fidelity(CNOT_CHOI_EXP) == pytest.approx(1, 1e-2)
        assert tomo.choi == pytest.approx(CNOT_CHOI_EXP, abs=5e-2)


class TestMLEProcessTomography:
    """
    Unit tests for MLEProcessTomography routine.
    """

    def setup_class(self):
        """
        Runs process tomography experiments so results can be reused.
        """
        # Single qubit gate topographies
        n_qubits = 1
        self.sq_data = {}
        for gate, circ in SQ_TEST_GATES:
            experiments = MLEProcessTomography(n_qubits, circ).get_experiments()
            self.sq_data[gate] = run_experiments(experiments, n_qubits)
        # CNOT tomography
        n_qubits = 2
        circ = qubit.CNOT()
        experiments = MLEProcessTomography(n_qubits, circ).get_experiments()
        self.cnot_data = run_experiments(experiments, n_qubits)
        self.cnot_data_dict = {
            (exp.input_basis, exp.measurement_basis): d
            for exp, d in zip(experiments, self.cnot_data, strict=True)
        }

    @pytest.mark.parametrize(("gate", "circ"), SQ_TEST_GATES)
    def test_sq_choi(self, gate, circ):
        """
        Checks process tomography for a single qubit gate produces the expected
        choi matrix.
        """
        tomo = MLEProcessTomography(1, qubit.H())
        tomo.process(self.sq_data[gate])
        choi_exp = choi_from_unitary(circ.U)
        assert tomo.choi == pytest.approx(choi_exp, abs=5e-2)

    @pytest.mark.parametrize(("gate", "circ"), SQ_TEST_GATES)
    @pytest.mark.filterwarnings("ignore:.*Matrix is ill-conditioned.")
    def test_sq_fidelity(self, gate, circ):
        """
        Checks fidelity of a single qubit process matrix is close to 1.
        """
        tomo = MLEProcessTomography(1, qubit.H())
        tomo.process(self.sq_data[gate])
        choi_exp = choi_from_unitary(circ.U)
        assert tomo.fidelity(choi_exp) == pytest.approx(1, 1e-2)

    def test_cnot_choi(self):
        """
        Checks process tomography of the CNOT gate produces the expected choi
        matrix and the fidelity is calculated to be 1.
        """
        tomo = MLEProcessTomography(2, qubit.CNOT())
        tomo.process(self.cnot_data)
        assert tomo.choi == pytest.approx(CNOT_CHOI_EXP, abs=5e-2)

    def test_cnot_fidelity(self):
        """
        Checks fidelity of CNOT gate process matrix is close to 1.
        """
        tomo = MLEProcessTomography(2, qubit.CNOT())
        tomo.process(self.cnot_data)
        assert tomo.fidelity(CNOT_CHOI_EXP) == pytest.approx(1, 1e-2)

    def test_dict_processing(self):
        """
        Checks process tomography is successful when the data is provided as a
        dictionary.
        """
        tomo = MLEProcessTomography(2, qubit.CNOT())
        tomo.process(self.cnot_data_dict)
        assert tomo.fidelity(CNOT_CHOI_EXP) == pytest.approx(1, 1e-2)
        assert tomo.choi == pytest.approx(CNOT_CHOI_EXP, abs=5e-2)

    def test_cnot_state_fidelity(self):
        """
        Checks that the fidelity of the density matrices for each input is close
        to 1. This is checked for MLE tomography as there is a larger number of
        input states.
        """
        tomo = MLEProcessTomography(2, qubit.CNOT())
        fidelity = tomo.process_state_fidelities(self.cnot_data, CNOT_MAT)
        for f in fidelity.values():
            assert f == pytest.approx(1, 1e-3)

    def test_cnot_density_matrices(self):
        """
        Checks that the calculated density matrices for each input is close to
        the expected input. This is checked for MLE tomography as there is a
        larger number of input states.
        """
        tomo = MLEProcessTomography(2, qubit.CNOT())
        rhos = tomo.process_density_matrices(self.cnot_data)
        rhos_exp = tomo.get_expected_density_matrices(CNOT_MAT)
        for i in rhos:
            assert rhos[i] == pytest.approx(rhos_exp[i], abs=5e-2)


class TestGateFidelity:
    """
    Unit tests for checking GateFidelity routine.
    """

    def setup_class(self):
        """
        Runs experiments so results can be reused.
        """
        # Single qubit gate topographies
        n_qubits = 1
        self.sq_data = {}
        for gate, circ in SQ_TEST_GATES:
            experiments = GateFidelity(n_qubits, circ).get_experiments()
            self.sq_data[gate] = run_experiments(experiments, n_qubits)
        # CNOT fidelity
        n_qubits = 2
        circ = qubit.CNOT()
        experiments = GateFidelity(n_qubits, circ).get_experiments()
        self.cnot_data = run_experiments(experiments, n_qubits)

    @pytest.mark.parametrize(("gate", "circ"), SQ_TEST_GATES)
    def test_sq_fidelity(self, gate, circ):
        """
        Checks fidelity of hadamard gate process is close to 1.
        """
        tomo = GateFidelity(1, circ)
        f = tomo.process(self.sq_data[gate], circ.U)
        assert f == pytest.approx(1, 1e-2)

    def test_cnot_fidelity(self):
        """
        Checks fidelity of CNOT gate process is close to 1.
        """
        tomo = GateFidelity(2, qubit.CNOT())
        f = tomo.process(
            self.cnot_data,
            CNOT_MAT,
        )
        assert f == pytest.approx(1, 1e-2)


class TestGeneralProcessTomography:
    """
    Contains more general units tests for the process tomography algorithms.
    """

    @pytest.mark.parametrize(
        ("tomography", "exp_len"),
        [
            (LIProcessTomography, 144),
            (MLEProcessTomography, 324),
            (GateFidelity, 144),
        ],
    )
    def test_experiments_length(self, tomography, exp_len):
        """
        Checks number of elements returned by ProcessTomography is the correct
        length.
        """
        tomo = tomography(2, qubit.CNOT())
        experiments = tomo.get_experiments()
        assert len(experiments) == exp_len

    @pytest.mark.parametrize(
        "tomography", [LIProcessTomography, MLEProcessTomography, GateFidelity]
    )
    def test_experiments_list(self, tomography):
        """
        Checks that data returned by ProcessTomography get_experiments is a
        ProcessTomographyList.
        """
        tomo = tomography(2, qubit.CNOT())
        experiments = tomo.get_experiments()
        assert isinstance(experiments, ProcessTomographyList)

    @pytest.mark.parametrize(
        "tomography", [LIProcessTomography, MLEProcessTomography, GateFidelity]
    )
    def test_experiments_in_list_are_experiments(self, tomography):
        """
        Checks that data returned by ProcessTomography get_experiments in a list
        of experiments.
        """
        tomo = tomography(2, qubit.CNOT())
        experiments = tomo.get_experiments()
        for exp in experiments:
            assert isinstance(exp, ProcessTomographyExperiment)

    @pytest.mark.parametrize(
        ("n1", "n2"),
        [
            ("all_circuits", "circuit"),
            ("all_inputs", "input_state"),
            ("all_input_basis", "input_basis"),
            ("all_measurement_basis", "measurement_basis"),
        ],
    )
    def test_all_methods(self, n1, n2):
        """
        Checks that the all methods from ProcessTomographyList correctly returns
        the expected list of values in the correct order.
        """
        tomo = _ProcessTomography(2, qubit.CNOT())
        experiments = tomo.get_experiments()
        for exp, quantity in zip(
            experiments, getattr(experiments, n1), strict=True
        ):
            assert getattr(exp, n2) == quantity
