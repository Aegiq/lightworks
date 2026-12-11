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


from collections.abc import Callable
from typing import Any

import numpy as np
from multimethod import multimethod
from numpy.typing import NDArray

from lightworks.emulator.simulation import (
    AnalyzerRunner,
    SamplerRunner,
    SimulatorRunner,
)
from lightworks.emulator.utils.distribution import ArrayDistribution
from lightworks.emulator.utils.exceptions import BackendError
from lightworks.sdk.circuit.photonic_compiler import CompiledPhotonicCircuit
from lightworks.sdk.results import (
    Result,
    SamplingResult,
    SimulationResult,
)
from lightworks.sdk.state import State
from lightworks.sdk.tasks import Analyzer, Sampler, Simulator, Task

from .abc_backend import EmulatorBackend

# ruff: file-ignore[unused-method-parameter, undocumented-public-method]


class FockBackend(EmulatorBackend):
    """
    Base class for all backends. An outline of all possible functions should
    be included here.
    """

    @multimethod
    def run(self, task: Task) -> Result[State, Any]:
        raise BackendError("Task not supported on current backend.")

    @run.register
    def run_simulator(self, task: Simulator) -> SimulationResult:
        data = task._generate_task()
        return SimulatorRunner(
            data, self.probability_amplitudes, self.state_generator
        ).run()

    @run.register
    def run_analyzer(self, task: Analyzer) -> SimulationResult:
        data = task._generate_task()
        return AnalyzerRunner(
            data, self.probabilities, self.state_generator
        ).run()

    @run.register
    def run_sampler(self, task: Sampler) -> SamplingResult:
        data = task._generate_task()
        runner = SamplerRunner(
            data, self.full_probability_distribution, self._array_function()
        )
        cached_results = self._check_cache(data)
        if cached_results is not None:
            runner.distribution = cached_results["distribution"]
            runner.herald_cache = cached_results["herald_cache"]
        else:
            runner.distribution_calculator()
            results = {
                "distribution": runner.distribution,
                "herald_cache": runner.herald_cache,
            }
            self._add_to_cache(data, results)
        # The dictionary of the distribution is only created if requested
        task._probability_distribution = runner.distribution.to_dict
        return runner.run()

    # Below defaults are defined for all possible methods in case they are
    # called without being implemented. This shouldn't normally happen.

    def state_generator(self, n_modes: int, n_photons: int) -> list[list[int]]:
        raise BackendError(
            "The required state generation function is not defined by this "
            "backend."
        )

    def probability_amplitude(
        self,
        unitary: NDArray[np.complex128],
        input_state: list[int],
        output_state: list[int],
    ) -> complex:
        raise BackendError(
            "Current backend does not implement probability_amplitude method."
        )

    def probability(
        self,
        unitary: NDArray[np.complex128],
        input_state: list[int],
        output_state: list[int],
    ) -> float:
        raise BackendError(
            "Current backend does not implement probability method."
        )

    def probability_amplitudes(
        self,
        unitary: NDArray[np.complex128],
        input_state: list[int],
        output_states: list[list[int]],
    ) -> NDArray[np.complex128]:
        """
        Finds the probability amplitude of each of a set of output states for
        an input state. By default this uses the probability_amplitude method
        for each output, backends can replace it where a more efficient method
        of calculating many values is available.
        """
        return np.array(
            [
                self.probability_amplitude(unitary, input_state, output_state)
                for output_state in output_states
            ],
            dtype=complex,
        )

    def probabilities(
        self,
        unitary: NDArray[np.complex128],
        input_state: list[int],
        output_states: list[list[int]],
    ) -> NDArray[np.float64]:
        """
        Finds the probability of each of a set of output states for an input
        state. By default this uses the probability method for each output,
        backends can replace it where a more efficient method of calculating
        many values is available.
        """
        return np.array(
            [
                self.probability(unitary, input_state, output_state)
                for output_state in output_states
            ],
            dtype=float,
        )

    def full_probability_distribution(
        self, circuit: CompiledPhotonicCircuit, input_state: State
    ) -> dict[State, float]:
        raise BackendError(
            "Current backend does not implement full_probability_distribution "
            "method."
        )

    def _probability_arrays(
        self, circuit: CompiledPhotonicCircuit, input_state: State
    ) -> ArrayDistribution:
        """
        Finds the output probability distribution for the provided circuit and
        input state, stored as arrays. By default this is converted from the
        full_probability_distribution method, backends can replace it where
        the arrays can be found directly.
        """
        return ArrayDistribution.from_dict(
            self.full_probability_distribution(circuit, input_state),
            circuit.n_modes,
        )

    def _array_function(
        self,
    ) -> Callable[[CompiledPhotonicCircuit, State], ArrayDistribution] | None:
        """
        Returns the method for finding a probability distribution as arrays,
        or None when a subclass has replaced full_probability_distribution
        without also replacing _probability_arrays, as the distribution then
        needs to be converted from that of full_probability_distribution.
        """
        for cls in type(self).__mro__:
            if "_probability_arrays" in vars(cls):
                break
            if "full_probability_distribution" in vars(cls):
                return None
        return self._probability_arrays
