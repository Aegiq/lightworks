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
from operator import add

import numpy as np
from multimethod import multimethod

from lightworks.emulator.state import AnnotatedState
from lightworks.emulator.utils.distribution import (
    ArrayDistribution,
    combine_states,
    sequential_sum,
)
from lightworks.sdk.circuit.photonic_compiler import CompiledPhotonicCircuit
from lightworks.sdk.state import State


@multimethod
def pdist_calc(
    circuit: CompiledPhotonicCircuit,
    inputs: dict[State, int | float],
    probability_func: Callable[
        [CompiledPhotonicCircuit, State], ArrayDistribution
    ],
) -> ArrayDistribution:
    """
    Calculate the output state probability distribution for cases where
    inputs are state objects. This is the case when the source is perfect
    or only an imperfect brightness is used.

    Args:

        circuit (CompiledPhotonicCircuit) : The compiled circuit that is to be
            sampled from.

        inputs (dict) : The inputs to the system and their associated
            probabilities.

        probability_func (Callable) : A method for calculation of a probability
            distribution as arrays, given a circuit and input state.

    Returns:

        ArrayDistribution : The calculated output probability distribution,
            with states in the order they are first found.

    """
    sub_dists = []
    for istate, prob in inputs.items():
        sub_dist = probability_func(circuit, istate)
        probs = sub_dist.probabilities
        sub_dists.append(
            (sub_dist.states, probs if prob == 1 else probs * prob)
        )
    if len(sub_dists) == 1:
        pdist = ArrayDistribution(*sub_dists[0])
    else:
        # Outputs found from more than one input are combined
        pdist = combine_states(
            np.concatenate([s for s, _ in sub_dists]),
            np.concatenate([p for _, p in sub_dists]),
        )
    # Calculate zero photon state probability afterwards, replacing any
    # existing value with the probability not assigned to other states
    total_prob = sequential_sum(pdist.probabilities)
    if total_prob < 1 and circuit.loss_modes > 0:
        states, probs = pdist.states, pdist.probabilities.copy()
        zero = np.flatnonzero(~states.any(axis=1))
        if len(zero):
            probs[zero[0]] = 1 - sequential_sum(np.delete(probs, zero[0]))
        else:
            states = np.concatenate(
                [states, np.zeros((1, circuit.n_modes), dtype=states.dtype)]
            )
            probs = np.append(probs, 1 - total_prob)
        pdist = ArrayDistribution(states, probs)

    return pdist


@pdist_calc.register
def annotated_state_pdist_calc(
    circuit: CompiledPhotonicCircuit,
    inputs: dict[AnnotatedState, int | float],
    probability_func: Callable[
        [CompiledPhotonicCircuit, State], ArrayDistribution
    ],
) -> ArrayDistribution:
    """
    Perform output state probability distribution calculation using complex
    annotated states, with imperfect purity and/or indistinguishability.

    Args:

        circuit (CompiledPhotonicCircuit) : The compiled circuit that is to be
                                    sampled from.

        inputs (dict) : The inputs to the system and their associated
                        probabilities.

        probability_func (Callable) : A method for calculation of a probability
            distribution as arrays, given a circuit and input state.

    Returns:

        ArrayDistribution : The calculated output probability distribution.

    """
    # Determine the input state combinations given the labels
    unique_inputs: set[State] = set()
    input_combinations: dict[AnnotatedState, list[State]] = {}
    for state in inputs:
        # Find all labels in a given state
        all_labels = []
        for mode in state:
            all_labels += mode
        # For all labels break them down into the corresponding states
        if all_labels:
            results = {lab: [0] * circuit.n_modes for lab in all_labels}
            for i, mode in enumerate(state):
                for m in mode:
                    results[m][i] += 1
            states = [State(s) for s in results.values()]
            unique_inputs |= set(states)
        else:  # Special case for empty annotated state
            states = [State([0] * circuit.n_modes)]
            unique_inputs.add(State([0] * circuit.n_modes))
        input_combinations[state] = states
    # For each of the unique inputs then need to work out the probability
    # distribution
    # The outputs of each are stored as tuples rather than states, as a large
    # number of these need to be combined and this is much faster with tuples.
    unique_results: dict[State, list[tuple[tuple[int, ...], float]]] = {}
    for in_state in unique_inputs:
        # Calculate sub distribution and store
        sub_dist = probability_func(circuit, in_state)
        unique_results[in_state[: circuit.n_modes]] = list(
            zip(
                map(tuple, sub_dist.states.tolist()),
                sub_dist.probabilities,
                strict=True,
            )
        )

    # Then combine the results above to work out the true output
    # probability for the inputs.
    stats_dict: dict[tuple[int, ...], float] = {}
    for istate, combination in input_combinations.items():
        pdist: dict[tuple[int, ...], float] = {}
        # Loop over states included in each combination
        for d in combination:
            if not pdist:
                pdist = dict(unique_results[d])
            else:
                new_pdist: dict[tuple[int, ...], float] = {}
                # Combine existing distribution with new one, merging each
                # pair of outputs by summing the photons in each mode
                for output, p1 in pdist.items():
                    for result, p2 in unique_results[d]:
                        new_state = tuple(map(add, output, result))
                        if new_state not in new_pdist:
                            new_pdist[new_state] = p1 * p2
                        else:
                            new_pdist[new_state] += p1 * p2
                pdist = new_pdist
        # Then combine outputs and weight by input probability
        ip = inputs[istate]
        for ostate, op in pdist.items():
            if ostate not in stats_dict:
                stats_dict[ostate] = ip * op
            else:
                stats_dict[ostate] += ip * op
    out_states = np.array(list(stats_dict), dtype=np.int64).reshape(
        len(stats_dict), circuit.n_modes
    )
    probs = np.fromiter(stats_dict.values(), dtype=float, count=len(stats_dict))
    return ArrayDistribution(out_states, probs)
