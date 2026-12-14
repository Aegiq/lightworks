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

import numpy as np
from numpy.typing import NDArray

from lightworks.emulator.components import Detector, Source
from lightworks.emulator.utils.distribution import (
    ArrayDistribution,
    combine_states,
    sequential_sum,
)
from lightworks.emulator.utils.loss import reduce_loss_modes
from lightworks.sdk.circuit.photonic_compiler import CompiledPhotonicCircuit
from lightworks.sdk.results import SamplingResult
from lightworks.sdk.state import State
from lightworks.sdk.tasks import SamplerTask
from lightworks.sdk.utils.exceptions import SamplerError
from lightworks.sdk.utils.heralding import (
    add_heralds_to_state,
    remove_heralds_from_state,
)
from lightworks.sdk.utils.post_selection import (
    DefaultPostSelection,
    PostSelection,
    PostSelectionType,
)
from lightworks.sdk.utils.random import process_random_seed

from .probability_distribution import pdist_calc
from .runner import RunnerABC


class SamplerRunner(RunnerABC):
    """
    Calculates the output probability distribution for a configuration and
    finds produces a set of N samples from this.

    Args:

        data (SamplerTask) : The task which is to be executed.

        pdist_function (Callable) : Function for calculating probability
            distributions for a provided unitary & input.

        array_function (Callable | None, optional) : Function for calculating
            probability distributions as arrays for a provided unitary & input.
            If not provided then the distributions from pdist_function are
            converted to arrays.

    Attributes:

        source (Source) : The in-use Source object. If the source in the data
            was originally set to None then this a new default Source object is
            created.

        detector (Detector) : The in-use Detector object. If the detector in the
            data was originally set to None then this a new default Detector
            object is created.

    """

    def __init__(
        self,
        data: SamplerTask,
        pdist_function: Callable[
            [CompiledPhotonicCircuit, State], dict[State, float]
        ],
        array_function: Callable[
            [CompiledPhotonicCircuit, State], ArrayDistribution
        ]
        | None = None,
    ) -> None:
        self.data = data
        self.source = Source() if self.data.source is None else self.data.source
        self.detector = (
            Detector() if self.data.detector is None else self.data.detector
        )
        self.pdist_function = pdist_function
        self.array_function = (
            self._arrays_from_pdist
            if array_function is None
            else array_function
        )

    def distribution_calculator(self) -> ArrayDistribution:
        """
        Calculates the output probability distribution for the provided
        configuration. This needs to be done before sampling.
        """
        # Check circuit and input modes match
        if self.data.circuit.input_modes != len(self.data.input_state):
            raise ValueError(
                "Mismatch in number of modes between input and circuit."
            )
        # Add heralds to the included input
        modified_state = add_heralds_to_state(
            self.data.input_state, self.data.circuit.heralds.input
        )
        input_state = State(modified_state)
        # Then build with source
        all_inputs = self.source._build_statistics(input_state)
        # And find probability distribution
        pdist = pdist_calc(
            reduce_loss_modes(self.data.circuit),
            all_inputs,
            self.array_function,
        )
        # Special case to catch an empty distribution
        if not len(pdist):
            pdist = ArrayDistribution(
                np.zeros((1, self.data.circuit.n_modes), dtype=np.int64),
                np.ones(1),
            )
        # Assign calculated distribution to attribute
        self.distribution = pdist
        herald_modes = list(self.data.circuit.heralds.output.keys())
        self.herald_cache = _HeraldCache(herald_modes)
        return pdist

    def _arrays_from_pdist(
        self, circuit: CompiledPhotonicCircuit, input_state: State
    ) -> ArrayDistribution:
        """
        Finds the probability distribution for an input with pdist_function,
        and converts this to arrays.
        """
        return ArrayDistribution.from_dict(
            self.pdist_function(circuit, input_state), circuit.n_modes
        )

    def run(self) -> SamplingResult:
        """
        Performs sampling using the calculated probability distribution.

        Returns:

            SamplingResult : A dictionary containing the different output
                states and the number of counts for each one.

        """
        if not hasattr(self, "distribution"):
            raise RuntimeError(
                "Probability distribution has not been calculated. This likely "
                "results from an error in Lightworks."
            )

        post_selection = (
            DefaultPostSelection()
            if self.data.post_selection is None
            else self.data.post_selection
        )
        min_detection = (
            0 if self.data.min_detection is None else self.data.min_detection
        )

        if self.data.sampling_mode == "input":
            return self._sample_N_inputs(
                self.data.n_samples,
                post_selection,
                min_detection,
                self.data.random_seed,
            )
        return self._sample_N_outputs(
            self.data.n_samples,
            post_selection,
            min_detection,
            self.data.random_seed,
        )

    def _sample_N_inputs(  # ruff: ignore[non-lowercase-function-name]
        self,
        N: int,  # ruff: ignore[non-lowercase-parameter-name]
        post_select: PostSelectionType,
        min_detection: int = 0,
        seed: int | None = None,
    ) -> SamplingResult:
        """
        Function to sample from the configured system by running N clock cycles
        of the system. In each of these clock cycles the input may differ from
        the target input, dependent on the source properties, and there may be
        a number of imperfections in place which means that photons are not
        measured or false detections occur. This means it is possible to for
        less than N measured states to be returned.

        Args:

            N (int) : The number of samples to take from the circuit.

            post_select (PostSelection) : A PostSelection object or function
                which applies a provided set of post-selection criteria to a
                state.

            min_detection (int, optional) : Post-select on a given minimum
                total number of photons, this should not include any heralded
                photons.

            seed (int|None, optional) : Option to provide a random seed to
                reproducibly generate samples from the function. This is
                optional and can remain as None if this is not required.

        Returns:

            SamplingResult : A dictionary containing the different output
                states and the number of counts for each one.

        """
        dist = self.distribution
        try:
            samples = self._gen_samples_from_arrays(
                dist, N, seed, normalize=False
            )
        # Sometimes the probability distribution will not quite be normalized,
        # in this case try to re-normalize it.
        except ValueError as e:
            total_p = sequential_sum(dist.probabilities)
            if abs(total_p - 1) > 0.01:
                msg = (
                    "Probability distribution significantly deviated from "
                    f"required normalisation ({total_p})."
                )
                raise ValueError(msg) from e
            samples = self._gen_samples_from_arrays(
                dist, N, seed, normalize=True
            )
            self.distribution = ArrayDistribution(
                dist.states, dist.probabilities / total_p
            )
        counted: dict[State, int] = {}
        # Get heralds and pre-calculate items
        heralds = self.data.circuit.heralds.output
        if (
            heralds
            and max(heralds.values()) > 1
            and not self.detector.photon_counting
        ):
            raise SamplerError(
                "Non photon number resolving detectors cannot be used when"
                "a heralded mode has more than 1 photon."
            )
        herald_items = list(heralds.items())
        # Set detector seed before sampling
        self.detector._set_random_seed(seed)
        # Process output states, the detector response is found for all
        # samples of a state at once so each measured state is checked once
        for state, count in samples.items():
            outputs = self.detector._get_outputs(state, count)
            for output_state, output_count in outputs.items():
                # Checks herald requirements are met
                for m, n in herald_items:
                    if output_state[m] != n:
                        break
                # If met then remove heralded modes and store
                else:
                    herald_state = (
                        self.herald_cache[output_state]
                        if heralds
                        else output_state
                    )
                    if (
                        post_select.validate(herald_state)
                        and herald_state.n_photons >= min_detection
                    ):
                        counted[herald_state] = (
                            counted.get(herald_state, 0) + output_count
                        )
        return SamplingResult(counted, self.data.input_state)

    def _sample_N_outputs(  # ruff: ignore[non-lowercase-function-name]
        self,
        N: int,  # ruff: ignore[non-lowercase-parameter-name]
        post_select: PostSelectionType,
        min_detection: int = 0,
        seed: int | None = None,
    ) -> SamplingResult:
        """
        Function to generate N output samples from a system, according to a set
        of selection criteria. The function will raise an error if the
        selection criteria is too strict and removes all outputs. Also note
        this cannot be used to simulate detector dark counts.

        Args:

            N (int) : The number of samples that are to be returned.

            post_select (PostSelection) : A PostSelection object or function
                which applies a provided set of post-selection criteria to a
                state.

            min_detection (int, optional) : Post-select on a given minimum
                total number of photons, this should not include any heralded
                photons.

            seed (int|None, optional) : Option to provide a random seed to
                reproducibly generate samples from the function. This is
                optional and can remain as None if this is not required.

        Returns:

            SamplingResult : A dictionary containing the different output
                states and the number of counts for each one.

        """
        if self.detector.p_dark > 0 or self.detector.efficiency < 1:
            raise SamplerError(
                "To use detector dark counts or sub-unity detector efficiency "
                "the sampling mode must be set to 'input'."
            )
        # Get heralds and pre-calculate items
        heralds = self.data.circuit.heralds.output
        if (
            heralds
            and max(heralds.values()) > 1
            and not self.detector.photon_counting
        ):
            raise SamplerError(
                "Non photon number resolving detectors cannot be used when"
                "a heralded mode has more than 1 photon."
            )
        states = self.distribution.states
        probs = self.distribution.probabilities
        # Apply threshold detection
        if not self.detector.photon_counting:
            states = np.minimum(states, 1)
        # Remove states which don't meet the herald requirements, and then
        # remove the herald modes
        if heralds:
            matches = np.ones(len(states), dtype=bool)
            for m, n in heralds.items():
                matches &= states[:, m] == n
            herald_modes = set(heralds)
            kept_modes = [
                i for i in range(states.shape[1]) if i not in herald_modes
            ]
            states = states[matches][:, kept_modes]
            probs = probs[matches]
        # Combine any states which have become equivalent with threshold
        # detection
        if not self.detector.photon_counting:
            pdist = combine_states(states, probs)
        else:
            pdist = ArrayDistribution(states, probs)
        # Check states meet min detection and post-selection criteria across
        # remaining modes
        valid = _post_selection_mask(pdist.states, post_select, min_detection)
        if valid is not None:
            pdist = ArrayDistribution(
                pdist.states[valid], pdist.probabilities[valid]
            )
        # Check some states are found
        if not len(pdist):
            raise SamplerError(
                "No output states compatible with provided post-selection/"
                "min-detection criteria."
            )
        # Then generate samples and return
        return SamplingResult(
            self._gen_samples_from_arrays(pdist, N, seed, normalize=True),
            self.data.input_state,
        )

    def _gen_samples_from_dist(
        self,
        distribution: dict[State, float],
        n_samples: int,
        seed: int | None,
        normalize: bool = False,
    ) -> dict[State, int]:
        """
        Takes a computed probability distribution and generates the request
        number of samples, returning this as a dictionary of states and counts.
        """
        states = list(distribution)
        probs = np.array(list(distribution.values()), dtype=float)
        order, counts = _sample_counts(probs, n_samples, seed, normalize)
        return {
            states[i]: c for i, c in zip(order.tolist(), counts, strict=True)
        }

    def _gen_samples_from_arrays(
        self,
        distribution: ArrayDistribution,
        n_samples: int,
        seed: int | None,
        normalize: bool = False,
    ) -> dict[State, int]:
        """
        Generates the requested number of samples from a distribution stored as
        arrays, returning a dictionary of the sampled states and their counts.
        States are only created for those which are sampled.
        """
        order, counts = _sample_counts(
            distribution.probabilities, n_samples, seed, normalize
        )
        return dict(zip(distribution.sample_states(order), counts, strict=True))


def _sample_counts(
    probs: NDArray[np.float64],
    n_samples: int,
    seed: int | None,
    normalize: bool,
) -> tuple[NDArray[np.intp], list[int]]:
    """
    Randomly samples positions from a set of probabilities, returning each
    position sampled, in the order they are first sampled, and the number of
    times each was sampled.
    """
    # Re-normalise distribution probabilities
    if normalize:
        probs = np.divide(probs, sequential_sum(probs))
    # Generate N random samples and then count each output
    rng = np.random.default_rng(process_random_seed(seed))
    samples = rng.choice(len(probs), p=probs, size=n_samples)
    # Count states and find where each was first sampled, as the results are
    # returned in this order
    counts = np.bincount(samples, minlength=len(probs))
    first = np.full(len(probs), n_samples)
    np.minimum.at(first, samples, np.arange(n_samples))
    sampled = np.flatnonzero(counts)
    order = sampled[np.argsort(first[sampled])]
    return order, counts[order].tolist()


def _post_selection_mask(
    states: NDArray[np.integer],
    post_select: PostSelectionType,
    min_detection: int,
) -> NDArray[np.bool_] | None:
    """
    Finds which states meet the min detection and post-selection criteria,
    returning None if all states are valid. Post-selection rules are checked
    across all states at once, and otherwise post-selection is applied to each
    state that meets the min detection criteria.
    """
    valid = None
    if min_detection > 0:
        valid = states.sum(axis=1, dtype=np.int64) >= min_detection
    if type(post_select) is DefaultPostSelection:
        return valid
    if valid is None:
        valid = np.ones(len(states), dtype=bool)
    if type(post_select) is PostSelection:
        for rule in post_select.rules:
            totals = states[:, list(rule.modes)].sum(axis=1, dtype=np.int64)
            valid &= np.isin(totals, rule.n_photons)
        return valid
    to_check = np.flatnonzero(valid)
    for i, state in zip(
        to_check.tolist(),
        states[to_check].astype(np.int64).tolist(),
        strict=True,
    ):
        valid[i] = post_select.validate(State(state))
    return valid


class _HeraldCache:
    """
    Used for reducing the number of repeated computations of states with
    heralded modes removed.
    """

    def __init__(self, herald_modes: list[int]) -> None:
        self.cache: dict[State, State] = {}
        self.herald_modes = list(herald_modes)

    def __getitem__(self, state: State) -> State:
        """
        Checks if a state is in the cache, otherwise removes the heralded modes.
        """
        if state not in self.cache:
            self.cache[state] = State(
                remove_heralds_from_state(state, self.herald_modes)
            )
        return self.cache[state]
