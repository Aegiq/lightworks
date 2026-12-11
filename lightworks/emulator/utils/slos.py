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
Functions for calculating the amplitudes of all output states of a linear optic
circuit with the SLOS method.

The photons of the input are added one at a time, with the amplitude of each
state of k photons found from those of k - 1 photons as

    A(S) = sum_j sqrt(n_j) * U[j, i] * A(S - e_j)

where i is the mode of the added input photon, the sum is over each mode j
occupied in S, and S - e_j is S with a photon removed from mode j. The
normalisation of the input is included by dividing the column of U by sqrt(c)
when adding the c-th photon of a mode, so that the amplitudes remain normalised
throughout.

States are stored in descending lexicographic order of their photon numbers, so
that the position of a state is found from the number of ways W(r, L) in which
r photons can be placed in L modes. With r_q photons in the modes after mode q,
the position of S - e_j is that of S reduced by the sum over modes q < j of
W(r_q - 1, n_modes - q - 1). As r_q only changes at occupied modes, this sum is
found from a table of its cumulative values, so that only the occupied modes of
each state need to be visited. The states are stepped through in order, with
the occupied modes updated on each step, so no information on the states needs
to be stored.

The calculations are compiled with numba. As each state is found
independently, large calculations can be split across threads without changing
the result, with the number of these limited by the max_threads setting.
"""

from math import comb, sqrt

import numpy as np
from numba import prange
from numpy.typing import NDArray

from .jit import jit as _jit
from .jit import max_threads, thread_limit

# The number of states found by each thread at a time in parallel calculations.
CHUNK_SIZE = 2**12

# The minimum number of states, multiplied by the number of modes, in the
# largest set of states for multiple threads to be used. Below this, the time
# saved is small compared to that taken to create a probability distribution
# from the amplitudes, which threads still active after a parallel calculation
# can slow down.
PARALLEL_TERMS = 2**22


def output_amplitudes(
    unitary: NDArray[np.complex128], input_state: list[int]
) -> NDArray[np.complex128]:
    """
    Calculates the amplitude of every output state with the same number of
    photons as an input, for the provided unitary.

    Args:

        unitary (np.ndarray) : The unitary matrix of the system.

        input_state (list) : The number of photons input into each mode.

    Returns:

        np.ndarray : The amplitude of each output state, in the order given by
            fock_states.

    """
    n_modes = unitary.shape[0]
    n_photons = sum(input_state)
    # The column of the unitary for each input photon, including the
    # normalisation of the input as 1 / sqrt(c) for the c-th photon in a mode
    photons = [m for m, n in enumerate(input_state) for _ in range(n)]
    scales = [1 / sqrt(c) for n in input_state for c in range(1, n + 1)]
    columns = (
        np.asarray(unitary, dtype=complex).T[photons]
        * np.array(scales)[:, None]
    )
    counts = state_counts(n_modes, n_photons)
    args = (
        np.ascontiguousarray(columns.real),
        np.ascontiguousarray(columns.imag),
        counts,
        _offsets(counts),
        np.sqrt(np.arange(n_photons + 1, dtype=float)),
    )
    n_threads = max_threads()
    if n_threads > 1 and counts[n_photons, n_modes] * n_modes >= PARALLEL_TERMS:
        with thread_limit(n_threads):
            return _amplitudes_parallel(*args, CHUNK_SIZE)
    return _amplitudes_serial(*args)


def fock_states(n_modes: int, n_photons: int) -> NDArray[np.int64]:
    """
    Finds all states with a number of photons across a number of modes, in
    the order used for SLOS calculations.

    Args:

        n_modes (int) : The number of modes in each state.

        n_photons (int) : The total number of photons in each state.

    Returns:

        np.ndarray : The photon number in each mode, with one state per row.

    """
    counts = state_counts(n_modes, n_photons)
    states = np.empty((counts[n_photons, n_modes], n_modes), dtype=np.int64)
    _fill_states(states, n_photons)
    return states


def combined_probabilities(
    probabilities: NDArray[np.float64],
    n_modes: int,
    n_photons: int,
    n_measured: int,
    threshold: float,
) -> tuple[NDArray[np.integer], NDArray[np.float64]]:
    """
    Combines the probabilities of states with the same photon numbers in the
    first n_measured modes, excluding any probabilities which are not above a
    threshold.

    Args:

        probabilities (np.ndarray) : The probability of each state, in the
            order given by fock_states.

        n_modes (int) : The number of modes in each state.

        n_photons (int) : The total number of photons in each state.

        n_measured (int) : The number of modes which are measured.

        threshold (float) : The value probabilities must be above to be
            included.

    Returns:

        np.ndarray : The photon numbers of the measured modes for each
            combined state with a probability above the threshold, in the order
            these first occur, with one state per row.

        np.ndarray : The total probability of each of these states.

    """
    n_groups = _count_groups(
        probabilities, n_modes, n_photons, n_measured, threshold
    )
    dtype = np.uint8 if n_photons <= np.iinfo(np.uint8).max else np.int64
    states = np.empty((n_groups, n_measured), dtype=dtype)
    totals = np.empty(n_groups)
    _fill_groups(probabilities, n_modes, n_photons, threshold, states, totals)
    return states, totals


def state_counts(n_modes: int, n_photons: int) -> NDArray[np.int64]:
    """
    Finds the number of ways r photons can be placed in L modes, for r up to
    n_photons and L up to n_modes, as the element [r, L] of an array.
    """
    counts = np.zeros((n_photons + 1, n_modes + 1), dtype=np.int64)
    counts[0, 0] = 1
    for n_rem in range(n_photons + 1):
        for n_rem_modes in range(1, n_modes + 1):
            counts[n_rem, n_rem_modes] = comb(
                n_rem + n_rem_modes - 1, n_rem_modes - 1
            )
    return counts


def _offsets(counts: NDArray[np.int64]) -> NDArray[np.int64]:
    """
    Finds the sum of W(r - 1, n_modes - q - 1) over all modes q before mode j,
    as the element [r, j] of an array, where W are the provided counts. This is
    the change in position from removing a photon from mode j of a state, when
    there are r photons in mode j and above.
    """
    n_modes = counts.shape[1] - 1
    offsets = counts[:, n_modes - 1 : n_modes] - counts[:, n_modes - 1 :: -1]
    offsets[0] = 0
    return offsets


@_jit()
def _unrank(
    index: int,
    n_photons: int,
    counts: NDArray[np.int64],
    state: NDArray[np.int64],
) -> None:
    """Sets state to the state of n_photons at a position in the ordering."""
    n_modes = state.shape[0]
    remaining = n_photons
    for mode in range(n_modes - 1):
        n = remaining
        while index >= counts[remaining - n, n_modes - mode - 1]:
            index -= counts[remaining - n, n_modes - mode - 1]
            n -= 1
        state[mode] = n
        remaining -= n
    state[n_modes - 1] = remaining


@_jit()
def _advance(state: NDArray[np.int64]) -> int:
    """
    Changes state to the next state in the ordering, returning the first mode
    in which it has changed. This must not be called on the final state.
    """
    n_modes = state.shape[0]
    mode = n_modes - 2
    while state[mode] == 0:
        mode -= 1
    last = state[n_modes - 1]
    state[n_modes - 1] = 0
    state[mode] -= 1
    state[mode + 1] = last + 1
    return mode


@_jit()
def _advance_occupied(
    state: NDArray[np.int64], occupied: NDArray[np.int64], n_occupied: int
) -> int:
    """
    Changes state to the next state in the ordering, updating the first
    n_occupied elements of occupied, which contain the occupied modes in
    ascending order. Returns the new number of occupied modes. This must not
    be called on the final state.
    """
    n_modes = state.shape[0]
    last = state[n_modes - 1]
    if last:
        n_occupied -= 1
    mode = occupied[n_occupied - 1]
    state[n_modes - 1] = 0
    state[mode] -= 1
    if not state[mode]:
        n_occupied -= 1
    state[mode + 1] = last + 1
    occupied[n_occupied] = mode + 1
    return n_occupied + 1


@_jit()
def _add_photon(
    previous: NDArray[np.complex128],
    column_re: NDArray[np.float64],
    column_im: NDArray[np.float64],
    counts: NDArray[np.int64],
    offsets: NDArray[np.int64],
    roots: NDArray[np.float64],
    n_photons: int,
    start: int,
    stop: int,
    amplitudes: NDArray[np.complex128],
) -> None:
    """
    Finds the amplitudes of the states of n_photons at positions start to stop,
    from the amplitudes of states with one fewer photon and the column of the
    unitary for the added input photon.
    """
    n_modes = column_re.shape[0]
    state = np.empty(n_modes, dtype=np.int64)
    _unrank(start, n_photons, counts, state)
    occupied = np.empty(n_modes, dtype=np.int64)
    n_occupied = 0
    for mode in range(n_modes):
        if state[mode]:
            occupied[n_occupied] = mode
            n_occupied += 1
    for index in range(start, stop):
        total_re = 0.0
        total_im = 0.0
        position = index
        remaining = n_photons
        previous_mode = 0
        for i in range(n_occupied):
            mode = occupied[i]
            position -= (
                offsets[remaining, mode] - offsets[remaining, previous_mode]
            )
            n = state[mode]
            value = previous[position]
            value_re = roots[n] * value.real
            value_im = roots[n] * value.imag
            total_re += value_re * column_re[mode] - value_im * column_im[mode]
            total_im += value_re * column_im[mode] + value_im * column_re[mode]
            remaining -= n
            previous_mode = mode
        amplitudes[index] = complex(total_re, total_im)
        if index + 1 < stop:
            n_occupied = _advance_occupied(state, occupied, n_occupied)


@_jit()
def _amplitudes_serial(
    columns_re: NDArray[np.float64],
    columns_im: NDArray[np.float64],
    counts: NDArray[np.int64],
    offsets: NDArray[np.int64],
    roots: NDArray[np.float64],
) -> NDArray[np.complex128]:
    """Calculates the amplitude of all outputs on a single thread."""
    n_photons, n_modes = columns_re.shape
    amplitudes = np.ones(1, dtype=np.complex128)
    for k in range(1, n_photons + 1):
        n_states = counts[k, n_modes]
        new = np.empty(n_states, dtype=np.complex128)
        _add_photon(
            amplitudes,
            columns_re[k - 1],
            columns_im[k - 1],
            counts,
            offsets,
            roots,
            k,
            0,
            n_states,
            new,
        )
        amplitudes = new
    return amplitudes


@_jit(parallel=True)
def _amplitudes_parallel(
    columns_re: NDArray[np.float64],
    columns_im: NDArray[np.float64],
    counts: NDArray[np.int64],
    offsets: NDArray[np.int64],
    roots: NDArray[np.float64],
    chunk_size: int,
) -> NDArray[np.complex128]:
    """
    Calculates the amplitude of all outputs, with the states for each number
    of photons split across threads in chunks.
    """
    n_photons, n_modes = columns_re.shape
    amplitudes = np.ones(1, dtype=np.complex128)
    for k in range(1, n_photons + 1):
        n_states = counts[k, n_modes]
        new = np.empty(n_states, dtype=np.complex128)
        for chunk in prange((n_states + chunk_size - 1) // chunk_size):
            start = chunk * chunk_size
            _add_photon(
                amplitudes,
                columns_re[k - 1],
                columns_im[k - 1],
                counts,
                offsets,
                roots,
                k,
                start,
                min(start + chunk_size, n_states),
                new,
            )
        amplitudes = new
    return amplitudes


@_jit()
def _fill_states(states: NDArray[np.int64], n_photons: int) -> None:
    """Sets the rows of states to each state of n_photons in order."""
    n_states, n_modes = states.shape
    state = np.zeros(n_modes, dtype=np.int64)
    state[0] = n_photons
    for index in range(n_states):
        states[index] = state
        if index + 1 < n_states:
            _advance(state)


@_jit()
def _count_groups(
    probabilities: NDArray[np.float64],
    n_modes: int,
    n_photons: int,
    n_measured: int,
    threshold: float,
) -> int:
    """
    Counts the number of combined states, with the same photon numbers across
    the measured modes, which contain a probability above the threshold.
    """
    n_states = probabilities.shape[0]
    state = np.zeros(n_modes, dtype=np.int64)
    state[0] = n_photons
    n_groups = 0
    found = False
    for index in range(n_states):
        if not found and probabilities[index] > threshold:
            n_groups += 1
            found = True
        if index + 1 < n_states and _advance(state) < n_measured:
            found = False
    return n_groups


@_jit()
def _fill_groups(
    probabilities: NDArray[np.float64],
    n_modes: int,
    n_photons: int,
    threshold: float,
    states: NDArray[np.integer],
    totals: NDArray[np.float64],
) -> None:
    """
    Sets each row of states to the measured modes of a combined state, and the
    corresponding element of totals to its total probability.
    """
    n_states = probabilities.shape[0]
    n_measured = states.shape[1]
    state = np.zeros(n_modes, dtype=np.int64)
    state[0] = n_photons
    group = -1
    found = False
    for index in range(n_states):
        p = probabilities[index]
        if p > threshold:
            if found:
                totals[group] += p
            else:
                group += 1
                for mode in range(n_measured):
                    states[group, mode] = state[mode]
                totals[group] = p
                found = True
        if index + 1 < n_states and _advance(state) < n_measured:
            found = False
