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
Functions for calculating the permanent of a matrix.

These use the Balasubramanian-Bax-Franklin-Glynn (BBFG) formula, in which the
permanent of an n x n matrix A is found from a sum over all combinations of
signs d which can be assigned to the rows of the matrix

    perm(A) = 2^(1-n) * sum_d [ prod_i d_i * prod_j ( sum_i d_i * A_ij ) ]

where the sign of the first row is fixed as positive. The combinations are
stepped through in Gray code order, where only one row changes sign on each
step, so the sum over rows can be updated instead of recalculated.

The calculations are compiled with numba. So that these can be vectorised, each
step is applied to many values at once, either to a set of sign combinations of
a single matrix or to the same combination across a set of matrices. Large
calculations are split across threads, with the number of these limited by the
max_threads setting. The work is always divided in the same way, so the results
do not depend on the number of threads used.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any, TypeVar, cast

import numba
import numpy as np
from numba import prange
from numpy.typing import NDArray

from lightworks.__settings import settings

# The number of rows, after the first, for which all sign combinations are
# evaluated together when calculating the permanent of a single matrix. The
# combinations of any further rows are then stepped through in turn.
COMBINATION_ROWS = 6

# Matrices up to this dimension are processed in blocks of BLOCK_SIZE when
# calculating many permanents, with each step applied to all matrices in the
# block at once. Larger matrices are calculated individually.
MAX_BLOCK_DIMENSION = 8
BLOCK_SIZE = 64

# The number of parts the calculation for a single matrix is divided into when
# it is large enough for this, which allows it to be split across threads.
CHUNKS = 64

# The minimum number of terms in a calculation, as n * 2^(n-1) for each n x n
# matrix, for multiple threads to be used.
PARALLEL_TERMS = 2**16

F = TypeVar("F", bound=Callable[..., Any])


def _jit(parallel: bool = False) -> Callable[[F], F]:
    """
    Compiles a function with numba, caching the result to disk. Functions
    compiled with and without parallel must be defined separately, as these
    would otherwise share a cache entry.
    """
    return cast("Callable[[F], F]", numba.njit(cache=True, parallel=parallel))


def permanent(matrix: NDArray[np.complex128]) -> complex:
    """
    Calculates the permanent of a square matrix. The time required for this
    doubles with each increase in the dimension of the matrix.

    Args:

        matrix (np.ndarray) : The matrix to find the permanent of.

    Returns:

        complex : The permanent of the matrix.

    """
    matrix = np.ascontiguousarray(matrix, dtype=complex)
    n = matrix.shape[0]
    if matrix.shape != (n, n):
        raise ValueError("Matrix must be square to calculate the permanent.")
    # Smallest matrices are quickest to evaluate directly in Python
    if n <= 3:
        return _small_permanent(matrix.tolist())
    n_rows = min(n - 1, COMBINATION_ROWS)
    n_chunks = min(2 ** (n - 1 - n_rows), CHUNKS)
    n_threads = _n_threads(n * 2 ** (n - 1))
    if n_threads > 1 and n_chunks > 1:
        with _thread_limit(n_threads):
            return complex(_permanent_parallel(matrix, n_rows, n_chunks))
    return complex(_permanent_serial(matrix, n_rows, n_chunks))


def permanents(matrices: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """
    Calculates the permanent of a set of square matrices of equal size. This is
    significantly faster than finding the permanent of each individually.

    Args:

        matrices (np.ndarray) : The matrices to find the permanent of, this
            should have shape (N, n, n) for N matrices of dimension n.

    Returns:

        np.ndarray : The permanent of each of the N matrices.

    """
    matrices = np.ascontiguousarray(matrices, dtype=complex)
    n_matrices, n = matrices.shape[:2]
    if matrices.shape != (n_matrices, n, n):
        raise ValueError("Matrices must be square to calculate the permanent.")
    perms = np.ones(n_matrices, dtype=complex)
    if n == 0 or n_matrices == 0:
        return perms
    n_threads = _n_threads(n_matrices * n * 2 ** (n - 1))
    kernel: Callable[
        [NDArray[np.complex128], NDArray[np.complex128], int], None
    ]
    if n <= MAX_BLOCK_DIMENSION:
        kernel = _blocks_parallel if n_threads > 1 else _blocks_serial
        size = BLOCK_SIZE
    else:
        kernel = _each_parallel if n_threads > 1 else _each_serial
        size = min(n - 1, COMBINATION_ROWS)
    if n_threads > 1:
        with _thread_limit(n_threads):
            kernel(matrices, perms, size)
    else:
        kernel(matrices, perms, size)
    return perms


def _n_threads(n_terms: int) -> int:
    """
    Finds the number of threads to use for a calculation with the provided
    number of terms, which is limited by the max_threads setting.
    """
    limit = settings.max_threads
    if limit == 1 or n_terms < PARALLEL_TERMS:
        return 1
    available: int = numba.config.NUMBA_NUM_THREADS  # type: ignore[attr-defined]
    return available if limit is None else min(limit, available)


@contextmanager
def _thread_limit(n_threads: int) -> Generator[None]:
    """
    Sets the number of threads used by numba, restoring the previous value
    once complete.
    """
    previous = numba.get_num_threads()
    numba.set_num_threads(n_threads)
    try:
        yield
    finally:
        numba.set_num_threads(previous)


def _small_permanent(matrix: list[list[complex]]) -> complex:
    """
    Calculates the permanent of a matrix with a dimension of 3 or less from
    the explicit expression for this.
    """
    if not matrix:
        return 1
    if len(matrix) == 1:
        return matrix[0][0]
    if len(matrix) == 2:
        (a, b), (c, d) = matrix
        return a * d + b * c
    (a, b, c), (d, e, f), (g, h, i) = matrix
    return a * (e * i + f * h) + b * (d * i + f * g) + c * (d * h + e * g)


# Calculation for individual matrices, vectorised across sign combinations


@_jit()
def _row_combinations(
    matrix: NDArray[np.complex128], n_rows: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Finds the sum over rows for each column of a matrix, for all combinations
    of signs of rows 1 to n_rows, with all other rows positive.

    Returns:

        np.ndarray : The real part of the sums, with shape (n, 2^n_rows).

        np.ndarray : The imaginary part of the sums.

        np.ndarray : The product of the signs in each combination.

    """
    n = matrix.shape[0]
    size = 1 << n_rows
    sums_re = np.empty((n, size))
    sums_im = np.empty((n, size))
    parity = np.empty(size)
    for j in range(n):
        total = 0j
        for i in range(n):
            total += matrix[i, j]
        sums_re[j, 0] = total.real
        sums_im[j, 0] = total.imag
    parity[0] = 1.0
    # Each row doubles the number of combinations, with the new combinations
    # having the sign of that row reversed.
    half = 1
    for row in range(1, n_rows + 1):
        for j in range(n):
            change_re = 2.0 * matrix[row, j].real
            change_im = 2.0 * matrix[row, j].imag
            for c in range(half):
                sums_re[j, half + c] = sums_re[j, c] - change_re
                sums_im[j, half + c] = sums_im[j, c] - change_im
        for c in range(half):
            parity[half + c] = -parity[c]
        half *= 2
    return sums_re, sums_im, parity


@_jit()
def _gray_code_steps(
    matrix: NDArray[np.complex128],
    sums_re: NDArray[np.float64],
    sums_im: NDArray[np.float64],
    parity: NDArray[np.float64],
    start: int,
    stop: int,
) -> complex:
    """
    Sums the terms of the BBFG formula for Gray code steps start to stop over
    the sign combinations of the remaining rows of a matrix, where each step
    includes all of the sign combinations from _row_combinations.
    """
    n = matrix.shape[0]
    size = sums_re.shape[1]
    # Find the index of the first of the remaining rows, as size is 2^first-1
    first = 1
    while (1 << (first - 1)) < size:
        first += 1
    shift_re = np.zeros(n)
    shift_im = np.zeros(n)
    product_re = np.empty(size)
    product_im = np.empty(size)
    total_re = np.zeros(size)
    total_im = np.zeros(size)
    # Find the change to the column sums for the starting combination
    gray = start ^ (start >> 1)
    bit = 0
    while gray >> bit:
        if (gray >> bit) & 1:
            for j in range(n):
                shift_re[j] -= 2.0 * matrix[first + bit, j].real
                shift_im[j] -= 2.0 * matrix[first + bit, j].imag
        bit += 1
    for step in range(start, stop):
        # Update the sums for the row which changes sign on this step
        if step > start:
            bit = 0
            while not (step >> bit) & 1:
                bit += 1
            change = -2.0 if ((step ^ (step >> 1)) >> bit) & 1 else 2.0
            for j in range(n):
                shift_re[j] += change * matrix[first + bit, j].real
                shift_im[j] += change * matrix[first + bit, j].imag
        # Find the product over columns for all combinations at once
        for c in range(size):
            product_re[c] = sums_re[0, c] + shift_re[0]
            product_im[c] = sums_im[0, c] + shift_im[0]
        for j in range(1, n):
            column_re = shift_re[j]
            column_im = shift_im[j]
            for c in range(size):
                x_re = sums_re[j, c] + column_re
                x_im = sums_im[j, c] + column_im
                p_re = product_re[c]
                p_im = product_im[c]
                product_re[c] = p_re * x_re - p_im * x_im
                product_im[c] = p_re * x_im + p_im * x_re
        # The sign of the remaining rows alternates between each step
        if step % 2:
            for c in range(size):
                total_re[c] -= product_re[c]
                total_im[c] -= product_im[c]
        else:
            for c in range(size):
                total_re[c] += product_re[c]
                total_im[c] += product_im[c]
    result_re = 0.0
    result_im = 0.0
    for c in range(size):
        result_re += parity[c] * total_re[c]
        result_im += parity[c] * total_im[c]
    return complex(result_re, result_im)


@_jit()
def _permanent_serial(
    matrix: NDArray[np.complex128], n_rows: int, n_chunks: int
) -> complex:
    """Calculates the permanent of a matrix on a single thread."""
    n = matrix.shape[0]
    sums_re, sums_im, parity = _row_combinations(matrix, n_rows)
    per_chunk = (1 << (n - 1 - n_rows)) // n_chunks
    total = 0j
    for chunk in range(n_chunks):
        total += _gray_code_steps(
            matrix,
            sums_re,
            sums_im,
            parity,
            chunk * per_chunk,
            (chunk + 1) * per_chunk,
        )
    return total / 2.0 ** (n - 1)


@_jit(parallel=True)
def _permanent_parallel(
    matrix: NDArray[np.complex128], n_rows: int, n_chunks: int
) -> complex:
    """
    Calculates the permanent of a matrix, with the chunks of the calculation
    split across threads. Chunks are combined in the same order as in
    _permanent_serial, so the two give identical results.
    """
    n = matrix.shape[0]
    sums_re, sums_im, parity = _row_combinations(matrix, n_rows)
    per_chunk = (1 << (n - 1 - n_rows)) // n_chunks
    partial = np.empty(n_chunks, dtype=np.complex128)
    for chunk in prange(n_chunks):
        partial[chunk] = _gray_code_steps(
            matrix,
            sums_re,
            sums_im,
            parity,
            chunk * per_chunk,
            (chunk + 1) * per_chunk,
        )
    total = 0j
    for chunk in range(n_chunks):
        total += partial[chunk]
    return total / 2.0 ** (n - 1)


# Calculation for many larger matrices, where each is found individually


@_jit()
def _each(
    matrices: NDArray[np.complex128],
    perms: NDArray[np.complex128],
    n_rows: int,
    start: int,
    stop: int,
) -> None:
    """Calculates the permanents of matrices start to stop individually."""
    n = matrices.shape[1]
    steps = 1 << (n - 1 - n_rows)
    for m in range(start, stop):
        sums_re, sums_im, parity = _row_combinations(matrices[m], n_rows)
        total = _gray_code_steps(
            matrices[m], sums_re, sums_im, parity, 0, steps
        )
        perms[m] = total / 2.0 ** (n - 1)


@_jit()
def _each_serial(
    matrices: NDArray[np.complex128],
    perms: NDArray[np.complex128],
    n_rows: int,
) -> None:
    """Calculates the permanent of each matrix on a single thread."""
    _each(matrices, perms, n_rows, 0, matrices.shape[0])


@_jit(parallel=True)
def _each_parallel(
    matrices: NDArray[np.complex128],
    perms: NDArray[np.complex128],
    n_rows: int,
) -> None:
    """Calculates the permanent of each matrix, split across threads."""
    n_matrices = matrices.shape[0]
    for group in prange((n_matrices + 15) // 16):
        start = 16 * group
        _each(matrices, perms, n_rows, start, min(start + 16, n_matrices))


# Calculation for many smaller matrices, which are processed in blocks


@_jit()
def _block(
    matrices: NDArray[np.complex128],
    perms: NDArray[np.complex128],
    start: int,
    stop: int,
) -> None:
    """
    Calculates the permanents of matrices start to stop, applying each step to
    all of the matrices at once.
    """
    n = matrices.shape[1]
    size = stop - start
    # Rearrange so that values from all of the matrices are contiguous
    values_re = np.empty((n, n, size))
    values_im = np.empty((n, n, size))
    for i in range(n):
        for j in range(n):
            for m in range(size):
                value = matrices[start + m, i, j]
                values_re[i, j, m] = value.real
                values_im[i, j, m] = value.imag
    sums_re = np.zeros((n, size))
    sums_im = np.zeros((n, size))
    for i in range(n):
        for j in range(n):
            for m in range(size):
                sums_re[j, m] += values_re[i, j, m]
                sums_im[j, m] += values_im[i, j, m]
    product_re = np.empty(size)
    product_im = np.empty(size)
    total_re = np.zeros(size)
    total_im = np.zeros(size)
    for step in range(1 << (n - 1)):
        # Update the sums for the row which changes sign on this step
        if step:
            bit = 0
            while not (step >> bit) & 1:
                bit += 1
            change = -2.0 if ((step ^ (step >> 1)) >> bit) & 1 else 2.0
            for j in range(n):
                for m in range(size):
                    sums_re[j, m] += change * values_re[bit + 1, j, m]
                    sums_im[j, m] += change * values_im[bit + 1, j, m]
        for m in range(size):
            product_re[m] = sums_re[0, m]
            product_im[m] = sums_im[0, m]
        for j in range(1, n):
            for m in range(size):
                p_re = product_re[m]
                p_im = product_im[m]
                product_re[m] = p_re * sums_re[j, m] - p_im * sums_im[j, m]
                product_im[m] = p_re * sums_im[j, m] + p_im * sums_re[j, m]
        # The sign of the product alternates between each step
        if step % 2:
            for m in range(size):
                total_re[m] -= product_re[m]
                total_im[m] -= product_im[m]
        else:
            for m in range(size):
                total_re[m] += product_re[m]
                total_im[m] += product_im[m]
    scale = 1 / 2.0 ** (n - 1)
    for m in range(size):
        perms[start + m] = complex(total_re[m] * scale, total_im[m] * scale)


@_jit()
def _blocks_serial(
    matrices: NDArray[np.complex128],
    perms: NDArray[np.complex128],
    block_size: int,
) -> None:
    """Calculates the permanents for all blocks on a single thread."""
    n_matrices = matrices.shape[0]
    for start in range(0, n_matrices, block_size):
        _block(matrices, perms, start, min(start + block_size, n_matrices))


@_jit(parallel=True)
def _blocks_parallel(
    matrices: NDArray[np.complex128],
    perms: NDArray[np.complex128],
    block_size: int,
) -> None:
    """Calculates the permanents for all blocks, split across threads."""
    n_matrices = matrices.shape[0]
    for group in prange((n_matrices + block_size - 1) // block_size):
        start = group * block_size
        _block(matrices, perms, start, min(start + block_size, n_matrices))
