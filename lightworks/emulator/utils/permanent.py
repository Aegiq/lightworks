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

where the sign of the first row is fixed as positive. The time taken in Python
is set by the number of numpy operations which are required, so these are
arranged to each act on as many values as possible. For a single matrix this is
many combinations of signs at once. For a set of matrices, the combinations are
instead stepped through in Gray code order, where only one row changes sign on
each step, with each step applied to all of the matrices at once.
"""

from functools import cache

import numpy as np
from numpy.typing import NDArray

# The number of rows of a single matrix for which all sign combinations are
# evaluated at once, with those of any further rows then stepped through in
# turn. This sets the size of the arrays used as 2^(BLOCK_ROWS - 1).
BLOCK_ROWS = 13

# The approximate number of matrix elements which are updated on each step when
# calculating the permanent of many matrices.
BLOCK_SIZE = 2**12

# Each Gray code step has a fixed cost, so stepping through these for many
# matrices together is only efficient when there are enough matrices to share
# this. Below a number which grows with the number of steps, up to this value,
# the permanent of each matrix is instead calculated individually.
MIN_MATRICES = 64


def permanent(matrix: NDArray[np.complex128]) -> complex:
    """
    Calculates the permanent of a square matrix. The time required for this
    doubles with each increase in the dimension of the matrix.

    Args:

        matrix (np.ndarray) : The matrix to find the permanent of.

    Returns:

        complex : The permanent of the matrix.

    """
    matrix = np.asarray(matrix, dtype=complex)
    n = matrix.shape[0]
    if matrix.shape != (n, n):
        raise ValueError("Matrix must be square to calculate the permanent.")
    # Smallest matrices are quickest to evaluate directly
    if n <= 3:
        return _small_permanent(matrix.tolist())
    # Find the sum over rows for each column in all sign combinations of the
    # first rows of the matrix, which is all that is required when it is small.
    # The dot method is used for products as this has the lowest fixed cost.
    signs, parity = _sign_combinations(min(n, BLOCK_ROWS))
    row_sums = matrix[:BLOCK_ROWS].T.dot(signs)
    if n <= BLOCK_ROWS:
        return np.multiply.reduce(row_sums, axis=0).dot(parity) / 2 ** (n - 1)
    # Otherwise step through all sign combinations of the remaining rows, with
    # the sum over these added to the values for each column in turn. This is
    # used to update a running product over the columns.
    rest = matrix[BLOCK_ROWS:]
    bits = np.arange(len(rest))
    product = np.empty(len(parity), dtype=complex)
    shifted = np.empty(len(parity), dtype=complex)
    total = 0
    for i in range(2 ** len(rest)):
        rest_signs = 1 - 2 * ((i >> bits) & 1)
        rest_sums = rest_signs.dot(rest).tolist()
        np.add(row_sums[0], rest_sums[0], out=product)
        for row_sum, rest_sum in zip(row_sums[1:], rest_sums[1:], strict=True):
            np.add(row_sum, rest_sum, out=shifted)
            np.multiply(product, shifted, out=product)
        # Include the product of the signs for the remaining rows
        total += rest_signs.prod() * product.dot(parity)
    return total / 2 ** (n - 1)


def permanents(matrices: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """
    Calculates the permanent of a set of square matrices of equal size. All
    matrices are processed together, which is significantly faster than finding
    the permanent of each individually.

    Args:

        matrices (np.ndarray) : The matrices to find the permanent of, this
            should have shape (N, n, n) for N matrices of dimension n.

    Returns:

        np.ndarray : The permanent of each of the N matrices.

    """
    matrices = np.asarray(matrices, dtype=complex)
    n_matrices, n = matrices.shape[:2]
    if matrices.shape != (n_matrices, n, n):
        raise ValueError("Matrices must be square to calculate the permanent.")
    if n == 0:
        return np.ones(n_matrices, dtype=complex)
    if n_matrices < min(2 ** (n - 2), MIN_MATRICES):
        return np.array([permanent(m) for m in matrices], dtype=complex)
    perms = np.empty(n_matrices, dtype=complex)
    # Matrices are processed in blocks to limit the size of the arrays used
    step = max(BLOCK_SIZE // n, 1)
    for start in range(0, n_matrices, step):
        # Rearrange so each row contains the values from all of the matrices
        rows = np.ascontiguousarray(
            matrices[start : start + step].transpose(1, 2, 0)
        )
        perms[start : start + step] = _gray_code_sum(rows.sum(axis=0), rows[1:])
    return perms / 2 ** (n - 1)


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


@cache
def _sign_combinations(
    n_rows: int,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """
    Finds all combinations of signs for a number of rows in which the first row
    is positive.

    Args:

        n_rows (int) : The number of rows to find the combinations for.

    Returns:

        np.ndarray : The sign of each row in each combination, with shape
            (n_rows, 2^(n_rows - 1)).

        np.ndarray : The product of the signs within each combination.

    """
    index = np.arange(2 ** (n_rows - 1))
    signs = np.ones((n_rows, len(index)), dtype=complex)
    signs[1:] -= 2 * ((index >> np.arange(n_rows - 1)[:, None]) & 1)
    return signs, signs.prod(axis=0)


def _gray_code_sum(
    row_sums: NDArray[np.complex128], rows: NDArray[np.complex128]
) -> NDArray[np.complex128]:
    """
    Sums the product of the column values over all sign combinations for a set
    of rows, with each term weighted by the product of the signs used. This is
    applied to N sets of values at once.

    Args:

        row_sums (np.ndarray) : The sum over rows for each column when all rows
            are positive, with shape (n, N). This is modified in place.

        rows (np.ndarray) : The rows which the sign is to be varied for, with
            shape (k, n, N) for k rows.

    Returns:

        np.ndarray : The calculated sum for each of the N sets.

    """
    total = np.multiply.reduce(row_sums, axis=0)
    doubled = 2 * rows
    gray = 0
    for i in range(1, 2 ** len(rows)):
        # Find which row changes sign on this step and the direction of this
        new_gray = i ^ (i >> 1)
        row = (gray ^ new_gray).bit_length() - 1
        if new_gray > gray:
            row_sums -= doubled[row]
        else:
            row_sums += doubled[row]
        gray = new_gray
        # The sign of the product then alternates between each step
        if i % 2:
            total -= np.multiply.reduce(row_sums, axis=0)
        else:
            total += np.multiply.reduce(row_sums, axis=0)
    return total
