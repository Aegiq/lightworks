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

from itertools import permutations
from math import factorial

import numpy as np
import pytest

from lightworks import random_permutation, random_unitary
from lightworks.emulator.utils import permanent as permanent_module
from lightworks.emulator.utils.permanent import permanent, permanents

# Matrix sizes to test, these include values either side of the default
# number of rows for which all sign combinations are evaluated at once.
SIZES = [1, 2, 3, 4, 7, 10, 13, 14, 15]


def random_matrix(n, seed, count=None):
    """
    Creates a random complex matrix of dimension n, or a set of these when a
    count is provided.
    """
    rng = np.random.default_rng(seed)
    shape = (n, n) if count is None else (count, n, n)
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def reference_permanent(matrix):
    """
    Calculates the permanent of a matrix directly from the definition of this,
    as a sum over all permutations of the columns.
    """
    n = len(matrix)
    rows = range(n)
    return sum(
        np.prod([matrix[i, p[i]] for i in rows]) for p in permutations(rows)
    )


def laplace_permanent(matrix):
    """
    Calculates the permanent of a matrix from an expansion along the first row,
    which uses the permanents of matrices which are one dimension smaller.
    """
    n = len(matrix)
    minors = [np.delete(matrix[1:], j, axis=1) for j in range(n)]
    return sum(matrix[0, j] * permanent(minors[j]) for j in range(n))


class TestPermanent:
    """
    Unit tests for calculation of the permanent of a single matrix.
    """

    @pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7])
    def test_against_definition(self, n):
        """
        Checks permanent is equivalent to that found directly from the
        definition of the permanent.
        """
        for seed in range(3):
            matrix = random_matrix(n, seed)
            assert permanent(matrix) == pytest.approx(
                reference_permanent(matrix)
            )

    def test_empty_matrix(self):
        """
        Checks permanent of a matrix with no elements is 1.
        """
        assert permanent(np.zeros((0, 0), dtype=complex)) == 1

    @pytest.mark.parametrize("n", SIZES)
    def test_all_ones(self, n):
        """
        Checks permanent of a matrix where all elements are 1 is n factorial.
        """
        value = permanent(np.ones((n, n), dtype=complex))
        assert value == pytest.approx(factorial(n))

    @pytest.mark.parametrize("n", SIZES)
    def test_identity(self, n):
        """
        Checks permanent of the identity matrix is 1.
        """
        assert permanent(np.identity(n, dtype=complex)) == pytest.approx(1)

    @pytest.mark.parametrize("n", SIZES)
    def test_permutation(self, n):
        """
        Checks permanent of a permutation matrix is 1.
        """
        assert permanent(random_permutation(n, seed=n)) == pytest.approx(1)

    @pytest.mark.parametrize("n", SIZES)
    def test_triangular(self, n):
        """
        Checks permanent of a triangular matrix is the product of the diagonal
        elements.
        """
        matrix = np.triu(random_matrix(n, 5))
        assert permanent(matrix) == pytest.approx(np.prod(np.diag(matrix)))

    @pytest.mark.parametrize("n", SIZES)
    def test_zero_row(self, n):
        """
        Checks permanent is 0 when one row of the matrix is all zeros.
        """
        matrix = random_matrix(n, 6)
        # Use a tolerance relative to the value before the row is removed
        tolerance = 1e-10 * abs(permanent(matrix))
        matrix[n // 2] = 0
        assert permanent(matrix) == pytest.approx(0, abs=tolerance)

    @pytest.mark.parametrize("n", SIZES)
    def test_transpose(self, n):
        """
        Checks permanent is unchanged for the transpose of a matrix.
        """
        matrix = random_unitary(n, seed=3)
        assert permanent(matrix) == pytest.approx(permanent(matrix.T))

    @pytest.mark.parametrize("n", SIZES)
    def test_row_scaling(self, n):
        """
        Checks permanent is scaled by a value when one row of the matrix is
        multiplied by it.
        """
        matrix = random_unitary(n, seed=4)
        scaled = matrix.copy()
        scaled[n - 1] *= 2 - 3j
        assert permanent(scaled) == pytest.approx((2 - 3j) * permanent(matrix))

    @pytest.mark.parametrize("n", [4, 5, 8, 11, 13, 14, 15])
    def test_laplace_expansion(self, n):
        """
        Checks permanent is equivalent to that found from an expansion along
        the first row of the matrix. For the larger values this compares the
        different methods used depending on the size of a matrix.
        """
        matrix = random_matrix(n, 7)
        assert permanent(matrix) == pytest.approx(laplace_permanent(matrix))

    @pytest.mark.parametrize(("n1", "n2"), [(2, 3), (5, 6), (7, 7), (6, 9)])
    def test_block_diagonal(self, n1, n2):
        """
        Checks permanent of a block diagonal matrix is the product of the
        permanents of the blocks.
        """
        block1, block2 = random_matrix(n1, 8), random_matrix(n2, 9)
        matrix = np.zeros((n1 + n2, n1 + n2), dtype=complex)
        matrix[:n1, :n1] = block1
        matrix[n1:, n1:] = block2
        expected = reference_permanent(block1) * laplace_permanent(block2)
        assert permanent(matrix) == pytest.approx(expected)

    @pytest.mark.parametrize("n", [5, 7, 9, 12])
    @pytest.mark.parametrize("block_rows", [2, 4, 5])
    def test_block_rows(self, n, block_rows, monkeypatch):
        """
        Checks permanent is independent of the number of rows for which all
        sign combinations are evaluated at once.
        """
        matrix = random_matrix(n, 10)
        expected = permanent(matrix)
        monkeypatch.setattr(permanent_module, "BLOCK_ROWS", block_rows)
        assert permanent(matrix) == pytest.approx(expected)

    @pytest.mark.parametrize("n", [2, 3, 5, 14])
    def test_real_matrix(self, n):
        """
        Checks permanent can be calculated for a matrix of real values.
        """
        matrix = random_matrix(n, 11).real
        expected = permanent(matrix.astype(complex))
        assert permanent(matrix) == pytest.approx(expected)
        assert permanent(matrix.tolist()) == pytest.approx(expected)

    @pytest.mark.parametrize("n", [3, 6, 14])
    def test_matrix_unmodified(self, n):
        """
        Checks the provided matrix is not altered by the calculation.
        """
        matrix = random_matrix(n, 12)
        original = matrix.copy()
        permanent(matrix)
        assert (matrix == original).all()

    @pytest.mark.parametrize("shape", [(3, 4), (4, 3), (5,), (2, 2, 2)])
    def test_not_square(self, shape):
        """
        Checks an error is raised if the provided matrix is not square.
        """
        with pytest.raises(ValueError, match="square"):
            permanent(np.ones(shape, dtype=complex))


class TestPermanents:
    """
    Unit tests for calculation of the permanent of many matrices at once.
    """

    @pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
    @pytest.mark.parametrize("count", [1, 7, 150])
    def test_against_definition(self, n, count):
        """
        Checks permanents are equivalent to those found directly from the
        definition of the permanent.
        """
        matrices = random_matrix(n, n, count)
        calculated = permanents(matrices)
        assert calculated.shape == (count,)
        assert calculated == pytest.approx(
            [reference_permanent(m) for m in matrices[:20]]
            if count < 20
            else [permanent(m) for m in matrices]
        )

    @pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 8, 11])
    @pytest.mark.parametrize("count", [1, 2, 5, 20, 70, 300])
    def test_single_equivalence(self, n, count):
        """
        Checks permanents are equivalent to those calculated for each matrix
        individually, for a range of sizes which covers matrices being
        processed both together and individually.
        """
        matrices = random_matrix(n, 100 * n + count, count)
        assert permanents(matrices) == pytest.approx(
            [permanent(m) for m in matrices]
        )

    @pytest.mark.parametrize("n", [2, 4, 6, 9])
    @pytest.mark.parametrize("min_matrices", [0, 10**6])
    def test_method_equivalence(self, n, min_matrices, monkeypatch):
        """
        Checks permanents are equivalent when matrices are forced to either be
        processed together or individually.
        """
        matrices = random_matrix(n, 13, 40)
        expected = [laplace_permanent(m) for m in matrices]
        monkeypatch.setattr(permanent_module, "MIN_MATRICES", min_matrices)
        assert permanents(matrices) == pytest.approx(expected)

    @pytest.mark.parametrize("n", [1, 2, 3, 5])
    @pytest.mark.parametrize("block_size", [1, 16, 100])
    def test_block_size(self, n, block_size, monkeypatch):
        """
        Checks permanents are independent of the number of matrices which are
        processed in each block.
        """
        matrices = random_matrix(n, 14, 250)
        expected = permanents(matrices)
        monkeypatch.setattr(permanent_module, "BLOCK_SIZE", block_size)
        assert permanents(matrices) == pytest.approx(expected)

    def test_all_ones(self):
        """
        Checks permanents of matrices where all elements are 1 is n factorial.
        """
        assert permanents(np.ones((100, 5, 5), dtype=complex)) == pytest.approx(
            [factorial(5)] * 100
        )

    @pytest.mark.parametrize("count", [0, 1, 10])
    def test_empty_matrices(self, count):
        """
        Checks permanents of matrices with no elements are all 1.
        """
        calculated = permanents(np.zeros((count, 0, 0), dtype=complex))
        assert calculated.tolist() == [1] * count

    @pytest.mark.parametrize("n", [1, 3, 5])
    def test_no_matrices(self, n):
        """
        Checks an empty array is returned when no matrices are provided.
        """
        assert permanents(np.zeros((0, n, n), dtype=complex)).shape == (0,)

    @pytest.mark.parametrize("count", [3, 200])
    def test_real_matrices(self, count):
        """
        Checks permanents can be calculated for matrices of real values.
        """
        matrices = random_matrix(4, 15, count).real
        assert permanents(matrices) == pytest.approx(
            permanents(matrices.astype(complex))
        )

    @pytest.mark.parametrize("count", [3, 200])
    def test_non_contiguous(self, count):
        """
        Checks permanents are correct when the provided array is a view which
        is not contiguous in memory.
        """
        matrices = random_matrix(4, 16, count)
        view = matrices.transpose(0, 2, 1)[::2]
        assert permanents(view) == pytest.approx(
            permanents(np.ascontiguousarray(view))
        )

    @pytest.mark.parametrize("count", [3, 200])
    def test_matrices_unmodified(self, count):
        """
        Checks the provided matrices are not altered by the calculation.
        """
        matrices = random_matrix(5, 17, count)
        original = matrices.copy()
        permanents(matrices)
        assert (matrices == original).all()

    @pytest.mark.parametrize("shape", [(5, 3, 4), (4, 4), (2, 3, 3, 3)])
    def test_not_square(self, shape):
        """
        Checks an error is raised if the provided matrices are not square.
        """
        with pytest.raises(ValueError, match="square"):
            permanents(np.ones(shape, dtype=complex))
