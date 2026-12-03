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
Benchmarks for calculation of the permanent of a matrix.

The permanent of a sub-matrix of the circuit unitary is required for every
probability amplitude found by the permanent backend, with the dimension of
this equal to the number of photons. The time for a single matrix doubles with
each additional photon, so this is measured across a range of sizes, alongside
the calculation of many smaller permanents at once, as used when finding a
probability distribution.
"""

import numpy as np
import pytest

from lightworks import random_unitary
from lightworks.emulator.utils.permanent import permanent, permanents


@pytest.fixture(autouse=True)
def benchmark_group(benchmark) -> None:
    """Assigns all benchmarks in this module to a common group."""
    benchmark.group = "permanent"


@pytest.mark.parametrize("n", [2, 4, 8, 12, 16, 20])
def test_permanent(benchmark, n) -> None:
    """Time calculation of the permanent of a single n x n matrix."""
    matrix = np.ascontiguousarray(random_unitary(2 * n, seed=1)[:n, :n])
    benchmark(lambda: permanent(matrix))


@pytest.mark.parametrize(
    ("n", "count"),
    [(2, 1000), (4, 1000), (6, 1000), (8, 1000), (8, 10)],
    ids=["2x2-1000", "4x4-1000", "6x6-1000", "8x8-1000", "8x8-10"],
)
def test_permanents(benchmark, n, count) -> None:
    """
    Time calculation of the permanents of a set of n x n matrices.

    This includes a small number of matrices, for which the permanents are
    found individually rather than all together.
    """
    rng = np.random.default_rng(1)
    matrices = rng.normal(size=(count, n, n)) + 1j * rng.normal(
        size=(count, n, n)
    )
    benchmark(lambda: permanents(matrices))
