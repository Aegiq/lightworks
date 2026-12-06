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
Shared utilities for functions which are compiled with numba, including control
of the number of threads used by parallel calculations.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any, TypeVar, cast

import numba

from lightworks.__settings import settings

F = TypeVar("F", bound=Callable[..., Any])


def jit(parallel: bool = False) -> Callable[[F], F]:
    """
    Compiles a function with numba, caching the result to disk. Functions
    compiled with and without parallel must be defined separately, as these
    would otherwise share a cache entry.
    """
    return cast("Callable[[F], F]", numba.njit(cache=True, parallel=parallel))


def max_threads() -> int:
    """
    Finds the maximum number of threads which can be used by a calculation,
    as limited by the max_threads setting.
    """
    limit = settings.max_threads
    if limit == 1:
        return 1
    available: int = numba.config.NUMBA_NUM_THREADS  # type: ignore[attr-defined]
    return available if limit is None else min(limit, available)


@contextmanager
def thread_limit(n_threads: int) -> Generator[None]:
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
