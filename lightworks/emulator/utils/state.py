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

"""
Script to store various useful functions for the simulation aspect of the code.
"""


def fock_basis(n_modes: int, n_photons: int) -> list[list[int]]:
    """Returns the Fock basis for n photons in N modes."""
    if n_modes < 1:
        raise ValueError("Number of modes must be at least 1.")
    if n_modes == 1:
        return [[n_photons]]
    # The basis is built up one mode at a time, where by_total[t] contains all
    # states with t photons across the modes which have been added so far.
    last = [[n] for n in range(n_photons + 1)]
    by_total = [[[t]] for t in range(n_photons + 1)]
    for _ in range(n_modes - 2):
        by_total = [
            [s + last[n] for n in range(t + 1) for s in by_total[t - n]]
            for t in range(n_photons + 1)
        ]
    # Only the target photon number is then required for the final mode
    return [
        s + last[n]
        for n in range(n_photons + 1)
        for s in by_total[n_photons - n]
    ]


def annotated_state_to_string(state: list[list[int]]) -> str:
    """Converts the provided annotated state to a string with ket notation."""
    string = "|"
    for s in state:
        if len(s) > 0:
            string += str(len(s)) + ":("
            for label in s:
                string += str(label) + ","
            string = string[:-1] + "),"
        else:
            string += "0,"
    return string[:-1] + ">"
