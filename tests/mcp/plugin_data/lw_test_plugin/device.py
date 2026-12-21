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

"""Devices of the test extension."""

import lightworks

from .job import Job


class Device:
    """
    A test device.

    Args:

        name (str) : The name of the device.

    """

    def __init__(self, name: str) -> None:
        self.name = name

    def run(self, circuit: lightworks.PhotonicCircuit) -> Job:
        """
        Runs a circuit on the device.

        Args:

            circuit (PhotonicCircuit) : The circuit to run.

        Returns:

            Job : The submitted job.

        """
        del circuit
        return Job(self.name)


def connect(name: str) -> Device:
    """
    Connects to a test device.

    Args:

        name (str) : The name of the device.

    Returns:

        Device : The device.

    """
    return Device(name)
