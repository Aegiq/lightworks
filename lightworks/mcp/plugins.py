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
Discovery of installed extensions documented by the MCP server. An extension
registers its top-level package under an entry point, and is only read as
data: its package is one lightworks has already imported.
"""

from collections.abc import Collection, Iterable
from dataclasses import dataclass
from functools import cache
from importlib import metadata, resources
from importlib.metadata import EntryPoint
from importlib.resources.abc import Traversable
from types import ModuleType

import lightworks

ENTRY_POINT_GROUP = "lightworks.mcp"
GUIDES_DIRECTORY = "mcp_guides"


@dataclass(frozen=True, slots=True)
class Plugin:
    """
    An installed extension to document.

    Args:

        name (str) : The entry point name, which is the name the extension
            is bound to on lightworks.

        module (ModuleType) : The top-level package of the extension.

        version (str) : The version of the extension.

    """

    name: str
    module: ModuleType
    version: str

    @property
    def package(self) -> str:
        """The real import name of the extension."""
        return self.module.__name__

    @property
    def alias(self) -> str:
        """The name the extension is reached by through lightworks."""
        return f"lightworks.{self.name}"

    @property
    def guides(self) -> Traversable | None:
        """
        The directory of guides shipped by the extension, or None if it is
        not a package or has no such directory.
        """
        if not hasattr(self.module, "__path__"):
            return None
        directory = resources.files(self.module) / GUIDES_DIRECTORY
        return directory if directory.is_dir() else None


@dataclass(frozen=True, slots=True)
class PluginFailure:
    """
    An extension which registered an entry point but was not loaded.

    Args:

        name (str) : The entry point name.

        reason (str) : Why the extension was skipped.

    """

    name: str
    reason: str


@dataclass(frozen=True, slots=True)
class Discovery:
    """
    The result of looking for extensions.

    Args:

        plugins (tuple) : The extensions to document, sorted by name.

        failures (tuple) : The extensions that were skipped, sorted by name.

    """

    plugins: tuple[Plugin, ...]
    failures: tuple[PluginFailure, ...]


def _load(entry_point: EntryPoint, accepted: Collection[str]) -> Plugin | str:
    """
    Loads and validates the extension named by an entry point.

    Args:

        entry_point (EntryPoint) : The entry point.

        accepted (Collection) : The names of the extensions already loaded.

    Returns:

        Plugin | str : The extension, or the reason it cannot be used.

    """
    name = entry_point.name
    if not name.isidentifier() or name.startswith("_"):
        return "invalid name, it must be a public Python identifier"
    if name in accepted:
        return "duplicate of an extension that is already loaded"
    try:
        module: object = entry_point.load()
    except Exception as error:  # ruff: ignore[catch-exception-or-base-exception]
        return f"{type(error).__name__}: {error}"
    if not isinstance(module, ModuleType):
        return "the entry point must name a module"
    if module.__name__.partition(".")[0] == "lightworks":
        return "the module is part of lightworks"
    bound: object = vars(lightworks).get(name)
    if bound is not module:
        return f"not imported as lightworks.{name}"
    version = vars(module).get("__version__")
    if not isinstance(version, str):
        dist = entry_point.dist
        version = "unknown" if dist is None else dist.version
    return Plugin(name, module, version)


def discover(entry_points: Iterable[EntryPoint] | None = None) -> Discovery:
    """
    Finds the extensions to document. An extension which cannot be used is
    reported as a failure, and no error is raised for it.

    Args:

        entry_points (Iterable | None, optional) : The entry points to read.
            Defaults to those installed in the lightworks.mcp group.

    Returns:

        Discovery : The extensions found and those skipped.

    """
    if entry_points is None:
        entry_points = metadata.entry_points(group=ENTRY_POINT_GROUP)
    found: dict[str, Plugin] = {}
    failures: list[PluginFailure] = []
    for entry_point in entry_points:
        result = _load(entry_point, found)
        if isinstance(result, Plugin):
            found[result.name] = result
        else:
            failures.append(PluginFailure(entry_point.name, result))
    return Discovery(
        tuple(sorted(found.values(), key=lambda p: p.name)),
        tuple(sorted(failures, key=lambda f: f.name)),
    )


@cache
def get_discovery() -> Discovery:
    """
    Get the extensions installed in this environment, found on first use.

    Returns:

        Discovery : The cached result of discover.

    """
    return discover()
