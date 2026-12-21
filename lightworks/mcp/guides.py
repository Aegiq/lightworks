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
Loading of the Markdown guides shipped with the MCP server and with the
extensions it documents.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from importlib import resources
from importlib.resources.abc import Traversable

from lightworks.mcp import plugins as _plugins
from lightworks.mcp.plugins import Plugin

_OPEN_FENCE = re.compile(r"^(`{3,})([^`]*)$")
_CLOSE_FENCE = re.compile(r"^(`{3,})\s*$")
_SEPARATORS = re.compile(r"[\s_-]+")


@dataclass(frozen=True, slots=True)
class Guide:
    """
    A single guide document.

    Args:

        name (str) : The guide name, taken from the file stem. The guide of
            an extension is prefixed by the extension name, e.g.
            remote/submitting-jobs.

        title (str) : The guide title.

        summary (str) : A one line summary of the guide.

        order (int) : The position of the guide in listings.

        requires (tuple) : Optional dependencies needed to run the examples.

        content (str) : The Markdown body, with front matter removed.

    """

    name: str
    title: str
    summary: str
    order: int
    requires: tuple[str, ...]
    content: str


def _parse(name: str, text: str) -> Guide:
    """
    Parses the text of a guide file into a Guide.

    Args:

        name (str) : The guide name.

        text (str) : The full file text, including front matter.

    Returns:

        Guide : The parsed guide.

    """
    lines = text.replace("\r\n", "\n").split("\n")
    meta: dict[str, str] = {}
    body_start = 0
    if lines and lines[0].strip() == "---":
        for i, line in enumerate(lines[1:], start=1):
            if line.strip() == "---":
                body_start = i + 1
                break
            key, _, value = line.partition(":")
            meta[key.strip().lower()] = value.strip()
    requires = tuple(
        item.strip()
        for item in meta.get("requires", "").split(",")
        if item.strip()
    )
    return Guide(
        name=name,
        title=meta.get("title", name),
        summary=meta.get("summary", ""),
        order=int(meta.get("order", "0")),
        requires=requires,
        content="\n".join(lines[body_start:]),
    )


def _files(directory: Traversable) -> list[Traversable]:
    """
    Finds the guide files in a directory.

    Args:

        directory (Traversable) : The directory.

    Returns:

        list : The Markdown files directly inside the directory.

    """
    return [path for path in directory.iterdir() if path.name.endswith(".md")]


def _read(path: Traversable, prefix: str) -> Guide:
    """
    Reads a guide file.

    Args:

        path (Traversable) : The guide file.

        prefix (str) : Text placed before the file stem to name the guide.

    Returns:

        Guide : The parsed guide.

    """
    name = f"{prefix}{path.name.removesuffix('.md')}"
    return _parse(name, path.read_text(encoding="utf-8"))


def _ordered(guides: Iterable[Guide]) -> list[Guide]:
    """
    Sorts guides for listing.

    Args:

        guides (Iterable) : The guides.

    Returns:

        list : The guides, sorted by order and then name.

    """
    return sorted(guides, key=lambda g: (g.order, g.name))


def load_guides(directory: Traversable, prefix: str = "") -> list[Guide]:
    """
    Loads every guide in a directory. An extension can use this in its own
    tests to check the guides it ships.

    Args:

        directory (Traversable) : The directory holding the guide files.

        prefix (str, optional) : Text placed before each file stem to name
            the guide, such as 'remote/' for the guides of an extension.

    Returns:

        list : The guides, sorted by order and then name.

    Raises:

        ValueError : If a guide cannot be decoded or parsed.

    """
    return _ordered(_read(path, prefix) for path in _files(directory))


def _plugin_guides(plugin: Plugin) -> list[Guide]:
    """
    Loads the guides shipped by an extension, skipping any guide that cannot
    be read or parsed.

    Args:

        plugin (Plugin) : The extension.

    Returns:

        list : The guides, named with the extension name as a prefix and
            sorted by order and then name.

    """
    directory = plugin.guides
    guides: list[Guide] = []
    for path in [] if directory is None else _files(directory):
        try:
            guides.append(_read(path, f"{plugin.name}/"))
        except (ValueError, OSError):
            continue
    return _ordered(guides)


def list_guides(plugins: Sequence[Plugin] | None = None) -> list[Guide]:
    """
    Loads all available guides.

    Args:

        plugins (Sequence | None, optional) : The extensions to include the
            guides of. Defaults to those installed in this environment.

    Returns:

        list : The guides of lightworks, sorted by order and then name,
            followed by those of each extension in order of extension name.

    """
    if plugins is None:
        plugins = _plugins.get_discovery().plugins
    guides = load_guides(resources.files("lightworks.mcp") / "guides")
    for plugin in sorted(plugins, key=lambda p: p.name):
        guides += _plugin_guides(plugin)
    return guides


def _normalise(name: str) -> str:
    """
    Normalises a guide name or title for comparison.

    Args:

        name (str) : The name or title.

    Returns:

        str : The lowercase name without a trailing .md, with runs of
            whitespace, underscores and hyphens replaced by a hyphen.

    """
    key = name.strip().lower().removesuffix(".md").strip()
    return _SEPARATORS.sub("-", key)


def get_guide(
    name: str, plugins: Sequence[Plugin] | None = None
) -> Guide | None:
    """
    Finds a guide by name or title, ignoring case, surrounding whitespace, a
    trailing .md and the choice of spaces, underscores or hyphens. The guide
    of an extension is only found with the extension prefix, before either
    its name or its title, so it never takes the place of a lightworks guide.

    Args:

        name (str) : The name or title of the guide.

        plugins (Sequence | None, optional) : The extensions to include the
            guides of. Defaults to those installed in this environment.

    Returns:

        Guide | None : The guide, or None if it does not exist.

    """
    key = _normalise(name)
    for guide in list_guides(plugins):
        guide_name = _normalise(guide.name)
        prefix = guide_name[: guide_name.rfind("/") + 1]
        if key in {guide_name, f"{prefix}{_normalise(guide.title)}"}:
            return guide
    return None


def extract_python_blocks(content: str) -> list[str]:
    """
    Extracts the bodies of fenced code blocks with the info string python.
    Fences follow CommonMark: a block opened with N backticks closes only on
    a line of at least N backticks with no info string.

    Args:

        content (str) : The Markdown content.

    Returns:

        list : The code of each matching block.

    Raises:

        ValueError : If a code fence is opened but never closed.

    """
    blocks: list[str] = []
    current: list[str] = []
    fence = 0
    capture = False
    opened = 0
    for number, line in enumerate(content.split("\n"), start=1):
        stripped = line.rstrip()
        if not fence:
            match = _OPEN_FENCE.match(stripped)
            if match is not None:
                fence = len(match.group(1))
                capture = match.group(2).strip() == "python"
                current = []
                opened = number
            continue
        close = _CLOSE_FENCE.match(stripped)
        if close is not None and len(close.group(1)) >= fence:
            if capture:
                blocks.append("".join(f"{item}\n" for item in current))
            fence = 0
        else:
            current.append(line)
    if fence:
        msg = f"Code fence opened on line {opened} is unterminated."
        raise ValueError(msg)
    return blocks
