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

"""Loading of the Markdown guides shipped with the MCP server."""

import re
from dataclasses import dataclass
from importlib import resources

_OPEN_FENCE = re.compile(r"^(`{3,})([^`]*)$")
_CLOSE_FENCE = re.compile(r"^(`{3,})\s*$")
_SEPARATORS = re.compile(r"[\s_-]+")


@dataclass(frozen=True, slots=True)
class Guide:
    """
    A single guide document.

    Args:

        name (str) : The guide name, taken from the file stem.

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


def list_guides() -> list[Guide]:
    """
    Loads all available guides.

    Returns:

        list : The guides, sorted by order and then name.

    """
    directory = resources.files("lightworks.mcp") / "guides"
    guides = [
        _parse(path.name.removesuffix(".md"), path.read_text(encoding="utf-8"))
        for path in directory.iterdir()
        if path.name.endswith(".md")
    ]
    return sorted(guides, key=lambda g: (g.order, g.name))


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


def get_guide(name: str) -> Guide | None:
    """
    Finds a guide by name or title, ignoring case, surrounding whitespace, a
    trailing .md and the choice of spaces, underscores or hyphens.

    Args:

        name (str) : The name or title of the guide.

    Returns:

        Guide | None : The guide, or None if it does not exist.

    """
    key = _normalise(name)
    for guide in list_guides():
        if key in {guide.name, _normalise(guide.title)}:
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
