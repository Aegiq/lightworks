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

import importlib.util
import runpy
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest

from lightworks.mcp.guides import (
    extract_python_blocks,
    get_guide,
    list_guides,
    load_guides,
)
from lightworks.mcp.plugins import Plugin
from lightworks.qubit.converter import QISKIT_INSTALLED


class TestGuides:
    """Unit tests for guide loading and guide examples."""

    def test_extract_python_blocks(self) -> None:
        """Checks only plain python fenced blocks are extracted."""
        md = (
            "```python\na = 1\n```\n```python skip\nraise ValueError\n```\n"
            "```bash\nls\n```\n```python\nb = a\n```"
        )
        assert extract_python_blocks(md) == ["a = 1\n", "b = a\n"]

    def test_guides_have_metadata(self) -> None:
        """Checks guides are ordered and have parsed front matter."""
        guides = list_guides()
        assert guides
        assert [g.order for g in guides] == sorted(g.order for g in guides)
        for g in guides:
            assert g.title
            assert g.summary
            assert g.content.lstrip().startswith(f"# {g.title}")
            assert not g.content.lstrip().startswith("---")
            assert extract_python_blocks(g.content)

    def test_get_guide_variants(self) -> None:
        """Checks guide lookup handles case, whitespace and extension."""
        guide = get_guide("getting-started")
        assert guide is not None
        assert guide.name == "getting-started"
        variant = get_guide(" Getting-Started.md ")
        assert variant is not None
        assert variant.name == "getting-started"
        assert get_guide("nope") is None

    def test_get_guide_natural_variants(self) -> None:
        """Checks underscores, spaces and titles find a guide."""
        for name in [
            "getting_started",
            "getting started",
            "Getting started",
            "  GETTING  started.md ",
            "getting__started",
            "Heralding_and_post-selection",
        ]:
            guide = get_guide(name)
            assert guide is not None, name
            assert guide.name in {
                "getting-started",
                "heralding-and-post-selection",
            }
        title = list_guides()[1].title
        found = get_guide(title.upper())
        assert found is not None
        assert found.name == list_guides()[1].name
        assert get_guide("getting") is None

    def test_extract_python_blocks_longer_fence(self) -> None:
        """Checks a longer fence is only closed by a fence as long."""
        md = "````python\na = 1\n```\nb = 2\n````\n```python\nc = 3\n```"
        assert extract_python_blocks(md) == ["a = 1\n```\nb = 2\n", "c = 3\n"]

    def test_extract_python_blocks_info_line_is_content(self) -> None:
        """Checks a fence line with an info string does not close a block."""
        md = "```python\nx = 1\n```text\ny = 2\n```"
        assert extract_python_blocks(md) == ["x = 1\n```text\ny = 2\n"]
        with pytest.raises(ValueError, match="unterminated"):
            extract_python_blocks("````python\nx = 1\n```\n")

    def test_extract_python_blocks_unterminated(self) -> None:
        """Checks an unclosed code fence raises an error."""
        with pytest.raises(ValueError, match="unterminated"):
            extract_python_blocks("```python\na = 1\n```\n```python\nb = 2\n")

    def test_requires_parsing(self) -> None:
        """Checks the requires field is split into a tuple."""
        by_name = {g.name: g for g in list_guides()}
        assert by_name["getting-started"].requires == ()
        assert by_name["qubit-gates-and-qiskit"].requires == ("qiskit",)

    def test_all_guides_present(self) -> None:
        """Checks the full set of guides is present in order."""
        assert [g.name for g in list_guides(plugins=())] == [
            "getting-started",
            "components-and-conventions",
            "heralding-and-post-selection",
            "tasks-and-backends",
            "results-and-states",
            "sources-and-detectors",
            "qubit-gates-and-qiskit",
            "interferometers",
            "tomography",
        ]
        qubit = get_guide("qubit-gates-and-qiskit")
        assert qubit is not None
        assert qubit.requires == ("qiskit",)

    @pytest.mark.parametrize("name", [g.name for g in list_guides(plugins=())])
    def test_guide_examples_run(
        self, name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Checks all python examples in a guide run in sequence."""
        guide = get_guide(name)
        assert guide is not None
        if "qiskit" in guide.requires and not QISKIT_INSTALLED:
            pytest.skip("qiskit not installed")
        mpl.use("Agg")
        monkeypatch.setattr(plt, "show", lambda *_, **__: None)
        namespace: dict[str, object] = {}
        for i, block in enumerate(extract_python_blocks(guide.content)):
            path = tmp_path / f"{name}_block_{i}.py"
            path.write_text(block, encoding="utf-8")
            namespace = runpy.run_path(str(path), init_globals=namespace)

    def test_plugin_guides_listed_after_core(self, test_plugin: Plugin) -> None:
        """Checks extension guides follow the core guides with a prefix."""
        names = [g.name for g in list_guides(plugins=[test_plugin])]
        core = [g.name for g in list_guides(plugins=())]
        assert names == [
            *core,
            "testplugin/getting-started",
            "testplugin/running-devices",
        ]

    def test_plugin_guide_names_do_not_clash(self, test_plugin: Plugin) -> None:
        """Checks core guides are never replaced by extension guides."""
        for name, expected in [
            ("getting-started", "getting-started"),
            ("Getting started", "getting-started"),
            ("testplugin/getting-started", "testplugin/getting-started"),
            (" TestPlugin/Running_Devices.md ", "testplugin/running-devices"),
            ("testplugin/Running devices", "testplugin/running-devices"),
        ]:
            guide = get_guide(name, plugins=[test_plugin])
            assert guide is not None, name
            assert guide.name == expected
        assert get_guide("running-devices", plugins=[test_plugin]) is None
        assert get_guide("Running devices", plugins=[test_plugin]) is None

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("named/submitting_jobs", "named/submitting_jobs"),
            ("named/submitting-jobs", "named/submitting_jobs"),
            ("named/Choosing-QPU", "named/Choosing-QPU"),
            ("named/choosing qpu", "named/Choosing-QPU"),
        ],
    )
    def test_plugin_guide_found_by_listed_name(
        self, name: str, expected: str, tmp_path: Path
    ) -> None:
        """Checks a guide is found by its name however its file is named."""
        directory = tmp_path / "mcp_guides"
        directory.mkdir()
        for stem in ["submitting_jobs", "Choosing-QPU"]:
            text = f"---\ntitle: About {stem}\n---\n# About {stem}\n"
            (directory / f"{stem}.md").write_text(text, encoding="utf-8")
        init = tmp_path / "__init__.py"
        init.write_text("", encoding="utf-8")
        spec = importlib.util.spec_from_file_location("lw_named_plugin", init)
        assert spec is not None
        plugin = Plugin("named", importlib.util.module_from_spec(spec), "1")
        listed = [g.name for g in list_guides(plugins=[plugin])]
        assert listed[-2:] == ["named/Choosing-QPU", "named/submitting_jobs"]
        guide = get_guide(name, plugins=[plugin])
        assert guide is not None
        assert guide.name == expected

    def test_load_guides_strict(self, test_plugin: Plugin) -> None:
        """Checks loading a directory directly raises on an invalid guide."""
        assert test_plugin.guides is not None
        with pytest.raises(ValueError, match="invalid literal"):
            load_guides(test_plugin.guides, "testplugin/")

    def test_load_guides_names_and_order(self, tmp_path: Path) -> None:
        """Checks guides loaded from a directory are prefixed and ordered."""
        for stem, order in [("b", 1), ("a", 2), ("c", 1)]:
            text = f"---\ntitle: {stem}\norder: {order}\n---\n# {stem}\n"
            (tmp_path / f"{stem}.md").write_text(text, encoding="utf-8")
        (tmp_path / "notes.txt").write_text("not a guide", encoding="utf-8")
        guides = load_guides(tmp_path, "ext/")
        assert [g.name for g in guides] == ["ext/b", "ext/c", "ext/a"]
        assert [g.name for g in load_guides(tmp_path)] == ["b", "c", "a"]

    def test_plugin_guide_examples_run(
        self, test_plugin: Plugin, tmp_path: Path
    ) -> None:
        """Checks the python examples of an extension guide run."""
        guide = get_guide("testplugin/getting-started", plugins=[test_plugin])
        assert guide is not None
        blocks = extract_python_blocks(guide.content)
        assert blocks
        namespace: dict[str, object] = {}
        for i, block in enumerate(blocks):
            path = tmp_path / f"block_{i}.py"
            path.write_text(block, encoding="utf-8")
            namespace = runpy.run_path(str(path), init_globals=namespace)
