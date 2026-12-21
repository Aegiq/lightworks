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

import inspect
import re
import types

import pytest

import lightworks
from lightworks.mcp import plugins, tools
from lightworks.mcp.api_index import ApiIndex, get_index
from lightworks.mcp.plugins import Discovery, PluginFailure


class TestTools:
    """Unit tests for the plain-text tool functions."""

    def test_get_version(self) -> None:
        """Checks the version report includes the package version."""
        out = tools.get_version()
        assert f"Lightworks version: {lightworks.__version__}" in out
        assert "Python version: " in out
        assert "qiskit: " in out

    def test_search_api_format(self) -> None:
        """Checks search results are one formatted line each."""
        out = tools.search_api("sampler", limit=5)
        assert out.splitlines()[0].startswith("- `lightworks.Sampler` (class)")
        assert len(out.splitlines()) <= 5

    def test_search_api_no_results(self) -> None:
        """Checks the message returned when nothing matches."""
        expected = (
            "No public API matches 'zzzqqq'. Try a shorter or different term."
        )
        assert tools.search_api("zzzqqq") == expected

    def test_get_api_docs_method(self) -> None:
        """Checks a method renders its signature and no member section."""
        out = tools.get_api_docs("PhotonicCircuit.bs")
        assert out.startswith("# `lightworks.PhotonicCircuit.bs`")
        assert "Kind: method" in out
        assert "```python\nbs(\n    self,\n    mode_1: int,\n" in out
        assert "## Members" not in out

    def test_get_api_docs_dists_class(self) -> None:
        """Checks a class in the dists submodule is documented."""
        out = tools.get_api_docs("interferometers.dists.Gaussian")
        assert out.startswith("# `lightworks.interferometers.dists.Gaussian`")

    def test_get_api_docs_class_lists_members(self) -> None:
        """Checks a class lists its members."""
        out = tools.get_api_docs("lightworks.Sampler")
        assert "## Members" in out
        assert "- `lightworks.Sampler.n_samples` (property)" in out

    def test_get_api_docs_root_package(self) -> None:
        """Checks the package overview lists its members."""
        out = tools.get_api_docs("lightworks")
        assert out.startswith("# `lightworks`")
        assert "## Members" in out
        assert "- `lightworks.Sampler` (class)" in out

    def test_get_api_docs_unknown_suggests(self) -> None:
        """Checks unknown names give suggestions or a search hint."""
        out = tools.get_api_docs("PhotonicCircut")
        assert out.startswith("No public API object named 'PhotonicCircut'.")
        assert "Did you mean:" in out
        assert "`lightworks.PhotonicCircuit`" in out
        assert "Use search_api" in tools.get_api_docs("zzzqqqxxx")

    def test_get_api_docs_renders_every_entry(self) -> None:
        """Checks every indexed object renders without raising."""
        for entry in get_index().entries:
            out = tools.get_api_docs(entry.name)
            assert out.startswith(f"# `{entry.name}`")
            assert f"Kind: {entry.kind}" in out

    def test_get_api_docs_property_without_signature(self) -> None:
        """Checks property entries render with the documentation text."""
        out = tools.get_api_docs("lightworks.Sampler.n_samples")
        assert "Kind: property" in out

    def test_list_and_read_guides(self) -> None:
        """Checks the guide listing and reading of a guide."""
        listing = tools.list_guides()
        assert "- `getting-started`: Getting started" in listing
        assert listing.splitlines()[-1] == "Read one with read_guide(name)."
        assert (
            tools.read_guide("getting-started")
            .lstrip()
            .startswith("# Getting started")
        )

    def test_read_guide_unknown_lists_available(self) -> None:
        """Checks unknown guide names list the available guides."""
        out = tools.read_guide("nope")
        assert out.startswith("No guide named 'nope'. Available guides: ")
        assert "getting-started" in out

    def test_signatures_use_public_names(self) -> None:
        """Checks signatures show internal paths only for returned types."""
        idx = get_index()
        returned = [e.name for e in idx.entries if not e.exported]
        for entry in idx.entries:
            block = _signature_block(tools.get_api_docs(entry.name))
            for token in _DOTTED.findall(block):
                assert idx.resolve(token) is not None, (entry.name, token)
                if "lightworks.sdk." in token:
                    assert any(
                        token == n or token.startswith(f"{n}.")
                        for n in returned
                    ), (entry.name, token)

    def test_signatures_have_no_quoted_annotations(self) -> None:
        """Checks string annotations are shown unquoted in signatures."""
        for entry in get_index().entries:
            block = _signature_block(tools.get_api_docs(entry.name))
            assert _QUOTED_ANNOTATION.search(block) is None, entry.name

    def test_string_annotation_uses_public_name(self) -> None:
        """Checks a string return annotation resolves to the public class."""
        block = _signature_block(tools.get_api_docs("PhotonicCircuit.copy"))
        assert block.endswith("-> lightworks.PhotonicCircuit")
        block = _signature_block(
            tools.get_api_docs("SamplingResult.apply_post_selection")
        )
        assert block.endswith("-> lightworks.sdk.results.SamplingResult")

    def test_string_annotation_needs_exact_name(self) -> None:
        """Checks a string annotation only resolves on an exact class name."""
        idx = get_index()
        assert repr(tools._unquote("state", idx)) == "state"
        assert repr(tools._unquote("State", idx)) == "lightworks.State"

    def test_sampler_signature(self) -> None:
        """
        Checks the Sampler signature uses public names and is wrapped one
        parameter per line. Every line is at most 100 characters, except a
        line holding a single parameter, which cannot be wrapped further.
        """
        block = _signature_block(tools.get_api_docs("Sampler"))
        assert "circuit: lightworks.PhotonicCircuit" in block
        assert "input_state: lightworks.State" in block
        assert "source: lightworks.emulator.Source | None = None" in block
        assert (
            "post_selection: "
            "lightworks.sdk.utils.post_selection.PostSelectionType"
        ) in block
        lines = block.splitlines()
        assert lines[0] == "Sampler("
        assert lines[-1] == ") -> None"
        assert all(line.startswith("    ") for line in lines[1:-1])
        names = list(inspect.signature(lightworks.Sampler).parameters)
        assert len(lines) == len(names) + 2
        single = {
            i + 1
            for i, name in enumerate(names)
            if lines[i + 1].startswith(f"    {name}:")
            and lines[i + 1].endswith(",")
        }
        assert all(
            len(line) <= 100 for i, line in enumerate(lines) if i not in single
        )

    def test_short_signature_single_line(self) -> None:
        """Checks short signatures stay on a single line."""
        block = _signature_block(tools.get_api_docs("PhotonicCircuit.n_modes"))
        assert block == "n_modes: int"

    def test_property_signature_public_names(self) -> None:
        """Checks property annotations are rewritten to public names."""
        block = _signature_block(tools.get_api_docs("Sampler.circuit"))
        assert block == "circuit: lightworks.PhotonicCircuit"

    def test_get_api_docs_bare_names(self) -> None:
        """Checks bare and lw. prefixed names render documentation."""
        assert tools.get_api_docs("CNOT").startswith(
            "# `lightworks.qubit.CNOT`"
        )
        assert tools.get_api_docs("lw.Sampler").startswith(
            "# `lightworks.Sampler`"
        )

    def test_get_api_docs_ambiguous_lists_candidates(self) -> None:
        """Checks an ambiguous bare name lists every candidate."""
        out = tools.get_api_docs("circuit")
        assert out.startswith("No public API object named 'circuit'.")
        assert "Did you mean:" in out
        for name in ["Analyzer", "Sampler", "Simulator"]:
            assert f"- `lightworks.{name}.circuit`" in out

    def test_get_api_docs_deep_name(self) -> None:
        """Checks a very deeply dotted name returns a message."""
        out = tools.get_api_docs(".".join(["a"] * 5000))
        assert isinstance(out, str)
        assert out.startswith("No public API object named")

    def test_long_input_truncated(self) -> None:
        """Checks long inputs are truncated when echoed back."""
        text = "x" * 10_000
        for out in [
            tools.search_api(text),
            tools.get_api_docs(text),
            tools.read_guide(text),
        ]:
            assert len(out) < 1000
            assert f"'{'x' * 80}…'" in out

    def test_get_api_docs_settings_members(self) -> None:
        """Checks the settings object lists its settings."""
        out = tools.get_api_docs("lightworks.settings")
        assert "## Members" in out
        assert "- `lightworks.settings.all` (property)" in out
        assert (
            "- `lightworks.settings.max_threads` (attribute): "
            "Attribute of lightworks.settings (int | None)"
        ) in out

    def test_get_api_docs_attribute(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Checks an attribute shows its type and current value."""
        monkeypatch.setattr(lightworks.settings, "max_threads", 3)
        out = tools.get_api_docs("lightworks.settings.max_threads")
        assert out.startswith("# `lightworks.settings.max_threads`")
        assert "Kind: attribute" in out
        assert _signature_block(out) == "max_threads: int | None = 3"
        assert '`get_api_docs("lightworks.settings")`' in out
        precision = lightworks.settings.unitary_precision
        block = _signature_block(tools.get_api_docs("unitary_precision"))
        assert block == f"unitary_precision: float = {precision!r}"

    def test_result_classes_documented(self) -> None:
        """Checks returned result classes are documented with an import."""
        sampling = tools.get_api_docs("SamplingResult")
        assert sampling.startswith("# `lightworks.sdk.results.SamplingResult`")
        assert (
            "Not exported at the top level. Import with: "
            "from lightworks.sdk.results import SamplingResult"
        ) in sampling
        assert (
            "- `lightworks.sdk.results.SamplingResult.plot` (method)"
            in sampling.split("## Members", 1)[1]
        )
        out = tools.get_api_docs("Result")
        assert out.startswith("# `lightworks.sdk.results.Result`")
        assert (
            "Kind: class\nNot exported at the top level. Import with: "
            "from lightworks.sdk.results import Result\n"
        ) in out
        assert "## Members" in out
        assert (
            "- `lightworks.sdk.results.Result.apply_post_selection` (method)"
            in out.split("## Members", 1)[1]
        )
        assert "Not exported" not in tools.get_api_docs(
            "Result.apply_post_selection"
        )
        herald = tools.get_api_docs("HeraldData")
        assert herald.startswith(
            "# `lightworks.sdk.circuit.photonic_components.HeraldData`"
        )
        assert (
            "Import with: from lightworks.sdk.circuit.photonic_components "
            "import HeraldData\n"
        ) in herald
        assert "Not exported" not in tools.get_api_docs("Sampler")
        assert (
            "lightworks.sdk.results.ProbabilityDistribution"
            in tools.get_api_docs("Sampler.probability_distribution")
        )

    def test_list_api_returned_types_section(self) -> None:
        """Checks the full listing ends with the returned types."""
        out = tools.list_api()
        header = "## Returned types (not exported at the top level)"
        assert header in out
        main, section = out.split(f"\n\n{header}\n\n")
        assert "lightworks.sdk" not in main
        lines = section.splitlines()
        assert "- `lightworks.sdk.results.Result` (class)" in lines
        assert lines == sorted(lines)
        assert all(
            re.fullmatch(r"- `lightworks\.[\w.]+` \(class\)", line)
            for line in lines
        )
        expected = sorted(
            f"- `{e.name}` (class)"
            for e in get_index().entries
            if not e.exported
        )
        assert lines == expected
        assert "- `lightworks.sdk.results.SamplingResult` (class)" in lines

    def test_list_api_module_returned_types(self) -> None:
        """Checks a module listing shows only its own returned types."""
        header = "## Returned types (not exported at the top level)"
        out = tools.list_api("tomography")
        assert header in out
        main, section = out.split(f"\n\n{header}\n\n")
        assert section.splitlines() == [
            (
                "- `lightworks.tomography.experiments.ProcessTomographyList` "
                "(class)"
            ),
            "- `lightworks.tomography.experiments.StateTomographyList` (class)",
        ]
        assert "experiments" not in main
        names = len(re.findall(r"^- `", out, re.MULTILINE))
        assert f"\n{names} names. " in out
        for module in ["qubit", "emulator", "interferometers"]:
            assert "Returned types" not in tools.list_api(module)

    def test_bases_never_private(self) -> None:
        """Checks no class lists an underscore-prefixed base."""
        for entry in get_index().entries:
            if entry.kind != "class":
                continue
            out = tools.get_api_docs(entry.name)
            for line in out.splitlines():
                if line.startswith("Bases: "):
                    names = line.removeprefix("Bases: ").split(", ")
                    assert all(
                        not part.startswith("_")
                        for name in names
                        for part in name.split(".")
                    ), (entry.name, line)

    def test_private_bases_omitted(self) -> None:
        """Checks private bases with no public ancestors are omitted."""
        for name in ["StateTomography", "GateFidelity"]:
            out = tools.get_api_docs(f"tomography.{name}")
            assert "Bases:" not in out
            assert "_Tomography" not in out

    def test_private_base_replaced_by_public_ancestor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Checks a private base is replaced by its public ancestors."""

        class _Hidden(lightworks.PhotonicCircuit):
            """A private intermediate base."""

        class ShownError(_Hidden, ValueError):
            """A public class with a private base."""

        for cls in (_Hidden, ShownError):
            cls.__module__ = "lightworks.fakeshown"
        fake = types.ModuleType("lightworks.fakeshown")
        vars(fake).update(__all__=["ShownError"], ShownError=ShownError)
        monkeypatch.setattr(lightworks, "fakeshown", fake, raising=False)
        monkeypatch.setattr(
            lightworks, "__all__", [*lightworks.__all__, "fakeshown"]
        )
        idx = ApiIndex()
        monkeypatch.setattr(tools, "get_index", lambda: idx)
        out = tools.get_api_docs("lightworks.fakeshown.ShownError")
        assert "Bases: lightworks.PhotonicCircuit, ValueError\n" in out

    def test_signatures_no_private_paths_or_forward_refs(self) -> None:
        """Checks signatures show no ForwardRef or private path components."""
        for entry in get_index().entries:
            block = _signature_block(tools.get_api_docs(entry.name))
            assert "ForwardRef(" not in block, entry.name
            for token in _ANY_DOTTED.findall(block):
                assert not any(p.startswith("_") for p in token.split(".")), (
                    entry.name,
                    token,
                )
        block = _signature_block(tools.get_api_docs("PhotonicCircuit.add"))
        assert "lightworks.PhotonicCircuit" in block
        assert "lightworks.Unitary" in block
        block = _signature_block(tools.get_api_docs("lightworks.display"))
        assert "matplotlib.axes.Axes" in block

    def test_ambiguous_inherited_implementations(self) -> None:
        """Checks names with several implementations list them all."""
        out = tools.get_api_docs("get_experiments")
        assert "Did you mean:" in out
        for name in ["StateTomography", "GateFidelity"]:
            assert f"`lightworks.tomography.{name}.get_experiments`" in out

    def test_search_api_prefix_only(self) -> None:
        """Checks a query of only the package prefix finds nothing."""
        assert tools.search_api("lw.") == (
            "No public API matches 'lw.'. Try a shorter or different term."
        )

    def test_get_api_docs_suggests_only_trailing_matches(self) -> None:
        """Checks ambiguous names list only entries with that last name."""
        idx = get_index()
        out = tools.get_api_docs("n_modes")
        suggestions = {
            line[3:-1] for line in out.splitlines() if line.startswith("- `")
        }
        assert suggestions == {
            e.name
            for e in idx.entries
            if e.name.rpartition(".")[2] == "n_modes" and e.name in idx._owned
        }
        assert "`lightworks.Sampler`" in tools.get_api_docs("Samplr")

    def test_get_api_docs_bases_and_access(self) -> None:
        """Checks class bases and property access are shown."""
        out = tools.get_api_docs("ModeRangeError")
        assert "Kind: class\nBases: lightworks.LightworksError\n" in out
        assert "Bases:" not in tools.get_api_docs("PhotonicCircuit")
        assert "Access: read-only" in tools.get_api_docs(
            "PhotonicCircuit.n_modes"
        )
        assert "Access: read/write" in tools.get_api_docs("Sampler.n_samples")
        assert "Access: read-only" in tools.get_api_docs("PhotonicCircuit.U")

    def test_signature_name_error_tolerated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Checks unresolvable annotations do not break rendering."""

        def raise_name_error(*_: object, **__: object) -> None:
            raise NameError("undefined")

        monkeypatch.setattr(inspect, "signature", raise_name_error)
        out = tools.get_api_docs("PhotonicCircuit.bs")
        assert out.startswith("# `lightworks.PhotonicCircuit.bs`")
        assert "```python" not in out

    def test_property_annotation_name_error_tolerated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Checks a property whose annotations raise still renders."""

        def unresolved(_: object) -> dict[str, object]:
            raise NameError("undefined")

        def call(_: object, __: object) -> int:
            return 1

        getter = type(
            "Getter",
            (),
            {"__annotations__": property(unresolved), "__call__": call},
        )

        class Holder:
            """A class with a broken property."""

            value = property(getter(), doc="A broken value.")

        Holder.__module__ = "lightworks.fakeholder"
        fake = types.ModuleType("lightworks.fakeholder")
        vars(fake).update(__all__=["Holder"], Holder=Holder)
        monkeypatch.setattr(lightworks, "fakeholder", fake, raising=False)
        monkeypatch.setattr(
            lightworks, "__all__", [*lightworks.__all__, "fakeholder"]
        )
        idx = ApiIndex()
        monkeypatch.setattr(tools, "get_index", lambda: idx)
        out = tools.get_api_docs("lightworks.fakeholder.Holder.value")
        assert out.startswith("# `lightworks.fakeholder.Holder.value`")
        assert "A broken value." in out

    def test_list_api_contents(self) -> None:
        """Checks the full listing has names, sections and no members."""
        out = tools.list_api()
        for line in [
            "- `lightworks.PhotonicCircuit` (class)",
            "- `lightworks.qubit.CNOT` (class)",
            "- `lightworks.interferometers.dists.Gaussian` (class)",
            "- `lightworks.emulator` (module)",
            "## `lightworks.tomography`",
        ]:
            assert line in out
        for text in ["(method)", "(property)", "(attribute)"]:
            assert text not in out
        for token in _ANY_DOTTED.findall(out):
            assert not any(p.startswith("_") for p in token.split(".")), token
        assert out.startswith("# Public API under `lightworks`\n\n")

    def test_list_api_every_entry_once(self) -> None:
        """Checks each non-member entry is listed once with a matching count."""
        out = tools.list_api()
        names = [
            e.name
            for e in get_index().entries
            if e.kind in _LISTED_KINDS and e.name != "lightworks"
        ]
        for name in names:
            pattern = rf"^- `{re.escape(name)}` \(\w+\)$"
            assert len(re.findall(pattern, out, re.MULTILINE)) == 1, name
        assert f"\n{len(names)} names. " in out

    def test_list_api_module_variants(self) -> None:
        """Checks module aliases give the same listing for that module."""
        out = tools.list_api("qubit")
        assert out == tools.list_api("lw.qubit")
        assert out == tools.list_api("lightworks.qubit")
        assert "- `lightworks.qubit.CNOT` (class)" in out
        assert "lightworks.PhotonicCircuit" not in out

    def test_list_api_submodule_sections(self) -> None:
        """Checks submodules are included recursively as their own sections."""
        out = tools.list_api("interferometers")
        assert "## `lightworks.interferometers`\n" in out
        assert "## `lightworks.interferometers.dists`\n" in out
        assert out.index("## `lightworks.interferometers`\n") < out.index(
            "## `lightworks.interferometers.dists`\n"
        )

    def test_list_api_empty_is_default(self) -> None:
        """Checks empty and whitespace modules list the whole API."""
        assert tools.list_api("") == tools.list_api()
        assert tools.list_api("  ") == tools.list_api()

    def test_list_api_unknown_module(self) -> None:
        """Checks unknown and non-module names return a module listing."""
        out = tools.list_api("nope")
        assert out.startswith("No public module named 'nope'.\n\nModules:\n")
        assert "- `lightworks.emulator`" in out
        out = tools.list_api("Sampler")
        assert out.startswith("'Sampler' is a class, not a module.")
        assert "- `lightworks.emulator`" in out

    def test_list_api_robust(self) -> None:
        """Checks long and odd inputs are truncated and never raise."""
        out = tools.list_api("x" * 10_000)
        assert len(out) < 2000
        assert f"'{'x' * 80}…'" in out
        for text in ["lightworks.", ".", "a.b.c", "\n", "_private", "sdk"]:
            assert isinstance(tools.list_api(text), str)

    def test_list_api_size(self) -> None:
        """Checks the full listing stays small."""
        assert len(tools.list_api()) < 6000

    def test_get_version_without_plugins(self) -> None:
        """Checks the version report says when there are no extensions."""
        assert tools.get_version().splitlines()[-1] == "Extensions: none"

    @pytest.mark.usefixtures("with_test_plugin")
    def test_get_version_lists_plugins(self) -> None:
        """Checks the version report names each extension and its version."""
        out = tools.get_version()
        assert "Extensions: testplugin (lw_test_plugin 0.1.0)" in out
        assert "Extension not loaded" not in out

    def test_get_version_reports_failures(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Checks the version report names an extension that was skipped."""
        failure = PluginFailure(
            "remote", "ModuleNotFoundError: No module named 'x'"
        )
        monkeypatch.setattr(
            plugins, "get_discovery", lambda: Discovery((), (failure,))
        )
        out = tools.get_version()
        assert "Extensions: none" in out
        assert out.splitlines()[-1] == (
            "Extension not loaded: remote "
            "(ModuleNotFoundError: No module named 'x')"
        )

    @pytest.mark.usefixtures("with_test_plugin")
    def test_plugin_signatures_use_public_names(self) -> None:
        """Checks extension signatures show names under the alias."""
        out = tools.get_api_docs("lightworks.testplugin.Device.run")
        assert "circuit: lightworks.PhotonicCircuit" in out
        assert "-> lightworks.testplugin.job.Job" in out
        assert "lw_test_plugin." not in out

    @pytest.mark.usefixtures("with_test_plugin")
    def test_plugin_import_hint_is_importable(self) -> None:
        """Checks the import hint of an extension uses its real package."""
        out = tools.get_api_docs("Job")
        assert "Import with: from lw_test_plugin.job import Job" in out

    @pytest.mark.usefixtures("with_test_plugin")
    def test_list_guides_includes_plugin(self) -> None:
        """Checks extension guides are listed after the core and readable."""
        out = tools.list_guides()
        assert (
            "- `testplugin/running-devices`: Running devices — "
            "Running circuits on test devices."
        ) in out
        assert out.index("`getting-started`") < out.index(
            "`testplugin/getting-started`"
        )
        assert (
            tools.read_guide("testplugin/getting-started")
            .lstrip()
            .startswith("# Getting started")
        )
        assert "Connect to a test device" in tools.read_guide(
            "testplugin/getting-started"
        )

    @pytest.mark.usefixtures("with_test_plugin")
    def test_list_api_plugin_module(self) -> None:
        """Checks an extension module can be listed."""
        out = tools.list_api("testplugin")
        assert out.startswith("# Public API under `lightworks.testplugin`")
        assert "- `lightworks.testplugin.Device` (class)" in out


_LISTED_KINDS = {"module", "class", "function", "object"}
_DOTTED = re.compile(r"lightworks(?:\.\w+)+")
_ANY_DOTTED = re.compile(r"\b[A-Za-z_]\w*(?:\.\w+)+")
_QUOTED_ANNOTATION = re.compile(r"(?:->|:) '[^']*'")


def _signature_block(doc: str) -> str:
    """
    Extracts the fenced signature block from get_api_docs output.

    Args:

        doc (str) : The documentation text.

    Returns:

        str : The contents of the first python block, or an empty string.

    """
    start = doc.find("```python\n")
    if start == -1:
        return ""
    start += len("```python\n")
    return doc[start : doc.index("\n```", start)]
