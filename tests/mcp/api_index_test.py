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
import sys
import types

import numpy as np
import pytest

import lightworks
from lightworks.mcp.api_index import ApiAttribute, ApiEntry, ApiIndex, get_index
from lightworks.mcp.plugins import Plugin


class TestApiIndex:
    """Unit tests for the public API index."""

    def test_top_level_canonical_names(self) -> None:
        """Checks top-level and submodule objects resolve to canonical names."""
        idx = get_index()
        sampler = idx.resolve("lightworks.Sampler")
        assert sampler is not None
        assert sampler.name == "lightworks.Sampler"
        assert sampler.kind == "class"
        source = idx.resolve("lightworks.emulator.Source")
        assert source is not None
        assert source.name == "lightworks.emulator.Source"
        for name, kind in [
            ("lightworks.qubit.CNOT", "class"),
            ("lightworks.emulator", "module"),
            ("lightworks.settings", "object"),
            ("lightworks.random_unitary", "function"),
        ]:
            entry = idx.resolve(name)
            assert entry is not None
            assert entry.kind == kind
        assert idx.resolve("lightworks.tomography.StateTomography") is not None
        assert idx.resolve("lightworks.interferometers.Reck") is not None

    def test_returned_types_canonical(self) -> None:
        """Checks returned types resolve to their shortest import path."""
        idx = get_index()
        expected = {
            "SamplingResult": "SamplingResult",
            "SimulationResult": "SimulationResult",
            "lightworks.sdk.results.sampling_result.SamplingResult": (
                "SamplingResult"
            ),
            "ProbabilityDistribution": "ProbabilityDistribution",
            "Result": "Result",
            "lw.Result": "Result",
            "lightworks.sdk.results.result.Result": "Result",
            "lightworks.sdk.results.probability_distribution."
            "ProbabilityDistribution": "ProbabilityDistribution",
        }
        for query, name in expected.items():
            entry = idx.resolve(query)
            assert entry is not None, query
            assert entry.name == f"lightworks.sdk.results.{name}"
            assert entry.kind == "class"
            assert entry.exported is False
        others = {
            "HeraldData": (
                "lightworks.sdk.circuit.photonic_components.HeraldData"
            ),
            "lw.heralddata": (
                "lightworks.sdk.circuit.photonic_components.HeraldData"
            ),
            "StateTomographyList": (
                "lightworks.tomography.experiments.StateTomographyList"
            ),
            "PostSelectionType": (
                "lightworks.sdk.utils.post_selection.PostSelectionType"
            ),
            "Task": "lightworks.sdk.tasks.Task",
            "DefaultPostSelection": (
                "lightworks.sdk.utils.post_selection.DefaultPostSelection"
            ),
        }
        for query, name in others.items():
            entry = idx.resolve(query)
            assert entry is not None, query
            assert entry.name == name
            assert entry.exported is False
        assert idx.resolve("lightworks.Sampler") is not None
        assert all(e.exported for e in idx.entries if e.name.count(".") <= 1)

    def test_returned_types_importable_and_referenced(self) -> None:
        """
        Checks each returned type has a real path and is referenced by an
        annotation of another entry or subclasses another returned type.
        """
        idx = get_index()
        returned = [e for e in idx.entries if not e.exported]
        assert returned
        for entry in returned:
            module, _, last = entry.name.rpartition(".")
            assert entry.kind == "class"
            assert entry.name.startswith("lightworks.")
            assert module != "lightworks"
            assert not any(p.startswith("_") for p in entry.name.split("."))
            assert vars(sys.modules[module]).get(last) is entry.obj
            referenced = any(
                _references(other, last)
                for other in idx.entries
                if other.name != entry.name
                and not other.name.startswith(f"{entry.name}.")
            )
            subclass = any(
                inspect.isclass(entry.obj)
                and inspect.isclass(other.obj)
                and other.obj is not entry.obj
                and issubclass(entry.obj, other.obj)
                for other in returned
            )
            assert referenced or subclass, entry.name

    def test_sdk_names_only_for_returned_types(self) -> None:
        """Checks lightworks.sdk names are only returned types and members."""
        idx = get_index()
        returned = {e.name for e in idx.entries if not e.exported}
        for e in idx.entries:
            if "lightworks.sdk." not in e.name:
                continue
            if e.exported:
                assert e.kind in {"method", "property"}, e.name
                assert e.name.rpartition(".")[0] in returned, e.name
            else:
                assert e.kind == "class", e.name

    def test_build_does_not_import(self) -> None:
        """Checks building the index imports no module."""
        before = set(sys.modules)
        ApiIndex()
        assert set(sys.modules) == before

    def test_returned_type_rules(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Checks only public lightworks classes become returned types."""

        class Foreign:
            """A class from another package."""

        class Shown:
            """A public lightworks class."""

        class _Hidden:
            """A private lightworks class."""

        class Quoted:
            """A public lightworks class named by a string annotation."""

        def get_foreign() -> Foreign:
            """Returns a foreign object."""
            return Foreign()

        def get_shown() -> list[Shown | None]:
            """Returns shown objects."""
            return []

        def get_hidden() -> _Hidden:
            """Returns a private object."""
            return _Hidden()

        def get_quoted() -> None:
            """Returns a quoted object."""

        get_quoted.__annotations__ = {"return": "Quoted"}
        Foreign.__module__ = "fakeforeign"
        for item in (Shown, _Hidden, Quoted, get_quoted):
            item.__module__ = "lightworks.fakeret"
        fake = types.ModuleType("lightworks.fakeret")
        vars(fake).update(
            __all__=["get_foreign", "get_shown", "get_hidden", "get_quoted"],
            get_foreign=get_foreign,
            get_shown=get_shown,
            get_hidden=get_hidden,
            get_quoted=get_quoted,
            Foreign=Foreign,
            Shown=Shown,
            _Hidden=_Hidden,
            Quoted=Quoted,
        )
        monkeypatch.setitem(sys.modules, "lightworks.fakeret", fake)
        monkeypatch.setattr(lightworks, "fakeret", fake, raising=False)
        monkeypatch.setattr(
            lightworks, "__all__", [*lightworks.__all__, "fakeret"]
        )
        idx = ApiIndex()
        for cls in (Shown, Quoted):
            name = idx.canonical_name(cls)
            assert name == f"lightworks.fakeret.{cls.__name__}"
            entry = idx.resolve(name)
            assert entry is not None
            assert entry.exported is False
        assert idx.canonical_name(Foreign) is None
        assert idx.canonical_name(_Hidden) is None
        assert idx.resolve("Foreign") is None
        assert all("Hidden" not in e.name for e in idx.entries)

    def test_returned_type_subclasses(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Checks public lightworks subclasses of returned types are added."""

        class Base:
            """A returned base class."""

        class Extra:
            """A class named only by a subclass member."""

        class Middle(Base):
            """A public subclass."""

            def extra(self) -> Extra:
                """Returns an extra object."""
                return Extra()

        class _Private(Base):
            """A private subclass."""

        class Leaf(_Private):
            """A public subclass of a private subclass."""

        class Outside(Base):
            """A subclass from another package."""

        def get_base() -> Base:
            """Returns a base object."""
            return Base()

        for cls in (Base, Middle, _Private, Leaf, Extra, get_base):
            cls.__module__ = "lightworks.fakesub"
        Outside.__module__ = "fakeforeign"
        fake = types.ModuleType("lightworks.fakesub")
        vars(fake).update(
            __all__=["get_base"],
            get_base=get_base,
            Base=Base,
            Middle=Middle,
            _Private=_Private,
            Leaf=Leaf,
            Outside=Outside,
            Extra=Extra,
        )
        monkeypatch.setitem(sys.modules, "lightworks.fakesub", fake)
        monkeypatch.setattr(lightworks, "fakesub", fake, raising=False)
        monkeypatch.setattr(
            lightworks, "__all__", [*lightworks.__all__, "fakesub"]
        )
        before = set(sys.modules)
        idx = ApiIndex()
        assert set(sys.modules) == before
        for cls in (Base, Middle, Leaf, Extra):
            name = idx.canonical_name(cls)
            assert name == f"lightworks.fakesub.{cls.__name__}"
            entry = idx.resolve(name)
            assert entry is not None
            assert entry.exported is False
        assert idx.resolve("lightworks.fakesub.Middle.extra") is not None
        assert idx.canonical_name(_Private) is None
        assert idx.canonical_name(Outside) is None

    def test_returned_type_needs_import_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Checks a class with no importable public path is not indexed."""

        class Unbound:
            """A lightworks class not bound in any loaded module."""

        def make() -> Unbound:
            """Makes an object."""
            return Unbound()

        Unbound.__module__ = "lightworks.fakeunbound.inner"
        fake = types.ModuleType("lightworks.fakeunbound")
        vars(fake).update(__all__=["make"], make=make)
        monkeypatch.setattr(lightworks, "fakeunbound", fake, raising=False)
        monkeypatch.setattr(
            lightworks, "__all__", [*lightworks.__all__, "fakeunbound"]
        )
        before = set(sys.modules)
        idx = ApiIndex()
        assert set(sys.modules) == before
        assert idx.resolve("lightworks.fakeunbound.make") is not None
        assert idx.canonical_name(Unbound) is None

    def test_returned_type_private_module_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Checks a class whose only import paths pass through a private module
        is not indexed, even when a deeper public module binds it.
        """

        class Hidden:
            """A lightworks class defined below a private module."""

        def make() -> Hidden:
            """Makes an object."""
            return Hidden()

        Hidden.__module__ = "lightworks._fakepriv.inner"
        private = types.ModuleType("lightworks._fakepriv")
        inner = types.ModuleType("lightworks._fakepriv.inner")
        vars(private).update(Hidden=Hidden)
        vars(inner).update(Hidden=Hidden)
        monkeypatch.setitem(sys.modules, "lightworks._fakepriv", private)
        monkeypatch.setitem(sys.modules, "lightworks._fakepriv.inner", inner)
        fake = types.ModuleType("lightworks.fakepriv")
        vars(fake).update(__all__=["make"], make=make)
        monkeypatch.setattr(lightworks, "fakepriv", fake, raising=False)
        monkeypatch.setattr(
            lightworks, "__all__", [*lightworks.__all__, "fakepriv"]
        )
        idx = ApiIndex()
        assert idx.resolve("lightworks.fakepriv.make") is not None
        assert idx.canonical_name(Hidden) is None
        assert all("_fakepriv" not in e.name for e in idx.entries)

    def test_exceptions_included(self) -> None:
        """Checks exception classes are exposed as top-level entries."""
        entry = get_index().resolve("lightworks.ModeRangeError")
        assert entry is not None
        assert entry.name == "lightworks.ModeRangeError"
        assert entry.kind == "class"
        assert get_index().resolve("lightworks.LightworksError") is not None

    def test_methods_and_properties(self) -> None:
        """Checks methods and properties are indexed with the right kind."""
        idx = get_index()
        for name, kind in [
            ("lightworks.PhotonicCircuit.bs", "method"),
            ("lightworks.PhotonicCircuit.n_modes", "property"),
            ("lightworks.Sampler.n_samples", "property"),
        ]:
            entry = idx.resolve(name)
            assert entry is not None
            assert entry.kind == kind

    def test_inherited_members_resolve(self) -> None:
        """Checks inherited members resolve under subclasses."""
        idx = get_index()
        bs = idx.resolve("lightworks.Unitary.bs")
        assert bs is not None
        assert bs.name == "lightworks.Unitary.bs"
        herald = idx.resolve("lightworks.qubit.CNOT.herald")
        assert herald is not None
        assert herald.kind == "method"
        cnot = idx.resolve("lightworks.qubit.CNOT")
        assert cnot is not None
        names = [e.name for e in idx.members(cnot)]
        assert "lightworks.qubit.CNOT.herald" in names

    def test_resolve_variants(self) -> None:
        """Checks case, whitespace, prefix and alias variants resolve."""
        idx = get_index()
        expected = {
            "PhotonicCircuit.bs": "lightworks.PhotonicCircuit.bs",
            "  lightworks.Sampler  ": "lightworks.Sampler",
            "photoniccircuit": "lightworks.PhotonicCircuit",
            "lightworks.sdk.tasks.Sampler": "lightworks.Sampler",
            "lightworks.sdk.circuit.PhotonicCircuit.bs": (
                "lightworks.PhotonicCircuit.bs"
            ),
        }
        for query, name in expected.items():
            entry = idx.resolve(query)
            assert entry is not None
            assert entry.name == name
        assert idx.resolve("lightworks.NotAThing") is None

    def test_private_names_not_resolved(self) -> None:
        """Checks private and internal names are never resolved."""
        idx = get_index()
        assert idx.resolve("lightworks.PhotonicCircuit._build") is None
        assert idx.resolve("lightworks.sdk.circuit.photonic_compiler") is None
        assert idx.resolve("lightworks.__version") is None

    def test_no_private_entries(self) -> None:
        """Checks no entry exposes a private path component."""
        for e in get_index().entries:
            assert not any(p.startswith("_") for p in e.name.split("."))

    def test_public_submodules_found_from_all(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Checks public submodules are discovered from lightworks.__all__."""
        fake = types.ModuleType("lightworks.fakemod")

        def shiny() -> None:
            """A shiny function."""

        vars(fake).update(__all__=["shiny"], shiny=shiny)
        monkeypatch.setattr(lightworks, "fakemod", fake, raising=False)
        monkeypatch.setattr(
            lightworks, "__all__", [*lightworks.__all__, "fakemod"]
        )
        idx = ApiIndex()
        module = idx.resolve("lightworks.fakemod")
        assert module is not None
        assert module.kind == "module"
        func = idx.resolve("lightworks.fakemod.shiny")
        assert func is not None
        assert func.kind == "function"

    def test_nested_public_modules_found(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Checks modules listed in a public module's __all__ are indexed."""
        parent = types.ModuleType("lightworks.fakeparent")
        child = types.ModuleType("lightworks.fakeparent.fakechild")

        def deep() -> None:
            """A deep function."""

        vars(child).update(__all__=["deep"], deep=deep)
        vars(parent).update(__all__=["fakechild"], fakechild=child)
        monkeypatch.setattr(lightworks, "fakeparent", parent, raising=False)
        monkeypatch.setattr(
            lightworks, "__all__", [*lightworks.__all__, "fakeparent"]
        )
        idx = ApiIndex()
        module = idx.resolve("lightworks.fakeparent.fakechild")
        assert module is not None
        assert module.kind == "module"
        func = idx.resolve("lightworks.fakeparent.fakechild.deep")
        assert func is not None
        assert func.kind == "function"

    def test_dists_indexed(self) -> None:
        """Checks the interferometers dists module and classes are indexed."""
        idx = get_index()
        module = idx.resolve("lightworks.interferometers.dists")
        assert module is not None
        assert module.kind == "module"
        gaussian = idx.resolve("lightworks.interferometers.dists.Gaussian")
        assert gaussian is not None
        assert gaussian.kind == "class"
        assert gaussian.name == "lightworks.interferometers.dists.Gaussian"
        assert idx.resolve("interferometers.dists.TopHat") is not None
        names = [e.name for e in idx.members(module)]
        assert "lightworks.interferometers.dists.Constant" in names

    def test_plugins_excluded_without_entry_point(self) -> None:
        """Checks optional plugins are not indexed unless registered."""
        assert all(
            not e.name.startswith(("lightworks.remote", "lightworks.fermionic"))
            for e in ApiIndex(plugins=()).entries
        )

    def test_search_ranking_and_dedup(self) -> None:
        """Checks search ranking and de-duplication of shared members."""
        idx = get_index()
        assert idx.search("bs")[0].name == "lightworks.PhotonicCircuit.bs"
        assert idx.search("sampler")[0].name == "lightworks.Sampler"
        assert "lightworks.PhotonicCircuit.herald" in [
            e.name for e in idx.search("herald")
        ]
        ids = [id(e.obj) for e in idx.search("herald", limit=100)]
        assert len(ids) == len(set(ids))

    def test_search_limits_and_empty(self) -> None:
        """Checks limit clamping and empty queries."""
        idx = get_index()
        assert idx.search("") == []
        assert idx.search("   ") == []
        assert len(idx.search("e", limit=3)) == 3
        assert len(idx.search("e", limit=0)) == 1
        assert len(idx.search("e", limit=10_000)) <= 100

    def test_close_matches(self) -> None:
        """Checks misspelt names produce close matches."""
        assert "lightworks.PhotonicCircuit" in get_index().close_matches(
            "PhotonicCircut"
        )

    def test_get_index_cached(self) -> None:
        """Checks get_index returns a single shared instance."""
        assert get_index() is get_index()
        assert isinstance(ApiIndex(), ApiIndex)

    def test_search_ignores_inherited_member_class_path(self) -> None:
        """Checks inherited members are not matched by their class name."""
        idx = get_index()
        names = [e.name for e in idx.search("cnot", limit=100)]
        assert "lightworks.qubit.CNOT" in names
        assert "lightworks.qubit.CCNOT.bs" not in names
        assert "lightworks.qubit.CNOT.bs" not in names
        herald = [e.name for e in idx.search("herald", limit=100)]
        assert "lightworks.PhotonicCircuit.herald" in herald
        assert "lightworks.qubit.CNOT_Heralded.bs" not in herald

    def test_root_package_entry(self) -> None:
        """Checks the lightworks package itself resolves with members."""
        idx = get_index()
        root = idx.resolve("lightworks")
        assert root is not None
        assert root.kind == "module"
        assert root.name == "lightworks"
        names = [e.name for e in idx.members(root)]
        assert "lightworks.Sampler" in names
        assert "lightworks.emulator" in names

    def test_bare_names_resolve(self) -> None:
        """Checks unambiguous bare and partial names resolve."""
        idx = get_index()
        expected = {
            "CNOT": "lightworks.qubit.CNOT",
            "H": "lightworks.qubit.H",
            "Gaussian": "lightworks.interferometers.dists.Gaussian",
            "bs": "lightworks.PhotonicCircuit.bs",
            "dists": "lightworks.interferometers.dists",
            "Source": "lightworks.emulator.Source",
            "herald": "lightworks.PhotonicCircuit.herald",
            "dists.TopHat": "lightworks.interferometers.dists.TopHat",
        }
        for query, name in expected.items():
            entry = idx.resolve(query)
            assert entry is not None, query
            assert entry.name == name

    def test_lw_alias(self) -> None:
        """Checks the lw. alias is treated like the lightworks. prefix."""
        idx = get_index()
        sampler = idx.resolve("lw.Sampler")
        assert sampler is not None
        assert sampler.name == "lightworks.Sampler"
        bs = idx.resolve("lw.PhotonicCircuit.bs")
        assert bs is not None
        assert bs.name == "lightworks.PhotonicCircuit.bs"
        assert idx.search("lw.Sampler")[0].name == "lightworks.Sampler"

    def test_ambiguous_bare_name(self) -> None:
        """Checks an ambiguous bare name resolves to nothing."""
        idx = get_index()
        assert idx.resolve("circuit") is None
        close = idx.close_matches("circuit")
        for name in [
            "lightworks.Analyzer.circuit",
            "lightworks.Sampler.circuit",
            "lightworks.Simulator.circuit",
        ]:
            assert name in close

    def test_close_matches_skip_inherited_aliases(self) -> None:
        """Checks suggestions never include an alias of an owned member."""
        close = get_index().close_matches("herld")
        assert "lightworks.PhotonicCircuit.herald" in close
        assert "lightworks.Unitary.herald" not in close
        assert len(close) == len(set(close))
        assert len(close) <= 5

    def test_resolve_does_not_import(self) -> None:
        """Checks resolution never leaves lightworks or triggers imports."""
        idx = get_index()
        before = set(sys.modules)
        for name in [
            "lightworks.interferometers.decomposition.np.matlib",
            "lightworks.qubit.converter.qiskit.qasm3",
            "lightworks.sdk.results.sampling_result.matplotlib.animation",
            "lightworks.interferometers.decomposition.np",
        ]:
            assert idx.resolve(name) is None
        assert set(sys.modules) == before
        sampler = idx.resolve("lightworks.sdk.tasks.Sampler")
        assert sampler is not None
        assert sampler.name == "lightworks.Sampler"
        bs = idx.resolve("lightworks.sdk.circuit.PhotonicCircuit.bs")
        assert bs is not None
        assert bs.name == "lightworks.PhotonicCircuit.bs"

    def test_resolve_does_not_evaluate_instances(self) -> None:
        """Checks resolution does not read attributes of instances."""
        assert get_index().resolve("lightworks.settings.__class__") is None
        assert get_index().resolve("lightworks.settings.not_a_setting") is None

    def test_deeply_dotted_name(self) -> None:
        """Checks very long dotted names are rejected without recursion."""
        idx = get_index()
        assert idx.resolve(".".join(["a"] * 5000)) is None
        assert idx.resolve(".".join(["Sampler"] * 40)) is None

    def test_non_lightworks_module_not_indexed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Checks a third-party module in a public __all__ is not indexed."""
        size = len(ApiIndex().entries)
        monkeypatch.setattr(lightworks.emulator, "np", np, raising=False)
        monkeypatch.setattr(
            lightworks.emulator,
            "__all__",
            [*lightworks.emulator.__all__, "np"],
        )
        idx = ApiIndex()
        assert len(idx.entries) == size
        assert idx.resolve("lightworks.emulator.np") is None
        assert idx.resolve("lightworks.emulator.np.linalg.svd") is None
        assert all(".np" not in e.name for e in idx.entries)

    def test_plugin_named_module_not_indexed_without_entry_point(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Checks an unregistered plugin in lightworks.__all__ is skipped."""
        size = len(ApiIndex(plugins=()).entries)
        fake = types.ModuleType("lightworks_remote")

        def connect() -> None:
            """Connects to remote hardware."""

        vars(fake).update(__all__=["connect"], connect=connect)
        monkeypatch.setattr(lightworks, "remote", fake, raising=False)
        monkeypatch.setattr(
            lightworks, "__all__", [*lightworks.__all__, "remote"]
        )
        idx = ApiIndex(plugins=())
        assert len(idx.entries) == size
        assert idx.resolve("lightworks.remote") is None
        assert idx.resolve("lightworks.remote.connect") is None

    def test_plugin_base_members_not_listed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Checks members from bases in plugin modules are not indexed."""

        class PluginBase:
            """A base class from a plugin."""

            def plugin_method(self) -> None:
                """A plugin method."""

        class Derived(PluginBase):
            """A public class with a plugin base."""

            def own_method(self) -> None:
                """An own method."""

        PluginBase.__module__ = "lightworks_remote.base"
        Derived.__module__ = "lightworks.fakederived"
        fake = types.ModuleType("lightworks.fakederived")
        vars(fake).update(__all__=["Derived"], Derived=Derived)
        monkeypatch.setattr(lightworks, "fakederived", fake, raising=False)
        monkeypatch.setattr(
            lightworks, "__all__", [*lightworks.__all__, "fakederived"]
        )
        idx = ApiIndex()
        assert idx.resolve("lightworks.fakederived.Derived.own_method")
        assert (
            idx.resolve("lightworks.fakederived.Derived.plugin_method") is None
        )

    def test_settings_members(self) -> None:
        """Checks the settings object lists the members of its class."""
        idx = get_index()
        settings = idx.resolve("lightworks.settings")
        assert settings is not None
        names = [e.name for e in idx.members(settings)]
        assert names == [
            "lightworks.settings.all",
            "lightworks.settings.max_threads",
            "lightworks.settings.sampler_probability_threshold",
            "lightworks.settings.unitary_precision",
        ]
        entry = idx.resolve("lightworks.settings.all")
        assert entry is not None
        assert entry.kind == "property"
        assert isinstance(entry.obj, property)

    def test_settings_attributes(self) -> None:
        """Checks annotated settings are indexed as attribute entries."""
        idx = get_index()
        expected = {
            "unitary_precision": "float",
            "sampler_probability_threshold": "float",
            "max_threads": "int | None",
        }
        objs = []
        for name, annotation in expected.items():
            entry = idx.resolve(f"lightworks.settings.{name}")
            assert entry is not None
            assert entry.kind == "attribute"
            assert isinstance(entry.obj, ApiAttribute)
            assert entry.obj.owner == "lightworks.settings"
            assert entry.obj.name == name
            assert entry.obj.annotation == annotation
            assert entry.summary == (
                f"Attribute of lightworks.settings ({annotation})"
            )
            objs.append(entry.obj)
        assert len({id(o) for o in objs}) == len(objs)
        for query in ["settings.max_threads", "max_threads"]:
            entry = idx.resolve(query)
            assert entry is not None
            assert entry.name == "lightworks.settings.max_threads"
        alias = idx.resolve("lw.settings.max_threads")
        assert alias is not None
        assert alias.name == "lightworks.settings.max_threads"
        assert "lightworks.settings.max_threads" in [
            e.name for e in idx.search("threads")
        ]
        assert all("frozen" not in e.name.lower() for e in idx.entries)
        assert all(
            e.name.startswith("lightworks.settings.")
            for e in idx.entries
            if e.kind == "attribute"
        )

    def test_public_text_keeps_strings(self) -> None:
        """Checks public_text leaves the contents of string literals alone."""
        text = (
            "fmt: str = 'lightworks.sdk.utils.x', hint: str = 'see typing.Any'"
        )
        assert get_index().public_text(text) == text
        mixed = (
            'a: lightworks.sdk.state.state.State = "lightworks.sdk.x", '
            "b: typing.Any = 'typing.Any'"
        )
        assert get_index().public_text(mixed) == (
            "a: lightworks.State = \"lightworks.sdk.x\", b: Any = 'typing.Any'"
        )

    def test_public_text_private_components_and_forward_refs(self) -> None:
        """Checks private path parts and forward references are cleaned."""
        idx = get_index()
        assert idx.public_text("p: pathlib._local.Path") == "p: pathlib.Path"
        assert (
            idx.public_text("ax: matplotlib.axes._axes.Axes")
            == "ax: matplotlib.axes.Axes"
        )
        assert (
            idx.public_text(
                "c: Union[ForwardRef('PhotonicCircuit'), ForwardRef('Unitary')]"
            )
            == "c: Union[lightworks.PhotonicCircuit, lightworks.Unitary]"
        )
        assert idx.public_text("x: ForwardRef('NotAThing')") == "x: NotAThing"

    def test_trailing_resolution_counts_inherited_implementations(
        self,
    ) -> None:
        """Checks members inherited from internal bases make names ambiguous."""
        idx = get_index()
        assert idx.resolve("get_experiments") is None
        assert idx.resolve("check_eigenvalues") is None
        close = idx.close_matches("get_experiments")
        assert "lightworks.tomography.StateTomography.get_experiments" in close
        assert "lightworks.tomography.GateFidelity.get_experiments" in close
        expected = {
            "herald": "lightworks.PhotonicCircuit.herald",
            "bs": "lightworks.PhotonicCircuit.bs",
            "Source": "lightworks.emulator.Source",
            "CNOT": "lightworks.qubit.CNOT",
            "max_threads": "lightworks.settings.max_threads",
        }
        for query, name in expected.items():
            entry = idx.resolve(query)
            assert entry is not None, query
            assert entry.name == name

    def test_search_prefix_only_words_dropped(self) -> None:
        """Checks words that are only the package prefix are ignored."""
        idx = get_index()
        for query in ["lw", "lw.", "lightworks", "lightworks.", "LW. "]:
            assert idx.search(query) == [], query
        assert [e.name for e in idx.search("lw. sampler")] == [
            e.name for e in idx.search("sampler")
        ]

    def test_close_matches_only_trailing(self) -> None:
        """Checks trailing matches are suggested without difflib padding."""
        idx = get_index()
        assert idx.resolve("n_modes") is None
        expected = {
            e.name
            for e in idx.entries
            if e.name.rpartition(".")[2] == "n_modes" and e.name in idx._owned
        }
        assert len(expected) >= 2
        assert set(idx.close_matches("n_modes")) == expected
        assert "lightworks.Sampler" in idx.close_matches("Samplr")

    def test_summary_is_first_paragraph(self) -> None:
        """Checks summaries contain the whole first docstring paragraph."""
        backend = get_index().resolve("lightworks.emulator.Backend")
        assert backend is not None
        assert backend.summary == (
            "Provide central location for selecting and interacting with "
            "different simulation backends."
        )
        module = get_index().resolve("lightworks.interferometers")
        assert module is not None
        assert module.summary.startswith(
            "For the simulation of noisy interferometric circuits,"
        )

    def test_search_ordering_and_word_match(self) -> None:
        """Checks non-member entries rank first and summaries match words."""
        idx = get_index()
        assert idx.search("source")[0].name == "lightworks.emulator.Source"
        assert "lightworks.Batch" not in [
            e.name for e in idx.search("bs", limit=100)
        ]

    def test_plugin_entries_indexed(self, test_plugin: Plugin) -> None:
        """Checks the API of an extension is indexed under its alias."""
        idx = ApiIndex(plugins=[test_plugin])
        for name, kind in [
            ("lightworks.testplugin", "module"),
            ("lightworks.testplugin.Device", "class"),
            ("lightworks.testplugin.Device.run", "method"),
            ("lightworks.testplugin.connect", "function"),
            ("lightworks.testplugin.DeviceError", "class"),
        ]:
            entry = idx.resolve(name)
            assert entry is not None, name
            assert entry.name == name
            assert entry.kind == kind, name
        for name, expected in [
            ("lw.testplugin.Device", "lightworks.testplugin.Device"),
            ("testplugin", "lightworks.testplugin"),
        ]:
            entry = idx.resolve(name)
            assert entry is not None, name
            assert entry.name == expected

    def test_plugin_real_package_name_resolves(
        self, test_plugin: Plugin
    ) -> None:
        """Checks the real import name of an extension is accepted."""
        idx = ApiIndex(plugins=[test_plugin])
        for name, expected in [
            ("lw_test_plugin.Device", "lightworks.testplugin.Device"),
            ("LW_TEST_PLUGIN", "lightworks.testplugin"),
            ("lw_test_plugin.job.Job", "lightworks.testplugin.job.Job"),
        ]:
            entry = idx.resolve(name)
            assert entry is not None, name
            assert entry.name == expected
        assert idx.resolve("lw_test_plugin_other.Device") is None
        assert "lightworks.testplugin.Device" in idx.close_matches(
            "lw_test_plugin.Devise"
        )

    def test_search_accepts_real_package_name(
        self, test_plugin: Plugin
    ) -> None:
        """Checks a search may name an extension by its real package."""
        idx = ApiIndex(plugins=[test_plugin])
        expected = "lightworks.testplugin.Device"
        assert idx.search("device")[0].name == expected
        assert idx.search("lw_test_plugin device")[0].name == expected
        assert idx.search("lw_test_plugin.device")[0].name == expected

    def test_plugin_returned_type(self, test_plugin: Plugin) -> None:
        """Checks a returned type of an extension is indexed by its alias."""
        idx = ApiIndex(plugins=[test_plugin])
        job = idx.resolve("Job")
        assert job is not None
        assert job.name == "lightworks.testplugin.job.Job"
        assert job.exported is False
        assert idx.resolve("lightworks.testplugin.job.Job.device") is not None
        assert idx.real_name(job.name) == "lw_test_plugin.job.Job"
        assert idx.real_name("lightworks.testplugin") == "lw_test_plugin"
        assert idx.real_name("lightworks.Sampler") == "lightworks.Sampler"

    @pytest.mark.parametrize(
        "name",
        [
            "lightworks.interferometers.dists.Gaussian",
            "lightworks.sdk.circuit.photonic_components.HeraldData",
        ],
    )
    def test_plugin_reexport_keeps_core_name(
        self, name: str, test_plugin: Plugin, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Checks a core object re-exported by an extension is not renamed."""
        core = ApiIndex(plugins=()).resolve(name)
        assert core is not None
        assert core.name == name
        last = name.rpartition(".")[2]
        module = test_plugin.module
        monkeypatch.setattr(module, last, core.obj, raising=False)
        monkeypatch.setattr(module, "__all__", [*module.__all__, last])
        idx = ApiIndex(plugins=[test_plugin])
        assert idx.canonical_name(core.obj) == name
        entry = idx.resolve(f"lw_test_plugin.{last}")
        assert entry is not None
        assert entry.name == name
        assert all(
            not e.name.startswith(f"lightworks.testplugin.{last}")
            for e in idx.entries
        )

    def test_plugin_faulty_all_does_not_break_index(
        self, test_plugin: Plugin, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Checks names an extension lists but does not define are skipped."""
        module = test_plugin.module
        monkeypatch.setattr(module, "__all__", [*module.__all__, "Missing", 3])
        idx = ApiIndex(plugins=[test_plugin])
        core = {e.name for e in ApiIndex(plugins=()).entries}
        assert core < {e.name for e in idx.entries}
        assert idx.resolve("lightworks.testplugin.Device") is not None
        assert idx.resolve("lightworks.testplugin.Missing") is None

    def test_plugins_only_add_entries(self, test_plugin: Plugin) -> None:
        """Checks an extension leaves the core entries unchanged."""
        core = {e.name for e in ApiIndex(plugins=()).entries}
        full = {e.name for e in ApiIndex(plugins=[test_plugin]).entries}
        assert core < full
        assert all(n.startswith("lightworks.testplugin") for n in full - core)


def _references(entry: ApiEntry, name: str) -> bool:
    """
    Checks whether the annotations of an entry mention a class name.

    Args:

        entry (ApiEntry) : The entry to inspect.

        name (str) : The class name to look for.

    Returns:

        bool : True if a rendered annotation contains the name as a word.

    """
    obj = entry.obj
    if isinstance(obj, property):
        obj = obj.fget
    elif inspect.isclass(obj):
        obj = vars(obj).get("__init__")
    try:
        annotations = getattr(obj, "__annotations__", None)
    except NameError:
        return False
    if not isinstance(annotations, dict):
        return False
    text = " ".join(
        a if isinstance(a, str) else repr(a) for a in annotations.values()
    )
    return re.search(rf"\b{re.escape(name)}\b", text) is not None
