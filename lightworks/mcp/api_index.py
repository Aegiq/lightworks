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
Introspection index over the public Lightworks API. Names are resolved only
by reading the namespaces of already imported lightworks modules and classes,
never by importing from input.
"""

import difflib
import inspect
import re
import sys
import typing
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from types import ModuleType
from typing import Literal

import lightworks
from lightworks.mcp import plugins as _plugins
from lightworks.mcp.plugins import Plugin
from lightworks.sdk.utils import exceptions as _exceptions

ApiKind = Literal[
    "module", "class", "function", "method", "property", "attribute", "object"
]

_ROOT = "lightworks"
_PREFIX = "lightworks."
_ALIASES = (_PREFIX, "lw.")
_MAX_LIMIT = 100
_MAX_PARTS = 32
_MEMBER_KINDS = frozenset({"method", "property", "attribute"})
_MISSING = object()
_UNDERLINE = re.compile(r"^([=\-~^*#])\1{2,}$")
_STDLIB_QUALIFIER = re.compile(r"\b(?:typing|collections\.abc)\.(?=\w)")
_ANY_DOTTED = re.compile(r"\b[A-Za-z_]\w*(?:\.\w+)+")
_STRING = re.compile(r"""('(?:[^'\\\n]|\\.)*'|"(?:[^"\\\n]|\\.)*")""")
_FORWARD_REF = re.compile(r"""ForwardRef\((['"])([\w.]+)\1[^()]*\)""")
_PREFIX_WORDS = frozenset({"lw", "lightworks", _PREFIX})


@dataclass(frozen=True, slots=True)
class ApiEntry:
    """
    A single public API object.

    Args:

        name (str) : The canonical qualified name of the object.

        kind (ApiKind) : The kind of object.

        obj (object) : The object itself.

        summary (str) : First paragraph of the object docstring as a single
            line, or an empty string.

        exported (bool, optional) : False for a returned type, a lightworks
            class named in the annotations of the public API but not
            exported, which is indexed under its shortest import path. The
            members of a returned type keep the default.

    """

    name: str
    kind: ApiKind
    obj: object
    summary: str
    exported: bool = True


@dataclass(frozen=True, slots=True)
class ApiAttribute:
    """
    Describes an annotated class attribute of a public object, such as a
    setting of lightworks.settings. It stands in for the attribute value so
    that each attribute has its own identity in the index.

    Args:

        owner (str) : The canonical name of the object owning the attribute.

        name (str) : The attribute name.

        annotation (str) : The rendered type annotation.

    """

    owner: str
    name: str
    annotation: str


def _kind(obj: object) -> ApiKind:
    """
    Classifies a module-level object.

    Args:

        obj (object) : The object to classify.

    Returns:

        ApiKind : The kind of the object.

    """
    if inspect.ismodule(obj):
        return "module"
    if inspect.isclass(obj):
        return "class"
    if callable(obj):
        return "function"
    return "object"


def _summary(obj: object) -> str:
    """
    Gets the first paragraph of an object docstring as a single line. A
    reStructuredText section title is skipped when other text follows it.

    Args:

        obj (object) : The object to summarise.

    Returns:

        str : The summary, or an empty string if there is no docstring.

    """
    doc = inspect.getdoc(obj)
    if not doc:
        return ""
    paragraphs = re.split(r"\n\s*\n", doc.strip())
    for paragraph in paragraphs:
        lines = paragraph.strip().splitlines()
        if len(lines) == 2 and _UNDERLINE.match(lines[1].strip()):
            continue
        return " ".join(paragraph.split())
    return paragraphs[0].strip().splitlines()[0].strip()


def _is_public(name: str) -> bool:
    """
    Checks whether a name is public.

    Args:

        name (str) : The attribute name.

    Returns:

        bool : True if the name does not start with an underscore.

    """
    return not name.startswith("_")


def _is_indexed(module_name: str, roots: tuple[str, ...]) -> bool:
    """
    Checks whether a module name belongs to one of the indexed packages.

    Args:

        module_name (str) : The module name.

        roots (tuple) : The names of the indexed top-level packages, which
            are lightworks and the package of each extension.

    Returns:

        bool : True for an indexed package and its submodules.

    """
    return any(
        module_name == root or module_name.startswith(f"{root}.")
        for root in roots
    )


def _allowed(obj: object, roots: tuple[str, ...]) -> bool:
    """
    Checks whether an object listed in a public __all__ may be indexed.

    Args:

        obj (object) : The object.

        roots (tuple) : The names of the indexed top-level packages.

    Returns:

        bool : False only for modules outside the indexed packages.

    """
    return not isinstance(obj, ModuleType) or _is_indexed(obj.__name__, roots)


def _drop_private_parts(dotted: str) -> str:
    """
    Removes underscore-prefixed components from a dotted path, except the
    last, e.g. pathlib._local.Path becomes pathlib.Path.

    Args:

        dotted (str) : The dotted path.

    Returns:

        str : The path without private components.

    """
    parts = dotted.split(".")
    kept = [p for p in parts[:-1] if not p.startswith("_")]
    return ".".join([*kept, parts[-1]])


def _strip_alias(text: str) -> str:
    """
    Removes a leading lightworks. or lw. prefix, ignoring case.

    Args:

        text (str) : The name.

    Returns:

        str : The name without the prefix.

    """
    lowered = text.lower()
    for alias in _ALIASES:
        if lowered.startswith(alias):
            return text[len(alias) :]
    return text


def _split(name: str) -> list[str] | None:
    """
    Splits a name into its public components.

    Args:

        name (str) : The name, with or without a prefix.

    Returns:

        list | None : The components, or None if the name is empty, too
            long or contains a private component.

    """
    text = name.strip()
    if text.count(".") >= _MAX_PARTS:
        return None
    text = _strip_alias(text)
    parts = text.split(".")
    if not all(p and _is_public(p) for p in parts):
        return None
    return parts


def _annotated(entry: ApiEntry, roots: tuple[str, ...]) -> object:
    """
    Gets the function carrying the annotations of a callable or property
    entry. For a class this is its __init__, if defined in an indexed
    package.

    Args:

        entry (ApiEntry) : The entry.

        roots (tuple) : The names of the indexed top-level packages.

    Returns:

        object : The function, or None if the entry has no annotations to
            read.

    """
    obj = entry.obj
    if entry.kind in {"function", "method"}:
        return obj
    if entry.kind == "property" and isinstance(obj, property):
        return obj.fget
    if entry.kind == "class" and inspect.isclass(obj):
        for base in inspect.getmro(obj):
            init = vars(base).get("__init__")
            if init is not None:
                return init if _is_indexed(base.__module__, roots) else None
    return None


def _referenced_classes(func: object) -> list[type]:
    """
    Finds the classes named in the annotations of a function, including
    generic arguments and union members. Annotations are never evaluated: a
    string or forward reference naming a bare identifier is looked up in
    the namespace of the already imported module defining the function, and
    other strings are skipped.

    Args:

        func (object) : The function carrying the annotations.

    Returns:

        list : The classes found, in order of first appearance.

    """
    try:
        annotations = getattr(func, "__annotations__", None)
    except NameError:
        return []
    if not isinstance(annotations, dict):
        return []
    module = sys.modules.get(str(getattr(func, "__module__", "")))
    namespace = vars(module) if isinstance(module, ModuleType) else {}
    queue: list[object] = list(annotations.values())
    seen: set[int] = set()
    found: list[type] = []
    index = 0
    while index < len(queue):
        item = queue[index]
        index += 1
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, typing.ForwardRef):
            item = item.__forward_arg__
        if isinstance(item, str):
            item = namespace.get(item) if item.isidentifier() else None
            if isinstance(item, str):
                continue
        if isinstance(item, list | tuple):
            queue += item
            continue
        origin = typing.get_origin(item)
        if origin is not typing.Literal:
            queue += [origin, *typing.get_args(item)]
        if inspect.isclass(item):
            found.append(item)
    return found


def _import_path(cls: type, roots: tuple[str, ...]) -> str | None:
    """
    Finds the shortest real import path of a public class of an indexed
    package, using only modules that are already imported.

    Args:

        cls (type) : The class.

        roots (tuple) : The names of the indexed top-level packages.

    Returns:

        str | None : The path, as module.Name for the shortest module on the
            path of the defining module, other than its top-level package,
            that binds the class under its own name, or None if there is
            none or the class or a module on the path is private.

    """
    module = getattr(cls, "__module__", None)
    name = getattr(cls, "__name__", None)
    if (
        not isinstance(module, str)
        or not isinstance(name, str)
        or not _is_indexed(module, roots)
        or not _is_public(name)
    ):
        return None
    parts = module.split(".")
    for end in range(2, len(parts) + 1):
        if not _is_public(parts[end - 1]):
            return None
        path = ".".join(parts[:end])
        loaded = sys.modules.get(path)
        if isinstance(loaded, ModuleType) and vars(loaded).get(name) is cls:
            return f"{path}.{name}"
    return None


def _subclasses(classes: list[object]) -> list[type]:
    """
    Finds every subclass of some classes, at any depth, among the classes
    that are already defined. Nothing is imported.

    Args:

        classes (list) : The classes. Other objects are ignored.

    Returns:

        list : The subclasses, in order of discovery, without duplicates
            and excluding the given classes.

    """
    queue = [c for c in classes if isinstance(c, type)]
    seen = {id(c) for c in queue}
    found: list[type] = []
    index = 0
    while index < len(queue):
        cls = queue[index]
        index += 1
        subclasses: list[type] = type.__subclasses__(cls)
        for sub in subclasses:
            if id(sub) not in seen:
                seen.add(id(sub))
                queue.append(sub)
                found.append(sub)
    return found


def _own_attribute(obj: object, name: str, roots: tuple[str, ...]) -> object:
    """
    Reads an attribute from the namespace of a module or class of an indexed
    package. Instances, foreign modules and foreign classes are never
    traversed, and no attribute lookup hooks are run.

    Args:

        obj (object) : The module or class.

        name (str) : The attribute name.

        roots (tuple) : The names of the indexed top-level packages.

    Returns:

        object : The attribute, or a sentinel if it cannot be read.

    """
    if isinstance(obj, ModuleType):
        owner = obj.__name__
    elif inspect.isclass(obj):
        owner = obj.__module__
    else:
        return _MISSING
    if not _is_indexed(owner, roots):
        return _MISSING
    return vars(obj).get(name, _MISSING)


class ApiIndex:
    """
    Index of every public object in the imported lightworks package and in
    the extensions documented with it. An extension is indexed under the
    name it is bound to on lightworks, such as lightworks.remote.

    Args:

        plugins (Sequence | None, optional) : The extensions to index.
            Defaults to those installed in this environment.

    """

    def __init__(self, plugins: Sequence[Plugin] | None = None) -> None:
        if plugins is None:
            plugins = _plugins.get_discovery().plugins
        self._plugins = tuple(plugins)
        self._roots = (_ROOT, *(p.package for p in self._plugins))
        packages = "|".join(re.escape(root) for root in self._roots)
        self._dotted = re.compile(rf"\b(?:{packages})(?:\.\w+)+")
        self._entries: dict[str, ApiEntry] = {}
        self._by_id: dict[int, ApiEntry] = {}
        self._paths: dict[str, str] = {}
        self._owned: set[str] = set()
        self._owned_ids: set[int] = set()
        self._children: dict[str, list[ApiEntry]] = {}
        self._lower: dict[str, list[str]] = {}
        self._by_last: dict[str, list[ApiEntry]] = {}
        self._build()

    @property
    def entries(self) -> list[ApiEntry]:
        """All entries, including members, sorted by name."""
        return sorted(self._entries.values(), key=lambda e: e.name)

    def _add(self, entry: ApiEntry) -> None:
        """
        Adds an entry to the lookup tables.

        Args:

            entry (ApiEntry) : The entry to add.

        """
        self._entries[entry.name] = entry
        parent, _, last = entry.name.rpartition(".")
        self._children.setdefault(parent, []).append(entry)
        short = entry.name.removeprefix(_PREFIX).lower()
        self._lower.setdefault(entry.name.lower(), []).append(entry.name)
        self._lower.setdefault(short, []).append(entry.name)
        self._by_last.setdefault(last.lower(), []).append(entry)

    def _build(self) -> None:
        """Collects all public objects and their members."""
        root = ApiEntry(_ROOT, "module", lightworks, _summary(lightworks))
        self._by_id[id(lightworks)] = root
        self._add(root)
        core: list[tuple[str, object]] = [
            (f"{_PREFIX}{n}", getattr(lightworks, n))
            for n in lightworks.__all__
            if _is_public(n)
        ]
        core += [
            (f"{_PREFIX}{n}", obj)
            for n, obj in vars(_exceptions).items()
            if _is_public(n)
            and inspect.isclass(obj)
            and issubclass(obj, Exception)
            and obj.__module__ == _exceptions.__name__
        ]
        pairs: list[tuple[str, object]] = []
        visited: set[int] = {id(lightworks)}
        index = 0
        for seeds in [core, *map(self._plugin_seeds, self._plugins)]:
            pairs += [(n, obj) for n, obj in seeds if self._allowed(obj)]
            while index < len(pairs):
                name, obj = pairs[index]
                index += 1
                if not isinstance(obj, ModuleType) or id(obj) in visited:
                    continue
                visited.add(id(obj))
                children = [
                    (f"{name}.{n}", getattr(obj, n, _MISSING))
                    for n in getattr(obj, "__all__", [])
                    if isinstance(n, str) and _is_public(n)
                ]
                pairs += [
                    (n, c)
                    for n, c in children
                    if c is not _MISSING and self._allowed(c)
                ]

        with_members: list[ApiEntry] = []
        for name, obj in pairs:
            if id(obj) in self._by_id or self._is_borrowed(name, obj):
                continue
            entry = ApiEntry(name, _kind(obj), obj, _summary(obj))
            self._by_id[id(obj)] = entry
            self._add(entry)
            if entry.kind in {"class", "function"}:
                self._add_path(entry)
            if entry.kind in {"class", "object"}:
                with_members.append(entry)
        for entry in with_members:
            cls = entry.obj if entry.kind == "class" else type(entry.obj)
            if inspect.isclass(cls):
                self._add_members(entry, cls)
        self._add_returned_types()
        for entry in with_members:
            if entry.kind == "object":
                self._add_attributes(entry, type(entry.obj))

    def _allowed(self, obj: object) -> bool:
        """
        Checks whether an object listed in a public __all__ may be indexed.

        Args:

            obj (object) : The object.

        Returns:

            bool : False only for modules outside the indexed packages.

        """
        return _allowed(obj, self._roots)

    @staticmethod
    def _plugin_seeds(plugin: Plugin) -> list[tuple[str, object]]:
        """
        Gets the objects an extension is indexed from: its package, and the
        public exceptions defined in the extension and bound on the package,
        which need not be listed in its __all__.

        Args:

            plugin (Plugin) : The extension.

        Returns:

            list : Pairs of canonical name and object.

        """
        seeds: list[tuple[str, object]] = [(plugin.alias, plugin.module)]
        seeds += [
            (f"{plugin.alias}.{n}", obj)
            for n, obj in vars(plugin.module).items()
            if _is_public(n)
            and inspect.isclass(obj)
            and issubclass(obj, Exception)
            and _is_indexed(obj.__module__, (plugin.package,))
        ]
        return seeds

    def _is_borrowed(self, name: str, obj: object) -> bool:
        """
        Checks whether a name under an extension refers to a class or
        function defined in lightworks itself, which is only indexed under
        the name lightworks gives it.

        Args:

            name (str) : The canonical name the object was found under.

            obj (object) : The object.

        Returns:

            bool : True if the object should not be indexed under the name.

        """
        return (
            self.real_name(name) != name
            and (inspect.isclass(obj) or inspect.isroutine(obj))
            and _is_indexed(str(getattr(obj, "__module__", "")), (_ROOT,))
        )

    def _to_alias(self, text: str) -> str:
        """
        Rewrites a name starting with the real package of an extension to
        start with the name the extension is indexed under, ignoring case.

        Args:

            text (str) : The name, e.g. lightworks_remote.QPU.

        Returns:

            str : The name, e.g. lightworks.remote.QPU, unchanged if it does
                not start with the package of an extension.

        """
        lowered = text.lower()
        for plugin in self._plugins:
            package = plugin.package.lower()
            if lowered == package or lowered.startswith(f"{package}."):
                return plugin.alias + text[len(package) :]
        return text

    def real_name(self, name: str) -> str:
        """
        Converts a canonical name into the path it can be imported from.

        Args:

            name (str) : The canonical name, e.g. lightworks.remote.QPU.

        Returns:

            str : The name with the alias of an extension replaced by its
                real package, e.g. lightworks_remote.QPU. Other names are
                returned unchanged.

        """
        for plugin in self._plugins:
            if _is_indexed(name, (plugin.alias,)):
                return plugin.package + name[len(plugin.alias) :]
        return name

    def _add_returned_types(self) -> None:
        """
        Adds the returned types: public classes of the indexed packages
        named in the annotations of indexed callables and properties, and
        the public subclasses of those classes that are already imported,
        which are not otherwise indexed. Each is added under its shortest
        import path with its members, repeating over the new entries until
        no new class is found.
        """
        pending = list(self._entries.values())
        index = 0
        while True:
            while index < len(pending):
                entry = pending[index]
                index += 1
                annotated = _annotated(entry, self._roots)
                for cls in _referenced_classes(annotated):
                    pending += self._add_returned(cls)
            returned = [e.obj for e in pending if not e.exported]
            added: list[ApiEntry] = []
            for cls in _subclasses(returned):
                added += self._add_returned(cls)
            if not added:
                return
            pending += added

    def _add_returned(self, cls: type) -> list[ApiEntry]:
        """
        Adds a class as a returned type if it is a public class of an
        indexed package with an import path that is not already indexed. A
        class of an extension is named under the alias of the extension.

        Args:

            cls (type) : The class.

        Returns:

            list : The new class entry followed by its members, or an empty
                list if the class was not added.

        """
        if id(cls) in self._by_id:
            return []
        path = _import_path(cls, self._roots)
        if path is None:
            return []
        name = self._to_alias(path)
        if name in self._entries:
            return []
        found = ApiEntry(name, "class", cls, _summary(cls), False)
        self._by_id[id(cls)] = found
        self._add(found)
        self._add_path(found)
        self._add_members(found, cls)
        return [found, *self._children.get(name, [])]

    def _add_path(self, entry: ApiEntry) -> None:
        """
        Records the defining module path of a class or function, so that
        paths rendered in signatures can be shown by their canonical name.

        Args:

            entry (ApiEntry) : The class or function entry.

        """
        module = getattr(entry.obj, "__module__", None)
        qualname = getattr(entry.obj, "__qualname__", None)
        if isinstance(module, str) and isinstance(qualname, str):
            self._paths.setdefault(f"{module}.{qualname}", entry.name)

    def _add_members(self, entry: ApiEntry, cls: type) -> None:
        """
        Adds the public methods and properties of a class as members of an
        entry, including those inherited from base classes defined in the
        indexed packages.

        Args:

            entry (ApiEntry) : The class or object entry owning the members.

            cls (type) : The class to read members from.

        """
        seen: set[str] = set()
        for base in inspect.getmro(cls):
            if not _is_indexed(base.__module__, self._roots):
                continue
            for name, raw in vars(base).items():
                if not _is_public(name) or name in seen:
                    continue
                if isinstance(raw, property):
                    kind: ApiKind = "property"
                    obj: object = raw
                elif isinstance(raw, staticmethod | classmethod):
                    kind = "method"
                    obj = raw.__func__
                elif inspect.isfunction(raw):
                    kind = "method"
                    obj = raw
                else:
                    continue
                seen.add(name)
                member = ApiEntry(
                    f"{entry.name}.{name}", kind, obj, _summary(obj)
                )
                self._add(member)
                if base is cls:
                    self._owned.add(member.name)
                    self._owned_ids.add(id(obj))

    def _add_attributes(self, entry: ApiEntry, cls: type) -> None:
        """
        Adds the public annotated data attributes defined on the class of an
        object entry as attribute members. Values are not read.

        Args:

            entry (ApiEntry) : The object entry owning the attributes.

            cls (type) : The class of the object.

        """
        if not _is_indexed(cls.__module__, self._roots):
            return
        try:
            annotations = inspect.get_annotations(cls)
        except NameError:
            return
        namespace = vars(cls)
        for name, annotation in annotations.items():
            member_name = f"{entry.name}.{name}"
            raw = namespace.get(name, _MISSING)
            if (
                not _is_public(name)
                or member_name in self._entries
                or raw is _MISSING
                or callable(raw)
                or isinstance(raw, property | staticmethod | classmethod)
            ):
                continue
            text = (
                annotation
                if isinstance(annotation, str)
                else inspect.formatannotation(annotation)
            )
            text = self.public_text(text)
            attribute = ApiAttribute(entry.name, name, text)
            member = ApiEntry(
                member_name,
                "attribute",
                attribute,
                f"Attribute of {entry.name} ({text})",
            )
            self._add(member)
            self._owned.add(member_name)
            self._owned_ids.add(id(attribute))

    def _is_primary(self, entry: ApiEntry) -> bool:
        """
        Checks whether an entry is not an inherited alias of a member.

        Args:

            entry (ApiEntry) : The entry.

        Returns:

            bool : True for non-member entries and members defined on their
                own class.

        """
        return entry.kind not in _MEMBER_KINDS or entry.name in self._owned

    def _is_shadowed(self, entry: ApiEntry) -> bool:
        """
        Checks whether an entry is an inherited alias of an owned member.

        Args:

            entry (ApiEntry) : The entry.

        Returns:

            bool : True if the member is also listed under its owning class.

        """
        return not self._is_primary(entry) and id(entry.obj) in self._owned_ids

    def members(self, entry: ApiEntry) -> list[ApiEntry]:
        """
        Get the direct public members of a class, module or object entry.

        Args:

            entry (ApiEntry) : The class, module or object entry.

        Returns:

            list : Member entries sorted by name, empty for other kinds.

        """
        if entry.kind not in {"class", "module", "object"}:
            return []
        return sorted(self._children.get(entry.name, []), key=lambda e: e.name)

    def canonical_name(self, obj: object) -> str | None:
        """
        Get the canonical name of a module-level object by identity.

        Args:

            obj (object) : The object.

        Returns:

            str | None : The canonical name, or None if it is not indexed.

        """
        entry = self._by_id.get(id(obj))
        return None if entry is None else entry.name

    def public_path(self, dotted: str) -> str:
        """
        Converts a qualified path in an indexed package into the name to
        show to users.

        Args:

            dotted (str) : A path such as one rendered in a signature, e.g.
                lightworks.sdk.state.state.State.

        Returns:

            str : The canonical name if the object is indexed, otherwise the
                last component of the path.

        """
        if dotted in self._entries:
            return dotted
        return self._paths.get(dotted, dotted.rpartition(".")[2])

    def public_text(self, text: str) -> str:
        """
        Rewrites rendered code, such as a signature or annotation, to use
        public names.

        Args:

            text (str) : The rendered code.

        Returns:

            str : The text with forward references replaced by names, every
                qualified path in an indexed package replaced as by
                public_path, the typing and collections.abc qualifiers and
                private path components removed. String literals are left
                unchanged.

        """
        text = _FORWARD_REF.sub(lambda m: self._forward_ref(m.group(2)), text)
        pieces = _STRING.split(text)
        return "".join(
            piece if i % 2 else self._public_code(piece)
            for i, piece in enumerate(pieces)
        )

    def _public_code(self, code: str) -> str:
        """
        Rewrites rendered code that contains no string literals.

        Args:

            code (str) : The code.

        Returns:

            str : The code using public names.

        """
        code = _STDLIB_QUALIFIER.sub("", code)
        code = self._dotted.sub(lambda m: self.public_path(m.group(0)), code)
        return _ANY_DOTTED.sub(lambda m: _drop_private_parts(m.group(0)), code)

    def _forward_ref(self, name: str) -> str:
        """
        Gets the name to show for the target of a forward reference.

        Args:

            name (str) : The referenced name.

        Returns:

            str : The canonical name if the name resolves to an indexed
                class, otherwise the name unchanged.

        """
        entry = self.resolve(name)
        if entry is not None and entry.kind == "class":
            return entry.name
        return name

    def resolve(self, name: str) -> ApiEntry | None:
        """
        Find the entry for a name, tolerating common variations.

        Args:

            name (str) : The name, with or without a lightworks. or lw.
                prefix. Bare or partial names are accepted when they match
                one entry, and so is the real package name of an extension
                in place of its lightworks name.

        Returns:

            ApiEntry | None : The matching entry, or None if not found or
                ambiguous.

        """
        parts = _split(self._to_alias(name.strip()))
        if parts is None:
            return None
        return (
            self._resolve_exact(parts)
            or self._resolve_alias(parts)
            or self._resolve_trailing(parts)
        )

    def _resolve_exact(self, parts: list[str]) -> ApiEntry | None:
        """
        Resolves a canonical name, ignoring case when unambiguous.

        Args:

            parts (list) : The name components without prefix.

        Returns:

            ApiEntry | None : The entry, or None.

        """
        joined = ".".join(parts)
        entry = self._entries.get(_PREFIX + joined)
        if entry is not None:
            return entry
        matches = set(self._lower.get((_PREFIX + joined).lower(), []))
        matches |= set(self._lower.get(joined.lower(), []))
        if len(matches) == 1:
            return self._entries[matches.pop()]
        return None

    def _resolve_alias(self, parts: list[str]) -> ApiEntry | None:
        """
        Resolves an alias path by walking lightworks modules and classes.

        Args:

            parts (list) : The name components without prefix.

        Returns:

            ApiEntry | None : The entry of the object reached, or None.

        """
        obj: object = lightworks
        entry: ApiEntry | None = self._entries[_ROOT]
        for part in parts:
            child = (
                None
                if entry is None
                else self._entries.get(f"{entry.name}.{part}")
            )
            if child is not None:
                entry, obj = child, child.obj
                continue
            obj = _own_attribute(obj, part, self._roots)
            if obj is _MISSING:
                return None
            entry = self._by_id.get(id(obj))
        return entry

    def _resolve_trailing(self, parts: list[str]) -> ApiEntry | None:
        """
        Resolves a bare or partial name by the trailing components of the
        entry names. Entries sharing one object count once, so inherited
        aliases do not make a name ambiguous, but distinct implementations
        do.

        Args:

            parts (list) : The name components without prefix.

        Returns:

            ApiEntry | None : The single best match, or None if there is no
                match or several equally good ones.

        """
        suffix = "." + ".".join(parts)
        candidates = [
            e
            for e in self._entries.values()
            if e.name.lower().endswith(suffix.lower())
        ]
        exact = [e for e in candidates if e.name.endswith(suffix)]
        candidates = exact or candidates
        top = [e for e in candidates if e.kind not in _MEMBER_KINDS]
        candidates = top or candidates
        if len({id(e.obj) for e in candidates}) != 1:
            return None
        return min(
            candidates,
            key=lambda e: (not self._is_primary(e), len(e.name), e.name),
        )

    def search(self, query: str, limit: int = 20) -> list[ApiEntry]:
        """
        Search entry names and summaries.

        Args:

            query (str) : Words which must each match part of the name or a
                whole word of the summary, ignoring case. A leading lw. is
                treated as lightworks., a leading real package name of an
                extension as its lightworks name, and words that are only
                the package prefix are ignored.

            limit (int, optional) : Maximum results, clamped to 1-100.

        Returns:

            list : Matching entries, best match first.

        """
        words = [
            _PREFIX + w[3:] if w.startswith("lw.") else self._to_alias(w)
            for w in query.lower().split()
        ]
        words = [w for w in words if w not in _PREFIX_WORDS]
        if not words:
            return []
        limit = max(1, min(limit, _MAX_LIMIT))
        full = " ".join(words)
        patterns = [re.compile(rf"(?<!\w){re.escape(w)}(?!\w)") for w in words]
        best: dict[int, tuple[int, bool, ApiEntry]] = {}
        for entry in self._entries.values():
            name = entry.name.lower()
            last = name.rpartition(".")[2]
            owned = entry.name in self._owned
            if entry.kind in _MEMBER_KINDS and not owned:
                name = last
            summary = entry.summary.lower()
            if not all(
                w in name or p.search(summary)
                for w, p in zip(words, patterns, strict=True)
            ):
                continue
            if full in {last, name}:
                rank = 0
            elif last.startswith(full):
                rank = 1
            elif all(w in name for w in words):
                rank = 2
            else:
                rank = 3
            key = id(entry.obj)
            current = best.get(key)
            if current is None:
                best[key] = (rank, owned, entry)
                continue
            c_rank, c_owned, _ = current
            keep_rank = min(rank, c_rank)
            if owned and not c_owned:
                best[key] = (keep_rank, True, entry)
            elif owned == c_owned and rank < c_rank:
                best[key] = (keep_rank, owned, entry)
            else:
                best[key] = (keep_rank, c_owned, current[2])
        ranked = sorted(
            best.values(),
            key=lambda t: (
                t[0],
                t[2].kind in _MEMBER_KINDS,
                len(t[2].name),
                t[2].name,
            ),
        )
        return [t[2] for t in ranked[:limit]]

    def close_matches(self, name: str, n: int = 5) -> list[str]:
        """
        Suggest canonical names similar to a given name.

        Args:

            name (str) : The name to match.

            n (int, optional) : Maximum number of suggestions.

        Returns:

            list : Canonical names, closest first. If any entries have
                trailing components matching the name, only those are
                returned; otherwise similar spellings are suggested.

        """
        text = _strip_alias(self._to_alias(name.strip()))
        lowered = text.lower()
        if not lowered:
            return []
        result: list[str] = []

        def add(entries: list[ApiEntry]) -> None:
            """
            Appends new suggestions, owning entries and exact case first,
            skipping inherited aliases of owned members.

            Args:

                entries (list) : The candidate entries.

            """
            ranked = sorted(
                entries,
                key=lambda e: (
                    not self._is_primary(e),
                    not e.name.endswith(f".{text}"),
                    e.kind in _MEMBER_KINDS,
                    len(e.name),
                    e.name,
                ),
            )
            for entry in ranked:
                if entry.name not in result and not self._is_shadowed(entry):
                    result.append(entry.name)

        trailing = [
            e
            for e in self._entries.values()
            if e.name.lower().endswith(f".{lowered}")
        ]
        firsts: dict[int, ApiEntry] = {}
        for entry in sorted(
            trailing,
            key=lambda e: (not self._is_primary(e), len(e.name), e.name),
        ):
            firsts.setdefault(id(entry.obj), entry)
        add(list(firsts.values()))
        add(trailing)
        if result:
            return result[:n]
        last = lowered.rpartition(".")[2]
        for key in difflib.get_close_matches(last, list(self._by_last), n=n):
            add(self._by_last[key])
        for key in difflib.get_close_matches(lowered, list(self._lower), n=n):
            add([self._entries[c] for c in self._lower[key]])
        return result[:n]


@cache
def get_index() -> ApiIndex:
    """
    Get the shared API index, built on first use.

    Returns:

        ApiIndex : The cached index.

    """
    return ApiIndex()
