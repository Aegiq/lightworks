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


"""Plain-text tool functions answering questions about Lightworks."""

import ast
import inspect
import platform
import textwrap
from collections.abc import Callable

import lightworks
from lightworks.mcp import guides, plugins
from lightworks.mcp.api_index import ApiAttribute, ApiEntry, ApiIndex, get_index
from lightworks.qubit.converter import QISKIT_INSTALLED

_CALLABLE_KINDS = {"class", "function", "method"}
_LISTED_KINDS = {"module", "class", "function", "object"}
_ECHO_LIMIT = 80
_LINE_WIDTH = 88
_MISSING = object()


def _line(entry: ApiEntry) -> str:
    """
    Formats an entry as a single Markdown list item.

    Args:

        entry (ApiEntry) : The entry.

    Returns:

        str : The list item, with the summary when there is one.

    """
    text = f"- `{entry.name}` ({entry.kind})"
    return f"{text}: {entry.summary}" if entry.summary else text


def _echo(text: str) -> str:
    """
    Shortens user input before it is echoed back in a message.

    Args:

        text (str) : The input.

    Returns:

        str : The input, cut to 80 characters followed by an ellipsis when
            longer.

    """
    if len(text) <= _ECHO_LIMIT:
        return text
    return f"{text[:_ECHO_LIMIT]}…"


def _public(text: str, index: ApiIndex) -> str:
    """
    Replaces qualified lightworks paths in rendered code with public names.

    Args:

        text (str) : The rendered text.

        index (ApiIndex) : The index used to find canonical names.

    Returns:

        str : The text with internal module paths and the typing and
            collections.abc qualifiers removed.

    """
    return index.public_text(text)


def _always_raises(func: Callable[..., object]) -> bool:
    """
    Checks from its source whether a function body only raises an error,
    as done by setters that forbid modification. The function is not run.

    Args:

        func (Callable) : The function.

    Returns:

        bool : True if the body, ignoring a docstring, is one raise statement.

    """
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    except (OSError, TypeError, SyntaxError):
        return False
    node = tree.body[0] if tree.body else None
    if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        return False
    body = node.body
    if ast.get_docstring(node) is not None:
        body = body[1:]
    return len(body) == 1 and isinstance(body[0], ast.Raise)


def _parameters(signature: inspect.Signature) -> list[str]:
    """
    Renders the parameters of a signature, including the / and * markers.

    Args:

        signature (inspect.Signature) : The signature.

    Returns:

        list : One string per parameter or marker.

    """
    result: list[str] = []
    pending_slash = False
    star_needed = True
    for param in signature.parameters.values():
        if param.kind == param.POSITIONAL_ONLY:
            pending_slash = True
        elif pending_slash:
            result.append("/")
            pending_slash = False
        if param.kind == param.VAR_POSITIONAL:
            star_needed = False
        elif param.kind == param.KEYWORD_ONLY and star_needed:
            result.append("*")
            star_needed = False
        result.append(str(param))
    if pending_slash:
        result.append("/")
    return result


class _Code:
    """
    Annotation text shown as written, without the quotes repr would add.

    Args:

        text (str) : The annotation text.

    """

    __slots__ = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text

    def __repr__(self) -> str:
        return self.text


def _unquote(annotation: object, index: ApiIndex) -> object:
    """
    Converts a string annotation into unquoted code, using the canonical
    name when it names an indexed class.

    Args:

        annotation (object) : The annotation from a signature.

        index (ApiIndex) : The index used to find canonical names.

    Returns:

        object : The annotation, unchanged unless it is a string.

    """
    if not isinstance(annotation, str):
        return annotation
    if annotation.isidentifier():
        entry = index.resolve(annotation)
        if (
            entry is not None
            and entry.kind == "class"
            and entry.name.rpartition(".")[2] == annotation
        ):
            return _Code(entry.name)
    return _Code(annotation)


def _format_signature(
    name: str, signature: inspect.Signature, index: ApiIndex
) -> str:
    """
    Renders a call signature, one parameter per line when it is long.

    Args:

        name (str) : The name of the callable.

        signature (inspect.Signature) : The signature.

        index (ApiIndex) : The index used to find canonical names.

    Returns:

        str : The rendered signature.

    """
    signature = signature.replace(
        parameters=[
            p.replace(annotation=_unquote(p.annotation, index))
            for p in signature.parameters.values()
        ],
        return_annotation=_unquote(signature.return_annotation, index),
    )
    params = [_public(p, index) for p in _parameters(signature)]
    returns = _public(
        str(signature.replace(parameters=[])).removeprefix("()"), index
    )
    one_line = f"{name}({', '.join(params)}){returns}"
    if len(one_line) <= _LINE_WIDTH:
        return one_line
    body = "".join(f"    {p},\n" for p in params)
    return f"{name}(\n{body}){returns}"


def _signature(entry: ApiEntry, index: ApiIndex) -> str | None:
    """
    Renders the signature of a callable or the type of a property.

    Args:

        entry (ApiEntry) : The entry.

        index (ApiIndex) : The index used to find canonical names.

    Returns:

        str | None : The signature, or None if it cannot be determined.

    """
    last = entry.name.rpartition(".")[2]
    if entry.kind == "attribute" and isinstance(entry.obj, ApiAttribute):
        return _attribute_line(entry.obj, index)
    if entry.kind in _CALLABLE_KINDS and callable(entry.obj):
        try:
            signature = inspect.signature(entry.obj)
        except (TypeError, ValueError, NameError):
            return None
        return _format_signature(last, signature, index)
    if entry.kind == "property" and isinstance(entry.obj, property):
        fget = entry.obj.fget
        if fget is None:
            return None
        try:
            annotation = getattr(fget, "__annotations__", {}).get("return")
        except NameError:
            return None
        if annotation is None:
            return None
        if not isinstance(annotation, str):
            annotation = inspect.formatannotation(annotation)
        return _public(f"{last}: {annotation}", index)
    return None


def _attribute_line(attribute: ApiAttribute, index: ApiIndex) -> str:
    """
    Renders an attribute with its annotation and current value, read from
    the already indexed owning object.

    Args:

        attribute (ApiAttribute) : The attribute.

        index (ApiIndex) : The index holding the owning object.

    Returns:

        str : The attribute line, without a value if it cannot be read.

    """
    line = f"{attribute.name}: {attribute.annotation}"
    owner = index.resolve(attribute.owner)
    if owner is None:
        return line
    value = getattr(owner.obj, attribute.name, _MISSING)
    if value is _MISSING:
        return line
    return f"{line} = {value!r}"


def _description(entry: ApiEntry) -> str:
    """
    Gets the documentation text of an entry.

    Args:

        entry (ApiEntry) : The entry.

    Returns:

        str : The docstring, or for an attribute a pointer to its owner.

    """
    if isinstance(entry.obj, ApiAttribute):
        owner = entry.obj.owner
        return (
            f'Attribute of `{owner}`. See `get_api_docs("{owner}")` for '
            "the documentation of the owning object."
        )
    return inspect.getdoc(entry.obj) or "No documentation available."


def _public_bases(cls: type, index: ApiIndex) -> list[str]:
    """
    Gets the names of the direct bases of a class to show to users. A
    private base that is not indexed is replaced by its nearest public
    ancestors.

    Args:

        cls (type) : The class.

        index (ApiIndex) : The index used to find canonical names.

    Returns:

        list : Canonical or bare names without duplicates, excluding object.

    """
    names: list[str] = []
    for base in cls.__bases__:
        if base is object:
            continue
        name = index.canonical_name(base)
        if name is not None:
            found = [name]
        elif base.__name__.startswith("_"):
            found = _public_bases(base, index)
        else:
            found = [base.__name__]
        names += [n for n in found if n not in names]
    return names


def _details(entry: ApiEntry, index: ApiIndex) -> list[str]:
    """
    Gets the extra header lines for an entry: the bases of a class or
    whether a property can be set.

    Args:

        entry (ApiEntry) : The entry.

        index (ApiIndex) : The index used to find canonical names.

    Returns:

        list : The header lines, possibly empty.

    """
    if entry.kind == "class" and inspect.isclass(entry.obj):
        bases = _public_bases(entry.obj, index)
        return [f"Bases: {', '.join(bases)}"] if bases else []
    if entry.kind == "property" and isinstance(entry.obj, property):
        fset = entry.obj.fset
        writable = fset is not None and not _always_raises(fset)
        access = "read/write" if writable else "read-only"
        return [f"Access: {access}"]
    return []


def get_version() -> str:
    """
    Report the installed Lightworks, Python and qiskit versions, and the
    extensions documented alongside Lightworks.

    Returns:

        str : A short multi-line version report, with a line for each
            extension that is installed but could not be loaded.

    """
    qiskit = "installed" if QISKIT_INSTALLED else "not installed"
    discovery = plugins.get_discovery()
    extensions = ", ".join(
        f"{p.name} ({p.package} {p.version})" for p in discovery.plugins
    )
    lines = [
        f"Lightworks version: {lightworks.__version__}",
        f"Python version: {platform.python_version()}",
        f"qiskit: {qiskit}",
        f"Extensions: {extensions or 'none'}",
    ]
    lines += [
        f"Extension not loaded: {f.name} ({f.reason})"
        for f in discovery.failures
    ]
    return "\n".join(lines)


def search_api(query: str, limit: int = 20) -> str:
    """
    Search the public Lightworks API by name and summary.

    Args:

        query (str) : Words which must each match part of a name or a whole
            word of a summary.

        limit (int, optional) : Maximum number of results.

    Returns:

        str : One line per result, or a message if nothing matched.

    """
    results = get_index().search(query, limit)
    if not results:
        return (
            f"No public API matches '{_echo(query)}'. "
            "Try a shorter or different term."
        )
    return "\n".join(_line(entry) for entry in results)


def get_api_docs(name: str) -> str:
    """
    Get the signature and documentation of a public API object.

    Args:

        name (str) : The name of the object, with or without the lightworks.
            or lw. prefix. Bare names are accepted when unambiguous.

    Returns:

        str : Markdown documentation, or suggestions if the name is unknown.

    """
    index = get_index()
    entry = index.resolve(name)
    if entry is None:
        close = index.close_matches(name)
        if close:
            suggestions = "\n".join(f"- `{n}`" for n in close)
            return (
                f"No public API object named '{_echo(name)}'.\n\n"
                f"Did you mean:\n{suggestions}"
            )
        return (
            f"No public API object named '{_echo(name)}'.\n\n"
            "Use search_api to find names."
        )
    parts = [f"# `{entry.name}`", "", f"Kind: {entry.kind}"]
    if not entry.exported:
        module, _, last = index.real_name(entry.name).rpartition(".")
        parts.append(
            "Not exported at the top level. Import with: "
            f"from {module} import {last}"
        )
    parts += [*_details(entry, index), ""]
    signature = _signature(entry, index)
    if signature is not None:
        parts += ["```python", signature, "```", ""]
    parts.append(_description(entry))
    members = index.members(entry)
    if members:
        parts += ["", "## Members", ""]
        parts += [_line(member) for member in members]
    return "\n".join(parts)


def _module_names(index: ApiIndex) -> list[str]:
    """
    Gets the canonical names of all public modules.

    Args:

        index (ApiIndex) : The index.

    Returns:

        list : The sorted module names.

    """
    return sorted(e.name for e in index.entries if e.kind == "module")


def _section(name: str, modules: set[str]) -> str:
    """
    Finds the module section a name is listed under.

    Args:

        name (str) : The canonical name of an entry.

        modules (set) : The canonical names of all modules.

    Returns:

        str : The name of the nearest module ancestor.

    """
    parent = name.rsplit(".", 1)[0]
    while parent not in modules and "." in parent:
        parent = parent.rsplit(".", 1)[0]
    return parent


def list_api(module: str = "lightworks") -> str:
    """
    List every public module, class, function and object under a module.

    Args:

        module (str, optional) : The module to list, with or without the
            lightworks. or lw. prefix. Defaults to the whole API.

    Returns:

        str : Markdown with one section per module, followed by a section
            of the returned types under the module, if any, or a message
            listing the modules if the name is not a module.

    """
    index = get_index()
    text = module.strip() or "lightworks"
    entry = index.resolve(text)
    if entry is None or entry.kind != "module":
        first = f"No public module named '{_echo(module)}'."
        if entry is not None:
            first = (
                f"'{_echo(module)}' is a {entry.kind}, not a module. "
                "Use get_api_docs for it."
            )
        modules = "\n".join(f"- `{n}`" for n in _module_names(index))
        return f"{first}\n\nModules:\n{modules}"
    modules_set = set(_module_names(index))
    prefix = f"{entry.name}."
    sections: dict[str, list[ApiEntry]] = {}
    returned: list[ApiEntry] = []
    for item in index.entries:
        if item.kind not in _LISTED_KINDS:
            continue
        if not item.name.startswith(prefix):
            continue
        if not item.exported:
            returned.append(item)
        else:
            sections.setdefault(_section(item.name, modules_set), []).append(
                item
            )
    total = sum(len(items) for items in sections.values()) + len(returned)
    noun = "name" if total == 1 else "names"
    parts = [
        f"# Public API under `{entry.name}`",
        "",
        (
            f"{total} {noun}. Use get_api_docs on a name for its signature, "
            "docstring and members (methods and properties)."
        ),
    ]
    ordered = sorted(sections, key=lambda n: (n != entry.name, n))
    for name in ordered:
        items = sorted(sections[name], key=lambda e: e.name.lower())
        parts += ["", f"## `{name}`", ""]
        parts += [f"- `{e.name}` ({e.kind})" for e in items]
    if returned:
        parts += ["", "## Returned types (not exported at the top level)", ""]
        parts += [f"- `{e.name}` ({e.kind})" for e in returned]
    return "\n".join(parts)


def list_guides() -> str:
    """
    List the available guides.

    Returns:

        str : One line per guide, followed by how to read one.

    """
    lines = [
        f"- `{g.name}`: {g.title} — {g.summary}" for g in guides.list_guides()
    ]
    lines.append("Read one with read_guide(name).")
    return "\n".join(lines)


def read_guide(name: str) -> str:
    """
    Read a guide.

    Args:

        name (str) : The name of the guide.

    Returns:

        str : The guide content, or a message listing the available guides.

    """
    guide = guides.get_guide(name)
    if guide is None:
        available = ", ".join(g.name for g in guides.list_guides())
        return f"No guide named '{_echo(name)}'. Available guides: {available}"
    return guide.content
