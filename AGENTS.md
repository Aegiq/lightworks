# AGENTS.md

This file is intended to provide guidance to coding agents on the architecture of this repository and the tools used for development.

Lightworks is Aegiq's Python SDK for building linear optic (photonic) quantum circuits, with a local emulator for boson sampling and qubit simulation, including noise from photon sources, detectors and circuit imperfections.

## Architecture

The public API is re-exported from [lightworks/__init__.py](lightworks/__init__.py). Code is split into `sdk` (core objects), `emulator` (local execution), `qubit` (gates and the Qiskit converter), `interferometers` (decomposing circuits onto a Reck mesh, with error models), `tomography`, and `mcp` (read-only MCP server giving coding agents API docs and guides, which also documents extensions that register a `lightworks.mcp` entry point). There is a dedicated directory for each. The optional plugins `lightworks_remote` and `lightworks_fermionic` are imported as `lightworks.remote` / `lightworks.fermionic` when installed.

Work is described as a set of tasks (`Sampler`, `Simulator` and `Analyzer`, in `lightworks/sdk/tasks/`), each built from a `PhotonicCircuit` and its inputs. Optionally, multiple tasks can be combined into a `Batch`. When a task is run, its circuit is compiled into a numerical unitary, and the task and compiled circuit are passed to a backend for emulation. The backends (in `lightworks/emulator/backends/`) calculate the output probabilities, apply any source, detector, heralding and post-selection effects, and return a result object.

## Environment setup

The project is managed with `uv`; CI installs with `uv sync --extra qiskit --extra mcp` (both extras are needed for the full test suite).

## Development

Run focused tests while developing. For Python changes, run the full test suite, Ruff and mypy before handing off. Run benchmarks for performance-sensitive changes and build the docs for documentation changes. Report any checks you could not run.

The majority of project information can be found in `pyproject.toml`. Use this as the single source of truth for project information such as Python support.

Write documentation of key processes, and plans or specs for larger pieces of work, as Markdown files in the `.agents/` directory at the repository root. Store process documentation in `.agents/docs/`, and plans or specs for larger pieces of work in `.agents/plans/`, as Markdown files. Create another sub-directory of `.agents/` only for documents that fit neither.

## Testing

Code testing is performed using `pytest`. The full test suite can be run with:
```bash
uv run pytest
```
Add a regression test for each bug fix, and check that it fails without the fix. Use `pytest.mark.parametrize` instead of near-duplicate tests, and don't add tests for behaviour that existing tests already cover. Do not weaken assertions, skip tests, or change expected results merely to make a change pass. Update expectations only when the intended behaviour changes, and explain why.

Coverage can be monitored with:
```bash
uv run pytest --cov
```
Full coverage does not guarantee that a unit of the code is completely tested.

A set of benchmarks is also provided to monitor the performance of different aspects of the package. These should be run after any changes to performance-sensitive code:
```bash
uv run pytest benchmark
```

Test files are named `*_test.py`, benchmark files `benchmark_*.py`. Benchmarks are only collected when the `benchmark` directory is passed explicitly. On PRs, CI runs the benchmarks for the base and head refs alternately and posts a comparison ([.github/workflows/compare_benchmarks.py](.github/workflows/compare_benchmarks.py)).

## Code style

Comments should be minimised, and only used where absolutely necessary to provide additional clarity.

New functions and classes should have docstrings, following the Google style guide. The repository uses a blank line after each section header, a blank line between entries, and entries in the form `name (type) : description`.

Every Python file in `lightworks/`, `tests/` and `benchmark/` needs the Apache 2.0 copyright header, beginning `# Copyright <start year> - <current year> Aegiq Ltd.`. Copy the full header from an existing file; for a new file, the start year is the current year.

### Formatting & linting

`ruff` is used to ensure consistent formatting of the code and improve quality. After changes are made, the code should be formatted with:
```bash
uv run ruff format
```
Linting checks are then run with:
```bash
uv run ruff check
```
This should pass with no errors, as these will cause a CI failure. Some common issues can be fixed automatically with:
```bash
uv run ruff check --fix
```
An error should only be ignored if absolutely necessary, and this should be approved by a developer. ruff is configured in `pyproject.toml`; again, this should only be edited with developer approval.

Suppression comments name the rule rather than giving its code, for example `# ruff: ignore[unused-import]` on a line or `# ruff: file-ignore[undocumented-public-method]` for a whole file. `# noqa: F401`-style comments are not used.

### Typing

Type hints are used across the codebase and `mypy` is used to enforce strict typing. To run type checks use:
```bash
uv run mypy
```
The `Any` type should only be used where absolutely necessary. Errors should only be ignored when necessary and with developer approval, and the mypy configuration should likewise only be changed with approval.

## Documentation

Sphinx documentation is provided for the package, including tutorial and example notebooks in `docs/source/`. Build it with the same options CI uses, which turn warnings into errors:

```bash
uv run sphinx-build -M html docs/source docs/build --fail-on-warning
```

Changes to public behaviour must update the affected guides in `lightworks/mcp/guides/`. Their examples assert the facts they state, so keep prose and asserts in step.

## Other notes

- The version comes from git tags via setuptools_scm (`lightworks/__version.py` is generated; do not edit it).
- `CITATION.cff` is updated automatically as part of the release procedure.
