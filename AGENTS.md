# AGENTS.md

This file is intended to provide guidance to coding agents on the architecture of this repository and the tools used for development.

Lightworks is Aegiq's Python SDK for building linear optic (photonic) quantum circuits, with a local emulator for boson sampling and qubit simulation, including noise from photon sources, detectors and circuit imperfections. It supports Python 3.11–3.15.

## Architecture

The public API is re-exported from [lightworks/__init__.py](lightworks/__init__.py). Code is split into `sdk` (core objects), `emulator` (local execution), `qubit` (gates and the Qiskit converter), `interferometers` (decomposing circuits onto a Reck mesh, with error models), and `tomography`. There is a dedicated directory for each. The optional plugins `lightworks_remote` and `lightworks_fermionic` are imported as `lightworks.remote` / `lightworks.fermionic` when installed.

## Environment setup

The project is managed with `uv`; CI installs with `uv sync` (add `--extra qiskit` for the full test suite).

## Testing

Code testing is performed using `pytest`. The full test suite can be run with:
```bash
uv run pytest
```
Existing tests should only be modified if changes are made to the API.

As new features are added, it should be ensured that they are sufficiently tested, coverage can be monitored with:
```bash
uv run pytest --cov
```
However complete coverage does not mean that a unit of the code is sufficiently tested.

A set of benchmarks are also provided to monitor performance of different aspects of the packages as changes are made. This should be checked as major changes are made and they are ran with:
```bash
uv run pytest benchmark
```

Test files are named `*_test.py`, benchmark files `benchmark_*.py`. Benchmarks are only collected when the `benchmark` directory is passed explicitly. On PRs, CI runs the benchmarks for the base and head refs alternately and posts a comparison ([.github/workflows/compare_benchmarks.py](.github/workflows/compare_benchmarks.py)).

## Code style

Comments should be minimised, and only used where absolutely necessary to provide additional clarity.

New functions and classes should have docstrings, following the google style guide.

Every code file in `lightworks/`, `tests/` and `benchmark/` needs the Apache 2.0 copyright header (`# Copyright <start year> - <current year> Aegiq Ltd.` …), where for a new file the start year is the current year.

### Formatting & linting

`ruff` is used to ensure consistent formatting of the code and improve quality. After changes are made, the code should be formatted with:
```bash
uv run ruff format
```
Linting checks are then ran with:
```bash
uv run ruff check
```
This should pass with no errors, as this will cause a CI failure. Some common issues can be automatically fixed with:
```bash
uv run ruff check --fix
```
An error should only be ignored if absolutely necessary and this should be signed off by the developer. ruff is configured in pyproject.toml, and again this should only be edited with developer sign-off.

### Typing

Type hints are used across the code base and `mypy` is used to enforce strict typing. To run type checks use:
```bash
uv run mypy
```
The `Any` type should only be used where absolutely necessary. Errors should only be ignored when necessary and only with developer sign-off, and configuration should only be changed with this too.

## Documentation

Sphinx documentation is provided for the package, this is built with:

```bash
cd docs && make html
```

## Other notes

- The version comes from git tags via setuptools_scm (`lightworks/__version.py` is generated; do not edit it).
- `CITATION.cff` is updated automatically as part of the release procedure.
