---
title: Tomography
summary: State and process tomography (linear inversion and maximum likelihood), average gate fidelity, physical projection and fidelity helpers.
order: 9
requires:
---

# Tomography

`lightworks.tomography` generates the circuits needed to characterise a state or a process, and processes the sampling data you collect from them. The workflow is always:

1. Create a tomography object with `(n_qubits, base_circuit)`. The circuit must have `2 * n_qubits` input modes (dual-rail qubits on pairs of adjacent modes, see the qubit guide).
2. `get_experiments()` returns a list-like of experiments, each with a `circuit` (and for process tomography `input_state`).
3. Run every experiment yourself (for example with a `Sampler`) and collect the results.
4. `process(results)` returns the density or Choi matrix.

| Class | Characterises | Result | Experiments (1 qubit) |
| --- | --- | --- | --- |
| `StateTomography` | Output state for the |0...0> input (`State([1, 0] * n_qubits)`) | density matrix `rho` | 3 |
| `LIProcessTomography` | A process, by linear inversion | Choi matrix | 12 |
| `MLEProcessTomography` | A process, by maximum likelihood (always physical, needs more inputs) | Choi matrix | 18 |
| `GateFidelity` | Average gate fidelity of a known target unitary | float | 12 |

Matrices are NumPy arrays: density matrices are `2**n x 2**n`, Choi matrices `4**n x 4**n`.

## State tomography

`results` can be a list in the order of `get_experiments()`, or a dict keyed by each experiment's `measurement_basis` (`"X"`, `"Y"`, `"Z"` for one qubit; comma separated, such as `"X,Z"`, for several). A wrong number of results or missing dict keys raises `TomographyDataError` (a plain `Exception` subclass that is not exported publicly, so catch `Exception` or check the type name).

```python
import numpy as np
import lightworks as lw
from lightworks import State, emulator, qubit
from lightworks.tomography import (
    GateFidelity,
    LIProcessTomography,
    MLEProcessTomography,
    StateTomography,
    choi_from_unitary,
    density_from_state,
    process_fidelity,
    project_density_to_physical,
    state_fidelity,
)

backend = emulator.Backend("permanent")
n_samples = 5000

tomo = StateTomography(1, qubit.H())
experiments = tomo.get_experiments()
assert len(experiments) == 3
assert experiments.all_measurement_basis == ["X", "Y", "Z"]
assert len(experiments.all_circuits) == 3

results = [
    backend.run(lw.Sampler(circ, State([1, 0]), n_samples, random_seed=1))
    for circ in experiments.all_circuits
]
rho = tomo.process(results)
assert rho.shape == (2, 2)
assert np.allclose(rho, tomo.rho)
assert abs(np.trace(rho) - 1) < 1e-9

rho_plus = density_from_state([2**-0.5, 2**-0.5])
assert tomo.fidelity(rho_plus) > 0.99
assert abs(state_fidelity(rho, rho_plus) - tomo.fidelity(rho_plus)) < 1e-12

as_dict = dict(zip(experiments.all_measurement_basis, results))
assert np.allclose(tomo.process(as_dict), rho)
assert tomo.check_eigenvalues()[0] > -0.01

try:
    tomo.process(results[:2])
except Exception as error:
    assert type(error).__name__ == "TomographyDataError"
else:
    raise AssertionError("expected TomographyDataError")
```

Post-selected circuits (for example `qubit.CNOT`) need the corresponding `post_selection=` on every `Sampler`; heralds are applied automatically. For multi-qubit tomography with source noise use `source=emulator.Source(...)` too; add post-selection of one photon per qubit mode pair, as `PostSelection().add((2 * i, 2 * i + 1), 1)`.

## Process tomography and gate fidelity

Process tomography experiments carry the input to use (`input_state`, `input_basis`) as well as the circuit. Result dicts are keyed by `(input_basis, measurement_basis)` tuples. Compare against `choi_from_unitary(U)`, where `U` is the expected `2**n x 2**n` unitary.

```python
hadamard = np.array([[1, 1], [1, -1]]) / 2**0.5
choi_expected = choi_from_unitary(hadamard)
assert choi_expected.shape == (4, 4)


def run(tomography):
    experiments = tomography.get_experiments()
    return experiments, [
        backend.run(
            lw.Sampler(exp.circuit, exp.input_state, n_samples, random_seed=1)
        )
        for exp in experiments
    ]


li = LIProcessTomography(1, qubit.H())
experiments, results = run(li)
li_results = results
assert len(experiments) == 12
assert experiments[0].input_state == State([1, 0])
assert len(experiments.all_inputs) == len(experiments.all_input_basis) == 12
choi = li.process(results)
assert choi.shape == (4, 4)
assert li.fidelity(choi_expected) > 0.99
assert (
    abs(process_fidelity(choi, choi_expected) - li.fidelity(choi_expected))
    < 1e-12
)

mle = MLEProcessTomography(1, qubit.H())
experiments, results = run(mle)
assert len(experiments) == 18
assert mle.process(results).shape == (4, 4)
assert mle.fidelity(choi_expected) > 0.99
assert np.linalg.eigvalsh(mle.choi).min() > -1e-6

gate_fidelity = GateFidelity(1, qubit.H())
experiments, results = run(gate_fidelity)
assert len(experiments) == 12
average = gate_fidelity.process(results, hadamard)
assert average > 0.99
assert average == gate_fidelity.fidelity

per_input = gate_fidelity.process_state_fidelities(results, hadamard)
assert set(per_input) == {"Z+", "Z-", "X+", "Y+"}
assert all(value > 0.99 for value in per_input.values())
```

`GateFidelity.process` needs the target unitary; the other process classes need it only for `fidelity`. With a `Batch`, `all_circuits` and `all_inputs` give the task arguments directly.

## Physical projection

With few samples or noisy sources the raw matrices can be unphysical (negative eigenvalues, fidelity above 1). Pass `project_to_physical=True` to `process` (`StateTomography`, `LIProcessTomography` and `GateFidelity`; `MLEProcessTomography` has no such option because its result is always physical), or call `project_density_to_physical` / `project_choi_to_physical` on a matrix. `check_eigenvalues()` lists the eigenvalues; on `StateTomography` it takes no arguments, on process classes it takes the results (a per-input dict is returned).

```python
noisy_samples = [
    backend.run(lw.Sampler(circ, State([1, 0]), 20, random_seed=3))
    for circ in tomo.get_experiments().all_circuits
]
raw = tomo.process(noisy_samples)
projected = tomo.process(noisy_samples, project_to_physical=True)
assert np.linalg.eigvalsh(projected).min() > -1e-6
assert abs(np.trace(projected) - 1) < 1e-6
assert np.allclose(project_density_to_physical(raw), projected)

li_projected = li.process(li_results, project_to_physical=True)
assert li_projected.shape == (4, 4)

eigenvalues = gate_fidelity.check_eigenvalues(results)
assert set(eigenvalues) == {"Z+", "Z-", "X+", "Y+"}
```

## Pitfalls

- Experiment order matters when passing a list: always run results in the order of `get_experiments()` or use dicts.
- Photon-number data must be dual-rail with one photon per qubit; apply post-selection for gates that need it, or counts are mis-assigned.
- Use a fixed `random_seed` on every `Sampler` and enough samples (thousands) for stable fidelities.
