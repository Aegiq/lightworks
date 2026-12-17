---
title: Interferometers and error models
summary: Mapping a circuit onto a Reck interferometer and simulating fabrication errors (beam splitter reflectivity, loss, phase offsets) with ErrorModel.
order: 8
requires:
---

# Interferometers and error models

`lightworks.interferometers` decomposes any circuit onto a universal Reck mesh of beam splitters and phase shifters, optionally with random fabrication errors, so you can see how an imperfect device changes results.

- `Reck(error_model=None)`: the mapper. `Reck.map(circuit, seed=None)` returns a new `PhotonicCircuit` with the same number of modes.
- `ErrorModel()`: holds three distributions, `bs_reflectivity` (default `Constant(0.5)`), `loss` (default `Constant(0)`) and `phase_offset` (default `Constant(0)`).
- `lightworks.interferometers.dists`: `Constant(value)`, `Gaussian(center, deviation, min_value=None, max_value=None)` and `TopHat(min_value, max_value)`. Import with `from lightworks.interferometers import dists`. Distributions are assigned to the `ErrorModel` attributes; plain numbers raise `TypeError`.

## Ideal mapping

With no error model the mesh reproduces the original unitary exactly, and heralds on the original circuit are carried across to the mapped circuit.

```python
import numpy as np
import lightworks as lw
from lightworks import State, emulator, qubit
from lightworks.interferometers import ErrorModel, Reck, dists

circuit = lw.PhotonicCircuit(3)
circuit.bs(0)
circuit.ps(1, 0.3)
circuit.bs(1)

mapper = Reck()
mapped = mapper.map(circuit)
assert mapped.n_modes == circuit.n_modes == 3
assert np.allclose(mapped.U, circuit.U)

backend = emulator.Backend("permanent")
inputs = State([1, 0, 0])
original = backend.run(lw.Sampler(circuit, inputs, 1000, random_seed=1))
reproduced = backend.run(lw.Sampler(mapped, inputs, 1000, random_seed=1))
assert dict(original) == dict(reproduced)

bell = lw.PhotonicCircuit(4)
bell.add(qubit.H())
bell.add(qubit.CNOT())
bell_mapped = Reck().map(bell)
assert bell_mapped.heralds.input == bell.heralds.input == {0: 0, 5: 0}
assert bell_mapped.input_modes == 4
```

## Adding errors

Set distributions on the `ErrorModel` and pass it to `Reck`. Reflectivity is a decimal in [0, 1], `loss` is a decimal in [0, 1] applied per element, and `phase_offset` is in radians. Random distributions (`Gaussian`, `TopHat`) are only reproducible if you pass `seed` to `map`: the same seed gives the same circuit, a different seed gives a different one. Any loss makes the mapped circuit's matrix non-unitary.

```python
error_model = ErrorModel()
assert str(error_model.bs_reflectivity) == "Constant(0.5)"
assert str(error_model.loss) == "Constant(0)"

error_model.bs_reflectivity = dists.Gaussian(
    0.45, 0.02, min_value=0, max_value=1
)
error_model.loss = dists.Constant(0.05)
error_model.phase_offset = dists.TopHat(-0.1, 0.1)

noisy_mapper = Reck(error_model)
first = noisy_mapper.map(circuit, seed=99)
second = noisy_mapper.map(circuit, seed=99)
other = noisy_mapper.map(circuit, seed=5)
assert np.allclose(first.U, second.U)
assert not np.allclose(first.U, other.U)
assert not np.allclose(first.U, circuit.U)

assert np.linalg.norm(first.U, ord=2) < 1
assert not np.allclose(first.U.conj().T @ first.U, np.eye(3))

sampler = lw.Sampler(first, inputs, 1000, random_seed=1)
noisy = backend.run(sampler)
assert sum(noisy.values()) == 1000
assert dict(noisy) != dict(original)

try:
    error_model.loss = 0.05
except TypeError:
    pass
else:
    raise AssertionError("loss must be a distribution")
```

## Tips

- Each call to `map` draws fresh errors. For many device instances, call `map` with different seeds and average the sampling results.
- Mapped circuits can be used anywhere a `PhotonicCircuit` can, including with `Sampler(..., post_selection=...)` for gates that need it; `mapped.display()` shows the full mesh.
- Mapping uses the circuit's matrix `circuit.U` only: component-level labels and groupings are not preserved, but heralds are.
