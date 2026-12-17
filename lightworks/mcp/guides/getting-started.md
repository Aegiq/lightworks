---
title: Getting started
summary: Building a PhotonicCircuit, combining circuits and using Parameters.
order: 1
requires:
---

# Getting started

Lightworks builds linear-optic circuits (`PhotonicCircuit`), describes inputs and outputs as Fock states (`State`), and runs them on a local emulator (`lightworks.emulator.Backend`) through tasks (`Sampler`, `Simulator`, `Analyzer`). Everything below is importable from the top-level package.

```python
import lightworks as lw
from lightworks import emulator
```

## Creating a circuit

`PhotonicCircuit(n_modes)` fixes the number of modes. Modes are numbered from 0, so a 3-mode circuit has modes 0, 1 and 2. Components are added in order, from input to output.

```python
circuit = lw.PhotonicCircuit(3)
assert circuit.n_modes == 3
assert circuit.input_modes == 3

circuit.bs(0)  # beam splitter on modes 0 and 1 (mode_2 defaults to mode_1 + 1)
circuit.ps(1, 0.5)  # phase shift of 0.5 radians on mode 1
circuit.bs(1, 2, reflectivity=0.3)  # explicit second mode and reflectivity
circuit.loss(2, 0.1)  # loss as a fraction in [0, 1]
circuit.barrier()  # visual/compile separator over all modes
circuit.mode_swaps({0: 1, 1: 0})  # swap modes 0 and 1

assert circuit.U.shape == (3, 3)

try:
    circuit.n_modes = 4
except AttributeError:
    pass
else:
    raise AssertionError("expected AttributeError")

try:
    circuit.bs(1, 1)
except lw.ModeRangeError:
    pass
else:
    raise AssertionError("expected ModeRangeError")
```

Defaults: `bs` has `reflectivity=0.5`, `loss=0` and `convention="Rx"`. `loss` is a fraction (0.1 is 10% of the light lost), not dB. `PhotonicCircuit.U` is the effective NxN unitary on the circuit modes. With loss it is no longer unitary. See the `components-and-conventions` guide for details.

```python
import numpy as np

lossless = lw.PhotonicCircuit(2)
lossless.bs(0)
assert np.allclose(lossless.U @ lossless.U.conj().T, np.eye(2))

lossy = lw.PhotonicCircuit(2)
lossy.bs(0)
lossy.loss(0, 0.5)
assert not np.allclose(lossy.U @ lossy.U.conj().T, np.eye(2))
assert lossy.U_full.shape == (3, 3)  # one extra mode per loss channel
assert np.isclose(
    abs(lossy.U[0, 0]) ** 2, 0.25
)  # 0.5 transmitted by bs, then 0.5 by loss

explicit = lw.PhotonicCircuit(2)
explicit.bs(0, 1, reflectivity=0.5, convention="Rx")
assert explicit == lossless  # these are the defaults of bs(0)
```

## Combining circuits

Circuits with the same number of modes add with `+`. Use `add(circuit, mode)` to place a smaller circuit starting at a given mode (default 0).

```python
a = lw.PhotonicCircuit(3)
a.bs(0)
b = lw.PhotonicCircuit(3)
b.bs(1)
combined = a + b
assert combined.n_modes == 3

small = lw.PhotonicCircuit(2)
small.bs(0)
big = lw.PhotonicCircuit(4)
big.add(small, 2)  # small occupies modes 2 and 3 of big
assert big.n_modes == 4

expected = lw.PhotonicCircuit(4)
expected.bs(2)
assert big == expected  # circuits compare equal when their unitaries match
```

## Parameters

A `Parameter` holds a value that can be changed after the circuit is built, so the same circuit can be re-run with new values. Components accept a `Parameter` in place of a number. `ParameterDict` stores named parameters; assigning a plain value to an existing key sets that parameter, assigning a `Parameter` to a new key adds it.

```python
phi = lw.Parameter(0.0, label="phi", bounds=[0, 2 * np.pi])
assert phi.get() == 0.0

mz = lw.PhotonicCircuit(2)
mz.bs(0)
mz.ps(0, phi)
mz.bs(0)
assert mz.get_all_params() == [phi]
assert np.isclose(abs(mz.U[0, 0]) ** 2, 0.0)  # phi = 0: all light exits mode 1

phi.set(np.pi)
assert np.isclose(abs(mz.U[0, 0]) ** 2, 1.0)  # phi = pi: all light exits mode 0

params = lw.ParameterDict(theta=lw.Parameter(0.5))
params["theta"] = 0.25  # sets the value of the existing Parameter
assert params["theta"].get() == 0.25
assert params.params == ["theta"]
assert phi.has_bounds()

try:
    phi.set(10)  # outside the bounds
except lw.ParameterValueError:
    pass
else:
    raise AssertionError("expected ParameterValueError")
```

`PhotonicCircuit.copy(freeze_parameters=True)` returns a copy with parameters replaced by their current values.

```python
frozen = mz.copy(freeze_parameters=True)
assert frozen.get_all_params() == []
phi.set(0.0)
assert np.isclose(abs(frozen.U[0, 0]) ** 2, 1.0)  # still uses phi = pi
```

## Displaying a circuit

`circuit.display()` draws the circuit (SVG for notebooks by default; `display_type="mpl"` uses matplotlib). `show_parameter_values=True` shows values instead of labels, and `display_loss=True` includes loss elements.

```python
mz.display(display_type="mpl", show_parameter_values=True)
```

## A minimal end-to-end run

States are lists of photon numbers per mode. A `Sampler` needs a circuit, an input `State` (one entry per circuit input mode) and a number of samples. Run it on a `Backend` and index the result with a `State`. The Hong-Ou-Mandel effect on a 50:50 beam splitter sends both photons to the same output.

```python
circuit = lw.PhotonicCircuit(2)
circuit.bs(0)

sampler = lw.Sampler(circuit, lw.State([1, 1]), n_samples=1000, random_seed=1)
backend = emulator.Backend("permanent")
results = backend.run(sampler)

assert sum(results.values()) == 1000
assert results[lw.State([2, 0])] + results[lw.State([0, 2])] == 1000
assert lw.State([1, 1]) not in results  # HOM: coincidences never occur
assert results.input == lw.State([1, 1])
```

The result is a dictionary-like `SamplingResult` mapping output `State` to counts, and only outputs that were observed appear as keys. Use `results.plot()` for a bar chart. The `tasks-and-backends` and `results-and-states` guides cover the tasks, backends and result objects.

A circuit containing a herald can be added to a larger circuit. The herald becomes one extra internal mode of the larger circuit, so `n_modes` grows by one while `input_modes` stays the number of visible modes.

```python
sub = lw.PhotonicCircuit(3)
sub.bs(0)
sub.herald(2, 1)
host = lw.PhotonicCircuit(3)
host.add(sub)
assert host.n_modes == 4  # one internal mode for the heralded sub-circuit
assert host.input_modes == 3
```

## Pitfalls

- Mode numbers are 0-indexed. `n_modes` is fixed by the constructor (assigning to it raises `AttributeError`). The only growth is one internal mode per heralded sub-circuit added with `add` (see `heralding-and-post-selection`).
- `bs(mode_1, mode_2)` raises `ModeRangeError` if both modes are equal; `mode_2` defaults to `mode_1 + 1`.
- The input `State` must have length `circuit.input_modes`, which is smaller than `n_modes` when heralds are used (see `heralding-and-post-selection`).
