---
title: Components and conventions
summary: Mode numbering, beam splitter and phase shifter conventions, loss, barriers, mode swaps, Unitary components and how the circuit unitary is formed.
order: 2
requires:
---

# Components and conventions

```python
import numpy as np
import lightworks as lw
```

## Modes and the unitary

Modes are 0-indexed. Components are applied in the order they are added, input to output. `circuit.U` is the effective `n_modes x n_modes` complex matrix, indexed `U[output_mode, input_mode]`. For one photon entering mode `i`, the amplitude of leaving on mode `j` is `U[j, i]`. Later components multiply on the left: adding A then B gives `U = U_B @ U_A`.

```python
circuit = lw.PhotonicCircuit(2)
circuit.bs(0, reflectivity=0.2)
circuit.ps(0, 1.0)

assert circuit.U.shape == (2, 2)
assert circuit.U.dtype == np.complex128
assert np.isclose(
    abs(circuit.U[0, 0]) ** 2, 0.2
)  # photon stays on mode 0 with probability R
assert np.isclose(
    abs(circuit.U[1, 0]) ** 2, 0.8
)  # photon moves from mode 0 to mode 1
assert np.isclose(
    circuit.U[1, 0], 1j * np.sqrt(0.8)
)  # the phase shift on mode 0 only changes row 0

first = lw.PhotonicCircuit(2)
first.bs(0)
second = lw.PhotonicCircuit(2)
second.ps(1, 0.3)
assert np.allclose((first + second).U, second.U @ first.U)
```

## Beam splitters

`bs(mode_1, mode_2=None, reflectivity=0.5, loss=0, convention="Rx")`.

- `reflectivity` is the power (probability) reflectivity in [0, 1], not an amplitude or angle: `abs(U[0, 0]) ** 2 == reflectivity` for a beam splitter on modes 0 and 1. Values outside [0, 1] raise `ValueError`.
- `mode_2` defaults to `mode_1 + 1`.
- `convention="Rx"` (default) gives `[[cos t, i sin t], [i sin t, cos t]]` with `cos(t) ** 2 == reflectivity`, the matrix of an X rotation. `convention="H"` gives `[[cos t, sin t], [sin t, -cos t]]`, which is real and Hadamard-like at reflectivity 0.5. Any other value raises `ValueError`.
- `loss` adds a loss channel of that fraction to both modes.

```python
rx = lw.PhotonicCircuit(2)
rx.bs(0)
assert np.allclose(rx.U, np.array([[1, 1j], [1j, 1]]) / np.sqrt(2))

h = lw.PhotonicCircuit(2)
h.bs(0, convention="H")
assert np.allclose(h.U, np.array([[1, 1], [1, -1]]) / np.sqrt(2))

assert np.allclose(
    lw.PhotonicCircuit(2).U, np.eye(2)
)  # an empty circuit is the identity

implicit = lw.PhotonicCircuit(3)
implicit.bs(1)
explicit = lw.PhotonicCircuit(3)
explicit.bs(1, 2)
assert implicit == explicit

try:
    lw.PhotonicCircuit(2).bs(0, convention="X")
except ValueError:
    pass
else:
    raise AssertionError("expected ValueError for unknown convention")

for reflectivity in (-0.1, 1.5):
    try:
        lw.PhotonicCircuit(2).bs(0, reflectivity=reflectivity)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for reflectivity")

full = lw.PhotonicCircuit(2)
full.bs(0, reflectivity=1)
assert np.allclose(abs(full.U), np.eye(2))  # modes unchanged
none = lw.PhotonicCircuit(2)
none.bs(0, reflectivity=0)
assert np.allclose(
    abs(none.U), np.array([[0, 1], [1, 0]])
)  # fully moved to the other mode

bs_loss = lw.PhotonicCircuit(2)
bs_loss.bs(0, loss=0.2)
assert bs_loss.U_full.shape == (
    4,
    4,
)  # one loss channel on each of the two modes
```

## Phase shifters

`ps(mode, phi, loss=0)` multiplies the mode by `exp(1j * phi)`, with `phi` in radians.

```python
shifter = lw.PhotonicCircuit(2)
shifter.ps(1, np.pi / 2)
assert np.allclose(shifter.U, np.diag([1, 1j]))
```

## Loss

`loss(mode, loss)` takes a fraction in [0, 1] (0.25 loses 25% of the photons). For dB use `lw.convert.db_loss_to_decimal`. `loss=1` is allowed. Lossy circuits are no longer unitary: `U` is the sub-block on the circuit modes, and `U_full` also includes one extra mode per loss channel, so `U_full` is larger than `U`.

```python
lossy = lw.PhotonicCircuit(2)
lossy.loss(0, 0.25)
assert np.isclose(abs(lossy.U[0, 0]) ** 2, 0.75)
assert lossy.U.shape == (2, 2)
assert lossy.U_full.shape == (3, 3)
assert np.allclose(
    lossy.U_full[:2, :2], lossy.U
)  # U is the top-left block of U_full

assert np.isclose(lw.convert.db_loss_to_decimal(10 * np.log10(2)), 0.5)

total_loss = lw.PhotonicCircuit(2)
total_loss.loss(1, 1)
assert np.isclose(total_loss.U[1, 1], 0)  # loss=1 removes all light

try:
    lossy.loss(0, 1.5)
except ValueError:
    pass
else:
    raise AssertionError("expected ValueError for loss outside [0, 1]")
```

## Barriers

`barrier(modes=None)` is a separator for display and for circuit optimisation. It does not change `U`. With no argument it covers all modes.

```python
plain = lw.PhotonicCircuit(2)
plain.bs(0)
plain.bs(0)
barred = lw.PhotonicCircuit(2)
barred.bs(0)
barred.barrier()
barred.bs(0)
assert np.allclose(plain.U, barred.U)
```

## Mode swaps

`mode_swaps({source: destination, ...})` relocates modes. A photon on mode `source` ends up on mode `destination`. The mapping must be complete: every destination must also appear as a source, otherwise `ValueError` is raised immediately by the `mode_swaps` call.

```python
swap = lw.PhotonicCircuit(3)
swap.mode_swaps({0: 1, 1: 2, 2: 0})
assert swap.U[1, 0] == 1  # mode 0 -> mode 1
assert swap.U[2, 1] == 1  # mode 1 -> mode 2
assert swap.U[0, 2] == 1  # mode 2 -> mode 0

incomplete = lw.PhotonicCircuit(3)
try:
    incomplete.mode_swaps({0: 1})
except ValueError:
    pass
else:
    raise AssertionError("expected ValueError for incomplete swaps")
```

## Unitary and random unitaries

`lw.Unitary(matrix, label="U")` is a `PhotonicCircuit` whose `n_modes` equals the matrix size and which implements the matrix exactly (the matrix must be unitary, otherwise `ValueError`). It can be used directly in a task or placed in a larger circuit with `add(unitary, mode)`. `lw.random_unitary(N, seed=None)` returns a Haar-random `N x N` matrix; set `seed` for reproducibility. `lw.random_permutation(N, seed=None)` returns a random permutation matrix.

```python
matrix = lw.random_unitary(3, seed=2)
assert np.allclose(matrix, lw.random_unitary(3, seed=2))
assert np.allclose(matrix @ matrix.conj().T, np.eye(3))

unitary = lw.Unitary(matrix)
assert isinstance(unitary, lw.PhotonicCircuit)
assert unitary.n_modes == 3
assert np.allclose(unitary.U, matrix)

host = lw.PhotonicCircuit(4)
host.add(unitary, 1)  # occupies modes 1, 2 and 3
assert np.allclose(host.U[1:, 1:], matrix)
assert np.isclose(host.U[0, 0], 1)

try:
    lw.Unitary(np.ones((2, 2)))
except ValueError:
    pass
else:
    raise AssertionError("expected ValueError for a non-unitary matrix")

permutation = lw.random_permutation(4, seed=1)
assert permutation.shape == (4, 4)
assert np.allclose(permutation @ permutation.conj().T, np.eye(4))
```

## Pitfalls

- `U` is indexed `[output, input]`, not `[input, output]`.
- `reflectivity` is a probability. `bs(0, reflectivity=0)` fully transmits to the other mode, and `reflectivity=1` leaves the modes unchanged.
- Loss values are decimals, not dB.
- A `Parameter` can replace `reflectivity`, `phi` or `loss` values, but never a mode number (`TypeError`).
- Ranges are checked when the component is added: a mode outside `0..n_modes-1` raises `ModeRangeError`.

The last two pitfalls can be checked directly: a `Parameter` in place of a mode number raises `TypeError`, and a mode outside the circuit raises `ModeRangeError`.

```python
for call, error in [
    (lambda: lw.PhotonicCircuit(2).bs(lw.Parameter(0), 1), TypeError),
    (lambda: lw.PhotonicCircuit(2).ps(2, 0.1), lw.ModeRangeError),
]:
    try:
        call()
    except error:
        pass
    else:
        raise AssertionError("expected " + error.__name__)
```
