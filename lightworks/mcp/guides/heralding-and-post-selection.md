---
title: Heralding and post-selection
summary: Heralded modes on circuit inputs and outputs, PostSelection, PostSelectionFunction and min_detection, with a worked heralded example.
order: 3
requires:
---

# Heralding and post-selection

```python
import numpy as np
import lightworks as lw
from lightworks import emulator

backend = emulator.Backend("permanent")
```

Heralds and post-selection both discard unwanted measurement outcomes. The probabilities of the remaining outcomes are not renormalised, so the discarded fraction shows up as a lower success probability (`Analyzer.performance`), and `Sampler` returns exactly `n_samples` valid samples in its default mode.

## Heralding with `PhotonicCircuit.herald`

`circuit.herald(modes, photons)` marks a mode as carrying a fixed number of ancilla photons at the input, and requires the same number to be detected at the output. When one value is given it is used for input and output. A tuple gives `(input, output)` separately, so `herald((2, 2), (1, 1))` equals `herald(2, 1)`. A mode can be heralded only once on the input and once on the output.

A heralded mode stays part of the circuit (`n_modes` is unchanged and you keep building with the original mode numbers) but is hidden from the task:

- `circuit.input_modes == circuit.n_modes - number of heralded input modes`. The input `State` given to a task must have this length (otherwise `ModeMismatchError`). The heralded photons are added automatically.
- Output states omit the heralded modes, so they have length `input_modes`.
- Only outputs that have the heralded photon number on the heralded modes are kept.
- `circuit.heralds` is a `HeraldData` with `input` and `output` dicts of `{mode: n_photons}`, using the original mode numbers. It is not exported at the top level; import it with `from lightworks.sdk.circuit.photonic_components import HeraldData` if you need the type.

```python
from lightworks.sdk.circuit.photonic_components import HeraldData

circuit = lw.PhotonicCircuit(4)
circuit.bs(0)
circuit.bs(1)
circuit.bs(2)
circuit.herald(2, 1)

assert circuit.n_modes == 4
assert circuit.input_modes == 3
assert isinstance(circuit.heralds, HeraldData)
assert circuit.heralds.input == {2: 1}
assert circuit.heralds.output == {2: 1}

equivalent = lw.PhotonicCircuit(4)
equivalent.herald((2, 2), (1, 1))
assert equivalent.heralds == circuit.heralds

for modes in (2, (0, 2)):  # the same input mode, then the same output mode
    try:
        circuit.herald(modes, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for a repeated herald")

sampler = lw.Sampler(circuit, lw.State([1, 1, 0]), 500, random_seed=1)
results = backend.run(sampler)
assert sum(results.values()) == 500
assert all(len(state) == 3 for state in results)
assert all(state.n_photons == 2 for state in results)

try:
    lw.Sampler(circuit, lw.State([1, 1, 0, 0]), 500)
except lw.ModeMismatchError:
    pass
else:
    raise AssertionError(
        "expected ModeMismatchError for an input including the herald mode"
    )
```

Heralding is the same as simulating the full circuit with the herald photon in the input and post-selecting on the herald mode. The `Analyzer` makes the equivalence explicit, comparing the heralded circuit with a plain circuit and post-selection.

```python
heralded = backend.run(lw.Analyzer(circuit, [lw.State([1, 1, 0])]))

plain = lw.PhotonicCircuit(4)
plain.bs(0)
plain.bs(1)
plain.bs(2)
plain_result = backend.run(
    lw.Analyzer(
        plain, [lw.State([1, 1, 1, 0])], post_selection=lambda s: s[2] == 1
    )
)

assert np.isclose(
    heralded[lw.State([1, 1, 0]), lw.State([2, 0, 0])],
    plain_result[lw.State([1, 1, 1, 0]), lw.State([2, 0, 1, 0])],
)
assert np.isclose(heralded.performance, plain_result.performance)
assert 0 < heralded.performance < 1
```

### Heralds in the middle of a circuit

Heralds do not have to be on the last mode. Output states simply drop that mode, so later modes shift down by one. Post-selection rules (below) use these shifted numbers too.

```python
middle = lw.PhotonicCircuit(4)
middle.bs(0)
middle.bs(2)
middle.herald(1, 0)  # no photons on mode 1
assert middle.input_modes == 3

middle_results = backend.run(
    lw.Sampler(middle, lw.State([1, 1, 0]), 100, random_seed=1)
)
assert set(middle_results) == {lw.State([1, 0, 1]), lw.State([1, 1, 0])}
```

### Heralds in sub-circuits

A circuit with heralds can be added to a larger circuit. The herald becomes an extra internal mode of the larger circuit: `n_modes` grows by one, `input_modes` stays the number of visible modes, and later calls on the larger circuit use visible mode numbers, skipping the internal mode. `add` groups a circuit that contains heralds automatically. Combining circuits that contain input heralds with `+` raises `NotImplementedError`.

```python
sub = lw.PhotonicCircuit(4)
sub.bs(0)
sub.bs(1)
sub.bs(2)
sub.herald(2, 1)

main = lw.PhotonicCircuit(4)
main.add(sub, 1)
assert main.n_modes == 5
assert main.input_modes == 4

main.bs(2, 3)  # visible modes 2 and 3, skipping the herald mode
assert main.n_modes == 5
assert main.input_modes == 4

main_results = backend.run(
    lw.Sampler(main, lw.State([1, 0, 1, 0]), 100, random_seed=1)
)
assert all(len(state) == 4 for state in main_results)

try:
    sub + sub
except NotImplementedError:
    pass
else:
    raise AssertionError("expected NotImplementedError")
```

## PostSelection

`PostSelection` holds rules of the form "the total number of photons across these modes is one of these values". Mode numbers refer to the output state (heralded modes are not included in it).

- `add(modes, n_photons)`: `modes` is an int or a tuple of ints; `n_photons` is an int, or a tuple of allowed totals.
- A state is valid when every rule holds. `validate(state)` returns a `bool` and accepts a `State` or a list.
- By default a mode can appear in only one rule. Use `PostSelection(multi_rules=True)` to allow more, otherwise `ValueError`.

```python
post_selection = lw.PostSelection()
post_selection.add((0, 1), 2)  # exactly 2 photons across modes 0 and 1
post_selection.add(2, (1, 2))  # 1 or 2 photons on mode 2

assert post_selection.validate(lw.State([1, 1, 1]))
assert post_selection.validate(lw.State([2, 0, 2]))
assert not post_selection.validate(lw.State([1, 0, 1]))
assert not post_selection.validate(lw.State([1, 1, 0]))
assert post_selection.modes == [0, 1, 2]

try:
    post_selection.add(0, 1)
except ValueError:
    pass
else:
    raise AssertionError("expected ValueError for a second rule on mode 0")

multi = lw.PostSelection(multi_rules=True)
multi.add(0, 1)
multi.add((0, 1), 1)
assert multi.validate(lw.State([1, 0]))
assert not multi.validate(lw.State([0, 1]))
```

Pass it to a task with `post_selection=`, or apply it to an existing result with `result.apply_post_selection(...)`, which returns a new result.

```python
one_on_mode_1 = lw.PostSelection()
one_on_mode_1.add(1, 1)

filtered_task = lw.Sampler(
    middle,
    lw.State([1, 1, 0]),
    100,
    random_seed=1,
    post_selection=one_on_mode_1,
)
filtered = backend.run(filtered_task)
assert set(filtered) == {lw.State([1, 1, 0])}
assert (
    sum(filtered.values()) == 100
)  # the default sampling_mode returns n_samples valid samples

unfiltered = backend.run(
    lw.Sampler(middle, lw.State([1, 1, 0]), 100, random_seed=1)
)
applied = unfiltered.apply_post_selection(one_on_mode_1)
assert set(applied) == {lw.State([1, 1, 0])}
assert applied[lw.State([1, 1, 0])] == unfiltered[lw.State([1, 1, 0])]
assert sum(applied.values()) < 100  # filtering a finished result removes counts
```

## PostSelectionFunction and plain functions

For other criteria use a function taking a `State` and returning `bool`. Tasks and `apply_post_selection` accept a plain function or `lambda` directly. Wrapping it in `PostSelectionFunction` is only needed for `validate`. It must be a real Python function or lambda (not a method or `functools.partial`).

```python
import functools


def even_total(state):
    return sum(state) % 2 == 0


wrapped = lw.PostSelectionFunction(even_total)
assert wrapped.validate(lw.State([1, 1]))
assert not wrapped.validate(lw.State([1, 0]))
assert lw.PostSelectionFunction(lambda s: s[0] == 1).validate(lw.State([1, 0]))

try:
    lw.PostSelectionFunction(functools.partial(even_total))
except TypeError:
    pass
else:
    raise AssertionError("expected TypeError for a non-function")

via_function = backend.run(
    lw.Sampler(
        middle,
        lw.State([1, 1, 0]),
        100,
        random_seed=1,
        post_selection=lambda s: s[1] == 1,
    )
)
assert via_function == filtered
```

## min_detection

`min_detection` post-selects on a minimum total photon number in the output. It excludes heralded photons, and defaults to `None` (no minimum). It matters with loss, where photons can be lost before detection.

```python
lossy = lw.PhotonicCircuit(2)
lossy.bs(0)
lossy.loss(0, 0.5)
lossy.loss(1, 0.5)

assert lw.Sampler(lossy, lw.State([1, 1]), 10).min_detection is None
all_counts = backend.run(
    lw.Sampler(lossy, lw.State([1, 1]), 500, random_seed=1)
)
assert min(state.n_photons for state in all_counts) == 0

two_photons = backend.run(
    lw.Sampler(lossy, lw.State([1, 1]), 500, random_seed=1, min_detection=2)
)
assert all(state.n_photons == 2 for state in two_photons)
assert sum(two_photons.values()) == 500
```

If no output state satisfies the post-selection, running a `Sampler` raises `SamplerError`.

```python
impossible = lw.Sampler(
    middle,
    lw.State([1, 1, 0]),
    100,
    random_seed=1,
    post_selection=lambda s: s[0] == 2,
)
try:
    backend.run(impossible)
except lw.SamplerError:
    pass
else:
    raise AssertionError("expected SamplerError when no outputs are valid")
```

## Pitfalls

- Give a task the input state without the herald modes, and expect outputs without them. Post-selection mode numbers follow the output state, not the original circuit.
- Heralding and post-selection reduce success probability. Check `Analyzer.performance`, and for the `Sampler` see `sampling_mode` in the `tasks-and-backends` guide.
- An impossible post-selection (no valid outputs) raises `SamplerError`.
