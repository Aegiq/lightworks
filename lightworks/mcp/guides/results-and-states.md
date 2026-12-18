---
title: Results and states
summary: Building and combining State objects, and reading, filtering and plotting the SamplingResult and SimulationResult objects returned by tasks.
order: 5
requires:
---

# Results and states

```python
import numpy as np
import lightworks as lw
from lightworks import emulator

backend = emulator.Backend("permanent")
```

## State

`State(list_of_ints)` is a Fock state: one photon number per mode, with mode 0 first. It is immutable and hashable, so it works as a dictionary key (this is how results are indexed).

- `len(state)` and `state.n_modes` are the number of modes, `state.n_photons` the total photons.
- `state[i]` is the photon number in mode `i` and `state[a:b]` is a `State`.
- `state.s` is a copy of the underlying list. Iterating gives the occupations.
- `str(state)` uses ket notation, for example `|1,0,1>`.
- Equality compares the occupation lists. A `State` never equals a plain list.
- `+` concatenates states (more modes), while `merge` adds photon numbers mode by mode (same modes).
- Assigning to an item or to `.s` raises `StateError`.

```python
state = lw.State([1, 0, 2])
assert len(state) == state.n_modes == 3
assert state.n_photons == 3
assert state[2] == 2
assert state[1:] == lw.State([0, 2])
assert state.s == [1, 0, 2]
assert list(state) == [1, 0, 2]
assert str(state) == "|1,0,2>"
assert state != [1, 0, 2]
assert state == lw.State([1, 0, 2])
assert {state: "a"}[lw.State([1, 0, 2])] == "a"

joined = lw.State([1, 0]) + lw.State([0, 1])
assert joined == lw.State([1, 0, 0, 1])  # concatenation
merged = lw.State([1, 0]).merge(lw.State([0, 1]))
assert merged == lw.State([1, 1])  # photon numbers added per mode

for bad in (lambda: state.__setitem__(0, 3), lambda: setattr(state, "s", [0])):
    try:
        bad()
    except lw.StateError:
        pass
    else:
        raise AssertionError("expected StateError")
```

A task validates its states: entries must be non-negative `int`s (`TypeError` or `ValueError`), and an input must have one entry per non-heralded circuit mode (`ModeMismatchError`).

```python
circuit = lw.PhotonicCircuit(2)
circuit.bs(0)

for bad_state, error in [
    (lw.State([1.5, 0]), TypeError),
    (lw.State([-1, 2]), ValueError),
]:
    try:
        lw.Sampler(circuit, bad_state, 10)
    except error:
        pass
    else:
        raise AssertionError("expected " + error.__name__)
```

## SamplingResult (from `Sampler`)

The result types are not exported at the top level: import them with `from lightworks.sdk.results import Result, SamplingResult, SimulationResult`. `SamplingResult` and `SimulationResult` both subclass `Result`.

A `dict` mapping each observed output `State` to its count. Indexing takes a `State` (a non-`State` key raises `TypeError`). Unobserved outputs are not keys, and `results[state]` for one raises `KeyError`, so use `results.get(state, 0)` to treat them as zero. Results are read-only (`ResultError` on assignment); use `dict(results)` for a mutable copy.

- `results.input`: the input `State`.
- `results.outputs`: list of observed output states.
- `sum(results.values())` is the number of valid samples.

```python
from lightworks.sdk.results import Result, SamplingResult, SimulationResult

sampler = lw.Sampler(circuit, lw.State([1, 0]), 400, random_seed=7)
results = backend.run(sampler)

assert isinstance(results, dict)
assert type(results).__name__ == "SamplingResult"
assert isinstance(results, SamplingResult)
assert isinstance(results, Result)
assert results.input == lw.State([1, 0])
assert set(results.outputs) == {lw.State([1, 0]), lw.State([0, 1])}
assert sum(results.values()) == 400
assert results[lw.State([1, 0])] + results[lw.State([0, 1])] == 400
assert results.get(lw.State([1, 1]), 0) == 0

for call, error in [
    (lambda: results[lw.State([1, 1])], KeyError),
    (lambda: results[[1, 0]], TypeError),
    (lambda: results.__setitem__(lw.State([1, 0]), 1), lw.ResultError),
]:
    try:
        call()
    except error:
        pass
    else:
        raise AssertionError("expected " + error.__name__)

editable = dict(results)
editable[lw.State([1, 0])] = 0
assert results[lw.State([1, 0])] > 0
```

Transform results with these methods, each returning a new `SamplingResult`:

- `apply_post_selection(post_selection)`: keep only valid outputs (a `PostSelection`, or a function of one `State`).
- `map(function, *args, **kwargs)`: apply `function(state, *args, **kwargs) -> State` to every output and add the counts of states that end up equal. `function` must be a real function or lambda.

```python
only_first = results.apply_post_selection(lambda s: s[0] == 1)
assert set(only_first) == {lw.State([1, 0])}
assert only_first.input == results.input


def total_photons(state):
    return lw.State([state.n_photons])


collapsed = results.map(total_photons)
assert collapsed == {lw.State([1]): 400}
```

Display and plot:

- `results.plot()` draws a bar chart of counts. By default it calls `plt.show()` and returns `None`. Pass `show=False` to get `(fig, ax)` back (for saving or editing). `state_labels={state: "label"}` renames the x axis labels.
- `results.print_outputs()` prints one line, `|in> -> |out> : count, ...`.
- `results.display_as_dataframe()` returns a `pandas.DataFrame` with the input as row and outputs as columns.

```python
import matplotlib.axes
import matplotlib.figure

fig, ax = results.plot(show=False, state_labels={lw.State([1, 0]): "stay"})
assert isinstance(fig, matplotlib.figure.Figure)
assert isinstance(ax, matplotlib.axes.Axes)

frame = results.display_as_dataframe()
assert frame.shape == (1, len(results))
assert frame.loc["|1,0>", "|1,0>"] == results[lw.State([1, 0])]
```

## SimulationResult (from `Simulator` and `Analyzer`)

A `dict` of `{input_state: {output_state: value}}`. The value type depends on the task: `result_type` is `"probability_amplitude"` (complex, `Simulator`) or `"probability"` (float, `Analyzer`).

- `result[input]` returns the dict of output to value. `result[input, output]` returns one value. A missing state raises `KeyError`, and more than two items raises `ValueError`.
- `result.inputs` and `result.outputs` are the lists of states. `result.array` is a NumPy array with rows following `inputs` and columns following `outputs`.
- `Analyzer` results also have `performance` and `error_rate` (see the `tasks-and-backends` guide).
- `apply_post_selection` and `map` work as above but act on outputs (`map` is not allowed for amplitudes: `ValueError`).
- `plot(conv_to_probability=False, show=True, state_labels=None)` draws a bar chart for a single input and a heatmap for two or more. For amplitudes, `conv_to_probability=True` plots probabilities. `show=False` returns `(fig, ax)`: `ax` is a single `Axes`, except for amplitudes plotted without `conv_to_probability`, where it is an array of two axes (real and imaginary parts).
- `display_as_dataframe(threshold=1e-12, conv_to_probability=False)` returns a DataFrame with inputs as rows and outputs as columns.

```python
inputs = [lw.State([1, 1]), lw.State([2, 0])]
simulation = backend.run(lw.Simulator(circuit, inputs))

assert isinstance(simulation, SimulationResult)
assert isinstance(simulation, Result)
assert simulation.result_type == "probability_amplitude"
assert simulation.inputs == inputs
assert set(simulation.outputs) == {
    lw.State([2, 0]),
    lw.State([1, 1]),
    lw.State([0, 2]),
}
assert simulation.array.shape == (
    len(simulation.inputs),
    len(simulation.outputs),
)

row = simulation[lw.State([1, 1])]
assert set(row) == set(simulation.outputs)
assert np.isclose(
    row[lw.State([2, 0])], simulation[lw.State([1, 1]), lw.State([2, 0])]
)
assert np.isclose(
    simulation[lw.State([1, 1]), lw.State([2, 0])], 1j / np.sqrt(2)
)
assert np.isclose(
    simulation[lw.State([1, 1]), lw.State([1, 1])], 0
)  # HOM effect
i = simulation.inputs.index(lw.State([1, 1]))
j = simulation.outputs.index(lw.State([2, 0]))
assert simulation.array[i, j] == simulation[lw.State([1, 1]), lw.State([2, 0])]

try:
    simulation.map(lambda s: s)
except ValueError:
    pass
else:
    raise AssertionError("expected ValueError mapping amplitudes")

probabilities = backend.run(lw.Analyzer(circuit, inputs))
assert probabilities.result_type == "probability"
assert np.isclose(probabilities[lw.State([1, 1]), lw.State([2, 0])], 0.5)
assert np.isclose(abs(simulation[lw.State([1, 1]), lw.State([2, 0])]) ** 2, 0.5)

heads = probabilities.apply_post_selection(lambda s: s[0] >= 1)
assert set(heads.outputs) == {lw.State([2, 0]), lw.State([1, 1])}

frame = simulation.display_as_dataframe(conv_to_probability=True)
assert frame.shape == (2, 3)
assert np.isclose(frame.loc["|1,1>", "|2,0>"], 0.5)

fig, ax = simulation.plot(
    conv_to_probability=True, show=False
)  # two inputs: heatmap
assert isinstance(ax, matplotlib.axes.Axes)

single = backend.run(lw.Simulator(circuit, lw.State([1, 1])))
fig, axes = single.plot(show=False)  # one input: bar charts
assert len(axes) == 2  # real and imaginary parts of the amplitudes
```

## Pitfalls

- The key of a result is always a `State`, not a list or tuple.
- Heralded modes are absent from output states, so output length equals `circuit.input_modes`.
- Counts are integers and probabilities are floats. Do not compare amplitudes to probabilities. Use `abs(amplitude) ** 2`.
- `SamplingResult[state]` raises `KeyError` for unobserved outputs. Use `.get(state, 0)`.
- `plot()` with `show=True` blocks in an interactive session. Use `show=False` in scripts and save the returned figure.
