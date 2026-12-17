---
title: Tasks and backends
summary: Choosing between Sampler, Simulator and Analyzer, the permanent and slos backends, Batch, random_seed and sampling_mode.
order: 4
requires:
---

# Tasks and backends

Work is described as a task built from a circuit and inputs, then run on an emulator `Backend`. `Backend.run(task)` (or `backend(task)`) returns a result object.

```python
import numpy as np
import lightworks as lw
from lightworks import emulator

circuit = lw.PhotonicCircuit(2)
circuit.bs(0)
```

## Which task?

| Task | Use it to | Result |
| --- | --- | --- |
| `Sampler(circuit, input_state, n_samples, ...)` | Draw `n_samples` random outputs for one input, with optional `source`, `detector`, `post_selection`, `min_detection`, `random_seed`, `sampling_mode`. | `SamplingResult`: output `State` to integer count |
| `Simulator(circuit, inputs, outputs=None)` | Get exact probability amplitudes between inputs and outputs. | `SimulationResult` with `result_type == "probability_amplitude"` (complex) |
| `Analyzer(circuit, inputs, expected=None, post_selection=None)` | Get exact output probabilities and, given the `expected` mapping, a `performance` and an `error_rate`. | `SimulationResult` with `result_type == "probability"`, plus `performance` and `error_rate` attributes |

`inputs` is a `State` or a list of them. `Simulator` and `Analyzer` take no `random_seed` as they are exact. Only `Sampler` supports sources and detectors (see the `sources-and-detectors` guide). `Simulator` requires every input and output to have the same photon number. When `outputs` is `None`, all outputs with that photon number are computed.

## Backends

`emulator.Backend(name)` selects the algorithm. There are exactly two names and any other raises `ValueError`.

| Name | Supports |
| --- | --- |
| `"permanent"` | `Sampler`, `Simulator`, `Analyzer` |
| `"slos"` | `Sampler` only (running another task raises `emulator.BackendError`) |

Use `"permanent"` unless there is a reason to use `"slos"` for a larger Sampler problem.

```python
permanent = emulator.Backend("permanent")
slos = emulator.Backend("slos")
assert permanent.backend == "permanent"
assert str(slos) == "slos"

try:
    emulator.Backend("fock")
except ValueError:
    pass
else:
    raise AssertionError("expected ValueError for unknown backend")

simulator = lw.Simulator(circuit, lw.State([1, 1]))
try:
    slos.run(simulator)
except emulator.BackendError:
    pass
else:
    raise AssertionError("expected BackendError for unsupported task")

assert not issubclass(emulator.BackendError, lw.BackendError)
assert issubclass(emulator.BackendError, lw.LightworksError)
try:
    slos.run(simulator)
except lw.LightworksError:
    pass
else:
    raise AssertionError("expected LightworksError for unsupported task")
```

## Sampler

```python
sampler = lw.Sampler(circuit, lw.State([1, 1]), 200, random_seed=3)
assert sampler.sampling_mode == "output"
assert sampler.random_seed == 3

counts = permanent.run(sampler)
assert sum(counts.values()) == 200
assert set(counts) <= {lw.State([2, 0]), lw.State([0, 2])}

slos_counts = slos.run(sampler)
assert set(slos_counts) <= {lw.State([2, 0]), lw.State([0, 2])}
assert sum(slos_counts.values()) == 200
assert permanent.run(sampler) == counts  # a seed makes sampling repeatable
```

`random_seed` is an int (or `None`, the default, for non-reproducible sampling). A seed makes repeated runs on the same backend identical. The two backends are statistically equivalent but not sample-identical for a given seed. The input state needs one entry per circuit input mode.

`sampling_mode` is `"output"` (default) or `"input"`:

- `"output"` returns exactly `n_samples` samples that pass heralding, post-selection and `min_detection`.
- `"input"` simulates `n_samples` input cycles and discards those that fail, so fewer samples come back. It reflects a real experiment's success rate.
- Any other value raises `ValueError`.

After a run, `sampler.probability_distribution` holds the exact output distribution (a dict of `State` to probability). It is only available once the sampler has been run (`SamplerError` before).

```python
lossy = lw.PhotonicCircuit(2)
lossy.bs(0)
lossy.loss(0, 0.5)

by_output = lw.Sampler(
    lossy,
    lw.State([1, 1]),
    1000,
    min_detection=2,
    random_seed=1,
    sampling_mode="output",
)
by_input = lw.Sampler(
    lossy,
    lw.State([1, 1]),
    1000,
    min_detection=2,
    random_seed=1,
    sampling_mode="input",
)
assert sum(permanent.run(by_output).values()) == 1000
assert 0 < sum(permanent.run(by_input).values()) < 1000

fresh = lw.Sampler(circuit, lw.State([1, 1]), 10)
try:
    fresh.probability_distribution
except lw.SamplerError:
    pass
else:
    raise AssertionError("expected SamplerError before running")
assert np.isclose(sum(sampler.probability_distribution.values()), 1.0)
assert np.isclose(sampler.probability_distribution[lw.State([2, 0])], 0.5)

try:
    lw.Sampler(circuit, lw.State([1, 1]), 10, sampling_mode="both")
except ValueError:
    pass
else:
    raise AssertionError("expected ValueError for sampling_mode")
```

## Simulator

```python
simulation = permanent.run(
    lw.Simulator(circuit, lw.State([1, 1]), lw.State([2, 0]))
)
assert simulation.result_type == "probability_amplitude"
assert np.isclose(
    simulation[lw.State([1, 1]), lw.State([2, 0])], 1j / np.sqrt(2)
)

all_outputs = permanent.run(
    lw.Simulator(circuit, [lw.State([1, 1]), lw.State([2, 0])])
)
assert set(all_outputs.outputs) == {
    lw.State([2, 0]),
    lw.State([1, 1]),
    lw.State([0, 2]),
}
assert all_outputs.array.shape == (
    2,
    3,
)  # rows follow .inputs, columns follow .outputs
```

## Analyzer

`expected` maps each input to an expected output `State`, or a list of acceptable outputs. `performance` is the probability, averaged over inputs, of ending in a valid output (any state that passes post-selection and heralding). `error_rate` is the probability of an output not listed in `expected`, among valid outputs, again averaged over inputs.

```python
analysis = permanent.run(
    lw.Analyzer(
        circuit,
        [lw.State([1, 1]), lw.State([2, 0])],
        expected={
            lw.State([1, 1]): [lw.State([2, 0]), lw.State([0, 2])],
            lw.State([2, 0]): lw.State([1, 1]),
        },
    )
)
assert analysis.result_type == "probability"
assert np.isclose(analysis.performance, 1.0)
assert np.isclose(analysis.error_rate, 0.25)
assert np.isclose(analysis[lw.State([1, 1]), lw.State([1, 1])], 0.0)

no_expected = permanent.run(lw.Analyzer(circuit, lw.State([1, 1])))
assert np.isclose(no_expected.performance, 1.0)
assert not hasattr(no_expected, "error_rate")  # only set when expected is given
```

Both tasks raise `PhotonNumberError` for inputs with different photon numbers. On a lossy circuit, `Analyzer` includes outputs with fewer photons than the input, while `Simulator` only computes outputs with the input photon number.

```python
try:
    permanent.run(lw.Analyzer(circuit, [lw.State([1, 1]), lw.State([1, 0])]))
except lw.PhotonNumberError:
    pass
else:
    raise AssertionError("expected PhotonNumberError for mixed photon numbers")

analysed = permanent.run(lw.Analyzer(lossy, lw.State([1, 1])))
assert {state.n_photons for state in analysed.outputs} == {0, 1, 2}
simulated = permanent.run(lw.Simulator(lossy, lw.State([1, 1])))
assert {state.n_photons for state in simulated.outputs} == {2}
```

## Batch

`Batch` runs the same task type over varying inputs. `backend.run(batch)` returns a list of results in task order. Build one in either way:

- `Batch(task_class, task_args=..., task_kwargs=..., parameters=...)`. Each value is a list with one entry per task (a length-one list is repeated). `parameters` maps `Parameter` objects to lists of values, which are set while each task is created. Pass the class itself, not an instance.
- `Batch()` followed by `batch.add(task)` for any mix of task types.

```python
reflectivity = lw.Parameter(0.2)
tunable = lw.PhotonicCircuit(2)
tunable.bs(0, reflectivity=reflectivity)

batch = lw.Batch(
    lw.Sampler,
    task_args=[[tunable], [lw.State([1, 0])], [100]],
    task_kwargs={"random_seed": [1]},
    parameters={reflectivity: [0.1, 0.9]},
)
assert batch.num == 2
results = permanent.run(batch)
assert isinstance(results, list)
assert len(results) == 2
assert (
    results[0][lw.State([0, 1])] > results[0][lw.State([1, 0])]
)  # R = 0.1 mostly transmits
assert (
    results[1][lw.State([1, 0])] > results[1][lw.State([0, 1])]
)  # R = 0.9 mostly reflects

mixed = lw.Batch()
mixed.add(lw.Sampler(circuit, lw.State([1, 0]), 10, random_seed=1))
mixed.add(lw.Simulator(circuit, lw.State([1, 0])))
sample_result, simulation_result = permanent.run(mixed)
assert type(sample_result).__name__ == "SamplingResult"
assert type(simulation_result).__name__ == "SimulationResult"

try:
    permanent.run(lw.Simulator(circuit, [lw.State([1, 1]), lw.State([1, 0])]))
except lw.PhotonNumberError:
    pass
else:
    raise AssertionError("expected PhotonNumberError for mixed photon numbers")
```

## Pitfalls

- `Simulator` is amplitude-based (complex values) and `Analyzer` is probability-based. Neither is sampled.
- `slos` only supports `Sampler`.
- The emulator raises `emulator.BackendError`, which is not a subclass of the top-level `lw.BackendError`, so `except lw.BackendError` does not catch it. Catch `emulator.BackendError` or `lw.LightworksError`. `emulator.BackendError` is not in the API lookup.
- `Simulator` and `Analyzer` both reject inputs (and, for `Simulator`, outputs) of mixed photon number with `PhotonNumberError`, so use separate tasks. With loss, `Analyzer` returns outputs with fewer photons as well, while `Simulator` only computes outputs with the input photon number.
- The input `State` for a task excludes heralded modes (see `heralding-and-post-selection`).
- Set `random_seed` whenever the output must be reproducible.
