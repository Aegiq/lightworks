---
title: Sources and detectors
summary: Modelling imperfect single-photon sources (purity, brightness, indistinguishability) and detectors (efficiency, dark counts, threshold detection) in the Sampler.
order: 6
requires:
---

# Sources and detectors

Imperfections are modelled with `lightworks.emulator.Source` and `lightworks.emulator.Detector`. They are passed to a `Sampler` only; `Simulator` and `Analyzer` do not accept them. Every parameter is optional and defaults to the ideal value.

| Object | Parameter | Default | Meaning |
| --- | --- | --- | --- |
| `Source` | `purity` | 1 | Must be in (0.5, 1], else `ValueError`. Extra photons are treated as distinguishable. |
| `Source` | `brightness` | 1 | Probability that each photon is actually emitted. |
| `Source` | `indistinguishability` | 1 | Mutual indistinguishability, assumed identical for all photon pairs. |
| `Source` | `probability_threshold` | 1e-9 | Discard source input states less likely than this (speeds up large cases). |
| `Detector` | `efficiency` | 1 | Per-channel detection probability. |
| `Detector` | `p_dark` | 0 | Per-channel dark count probability (per cycle). |
| `Detector` | `photon_counting` | True | `False` gives threshold detectors: counts become 0 or 1. |

## Source

The source changes the input states considered, so it changes `sampler.probability_distribution` (available after the task has been run) as well as the samples. Imperfect indistinguishability in a Hong-Ou-Mandel experiment makes the |1,1> output appear with probability (1 - indistinguishability) / 2.

```python
import lightworks as lw
from lightworks import State, emulator

backend = emulator.Backend("permanent")

circuit = lw.PhotonicCircuit(2)
circuit.bs(0)
inputs = State([1, 1])

assert emulator.Source().purity == 1
assert emulator.Source().brightness == 1
assert emulator.Source().indistinguishability == 1

ideal = lw.Sampler(circuit, inputs, 2000, random_seed=1)
results = backend.run(ideal)
assert State([1, 1]) not in results
assert abs(ideal.probability_distribution[State([2, 0])] - 0.5) < 1e-9

source = emulator.Source(indistinguishability=0.8)
sampler = lw.Sampler(circuit, inputs, 2000, source=source, random_seed=1)
results = backend.run(sampler)
assert abs(sampler.probability_distribution[State([1, 1])] - 0.1) < 1e-9
assert State([1, 1]) in results
assert sum(results.values()) == 2000
```

Low purity adds extra photons, so outputs can contain more photons than the input. Source parameters can multiply the number of inputs the Sampler must evaluate; `source.check_number(state)` returns that count.

```python
source = emulator.Source(purity=0.9)
assert source.check_number(inputs) > 1
sampler = lw.Sampler(circuit, inputs, 1000, source=source, random_seed=1)
results = backend.run(sampler)
assert any(sum(state) > 2 for state in results)

try:
    emulator.Source(purity=0.4)
except ValueError:
    pass
else:
    raise AssertionError("purity must be above 0.5")
```

## Brightness and sampling mode

`sampling_mode` controls what `n_samples` means:

- `"output"` (default): `n_samples` valid outputs are returned, so the total is always `n_samples`.
- `"input"`: `n_samples` cycles of the system are run and only those meeting the criteria are kept, so the total is usually lower.

With `brightness < 1` photons can be lost, giving states with fewer photons (including vacuum). Use `min_detection` to require a minimum total number of detected photons (not counting heralds).

```python
source = emulator.Source(brightness=0.5)

sampler = lw.Sampler(circuit, inputs, 2000, source=source, random_seed=1)
results = backend.run(sampler)
assert State([0, 0]) in results
assert State([1, 0]) in results
assert sum(results.values()) == 2000

sampler = lw.Sampler(
    circuit, inputs, 2000, source=source, min_detection=2, random_seed=1
)
results = backend.run(sampler)
assert State([0, 0]) not in results
assert all(sum(state) >= 2 for state in results)

sampler = lw.Sampler(
    circuit,
    inputs,
    2000,
    source=source,
    min_detection=2,
    sampling_mode="input",
    random_seed=1,
)
results = backend.run(sampler)
assert sum(results.values()) < 2000
```

## Detector

The detector is applied to sampled outputs as post-processing, before heralding and post-selection. It does not alter `probability_distribution`. Sub-unity `efficiency` and non-zero `p_dark` raise `SamplerError` unless `sampling_mode="input"`; `photon_counting=False` works in either mode.

```python
detector = emulator.Detector(photon_counting=False)
sampler = lw.Sampler(circuit, inputs, 1000, detector=detector, random_seed=1)
results = backend.run(sampler)
assert set(results.keys()) == {State([1, 0]), State([0, 1])}
assert State([2, 0]) in sampler.probability_distribution
assert State([1, 0]) not in sampler.probability_distribution

detector = emulator.Detector(efficiency=0.5, p_dark=0.05)
sampler = lw.Sampler(
    circuit,
    inputs,
    1000,
    detector=detector,
    sampling_mode="input",
    random_seed=1,
)
results = backend.run(sampler)
assert State([0, 0]) in results
assert sum(results.values()) == 1000

sampler = lw.Sampler(circuit, inputs, 1000, detector=detector, random_seed=1)
try:
    backend.run(sampler)
except lw.SamplerError:
    pass
else:
    raise AssertionError(
        "input mode is required for efficiency and dark counts"
    )
```

## Pitfalls

- Always set `random_seed` on the `Sampler` for reproducible results.
- Source and Detector objects are only used by `Sampler`; passing them elsewhere is an error.
- Combining low purity or indistinguishability with many photons can be slow; raise `probability_threshold` to prune unlikely inputs.
