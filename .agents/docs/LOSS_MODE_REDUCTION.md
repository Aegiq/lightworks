# Loss mode reduction in the emulator

This note explains how the emulator reduces the number of loss modes used to simulate a lossy circuit, why the results are unchanged, and how many loss modes are actually needed.

The code is in `lightworks/emulator/utils/loss.py` and the tests are in `tests/emulator/loss_reduction_test.py`. It also covers how the loss modes are created when a circuit is compiled, which was changed afterwards.

## The problem

When a circuit is compiled, every loss element becomes its own extra mode in the unitary. `circuit.loss(mode, x)` adds one, and `circuit.bs(mode, loss=x)` adds two. The compiled unitary `U_full` therefore has `N + L` modes, for `N` circuit modes and `L` loss elements.

The emulator then finds the probability of every way the photons can be spread across all `N + L` modes, and adds up the results which only differ in the loss modes. The number of states grows quickly with `L`:

| Circuit | Loss modes | Output states, 2 photons | 3 photons | 4 photons |
|---|---|---|---|---|
| 20-mode Reck with a loss model, as compiled | 380 | 80,200 | 10.7 million | about 1.1 billion |
| The same circuit with 20 loss modes | 20 | 820 | 11,480 | 123,410 |

## What the method does, and what it does not do

It does **not** move, merge or average the losses in the circuit. Moving unequal losses through a circuit changes its output, and the method never does this.

The circuit is compiled exactly as before. From the compiled unitary the method keeps the `N x N` block across the circuit modes, without changing a single element. It then builds a new, smaller unitary around that same block. Only the loss modes, the places the lost photons end up, are replaced.

Write the compiled unitary in blocks, with the circuit modes first:

$$
U_\text{full} = \begin{pmatrix} A & B \\ C & D \end{pmatrix}
$$

- `A` (`N x N`) takes circuit inputs to circuit outputs. It already contains every loss, acting at the position it has in the circuit. It is not unitary: its singular values are at most 1.
- `C` (`L x N`) takes circuit inputs into the loss modes.
- `B` and `D` describe light entering from the loss modes. Nothing ever enters there, so they do not affect the result.

The method keeps `A` and replaces `B`, `C` and `D`.

## Why the outputs only depend on `A`

Two facts about how lightworks uses loss modes make this work:

1. Photons are only ever input into circuit modes. The loss modes always start empty.
2. Loss modes are never measured, heralded or post-selected. They are summed over.

Each input photon in circuit mode `j` is transformed as

$$
a_j^\dagger \;\rightarrow\; \sum_{i} A_{ij}\, b_i^\dagger \;+\; \ell_j^\dagger,
\qquad
\ell_j^\dagger = \sum_{k} C_{kj}\, l_k^\dagger
$$

where `b` are the circuit output modes and `l` are the loss modes. The first term is the part of the photon which stays in the circuit. The second, $\ell_j^\dagger$, is the part which is lost.

When the loss modes are summed over, the only thing which matters about the lost parts is how they overlap with each other:

$$
[\ell_j, \ell_{j'}^\dagger] = (C^\dagger C)_{jj'} = (I - A^\dagger A)_{jj'}
$$

The last step follows from `U_full` being unitary. So the overlaps of the lost parts are fixed by `A` alone. Any two unitaries with the same block `A` give lost parts with the same overlaps, and therefore exactly the same state on the circuit modes. How many loss modes there are, and how the lost photons are arranged among them, makes no difference to anything which can be measured.

This is a statement about the full state of the circuit modes, including coherences, and not only about photon-number probabilities.

## How the smaller unitary is built

Take the singular value decomposition of the block, $A = V \Sigma W^\dagger$, with singular values $\sigma_i \le 1$, and define $s_i = \sqrt{1 - \sigma_i^2}$. The new unitary is

$$
U_\text{reduced} = \begin{pmatrix} A & V S \\ S\, W^\dagger & -\Sigma \end{pmatrix}
$$

with $S = \text{diag}(s_i)$. This is `2N x 2N`, it is unitary, and its first block is the original `A`. In code this is `equivalent_unitary`:

```python
left, values, right = np.linalg.svd(transfer)
values = np.minimum(values, 1)
lost = np.sqrt(1 - values**2)
unitary[:n_modes, :n_modes] = transfer
unitary[:n_modes, n_modes:] = left * lost
unitary[n_modes:, :n_modes] = lost[:, None] * right
unitary[n_modes:, n_modes:] = np.diag(-values)
```

A physical picture of the result: any lossy linear circuit is equivalent to a lossless circuit $W^\dagger$, followed by one loss on each mode with transmission $\sigma_i^2$, followed by a second lossless circuit $V$. The losses $\sigma_i^2$ are in general all different, and $V$ and $W$ are not the original circuit. That is why this is not the same as pushing the original losses to the output of the original circuit, which is only valid for uniform loss.

## How many loss modes are needed

One loss mode is not enough in general. The minimum is the number of singular values of `A` which are below 1, which is the rank of $I - A^\dagger A$.

The reason is the overlap relation above. The lost parts $\ell_j$ must reproduce the overlap matrix $I - A^\dagger A$, and `r` loss modes can only produce an overlap matrix of rank `r` or less. With a single loss mode, photons lost from different places would all arrive in the same mode and be indistinguishable there, which keeps interference in the circuit which the real losses destroy.

Measured on three circuits:

| Circuit | Singular values of `A` | Loss modes needed |
|---|---|---|
| 3 modes, one loss element | 1, 1, 0.707 | 1 |
| `example.py` `test_1` (3 modes, two loss elements) | 1, 0.906, 0.552 | 2 |
| 6-mode Reck with a loss model (30 loss elements) | 0.957, 0.838, 0.753, 0.699, 0.682, 0.609 | 6 |

Forcing `test_1` onto fewer loss modes confirms this:

| Loss modes used for `test_1` | Is the matrix unitary? | Largest probability difference |
|---|---|---|
| 1 | No (error 0.095) | 0.062 |
| 2 | Yes | 1.7e-16 |
| 3 | Yes | 1.7e-16 |

So the answer is:

- A single loss mode is only correct when the circuit has a single independent loss, for example one loss element.
- A circuit with losses spread through it, such as an interferometer with a loss on every element, needs one loss mode per circuit mode. This is the usual case for circuits with more loss elements than modes.
- The number can never need to be more than `N`.

The implementation always uses exactly `N` loss modes when it reduces a circuit. It does not try to use fewer when some singular values equal 1, because that needs a tolerance to decide when a singular value counts as 1, and it would only help circuits with many loss elements confined to a few independent directions. That could be added later if such circuits turn out to matter.

## Where it is applied

`reduce_loss_modes(circuit)` takes a compiled circuit and returns an equivalent one:

- If the circuit has no more loss modes than circuit modes, it is returned as it is. Results for these circuits, and for lossless circuits, are untouched.
- Otherwise a new compiled circuit is returned with the same circuit-mode block, the same heralds, and `N` loss modes. The original is not modified.

It is called in two places:

- `SamplerRunner.distribution_calculator`, before the distribution is calculated, so it applies to both the permanent and SLOS backends.
- `AnalyzerRunner.__init__`.

The Simulator is not changed. It only calculates amplitudes for outputs with empty loss modes, which use the block `A` directly.

The backend methods themselves, such as `full_probability_distribution`, are also unchanged. They calculate with whichever unitary they are given, which is how the tests obtain the unreduced result to compare against.

## Compiling the full unitary

The reduction starts from the compiled unitary, so a circuit is still compiled with a loss mode for every loss element. `U_full` is public and has to keep this form.

Originally the compiler added the loss modes one at a time. Each loss element allocated a new, larger unitary and copied the old one into it, which is on the order of `L x (N + L)^2` elements copied for `L` loss elements. Once the reduction had removed the cost of the simulation, this was the largest cost left for large lossy circuits.

The loss modes are now created in one step:

- `count_loss_elements` (`lightworks/sdk/circuit/photonic_circuit_utils.py`) counts the loss elements of a circuit, including those inside groups.
- `PhotonicCircuit._build_process` passes this count to `CompiledPhotonicCircuit(n_modes, loss_modes)`, which creates the unitary at its final size, as an identity matrix.
- Each loss element then uses the next unused loss mode. `Loss.apply` takes the loss mode to use, where before it always used the last mode of the unitary.

If a loss element is added when no unused loss mode is left, the unitary is extended by one mode as before. This only happens when components are added to a `CompiledPhotonicCircuit` which was created without loss modes, as some tests and benchmarks do.

The compiled unitary is the same matrix as before. Loss modes are used in the same order, and a loss mode which has not been used yet is an identity row and column, which is what extending the unitary used to add. Checked on 13 circuits (`Reck.map` with a loss model from 5 to 20 modes, circuits with a loss on every component, unitaries with losses, groups, heralds and a lossless circuit):

- `U_full` is identical bit for bit on all 13, and so is the serialized circuit spec.
- Seeded Sampler results and probability distributions are identical, including the order of states, on both backends. This was run on 9 of the circuits, and on one of them again with an imperfect source and detector.

Compile time for `Reck.map` with a loss model (best of several runs, both versions timed alternately in one process):

| Modes | Loss elements | Before | After | Speedup |
|---|---|---|---|---|
| 8 | 56 | 2.1 ms | 2.0 ms | 1.0x |
| 12 | 132 | 5.8 ms | 4.8 ms | 1.2x |
| 16 | 240 | 17.6 ms | 9.8 ms | 1.8x |
| 20 | 380 | 135 ms | 17 ms | 8.0x |

A full Sampler run on the same circuits (1000 samples, new backend each run, circuit compilation included):

| Task | Modes | Loss elements | Photons | Before | After | Speedup |
|---|---|---|---|---|---|---|
| Sampler, SLOS | 8 | 56 | 4 | 3.3 ms | 3.2 ms | 1.0x |
| Sampler, SLOS | 16 | 240 | 3 | 19.8 ms | 11.8 ms | 1.7x |
| Sampler, SLOS | 20 | 380 | 2 | 142 ms | 19.8 ms | 7.2x |
| Sampler, SLOS | 20 | 380 | 3 | 139 ms | 20.2 ms | 6.9x |
| Sampler, permanent | 8 | 56 | 4 | 5.8 ms | 5.8 ms | 1.0x |
| Sampler, permanent | 20 | 380 | 2 | 147 ms | 20.6 ms | 7.1x |

"Before" here is the same code with the count of loss elements forced to zero, so that the unitary is extended for each loss element as it was originally.

The tests are in `tests/sdk/compiledcircuit_test.py`, `tests/sdk/circuit_test.py` and `tests/sdk/util_test.py`, and `test_compile_lossy_interferometer` in `benchmark/benchmark_circuit.py` times the 20 mode case.

### What was not done

The compiler could go further and not build loss modes at all for the emulator, since a loss only scales one row of the circuit-mode block and the reduction only needs that block. `U_full` would then have to be built separately when it is requested.

This was left out because it would gain little. Compiling now takes about 10 to 13 microseconds per component whether the unitary has 64 modes or 400 (205 components in 2.0 ms at 8 modes, 1351 components in 17 ms at 20 modes). The time is spent on the work done for each component, such as validation and serialization, and not on the size of the unitary.

## Evidence

Tests in `tests/emulator/loss_reduction_test.py`:

- The Sampler distribution matches the distribution calculated from the full compiled unitary to 1e-12, on both backends, for circuits with a different random loss on every component, with bunched inputs, with heralds, with an imperfect source, and for `Reck.map` with a loss model.
- A two-mode circuit with unequal losses before and after a beam splitter matches probabilities worked out by hand, for the Sampler and the Analyzer.
- A circuit with unequal losses is compared with the same circuit with its losses moved to the output. The two differ by more than 0.01, and the reduced calculation matches the original circuit.

Timings on this laptop (best of several runs, new backend each run, circuit compilation included, `Reck.map` with a loss model). These were measured before the change to compilation described above, so both columns include the original compile time:

| Task | Modes | Loss modes | Photons | Before | After | Speedup |
|---|---|---|---|---|---|---|
| Sampler, SLOS | 8 | 56 | 4 | 46 ms | 2.6 ms | 18x |
| Sampler, SLOS | 10 | 90 | 4 | 297 ms | 4.1 ms | 73x |
| Sampler, SLOS | 16 | 240 | 3 | 360 ms | 13 ms | 27x |
| Sampler, permanent | 8 | 56 | 4 | 1173 ms | 4.6 ms | 257x |
| Sampler, permanent | 10 | 90 | 3 | 475 ms | 4.6 ms | 104x |
| Analyzer, permanent | 6 | 30 | 3 | 25.6 ms | 3.7 ms | 7.0x |

## Things which do change

- **Order of states on the permanent backend.** For reduced circuits the probabilities are the same, but the order of states in the distribution can differ, because that backend lists states in the order they are first found among the loss-mode states. Seeded samples from the permanent backend can therefore change for these circuits. The SLOS backend's order is unaffected.
- **Probability threshold.** `settings.sampler_probability_threshold` is applied to each loss-mode state separately. With hundreds of loss modes it was discarding real probability and assigning it to the vacuum. With fewer loss modes it discards less: for a 12-mode Reck with 3 photons, the largest error against no threshold was 5.7e-7 before and zero after.
- **Rounding.** Probabilities agree with the unreduced calculation to about 1e-14, not bit for bit.

## Limits

- The method relies on loss modes starting empty and never being measured. A feature which injected light through loss modes, or heralded on them, would break it.
- It only helps when loss elements outnumber circuit modes.
- Compiling the circuit still builds the full `N + L` mode unitary first. For 20 modes with 380 loss elements this takes about 17 ms, down from over 100 ms, and is still most of a Sampler run with 2 or 3 photons.

## References

- R. García-Patrón, J. J. Renema and V. Shchesnovich, "Simulating boson sampling in lossy architectures", Quantum 3, 169 (2019). Uses the decomposition of a lossy linear circuit into a unitary, per-mode losses and a second unitary.
- M. Oszmaniec and D. J. Brod, "Classical simulation of photonic linear optics with lost particles", New Journal of Physics 20, 092002 (2018).
