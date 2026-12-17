---
title: Qubit gates and Qiskit conversion
summary: Dual-rail qubit gates, heralded versus post-selected two-qubit gates, and converting Qiskit circuits with qiskit_converter.
order: 7
requires: qiskit
---

# Qubit gates and Qiskit conversion

Qubit gates live in `lightworks.qubit` and are ordinary `PhotonicCircuit` objects, so they can be added to other circuits, displayed and run in any task.

## Dual-rail encoding

Each qubit occupies two adjacent modes, with qubit `i` on modes `(2i, 2i+1)`. One photon in the first mode is |0> (`State([1, 0])`) and one photon in the second mode is |1> (`State([0, 1])`).

```python
import lightworks as lw
from lightworks import State, emulator, qubit

backend = emulator.Backend("permanent")

x_gate = qubit.X()
assert x_gate.n_modes == 2

sampler = lw.Sampler(x_gate, State([1, 0]), 100, random_seed=1)
results = backend.run(sampler)
assert dict(results) == {State([0, 1]): 100}

sampler = lw.Sampler(qubit.H(), State([1, 0]), 1000, random_seed=1)
results = backend.run(sampler)
assert set(results.keys()) == {State([1, 0]), State([0, 1])}
```

## Single-qubit gates

All act on 2 modes. Fixed gates are created without arguments: `I`, `H`, `X`, `Y`, `Z`, `S`, `Sadj`, `T`, `Tadj`, `SX`. Parameterised gates take an angle in radians: `P(theta)`, `Rx(theta)`, `Ry(theta)`, `Rz(theta)`. Add a gate to a larger circuit at the first mode of the qubit.

```python
circuit = lw.PhotonicCircuit(4)
circuit.add(qubit.X(), 0)
circuit.add(qubit.H(), 2)
circuit.add(qubit.Rx(0.5), 2)
assert circuit.n_modes == 4

assert all(
    gate.n_modes == 2
    for gate in (qubit.I(), qubit.Z(), qubit.S(), qubit.Tadj(), qubit.Ry(0.1))
)
```

## Two- and three-qubit gates

The gates take the qubit modes as their inputs; any heralding modes are inside the gate. A gate's `input_modes` is the number of modes you provide state values for, while `n_modes` also counts herald modes. Qubit order inside the gate is `c0, c1, t0, t1` (control then target); `CNOT` and `CNOT_Heralded` take `target_qubit` (0 or 1, default 1).

| Gate | Qubit modes | Heralds | Success probability | Extra post-selection |
| --- | --- | --- | --- | --- |
| `CZ`, `CNOT` | 4 | yes | 1/9 | One photon in each qubit mode pair |
| `CZ_Heralded`, `CNOT_Heralded` | 4 | yes | 1/16 | None (cascadable) |
| `CCZ`, `CCNOT` | 6 | yes | 1/72 | One photon in each qubit mode pair |
| `SWAP(qubit_1, qubit_2)` | any | no | 1 | None |

Heralds are applied automatically by the emulator, so only samples where the herald succeeded are returned. The success probability shows up as fewer returned samples in `"input"` sampling mode. The post-selected gates are cheaper but need a `PostSelection` object, otherwise invalid outputs (for example two photons in one qubit) appear.

```python
assert qubit.CNOT_Heralded().input_modes == 4
assert qubit.CNOT_Heralded().n_modes == 8
assert qubit.CNOT().input_modes == 4
assert qubit.CNOT().n_modes == 6
assert qubit.CCNOT().input_modes == 6
assert qubit.SWAP((0, 1), (2, 3)).n_modes == 4

cnot = qubit.CNOT_Heralded()
sampler = lw.Sampler(
    cnot, State([0, 1, 1, 0]), 2000, sampling_mode="input", random_seed=8
)
results = backend.run(sampler)
assert set(results.keys()) == {State([0, 1, 0, 1])}
assert 50 < results[State([0, 1, 0, 1])] < 200

cnot_ps = qubit.CNOT()
sampler = lw.Sampler(cnot_ps, State([0, 1, 1, 0]), 1000, random_seed=8)
results = backend.run(sampler)
assert State([0, 2, 0, 0]) in results

post_selection = lw.PostSelection()
post_selection.add((0, 1), 1)
post_selection.add((2, 3), 1)
sampler = lw.Sampler(
    cnot_ps,
    State([0, 1, 1, 0]),
    1000,
    post_selection=post_selection,
    random_seed=8,
)
results = backend.run(sampler)
assert dict(results) == {State([0, 1, 0, 1]): 1000}
```

The success probabilities in the table are the `performance` of an `Analyzer` run, using the post-selection for the non-heralded gates.

```python
def pair_post_selection(n_qubits):
    rules = lw.PostSelection()
    for qubit_index in range(n_qubits):
        rules.add((2 * qubit_index, 2 * qubit_index + 1), 1)
    return rules


for gate in (qubit.CZ(), qubit.CNOT()):
    result = backend.run(
        lw.Analyzer(
            gate, State([1, 0, 1, 0]), post_selection=pair_post_selection(2)
        )
    )
    assert abs(result.performance - 1 / 9) < 1e-6

for gate in (qubit.CZ_Heralded(), qubit.CNOT_Heralded()):
    result = backend.run(lw.Analyzer(gate, State([1, 0, 1, 0])))
    assert abs(result.performance - 1 / 16) < 1e-6

for gate in (qubit.CCZ(), qubit.CCNOT()):
    result = backend.run(
        lw.Analyzer(
            gate, State([1, 0] * 3), post_selection=pair_post_selection(3)
        )
    )
    assert abs(result.performance - 1 / 72) < 1e-6
```

When cascading two-qubit gates, make sure the post-selection or herald conditions are still measurable at the output.

## Converting Qiskit circuits

`lightworks.qubit.qiskit_converter(circuit, allow_post_selection=False)` converts a Qiskit `QuantumCircuit` and returns `(PhotonicCircuit, PostSelection | None)`. It needs the optional qiskit dependency (`pip install lightworks[qiskit]`), otherwise it raises `LightworksError` (exceptions are available as `lightworks.<Name>` and found by the API lookup).

- The result has `2 * n_qubits` input modes; qubit `i` maps to modes `(2i, 2i+1)`, so the all-|0> input is `State([1, 0] * n_qubits)`.
- By default only heralded gates are used and the second return value is `None`.
- With `allow_post_selection=True` the analyser works backwards from the end of the circuit: a two- or three-qubit gate gets the cheaper post-selected form only if at least one of its qubits has no later multi-qubit gate. Earlier gates stay heralded. A `PostSelection` covering the qubits involved is returned (pass it as `post_selection=`), or `None` if no gate qualifies.
- Two-qubit gates on non-adjacent qubits are handled automatically: the converter inserts swaps.
- `ccx`/`ccz` qubits must occupy three consecutive qubit indices, otherwise `ValueError` ("please add swap gates"): add `qc.swap` gates yourself.
- Supported gates: `h x y z s sdg t tdg sx rx ry rz p u cx cz swap ccx ccz barrier`. Anything else (for example `id` or measurements) raises `ValueError`.
- `ccx` and `ccz` only exist in a post-selected form, so they require `allow_post_selection=True` and must be placed late enough in the circuit to qualify (no later multi-qubit gates covering all three qubits), else `ValueError`.

```python
from qiskit import QuantumCircuit

qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)

converted, post_select = qubit.qiskit_converter(qc)
assert post_select is None
assert converted.input_modes == 4

converted, post_select = qubit.qiskit_converter(qc, allow_post_selection=True)
assert post_select is not None
assert converted.input_modes == 4
assert [rule.modes for rule in post_select.rules] == [(0, 1), (2, 3)]

sampler = lw.Sampler(
    converted,
    State([1, 0, 1, 0]),
    1000,
    post_selection=post_select,
    random_seed=1,
)
results = backend.run(sampler)
assert set(results.keys()) == {State([1, 0, 1, 0]), State([0, 1, 0, 1])}
assert sum(results.values()) == 1000
```

The Bell state above gives outputs |00> and |11> only, in roughly equal numbers.

```python
qc = QuantumCircuit(3)
qc.cx(0, 2)
converted, _ = qubit.qiskit_converter(qc)
assert converted.input_modes == 6

qc = QuantumCircuit(3)
qc.ccx(0, 1, 2)
try:
    qubit.qiskit_converter(qc)
except ValueError:
    pass
else:
    raise AssertionError("ccx needs allow_post_selection=True")
converted, post_select = qubit.qiskit_converter(qc, allow_post_selection=True)
assert len(post_select.rules) == 3

qc = QuantumCircuit(4)
qc.ccx(0, 1, 3)
try:
    qubit.qiskit_converter(qc, allow_post_selection=True)
except ValueError as error:
    assert "adjacent" in str(error)
else:
    raise AssertionError("non-adjacent ccx must raise")

qc = QuantumCircuit(3)
qc.ccx(0, 1, 2)
qc.cx(0, 1)
qc.cx(1, 2)
try:
    qubit.qiskit_converter(qc, allow_post_selection=True)
except ValueError as error:
    assert "towards the end" in str(error)
else:
    raise AssertionError("early ccx must raise")

qc = QuantumCircuit(2)
qc.cx(0, 1)
qc.cx(0, 1)
_, heralded = qubit.qiskit_converter(qc)
ps_circuit, post_select = qubit.qiskit_converter(qc, allow_post_selection=True)
assert heralded is None
assert len(post_select.rules) == 2
assert ps_circuit.n_modes == 10

qc = QuantumCircuit(1)
qc.h(0)
assert qubit.qiskit_converter(qc, allow_post_selection=True)[1] is None
```

```python skip
qc = QuantumCircuit(1)
qc.id(0)
qubit.qiskit_converter(qc)  # ValueError: Unsupported gate 'id'
```
