# Gasteiger–Marsili charges

External reference from AmberTools 26.0, build
`cuda_None_nompi_py312h6f73be3_101`. Each directory contains the canonical
`input.mol2`, the intermediate `ANTECHAMBER_GAS_AT.AC` (last field of each
ATOM line), and `gas.mol2` (ninth field of each ATOM record, in e).
`pin.json` preserves the ordered IDs, names, GAS labels, printed charge
strings, requested integer charge, command and SHA-256 hashes of the two GAS
tables. Only trailing whitespace is stripped from outputs. The final MOL2 type column contains force-field labels.

With AMBERHOME set to the AmberTools conda prefix and its bin on PATH,
generate the pins from the repository root. Replay with Atomiverse and
the benchmark dependencies installed.

```sh
python tools/gasteiger_oracle/pin.py --systems benchmarks/systems/gaff.json \
  --cases octane ethanol acetate methylammonium acetamide pyridine thiophene halogenated \
  --output regressions/multiscale/gasteiger
python -m regressions.multiscale.gasteiger.check
```

Require identical GAS labels in graph order and absolute charge errors at
most 5e-7 e per atom (half the last printed digit). Compare the unrounded
sum to the specified molecular charge within 1e-10 e. For the FP64
device comparison require absolute error at most 1e-9 times the magnitude
of each CPU charge, including exact agreement at zero.

## Algorithm

Gasteiger and Marsili, [Tetrahedron 36 (1980), 3219–3228](https://doi.org/10.1016/0040-4020(80)80168-2).
In the AmberTools 26.0 release sources under `AmberTools/src/antechamber/`,
`antechamber.c:1303` dispatches `-c gas` to `charge.c:1016` (`gascharge`).
`atomtype.c:420,2027` handles typing. In `charge.c`, see lines 2–4 for
the stopping constants, 890 (`rgasparm`), 911 (`assign`), 930 (`rmscal`)
and 945 (`gasiter`). The installed binary produced the pins.

molpy's GasteigerModel assigns GAS parameters once and starts from the
tabulated seeds. Each sweep k starting at zero freezes χ = a + bq + cq²
for every atom, replacing exact zero with 1e-10. For each unique bond,
add (χ_high − χ_low) / d_low × 2^−(k+1) to the lower-χ endpoint and
subtract it from the other. The donor divisor for hydrogen is 20.02.
This conserves the seed sum. Stop after the first RMS change ≤ 1e-5 e
or 500 sweeps, without equivalencing or renormalization. Sparse bond
iteration costs O(atoms + bonds) per sweep.

The replay checks both the graph assignment and `Evaluate.run(frame)`.
For the latter, molpy types an untyped copy of the connected molecular
graph. The CPU driver receives a transient Frame with GAS parameter
indices in `type_id` and resolves partner tags at setup. The Python CUDA
driver passes GAS labels and bond rows directly to the same device
equalizer as `assign`. This avoids allocating a dynamics Frame and its
streams and events for each independent graph. Scratch capacity is
reused per calling thread and CUDA device. Each call rebuilds adjacency,
resets validation status and starts from the GAS seeds with its own RMS
test. Both routes preserve the original force-field type namespace. Both components gather from the same sparse adjacency
format and publish charges in Frame row order. Only the validated
charge column returns to the input Frame.

CUDA builds the adjacency and allocates scratch during setup.
Each device thread validates a bond and emits both directed keys
`(source << 32) | destination`. Concurrent union operations link larger
roots to smaller roots with atomic compare-and-swap and shorten paths.
A remaining nonzero root identifies a disconnected fragment. CUB radix
sorting groups each source into a CSR row and makes duplicate bonds
adjacent. Only a validation status returns to the host at setup.
A cooperative grid owns the molecule during equalization. Each row gathers only its own signed transfer
from the frozen χ values, so the two visits update different atoms and
need no atomics. For a bond (i, j), the contribution to i is
`(χ_j − χ_i) × 2^−(k+1) / d_lower`. Reversing the indices preserves
the divisor and negates the numerator. Ties transfer zero. This gives
the same two updates as the unordered AmberTools pair traversal. Each
row also writes the next χ into a second array. A single grid barrier
publishes that array and the sum of squared changes accumulated by
atomic addition of CUB block reductions. Every thread tests the same
RMS. Three rotating sums let a thread clear the next accumulator while
other threads may still read the previous one. The grid
scales to the occupancy limit and strides over larger molecules. Work per
sweep and storage are linear in atoms plus bonds. When force storage is FP32, the component also
retains the FP64 result for Frame retrieval, so molecular charge checks
use the unrounded sum in every precision mode.

Run the device comparison on a CUDA build with
`python -m regressions.multiscale.gasteiger.check --cuda`.
