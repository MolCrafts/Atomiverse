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
The implementation follows AmberClassic
[`charge.c`](https://github.com/Amber-MD/AmberClassic/blob/main/src/antechamber/charge.c)
(`gascharge`, `rgasparm`, `assign`, `gasiter`, `rmscal`). This source describes
the algorithm. The installed binary produced the pins.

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
graph. The native drivers receive a transient Frame with GAS parameter
indices in `type_id` and one entry per bond. This keeps the original
force-field type namespace intact. The CPU component resolves partner
tags at setup. Both components gather from the same sparse adjacency
format and publish charges in Frame row order. Only the validated
charge column returns to the input Frame.

CUDA builds the adjacency and allocates scratch during setup.
One block owns the molecule. A stable CSR scatter lists each bond at
both ends in input order. Each row gathers only its own signed transfer
from the frozen χ values, so the two visits update different atoms and
need no atomics. CUB reduces squared changes before the block decides
whether to stop. Work per sweep and storage are linear in atoms plus
bonds. Up to 2048 atoms the two FP64 arrays occupy at most 32 KiB of
shared memory. Larger molecules use global scratch with the same
block-stride traversal.

Run the device comparison on a CUDA build with
`python -m regressions.multiscale.gasteiger.check --cuda`.
