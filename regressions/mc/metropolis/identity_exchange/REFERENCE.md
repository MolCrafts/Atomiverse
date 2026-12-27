# Equivalent terminal sites

The external oracle is OpenMM 8.6.1 (Reference, full version in every line
of `openmm.jsonl`). From the repository root, regenerate the three records
and replay them with the corresponding Python environments.

```sh
python tools/openmm_oracle/pin_identity_exchange.py --platform Reference --input tools/openmm_oracle/inputs/identity_exchange.json > regressions/mc/metropolis/identity_exchange/openmm.jsonl
python regressions/mc/metropolis/identity_exchange/identity_exchange.py
```

The lines give initial and exchanged energies in eV. The harmonic case goes
from 2 to 2, the field case from 7.702041028867283 to 4.702041028867285
and the periodic case from 13.702041028867288 to −1.2979589711327122.
Require 1e-8 relative agreement for each energy and difference, with exact
zero for the harmonic difference. Adding `--no-swap` to the replay must fail
on the field difference (0 versus −3 eV).

OpenMM's `HarmonicBondForce::addBond` and `Context::getState` invoke
`ReferenceCalcHarmonicBondForceKernel::execute` and
`ReferenceCalcCustomExternalForceKernel::execute` in
`platforms/reference/src/ReferenceKernels.cpp`. The harmonic interaction
(`SimTKReference/ReferenceHarmonicBondIxn.cpp`, `calculateBondIxn`) uses
½k(r−r₀)². For Atomiverse K in eV/Å², k = 200 K × 96.48533212331002
in kJ/mol/nm². The equal bonds exchange distances. Only the field changes
the energy by −(qₐ−qᵦ) E·(rᵦ−rₐ), using unwrapped positions. The periodic
fixture uses minimum-image bonds. The return trial reverses E so both
directions can be accepted independently. A further uphill trial at 1 K
checks restoration of the accepted state.

OpenMM supplies the energies. The proposal exchanges both Cartesian and
image triples, an involution with unit absolute Jacobian. A fixed list of
P pairs gives each entry probability 1/P in both directions, including
repeated or reversed pairs. Connectivity and tags stay fixed, so eligibility
is unchanged. The log proposal ratio is zero and Metropolis accepts with
min(1, exp(−βΔU)). Scanning the owned rows and occupied topology slots
takes linear time with indexed tags and constant additional storage.
