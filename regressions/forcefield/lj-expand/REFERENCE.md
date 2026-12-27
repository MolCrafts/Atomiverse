# Expanded Lennard-Jones dimers

Run `python tools/lammps_oracle/pin_lj_expand.py` with single-rank LAMMPS
20250722 to regenerate `lammps.jsonl`. The script fills
`tools/lammps_oracle/inputs/radial/in.dimer` in LJ units with atom 1 at
(origin, 4, 4) and atom 2 at end. Parameters are epsilon, sigma, delta,
nominal cutoff and shift flag. Tail corrections are off.

Compare each total energy, force (tag then xyz) and extensive virial
(xx, yy, zz, xy, xz, yz) independently at 1e-8 relative. Require exact
zeros for zero references, including all components at and outside the cutoff.
