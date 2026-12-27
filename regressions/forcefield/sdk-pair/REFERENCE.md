# SDK 9–6 pair references

External oracle — single-rank LAMMPS 22 Jul 2025 Update 4 (Python package
2025.7.22.4.0), LJ units, periodic cube of side 12. From the repository root
with the corresponding Python packages available, run

```sh
python tools/lammps_oracle/pin_sdk_pair.py > regressions/forcefield/sdk-pair/lammps.jsonl
OMP_NUM_THREADS=1 python benchmarks/compare/sdk-pair/replay.py
OMP_NUM_THREADS=1 python -m benchmarks.compare.sdk-pair.bulk
```

The pin script supplies the input parameters for the decks under
`tools/lammps_oracle/inputs/` in `radial/in.dimer`, `mie-cut/in.mixed` and
`pair-table/in.chain`. Each JSON line stores the input and the output of
`run 0`. Read `values` as unnormalized pe, forces in tag order (xyz), then
the six components of pressure NULL virial times volume/nktv2p
(xx yy zz xy xz yz). The repulsive dimer gives pe = 2.234466999408096
and atom 1 fx = −43.146521350702514.

Compare MD and Evaluate separately at 1e-8 relative per nonzero component
and 1e-12 absolute for physical zeros. At the minimum r = (3/2)^(1/3) σ,
the energy derivative vanishes so all forces and virials are physical zeros.
Require exact zero throughout cut, outside and excluded. The chains put
intermediate beads beyond the cutoff to isolate the endpoint weight.
Changing the repulsion to exponent 12 must fail both energy and force.

## Algorithm

LAMMPS tag `stable_22Jul2025_update4`, `src/CG-SPICA/pair_lj_spica.h`
registers lj/spica and lj/sdk. See `lj_spica_common.h` for lj9_6 and
`PairLJSPICA::{settings,coeff,init_one,compute,eval,single}` in
`pair_lj_spica.cpp`. The symmetric table stores A = 6.75 ε σ⁹,
B = 6.75 ε σ⁶ and the optional shift Uc = A/rc⁹ − B/rc⁶ (zero otherwise).
Explicit cross rows preserve SPICA's independent pair parameters.

For q = 1/r² and t = q sqrt(q), U = w [t² (A t − B) − Uc].
Differentiation gives the displacement multiplier w q t² (9 A t − 6 B).
The half list counts each interaction once. Ordinary force steps accumulate
the central force in registers while scattering the opposite forces.
Tally and fractional-weight steps batch reciprocal powers with xsimd.
Both paths cost linear time in the number of listed neighbors.
