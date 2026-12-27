# Switched constant forces in Verlet MD

The external reference is LAMMPS stable_22Jul2025 (20250722), single rank,
LJ units. From the repository root, run
`python tools/lammps_oracle/pin_force_epoch.py > regressions/md/force-epoch/lammps.jsonl`
with that LAMMPS Python module. The script loads
[`in.force_epoch`](../../../tools/lammps_oracle/inputs/force-epoch/in.force_epoch)
and prints [the records](lammps.jsonl) in atom ID order.

The script mounts A = (1, 2, 3), switches to B = (−1, −2, 3), repeats B,
returns to A and, for addforce, switches the selected type from 1 to 2.
Each new mount uses `run 0` for setup followed by `run 1 pre no`.
The repeat uses only the latter. Lines 3–4 give addforce PE of −4.4375
and −4.96875 across the first B step. Lines 12–13 give efield PE of
−125.76953125 and −126.009765625. Atom 1 crosses the x boundary on that step.

## Observable

LAMMPS `FixAddForce::setup` and `FixEfield::setup` apply the current
`post_force` before the initial kick. With zero pair forces, the force is
the selected pull (zero elsewhere) or charge times field. Both conversion
factors are one. With `Domain::unmap`, \(r^u=r+16n\) and
\(U=-\sum_i F_i\cdot r_i^u\). The bias is the entire PE. Read forces
from the atoms because the addforce vector reports the force before the pull.
The six configurational virials are zero with `fix_modify virial no`.

For \(h=1/8\), `FixNVE::initial_integrate` and `final_integrate` give

\[
\Delta r_i^u/h-v_{i,0}=h F_i/(2m_i),\qquad
v_{i,1}=v_{i,0}+h F_i/m_i.
\]

Check the first kick separately from the final force. Compare
\(\sum_i F_i\cdot\Delta r_i^u\) to the setup bias minus the final bias
(0.53125 for addforce B and 0.240234375 for efield B). This excludes
the energy change from switching the arguments at fixed coordinates.

## Replay

Link [force_epoch.cpp](force_epoch.cpp) against `atomiverse` as C++20.
For the device client compile as CUDA C++20 with `FORCE_EPOCH_CUDA`.
The client edits the borrowed fix between one-step public MD calls on
the same Frame. A separate driver starts from a copy of the A boundary
with B mounted fresh. Compare both B outputs to the same B row.
The CPU force revision and CUDA graph epoch each compare three double bit patterns and the type
selector in constant time per observation. A changed snapshot advances
the generation so the driver recomputes the initial force. CUDA also
uses that generation in the graph key and for field subtraction. The
resident force kernels and block energy reductions are unchanged. Multiplying by
an odd integer preserves a change in bit 63, so XOR with a second changed
sign bit would otherwise cancel the first change.

Use componentwise relative tolerances of 1e-8 against LAMMPS and 1e-9
for FP64 device against CPU, with the same absolute limits at zero, for
positions, kicks, velocities, forces, energy, work and all six virials.
Require exact images.
