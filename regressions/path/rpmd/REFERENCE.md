# Physical-mass RPMD

Run `python pin_openmm.py inputs.json > oracle.jsonl` with OpenMM 8.6.1
Reference. No thermostat, contractions, constraints or COM removal.
The numerical LJ length, time, mass and energy units here are nm, ps, Da
and kJ/mol. Match the spring frequency with reduced T = omega_per_bead_ps / (2π).
OpenMM's effective constant is resolved independently by getTotalEnergy()
on two stationary copies of one dalton separated by one nm at 300 K.
Both cyclic links count, so the printed 6170.450890258793 kJ/mol equals
(2 omega_per_bead_ps)². Use k = 2K in HarmonicBondForce.

Require 1e-9 relative for nonzero states and energies at matching dt,
1e-12 absolute for exact zeros. Compare trajectories in max norm per field.
For second-order splitting, coarse error against the quarter step must be
within 4/3 times the coarse to half-step difference plus numerical resolution
(1e-9 times peak magnitude). Require successive differences and peak absolute
Hamiltonian drift to shrink by a factor between 3.8 and 4.2 under halving.
