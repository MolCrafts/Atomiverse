# Capped steepest descent against OpenMM CPU

Compile `compare.cpp` as C++20 with the Atomiverse CPU minimizer and
potentials enabled. Link to Atomiverse and OpenMM, then run with
`OMP_NUM_THREADS=1 OPENMM_CPU_THREADS=1 ./compare`. Set
`OPENMM_PLUGIN_DIR` to the OpenMM plugin directory if needed.

The system repeats both [anchor decks](../../../regressions/minimizer/fixed-atom/REFERENCE.md)
7,143 times. Only bonded neighbors interact. Use identical numerical
units in both engines by taking the reduced length, energy and mass
units as nm, kJ/mol and dalton. OpenMM's HarmonicBondForce takes twice
the Atomiverse spring coefficient. CustomIntegrator.addComputePerDof
updates positions with the same capped acceleration as
[SD](../../../regressions/minimizer/sd/REFERENCE.md), with mass 12,
alpha 0.5 and cap 0.005. A per-particle multiplier zeros anchor moves.
The strict force threshold of zero disables early stopping.

Each of five pairs starts from the same coordinates. Timings exclude
system construction and input reset. They include 100 updates and
final positions, energy and forces via Minimize.run and
CustomIntegrator.step followed by Context.getState. Each pair checks
the step counts, exact fixed positions, mobile coordinates within
1e-9 absolute, and forces and energy within 1e-9 relative with exact
zeros. Use the best time for each engine.

For the second comparison compile the same file as CUDA C++20
(`nvcc -x cu`) with the OpenMM include path and the CUDA-enabled
Atomiverse library. This version uses only the OpenMM Vec3 header.
Run with `OMP_NUM_THREADS=1 ./compare` on the device host. Each pair
times the CPU and CUDA drivers on separate copies of the same Frame,
including the final transfer. The CUDA comparison also checks all six
virial components against CPU at 1e-9 relative with exact zeros.
