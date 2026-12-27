# Resuming a frozen neighbor phase

Run `python tools/lammps_oracle/pin_neighbor_regrow.py` with LAMMPS 22 Jul
2025 and one thread to regenerate `lammps-20250722.jsonl`. The script
includes the input deck. It records extensive LJ energy shifted at the cutoff, pressure times
volume without kinetic contributions (xx yy zz xy xz yz), coordinates,
velocities and forces by tag. Two asymmetric 32-atom slabs approach with
relative speed 20. The initial x gap exceeds the search radius 2.8.
After two steps of 0.01 the gap is below 2.8 and the half-skin displacement
0.15 has been exceeded. The two Hilbert clusters then require four directed
entries instead of two.

Compile `replay.cu` with CUDA C++20 and link against Atomiverse with MD,
neighbor and potentials. Run `python regressions/md/neighbor-regrow/replay.py`
for CPU or append the path to that executable for CUDA. Python drives
continued MD. The companion repeats each prefix with reserves two and four.
Step two exercises growth at the last step, later prefixes exercise resumed
integration. Captures must contain each completed label exactly once.
Relative limits are 1e-8 against LAMMPS and 1e-9 between FP64 backends.

The physical reference is LAMMPS Verlet, Neighbor::decide and
PairLJCut::compute. The recovery policy is specific to Atomiverse.
For cluster density ρ/32, approximate the difference of the cluster boxes by
a cube of edge a = 3(32/ρ)^(1/3). Dilation by the search ball adds face,
edge and corner volumes 6a²r + 3πar² + 4πr³/3 to a³. This constant-cost
estimate only reserves memory. Exact scanned counts determine overflow.
Repair costs linear space in the new CSR capacity and repeats the neighbor
and later phases, preserving the initial half kick and drift.
