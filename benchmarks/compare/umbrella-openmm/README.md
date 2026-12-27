# Periodic harmonic windows

Run `OMP_NUM_THREADS=1 python benchmarks/compare/umbrella-openmm/compare.py`
with the Python PATH and MD bindings, molpy, NumPy and OpenMM installed.
Each independent four-atom chain carries one distance, angle and signed
torsion window. Both engines use identical masses, periodic coordinates,
spring parameters and a Verlet trajectory starting at rest. OpenMM uses
one custom force per kind on the same Reference platform as the
[accuracy deck](../../../regressions/sampling/umbrella/REFERENCE.md).

Trial zero warms both engines. Each subsequent line reports paired times
in seconds for setup, a single energy/force evaluation, reversed-row
evaluation (Atomiverse only) and a fresh trajectory with final state.
OpenMM indexes particles directly. Atomiverse resolves tags on Frame
import, so both zero-step calls include the O(windows × atoms) lookup,
Frame exchange and force work. The reversed call measures the whole cost
of re-evaluating reordered rows. The trajectory includes initial tag
resolution and one initial plus one force evaluation per step.
The best times use only the trajectory column from the five timed pairs.
