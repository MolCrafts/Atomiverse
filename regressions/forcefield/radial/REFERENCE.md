# Shifted radial dimers

External oracle from LAMMPS 22 Jul 2025 (20250722, stable_22Jul2025).
Run `python tools/lammps_oracle/pin_radial.py` in the offline LAMMPS environment.
It supplies style and coefficient variables to
[the deck](../../../tools/lammps_oracle/inputs/radial/in.dimer).
LAMMPS uses `PairLJCut::compute`, `PairYukawa::compute` and `PairMorse::compute`
in src/pair_lj_cut.cpp, src/pair_yukawa.cpp and src/pair_morse.cpp respectively,
with offsets from each style's `init_one`.

Reduced LJ units, unnormalized potential energy, atom 1 then atom 2 force xyz,
then extensive virial xx yy zz xy xz yz. Velocities vanish so multiplying each
pressure component by volume gives the configurational virial. All 13 values
are nonzero. Compare each to 1e-8 relative, and CUDA to CPU at 1e-9 in FP64.

```jsonl
{"wca": [3.941903458592931, -60.9667837623536, -40.64452250823573, -20.322261254117866, 60.9667837623536, 40.64452250823573, 20.322261254117866, 45.725087821765214, 20.322261254117876, 5.080565313529462, 30.4833918811768, 15.2416959405884, 10.161130627058938]}
{"yukawa": [0.9511700880497784, -1.5160262635318347, -1.0106841756878897, -0.5053420878439449, 1.5160262635318347, 1.0106841756878897, 0.5053420878439449, 1.137019697648876, 0.5053420878439452, 0.12633552196098607, 0.7580131317659172, 0.3790065658829586, 0.2526710439219726]}
{"morse": [-1.205703684524232, -2.6063056218167824, -1.7375370812111883, -0.8687685406055942, 2.6063056218167824, 1.7375370812111883, 0.8687685406055942, 1.9547292163625867, 0.8687685406055942, 0.21719213515139835, 1.303152810908391, 0.6515764054541955, 0.4343842703027971]}
```
