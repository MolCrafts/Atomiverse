# PDDG/PM3 molecular forces

Run a fresh neutral singlet calculation on 40 distorted waters (120 atoms,
240 orbitals) using the 4 Å grid in `nddo_water.h`.

```sh
atv_perf run --case semiempirical.pddg-pm3-cpu --size 40 --threads 1
```

On one AMD EPYC 9965 thread, Atomiverse (GCC 15.2.0, Release, FP64) took
0.11854 s per call and AmberTools 26.0 SQM took 0.47653 s, a 4.02-fold
speedup. These are the best times from five alternating pairs after warm-up.
The 32-water case took 0.076 s, below the 0.1 s target for a sample.
Atomiverse timed method construction and `calc_forces` on a prepared Frame.
SQM timed the single-point executable including input and output.

The SQM input used the same positions in Å and the following settings.

```text
 &qmmm
 qm_theory='PDDG-PM3', qmcharge=0, maxcyc=0, verbosity=4,
 scfconv=1.d-10, tight_p_conv=1, itrmax=1000,
 /
```

Both calculations used a density threshold of 1e-10 and an energy threshold
of 1e-10 kcal/mol (1e-10 / 23.061 eV). SQM prints energy gradients under
"Forces on QM atoms". Displacing the first hydrogen of the water monomer by
±0.0001 Å along x gives a positive energy slope of 5.6532 kcal/mol/Å,
matching the printed component. Negate each component and divide by 23.061
to compare forces in eV/Å.

For 40 waters the absolute differences from AmberTools 26.0 SQM were
3.44e-9 eV in total energy and 2.62e-10 eV in heat of formation. The
maximum differences over the Frame were 4.97e-4 e in Mulliken charges
(printed to 0.001 e) and 3.30e-10 eV/Å in signed force components.
