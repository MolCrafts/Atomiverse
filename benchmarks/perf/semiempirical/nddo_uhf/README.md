# AM1 UHF spin diagnostics

The `peroxy-cold` variant with three methylene groups uses the neutral
aminoperoxy doublet (14 atoms, 32 orbitals, 19 alpha and 18 beta electrons).
Run the complete force call, including spin diagnostics, with

```sh
atv_perf run --case semiempirical.nddo-uhf-cpu --variant peroxy-cold --size 3 --threads 1 --warmup 1 --repeats 5
```

## Time spent computing atomic spin and total spin squared

The comparison below covers only the calculation from two existing spin
densities. It excludes the SCF, force calculation and file output. On one
AMD EPYC 9965 thread, the best of five alternating pairs after one warm-up
pair gave the following times.

| Calculation | Time for 1,048,576 evaluations | Time per evaluation |
| --- | ---: | ---: |
| Atomiverse `nddo_spin` | 0.195024 s | 186 ns |
| OpenMOPAC 23.2.5 `writmo` spin calculation | 0.456098 s | 435 ns |

Atomiverse was 2.34 times as fast for these diagnostics. The full force
call has a different scope. AmberTools 26.0 SQM 19 accepts only spin
multiplicity 1 for AM1, so it cannot evaluate this doublet.

Both calculations used the same FP64 lower triangles from the
[OpenMOPAC 23.2.5 AUX file](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/tools/tb_oracle/inputs/mopac/uhf-23.2.5/outputs/aminoperoxy.aux.txt).
The reference calculation is embedded in the output routine. A separate
timing harness compiled the numerical statements of
[`writmo.F90`](https://github.com/openmopac/mopac/blob/052691223d19935a89f0fe18cd12301bd83e4201/src/output/writmo.F90#L832-L873)
(lines 832-842 and 867-873), storing each atomic sum in an array in place
of the formatted write. Both builds used GCC 15.2.0 with
`-O3 -march=x86-64-v3`.

Each sample summed wall times of 16,384 batches of 64 evaluations.
The reference overwrites its alpha density. Both paths restored identical
inputs and prepared their output storage before each timed batch. After
each batch, every result had to match the archived counts exactly,
`AO_SPINS` summed by `AO_ATOMINDEX` within 1e-7 e per atom, and
`TOTAL_SPIN` within 1e-7 in units of ℏ². The atomic spin sum had to equal
1 e within 1e-9 e.
