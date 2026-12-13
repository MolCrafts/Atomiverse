# Displaced Si₂: nonzero NC-UPF Kleinman–Bylander forces

`input.in` is a restricted Γ PBE calculation in a 6 Å cube, with six bands,
eight valence electrons, Fermi–Dirac `degauss=0.02` Ry, 48/192 Ry cutoffs,
and a 60³ QE FFT grid. Both engines use `tests/data/pw/Si_lda_nc.upf` as-is
(scalar NC, no NLCC). The functional override is intentional. The atoms are
at (2, 2, 2) and (3.8, 3.2, 3.0) Å. Neither atom is at a symmetry zero.

## Independent pin

`qe.json` records the input, UPF and output SHA-256 digests, original numbered
output lines and converted values from Quantum ESPRESSO 7.6, Tack job
`c-177bc721-ab6`, run `92c934b37f9a410e998c6ae18e536dd5`, `qe-kb/qe.out`.
The deck and UPF hashes and every observable match the earlier 48-60 capture
from `c-dba5b993-acc` (output SHA-256
`c29e601ef9bba67203b1f0c65e8dddd4e6e9d60fe9c83ba709d931c14149650a`).

Lines 455 and 457 give −15.47365635 Ry **including** −TS = −0.06810230 Ry.
Lines 470–471 give total forces ±(0.022224745, 0.024003695, 0.020923205)
Ha/Bohr. Lines 472–474 independently give KB forces ±(0.022943860,
0.012770555, 0.009213575) Ha/Bohr. Subtracting the mean-free KB block
changes the largest total component by 0.02294386 Ha/Bohr, 229 times the gate.
Lines 496–499 give compression-positive stress. Conversion is 0.5 for Ry → Ha
and 0.5 × 27.211386245988 × 1.8897261245650618³ for Ry/Bohr³ → eV/Å³.

## Algorithm and reproduction

In QEF/q-e tag `qe-7.6`, `PW/src/forces.f90:forces` calls `force_us` (128),
assembles and corrects total forces (259–325), then prints the nonlocal block
(364–366). `PW/src/force_us.f90:force_us` forms ordinary overlaps (70–72),
differentiates β (74–88), contracts occupied bands (106–120), scales and
reduces (162–188). See `Modules/becmod.f90:calbec_bec_type`, `calbec_gamma`
and `calbec_k`. Atomiverse uses the full complex sphere, not QE's doubled
Γ half-sphere. Its momenta already include the inverse-length scale.
`setup_kb_projectors` rotates the complete same-l D blocks and β together.
`accumulate_nl_forces_k` uses those Hamiltonian panels, contracts all bands
at once and reuses the weighted overlaps for the three −i(G+k)β panels.
There is no augmentation term. The private breakdown takes the ionic + local
sum and the reduced KB accumulator before addition, without changing the
Hamiltonian, rerunning SCF or requesting another band solve.

In the staged job copy, with one OpenMP and OpenBLAS thread for QE:

```sh
case_dir=regressions/pw/nc-upf-kb-force
mkdir -p "$JOB/qe-kb/scratch"
cp "$case_dir/input.in" tests/data/pw/Si_lda_nc.upf "$JOB/qe-kb/"
(cd "$JOB/qe-kb" && /usr/local/bin/pw.x -in input.in > qe.out)
python3 tools/qe_oracle/pin_nc_upf_kb_force.py --input "$JOB/qe-kb/input.in" \
  --upf "$JOB/qe-kb/Si_lda_nc.upf" --output "$JOB/qe-kb/qe.out" --json "$JOB/qe.json"
```

For the standalone case only, append `add_executable(kb_cpu regressions/pw/nc-upf-kb-force/cpu.cpp)`
and `target_link_libraries(kb_cpu PRIVATE atomiverse)` to the staged root
CMake file before configuring the CPU PW closure. From that copy's root:

```sh
cmake --build build/autodev --target kb_cpu atv_tests -j 14
ctest --test-dir build/autodev -R 'PwForces.PwForcesFromBands' --no-tests=error --output-on-failure
OMP_NUM_THREADS=4 build/autodev/kb_cpu | grep '^{' > "$JOB/cpu.json"
python3 "$case_dir/check.py" "$JOB/cpu.json" "$JOB/qe.json"
```

`pw.nc-upf-kb-force.pbe` is the periodic benchmark row for public total
observables. The standalone case additionally requires closed-form stress,
checks KB separately and requires the same-state omission control to fail.

## CPU acceptance

In the same job, `cpu::pw::PW` converged in 16 iterations (eight electrons,
−TS = −0.06810242829116629 Ry). The free energy was −7.736828799709494 Ha,
or −6.247095e−7 Ha relative to QE (limit 1e−5 Ha). The combined evaluation
used one final-state sweep and analytic stress. Signed CPU minus QE residuals
follow; the last column omits only the KB force accumulator.

| Atom, axis | Total (Ha/Bohr) | KB (Ha/Bohr) | Without KB vs total (Ha/Bohr) |
| --- | ---: | ---: | ---: |
| 1 x | −8.472753e−6 | −1.268910e−5 | −0.022939644 |
| 1 y | −5.914865e−6 | −8.244735e−6 | −0.012768225 |
| 1 z | −3.786802e−6 | −6.303441e−6 | −0.009211058 |
| 2 x | +8.909987e−6 | +1.331638e−5 | +0.022939454 |
| 2 y | +6.142880e−6 | +8.566251e−6 | +0.012768132 |
| 2 z | +3.925234e−6 | +6.489095e−6 | +0.009211011 |

All six totals and all six KB values pass 1e−4 Ha/Bohr. All six omission
controls fail it. Stress residuals (xx, yy, zz, xy, xz, yz) in eV/Å³ are
(−6.634143e−8, −5.551008e−8, −2.893706e−7, +2.857410e−7, −4.094021e−8,
+8.732119e−8), each within 2e−3 eV/Å³.

## A100 acceptance

Tack job `c-58c51399-a3f`, run `0bf881ae7a8144f2915bde0b96fcf514`, ran
both methods and live QE 7.6 together. `qe-kb/qe.out` SHA-256 was
`3e204f604bb5d6563e5fb9d04f5dd484bfc177a361083ba0c4442f3da6f85c76`.
The input and UPF hashes and all QE observables match `qe.json`.
CUDA converged in 15 iterations to −7.73682892719155 Ha including
−TS = −0.06810244225630294 Ry. Maximum absolute differences:

| Comparison | Energy (Ha) | Total force (Ha/Bohr) | KB force (Ha/Bohr) | Stress (eV/Å³) |
| --- | ---: | ---: | ---: | ---: |
| CUDA vs QE | 7.522e−7 | 8.664e−6 | 1.345e−5 | 2.972e−7 |
| CUDA vs CPU | 1.275e−7 | 2.466e−7 | 1.306e−7 | 2.723e−8 |

`project_frozen_nonlocal` shares β, C and DC with the analytic virial.
For the `force_us` contraction, `frozen_mul_q` and cuBLAS form β†(qαΨ);
`frozen_force_overlap` accumulates the occupation-weighted imaginary part
by atom. The diagnostic run retains KB and local + ionic panels separately
until the normal final download. Without KB, all six CUDA force residuals
against QE exceed 0.0092 Ha/Bohr. No second solve is involved.

For the staged CUDA build, retain `kb_cpu` and add `kb_cuda` from `cuda.cu`
in this directory, linking `atomiverse` with `CUDA_SEPARABLE_COMPILATION ON`.
Configure PW and CUDA with architecture 80, then run from the staged root:

```sh
cmake --build build/autodev --target atv_tests_cuda test_cuda_planewave_internal_frozen_operator_virial kb_cpu kb_cuda -j16
ctest --test-dir build/autodev -R 'FrozenOperatorVirial.AccumulateProjectedNonlocalForcesMatchesCpuBands' --no-tests=error --output-on-failure
for backend in cpu cuda; do
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 build/autodev/kb_$backend | grep '^{' > "$JOB/$backend.json"
  python3 "$case_dir/check.py" "$JOB/$backend.json" "$JOB/qe.json"
done
python3 "$case_dir/check.py" "$JOB/cuda.json" "$JOB/cpu.json"
```
