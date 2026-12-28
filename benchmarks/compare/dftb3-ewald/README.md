# Periodic DFTB3 water forces

From the repository root, use a Python environment with NumPy, Atomiverse
and molpy. For the reference, put DFTB+ 26.1 on PATH and set
`ATV_DFTBPLUS_SK_3OB` to the directory containing the 3ob-3-1 SKF files.

```sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python benchmarks/compare/dftb3-ewald/run.py --repeat 5
```

This alternates the public `DFTB3.forces(frame)` call and the DFTB+ process
on the [same 64 polar water molecules](../../../tools/tb_oracle/inputs/dftbplus/dftb3-ewald/bulk).
Both start from neutral atoms at Γ and zero electronic temperature, with
DampXH exponent 4, SCC tolerance 1e-10 e, 200 iterations maximum and Ewald
tolerance 1e-13. No geometry optimization or gradient stopping test applies.

The JSON lines include the warm-up (trial −1), each measured solve and
the best wall times with system load. Timing includes DFTB+ process startup
and file I/O. Input preparation and checking energies and forces against the
[archived pin](../../../regressions/semiempirical/dftb3/REFERENCE.md) happen
outside the timer.

To check one installation independently, run either command below.

```sh
python benchmarks/compare/dftb3-ewald/run.py --repeat 5 --engine cpu
python benchmarks/compare/dftb3-ewald/run.py --repeat 5 --engine dftbplus
```
