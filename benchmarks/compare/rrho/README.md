# RRHO thermochemistry against PySCF

Compare Atomiverse and PySCF on the cubic spring network from
`benchmarks/perf/vibration/rrho.cpp`. The default side of 10 gives
1,000 carbons at 1 Å spacing with 2,700 nearest-neighbour springs
(k = 4 eV/Å²), 2,994 internal modes and proper rotation group order 24.
Use 298.15 K, 1.01325 bar and a singlet. PySCF receives the analytic
Cartesian Hessian of the springs. Atomiverse includes 6N displaced force evaluations.
Both solve the full projected spectrum directly, with no iterative
convergence threshold. The timed calls include thermal analysis and
exclude imports, input generation and serialization.

Run from the repository root with molpy and a double-precision Atomiverse
build with MD and vibrations enabled. Install PySCF 2.15.1 on the CPU host.
Run the second measurement with a CUDA build on the GPU host, then bring
both files together for the NumPy check. Use the same thread settings on
both hosts.

```sh
B=benchmarks/compare/rrho/compare.py
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python "$B" cpu pyscf > host.jsonl
python "$B" cuda cpu > device.jsonl
python "$B" --check host.jsonl device.jsonl
```

For a CPU-only check, omit the CUDA command and the device file.
Trial zero warms each solver. The checker compares every
trial against PySCF and device results against CPU at 1e-9 relative
tolerance with zero absolute tolerance,
then reports the best wall time in seconds from five measured trials.
Keep the two CPU times separate. To compare across hosts, multiply the
CUDA time by the host CPU time divided by the CPU time on the GPU machine.
