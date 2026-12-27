# Isolated IPEA-xTB water trajectories

Run from the repository root with NumPy, molpy, Atomiverse built with MD
and semiempirical support, and xtb 6.8.0. Set `XTB_PREFIX` to the installation
containing `lib/libxtb.so.6.8.0` and `share/xtb/param_ipea-xtb.txt`.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/regressions/semiempirical/ipea-xtb:${PYTHONPATH:-}"
python benchmarks/compare/ipea-bomd-xtb/time_md.py "$XTB_PREFIX"
```

The client checks libxtb against the [archived CLI gradients and energies](../../../regressions/semiempirical/ipea-xtb/REFERENCE.md)
and runs 16, 32 and 64 distorted waters on a 4 Å grid. After warmup it
alternates five pairs of four-step NVE trajectories at 0.1 fs. Each pair
compares one continuous public `MD.run` call with velocity Verlet driven
by five cold libxtb evaluations. After timing, each final energy must agree
within 0.05 eV and every signed force component within 0.001 eV/Å.

**These are raw timings only.** Both energy thresholds are 1e-8 Eh.
Atomiverse requires a maximum shell charge residual below 1e-8 e.
At accuracy 0.01 xtb requires an RMS residual below 2e-7 e. Its C API
cannot select the maximum norm or adjust the charge threshold independently.
Matching iteration counts cannot establish equivalent stopping criteria.

Each JSON line gives the warmup iteration counts, load averages, individual
wall times in seconds and endpoint errors for one size. Keep
`speed_comparison_eligible` false until both solvers enforce the same criteria.
