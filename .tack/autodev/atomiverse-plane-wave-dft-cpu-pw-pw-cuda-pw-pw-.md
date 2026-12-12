# Plane-wave DFT: CPU and CUDA PW

Gate each case against live Quantum ESPRESSO 7.6 `pw.x`: energy including
−TS when smeared within 1e-5 Ha, every force component within 1e-4 Ha/Bohr,
and all six stress components within 2e-3 eV/Å³. Keep decks and reference
records together under `regressions/pw/` and record the oracle pin script.

## pending

- Complete closed-form analytic stress on CPU, then CUDA.
- Validate CUDA UKS FD/MP and multi-k stress.
- Resolve the LSDA × MP signed-density boundary on compressed H₃.
- Pin a nonzero Kleinman–Bylander force against QE.
- Add NLCC.
- Add USPP and PAW.
- Add periodic hybrids.
- Add noncollinear spin and SOC.

## in_progress

## done

## blocked
