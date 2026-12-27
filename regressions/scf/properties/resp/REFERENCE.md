# Single-stage RESP on supplied potentials

The external reference is the compiled AmberTools 26.0 `resp` executable
(SHA256 `1a405c173ccf561987e2317e61412c9fa4a5c1291d9a3855f07674a6095d964e`).
Each `.in` deck names its `.esp` file on the title line, without the suffix.
The ESP records contain atom and probe counts, atom positions in bohr, then
potential in Hartree/e and probe coordinates in bohr. Both programs consume
these rounded records. The potentials were evaluated with PySCF 2.15.1
RHF/STO-3G using `mk_grid` and `esp_at` from `tools/pin_charges_oracle.py`
at one probe per square angstrom per shell (four for decane).

From the repository root with AmberTools on PATH, regenerate the printed
charges and convergence counts, then replay with an HF-enabled Python build.

```bash
cases=regressions/scf/properties/resp
python tools/resp_oracle/pin.py --cases "$cases" --scratch "$(mktemp -d)" > "$cases/pins.jsonl"
python "$cases/replay.py"
```

Each invocation runs
`resp -O -i case.in -o case.out -e case.esp -t case.qout -p case.punch`.
The `charges` arrays in `pins.jsonl` are the 8F10.6 output records in e.
For example, water gives `Convergence in    2 iterations` and
`-0.613788  0.306992  0.306796`. Zero weight has no nonlinear iterations.
Require absolute error at most 1e-5 e for **each** printed charge and
1e-10 e for the full-precision sum against the input molecular charge.
The rounded charges need not sum exactly. Water with zero restraint must
miss the default water pin. Ammonium tests a total of +1 e.

## Algorithm

The reference routines are `matpot`, `matbld`, `rstran`, `charge_opt` and
`pun_sum` in [AmberClassic resp.F](https://github.com/Amber-MD/AmberClassic/blob/main/src/antechamber/resp.F)
(source SHA256 `abd81effddd68cd201a3d331d27bf0f19dc5dd23ac4b50a37d779532ddac6e88`).
The distributed executable supplies all pins.

For M probes and N atoms let A contain inverse distances in atomic units.
A blocked symmetric rank-k update on [A,V] gives the normal matrix AᵀA
and right side AᵀV in one pass. Each distance is evaluated once.
The arithmetic cost is O(MN²) with O(N² + BN) panel and matrix storage
for B probes per block. Each pivoted LU solve costs O(N³).
Append a row and column of ones for the molecular charge and use a zero
multiplier diagonal to enforce the constraint exactly. Amber floors this
diagonal at 1e−10. The per-atom comparison above includes that difference.

The harmonic initialization adds the restraint weights to the diagonal.
Thereafter add aᵢ/√(qᵢ² + 0.01) instead, from the hyperbolic penalty
derivative divided by qᵢ. Stop when the Euclidean charge change divided by N
is below 1e−6 e after at least two updates. Report failure after 24 updates.
Without an effective restraint the ordinary MK fit retains its minimum-norm
solution for degenerate sites.

## Device replay and larger cluster

Run `python regressions/scf/properties/resp/replay.py --cuda` with the HF
and CUDA extension. This checks both sets of charges against Amber and
each device charge against its CPU counterpart at relative tolerance
1e−9 with zero absolute allowance. A zero must match exactly. The water
controls must distinguish both hydrogen restraint and zero weight from
the default.

The device forms the same lower triangle with FP64 cuBLAS SYRK in panels
of up to 16,384 probes. For H exempt sites the constrained columns must
have full rank. A symmetric eigensolve checks the smallest eigenvalue
of A_HᵀA_H + 11ᵀ against (M + 1) times machine epsilon times the largest.
The check costs O(H³). A conditional CUDA graph rebuilds the bordered
system, solves by pivoted LU and reduces the charge sum and squared
change across blocks. It stops on convergence, a solver or charge error,
or the update limit. The unrestrained fit uses the CUDA MK spectral solve.

The timing deck is a neutral ring of 192 waters at 3 Å oxygen spacing.
Its potential is a superposition of rotated frozen monomer densities
(PySCF 2.15.1 RHF/STO-3G). Monomer MK shells are clipped against the two
nearest neighbours on either side at the outer shell radius. Regenerate
with `python -m tools.resp_oracle.water_ring DIR` into an empty directory.
The 576 sites and 29,568 probes in `ring.esp.gz` decompress to SHA256
`51dfc3d92410b5826c29f90748685443c95c97dd306773a0d07d5725c2b3d89d`.
The pin script decompresses the archive before invoking Amber.

With one OpenMP and BLAS thread, run
`python benchmarks/compare/cuda-resp/time_fit.py amber` with AmberTools
on PATH or replace `amber` with `cuda` for the device comparison.
Five alternating runs time the public call with parsed samples and the
Amber process including deck reads and output writes. Decompression and
the initial CUDA warmup are outside the timers. Use `profile` under
Nsight Systems with CUDA profiler API capture and node-level graph tracing
to isolate one warmed public fit.
