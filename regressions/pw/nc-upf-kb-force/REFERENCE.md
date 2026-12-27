# Displaced Si₂: nonzero NC-UPF Kleinman–Bylander forces

Restricted Γ PBE in a 6 Å cube, eight valence electrons in six bands,
Fermi–Dirac `degauss = 0.02` Ry, `ecutwfc/ecutrho = 48/192` Ry and the
explicit 60³ dense grid (`nr1 = nr2 = nr3 = 60`). Atoms at (2, 2, 2) and
(3.8, 3.2, 3.0) Å, so no force component vanishes by symmetry. Both engines
read `tests/data/pw/Si_lda_nc.upf` unchanged (scalar NC, no NLCC; the PBE
override of its LDA generation functional is intentional and identical in
both codes).

Files: `input.in` (QE deck), `qe.out` (QE output), `qe.json` (the pin),
`case.h` + `cpu.cpp` / `cuda.cu` (the Atomiverse case, public API only).

## Oracle

Quantum ESPRESSO 7.6 `pw.x` (`/usr/local/bin/pw.x` in the autodev image),
one MPI rank, `OMP_NUM_THREADS=4`.

| File | SHA-256 |
| --- | --- |
| `input.in` | `de4bddd25ce40ddfc10df8cc896fd1713408e8624f9a5cbeeb06884870381673` |
| `Si_lda_nc.upf` | `f562728aef1979c7befb68c9fa41298cf2f5e5bfc0e462bbce82b822bfef8bc9` |
| `qe.out` | `f292d0c4f71e70f00b299ed095cef4cfb7d9645d0bd91f606c29b41c61e90a86` |

`qe.json` is `tools/qe_oracle/pin_nc_upf_kb_force.py capture` applied to
`qe.out`; it records the quoted output lines and converted values
(Ry → Ha × 0.5; Ry/Bohr³ → eV/Å³ × 0.5 × 27.211386245988 ×
1.8897261245650618³; stress compression-positive, xx yy zz xy xz yz).

```text
   2:      Program PWSCF v.7.6 starts on 15Dec2026 at 21:20:29
 455: !    total energy              =     -15.47365635 Ry
 457:      smearing contrib. (-TS)   =      -0.06810230 Ry
 466:      convergence has been achieved in  18 iterations
 468:      Forces acting on atoms (cartesian axes, Ry/au):
 470:      atom    1 type  1   force =     0.04444949    0.04800739    0.04184641
 471:      atom    2 type  1   force =    -0.04444949   -0.04800739   -0.04184641
 472:      The non-local contrib.  to forces
 473:      atom    1 type  1   force =     0.04588772    0.02554111    0.01842715
 474:      atom    2 type  1   force =    -0.04588772   -0.02554111   -0.01842715
 496:           total   stress  (Ry/bohr**3)                   (kbar)     P=       -5.04
 497:   -0.00006674  -0.00008542  -0.00007112           -9.82      -12.57      -10.46
 498:   -0.00008542  -0.00002716  -0.00006526          -12.57       -4.00       -9.60
 499:   -0.00007112  -0.00006526  -0.00000886          -10.46       -9.60       -1.30
 618:    JOB DONE.
```

Every total-force component is 0.0209–0.0240 Ha/Bohr and every KB
(non-local) component 0.0092–0.0229 Ha/Bohr, i.e. at least 92 times the
1e-4 Ha/Bohr force tolerance: a wrong or missing KB term cannot pass the
total-force pin.

## Algorithm

QE: `PW/src/forces.f90:forces` calls `force_us` and prints the non-local
block; `PW/src/force_us.f90:force_us` forms ⟨β|ψ⟩, differentiates β and
contracts the occupied bands (tag `qe-7.6`).

Atomiverse, on the full complex G sphere (no Γ half-sphere doubling): with
c_{bi} = Σ_G β_i(G)* ψ_b(G), q = G + k and ∂β_i/∂R_α = −i q_α β_i,

    F_α = 2 Σ_b w_k f_b Σ_ij D_ij Im[c_{bi}* S_{bjα}],  S_{bjα} = Σ_G q_α β_j(G)* ψ_b(G)

including off-diagonal same-l D_ij. CPU force-only requests use
`accumulate_nl_forces_k` with two complex GEMMs per projector panel. The first
forms c and the second forms Ψ diag(2 w f) (Dc)†. Summing over bands first
lets all axes share the same imaginary part per mode and channel, at
O(bands × channels × modes) cost. Combined
force+stress requests form S inside `nonlocal_frozen_virial` from the
virial's own overlaps. CUDA forms the weighted band adjoint
A = Ψ diag(w f) (Dc)† once and contracts it with q β for forces and with the
radial-slope terms for the virial in the same pass
(`add_projected_nonlocal_derivatives`, frozen_operator_virial.cuh).

Explicit `fft_grid`: XC is evaluated on the 60³ density mesh itself, as QE's
`v_xc` does on its dense grid; automatic grids keep the 3/2 (LDA) and 3×
(GGA) padded quadrature.

## Reproduction

From the repository root, with `kb_cpu` / `kb_cuda` built from `cpu.cpp` /
`cuda.cu` and linked to `atomiverse`:

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p qe-kb/scratch
cp regressions/pw/nc-upf-kb-force/input.in tests/data/pw/Si_lda_nc.upf qe-kb/
(cd qe-kb && /usr/local/bin/pw.x -in input.in > qe.out)
pin=tools/qe_oracle/pin_nc_upf_kb_force.py
python3 $pin capture --input qe-kb/input.in --upf qe-kb/Si_lda_nc.upf \
  --output qe-kb/qe.out --command "OMP_NUM_THREADS=4 /usr/local/bin/pw.x -in input.in > qe.out" \
  --json qe.json
kb_cpu | grep '^{' > cpu.json && python3 $pin check cpu.json regressions/pw/nc-upf-kb-force/qe.json
kb_cuda | grep '^{' > cuda.json && python3 $pin check cuda.json regressions/pw/nc-upf-kb-force/qe.json
```

## Result (CPU and A100 CUDA vs the pin)

Tolerances: free energy 1e-5 Ha, every force component 1e-4 Ha/Bohr,
every stress component 2e-3 eV/Å³.

| Quantity (max \|Δ\|) | Tolerance | CPU − QE | CUDA − QE | CUDA − CPU |
| --- | --- | --- | --- | --- |
| energy [Ha] | 1e-5 | 2.3e-07 | 3.2e-07 | 9.1e-08 |
| forces [Ha/Bohr] | 1e-4 | 5.1e-07 | 5.7e-07 | 6.1e-08 |
| stress [eV/Å³] | 2e-3 | 3.3e-07 | 3.3e-07 | 1.3e-08 |

The pin uses the same `compare()` limits: `python3 tools/qe_oracle/pin_nc_upf_kb_force.py check native.json qe.json` exits nonzero on any excess.
