# Original Tersoff in metal units

The reference is single-rank LAMMPS 22 July 2025 (20250722) with MANYBODY.
Use its Python package and distributed potential files. From the repository
root, regenerate the pins and run the public comparison with the matching
Atomiverse extension and molpy installed.

```sh
python tools/lammps_oracle/pin_tersoff.py > regressions/forcefield/tersoff/lammps-20250722.jsonl
OMP_NUM_THREADS=1 python -m benchmarks.compare.tersoff-lammps.compare
```

The inputs in `tools/lammps_oracle/inputs/tersoff` use `in.tersoff` with
each header in `cases` giving case, file stem, type labels, shift, three box
lengths, xy/xz/yz tilts and atom count. The next rows are type and x/y/z in Å.
The JSON lines record SHA-256 for the expanded deck (potential basename)
and potential bytes. Values are total PE in eV, xyz forces in tag order
(eV/Å), then the six components of `compute pv all pressure NULL virial`
times volume divided by nktv2p (eV, xx yy zz xy xz yz).

Every nonzero component must agree within 1e-8 relative. Exact zeros are
required for the transverse components of the axial inner dimer and all
outputs at the outer cutoff. Each case runs twice in both input orders.
The Si cases exercise nonzero lambda3, a tilted boundary, two images of a
neighbor, a radial shift and both cutoff endpoints. SiC uses both type
orders and Erhart–Albe uses m=1. The synthetic custom table puts the C
neighbor outside the Si–C radial cutoff but inside the Si–Si–C environment.
Reversing the sign of the angular derivative must fail the tilted case.

## Equations and traversal

See LAMMPS stable_22Jul2025 `src/MANYBODY/pair_tersoff.cpp` (eval, zeta,
force_zeta, ters_bij, ters_bij_d and ters_zetaterm_d), its header (ters_gijk)
and `src/OPENMP/pair_tersoff_omp.cpp` at e8c4c278a8 (eval). Newton ownership
by tag parity and image order counts repulsion once. Directed attraction
counts each orientation with weight 1/2. For shifted radii r and s, physical
unit vectors u and v and t = u·v, each third image contributes

$$
q=f_c(s)g(t)\exp[(\lambda_3(r-s))^m],\quad
g(t)=\gamma[1+c^2/d^2-c^2/(d^2+(h-t)^2)].
$$

With ζ the sum of q, the directed attraction is
$-B f_c(r)\exp(-\lambda_2 r)[1+(\beta\zeta)^n]^{-1/(2n)}/2$.
The radial record is (i,j,j) and each q uses (i,j,k). For physical lengths
a and b, the first leg gradient of q is
$(q_r-t q_t/a)u+(q_t/a)v$ and the second is
$(q_s-t q_t/b)v+(q_t/b)u$. Caching the two parenthesized coefficients
and the shared angular derivative avoids a second exponential evaluation.
After multiplying by minus the energy derivative with respect to ζ,
each leg contributes displacement times force to the virial, with the
opposite force on the center. Each thread retains up to 64 short legs,
streaming and recomputing any excess. Work is quadratic in coordination
with constant scratch per thread beyond the engine's force rows.

The comparison also generates a seeded, displaced 23³ FCC cell of
48,668 Si atoms at 0.055 Å⁻³ with a 0.3 Å skin. After warmup it alternates
five single-thread Evaluate calls and five LAMMPS run-zero calls. Both
include neighbor construction, energy, forces and virial. Setup is separate.
