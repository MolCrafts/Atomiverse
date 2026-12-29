# GPW maximally localized Wannier functions

Marzari–Vanderbilt maximally localized Wannier functions (MLWFs) from a
multi-k GPW calculation: overlap matrices between neighbouring \(k\) points,
the spread functional \(\Omega\) minimized by conjugate gradients after a
projection start, and centers from the Berry-phase (diagonal-phase) formula.
The minimization is shared with the
[plane-wave method](pw-wannier.md#method) and described there.
`cpu::gpw::PeriodicWannier` (`set_k_points`, `set_max_iter`, `set_convergence`,
`set_step`, `set_projection`) takes a built `cpu::gpw::GpwDft`
and the Frame and returns `centers[i]` [Å] and `spreads[i]` [Å²].

The example below is closed-shell bulk diamond Si. After
`GpwDft::set_spin` the two spin channels are localized separately; the linked
record has the collinear result (\(N_\uparrow = N_\downarrow = 8\)). The
reference is the literature geometry: valence MLWFs of a covalent crystal sit
on the bond midpoints (Marzari & Vanderbilt 1997).

Record of the comparison with the reference program: [`regressions/gpw/wannier/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/gpw/wannier).

## periodic-wannier-gpw — Multi-k Marzari–Vanderbilt MLWFs, bulk Si {#periodic-wannier-gpw}

### System

| | |
| --- | --- |
| Lattice | \(a = 5.43\) Å; cell \((a/\sqrt2, a/\sqrt2, a)\) — body-centred tetragonal Si |
| Atoms (fractional) | (0,0,0), (½,½,½), (½,0,¼), (0,½,¾) |
| Basis / PP | DZVP-MOLOPT-GTH / GTH-PBE-q4 |
| Valence | 16 e⁻ → \(n_{\mathrm{occ}} = 8\) → **8 MLWFs** |
| XC / cutoff | PADE, 100 Ry |
| MLWF k-mesh | 2×2×2, time reversal off (full neighbour graph) |
| SCF | DIIS, tol 1e−7 Ha |

### Validation

The run gives 8 centers. Each lies within \(10^{-5}\) Å of its bond midpoint
under minimum image after 15 line searches, and the spread falls to
\(\Omega/\Omega_0 \approx 0.25\), with eight equal spreads of 1.552 Å². SCF
energy ≈ −15.77 Ha.

Unit tests cover the bond-midpoint generator, the neighbor weights, the
spread and its gradient, and the rejected inputs (a mesh with one point on an axis, `tol <= 0`,
metallic smearing). Give `GaussianProjection::centers` for any other crystal: a projected
run without known centers raises an error.
