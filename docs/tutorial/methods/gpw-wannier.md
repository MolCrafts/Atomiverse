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

The case runs bulk diamond Si in two sections: `periodic-wannier-gpw`
(closed-shell RKS, below) and `periodic-wannier-gpw-uks` (collinear UKS,
\(N_\uparrow = N_\downarrow = 8\), per-spin MLWFs; record in the case
`REFERENCE.md`). The gate is the literature geometry: valence MLWFs of a
covalent crystal sit on the bond midpoints (Marzari & Vanderbilt 1997).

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

### Gate

The regression asserts SCF convergence, `n_wann == 8` with 8 centers, every
center within **0.90 Å** of its assigned bond midpoint under minimum image
(observed \(d_{\max} < 10^{-5}\) Å after 15 line searches), and a spread
reduction \(\Omega/\Omega_0 < 0.5\) (observed **≈ 0.25**, with eight equal
spreads of 1.552 Å²). SCF
energy ≈ −15.77 Ha. Wall ≤ 60 s, no external process.

Unit tests cover the bond-midpoint generator, the neighbor weights, the
spread and its gradient, and the rejected inputs (a mesh with one point on an axis, `tol <= 0`,
metallic smearing). Give `GaussianProjection::centers` for any other crystal: a projected
run without known centers raises an error.

Ratio: **perf_exempt** — CP2K's `&LOCALIZE` prints centers, and the geometric
bond-midpoint criterion rather than a wall is the meaningful twin here.
