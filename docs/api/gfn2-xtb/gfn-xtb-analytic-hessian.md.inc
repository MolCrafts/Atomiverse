## gfn-xtb-analytic-hessian — GFN1/GFN2 FD Hessian, near-eq H₂O vs xtb `--hess` {#gfn-xtb-analytic-hessian}

### Summary

Nuclear Hessian of **GFN1-xTB** and **GFN2-xTB** on the near-eq
water, assembled as a **\(6N\) central finite difference of the analytic
gradient** (\(h=10^{-3}\) Å) through `cpu::vib::Hessian` with
`cpu::semiempirical::GFN1` / `GFN2` on
`vib::Phase::force` — the same shape as
[`gfn0-xtb-analytic-hessian`](semiempirical-gfn0-xtb.md#gfn0-xtb-analytic-hessian),
**not** a closed-form \(\partial^2 E/\partial R_i\partial R_j\) kernel. xtb 6.7.1 `--gfn 1 --hess` / `--gfn 2 --hess` prints an
**analytical** Hessian (log: “analytical hessian”). Because the GFN2 gradient
is the exact derivative of its SCC energy, the GFN2 FD Hessian differs from
xtb only by FD step and masses, as for GFN1. After mass-weighting (IUPAC-2013
from \(Z\)) and TR projection the three vibrational wavenumbers are written
on `HessianResult::frequencies` [cm⁻¹]; the Cartesian matrix is
`HessianResult::hessian` [eV/Å²].

### Method

The GFN1 energy (Grimme, Bannwarth, Shushkov, *J. Chem. Theory Comput.*
**13**, 1989 (2017), DOI
[10.1021/acs.jctc.7b00118](https://doi.org/10.1021/acs.jctc.7b00118)) and its
analytic gradient are described on the [GFN1-xTB page](semiempirical-gfn1-xtb.md#gfn1-xtb-forces):

\[
E = \mathrm{Tr}(P H_0)
  + \tfrac12 q\,\gamma\,q
  + \tfrac13 \Gamma q^3
  + E_{\mathrm{rep}}
  + E_{\mathrm{D3}},
\]

Klopman–Ohno SCC (\(g_{\exp}=2\), harmonic-mean hardness), frozen-\(q\)
\(\partial E_\Gamma/\partial R=0\), pair
\(Z^{\mathrm{eff}}_A Z^{\mathrm{eff}}_B\,e^{-\sqrt{\alpha_A\alpha_B}\,r^{1.5}}/r\),
D3(BJ) GFN1 set \(s_6=1\), \(s_8=2.4\), \(a_1=0.63\), \(a_2=5.0\) (xtb
\(s_9=0\)); hydrogen double-ζ (1s + orthogonalized 2s polarization); tables in
`basis_data/gfn1_tables.h`.
The GFN2 energy and gradient are [above](#gfn2-xtb-forces).

Central FD of the analytic forces, then symmetrized. With \(g=-F\) and
\(h=10^{-3}\) Å (`cpu::vib::kHessianStepAngstrom`):

\[
H_{ij}
  \approx
  \frac{g_i(+h\,e_j)-g_i(-h\,e_j)}{2h},
  \qquad
  H\leftarrow\tfrac12(H+H^\top).
\]

For \(N=3\) this is a fixed **\(6N=18\)** force budget plus one finalize
pass (restore \(R_0\), mass-weight, TR-project, diagonalize). The driver
is `cpu::vib::Hessian` (`Driver<vib::Phase>`); stages
`setup → displace → force → accumulate → diagonalize → thermochem →
end_of_step`. Masses for \(\omega\) come from IUPAC-2013 `mass_amu(Z)`
(`kAtom_atomic_number`), **not** `kAtom_mass`.

**Not included.** Closed-form \(\partial^2 E/\partial R_i\partial R_j\)
(CPHF / GFN second-derivative kernel). IR intensities from an APT (the FD
driver does not solve CPHF).

### Settings

| Knob | Value |
| ---- | ----- |
| System | Near-eq H₂O (same xyz as `gfn1-xtb-forces` / `gfn0-xtb-analytic-hessian`; **not** the 1.10 Å stretch of `gfn2-xtb-forces`) |
| GFN1 | `--gfn 1 --chrg 0 --uhf 0 --acc 0.01 --hess` |
| GFN2 | `--gfn 2 --chrg 0 --uhf 0 --acc 0.01 --hess` |
| Hessian | `cpu::vib::Hessian`, \(h=10^{-3}\) Å central FD of closed-form \(G\) |
| Units | \(H\) [eV/Å²]; \(\omega\) [cm⁻¹] |
| Conversion | \(a_0=0.529177210903\) Å (CODATA `units::kBohrInAngstrom`); \(H[\mathrm{eV}/\mathrm{Å}^2]=H[\mathrm{Eh}/a_0^2]\times 27.211386245988/(0.529177210903)^2\) |
| Thermochemistry | \(T=298.15\) K, \(P=1.01325\) bar, multiplicity 1, \(\sigma=1\); empty recorder paths |

xtb reports “incompletely optimized geometry” for both methods; all three
vibrational eigenvalues are real.

```cpp
cpu::semiempirical::GFN1 gfn1;
// Empty recorder paths: do not write frequencies.tsv / mode_*.xyz.
cpu::vib::Hessian hess(298.15, 1.01325, 1, 1, "", "");
hess.on(vib::Phase::force).add(std::move(gfn1));
hess.build();
const cpu::vib::HessianResult res = hess.run(frame);
// res.hessian: [9,9] dense, eV/Å²; res.frequencies: 3 modes, cm⁻¹
// The displacements use a private copy; `frame` does not change.
```

For GFN2, use `cpu::semiempirical::GFN2` in place of `GFN1` and call
`hess.set_neighbor(cpu::NeighborList<>{2.0, 0.3})` before `hess.build()`.
The 2 Å cutoff covers every displaced water geometry in this example.

| Path | Role |
| ---- | ---- |
| `hessian.h` | `cpu::vib::Hessian` FD preset |
| `hessian_result.h` | `HessianResult` (\(H\), \(\omega\), \(n_{\mathrm{imag}}\)) |
| `hessian_workspace.h` | \(h=10^{-3}\) Å (`kHessianStepAngstrom`) |

### Validation (xtb)

Command: `xtb mol.xyz --gfn 1 --chrg 0 --uhf 0 --acc 0.01 --hess`
(`OMP_NUM_THREADS=1`); `--gfn 2` for GFN2.

**xtb projected \(\omega\) [cm⁻¹]** (six translations and rotations projected
out):

| Mode | Assignment | GFN1 xtb 6.7.1 | GFN2 xtb 6.7.1 |
| ---- | ---------- | -------------: | -------------: |
| \(\omega_1\) | bend | **1474.96** | **1565.10** |
| \(\omega_2\) | symmetric stretch | **3657.78** | **3634.95** |
| \(\omega_3\) | antisymmetric stretch | **3761.56** | **3643.62** |

xtb also printed TOTAL ENERGY **−5.768641651774 Eh** (GFN1) /
**−5.070383095219 Eh** (GFN2) and Cartesian \(H_{O_x,O_x}=0.5466593694\)
/ \(0.5210291876\) Eh/\(a_0^2\), which is 53.12087 / 50.63029 eV/Å².

Absolute differences of Atomiverse:

| | GFN1 | GFN2 |
| - | ---- | ---- |
| \(E\) | \(1.2\times10^{-7}\) eV | \(7.3\times10^{-8}\) eV |
| \(\omega_1\) / \(\omega_2\) / \(\omega_3\) | 0.04 / 0.20 / 5.33 cm⁻¹ | 0.05 / 5.41 / 0.83 cm⁻¹ |
| \(H_{O_x,O_x}\) | \(0.108\) eV/Å² | \(0.104\) eV/Å² |

The frequency and Hessian differences come from the FD step and from
IUPAC-2013 against isotope masses.

### Performance

Atomiverse uses 18 force evaluations; xtb 6.7.1 has an analytical Hessian.
Times with one thread:

| Case | xtb process [s] | xtb printed [s] | Atomiverse [s] |
| ---- | --------------: | --------------: | -------------: |
| H₂O GFN1 | 0.03 | 0.020 | \(3.2\times10^{-3}\) |
| H₂O GFN2 | 0.02 | 0.012 | \(1.4\times10^{-3}\) |

### Limitations

- **FD of analytic \(G\), not closed-form \(H\).** Cost is
  \(O(N_{\mathrm{atoms}})\) GFN1/GFN2 force evaluations.
- **Off-eq geometry.** xtb warns “incompletely optimized”; frequencies are
  still all real. Do not cite these \(\omega\) as a GFN1/GFN2 minimum of
  water.
- No IR intensities.
