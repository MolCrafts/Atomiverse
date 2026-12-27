# Non-SCC DFTB0

Use DFTB0 for neutral, closed-shell molecules containing H, C, N and O.
The method uses the mio-1-1 Slater–Koster tables and one generalized
eigensolve. It omits the self-consistent charge shift.

## Energy, Mulliken charges and forces in Python

Build with `ATV_BUILD_SEMIEMPIRICAL`, `ATV_BUILD_EVALUATE` and
`ATV_BUILD_PYTHON` enabled. This example evaluates off-equilibrium water.

```python
import atomiverse as av
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("x", np.array([0.0, 1.05, -0.26]))
atoms.insert("y", np.array([0.0, 0.0, 1.0]))
atoms.insert("z", np.zeros(3))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(30.0)

method = av.DFTB0(device="cpu")
forces = method.forces(frame)
print(method.last_energy(), method.last_charges(), forces)
```

The default `av.DFTB0()` selects the CPU. The keyword-only `device` selects
a native binding. An unknown device or a binding absent from the build
raises `ValueError`. The returned forces and `last_charges()` are independent
copies that you can keep across calls.

For CUDA, replace the constructor above with `method = av.DFTB0(device="cuda")`.
Both backends require neutral, closed-shell molecules containing only H, C,
N and O. CUDA uses 32-bit matrix indices, so it accepts at most 46,340 atoms
and at most 46,340 atomic orbitals in total. Available GPU memory can impose
a lower limit because storage for the dense FP64 solve grows quadratically
with the orbital count. Above 32 orbitals, the GPU must also support
cooperative launch.

When attaching the CUDA method, use
`av.Evaluate(device="cuda", units="metal").set_evaluator(method).run(frame)`
with a metal-unit Frame. Standalone calls convert Frame units automatically.

With the electronic units above, `forces(frame)` replaces the energy in eV, charges in e and
force columns in eV/Å. The returned array has shape `(N, 3)` in input order.
Positive charge means electron deficiency. Read both accessors immediately
after the call to avoid a second solve. For energy and charges alone,
`run(frame)` leaves existing forces untouched. As an evaluator in
`Evaluate`, DFTB0 adds its energy and requested forces to the other
contributions and replaces charges.

## Oracle

The [reference record](https://github.com/MolCrafts/Atomiverse/blob/dev/regressions/semiempirical/dftb0/REFERENCE.md)
includes DFTB+ 24.1 transcripts and 26.1 pins for two H₂ distances, water
and CO. The 26.1 comparison also covers 16 urea molecules in an 80 Å box.
The GEN coordinates use a slightly different Bohr conversion. Follow the
record when reproducing the printed values.

## dftb0-analytic-forces — Non-SCC DFTB0 analytic forces — H₂, H₂O, CO (mio-1-1) {#dftb0-analytic-forces}

### Summary

Forces are the closed-form nuclear gradient of the DFTB0 energy at the
non-SCC density — Hellmann–Feynman on \(\partial H^0\), Pulay energy-weighted
density on \(\partial S\), and the pair-repulsive derivative — written onto
`frame.span(kAtom_f*)` in eV/Å. This is **not** a \(6N\) finite difference.

### Method

**Non-SCC energy** (Elstner et al., *Phys. Rev. B* **58**, 7260 (1998), the
zeroth-order band + repulsive piece, before the second-order charge
fluctuation):

\[
E = \sum_i 2\varepsilon_i + E_{\mathrm{rep}}.
\]

Parameter path: static SK tables → \(H^0\), \(S\) → generalized eigenproblem
→ occupied density and energy-weighted density → band + repulsive. In ATV
this is `ParameterSet → SK → H/S → eigen → P → repulsive → E/F` with **no**
SCC(Hubbard, \(\gamma\)) stage. Tables are transcribed DFTB.org mio-1-1 for
every ordered H/C/N/O pair (not an exponential sketch). Unsupported \(Z\)
throws.

**Ionic forces (closed form)** at that density. The Hamiltonian is pure
\(H^0\), so

\[
\frac{\partial E}{\partial R}
  = \operatorname{Tr}\!\bigl(P\,\partial H^0\bigr)
  - \operatorname{Tr}\!\bigl(W\,\partial S\bigr)
  + \partial E_{\mathrm{rep}},
\qquad
\mathbf{F} = -\nabla E,
\]

with closed-shell occupation already inside
\(P = 2CC^{\mathsf T}\) and
\(W = 2C\,\mathrm{diag}(\varepsilon)\,C^{\mathsf T}\). Pairwise, only the
A→B SK block is built; the B→A block is its transpose at \(-R\), and the
two electronic contributions are equal (factor 2). The repulsive term is
the radial derivative of the mio-1-1 pair spline times the bond direction.
Net \(\sum_A\mathbf{F}_A = 0\) by antisymmetry of each pair. Force-module
boundary: Hourahine et al., *J. Chem. Phys.* **152**, 124101 (2020).

The SK **radial** derivative that feeds \(\partial H^0\) and \(\partial S\)
is a finite difference of the hopping interpolant (\(h = 10^{-5}\) Å), not a
closed radial form.

**Twin settings:**

| Knob | Value |
| ---- | ----- |
| Method | Non-SCC DFTB0, closed shell, integer occupation from valence count |
| SK | transcribed mio-1-1, all ordered H/C/N/O pairs |
| DFTB+ | 24.1 and 26.1, `SCC = No`, `PrintForces = Yes`, mio-1-1 |
| Cell | Cubic **30 Å** isolation for the four oracle geometries |
| Units | \(E\) [eV], \(\mathbf{R}\) [Å], \(\mathbf{F}\) [eV/Å] |
| Ha → eV | \(27.211386245988\) (`kHartreeInEv`) |
| Ha/Bohr → eV/Å | \(51.42206747467393\) (`kHartreePerBohrInEvPerAngstrom`) |
| Forces | `forces(frame)` or a parent force request → closed-form path |

**Geometries [Å]** (the same coordinates as the offline DFTB+ inputs):

| Case | Atoms \((Z, x, y, z)\) |
| ---- | ---------------------- |
| H₂, \(R = 0.74\) Å | H (0, 0, 0), H (0.74, 0, 0) |
| H₂, \(R = 0.90\) Å | H (0, 0, 0), H (0.90, 0, 0) |
| Off-eq H₂O | O (0, 0, 0), H (1.05, 0, 0), H (−0.26, 1.00, 0) |
| Tilted CO | C (0, 0, 0), O (1.20, 0.15, 0) |

Masses used only as Frame columns (not in the Hamiltonian): H 1.008, C 12.011,
O 15.999. A separate geometry, H atoms at 0.20 Å and 7.60 Å inside an **8 Å**
cube, is an ATV minimum-image identity only. DFTB+ `C` geometry does not
wrap, so that case gates \(F = -\nabla E\) and \(\sum F = 0\), not an
absolute oracle number.

**Key exclusions:**

- Hubbard \(\gamma\), \(\Delta q\), SCC shift on \(S\) — that is DFTB2, a
  different Hamiltonian. Heteronuclear water and CO **must** be pinned with
  `SCC = No`. An SCC transcript is not a DFTB0 number. Homonuclear H₂ is the
  one case where \(\Delta q = 0\) by symmetry; the pins below are still from
  a non-SCC run, not from that reduction.
- Open shell, non-integer occupation, elements outside H/C/N/O — throw.
- Cell stress, k-mesh, lattice images beyond the single minimum image the
  energy already uses.

### Implementation

The snippet is off-equilibrium water; H₂ and CO are the same call with the
coordinates in the table above.

```cpp
cpu::Frame frame(3);
// O (0,0,0), H (1.05,0,0), H (-0.26,1.0,0); kAtom_atomic_number = Z, masses, tags;
// kAtom_f* zeroed.
frame.box = cpu::Box::cubic(30.0);
frame.meta.get(kEnergy) = 0;

cpu::semiempirical::DFTB0 dftb0;

cpu::Evaluate eval;
eval.on(evaluate::Phase::evaluate).add(std::move(dftb0));
eval.build();
eval.run(frame);

// Energy: frame.meta.get(kEnergy) [eV]
// Forces: kAtom_fx / fy / fz [eV/Å]
```

| Path | Role |
| ---- | ---- |
| `dftb0.h` | Public `DFTB0` (`run`, `forces`, `last_energy`, `last_charges`) |
| `dftb_mio_sk_tables.h` | Static mio-1-1 SK for H/C/N/O |
| `src/cpu/semiempirical/dftb0.cpp` | Non-SCC solve + analytic \(F\) |
| `regressions/semiempirical/dftb0/dftb0-analytic-forces.cpp` | This section |

### Validation (DFTB+)

DFTB+ prints total energy in Hartree and forces in Hartree/Bohr
(`Maximal derivative component` / force block, atomic units). The section
multiplies by the two constants above and compares on the public eV / eV/Å
surface. The eV figures below are that product, not a fit to an ATV residual.

**H₂, \(R = 0.74\) Å.** Transcript total energy **−0.6749509324 Ha**
(public pin **−18.3663505186 eV**). The `dftb0-h2` figure
**−18.36635052 eV** must not move (\(\lvert\Delta\rvert \le 10^{-6}\) eV).
\(F_{1x} = -0.001976354621\) Ha/Bohr, \(F_{2x} = +0.001976354621\) Ha/Bohr
(all other components 0).

**H₂, \(R = 0.90\) Å.** Total energy **−0.6630166170 Ha**.
\(F_{1x} = +0.065975227977\) Ha/Bohr, \(F_{2x} = -0.065975227977\) Ha/Bohr.

**Off-equilibrium water.** Total energy **−4.0964033746 Ha**.

| Atom | \(F_x\) [Ha/Bohr] | \(F_y\) [Ha/Bohr] | \(F_z\) |
| ---- | ----------------: | ----------------: | ------: |
| O | 0.039206443065 | 0.036588999897 | 0 |
| H1 | −0.048418613962 | −0.000229747051 | 0 |
| H2 | 0.009212170898 | −0.036359252846 | 0 |

**Tilted CO** (ppσ / ppπ and a transverse component). Total energy
**−5.0270725023 Ha**.

| Atom | \(F_x\) [Ha/Bohr] | \(F_y\) [Ha/Bohr] | \(F_z\) |
| ---- | ----------------: | ----------------: | ------: |
| C | 0.183901804021 | 0.022987724205 | 0 |
| O | −0.183901804021 | −0.022987724205 | 0 |

**Hard-coded gates (public units):**

| Quantity | Atomiverse / pin | DFTB+ 24.1 | Tol | Notes |
| -------- | ---------------: | ---------: | --- | ----- |
| H₂ 0.74 \(E\) [eV] | −18.3663505186 | −0.6749509324 Ha | \(1\times10^{-6}\) eV | also −18.36635052 published |
| H₂ 0.74 \(F_{1x}\) [eV/Å] | −0.1016282407 | −0.001976354621 Ha/Bohr | \(1\times10^{-5}\) eV/Å | \(F_{2x}=-F_{1x}\) |
| H₂ 0.90 \(E\) [eV] | −18.0416012527 | −0.6630166170 Ha | \(1\times10^{-6}\) eV | stretched ss + repulsive |
| H₂ 0.90 \(F_{1x}\) [eV/Å] | +3.3925826247 | +0.065975227977 Ha/Bohr | \(1\times10^{-5}\) eV/Å | bond pulls inward |
| H₂O \(E\) [eV] | −111.4688144456 | −4.0964033746 Ha | \(1\times10^{-6}\) eV | heteronuclear; `SCC=No` required |
| H₂O \(F_{\mathrm{O}}\) [eV/Å] | (2.0160763607, 1.8814820215, 0) | transcript row above | \(1\times10^{-5}\) eV/Å | each component |
| H₂O \(F_{\mathrm{H1}}\) [eV/Å] | (−2.4897852342, −0.0118140684, 0) | transcript row above | \(1\times10^{-5}\) eV/Å | each component |
| H₂O \(F_{\mathrm{H2}}\) [eV/Å] | (0.4737088735, −1.8696679532, 0) | transcript row above | \(1\times10^{-5}\) eV/Å | each component |
| CO \(E\) [eV] | −136.7936115467 | −5.0270725023 Ha | \(1\times10^{-6}\) eV | |
| CO \(F_{\mathrm{C}}\) [eV/Å] | (9.4566109751, 1.1820763052, 0) | transcript row above | \(1\times10^{-5}\) eV/Å | \(F_{\mathrm{O}}=-F_{\mathrm{C}}\) |
| Analytic \(F\) vs central FD of the same \(E\) | identity | — | \(1\times10^{-5}\) eV/Å | \(h = 10^{-4}\) Å; all five geometries |
| \(\lvert\sum_i F_i\rvert\) [eV/Å] | 0 | 0 | \(1\times10^{-8}\) eV/Å | each geometry |
| Wrapped H₂ \(\lvert F_{1x}\rvert\) | \(> 1\) eV/Å | — | hard | min-image only; no DFTB+ twin |

**Tolerance rationale.** The transcript prints energy to \(10^{-10}\) Ha
(\(\approx 3\times10^{-9}\) eV) and forces to \(\sim10^{-12}\) Ha/Bohr
(\(\approx 5\times10^{-11}\) eV/Å). The \(10^{-6}\) eV / \(10^{-5}\) eV/Å
gates sit above that print precision and above the central-difference
floor of the SK interpolant derivative. They are not fitted to an ATV
residual. A factor-of-two or a sign error in the Pulay contraction is
eV/Å, not \(10^{-5}\).

**Observed (Release, 1 thread; not a retune of the gates).**
Max \(\lvert\Delta E\rvert\) vs the Ha transcript was \(8.3\times10^{-7}\) eV
(CO). Max \(\lvert\Delta F\rvert\) stayed under the \(1\times10^{-5}\) eV/Å
gate (H₂ 0.74 Å, \(\sim 2\times10^{-6}\) eV/Å). FD-identity max residual
\(1.0\times10^{-6}\) eV/Å (wrapped H₂). H₂ 0.74 Å energy
−18.3663505230 eV, \(\lvert\Delta\rvert = 3\times10^{-9}\) eV from the
published −18.36635052 eV pin.

### Limitations

- **Closed shell, integer occupation, H/C/N/O only.** Any other \(Z\), or
  an odd valence-electron count, throws. No spin, no \(+U\), no SOC.
- **No SCC.** Do not compare these forces to a DFTB+ `SCC = Yes` run on
  water or CO. H₂ happens to agree because \(\Delta q = 0\); that is not
  a licence to drop `SCC = No`.
- **No cell stress, no k-mesh, no lattice sum** beyond the one minimum
  image the energy already uses. The wrapped-H₂ case is an ATV identity,
  not a DFTB+ pin.
- **SK radial derivative is a finite difference of the interpolant.**
  The nuclear gradient is closed-form given that derivative; the radial
  piece is not analytic.

## References

- M. Elstner et al., *Phys. Rev. B* **58**, 7260 (1998). DOI 10.1103/PhysRevB.58.7260
- B. Hourahine et al., *J. Chem. Phys.* **152**, 124101 (2020). DOI 10.1063/1.5143190
