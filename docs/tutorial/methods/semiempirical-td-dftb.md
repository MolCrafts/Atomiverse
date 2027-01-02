# Linear-response TD-DFTB (Casida)

Use `DFTB2.td_casida` to compute vertical excitations of a closed-shell
molecule or a periodic insulator. Use `DFTB3.td_casida` for singlets and
triplets of an isolated 3ob molecule. Each call converges a fresh
restricted SCC ground state and leaves the input Frame unchanged.
Set `frame.meta["units_style"]` to `"electronic"`
for positions and box lengths in Å or `"electron"` for bohr. If the field is
absent, lengths default to Å. Excitation energies are always in eV.
See the [roadmap](../../roadmap/semiempirical.md)
for backend coverage.

## Water in Python

This example requests the lowest two states of each spin symmetry for an
isolated water molecule. Positions are in Å. Set the spin constants in
Hartree before requesting triplets.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "electronic"
atoms = molpy.Block()
atoms.insert("atomic_number", np.array([8, 1, 1], dtype=np.uint32))
atoms.insert("mass", np.array([15.999, 1.008, 1.008]))
atoms.insert("x", np.array([0.0, 0.96, -0.24]))
atoms.insert("y", np.array([0.0, 0.0, 0.93]))
atoms.insert("z", np.zeros(3))
frame["atoms"] = atoms
frame.box = molpy.Box.cube(20.0)

method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio, boundary=atv.semiempirical.DftbBoundary.cluster)
method.set_convergence(1e-12)
method.set_max_iter(120)
singlet = method.td_casida(frame, 2)
method.set_spin(atv.semiempirical.kDftbSpinConstantsPbeHa)
triplet = method.td_casida(frame, 2, atv.semiempirical.TdDftbChannel.triplet)
print(singlet.energy_ev, triplet.energy_ev)
print(singlet.oscillator_strength)
bare = method.td_casida(frame, 1, n_occ_window=1, n_virt_window=1, coupling_scale=0)
print(bare.ks_gap_ev)
```

Use `atv.semiempirical.DftbBoundary.cluster` for an isolated molecule. With the Cartesian
coordinates fixed, replacing the example box with `molpy.Box.cube(4.0)`
leaves the ground state and excitation spectrum unchanged. The default
`atv.semiempirical.DftbBoundary.lattice` includes periodic images, so changing the box
changes the physical system. Optional D3 dispersion has its own
`periodic` field in `DftbD3`.

Expect singlets near 18.03938 and 19.91333 eV and triplets near 18.03938
and 19.33511 eV. The lowest transition has zero Mulliken transition charge
by reflection symmetry through the molecular plane. It stays at the bare
gap in both channels.

`TdDftbResult` gives energies in ascending order. At Γ the dimensionless oscillator
strengths and transition dipoles (e·Å) vanish for triplets. Reshape the flat
lists in row-major order. The dipoles have three entries per state,
`transition_charge` has `n_atoms` entries per pair, and `casida_ev2` is a
square matrix of order `n_pair`. The zero-based indices `pair_occ` and
`pair_virt` identify each pair.

The defaults use all orbitals and full coupling (λ = 1). Use positive window
sizes to retain the highest occupied and lowest virtual orbitals. The last
call above isolates the HOMO–LUMO pair and switches off coupling (λ = 0).

## Third-order singlets and triplets {#third-order-singlets}

Use the water Frame above with the published 3ob-3-1 Hubbard derivatives.
The cluster must have a neutral, closed-shell, gapped H/C/N/O reference.
The SCC tolerance is a charge tolerance in elementary charges. The query
preserves the Frame and the method's last ground-state results.

```python
third = atv.semiempirical.DFTB3(atv.semiempirical.DftbSkSet.threeob)
third.set_hubbard_derivatives(atv.semiempirical.k3obHubbardDerivsHa)
third.set_convergence(1e-12)
third.set_max_iter(300)
states = third.td_casida(frame, 3)
print(states.energy_ev, states.oscillator_strength)
third.set_spin(atv.semiempirical.kDftbSpinConstantsPbeHa)
triplets = third.td_casida(frame, 3, channel=atv.semiempirical.TdDftbChannel.triplet)
print(triplets.energy_ev, triplets.oscillator_strength)
```

Keep the ground-state multiplicity at one. The default channel is
`TdDftbChannel.singlet`. For triplets, supply spin constants in Hartree
for every element. The atomic kernel uses the outer-shell diagonal
(H s, C/N/O p) of the table. Shell-resolved spin is for open-shell
ground states. Triplet dipoles and oscillator strengths vanish because
an electric dipole cannot change spin.

All occupied–virtual pairs contribute by default. Use `n_occ_window` and
`n_virt_window` to stay within 512 pairs. Truncating the orbital space
changes the coupled energies. The number of requested roots alone does
not truncate that space.

At fixed geometry let \(q\) be electron excess (negative gross charge) and
\(G_{AB}=U'_A\,\partial\gamma_{AB}/\partial U_A\), with
\(G_{AA}=U'_A/2\). The derivative includes hydrogen damping when enabled.
Differentiating the [third-order energy](https://doi.org/10.1021/ct100684s)
twice gives the symmetric charge Hessian

\[
 F_{AB}=\gamma_{AB}+\tfrac23\left[\delta_{AB}(Gq)_A+
 q_A G_{AB}+q_B G_{BA}\right].
\]

Each atom pair contributes both directed terms in one quadratic-cost
pass over the SCC pairs. With orbital gaps \(D\) and
[Niehaus transition charges](https://doi.org/10.1103/PhysRevB.63.085108)
\(Q\), set \(X=\sqrt D Q\). The singlet matrix is
\(\Omega=D^2+4XFX^\mathsf{T}\) because \(A-B=D\) and
\(A+B=D+4QFQ^\mathsf{T}\). Setting all derivatives to zero recovers
\(F=\gamma\) with the selected [damping](semiempirical-dftb3.md).

The triplet matrix uses the same third-order orbitals, gaps and
transition charges. In place of \(F\), use the diagonal matrix of
atomic spin constants \(W_A\) in eV. The cubic energy depends only
on total charge, which stays fixed under opposite changes to the
two spin populations.

## Vertical excitations in a periodic chain

Sample the dimerized carbon chain at three points along its axis. The
default lattice boundary includes images along all three directions.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame(
    {
        "atoms": {
            "atomic_number": np.array([6, 6], dtype=np.uint32),
            "x": np.array([0.0, 1.20]),
            "y": np.zeros(2),
            "z": np.zeros(2),
        }
    }
)
frame.meta["units_style"] = "electronic"
frame.box = molpy.Box.ortho([2.70, 18.0, 18.0])
method = atv.semiempirical.DFTB2(atv.semiempirical.DftbSkSet.mio)
method.set_convergence(1e-12)
method.set_ewald(10.0, 1e-12)
method.set_k_points(atv.semiempirical.MonkhorstPack((3, 1, 1)))
result = method.td_casida(frame, 8)
print(result.energy_ev)
charges = np.asarray(result.bloch_transition_charge).reshape(result.n_pair, result.n_atoms)
omega = np.asarray(result.bloch_casida_ev2).reshape(result.n_pair, result.n_pair)
points = np.asarray(result.pair_k_frac).reshape(result.n_pair, 3)
```

The first seven singlets lie near 7.32925 eV and the eighth near 7.82223 eV.
There are 48 pairs, with four occupied and four virtual orbitals at each
point. The windows select frontier bands independently at each point.
The 512-pair limit counts all points even when time reversal folds the
ground-state grid. The indirect gap must be positive.

For each vertical transition \(p=(k,i,a)\), let \(B=SC\) at that point and
\(D_p=\varepsilon_{ak}-\varepsilon_{ik}\). The complex charges are

\[
 Q_{Ap}=\tfrac12\sum_{\mu\in A}
 (C_{\mu i}^* B_{\mu a}+B_{\mu i}^* C_{\mu a}),\qquad
 X_{Ap}=\sqrt{w_k D_p}\,Q_{Ap}.
\]

All transitions have zero momentum transfer. One Hermitian matrix
\(\Omega=\mathrm{diag}(D_p^2)+4\lambda X^\dagger G X\) couples the whole
mesh through the periodic SCC kernel for singlets or the diagonal spin
constants for triplets. A folded pair contributes conjugate columns with
half its combined weight each. This preserves dark states and multiplicities.
Changing orbital phases preserves the spectrum.

The read-only lists above hold complex charges in e, the response in eV²
and fractional reciprocal coordinates. Each entry of `pair_k_weight` gives
the normalized weight of the corresponding point. The real Γ arrays are
empty on a mesh. So are `transition_dipole` and `oscillator_strength`,
because the molecular length-form position operator does not describe
periodic optical transitions.

## td-dftb-h2 — TD-DFTB singlet / triplet — H₂ (+ H₂O) {#td-dftb-h2}

### Method

Ground state: SCC-DFTB2 (Elstner et al., *Phys. Rev. B* **58**, 7260 (1998)),
restricted closed shell, Γ point, `DftbSkSet::MioSketch` (H onsite / \(U\) and
the H–H SK + repulsive grid are transcribed mio-1-1).

Response: Niehaus, Suhai, Della Sala, Lugli, Elstner, Seifert, Frauenheim,
*Phys. Rev. B* **63**, 085108 (2001). Mulliken transition charges [e]

\[
q^{ia}_A = \tfrac12\sum_{\mu\in A}
\Big(c_{\mu i}\,(Sc_a)_\mu + c_{\mu a}\,(Sc_i)_\mu\Big)
\]

contract the coupling kernel [eV]

\[
K^{S}_{ia,jb} = \sum_{AB} q^{ia}_A\,\gamma_{AB}\,q^{jb}_B
\qquad\text{(singlet)},\qquad
K^{T}_{ia,jb} = \sum_{A} q^{ia}_A\,W_A\,q^{jb}_A
\qquad\text{(triplet)}
\]

— the singlet kernel is the **same** \(\gamma_{AB}\) the second-order SCC
energy uses; the triplet magnetization kernel is on-site,
\(\gamma^{m}_{AB}=\delta_{AB}W_A\), with \(W_A\) [eV] the highest-occupied
atomic-orbital diagonal of the `DFTB2::set_spin` constants [Ha], converted
to eV. Here these are `basis_data::kDftbSpinConstantsPbeHa`,
the published PBE \(W_{\mathrm{ss}}(\mathrm{H})=-0.072\) Ha
\(= -1.959219809711\) eV; the triplet channel throws without
spin constants. The Hermitian Casida eigenproblem [eV²]

\[
\Omega_{ia,jb} = \delta_{ij}\delta_{ab}(\varepsilon_a-\varepsilon_i)^2
+ 4\lambda\sqrt{\varepsilon_a-\varepsilon_i}\;K_{ia,jb}\;
\sqrt{\varepsilon_b-\varepsilon_j},
\qquad \Omega F = \omega^2 F
\]

is solved with LAPACK `DSYEVR`. For up to half the spectrum, the solver
selects the lowest roots by index. For larger requests it solves the full
spectrum and retains only the requested lowest roots.
Only singlets request eigenvectors for oscillator strengths.
The excitation energies are \(\omega_n=\sqrt{\lambda_n}\).
Singlet oscillator strengths are length-form from pair dipoles
\(\boldsymbol{\mu}_{ia}=\sum_A q^{ia}_A\mathbf{R}_A\); triplets are
dipole-dark (\(f = 0\)).

`td_casida` is **stateless**: it runs its own converged SCC at the geometry
in `frame`, so it does not depend on earlier evaluations. Cost is one extra SCC
solve.

### Systems and settings

- **H₂** — at (0,0,0) and (r,0,0) Å, cubic box 20 Å,
  `boundary = DftbBoundary::cluster`; r = 0.74 Å and r = 1.20 Å (stretched). Minimal basis ⇒ one σ_g → σ_u channel, a 1×1 Casida
  matrix.
- **H₂O** — O (0,0,0), H (1.05,0,0), H (−0.26,1.0,0) Å, cubic box 20 Å;
  n_ao = 6, n_occ = 4, n_virt = 2 ⇒ **8** pairs.
- `tol = 1e-12`, `max_iter = 120`, `charge = 0`, `multiplicity = 1`.

### Implementation

```cpp
cpu::semiempirical::DFTB2 dftb{cpu::semiempirical::DftbSkSet::MioSketch,
                               cpu::semiempirical::DftbBoundary::cluster};
dftb.set_convergence(1e-12);
dftb.set_max_iter(120);
dftb.set_spin(cpu::semiempirical::basis_data::kDftbSpinConstantsPbeHa);

cpu::Frame h2(2);                        // H (0,0,0), H (0.74,0,0) [Å]
h2.box = cpu::Box::cubic(20.0);
const auto s = dftb.td_casida(h2, /*n_states=*/1);
const auto t = dftb.td_casida(h2, 1,
                              cpu::semiempirical::TdDftbChannel::triplet);

s.energy_ev[0];                          // lowest singlet omega [eV]
t.energy_ev[0];                          // lowest triplet omega [eV]
s.ks_gap_ev[0];                          // eps_a - eps_i [eV]
s.oscillator_strength[0];                // f_S1 (t.oscillator_strength[0] == 0)
s.transition_charge[0];                  // q^{ia}_{H1} [e]
```

Optional arguments narrow the active window and scale the kernel:

```cpp
// HOMO -> LUMO only, coupling switched off (non-interacting limit).
const auto bare = dftb.td_casida(h2, 1,
                                 cpu::semiempirical::TdDftbChannel::singlet,
                                 /*n_occ_window=*/1, /*n_virt_window=*/1,
                                 /*coupling_scale=*/0.0);
// bare.energy_ev[0] == bare.ks_gap_ev[0] to solver precision.
```

### Validation

The [oracle record](https://github.com/MolCrafts/Atomiverse/blob/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/semiempirical/td-dftb/REFERENCE.md)
compares the two lowest roots of each spin in rectangular H₄ and asymmetric
H₂O with DFTB+ 26.1. The absolute limits are 0.0001 eV per root and 0.000001
per oscillator strength. For H₂ the single occupied–virtual pair gives
an analytic check of the coupling. Stretching the bond lowers the singlet
excitation. These comparisons test the minimal basis model. It cannot
describe Rydberg states accurately.

For water and formaldehyde, the three lowest 3ob triplets agree with
DFTB+ 26.1 within 0.0001 eV. That release rejects `ThirdOrderFull` and
`Casida` together. At the converged 3ob charges, subtract the second-order
Hamiltonian from the third-order one. Apply the diagonal differences as
fixed atomic potentials in the second-order Casida calculation. This
restores the third-order orbitals without changing the spin kernel.
The orbital energies agree within 2e-14 Ha and the gross charges within
2e-13 e. The same procedure would miss the cubic charge curvature for
singlets.

### Limitations

- Both methods require a closed shell at zero electronic temperature.
  DFTB2 uses `MioSketch`. Mesh response requires an insulating lattice
  without a Hubbard correction. DFTB3 requires a neutral 3ob molecule.
- Each requested Casida eigenvalue \(\omega^2\) must be strictly positive.
  A zero mode or an imaginary excitation raises `RuntimeError` in both
  methods, including DFTB2 at Γ. At zero energy the singlet transition
  dipole normalization would divide by zero.
- Dense solver, ≤ 512 occupied→virtual pairs; no Davidson.
- No excited-state gradients or non-adiabatic couplings.
- No long-range correction, no on-site correction — charge-transfer states are
  the known failure mode of plain TD-DFTB.

## References

- T. A. Niehaus, S. Suhai, F. Della Sala, P. Lugli, M. Elstner, G. Seifert,
  Th. Frauenheim, "Tight-binding approach to time-dependent density-functional
  response theory", *Phys. Rev. B* **63**, 085108 (2001),
  DOI [10.1103/PhysRevB.63.085108](https://doi.org/10.1103/PhysRevB.63.085108).
- M. Elstner, D. Porezag, G. Jungnickel, J. Elsner, M. Haugk, Th. Frauenheim,
  S. Suhai, G. Seifert, *Phys. Rev. B* **58**, 7260 (1998),
  DOI [10.1103/PhysRevB.58.7260](https://doi.org/10.1103/PhysRevB.58.7260).
- M. E. Casida, in *Recent Advances in Density Functional Methods*, Part I
  (World Scientific, 1995).
- R. Rüger, E. van Lenthe, T. Heine, L. Visscher, *J. Chem. Phys.* **144**,
  184103 (2016), DOI [10.1063/1.4948647](https://doi.org/10.1063/1.4948647).
- A. Humeniuk, R. Mitrić, arXiv:1503.01714.
- DFTB+ Recipes, linear response of diatomics:
  <https://dftbplus-recipes.readthedocs.io/en/latest/linresp/diatomic.html>
