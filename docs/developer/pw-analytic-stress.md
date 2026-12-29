# Plane-wave stress

The strain derivative of the plane-wave energy, term by term, as `PW::calc_stress` assembles
it. Which functionals, fillings, spins and k meshes use it on each backend is in the
[DFT roadmap](../roadmap/dft.md); every other supported case falls back to strain
differences. `pw_stress_fd`, a central difference of full SCF energies, is the independent
check.

| Code (`src/cpu/planewave/internal/`) | Part |
| --- | --- |
| `pw_final_state.cpp` | the final band sweep: orbitals, occupations, density |
| `frozen_operator_virial.cpp` | kinetic, nonlocal, local and Hartree terms |
| `frozen_functional_virial.cpp` | exchange–correlation and the sum |
| `pw_radial_derivatives.cpp` | radial and solid-harmonic derivatives |
| `ewald.cpp` | ionic term |

## 1. Geometry and result convention

Use the reference direct cell H (columns are lattice vectors), fractional ionic
coordinates s_I, fractional k points, and **fixed integer Miller lists** for every
wavefunction sphere and the density sphere. Under F=I+epsilon:

- H'=F H, R'_I=F R_I, G'=F^(-T)G, q'=F^(-T)(G+k).
- Omega'=det(F) Omega; normalized density Fourier coefficients rho_G scale as
  det(F)^(-1) at fixed reduced density; normalized PW orbital coefficients C_G
  are held fixed for the explicit derivative.
- Atomic phases q.R and G.R are invariant. There is no independent atomic-phase
  strain term at fixed fractional coordinates.

Accumulate a full 3x3 **compressive-positive virial** W_ab=-dF_free/d epsilon_ab
in Ha. Publish sigma_ab[eV/Angstrom^3]=W_ab*HartreeInEv/frame.box.volume(), and
kStress=W*HartreeInEv. Voigt ordering remains xx,yy,zz,xy,xz,yz.
An analytic tensor component requires no factor two. The factor two belongs only
to an oracle deforming both epsilon_ab and epsilon_ba together.

This reduced-coordinate choice follows the invariant-basis metric formulation
of Hamann/Wu/Rabe/Vanderbilt, PRB 71,035117 (2005). It is a finite-reference-basis
derivative. Reselecting Miller modes at fixed physical ecut can jump; do not add
an ad hoc cutoff derivative, smooth the cutoff, or fit a Pulay correction.

Primary reference:
https://docs.abinit.org/developers/strain_nonlocal/strainpert.pdf

## 2. Orbital terms

Let w_k sum to one over the full k grid. f_skn is 2 for restricted fixed
occupation, 1 for an occupied collinear fixed spin orbital, or the actual
reference fractional occupation. Wavefunctions obey sum_G |C_sknG|^2=1.
The G spheres are full and complex, so no factor two of a Gamma-compressed sum enters.

### Kinetic

T=1/2 sum_sknG w_k f_skn |C_sknG|^2 q^2,

W^T_ab = sum_sknG w_k f_skn |C_sknG|^2 q_a q_b.

This gives 2T on the trace for an isotropic scale derivative.

Primary reference: https://raw.githubusercontent.com/QEF/q-e/qe-7.5/PW/src/stres_knl.f90

### Nonlocal norm-conserving KB

Write beta_Imi,G=e^(-iq.R_I) b_mi(q), where
b_mi(q)=(4*pi/sqrt(Omega))(-i)^l f_i,l(q)Y_lm(qhat).
For a given orbital c_Imi=sum_G e^(+iq.R_I) b_mi(q)^* C_G, and
E_NL=sum_skn,Im,ij w_k f_skn c_i^* D_ij c_j.

Define eta_i,ab=sum_G q_a e^(+iq.R_I) [partial b_i(q)^*/partial q_b] C_G,
where the partial derivative holds Omega fixed and differentiates **only the
radial/angular part**, not the atomic phase. Then

d c_i/d epsilon_ab = -1/2 delta_ab c_i - eta_i,ab,

W^NL_ab = delta_ab E_NL + 2 sum_skn,Im,ij w_k f_skn Re[c_i^* D_ij eta_j,ab].

Either use the full D block or the existing strain-independent diagonalization
D=U diag(d) U^T. Rotate f'_l with the **same U** used for f_l. Never differentiate
only radial factors, omit the angular derivative, discard D off-diagonals,
redifferentiate LAPACK eigenvectors, or add a q.R phase derivative that should
cancel under affine ionic motion.

For canonical beta_rad=r*p(r):

f_l(q) = integral r beta_rad(r) j_l(qr) dr,
f'_l(q) = integral r^2 beta_rad(r) j'_l(qr) dr.

Differentiate the existing Simpson sum on each exact radial prefix. Use stable
small-x Bessel series and Cartesian **solid harmonic products** to avoid
singular Y_lm gradients at q=0:

f_l(q)Y_lm(qhat) = [f_l(q)/q^l] H_lm(q).

j_l(x)=x^l/(2l+1)!! * [1-x^2/(2(2l+3))+...]. The q_a times derivative term
vanishes at q=0; the l=1 Cartesian derivative itself has a finite nonzero limit.
An isotropic-only test cannot catch a missing angular derivative: require all
shears and a rigid-rotation test with nonlocal p/d channels.

Primary reference: https://raw.githubusercontent.com/QEF/q-e/qe-7.5/PW/src/stres_us.f90

## 3. Density-dependent terms

Use full density-sphere sums. rho_G has density units Bohr^-3 and
rho_0=N_e/Omega. S_I(G)=sum_I exp(-i G.R_I) is invariant under the strain.

### Local potential

Let v(g)=U(g)/Omega be the single-atom form factor returned by
nc_vloc_to_gspace and V_loc,G=S_I(G)v(g).
E_loc=Omega sum_G Re[rho_G^* V_loc,G]. Then

W^loc_ab = delta_ab E_loc
          + Omega sum_G Re[rho_G^* S_I(G)] v'(g) G_a G_b/g.

For the current erf(r)-screened radial convention and g>0,

U(g)=4*pi [ integral A(r)j0(gr)dr - Z exp(-g^2/4)/g^2 ],
A(r)=r[r V(r)+Z erf(r)],

U'(g)=4*pi [ -integral r A(r)j1(gr)dr
             + Z exp(-g^2/4)(1/(2g)+2/g^3) ].

At G=0 use the existing finite alpha-Z value
U(0)=4*pi integral r[r V(r)+Z]dr; its radial-derivative contraction is zero,
but its volume-normalization term delta_ab E_loc,G0 is essential. The same radial
samples serve built-in GTH, UPF and external norm-conserving potentials.

Primary reference: https://raw.githubusercontent.com/QEF/q-e/qe-7.5/PW/src/stres_loc.f90

### Hartree

E_H,G=2*pi*Omega*|rho_G|^2/G^2 for G!=0,

W^H_ab=sum_G!=0 E_H,G [delta_ab-2 G_a G_b/G^2].

The G=0 term is absent in both energy and derivative. The density is already
MPI-complete: a replicated Hartree sum must not be multiplied by rank count.

Primary reference: https://raw.githubusercontent.com/QEF/q-e/qe-7.5/PW/src/stres_har.f90

### XC on the padded grid

Let e(rho_alpha,rho_beta,sigma_aa,sigma_ab,sigma_bb) be energy **per volume**.
At each XC quadrature point let raw density n_s, raw spectral gradient
g_s, local partial u_s=d e/d n_s (including the current clip chain rule), and
flux p_s=d e/d g_s be precisely those used by `evaluate_point`.
For example p_alpha=2 e_sigma_aa g_alpha + e_sigma_ab g_beta.

With dV=Omega/N_pad,

W^xc_ab=dV sum_points {
  delta_ab [sum_s n_s u_s + sum_s g_s.p_s - e]
  + sum_s g_s,a p_s,b
}.

Equivalently its diagonal pressure part is integral(sum_s n_s v_xc,s)-E_xc,
with the separate gradient tensor added. Prefer direct point energy/partial/
flux reduction so it differentiates the exact quadrature without introducing
a second divergence/projection or a factor-of-two ambiguity in sigma_ab.

RKS can be evaluated using n_alpha=n_beta=n/2 and g_alpha=g_beta=g/2; do not
apply another spin degeneracy. UKS uses both actual channel densities and
negative cross-spin sigma without alteration. Current clipping applies to n_s,
not the spectral gradient; a clipped channel retains its defined GGA flux.
Retain that chain rule. At hard density/near-vacuum branch crossings the
functional is not differentiable; do not smooth only the potential.

For a fixed discrete grid in fractional coordinates, its strain derivative is
exactly the formula above; no extra grid-point interpolation derivative exists.
The energy sum over the points is compensated (`xc_builder.cpp`), since a strain
difference divides its rounding error by the step.

Primary references:
https://raw.githubusercontent.com/QEF/q-e/qe-7.5/PW/src/stress.f90
https://raw.githubusercontent.com/QEF/q-e/qe-7.5/PW/src/stres_gradcorr.f90

## 4. Ewald

At reference splitting parameter alpha, ionic charges Z_I, Q=sum_I Z_I,
S_Z(G)=sum_I Z_I exp(-iG.R_I):

W^real_ab = (1/2) sum_IJL' Z_I Z_J R_a R_b
 [ erfc(alpha R)/R^3 + (2 alpha/sqrt(pi))exp(-alpha^2 R^2)/R^2 ],

E^rec_G=(2*pi/Omega)exp(-G^2/(4alpha^2))|S_Z(G)|^2/G^2,

W^rec_ab = sum_G!=0 E^rec_G
 [delta_ab-(2/G^2+1/(2alpha^2))G_a G_b],

W^self_ab=0 at fixed alpha,
E_bg=-pi Q^2/(2 alpha^2 Omega), W^bg_ab=delta_ab E_bg.

The sums run over the real-space images and reciprocal vectors of the Ewald energy itself,
not over the electronic G sphere. **Q here is the ionic sum**, not the net charge
of ions plus electrons. It is nonzero even in a neutral valence calculation,
so discarding the existing background term gives wrong pressure.

The exact complete Ewald sum is independent of alpha. The code chooses alpha
from cell lengths and truncates at a 1e-14-Ha tail; the tensor above holds alpha fixed at
the reference.

Primary reference: https://raw.githubusercontent.com/QEF/q-e/qe-7.5/PW/src/stres_ewa.f90

## 5. Occupations, entropy and the final bands

At fixed electron count and fixed physical smearing width Delta [Ha],
F=E_KS-Delta*S. On the stationary filling branch,

dF_occ=sum_skn w_k [epsilon_skn-Delta*dS/df_skn] df_skn
      =mu sum_skn w_k df_skn=mu dN=0.

Therefore use reference f_skn in the explicit kinetic/nonlocal contractions.
There is **no extra standalone isotropic TS/Omega stress term** and no need to
finite-difference mu or entropy. Fermi–Dirac, Gaussian and Methfessel–Paxton each need their
own entropy and occupations. Methfessel–Paxton occupations may be negative: never clamp them
or skip such bands. The width does not scale with the cell. With smearing, UKS uses one mu
for both spin spectra; the multiplicity is then an initial split, not a constraint.

The Gaussian case, with the width tau in Ha, x=(epsilon-mu)/tau and spin degeneracy g:

\[
f(x)=\frac{g}{2}\operatorname{erfc}(x),\qquad
s(x)=\frac{g}{2\sqrt{\pi}}e^{-x^2}.
\]

Then s'(x)=x f'(x), and the occupation variation of E-tau*sum(w*s) is
sum(w*(epsilon-tau*x)*df)=mu*dN_e, which is zero at a fixed electron number.

The SCF mixes the density after it measures the energy, and its workspace holds only the
last k point and spin. So the stress comes from one more band sweep at the reference density
(`FinalBandState`): every k point and spin once, then the common mu, then the weights. It is
not a second SCF: the density is not mixed again, and energy, occupations and verdict of the
result stay those of the SCF. All terms must use the density of this one state; orbital terms
of the sweep combined with a local, Hartree or XC term of another density are no derivative
of any functional. At a finite SCF residual the tensor is an approximation, and
`last_result().converged` stays false for an SCF that did not converge.

On MPI the orbital terms are summed once over the k points and spins of the ranks; the
density, XC and Ewald terms are replicated and must not be multiplied by the rank count.

## 6. What a test must show

- Each term agrees with the central strain difference of its own energy at frozen
  coefficients, occupations and reduced density, with the Miller lists and the FFT shape fixed.
- All shears and a rigid rotation, with nonlocal p and d channels: a hydrostatic strain does
  not see a missing angular derivative.
- The total agrees with the difference of full SCF energies on a cell whose Miller lists do
  not change under the strain.
- Ewald: the result does not depend on alpha, on a skew cell with a nonzero ionic charge.
- XC: clipped spin densities and a negative sigma_ab, on the padded grid.
