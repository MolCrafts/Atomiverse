# Molecular natural populations

External reference, PySCF 2.15.1, FP64. From the repository root run

```sh
python tools/pyscf_oracle/pin_npa.py --input tools/pyscf_oracle/inputs/npa.json --conv-tol 1e-12 --conv-tol-grad 1e-8 --restore --jsonl
```

Require converged MINAO starts (Hcore for spherical def2-SVP) on the same occupation branch, energy change
below 1e-12 Ha and orbital gradient (Atomiverse DIIS error) below 1e-8.
Compare every alpha, beta, total, charge and spin component within 1e-6 e
as in the parent population case. Require electron, charge and spin sums
and permutation invariance within 1e-10 e. FP64 CUDA comparisons
require 1e-9 relative to CPU (1e-12 e absolute for analytic zeros).
CUDA SCF also requires the density change below the energy tolerance
and the commutator norm below its square root. Restricted CUDA NPA
additionally caps the orbital gradient at 1e-8.

## Public calculation

With an HF-enabled Python installation, save the oracle output above
as `pins.jsonl`. Run from the repository root. The last argument to the
checker is optional for CPU-only checks. Use a double-precision CUDA build
for the paired check.

```sh
case_dir=regressions/scf/properties/npa
python "$case_dir/client.py" cpu > cpu.jsonl
python "$case_dir/client.py" cuda > cuda.jsonl
python "$case_dir/check.py" pins.jsonl cpu.jsonl cuda.jsonl
```

The Python client reconstructs both spin populations from the total and
spin difference. The checker reads the JSON records among the SCF logs,
requires finite energies and compares each CUDA energy with the CPU
energy to 1e-9 relative tolerance with no absolute allowance.

For a standalone comparison configure with HF enabled and
`-DCMAKE_PROJECT_Atomiverse_INCLUDE="$PWD/regressions/scf/properties/npa/client.cmake"`.
Build `verify_npa` and, with CUDA enabled, `verify_npa_cuda`. Run both
from the repository root. The CPU client tightens the gradient threshold
to 1e-11 for backend comparison. CUDA uses the same energy tolerance.
For uniform s/p shells the restricted NPA reference starts from the
device MINAO projection used by UHF. With cross overlap B, solve SX = B
and seed the total density X diag(f) Xᵀ using neutral atomic occupations f.
This costs O(n³) once and avoids repeated Fock builds from a poor core
guess. Hermite shells and elements without MINAO data retain the core start.
During setup the uniform s/p path groups unordered AO pairs by Cartesian
component and the pattern of primitive pairs with Gaussian decay exponent
d = αβ|A − B|²/(α + β) ≤ 180. The sum of 1 − d/180 for those pairs
breaks ties to group similar combined decay within warps. Forming these
sort keys costs O(n² p²) for p primitives per shell. Key rounding affects
the schedule and hence the order of floating-point summation. The sorted triangular indices
select the unique owner of each symmetry orbit. Adjacent lanes share
ket products within a row and reuse bra products across rows in a tile.
Each quartet still fills all eight images with the same O(n⁴) work.

For exponents in [10⁻⁴, 10⁴], absolute coordinates ≤ 10⁴ bohr and
absolute contraction coefficients ≤ 10⁴, skip primitive quartets with
d_AB + d_CD > 180. To bound the omitted integral, express 1/r as a
positive mixture of Gaussians. At each mixture point the coupled Gaussian
means are convex combinations of the four centers and the coupling only
reduces the uncoupled variances (≤ 2500 bohr²). Each of at most four
Cartesian factors has fourth-moment norm ≤ 20000 + 3^(1/4) × 50.
Hölder's inequality bounds their product expectation by 21000⁴.
The unattenuated ssss prefactor is below 10¹² and the coefficient product
at most 10¹⁶. Thus the omitted magnitude per primitive is below
10²⁸ × 21000⁴ × exp(−180) < 10⁻³² Ha. Outside these bounds the original
underflow check remains in force.

A tighter bound uses the same O(n² p²) pair pass. For each primitive
pair set g = α + β, R = |A − B| and L = l_A + l_B. At distance r from
the Gaussian product center, the Cartesian factor is bounded by (R+r)^L.
For k = 0, 1, 2 the maximum of r^k exp(−gr²/2) is at most g^(−k/2).
Expand the polynomial and retain the other half of the Gaussian. This
bounds the product by (R + g^(−1/2))^L times a Gaussian of exponent g/2,
with the original attenuation. For two such Gaussians of original
exponents g and h, F₀ ≤ 1 and g+h ≥ 2√(gh) bound the Coulomb prefactor
by 8π^(5/2)/(gh)^(5/4). Thus the per-pair maximum M over 1 and all
16|c_A c_B|(R + g^(−1/2))^L / g^(5/4) gives a separable upper bound
because 16² > 8π^(5/2). Within the same bounded domain, decay above
75 + log M_AB + log M_CD implies magnitude below exp(−75) < 10⁻³² Ha.
The kernel takes the minimum of these cutoffs and the independent
shell bound derived in `regressions/scf/mp2/REFERENCE.md`. Each bound
applies only within its own finite domain.

Before forming
the restricted density, one Newton polar update U ← U(3I − UᵀU)/2 in the
orthonormal basis squares small normalization errors in O(n³) work. This
limits core energy drift at tight convergence thresholds.

The client rows give case, zero-based atom, energy in Ha, alpha, beta, total,
charge and spin in electrons. Match by case and atom to the output below.
The last geometry cycles the asymmetric water rows to (2, 0, 1).
The input uses Angstrom coordinates from `tools/pyscf_oracle/pin_scf.py`
for the water and OH presets. The two asymmetric decks specify them inline.
STO-3G and 6-31G* use Cartesian functions. The doublets have five alpha
and four beta electrons.

## Algorithm

Follow PySCF 2.15.1 `lo/nao.py` (`_prenao_sub`, `_core_val_ryd_list`,
`_nao_sub`) and `lo/orth.py` (`weight_orth`, `lowdin`). For each spin form
X = S F diag(√f) with occupied MO columns F. The radial eigenproblem
uses only same-atom, same-angular-momentum entries of Σ X Xᵀ = SDS and S.
Average over 2l+1 components, using the contraction with T Tᵀ for the
Cartesian transform T. Solve P̄V = S̄Vε and replicate the descending
radial eigenvectors across components. Core and minimal counts come
from the all-electron shell tables in PySCF `data/elements.py`.

For each space in core, valence, Rydberg order, project its columns B
away from the earlier orthonormal columns Q. Compute
A = BW − Q(QᵀS(BW)), then C = A(AᵀSA)^(−1/2). W contains the radial
occupations for valence and is identity otherwise. Reject eigenvalues
at or below 1e-15 and occupations tied within 1e-12 across a partition.
Accumulate squared rows of CᵀX by atom for each spin. PySCF's spherical
restoration rotates only within each atom, preserving both squared norms.
The total and spin are the sum and difference, and charge is Z minus
the total. The dense orthogonalization costs O(n³) time and O(n²) space
for n AOs. Occupied contractions cost O(n² nocc) per spin.

The pin calls `lo.nao.nao(restore=True)` and passes the NAO projectors to
`lo.pipek.atomic_pops`. It checks the results against `scf.uhf.make_rdm1`,
`mulliken_pop` and `mulliken_spin_pop` in the orthonormal NAO basis.

The device calculation uses the same three spaces. It forms SDS from the
occupied products with cuBLAS. Groups of equal radial order share two
batched Jacobi solves. If S̄ = U diag(s) Uᵀ, set R = U diag(s⁻¹ᐟ²).
Diagonalize RᵀP̄R = V diag(ε) Vᵀ. Then RV solves the generalized problem
because RᵀS̄R = I. Scatter RV in descending ε order with the valence
weights. Each Gram inverse square root uses the resident SCF eigensolver
and scales its eigenvectors in parallel over matrix elements. Above order
32 a cooperative grid distributes disjoint pairs in each cyclic Jacobi
round for both the SCF and Gram solves. The SCF solve sorts the diagonal
with CUB and distributes the column permutation across the grid. All blocks use the same rotations for A ← JᵀAJ and U ← UJ and
reduce the off-diagonal norm on device. Eigenpair order cancels in
U diag(λ⁻¹ᐟ²) Uᵀ, so the Gram solve omits sorting. For the
final check, threads square the entries of CᵀSC − I in place and CUB
sums the entire matrix using the radial solver workspace. The square
root of this sum must be below 1e-9. Each block sums squared projections
for one atom, one spin and up to 32 occupied columns. When several
tiles contribute, FP64 atomic additions combine their partial sums.
RHF has identical occupied orbitals for both spins. Reducing one trace
per atom and using it for both channels gives exactly zero spin even
when the tiles finish in different orders. UHF reduces both channels.
Only the independent traces and a status word return to the host. The extra radial work is O(Σ r³) for group sizes r. Matrix products
and storage retain the dense costs above.

## External output

```jsonl
{"pyscf": "2.15.1", "case": "water", "method": "RHF", "guess": "minao", "tol": 1e-12, "grad": 1e-08, "restored": true, "converged": true, "energy_Ha": -74.96302313846287, "atoms": ["O", "H", "H"], "alpha": [4.199750987767878, 0.4001245061160628, 0.4001245061160619], "beta": [4.199750987767878, 0.4001245061160628, 0.4001245061160619], "population": [8.399501975535756, 0.8002490122321256, 0.8002490122321237], "charge": [-0.39950197553575606, 0.19975098776787426, 0.19975098776787636], "spin": [0.0, 0.0, 0.0], "residual": [5.329070518200751e-15, -5.440092820663267e-15, 0.0], "orth": 2.3915528379121264e-15}
{"pyscf": "2.15.1", "case": "polarized", "method": "RHF", "guess": "minao", "tol": 1e-12, "grad": 1e-08, "restored": true, "converged": true, "energy_Ha": -76.0105049882573, "atoms": ["O", "H", "H"], "alpha": [4.480371355478864, 0.2598143222605682, 0.2598143222605682], "beta": [4.480371355478864, 0.2598143222605682, 0.2598143222605682], "population": [8.960742710957728, 0.5196286445211364, 0.5196286445211364], "charge": [-0.960742710957728, 0.48037135547886356, 0.48037135547886345], "spin": [0.0, 0.0, 0.0], "residual": [0.0, -9.992007221626409e-16, 0.0], "orth": 1.040804797351425e-14}
{"pyscf": "2.15.1", "case": "spherical", "method": "RHF", "guess": "1e", "tol": 1e-12, "grad": 1e-08, "restored": true, "converged": true, "energy_Ha": -75.96098398708003, "atoms": ["O", "H", "H"], "alpha": [4.457764898342031, 0.2711175508289866, 0.27111755082898503], "beta": [4.457764898342031, 0.2711175508289866, 0.27111755082898503], "population": [8.915529796684062, 0.5422351016579732, 0.5422351016579701], "charge": [-0.9155297966840621, 0.4577648983420268, 0.45776489834203005], "spin": [0.0, 0.0, 0.0], "residual": [5.329070518200751e-15, -5.218048215738236e-15, 0.0], "orth": 2.1928446965319365e-14}
{"pyscf": "2.15.1", "case": "oh", "method": "UHF", "guess": "minao", "tol": 1e-12, "grad": 1e-08, "restored": true, "converged": true, "energy_Ha": -74.3626332768421, "atoms": ["O", "H"], "alpha": [4.603991879480024, 0.39600812051997214], "beta": [3.5491377645993056, 0.45086223540069137], "population": [8.153129644079328, 0.8468703559206635], "charge": [-0.1531296440793284, 0.1531296440793365], "spin": [1.0548541148807187, -0.05485411488071923], "residual": [-8.881784197001252e-15, 8.104628079763643e-15, -5.551115123125783e-16], "orth": 1.9988674167121147e-15}
{"pyscf": "2.15.1", "case": "cation", "method": "UHF", "guess": "minao", "tol": 1e-12, "grad": 1e-08, "restored": true, "converged": true, "energy_Ha": -74.65589871362084, "atoms": ["O", "H", "H"], "alpha": [4.475259159536036, 0.2623704202319813, 0.2623704202319805], "beta": [3.3865506181017246, 0.30672469094913624, 0.30672469094913646], "population": [7.861809777637761, 0.5690951111811176, 0.5690951111811169], "charge": [0.13819022236223866, 0.43090488881888245, 0.4309048888188831], "spin": [1.0887085414343112, -0.04435427071715492, -0.044354270717156086], "residual": [-3.552713678800501e-15, 4.218847493575595e-15, 2.220446049250313e-16], "orth": 4.246524479080427e-15}
{"pyscf": "2.15.1", "case": "asymmetric", "method": "RHF", "guess": "minao", "tol": 1e-12, "grad": 1e-08, "restored": true, "converged": true, "energy_Ha": -76.0078188581466, "atoms": ["O", "H", "H"], "alpha": [4.487690463952999, 0.25706630577355505, 0.2552432302734504], "beta": [4.487690463952999, 0.25706630577355505, 0.2552432302734504], "population": [8.975380927905999, 0.5141326115471101, 0.5104864605469008], "charge": [-0.9753809279060004, 0.4858673884528898, 0.48951353945309917], "spin": [0.0, 0.0, 0.0], "residual": [8.881784197001252e-15, -1.1435297153639112e-14, 0.0], "orth": 2.4160118725288917e-14}
{"pyscf": "2.15.1", "case": "permuted", "method": "RHF", "guess": "minao", "tol": 1e-12, "grad": 1e-08, "restored": true, "converged": true, "energy_Ha": -76.00781885814669, "atoms": ["H", "O", "H"], "alpha": [0.25524323027387774, 4.48769046395225, 0.257066305773871], "beta": [0.25524323027387774, 4.48769046395225, 0.257066305773871], "population": [0.5104864605477555, 8.9753809279045, 0.514132611547742], "charge": [0.4895135394522445, -0.9753809279045029, 0.48586738845225796], "spin": [0.0, 0.0, 0.0], "residual": [-3.552713678800501e-15, -4.440892098500626e-16, 0.0], "orth": 1.8962706345835104e-14}
```
