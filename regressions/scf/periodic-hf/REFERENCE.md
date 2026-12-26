# scf/periodic-hf

Archived cases with independent oracle records. The standalone `kuhf.cpp` client links against `atomiverse` without the former registry.


## `periodic-rhf-gamma`

H₂ / STO-3G Cartesian **Γ-point periodic RHF** in a 20 Å cubic cell.

### Geometry

| Atom | x / Å | y / Å | z / Å |
| ---- | ----- | ----- | ----- |
| H    | 0     | 0     | 0     |
| H    | 0     | 0     | 0.74  |

`Frame.box = cubic(20.0)` Å. Same H₂ preset as `tools/pyscf_oracle/pin_scf.py`.

### Electrostatics (binding convention)

**Truncated lattice sum, no Ewald.** Image half-count per axis is
`m_d = floor(rcut / L_d)` with `rcut = 2 √(−ln(10⁻⁸) / α_min)` from the
most diffuse primitive. J, K, S, T, V and `E_nn` share that window.

On this 20 Å cell, STO-3G H has `rcut ≈ 11 Å < 20 Å`, so **m = 0**:
only T = 0. The energy is the molecular RHF energy.

### Oracle

- **Code:** PySCF 2.14.0 `pbc.gto` + `pbc.scf.RHF` (offline; never in ctest)
- **Date:** 2026-08-17
- **Command:**

```bash
python3 - <<'PY'
from pyscf import gto, scf as molscf
from pyscf.pbc import gto as pgto, scf as pscf
import numpy as np
mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g',
            unit='Angstrom', cart=True, verbose=0)
print('mol', molscf.RHF(mol).kernel())
cell = pgto.M(atom='H 0 0 0; H 0 0 0.74', a=20.0*np.eye(3),
              basis='sto-3g', unit='Angstrom', cart=True, verbose=0)
print('pbc', pscf.RHF(cell).kernel())
PY
```

- **Printed molecular RHF:** `-1.116759307396` Ha (in-tree twin:
  `regressions/scf/green-function`)
- **PBC 20 Å:** the truncated ATV window has no extra images, so the
  pin is this molecular number. Re-run the command to confirm PySCF
  `pbc.scf.RHF` on the same cell agrees to ≤ 1e-5 Ha (Ewald on a
  neutral molecule in a large vacuum box).
- **Tolerance:** \(1\times 10^{-5}\) Ha

### Product path

`cpu::scf::RHF{BasisSet::STO3G}` + `rhf.periodic = true` + `run(frame)`.
`periodic` defaults to false and does not touch the molecular Fock path.


## periodic-kpoint-hf

H₂ / STO-3G in a cubic 4 Bohr cell. The cell edge is smaller than the
Gaussian pair reach (`cell.rcut` ≈ 16.51 Bohr at `precision = 1e-8`), so
lattice images of the basis overlap the home cell.

Monkhorst–Pack meshes use PySCF `make_kpts` (`wrap_around=False`).
H–H lies on c, so `k_mesh = {2,1,1}` samples the bond-perpendicular
direction and `{1,1,2}` samples along the bond.

### Oracle

PySCF 2.14.0 `pyscf.pbc.scf`, default `FFTDF`, `exxdiv='ewald'`.

```
python tools/pyscf_oracle/pin_scf.py krhf
python tools/pyscf_oracle/pin_scf.py krhf --kmesh 2,1,1
python tools/pyscf_oracle/pin_scf.py kuhf --kmesh 2,1,1 --spin 2
```

| Case | Call | E [Ha] |
| --- | --- | --- |
| KRHF `{1,1,2}` | `KRHF` | −1.3541438798330374 |
| KRHF `{2,1,1}` | `KRHF` | −1.4471748215213558 |
| triplet KUHF `{2,1,1}` | `KUHF`, `cell.spin = 2` | −0.7658470471886634 |

`KUHF.nelec` (`pyscf/pbc/scf/kuhf.py`) is the mesh total
`(tot_electrons(nk) + spin)//2`. `tot_electrons(2) = 4` and `spin = 2`
give Nα = 3, Nβ = 1. Spin is not multiplied by the number of k-points.
The same call prints `enuc = -0.6281049380287604` Ha
(`pyscf.pbc.gto.cell.ewald`).

### Gate

`|E - E_pin| ≤ 1e-6` Ha. The lattice-sum cutoff on S and T
(PySCF `cell.rcut`) is the leading discrepancy versus libcint
`int1e_*`; J and K on a matched AO grid agree much more tightly.

### Not this case

Analytic nuclear forces (`krhf_nuclear_forces`, `kuhf_nuclear_forces`).
Shells with l > 0 (`krhf_ao_lgt0`).

### KUHF spin populations and electronic energy

PySCF 2.15.1, all-electron H₂/STO-3G, H at (0,0,0) and (0,0,1.4)
Bohr, cubic lattice of side 4 Bohr, charge 0. FFTDF reported a 31×31×31
grid, precision 1e−8, lattice cutoff 16.514394305151 Bohr and
`exxdiv=ewald`. Each mesh starts at Γ and ends at 0.7853981633974483
Bohr⁻¹ along a or c. Both solvers use a 1e−12 Ha energy threshold.
PySCF reported `converged True` and `enuc = -0.6281049380287604 Ha`
for every row.

```bash
python tools/pyscf_oracle/pin_scf.py kuhf --kmesh 2,1,1 --spin 2
python tools/pyscf_oracle/pin_scf.py kuhf --kmesh 1,1,2 --spin 2
python tools/pyscf_oracle/pin_scf.py kuhf --kmesh 2,1,1 --spin 0
```

| PySCF 2.15.1 mesh | spin | E_tot [Ha] | E_elec [Ha] | mo_occ α (Γ, edge) | mo_occ β (Γ, edge) |
| --- | --- | --- | --- | --- | --- |
| 2×1×1 | 2 | -0.7658470471886611 | -0.1377421091599006 | 11, 10 | 10, 00 |
| 1×1×2 | 2 | -1.1939239018247187 | -0.5658189637959582 | 10, 11 | 10, 00 |
| 2×1×1 | 0 | -1.4471748215213553 | -0.8190698834925949 | 10, 10 | 10, 10 |

Each digit is one orbital occupation in band order. Require convergence,
exact masks and ≤1e−6 Ha absolute error per energy. The standalone client
checks the public total, both Frame totals against its conversion to eV
(≤1e−8 eV) and unchanged values on const input. The CPU internal Fock step records the electronic trace and masks.

Following PySCF `pbc/scf/kuhf.py` (`get_occ`, `get_veff`, `energy_elec`)
and `pbc/df/fft_jk.py` (`get_j_kpts`, `get_k_kpts`), form
J from Dα + Dβ and Vσ = J − Kσ. The electronic energy is
Re Σσ,k Tr[Dσ(k)(H(k) + Vσ(k)/2)] / nk. Retain the occupations used for
these densities before diagonalizing the next Fock matrices.
For each ordered k pair, the phase-corrected AO products and shifted
Coulomb kernel are independent of spin. Contract each transformed block
with both spin densities before discarding it. This takes nk² × nao²
forward/inverse transform pairs per Fock build, with O(nao² × ng)
pair workspace for ng grid points.

### Device replay

Compile `kuhf.cpp` as a CUDA C++20 translation unit linked to `atomiverse`
with HF and CUDA enabled. This runs each public Frame overload on CPU
and CUDA in alternation. Require agreement within 1e−9 relative for the
FP64 total, matching accepted iteration, the PySCF tolerances above for
both device energies and exact spin masks. A one-step solve must exhaust
its budget because the initial energy change is infinite.

The static assembly supplies X, H, Bloch AOs and Coulomb tables. For
q = k₂ − k₁ the device transforms conj(A₁ᵢ) A₂ⱼ exp(−iq·r) in one
batched 3D FFT over all AO pairs. Scale by the shifted table divided by
the grid size to normalize cuFFT's inverse. Restore exp(iq·r) while
contracting with Dσ(k₂) conj(A₂), then project onto A₁ with weight
volume/(ng nk). J uses the unshifted table and spin-summed density.
The FFT work scales as O(nk² nao² ng log ng).

For each small X†FσX, cyclic complex Jacobi rotations use the phase
of the off-diagonal entry and the real two-by-two Jacobi angle. Apply
the same rotations to the identity to obtain the eigenvectors. Stop
after at most 32 sweeps and flag a nonfinite result or any remaining
off-diagonal magnitude above 1e−12 times the larger of one Hartree
and the maximum original diagonal magnitude. The rotations cost
O(nk nao³) per sweep. Padding has zero columns in X and is excluded
from the stable per-spin radix sort. Masking unoccupied columns of XC′
before the Hermitian product gives C f C† with unit occupations.

A graph captured in setup replays the fixed iteration budget. The
energy-change criterion freezes the first accepted energy and the
occupations saved at Fock input. Subsequent launches can reuse scratch
but cannot change the verdict, masks or solver error. The Driver reduces
the verdict after retrieval.

## Restricted finite-temperature filling

Absolute gates fixed before pinning for the cells below are 1e-6 Ha
for internal energy E and Helmholtz energy A, 1e-8 eV for Frame conversion,
1e-6 per weighted occupation and per-cell entropy S (in kB), and 1e-12
electrons per cell. Compare μ to 1e-6 Ha at 0.10 and 0.05 Ha. The colder
gapped controls test the limit of the occupations and energies, since
floating-point electron counts become flat across the gap. On identical
well-conditioned spectra require 1e-12 for μ, occupations, N and S.
The client additionally checks μ to 1e-6 Ha at both colder positive widths
to detect changes in the FP64 plateau selected by bisection.
Use 1e-12 Ha SCF thresholds and PySCF gradient tolerance 1e-8.

Run the external pin from the source root using PySCF 2.15.1.

```sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python tools/pyscf_oracle/pin_krhf_fermi.py \
  --kmesh 1,1,2 2,1,1 2,1,2 --sigma-ha 0.10 0.05 0.01 0.001 0 \
  --conv-tol 1e-12 --conv-tol-grad 1e-8
```

[`krhf-fermi.jsonl`](krhf-fermi.jsonl) contains 15 H₂ records and one H₄ record, including
the unwrapped k vectors in inverse Bohr, FFT grid, cutoff, energies in Ha,
and raw and weighted occupations. For example, the 1×1×2 mesh at 0.10 Ha
gives `e_tot = -1.3376977868203779` and `e_free = -1.3580669583242102`.
Compile `krhf-fermi.cpp` as a C++20 client linked to `atomiverse` with HF
enabled. It checks both Frame overloads and retains the integer controls.

PySCF's `pbc/scf/smearing.py::_SmearingKSCF.get_occ` calls
`scf/smearing.py::_smearing_optimize` with `_fermi_smearing_occ`. The
pin recovers μ from this routine and checks its output against `mo_occ`.
For B retained bands over K points, each bisection pass costs O(B) time
and the spectrum and output buffers take O(B) space. Solve
Σ f = Nmesh/2 with f = 1/(1 + exp((ε − μ)/σ)), cutting off at argument 40.
Use the closer count at adjacent representable endpoints. The density
uses 2f because FFTDF already averages over K. The per-cell entropy is
−2 Σ [f log f + (1−f) log(1−f)] / K, with zero endpoint contributions.
The energy trace and entropy use the same incoming density, so A = E − σS
is the Helmholtz energy of that iteration.

Compile the same client as CUDA C++20 to check both public methods on the
same cells. The last case places four H atoms at z = 0, 2, 4 and 6 Bohr
in a 4 × 4 × 8 Bohr orthorhombic cell. Use STO-3G, a 1×1×2 mesh, a
31×31×61 grid, 0.10 Ha width, Ewald exchange and 120 cycles without DIIS.
PySCF 2.15.1 converges to E = −2.4711177171513 Ha and A = −2.63269882841154 Ha.

A translated shell can be close to another shell or to an FFT point even
when the translation itself exceeds the cutoff. For each axis let R bound
the absolute displacement between unshifted centers or between a center
and the origin-centered FFT grid. The closest point in this displacement
box to a translation T has squared distance Σ max(0, |Tᵢ| − Rᵢ)². Only
discard translations when this lower bound exceeds the squared cutoff.
Nuclear Ewald sums use the nuclear span. This implements the extent
correction in PySCF’s `pbc.tools.pbc.get_lattice_Ls` for orthorhombic cells.

The CPU workspace tabulates each axis Fourier matrix once. For an axis
of length n it views the grid as n × (G/n) in column-major order and
computes XᵀF by complex GEMM, where Fⱼₖ = exp(−2πijk/n). The inverse
uses conj(F)/n. Each product moves the contiguous axis to the end, so
three products restore the original order. Each AO pair costs
O(G (nx + ny + nz)) per transform. Workers reuse two grids plus one per spin
each for the forward transform, Coulomb multiplication, inverse and
contraction. A worker accumulates one exchange row and consumes each
transformed pair before starting the next.

CUDA evaluates the Bloch AO sum
in contiguous [k, AO, grid] storage and integrates the inverse-transformed
nuclear potential. The reciprocal grid uses 4π/|G + Δk|² after wrapping.
At zero the Hartree kernel vanishes and exchange uses K times the cell
volume times the probe Madelung constant. Image tiles sum the overlap
and kinetic integrals with the same Bloch phase. For s primitives with
exponents α, β and separation R, the kinetic integral is the overlap
times u(3 − 2uR²), where u = αβ/(α + β). Diagonalizing the overlap gives
X = U diag(λ⁻¹ᐟ²) for λ ≥ 10⁻⁸.
For each k pair, transform all M² products conj(φᵢ) φⱼ exp(−i Δk·r)
together, multiply by the shifted Coulomb kernel, invert and restore the
phase. Contracting with D conj(φ) retains every occupied contribution.
For G grid points and K k points this costs O(K² M² G log G) for FFTs.
A memory-limited batch of P pairs needs O(P M² G) complex grid storage.
Grid tiles accumulate matrix elements with parallel block reductions.

Batched Hermitian diagonalization of X†FX costs O(K M³). Padded overlap
columns are excluded from the compact retained-band index. Device
reductions compute spectrum bounds, Fermi counts, entropy and occupation
changes. At zero width a stable radix sort selects the lowest retained
bands across k points, breaking ties in k-major order. Only the energy
change determines integer convergence. At most two captured iterations are in flight. A pinned status
copy and stream callback stop submission after the first accepted result
or failure. The saved occupations and totals refer to the density entering
the Fock build. Nested finite-temperature runs are rejected before any
geometry transfer.
