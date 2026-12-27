# Restricted CVS and REW TDDFT

From the repository root, with PySCF 2.15.1 and SciPy installed for the first
command and the HF extension installed for the replays, run

```sh
q=regressions/scf/tddft/cvs-rew
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 bash "$q/pin.sh" > "$q/pyscf.jsonl"
python -B "$q/replay.py"
python -B "$q/../rks-tddft.py"
```

The JSON Lines records contain the Cartesian STO-3G input, PySCF version,
level-3 grid size (no density cutoff), SCF thresholds and cycles, ground
energy, gap table in eV, retained occupied/virtual indices, all positive
roots in eV, dipoles in atomic units and dimensionless strengths. Only
converged solutions are emitted. Geometries come from
`tools/pyscf_oracle/pin_scf.py::_mol`. PBE and B3LYP each exercise water
(one core) and formaldehyde (two cores) in both channels. The 200–800 eV
window gives the same pairs as CVS. The 0–15 eV formaldehyde window cuts
across virtual columns. All five occupied water orbitals and a 0–1000 eV
window independently recover the full singlet response.

## Independent projection

PySCF's `tdscf/rks.py::TDDFT` inherits `tdscf/rhf.py::TDBase.get_ab`,
which calls `rhf.get_ab` with the requested spin symmetry. The deck selects
rows and columns of both blocks in PySCF order (i times the virtual count
plus a). It solves the doubled matrix [[A,B],[-B,-A]] with SciPy eig, checks
imaginary parts below 1e-10 Ha and maximum residual below 1e-9 Ha, and
normalizes XᵀX − YᵀY to 1/2 per positive mode. After zero extension it
calls PySCF's transition_dipole and oscillator_strength.

Atomiverse uses virtual-major order. A single map selects both C = A+B
and D = A−B before reduction. Only the selected transition products and
gradients enter the grid contractions. The full density sets the XC Hessian
because selection changes which rotations respond, leaving the reference
unchanged. The XC contribution cancels in D and enters C twice.
For D = U d Uᵀ, set F = U √d and solve Fᵀ C F Z = ω² Z. Then
X+Y = F Z / √ω and X−Y = U d⁻¹ᐟ² Z √ω. For pure functionals D already
contains just the gaps. Unit metric normalization and a √2 dipole factor
match the restricted PySCF convention. For s selected pairs and G grid
points the dense contraction costs O(G s²), diagonalization O(s³), and
each thread accumulates O(s²) entries. MO integral transforms remain
full. The final k roots use O(k n_occ n_virt) amplitude storage.

## Acceptance

Use the full restricted replay bounds. Require absolute errors below 1e-4 Ha
for the ground energy and 1e-4 eV per ordered root (27.211386245988 eV/Ha).
Group adjacent PySCF energies separated by at most 1e-7 eV. Require
strength-sum error below 0.15 and each Cartesian dipole Gram entry within
1e-4 (e·Bohr)² per group. Check the length-gauge identity within 1e-12
absolute and triplets exactly dark. The separate full replay retains the
H₂ axis and TDA separation checks.

For larger complete spectra, pass `water3` or `water6` and `cvs` or `rew`
to pin.sh and pass its output file to replay.py. The six-water input repeats
the trimer translated by 4 Å along y. Each timed interval spans the SCF
solve through both transition properties, excluding imports, input setup
and comparisons. Both sides use PBE with 1e-12 Ha energy and 1e-8 gradient
thresholds, no independent density cutoff, and either one core per oxygen
or the inclusive 0–25 eV gap window.
