# Fixed-nuclei RHF impulse response

Reproduce the JSON lines with PySCF 2.15.1 in atomic units from the repository root.

```sh
python -B tools/pyscf_oracle/rt_td.py --cases h2-1.4-bohr,h2-1.8-bohr,water-sto3g --scf-tol 1e-12 --grad-tol 1e-10 --td-tol 1e-10 --output regressions/scf/rt-td/pyscf.jsonl
```

The records contain the exact inputs, overlap, position matrices, canonical orbitals,
energies, permanent dipole and all positive singlet roots (including dark states).
Use Cartesian STO-3G, no symmetry, level shift or density fitting.

## FP64 acceptance fixed before measurement

For both H2 distances over 100 atomic time units require maximum absolute frozen
density entry and dipole errors 1e-10, zero-field changes 1e-8, electron count
error 1e-10, Hermiticity defect 1e-11 and MO idempotency defect 1e-9.
Use z impulses ±1e-4 and ±5e-5 and steps 0.04, 0.02, 0.01. Require a ratio
3–5 for successive maximum trajectory differences above roundoff. Extrapolate
the central difference in kick squared and step squared. Require maximum H2
response error 1e-5, pole error 1e-4 eV and oscillator strength error 1e-3.
For water select z-bright modes with |d_z| > 0.1 and separation from other
z-bright poles greater than 2π/T. Fit undamped sinusoids without oracle
frequencies, reject ill-conditioned fits (condition number above 1e8), and
match in frequency order. Extend T or refine steps to resolve these modes.
For FP64 backend comparison use relative 1e-9 with absolute floor
1e-10 for near-zero dipole and density entries.

## Independent solutions

For centered H2 the MO position along z is d σ_x. Since σ_x² = I, separating
even and odd powers gives exp(−iκdσ_x) = I cos θ − iσ_x sin θ, θ = κd.
Spectral evolution (Sakurai and Napolitano, Modern Quantum Mechanics, ch. 2)
multiplies these occupied amplitudes by exp(−i ε_g t) and exp(−i ε_u t).
Thus D = 2QQ† has diagonals 2 cos² θ and 2 sin² θ and upper off-diagonal
i sin(2θ) exp(i Δt), Δ = ε_u − ε_g. Compare C D Cᵀ to remove phase choices.
The electronic dipole change is 2d sin(2θ) sin(Δt).

For interacting propagation linearization of i D' = [H(D),D] couples the
occupied–virtual and virtual–occupied blocks through J−K/2, giving the singlet
A,B response of PySCF tdscf/rhf.py gen_tdhf_operation and TDHF.kernel
(scf/_response_functions.py _gen_rhf_response). Each real mode contributes
2 d_a d_z sin(ωt) to the central derivative of μ_a, with length-gauge moments
from transition_dipole and f = 2ω|d|²/3 from oscillator_strength.

## Replaying the comparison

PySCF normally rescales contracted AOs to unit norm. Set
`gto.mole.NORMALIZE_GTO=False` during molecule construction to match the
primitive-normalized STO-3G coefficients used by `src/cpu/scf/basis_set.cpp`.
The small departure of S from unit diagonal matters for AO density entries.
The exact printed records are in [pyscf.jsonl](pyscf.jsonl), one per case.

Compile [trajectory.cpp](trajectory.cpp) as a C++20 consumer of `atomiverse`.
For example, run `./trajectory h2-1.4-bohr 0.01 10000 0.0001 1 1`. Arguments
are case name, step, step count, z impulse, frozen flag and density stride.
Each RT row contains time, three dipole components, electron count, Hermiticity
and idempotency defects, then real/imaginary pairs in AO column order when
requested. The two zero times bracket the kick.

Form the central derivative for each kick magnitude on common times.
Apply (4 fine − coarse)/3 first to kick magnitudes, then to the two finest
timesteps. Compare successive differences using the maximum norm. Fit the
z trace by linear least squares on sin(ωt) at each trial set of frequencies,
minimizing the residual norm over frequencies. Initialize from local maxima
of the Hann-windowed spectrum. Use the original unwindowed trace for fitting.
For a fitted amplitude A, select bright modes by A > 2(0.1)². Compare
f = ωA/3 for these pure z transitions. Reversing the kick or substituting
a frozen trace must fail the interacting comparison. Dropping imaginary
exchange must fail the complex Fock unit test.

## Propagation

In the canonical basis Q starts as the occupied identity columns. Apply
exp(−iκ Cᵀr_z C) to Q. Each step forms P = 2(CQ)(CQ)†, then
H = Cᵀ(h + J[P] − K[P]/2)C. The real AO integral (ij|kl) contributes
Re(P_lk) to J_ji and P_lj to K_ki as weights. This single O(n⁴) traversal
preserves imaginary exchange. Predict Q_half = exp(−i h_step H/2)Q,
rebuild H there, then apply exp(−i h_step H_half) to the original Q.
Midpoint sampling gives local error O(h_step³). Frozen evolution uses
the diagonal orbital energies throughout.

When RHF retains its eightfold Coulomb cache, CPU propagation reuses its
working-basis integrals and the RHF Schwarz screen (1e-13). Setup expands
each unordered bra pair once into an n × n ket matrix. Since (ij|kl) =
(ji|kl), both orientations read the same row. Only rows that are identically
zero in the cache are skipped. Expansion costs O(n⁴) once and each Fock
build visits O(m n²) entries for m nonzero ordered bra pairs. Without the
cache, the same contraction reads the full dense tensor.

The impulse and self-consistent exponentials act on occupied columns by degree-16 Taylor recurrence
V_j = (−i δ/j) H V_(j−1), V_0 = Q. Subdivide each action using the current
maximum absolute row sum so x = |δ| ‖H‖∞ ≤ 1/2. The remainder per subdivision
is bounded by exp(x)x¹⁷/17!. Each term costs O(n² n_occ). A dense real ERI
tensor dominates storage apart from requested snapshots. No density
renormalization is applied.

## CUDA replay

Compile the same client as CUDA C++20 to check every sample against CPU
and print the CUDA series. The device uses one trajectory per call.
It borrows the converged RHF workspace until the final sample. Each
32-row tile splits the contraction over eight lanes per output,
using the column-major indices in `src/cuda/scf/rhf_fock.cu` for
(ij|kl) and (ik|jl). Exchange multiplies both channels of P_kl.
This is the same O(n⁴) Fock operator by integral permutation symmetry.
CUB reduces Tr(Pr), Tr(PS) and the maximum defects. The dipole trace
equals the CPU MO contraction by cyclic permutation.

For the uniform s/p response reference, CUDA first evaluates every
pair self-integral Dᵢⱼ = (ij|ij) in O(n²) work. The Coulomb metric gives
|(ij|kl)|² ≤ Dᵢⱼ Dₖₗ. The second pass leaves off-diagonal quartets zero
when both bounds are nonnegative and their product is below 1e-32.
This 1e-16 integral cutoff is tighter than the CPU cache screen. Each
retained quartet writes all symmetry partners. The diagonal stays intact
in the dense tensor, so the test needs no extra storage. The scan remains
O(n⁴), with primitive contraction work only for surviving quartets.

The position kernel raises one Cartesian power in the Gaussian overlap
recurrence without changing the original contraction normalization. For
spherical shells two batched matrix products apply the normalized RHF
transform Tᵀ r T to each axis. Nuclear contributions sum Zᵢ Rᵢ on device.
The position work scales quadratically in Cartesian basis size at fixed
contraction length, plus cubic work for a dense spherical transform.

One graph advances a full step. CUB reduces row norms and a device WHILE
node repeats the degree-16 ZGEMM action for the required subdivisions.
Tiles partition the kl range and atomically combine partial Fock entries.
Frozen steps instead multiply each occupied entry Qᵢⱼ by exp(−i εᵢ Δt)
in O(n n_occ) work. Only requested densities and six real series travel
back with the final device status.

For additional CPU parity checks run `./trajectory water-def2svp .01 5 .0001 0 2`
for spherical orbitals and `./trajectory water-sto3g .1 5 1 0 2` for
multiple Taylor subdivisions. Both use the water geometry above.

### Ground-state precision before the impulse

For both frozen and self-consistent propagation the CUDA RHF reference
uses compensated accumulation of the AO Fock and its transform F′ = XᵀFX.
CDIIS mixes F′ with errors [F′, P′], where P′ = 2 C′occ C′occᵀ.
Since XᵀSX = I and P = XP′Xᵀ, this is Xᵀ(FPS − SPF)X without subtracting
large AO products before the transformation. The two off-diagonal blocks
give a commutator norm of √2 times the occupied–virtual gradient norm.
The gradient limit remains 1e-12 Hartree. The transformations and polar
correction cost O(n³) alongside the O(n⁴) dense Fock contraction.

To check convergence at larger orders, use the STO-3G water chains from
`benchmarks/perf/scf/water_chain.h` with 28, 29 and 30 waters. Set the RHF
tolerance to 1e-10, the iteration budget to 200 and the level shift to zero.
Apply a z kick of 1e-4 and propagate ten steps of 0.01 atomic time units.
Check that propagation finishes and the final electron count differs from
ten per water summed over the chain by less than 1e-9.

For RHF matrices beyond the small batched solver, a resident cooperative
grid performs cyclic Jacobi sweeps. In each round the rotations act on
disjoint pairs. Each block reads the same pivots before a grid barrier,
then one thread per upper triangular tile applies both rotations
Aᵣₛ ← Rᵣᵀ Aᵣₛ Rₛ and mirrors the result. The corresponding eigenvector
columns rotate in parallel. A second barrier publishes the round before
the next pivots are read. The sweep costs O(n³) work and O(n²) storage.
Block partials give the relative off-diagonal Frobenius norm on device.
