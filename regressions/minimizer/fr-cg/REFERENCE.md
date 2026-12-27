# Fletcher–Reeves on a diagonal quadratic

## Analytic coordinates

Fletcher and Reeves, *The Computer Journal* 7 (1964), 149–154,
[doi:10.1093/comjnl/7.2.149](https://doi.org/10.1093/comjnl/7.2.149),
give the nonlinear conjugate-gradient recurrence. Write \(u=x-c\), with
\(c=(5,5,5)\) Å. For positive diagonal \(A\) in eV/Å²,
\(E=u^T A u/2\) has gradient \(g=A u\), force \(-g\), and unique
minimum \(E(c)=0\). Use \(d_0=-g_0\) and then
\(d_k=-g_k+\beta_k d_{k-1}\) with
\(\beta_k=g_k^Tg_k/(g_{k-1}^Tg_{k-1})\). Use zero β without history or
after a zero gradient. Restart along \(-g_k\) if \(g_k^Td_k\ge0\).
Both squared norms and the previous direction’s slope fit in one linear pass
and one global reduction.

The fixed step is \(u_{k+1}=u_k+\alpha d_k\), with α in Å²/eV.

- **Anisotropic** uses \(A=\mathrm{diag}(1,2,3)\), \(u_0=(1,1/2,1)\),
  α = 1/4. Then \(g_0=(1,1,3)\), \(u_1=(3/4,1/4,1/4)\),
  \(g_1=(3/4,1/2,3/4)\), and β = (11/8)/11 = 1/8.
  Thus \(d_1=(-7/8,-5/8,-9/8)\) and \(u_2=(17,3,-1)/32\).
  In particular, the y displacement is 1/4 − 5/32 = 3/32.
  PR+ clips its negative numerator to zero and gives a different second step.
- **Isotropic** starts at the same displacement with \(A=I\). Differentiating
  \(E(x+\alpha d)\) gives \(\alpha_*=-g^Td/(d^TAd)=1\) along \(-g\).
  One step reaches the exact minimum.
- **Stationary** starts at the center with \(A=I\) and α = 1.
- **Restart** uses \(A=I\), α = 3 and only x displaced. The displacement
  changes from 1 to −2. With β = 4 the proposed direction is −2, uphill.
  Restarting along +2 gives a final displacement of 4.

## External energies and forces

From the repository root, with OpenMM 8.6.1.dev-b399af4 installed, run

```sh
python -B tools/openmm_oracle/pin_fr_cg.py tools/openmm_oracle/inputs/fr_cg.json
```

[openmm.jsonl](openmm.jsonl) archives the printed records in case order
(lines 1–3, 4–5, 6–7 and 8–10). The pin uses the Reference platform at
revision b399af4725573963b46d6c1083fdcf7a37615857. In
`platforms/reference/src/ReferenceKernels.cpp`,
`ReferenceCalcCustomExternalForceKernel::initialize` compiles the energy
and symbolic derivatives. Its `execute` calls
`ReferenceCustomExternalIxn::calculateForce` in
`SimTKReference/ReferenceCustomExternalIxn.cpp`.
OpenMM evaluates prescribed positions. Its own minimizer uses L-BFGS.
One nm equals 10 Å and one eV per particle equals 96.48533212331002 kJ/mol.

Link [cpu.cpp](cpu.cpp) and [cuda.cu](cuda.cu) as separate C++20 and
CUDA C++20 executables against `atomiverse`. Both use [replay.h](replay.h)
to drive the public `Minimize::run` with the same fixed steps. Each budget starts from a fresh frame in metal units,
including budget zero for the initial evaluation. Compare the printed case,
iteration count, x/y/z (Å), energy (eV) and three force components (eV/Å)
in order with the JSON lines. Require exact coordinates, exact zeros and
FP64 relative error at most 1e-9 for every nonzero energy and force component.

## Direction and restart

Each thread decodes one atom's three forces and reads its planar history.
A CUB block reduction sums \((g^Tg, g_{prev}^Tg_{prev}, g^Td_{prev})\).
Each block adds three scalars atomically. For positive squared norms,
\(g^Td=\|g\|^2(g^Td_{prev}/\|g_{prev}\|^2-1)\). Both backends accept β
only when \(g^Td_{prev}<\|g_{prev}\|^2\). For \(g_{prev}=(3,3,0)\),
\(d_{prev}=-g_{prev}\) and \(g=(-11,5,0)\), both sides equal 18.
Comparing before division avoids a spurious negative slope from the rounded
ratio 146/18. CPU also checks the constructed direction. CUDA makes the
decision in one device thread without a second pass over the direction.
The reduction and position update each take linear work in the atom count.

The FR kernels divide force ticks by the encoding scale in FP64 before
rounding to working precision. In single precision, multiplying rounded ticks
by a float reciprocal can turn the scaled boundary input 3 × 4096 into
12288.0009765625, changing the restart decision. In FP64, multiplication by the rounded reciprocal decodes a unit force as
0.99999999999999989, enough to change the first restart coordinate by one
ulp. The replay requires exact coordinates. Retrieved forces still use the
standard Frame conversion and the relative bound above.

## Public Python replay

Run `python -B regressions/minimizer/fr-cg/replay.py` from the repository
root with Atomiverse and molpy installed. The script reads the same input
deck and archived OpenMM records. Each budget uses fresh coordinates with
the same optimizer, which must discard its history between runs.

For each diagonal entry \(A_i\), place two atoms at
\(m \pm (4+u_i)e_i\) Å about the center of a 40 Å cube. A harmonic
bond with equilibrium length 8 Å and \(K_i=A_i/4\) contributes
\(K_i(2u_i)^2=A_i u_i^2\). The positive endpoint feels \(-A_i u_i\)
along its axis and its partner feels the opposite force. Symmetry fixes
the midpoint and doubles both squared norms and the slope, preserving
β and the restart decision. All separations stay positive and below
half the box length. The replay compares half the total energy and the
three positive-end forces with the pins above. Half the change in bond
length gives the displacement. Dividing consecutive coordinate changes
by α gives the direction. Require exact representable displacements and
zeros, and at most 1e-11 relative error for nonzero directions.

Append `--device cuda` for a paired FP64 replay. The full six-atom
energy, forces and virial must match between devices to 1e-9 relative
with exact zeros. The diagonal virial is \((8+2u_i)(-A_i u_i)\) in eV.
All off-diagonal components vanish because each bond lies on a single
axis. After the pinned stationary records the same plan must report
force convergence at step two (the first available energy difference)
even for a budget of \(2^{40}\).

## Live OpenMM comparison

With OpenMM's CPU platform installed, run either input from the repository root.

```sh
# 49,152 atoms in 24,576 independent dimers
OMP_NUM_THREADS=1 python -B benchmarks/compare/fr-cg-openmm/compare.py

# 32,768 atoms in one connected network with 95,232 bonds
OMP_NUM_THREADS=1 python -B benchmarks/compare/fr-cg-openmm/compare.py --network
```

The network is a 32 × 32 × 32 lattice with open boundaries. Nearest
neighbors along each axis alternate between 9.5 and 8.5 Å apart.
The bond type follows the axis, with the same three stiffnesses and
8 Å equilibrium length as the dimers.

Both programs take eight steps at α = 0.025 Å²/eV with early stopping
disabled. OpenMM's
HarmonicBondForce uses a half prefactor, so its stiffness is
\(2K_i\times100\times96.48533212331002\) in kJ/mol/nm².
The CustomIntegrator uses the inverse conversion for α. It reduces
\(n=F\cdot F\) and \(s=-F\cdot d_{prev}\), retains \(p=n_{prev}\),
and uses zero β for \(s\ge p\). At zero previous norm the previous
direction is zero. This takes linear work and storage per step.
Each run includes the initial and final evaluations and result retrieval.
Before the five alternating timings and after each pair, compare final
coordinates, forces and energy to 1e-9 relative with exact zeros.

Append `--cuda` to either comparison to alternate the CPU and CUDA
drivers without importing OpenMM. Each pair starts at the same coordinates
and uses the same retrieval and comparison as the OpenMM run.
