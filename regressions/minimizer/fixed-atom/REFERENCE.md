# Fixed Cartesian atoms

The primary oracle is analytic. For a quadratic with Hessian H and linear
term −b, holding F fixed gives H_MM x_M = b_M − H_MF x_F for mobile rows M.
Both reduced Hessians below are positive definite. The projected gradient
is minus the mobile force, with zeros on F. The physical reaction on F remains.

The deck in `tools/openmm_oracle/inputs/fixed_atom_minimize.json` gives tags,
fixed rows, Å coordinates and zero-length springs in eV/Å². A=(1,2,3),
B=(5,4,1), D=B−A, |D|²=24. There are no periodic interactions.

* **anchors**. Differentiating K₁|M−A|²+K₂|M−B|² gives
  M=(K₁A+K₂B)/(K₁+K₂)=(4,3.5,1.5) for K₁=1/8 and K₂=3/8.
  E=K₁K₂|D|²/(K₁+K₂)=2.25 eV. The force on A is 3D/16.
* **coupled**. Three springs of K=1/4 give 2M−N=A and 2N−M=B
  after dividing by 2K. Inverting the matrix gives M=(2A+B)/3 and
  N=(A+2B)/3. E=3K|D/3|²=2 eV and the force on A is D/6.

In both cases B has the opposite reaction, mobile forces vanish and the
extensive virial is −D ⊗ F_A. Each optimizer projects the search and norm
vectors in linear time, retaining the full physical energy and virial.
The FP64 limits are exact fixed positions and images, 1e−9 Å absolute per
mobile coordinate, 1e−9 eV/Å absolute per zero force, and 1e−9 relative
for nonzero forces, energy and virial components. Require force_converged.

## Independent pin

```sh
python tools/openmm_oracle/pin_fixed_atom_minimize.py tools/openmm_oracle/inputs/fixed_atom_minimize.json
```

[Printed records](openmm.jsonl) from OpenMM 8.6.1 Reference
(reproduced with 8.6.1.dev-b399af4, revision
b399af4725573963b46d6c1083fdcf7a37615857) include native
and converted values (1 eV = 96.48533212331002 kJ/mol, 1 Å = 0.1 nm).
HarmonicBondForce uses k=2K before conversion. Only OpenMM uses zero mass
for fixed atoms. No distance constraints are present. LocalEnergyMinimizer
uses tolerance 1e−9 kJ/mol/nm and a 1000 iteration budget.
See OpenMM 8.6.1 openmmapi/src/LocalEnergyMinimizer.cpp (minimize),
openmmapi/src/ContextImpl.cpp (minimize) and
platforms/reference/src/SimTKReference/ReferenceMinimize.cpp
(computeForcesAndEnergy, evaluate and minimize). The callback zeroes the
massless gradient after evaluating the whole system.

The coupled minimum has a finite baseline of 2 eV. Close to it even a
meaningful gradient can predict a decrease below the resolution of the
total energy. When at least one atom is fixed, CPU CG and
L-BFGS supply the shared strong-Wolfe search with the energy change from
the origin. Only if φ(α) = φ(0) and |αφ′(0)| ≤ 4 ε |φ(0)|
(double machine epsilon ε), the projected callback estimates the change
as α(φ′(0)+φ′(α))/2. This trapezoidal integral is exact here because the
projected slope is linear in α. For a smooth nonquadratic objective it
has O(α³) local error. It costs constant time using the two available
slopes. The Frame keeps the evaluated energy. The Armijo and curvature
tests are unchanged, as are searches without fixed atoms.

## Device projection

Compile `minimize.cpp` as C++ for the host replay or as CUDA for the device
replay. The 16 Å box leaves all spring separations within half a cell.
The CUDA replay uses α = 0.75 for CG, memory 5 and initial α = 1 for L-BFGS,
and α = 9 with mass 12 for steepest descent (effective step 0.75 in
reduced units). The reported time covers the public run including transfers.

Let P repeat 1 − fixed[i] along the three planar coordinate arrays. CG uses
Pg in both Polak–Ribière products. L-BFGS packs Px and Pg so consecutive
differences have zeros at anchors, as does every linear combination in the
two-loop recursion. All moves bypass anchor storage, including wrapping
and line-search restoration. Fixed lanes contribute zero to block sums
and maxima. RMS divides the squared sum by 3 max(1, number mobile).
The mask costs one integer per row and one upload at setup. Projection is
linear in atom count and fused into the existing kernels.

## Projected FIRE checkpoints

Run `python regressions/minimizer/fixed-atom/pin_fire.py` for the signed
separations used by `minimize.cpp`. The closed form uses a zero-rest-length
spring along x with endpoints initially at 8 and 10 Å, K = 1/2, h = 1/2,
α = 1/2, no displacement cap and no timestep growth. With the left endpoint
fixed, q = x_right − x_left and v the mobile pseudo-velocity, the aligned
positive-power mix leaves v unchanged. The kick and drift give

    (q′, v′) = ((1 − 2Kh²)q + hv, v − 2Khq).

Starting at (2, 0), the first two q values are 3/2 and 5/8. Including
the anchor reaction in the force norm would divide the aligned part of
the second mix by √2. With both endpoints mobile, replace 2K by 4K
for relative motion about the stationary midpoint. With both fixed,
q stays 2, E = 2 and the two axial forces remain +2 and −2 even though
the projected force vanishes. The all-fixed run must reach force_converged.

For a second parallel spring at y = 12 Å with K = 1 and its own fixed left
endpoint, the first kick gives v = (−1, −2) and the new mobile force is
g = (−3/2, −2). The shared squared norm ratio is 4/5. The second drift
adds h(v/2 + √(4/5)g/2 + hg) to (3/2, 1). Each independent spring
contributes Kq² to E, ±2Kq to the endpoint forces and −2Kq² to Wxx.
All other components vanish. These expressions cost constant work per
spring. The replay checks the FP64 limits above, 1e−9 absolute for zero
virial components, and exact physical velocities and images.

Printed by Python 3.12.16 using rational arithmetic until the square root:

```text
Python 3.12.16 projected FIRE v1
anchor 3/2 5/8 fixed 2 free 1 -1/2
unequal K 4/5 0.5395898033750315 -0.44721359549995787
```

For the steepest-descent comparison, start fresh fixed-step CG at each
checkpoint so β = 0. With mass 12, reduced-unit ftm2v = 1 and α = 9,
the equivalent CG coefficient is 9/12. Thus q′ = (1 − 9/12)q for the
anchored K = 1/2 spring, giving 2 → 1/2 → 1/8.
