# Regular minimum-energy crossings

Run `python3 -B regressions/path/mecp/pin.py` for the exact Fraction pins
and `python3 -B regressions/path/mecp/replay.py` with the built Python package.
In metal units the limits are absolute 1e-8 Å per coordinate, 1e-8 eV per
surface and 1e-8 eV/Å per physical force component. Require the gap and
mobile projected force norm separately within 1e-10 eV and 1e-10 eV/Å.

For Cartesian triples q in Å, take E₀ = qᵀHq/2 with diagonal
H = (2,4,6,2,4,6) eV/Å², c = aᵀq − b, a = (1,2,0,1,0,0) eV/Å and b = 3 eV.
The surfaces E₀ ± c/2 have forces −Hq ∓ a/2. Eliminate fixed rows F and
write d = b − a_Fᵀq_F and S = a_MᵀH_MM⁻¹a_M for mobile rows M.
Stationarity requires H_MM q_M proportional to a_M, so equality fixes
q_M = H_MM⁻¹a_M d/S. The energy is q_FᵀH_FF q_F/2 + d²/(2S).
Positive curvature on every tangent gives uniqueness.

For one atom use E₀ = x² + 2y² + 3z² and c = x − 1 − y² with numerical
coordinates in Å and energies in eV. On the seam E₀ = 1 + 4y² + y⁴ + 3z²,
uniquely minimized at y = z = 0.

The search uses g = −(F_A + F_B)/2, n = F_B − F_A and λ = −gᵀn/(nᵀn)
on mobile triples. For P = I − nnᵀ/(nᵀn) the direction is
−cn/(nᵀn) − P B⁻¹ P g. The first term cancels the linearized gap and the
second descends along the tangent. Armijo backtracking starts at the
displacement cap and tests E₀ + ρ|c| with ρ > |λ| and slope gᵀp − ρ|c|.
Accepted L-BFGS differences use g + λn with one λ for both endpoints.
Projection costs linear work and history costs O(memory × mobile atoms)
in time and space, in addition to the two surface evaluations per trial.

Exact output of the independent pin:

```jsonl
{"python": "3.12.3", "case": "free", "inputs": {"h": [2, 4, 6, 2, 4, 6], "a": [1, 2, 0, 1, 0, 0], "b": 3, "fixed": []}, "q": ["3/4", "3/4", "0", "3/4", "0", "0"], "energy_a": "9/4", "energy_b": "9/4", "gap": "0", "projected_force_squared": "0"}
{"python": "3.12.3", "case": "fixed", "inputs": {"h": [2, 4, 6, 2, 4, 6], "a": [1, 2, 0, 1, 0, 0], "b": 3, "fixed": [1, 0, 0]}, "q": ["2/3", "2/3", "0", "1", "0", "0"], "energy_a": "7/3", "energy_b": "7/3", "gap": "0", "projected_force_squared": "0"}
{"python": "3.12.3", "case": "curved", "inputs": {"h": [2, 4, 6], "gap": "x-1-y^2"}, "q": ["1", "0", "0"], "energy_a": "1", "energy_b": "1", "gap": "0", "projected_force_squared": "0"}
```

When the predicted and measured merit changes are both within roundoff
of the surface energies, subtracting absolute energies can hide descent.
For the line search only, estimate the changes in E₀ and c by contracting
the actual displacement with the endpoint averages of g and n respectively.
This trapezoidal integral is exact for quadratic surfaces. Convergence
always uses the returned energies and forces directly.

## Translated quadratics

The same commands also check A = ((x+1)² + 4(y−2)² + z²)/2 and
B = ((x−1)² + 4(y−2)² + z²)/2 + 1. Equality gives 2x−1 = 0.
Tangent curvatures 4 and 1 give the unique minimum (1/2,2,0),
A = B = 9/8, with forces (−3/2,0,0) and (1/2,0,0).
Freezing y at 1 gives (1/2,1,0), energy 25/8 and both y forces 4.
Both projected norms vanish. Require each energy within 1e-9 eV
and retain the coordinate, force and residual limits above. Rotate the
free case about z with cosine 3/5 and sine 4/5 and exchange surfaces.
With y mobile at (1/2,1,0), the first step takes y to 5 and raises
both energies. With no halvings the initial state must survive exactly.

```jsonl
{"python": "3.12.3", "case": "translated", "q": ["1/2", 2, 0], "energy_a": "9/8", "energy_b": "9/8", "fa": ["-3/2", 0, 0], "fb": ["1/2", 0, 0], "gap": "0", "norm": 0}
{"python": "3.12.3", "case": "translated", "q": ["1/2", 1, 0], "energy_a": "25/8", "energy_b": "25/8", "fa": ["-3/2", 4, 0], "fb": ["1/2", 4, 0], "gap": "0", "norm": 0}
```
