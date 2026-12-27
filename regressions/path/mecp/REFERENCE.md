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
