# Aligned harmonic RMSD

## External reference

[OpenMM 8.6.1](https://github.com/openmm/openmm/tree/8.6.1), Reference platform.
`openmm.jsonl` contains the complete printed records, one per input in deck
order. Lines 1–3 cover deformation, a subset with a nonzero center and a
reflection. Lines 4–7 cover rigid motion, a stretched line, coincident atoms
and one atom. Each row of the input is a tag followed by Cartesian xyz in Å.
Spring constants are in eV/Å², centers and RMSD in Å, energies in eV and
forces in eV/Å, ordered by ascending tag. The pin uses 96.48533212331002
kJ/mol per eV and 10 Å per nm.

From the repository root, reproduce the records with

```sh
python tools/openmm_oracle/pin_rmsd.py --input tools/openmm_oracle/inputs/rmsd.json --platform Reference
```

The pin calls `RMSDForce` inside `CustomCVForce("0.5*k*(r-r0)^2")`.
An empty OpenMM selection means all particles. For subsets the pin fills the
unused reference rows with the current coordinates and explicitly selects
only the reference tags. `getCollectiveVariableValues` gives the distance
independently of the energy and forces from `getState`.

Compile `rmsd.cpp` as a C++20 client linked to `atomiverse` with PATH and
EVALUATE enabled. Compile the same file as CUDA C++20 with CUDA enabled
to run the device evaluator. Both clients use the same host reference CV.
For an executable named `verify_rmsd`, stream the same
deck without reordering either Frame.

```sh
python - <<'PY' | ATV_LOG_LEVEL=off ./verify_rmsd
import json
for c in json.load(open('tools/openmm_oracle/inputs/rmsd.json')):
    print(c['case'], c['k'], c['center'], len(c['reference']), len(c['current']))
    for row in c['reference'] + c['current']:
        print(*row)
PY
```

Match case and tags exactly. Compare RMSD, energy and each force component
to OpenMM at 1e-8 relative error (FP64 backend parity target 1e-9).
For a zero reference use 1e-12 absolute in the indicated units. No
denominator floor applies to nonzero values.

## Fit and derivative

OpenMM's `platforms/reference/src/ReferenceKernels.cpp`,
`ReferenceCalcRMSDForceKernel::initialize` and `execute`, center the reference
and dispatch to `SimTKReference/ReferenceRMSDForce.cpp`,
`ReferenceRMSDForce::calculateIxn` (Coutsias et al., DOI 10.1002/jcc.20110).
`SimTKReference/ReferenceCustomCVForce.cpp`,
`ReferenceCustomCVForce::calculateIxn`, applies the outer derivative.

The tagged reference fixes equal-weight membership on one rank. There is
no minimum imaging. Subtract the respective centroids to obtain current
$x_i$ and reference $y_i$. Accumulate $C=\sum_i x_i y_i^T$ and form

$$
F=\begin{pmatrix}
\mathrm{tr}(C)&z^T\\
z&C+C^T-\mathrm{tr}(C)I
\end{pmatrix},\quad
z=(C_{23}-C_{32},C_{31}-C_{13},C_{12}-C_{21})^T.
$$

The largest eigenvalue maximizes the quaternion overlap. Scale by the
largest absolute covariance entry and use cyclic Jacobi rotations on the
symmetric 4×4 matrix. Conjugate the normalized maximizing quaternion to
map reference onto current by a proper rotation $Q$. Zero covariance uses
identity. Ties select the first maximal diagonal after convergence. A
nonunique optimum need not have a unique derivative. For the line in
record 5 the free twist leaves the fitted points unchanged.

With $d_i=x_i-Qy_i$, evaluate $r^2=\sum_i |d_i|^2/N$ directly. This equals
$(\sum_i(|x_i|^2+|y_i|^2)-2\lambda_{max}(F))/N$ and avoids cancellation
near a rigid fit. At the optimum the rotation derivative drops out and
$\sum_i d_i=0$ cancels the centroid derivative. Thus $\nabla_i r=d_i/(Nr)$
and the harmonic bias adds $-k(r-r_0)\nabla_i r$. Below $10^{-18}$ Å²
mean square ($10^{-20}$ nm²) use zero distance and gradient, retaining
$kr_0^2/2$. Record 4 prints 0.3750000000000001 eV and all-zero forces.

The reference and row cache take linear space. Each fit takes linear time
in selected atoms plus constant solver work. A row change requires a scan
of owned tags. A gradient request also clears all owned gradient rows.

## Device evaluation

Each `cuda::Evaluate::run` materializes the current Frame and builds the
restraint before the single pass. Setup resolves the uploaded tags in
reference order. No row permutation occurs between setup and retrieval.
A single 256-thread block strides over this selection. CUB block reductions
sum the centroid offsets, nine covariance entries and squared residuals.
One thread solves the same scaled quaternion problem as the CPU. Block
barriers publish the centroid, rotation and derivative factor. Each thread
adds forces to its own unique rows using the Frame's fixed-point codec.
The work and storage are linear in the selection size after setup. Only
retrieval reads the distance, energy and latched fit error on the host.

Across the seven records in FP64, the largest relative differences in
distance, energy or a force component were below 1e-13 against OpenMM
8.6.1 on each backend and below 2e-14 between backends. All zero targets
matched exactly. Reversing the sign of the CUDA force factor should fail
`HarmonicBias.LaunchMatchesCpuForStridedReorderedSubset`.
