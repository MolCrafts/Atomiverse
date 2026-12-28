# Aligned harmonic RMSD

## External reference

[OpenMM 8.6.1](https://github.com/openmm/openmm/tree/8.6.1), Reference platform.
`openmm.jsonl` contains the complete printed records, one per input in deck
order. Lines 1–3 cover deformation, a subset with a nonzero center and a
reflection. Lines 4–7 cover rigid motion, a stretched line, coincident atoms
and one atom. Lines 8–9 cover an asymmetric subset and a translated,
permuted copy. Lines 10–11 use the moving geometries described below.
Each row of the input is a tag followed by Cartesian xyz in Å.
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

Match case and tags exactly. Compare RMSD, energy, each force and each virial component
to OpenMM at 1e-8 relative error (FP64 backend parity target 1e-9).
For a zero reference use 1e-12 absolute in the indicated units. No
denominator floor applies to nonzero values.

For consecutive selected rows the CPU streams the centered reference
and the unnormalized harmonic residuals in three separate coordinate
arrays. SIMD lanes accumulate independent covariance, squared residual
and virial terms before horizontal addition. The tail and nonconsecutive
rows use scalar arithmetic. Both orders of summation use the bounds
above. Work and storage remain linear in the selection size after mapping.

## Python replay

With PATH, EVALUATE and MD enabled, run from the repository root

```sh
python regressions/sampling/rmsd/rmsd_python.py
```

The replay constructs the selection from the reference Frame alone and
checks both row orders through `Evaluate.run(frame)` and `MD.run(frame, 0)`.
It matches forces by returned tag, checks the window and Frame energies
separately and applies the bounds above to every component, including
the six virial entries. The last two records use the saved moving
geometries. The continuation test below also integrates the trajectory.

As a negative control, exchange the first two reference tags of `deformed`
without moving their positions. The original pin must then fail. For a
4096-site energy and force comparison, run
`python benchmarks/compare/rmsd-openmm/compare.py /path/to/openmm/python`
with one thread. Both interpreters use the same seeded geometry. The first
pair checks energy and every force component before timing.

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

## Virial and MD replay

Hold the reference fixed and displace each current coordinate by
$\delta x_{ib}=\epsilon(x_{ia}-c_a)$ for a common selected origin $c$.
Stationarity of the fit gives the virtual work

$$
W_{ab}=-\partial U/\partial\epsilon
      =\sum_i (x_{ia}-c_a) F_{ib}.
$$

Net force vanishes, so the choice of origin does not affect the result.
Zero torque makes the tensor symmetric. Accumulate the restraint forces
alone in reference order, with one linear pass over the selection and
constant additional storage. The six values in `virial` are xx, yy, zz,
xy, xz, yz in eV, without volume scaling or shear doubling.

The primary pins use the forces printed by OpenMM. For records 8–11,
`strain_eV` also checks the negative energy derivative on the same
Reference Context, refitting on every displacement. For steps $h=0.0002$
and $0.0001$, use
$[-U(-2h)+8U(-h)-8U(h)+U(2h)]/(12h)$.
The separate absolute budget of 1e-8 eV covers fourth-order truncation
and cancellation of the overlap energies amplified by $1/h$. Both estimates
must agree with the force moment and each other within this budget.
This check does not change the primary comparison tolerance. Rigid fits
with nonzero restraint centers need not have smooth derivatives.

Build `rmsd_md.cpp` as C++20 or CUDA C++20 with MD, PATH and EVALUATE enabled. Pipe only the
`asymmetric` record from the stream above to it. Read lines starting with
`{` and compare by tag. The five unit-mass atoms start at rest in a 50 Å
cube. Velocity Verlet uses a 0.001 ps step, pressure output requests the
virial and the neighbor list sorts on every rebuild. CPU sorting permutes Frame rows, which the client checks. CUDA sorts
neighbor indices. Both runs check that replacing a selected tag between
runs fails before integration. Compare the zero-step result with
record 8. Records 10–11 pin the instantaneous observables at the positions
captured after one and four steps. The trajectory supplies coordinates
only, with all reference observables computed separately by OpenMM.
Compare the final positions, velocities, forces, RMSD, energy and virial
after 0 + 1 + 3 steps with a fresh uninterrupted four-step run.

## Device evaluation

Setup uploads one sorted table of reference tags and their original
reference indices. Before each fit a block checks cached row bounds and
exact tags. A miss or input refresh clears the cache. Each owned row
then searches the sorted tags and claims a matching slot with atomic
compare-and-swap. Duplicate or missing claims latch an error and prevent
further writes. For $M$ owned rows and $N$ selected atoms the remap costs
$O(M\log(N+1))$ work. Cache hits skip the searches. Dynamic multi-GPU
ownership is unsupported.

A single 256-thread block strides over this selection. CUB block reductions
sum the centroid offsets, nine covariance entries and squared residuals.
One thread solves the same scaled quaternion problem as the CPU. Block
barriers publish the centroid, rotation and derivative factor. Each thread
adds forces to its own unique rows using the Frame's fixed-point codec.
For stress, the same pass reduces the six products above using the selected
centroid as origin and the unencoded forces, even on stress-only calls.
The fit takes linear work and storage in the selection size. After setup
only retrieval reads the distance, energy and latched error on the host.

In FP64 the eleven single points and four MD outputs agreed with OpenMM
8.6.1 within 1.3e-13 relative error and between backends within 9e-14.
Reversing the CUDA xx contribution gives +0.4411898172480746 eV for
`deformed`, opposite to the pinned −0.44118981724807566 eV.

Across the original seven records in FP64, the largest relative differences in
distance, energy or a force component were below 1e-13 against OpenMM
8.6.1 on each backend and below 2e-14 between backends. All zero targets
matched exactly. Reversing the sign of the CUDA force factor should fail
`HarmonicBias.LaunchMatchesCpuForStridedReorderedSubset`.
