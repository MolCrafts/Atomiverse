# Periodic PBE with self-consistent Tkatchenko–Scheffler dispersion

## External reference

Quantum ESPRESSO 7.6, tag [qe-7.6](https://github.com/QEF/q-e/tree/qe-7.6).
The ten [decks](../../../tools/qe_oracle/inputs/pw-ts-dispersion/) use
[Si.upf](../nlcc/Si.upf) with NLCC, SHA-256
`39822757f53f36e3bf3bfb779356152a8d3f21199c7db9dd5a931e5d18c45282`.
The cell vectors in Å are (5.7,0,0), (0.3,5.5,0) and (0.2,0.1,5.3).
The three inequivalent Si sites are at (1.4,1.25,1.1), (3.2,2.45,2.1)
and (2.19,3.93,3.72) Å. The x twins displace site one by ±0.03 Å.
The xy twins transform x to x ± 0.01 y on sites and lattice alike.
Every geometry has a TS-off control. All use Γ, restricted PBE, 10 bands,
Fermi–Dirac width 0.02 Ry, cutoffs 12/48 Ry, 48³ FFT, no symmetry,
SCF threshold 1e−12 Ry and TS shell threshold 1e−8 Ha.

[pins.jsonl](pins.jsonl) preserves stock output lines with line numbers,
observer diagnostics and SHA-256 hashes of both outputs and both inputs.
Each TS_SITE row gives site index, effective volume and free volume in
Bohr³. TS_HA gives the explicit dispersion term in Hartree. For example,
QE 7.6 prints the following for ref-ts.

```text
!    total energy              =     -24.79134061 Ry
     Dispersion Correction     =      -0.01965318 Ry
TS_SITE    1    9.2599797387052490E+01    1.0540864771646729E+02
TS_SITE    2    9.2360476353475406E+01    1.0540864771646729E+02
TS_SITE    3    9.0666197814489834E+01    1.0540864771646729E+02
TS_HA    -9.8265896939739809E-03
```

Use a QE 7.6 installation with development archives and compatible
Fortran modules. The observer follows the standalone PW/src/pwscf.f90
sequence. A GNU linker wrapper prints public TS module data immediately
before calling the original forces routine. The linker uses --no-relax
because older linkers can misinterpret relocations in the GNU 15 archives.
Run from the repository root with QE on PATH and its libraries on the
loader path. Set QE_PREFIX to the installation and B to a fresh directory.

```bash
D="$PWD/tools/qe_oracle/inputs/pw-ts-dispersion"
cmake -S "$D/observer" -B "$B/observer" -DCMAKE_PREFIX_PATH="$QE_PREFIX" -DCMAKE_Fortran_COMPILER=mpifort
cmake --build "$B/observer" --parallel
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for input in "$D"/*.in; do
  for mode in stock observed; do
    dir="$B/$(basename "$input" .in)/$mode"
    mkdir -p "$dir"
    cp "$input" "$dir/case.in"
    cp regressions/pw/nlcc/Si.upf "$dir/"
    exe=pw.x
    if [ "$mode" = observed ]; then exe="$B/observer/pw_ts_observer"; fi
    (cd "$dir" && "$exe" -in case.in > case.out) &
  done
done
wait
python -m tools.qe_oracle.pin_ts_dispersion capture --decks "$D" --runs "$B" --output "$B/pins.jsonl"
```

Capture requires identical printed total energies, forces, stresses and
dispersion corrections from stock and observed binaries. The observer
reads VefftsvdW, vfree_pub and EtsvdW directly. The parser only converts
units and divides printed volumes for the ratios.

## Public replay and limits

For Python, run the [public client](replay.py) from the repository root
and pass the resulting records to the same checker as the C++ replay.

```bash
D=tools/qe_oracle/inputs/pw-ts-dispersion
python regressions/pw/ts-dispersion/replay.py PW "$D"/*.in | grep '^{"case"' > "$B/native.jsonl"
python regressions/pw/ts-dispersion/replay.py CudaPW "$D"/*.in | grep '^{"case"' > "$B/device.jsonl"
python -m tools.qe_oracle.pin_ts_dispersion check --pins regressions/pw/ts-dispersion/pins.jsonl --native "$B/device.jsonl" --cpu "$B/native.jsonl"
```

Link [cpu.cpp](cpu.cpp) against atomiverse as a C++20 executable. Run
`ts_replay "$D"/*.in | grep '^{"case"' > "$B/native.jsonl"`, then
`python -m tools.qe_oracle.pin_ts_dispersion check --pins regressions/pw/ts-dispersion/pins.jsonl --native "$B/native.jsonl"`.
The client checks independent PW::run and PW::forces solves with a
5e−14 density tolerance to resolve small force components. The two energies
must agree within 1e−9 Ha. Read stress and last_result on the same Frame.

| Observable | Total absolute limit | TS on minus off absolute limit |
| --- | ---: | ---: |
| Energy (Ha) | 1e−5 | 1e−7 |
| Each force (Ha/Bohr) | 1e−4 | 1e−6 |
| Each compression-positive stress (eV/Å³), xx yy zz xy xz yz | 2e−3 | 2e−5 |

The explicit TS energy limit is 1e−7 Ha. Each effective volume and
effective/free ratio must agree to 1e−5 relative. For FP64 device
comparisons require 1e−9 relative to CPU energy, each force and each virial,
with exact equality for zero references. Negative controls on xminus-ts
replace ratios by unity, suppress the SCF potential, omit the denominator
derivative, remove self images or reverse the TS xy virial. The displaced
cell resolves the shear sign better than the unperturbed cell.

## Method

QE Modules/tsvdw.f90 supplies tsvdw_initialize, Num1stDer, CubSplCoeff,
GetVdWParam, tsvdw_screen, tsvdw_veff, tsvdw_effqnts, tsvdw_energy,
tsvdw_wfforce and tsvdw_dveff. Integrate the odd Simpson prefix retaining
99% of the free third radial moment. Resample the clamped spline and its
slope on 5,000 intervals through the cutoff plus one Bohr. Use componentwise
fractional minimum images and cache the screened atom-grid incidences.

For atomic density a, S = Σ a, and q = r³a/S, integrate V = Ω Σ n q / Gr
on every second point from zero in each direction using valence density.
Set v = V/Vfree. The pair coefficient is vA vB times the mixed free C6.
Each radius scales by the cube root of v. Use the existing damped pair
kernel with steepness 20 and radius 0.94 (RA + RB). Visit disjoint faces
of successive cubic translation shells. Count each unordered pair once
and one of each ± self-image pair. For fully saturated shells cache the
unit-C6 sums of energy, force and virial. The face-height lower bound
(s − ½) min(h) must exceed the damping saturation distance for the current
radii before reuse. Storage estimates never limit shell convergence.

With p = ∂E/∂V including the radius response, U = Σ p q on the full grid.
PW/src/v_of_rho.f90 and electrons.f90 use Ry. Here the normalized FFT of U
enters the Hartree Hamiltonian and E − ∫ n U corrects the band energy.
At fixed p, ∂U/∂rA = [3 pA rA² aA + (pA rA³ − U) a′A]/S. Contract this
with n Ω/G on the full mesh. This includes cross-weight derivatives without
a dense volume Jacobian. The frozen normalized density cancels the volume
Jacobian under strain. QE tsvdw_energy excludes the direct self-image cell
derivative but retains self images in energy and volume response.
PW/src/forces.f90 removes the mean combined force. PW/src/stress.f90 uses
the negative cell derivative times the transposed cell divided by Ω.

For N atoms, G grid points, M screened incidences and L shells, the first
update costs O(G log G + M + N² L³). Cached saturated shells cost O(N²)
each on later sweeps. Geometry storage is O(G + M + N² L) for L cached shells.


## Device projection

For an active Davidson panel of width m, a round-robin schedule visits each
unordered column pair once per Jacobi sweep. Disjoint rotations commute.
The cooperative grid applies the right rotations to H and the Ritz vectors,
then the conjugate left rotations to H, giving H′ = U† H U. An odd panel
leaves one column idle per round. A sweep costs O(m³) work in O(m) rounds
and reuses the residual and overlap buffers for O(m) rotation parameters.
An O(m²) parallel scan of both off-diagonal triangles after each sweep
skips the next sweep only if every magnitude is below the same pivot
threshold used by the rotations. Such a sweep would leave H and the
Ritz vectors unchanged.
Ranking diagonal entries by value and column index costs O(m²) work and
selects the lowest bands without sorting the inactive padding.

## Device replay

Link [cuda.cu](cuda.cu) as a CUDA C++20 executable named `ts_cuda` against
the PW library. From the source root, with the CPU replay above in
`$B/native.jsonl`, run

```bash
D=tools/qe_oracle/inputs/pw-ts-dispersion
ts_cuda "$D"/*.in | grep '^{"case"' > "$B/device.jsonl"
python -m tools.qe_oracle.pin_ts_dispersion check \
  --pins regressions/pw/ts-dispersion/pins.jsonl \
  --native "$B/device.jsonl" --cpu "$B/native.jsonl"
```

The same component limit applies to explicit TS energy, volumes and ratios.
Stress and virial have identical relative errors at the same fixed cell.

The device screens periodic cutoff boxes in parallel and scans the flags
to compact each site's grid points. It sums the promolecule on the grid
and retains atom order for volumes and force response. A radix sort of
grid indices supplies the reverse traversal for U. Each warp reduces
contiguous contributions to the same destination before adding its partial
sum atomically. Long atom segments can span the entire launch. A device
reduction sums the pair energies before the scalar shell decision.
CUDA 12.4 or newer is required for the conditional graph. Grid points,
candidate points and triangular pairs must each fit a signed 32-bit count
(including the scan sentinel for candidates). Offsets use 64 bits.

Pair blocks split each
shell into image tiles. A conditional graph repeats until the shell energy
meets the tolerance. Each pair rechecks the face-height bound with its
current radii before reusing unit-C6 moments. The bounded cache stores
ten scalars per pair and cached shell. Uncached shells retain the full
image sum. The potential and its adjoint use the same compact points.
For C box candidates the setup costs O(C log N + G + N²) including
site lookup, with O(C + G + N²) temporary space.

### Device projection during the SCF solve

The Davidson projection uses the active leading block of the cuBLAS
product V†HV. A cyclic schedule pairs two-column panels, padding the
last pair with inactive columns as needed. Each pair computes three
matchings of its four local columns in shared memory. The six complex
Jacobi rotations define a unitary U for that pair. Blocks apply the
rotations to row and column strips of the remaining matrix, computing
U†HU and accumulating XU for the Ritz vectors X. Missing columns use
identity rotations. Every pair of columns meets at least once per sweep.
The sweep costs O(m³) for m active columns and uses O(m) rotation
scratch in addition to the projected matrices. Each off-diagonal entry
must fall below the smaller of 1e−14 and the band tolerance divided by
√m, bounding each column residual by the band tolerance.
