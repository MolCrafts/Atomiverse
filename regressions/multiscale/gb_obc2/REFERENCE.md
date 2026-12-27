# OBC-II and ACE in a single-point evaluation

## External observations

OpenMM 8.6.1.dev-b399af4, revision
`b399af4725573963b46d6c1083fdcf7a37615857`, double precision Reference
platform, `GBSAOBCForce`. From the repository root run

```sh
python tools/openmm_oracle/pin_gb_obc2.py tools/openmm_oracle/inputs/gb_obc2.json --platform Reference > regressions/multiscale/gb_obc2/openmm.jsonl
```

The deck gives type rows [intrinsic radius, screening factor] and particle
rows [type, charge, x, y, z] in nm and elementary charges. Dielectrics are
1 and 78.3, and surface tension is 2.25936 kJ/mol/nm². Each JSON line
contains the source version, case name and round-trip binary64 values.
Lines 1–2 are isolated charged and neutral particles, 3–5 cover containment,
partial overlap with a bond, and separation, 6 includes a neutral screening
site, 7–8 straddle the 0.6 nm cutoff, and 9 crosses a periodic face. Lines
10–12 test 31, 32 and 33 atoms. The zero-stiffness bond adds no energy.
The GB pair still participates. Line 13 places a pair at the 0.1 nm cutoff
in a 0.2 nm periodic cube with a 0.05 nm neighbor skin. The larger sphere
contains the smaller screening sphere, so only one directed screening term
contributes. Particle zero is at the larger x coordinate so the OpenMM
Reference tie direction agrees with the nearest-even box convention.

Each record gives total, polar (zero surface tension) and ACE (zero charges)
energies in kJ/mol and Cartesian forces in kJ/mol/nm. With each atom in turn
carrying the sole unit charge and ACE disabled, the printed probe energy
is K/(2B). All atoms still screen. The isolated ion has B = 0.111 nm and
energy −617.842605588964 kJ/mol, giving K = −137.16105844075003 kJ nm/mol.
Each reported radius is K divided by twice the corresponding probe energy.
The extensive compression-positive virial is Σ (xᵢ − x₀) ⊗ Fᵢ in
xx, yy, zz, xy, xz, yz order, in kJ/mol. All cases admit one consistent
unwrapping around particle zero, so this is the negative derivative of the
energy under homogeneous strain without a cutoff crossing. At the half-box
tie the reported virial uses the selected image directly, since the energy
has no two-sided strain derivative there.

## Public comparison

Add this target to an external CMake project include during configuration
with POTENTIALS, NEIGHBOR and EVALUATE enabled and double storage and work.

```cmake
add_executable(gb_client "${CMAKE_SOURCE_DIR}/regressions/multiscale/gb_obc2/evaluate.cpp")
target_link_libraries(gb_client PRIVATE atomiverse)
target_compile_features(gb_client PRIVATE cxx_std_20)
```

```sh
cmake --build "$BUILD" --target gb_client
ATV_LOG_LEVEL=error python3 regressions/multiscale/gb_obc2/compare.py "$BUILD/gb_client"
```

The client uses `real` units (Å, kcal/mol, e) and scales both relative
permittivities by K_run/K_Reference after converting K_run to kJ nm/mol.
This preserves the dielectric ratio and matches the prefactor exactly.
It reverses tag order and, for the three larger cases, primes the list with
a displaced atom and changed charge before restoring the deck.
Output order is total, polar and ACE energies, radii, forces and virial.
Compare every component at 1e−8 relative against OpenMM, 1e−9 relative
for a double-precision backend against CPU, and 1e−10 absolute for
analytical zeros in the stated OpenMM units.

### Python replay

With the matching double-precision Python package and molpy installed,
run both row orders from the repository root. The executable uses the
Python interpreter on PATH.

```sh
d=regressions/multiscale/gb_obc2
ATV_LOG_LEVEL=error python "$d/compare.py" "$d/evaluate_python.py"
GB_PERMUTE=1 ATV_LOG_LEVEL=error python "$d/compare.py" "$d/evaluate_python.py"
```

Each run checks 13 systems in total, polar-only and ACE-only channels
with the same pins and bounds. The client reconstructs the input by tag
after priming, then orders forces by Frame tag and radii by `radius_tags`.
It converts the extensive `stress` components from kcal/mol to kJ/mol.

For CUDA Python, compare both orders with the same Reference bounds and
with FP64 CPU at 1e-9 relative per component. Only analytical zeros use
1e-10 absolute. The last command alternates CPU and CUDA single points
on the same lattice without requiring an OpenMM installation.

```sh
d=regressions/multiscale/gb_obc2
python "$d/compare.py" "$d/evaluate_python.py" --device cuda
GB_PERMUTE=1 python "$d/compare.py" "$d/evaluate_python.py" --device cuda
python "$d/repeated_evaluate.py" --device cuda
OMP_NUM_THREADS=8 python benchmarks/compare/gb-obc2/compare.py --cuda
```

With OpenMM installed, choose either timing input from the repository root.

```sh
OMP_NUM_THREADS=8 python benchmarks/compare/gb-obc2/compare.py
OMP_NUM_THREADS=8 python benchmarks/compare/gb-obc2/compare.py --system villin
```

The default is the periodic `md.gb-obc2-cpu` lattice with 37 sites per side.
The second command replicates OpenMM's solvated Villin `test.pdb` twice
along each axis. Amber99SB and TIP3P supply charges only. Both engines
evaluate just OBC-II with ACE using the same element radii and scales.
Both inputs use a 10 Å cutoff and Atomiverse uses a 0.5 Å skin. After one
warmup, five alternating single points move even and odd type IDs in
opposite directions by 0.0037 Å per step along x. Each measurement
includes energy and force retrieval. Input preparation and the separate
Reference radius probes are outside the timer. OpenMM's CPU platform
uses approximate arithmetic, so use the Reference replay for accuracy.

## Algorithm

See OpenMM at the revision above, `openmmapi/src/GBSAOBCForce.cpp` for
defaults and `platforms/reference/src/ReferenceKernels.cpp`,
`ReferenceCalcGBSAOBCForceKernel::initialize` for the OBC-II choice.
Under `platforms/reference/src/SimTKReference/`, `ObcParameters.cpp`
sets the coefficients and `ReferenceObc.cpp` implements
`computeBornRadii`, `computeAceNonPolarForce` and `computeBornEnergyForces`.

1. With a = R − 0.009 and b = sa, each directed pair contributes zero
   for aᵢ ≥ r + bⱼ. Otherwise L = 1/max(aᵢ, |r − bⱼ|), U = 1/(r + bⱼ).
   Sum (L − U)/2 + [(bⱼ² − r²)(L² − U²) + 2 log(U/L)]/(8r), adding
   1/aᵢ − L for aᵢ < bⱼ − r. Multiply by aᵢ to get ψ.
   With t = tanh(ψ − 0.8ψ² + 4.85ψ³), B = 1/(1/a − t/R).
2. Sum Kq²/(2B) and 4πγ(R + 0.14)²(R/B)⁶ per atom. Each unordered pair
   adds Kqᵢqⱼ(1/f − 1/rc), with 1/rc zero without a cutoff,
   A = BᵢBⱼ and f² = r² + A exp(−r²/(4A)). Accumulate direct forces
   and derivatives in B, including −6 times the ACE energy divided by B.
3. Multiply each energy derivative by B²a(1−t²)(1−1.6ψ+14.55ψ²)/R.
   Each directed term contributes this product times
   [(1+bⱼ²/r²)(L²−U²)/8 + log(U/L)/(4r²)] along the outward unit vector.
   Moving integration limits cancel. Add both directions and scatter opposite
   forces. The virial uses the same pair displacement and forces.

The three passes visit half-list pairs or stream the upper triangle.
At the cutoff, opposite periodic images can both appear. Keep the displacement
aligned with Box::min_image of the owned coordinates, matching CUDA. The existing
tag index maps image endpoints to owned accumulators on the single rank.
Thread slots reduce in index order. For P candidate pairs, N atoms and T
threads the work is O(P + NT) and auxiliary storage is O(NT), excluding
the neighbor list. Geometry is recomputed without storing a pair tape.

### CUDA comparison

With the CUDA backend enabled, compile the same client as CUDA C++20.
Add these commands alongside the CPU target above.

```cmake
configure_file("${CMAKE_SOURCE_DIR}/regressions/multiscale/gb_obc2/evaluate.cpp"
               "${CMAKE_BINARY_DIR}/gb_gpu.cu" COPYONLY)
add_executable(gb_gpu "${CMAKE_BINARY_DIR}/gb_gpu.cu")
target_compile_definitions(gb_gpu PRIVATE GB_CUDA)
target_link_libraries(gb_gpu PRIVATE atomiverse)
set_target_properties(gb_gpu PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
```

Run the same comparison with `"$BUILD/gb_gpu"`. Match the printed arrays
by case and channel against the CPU run at the tighter tolerance above.

A warp owns 32 slots. For each adjacent cluster, lanes broadcast coordinates
and parameters in turn. The full CSR precedes topology filtering, so the
walk ignores the exclusion masks and checks distinct live rows and current
distances on every pass. Only periodic mode applies minimum images. Without
a cutoff the row visits all clusters implicitly.

The first pass computes B and its derivative. The second saves direct
forces and replaces the derivative with Hᵢ = (∂E/∂Bᵢ)(∂Bᵢ/∂sumᵢ). The
third adds both directed screening derivatives using Hᵢ and Hⱼ, then writes
each owner's combined force once. Each owner needs a full force and radius
gradient. Both walks count a distinct pair twice across owners, so only its
energy and virial receive half weight. Self and surface energies occur once.
Each block reduces its contributions and adds them atomically to the
device scalars. After the polar pass completes, one thread in the chain
pass adds the sum of the polar and ACE channels to the Frame energy.
For M directed cluster entries, work is O(N + 32² M) with O(N) scratch
beyond the list and type table. Without a cutoff M = ⌈N/32⌉².

## Repeated evaluations on molpy frames

With the Python extension and molpy installed, run from the repository root

```sh
python regressions/multiscale/gb_obc2/repeated_evaluate.py
python regressions/multiscale/gb_obc2/repeated_evaluate.py --device cuda
```

The script uses the same OpenMM deck, pins, dielectric calibration and
real units as the C++ client. Each pin is checked on a fresh frame and
twice in shuffled order on one frame. For multiple particles a third
call cycles the input rows on the same driver, remapping bond indices.
The CUDA replay checks every result against the corresponding CPU call
at 1e-9 relative in FP64. Each output vector lists total, polar and ACE
energies, particle-ordered radii and Cartesian forces, then the virial. For the 31, 32 and 33 atom clusters,
the first pass changes one charge and moves its atom by 1 Å. The script
restores both by tag before the two comparisons. Each CPU cluster must show
a nonidentity internal permutation through `radius_tags`. CUDA scatters
radii back to owned rows. The unit test
`GbObc1.LaunchScattersPartialClusterToOwnedRows` checks the shared walk
against a nonidentity `cl_orig_index` for 33 atoms. This tile permutation
leaves the owned rows intact. To exercise a physical reorder independently,
`MolpyExchange.ToMolpyRestoresOwnedRowsBeforeWritingResults` and
`Backend.RetrievePreservesHostIdentityAcrossOwnedPermutation` cycle three
device rows and check the result against the original host order. The
backend refreshes device identity before accepting further row edits.

OpenMM particle indices are persistent. Particle i has tag 17 + 7i in
this replay. For each input row the engine finds the owned row with the
same tag and gathers migrating fields before writing results. This costs
one linear tag scan for unchanged order and an expected linear lookup
and gather for a permutation. The original type, species, mass and bond
endpoints keep their meaning. The replay checks identity exactly after
each call and verifies that swapping two different types at fixed tags
fails the check.

Total, polar and ACE energies, Born radii, every Cartesian force and all
six virial components must be finite and agree to 1e-8 relative, with
1e-10 absolute only for zero references. Multiply kcal/mol by 4.184 and
kcal/mol/Å by 41.84. Divide radii in Å by ten. The bulk timing client
in `benchmarks/compare/gb-obc2/compare.py` uses the OpenMM CPU platform
with float GBSA buffers. Its wrapped force moments measure reduction
work only. The periodic virial check uses the image-consistent Reference
pins above.
