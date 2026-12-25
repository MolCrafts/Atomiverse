# Dissipative particle dynamics in reduced LJ units

## External dimer reference

Run `python tools/lammps_oracle/pin_dpd.py` with one rank of LAMMPS
20250722 (stable_22Jul2025, DPD-BASIC). The script fills
`tools/lammps_oracle/inputs/dpd/in.dimer` using the named rows in
`CASES`. Newton pair is on, velocities are communicated, the timestep
is 0.005, and extensive output is unnormalized. Each output line contains
PE, forces in tag order (xyz twice), volume, nktv2p, and the six
`compute pressure NULL virial` components (xx yy zz xy xz yz).
Multiply pressure by volume / nktv2p for the extensive virial.

```jsonl
{"scalar": [12.239641332662869, -12.54459314343183, -8.36306209562122, -4.18153104781061, 12.54459314343183, 8.36306209562122, 4.18153104781061, 1728.0, 1.0, 0.005444701885170067, 0.0024198675045200278, 0.0006049668761300069, 0.003629801256780042, 0.001814900628390021, 0.0012099337522600139]}
{"image": [8.32295610621075, -8.530323337533645, -5.68688222502243, -2.843441112511215, 8.530323337533645, 5.68688222502243, 2.843441112511215, 1728.0, 1.0, 0.0037023972819156484, 0.0016455099030736197, 0.0004113774757684049, 0.0024682648546104293, 0.0012341324273052146, 0.0008227549515368098]}
{"drag": [8.32295610621075, -8.908003698655811, -5.938669132437208, -2.969334566218604, 8.908003698655811, 5.938669132437208, 2.969334566218604, 1728.0, 1.0, 0.00386632104976381, 0.0017183649110061358, 0.00042959122775153443, 0.0025775473665092066, 0.0012887736832546033, 0.0008591824555030679]}
{"overlap": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1728.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
{"epsilon": [31.249999997499998, -24.999999999, 0.0, 0.0, 24.999999999, 0.0, 0.0, 1728.0, 1.0, 1.4467592592013889e-12, 0.0, 0.0, 0.0, 0.0, 0.0]}
{"cutoff": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1728.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
{"thermal": [12.239641332662869, -33.57149797307437, -22.380998648716247, -11.190499324358123, 33.57149797307437, 22.380998648716247, 11.190499324358123, 1728.0, 1.0, 0.014570962661924631, 0.0064759834052998426, 0.0016189958513249587, 0.00971397510794976, 0.00485698755397488, 0.0032379917026499213]}
```

## Observable and comparison

LAMMPS `src/DPD-BASIC/pair_dpd.cpp` (`PairDPD::settings`, `coeff`,
`init_one`, `init_style`, `compute`) and `src/random_mars.cpp`
(`RanMars::gaussian`) implement the thermostat of Groot and Warren,
J. Chem. Phys. 107, 4423 (1997), DOI 10.1063/1.474784. For ordinary pairs
with unit special weight, let d be the minimum image of ri − rj,
r = |d|, u = (vi − vj)·d/r and w = 1 − r/rc. Skip r < 1e-10 and r ≥ rc.
The conservative potential is a rc w²/2. The radial force is
a w − γ w² u + σ w θ/√dt with σ² = 2 γ kB T. Apply opposite forces along
d/r. The covering half list costs O(number of neighbor entries) per step.

Atomiverse draws −θ from a Box–Muller transform of two open-interval
uniforms derived from seed, step and sorted signed tags. This preserves
the normal law under pair reversal and row permutation. Setup draws at
step −1 relative to the stream origin. The energy virial uses only
d ⊗ (a w d/r). LAMMPS includes the thermostat in its mechanical virial.

Build `dimer.cpp` as a C++20 client linked to `atomiverse`. Its Evaluate
rows contain PE, tag-ordered forces and the extensive energy virial.
Use relative error ≤ 1e-8 per deterministic component and absolute error
≤ 1e-12 for exact zeros. Compare scalar, image, overlap, epsilon and cutoff
directly. For drag, subtract stationary forces from moving forces with
identical seed, step and tags. Compare this difference to the LAMMPS
drag minus image forces (zero temperature removes LAMMPS noise).
Compare drag and thermal energy and virial to image and scalar respectively.
The thermal force is one independent sample. The MD rows report PE,
positions and velocities in tag order after eight steps with the same integrator dt
and two constructor timesteps. Require identical results within each pair.
The periodic typed run starts at stream offset 17 with skin 0.01 to force
a neighbor rebuild. The scalar run uses offset zero and skin 0.3 to reuse
the list while velocities change. For FP64 backend comparisons use 1e-9 relative per component.

The public Python scalar check in `python/tests/test_pair_mirrors.py`
runs both row orders with tags 17 and 93 through Evaluate and MD. It
checks the closed-form energy and forces at γ = 0 and compares the
moving pair by tag at γ = 4.5. The C++ typed case uses the symmetric
cross amplitude 17. After the scalar MD run, the CUDA client also changes
the stream origin to 31 and compares eight more steps with a fresh
driver starting at 39. This checks that a cached graph and its initial
forces follow the new stream.

## Statistical protocol

Run the dimer client with `draws` for 65,536 fixed-geometry evaluations.
Run `python tools/lammps_oracle/pin_dpd_draws.py draws.dump` on one
rank of LAMMPS 20250722 to continue the thermal deck for 65,536 steps without an integrator,
sampling forces at steps 1 through 65,536. Project the first force on d/r,
subtract a w − γ w² u and divide by σ w/√dt. Require absolute mean and
absolute lag-one correlation ≤ 5/√n, absolute sample variance error
≤ 5√(2/(n−1)), and componentwise momentum residual ≤ 1e-12.
Independent LAMMPS and Atomiverse streams are compared statistically.
For the identical Atomiverse streams, compare energy, six forces and
six conservative virials at every draw in FP64. The integrated replay
passed all 65,536 draws at 1e-9 relative error per nonzero component.
At zero-based draw 25126 the thermostat nearly cancels the conservative
force. The shared FP64 force deposit retains the residual below one
fixed-point tick. `PairDpd.LaunchPreservesSmallForceAfterThermostatCancellation`
replays this draw through Evaluate with no absolute tolerance floor.

For `tools/lammps_oracle/inputs/dpd/in.bulk`, use 32 independent FCC
replicas with 256 unit masses, density 3, a = 25, γ = 4.5, rc = T = 1,
dt = 0.005 and zero center-of-mass motion. Replica i (0 through 31)
uses seeds 37291 + 101i (DPD) and 84391 + 107i (velocity). Discard
10,000 steps and average temperature with 765 degrees of freedom over
the next 40,000. Require the two-sided 99% Student interval over replica
means inside [0.98, 1.02] and the 99% Welch interval for the difference
of independent backend and LAMMPS means inside [−0.02, 0.02].

Reproduce the LAMMPS records in order with one rank per invocation.

```bash
for i in {0..31}; do python tools/lammps_oracle/pin_dpd_bulk.py "$i"; done
```

Build `bulk.cpp` like `dimer.cpp` and pass one replica index per invocation.
Atomiverse uses independent seeds 25981 + 137i for DPD and 1289 + 103i
for normal initial velocities with the center of mass removed. Each row
gives the index, sample mean and largest absolute momentum component
over the run. With unit masses, the observer computes
T = (Σ|v|² − |Σv|²/256)/765. A single CUDA block reduces the four sums
over 256 atoms using CUB. The device step gates accumulation, and only
the final statistics cross to the host. Both clients require 40,000 samples.
The LAMMPS rows give the index, sample mean and three final momentum
components. The LAMMPS 20250722 `fix sample` scalar at step 40000, extracted with
`sim.extract_fix("sample", 0, 0)` in replica order (four replicas per line),
is the external reference for the temperature comparison.

```text
1.0081149154189843 1.0031287216138682 0.9992423296344819 1.0015376409613341
1.0022926053695227 0.9994505191944978 1.0027540360042235 1.0048658135156874
1.0021460395892996 0.9978237258197734 1.0060855611639077 1.0025339998927618
1.0076918290518915 1.0062023628183654 0.9972954571995051 0.9975347863479236
1.003646713853051 1.0074200778665487 1.0108913282806276 1.0021694137384685
1.0007758092488794 0.9968592835896252 1.0019461393296991 1.0046911086460044
1.00450921067573 1.0018456322916491 0.999802712488661 0.9944223073584877
1.010192247994179 1.0018544951990642 1.0062628252228312 0.9995451463099447
```

For the single-GPU clients compile the same sources as CUDA C++20 with
`DPD_CUDA` defined. The packed neighbor tiles exchange stable tags and
types plus current velocities by warp shuffle. Both differences in the
projection are reversed together, preserving their dot product. Each
accepted pair updates both forces once. The six virial partials use only
the conservative factor. Work scales with the packed neighbor tiles
(32 × 32 candidates each), with one dense K² table for K types.
The setup draw uses the supplied step minus one. Graph replay reads
the device step for each subsequent draw. Compare MD rows by component
as well as the single-point rows, including the identical-seed thermal
force across Atomiverse backends.
