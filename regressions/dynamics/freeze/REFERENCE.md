# Frozen LJ walls under velocity Verlet

## External reference

LAMMPS 20250722 (`stable_22Jul2025`), one rank, periodic cubic box of side
10 in reduced LJ units. Run `python tools/lammps_oracle/pin_freeze.py`
with that LAMMPS Python module. The deck is
`tools/lammps_oracle/inputs/freeze/in.freeze`. Every pair uses
`lj/cut` with ε = σ = 1, shifted to zero at 2.5. The timestep is 0.002.

| Tags | LAMMPS type | Frame type | Mass | Role |
| --- | --- | --- | --- | --- |
| 1, 4 | 2 | 1 | 3.5 | frozen wall |
| 2, 3, 5 | 1 | 0 | 1.25 | mobile |

In the LAMMPS source under `src/`, `velocity.cpp` (`Velocity::set`) sets
the initial wall velocities to zero. In `fix_setforce.cpp`,
`FixSetForce::setup` calls `post_force` for the initial force evaluation.
Each projection zeroes the wall force after pair accumulation, preserving
the mobile forces, potential energy and pair virial. In `fix_nve.cpp`,
`FixNVE::initial_integrate` advances
\(v_{1/2}=v+F\Delta t/(2m)\) and \(x'=x+v_{1/2}\Delta t\).
After force recomputation and projection, `final_integrate` adds
\(F'\Delta t/(2m)\) to the half-step velocity. Thus zero wall velocity
and force imply stationary walls at every step.

`fix setforce` does not subtract degrees of freedom. The deck uses
`compute mobile_temp mobile temp` (`compute_temp.cpp`,
`ComputeTemp::dof_compute` and `compute_scalar`). With three mobile atoms
and the default center-of-mass deduction, \(N_f=3(5-2)-3=6\) and
\(T=2K/N_f\). The walls contribute no kinetic energy.
`compute pv all pressure NULL virial` excludes kinetic stress.
Multiply each pressure component by volume divided by `nktv2p` to get
the extensive configurational virial.

## Public comparison

Link `client.cpp` against `atomiverse` with C++20 and MD enabled.
Compile it as CUDA C++20 for both backends. Run
`freeze_client cpu` and `freeze_client cuda`. Standard error reports wall
time for the last 90 steps, including the return to the host.
The client attaches `FixFreeze{1}` via
`MD::set_observer`, requests sorting on every CPU neighbor rebuild and checks
that the CPU row order changes. It runs 0, 1, 9 and 90 steps on the same
Frame. A separate zero-step run reads the global and mobile group
`FixCSVR::n_dof()` without thermostat rescaling. Both must equal six.
The Langevin check compares unprojected setup forces with and without
noise, then requires exact wall projection at setup and after a step.
It does not enter the deterministic pin.

On CUDA the device gathers the primary coordinates and any mixed-precision
corrections into a compact snapshot indexed by sorted wall tags. After drift,
each selected row finds its original slot by binary search and copies back
the stored components exactly. Geometry and velocity edits between segments
apply the same projection before force preparation. For N owned rows and W
wall atoms this uses O(W) persistent storage and O(N + W log W) work per
step. Force and final velocity projection need only the type, so each is a
linear scan. As in the deck, projecting after accumulation leaves pair
energy and virial intact.

The CPU test `FixFreeze.LaunchPostIntegrateRestoresByTagAfterPermutation`
and CUDA test `FixFreeze.LaunchRestoresReorderedRowsLikeCpu`
check a stronger analytic condition. After arbitrary drift and a row
permutation, the frozen position is the build-time position for that tag
and the velocity is zero. The projection leaves mobile rows unchanged.

Compare JSON records by step. Each array contains total potential energy,
total kinetic energy, mobile temperature, then three blocks of 15 values
(positions, velocities, forces, each xyz in ascending tag order), then
the six virials (xx, yy, zz, xy, xz, yz). Require exact initial wall
positions and exact zero wall forces and velocities. For every other
nonzero reference use componentwise relative error at most 1e-8 against
LAMMPS and 1e-9 for FP64 backend comparisons against CPU. Other zero
references allow 1e-12 absolute error. Reject nonfinite values.

## Printed LAMMPS values

```jsonl
{"freeze/0": [-1.8312852450728911, 0.042374999999999996, 0.014124999999999999, 5.75, 4.5, 5.25, 4.6, 4.1, 4.8, 4.2, 5.5, 4.1, 3.0, 3.75, 3.5, 3.2, 4.2, 4.85, 0.0, 0.0, 0.0, 0.13, -0.07, 0.03, -0.08, 0.11, -0.12, 0.0, 0.0, 0.0, -0.05, -0.04, 0.09, 0.0, 0.0, 0.0, 0.06518063981614053, 1.4304460007881272, 0.4336562338238652, 0.004209939512177241, -1.0262657498638945, 0.5018148415163493, 0.0, 0.0, 0.0, 1.6391269302085065, -0.3136763717180423, -1.587229285523322, -5.243501464919635, -1.9208118912599075, -2.7373985598147086, -0.7814853002556061, -1.3148882682568104, -0.30978939538170014]}
{"freeze/1": [-1.830371653709231, 0.0414614024718502, 0.013820467490616732, 5.75, 4.5, 5.25, 4.600260104289023, 4.0998622887136005, 4.800060693849974, 4.199840006735903, 5.5002183579748, 4.099760802903746, 3.0, 3.75, 3.5, 3.1999026226030884, 4.199919498117805, 4.850177460433143, 0.0, 0.0, 0.0, 0.13010680008787617, -0.0677119522348802, 0.030694738557601724, -0.07999327284656041, 0.10835939439717246, -0.11919775977952618, 0.0, 0.0, 0.0, -0.047379148845201745, -0.040501789148362735, 0.08746097652368995, 0.0, 0.0, 0.0, 0.06831947002905858, 1.4296137056116285, 0.43476696317829144, 0.004199002287321077, -1.0244912536705237, 0.5009854340759095, 0.0, 0.0, 0.0, 1.6369370132893195, -0.31356006373537343, -1.5865500598642288, -5.240858113565751, -1.9188645917281721, -2.7364385607573136, -0.7820184986006407, -1.31461324783107, -0.3105956078278554]}
{"freeze/10": [-1.8234950267610204, 0.0345847252256392, 0.011528241741879733, 5.75, 4.5, 5.25, 4.602612054739816, 4.098828443285033, 4.800669955179238, 4.1984006684024875, 5.502036705385944, 4.097679867654359, 3.0, 3.75, 3.5, 3.1992611358892713, 4.19914987733639, 4.85154638317701, 0.0, 0.0, 0.0, 0.13128722019944544, -0.047177005510668744, 0.03702385359882534, -0.07993338926563798, 0.09371546083254037, -0.11203404197556716, 0.0, 0.0, 0.0, -0.02394230095163179, -0.04500862741521065, 0.06465461617296787, 0.0, 0.0, 0.0, 0.09523668388342554, 1.422600655467684, 0.4440752394656702, 0.004125551282971152, -1.0097474528577268, 0.4941636944807906, 0.0, 0.0, 0.0, 1.61857690299657, -0.3123391948727911, -1.5812373319121666, -5.219659931472657, -1.902595157865796, -2.7290792655550935, -0.7870445260304364, -1.3131952133978666, -0.31733241169591864]}
{"freeze/100": [-1.8796578931593233, 0.09074744632711715, 0.030249148775705715, 5.75, 4.5, 5.25, 4.628349339933968, 4.10855402677224, 4.813341383978882, 4.184068793089501, 5.506200032292637, 4.0837588809790235, 3.0, 3.75, 3.5, 3.2154196139455924, 4.187088811667401, 4.842733576392614, 0.0, 0.0, 0.0, 0.15818685989705705, 0.15426458760456102, 0.10446602703738032, -0.07926698657763478, -0.04642539265954048, -0.0429470604233834, 0.0, 0.0, 0.0, 0.20183645822358637, -0.08834743978738503, -0.16320499213133155, 0.0, 0.0, 0.0, 0.24022330380986334, 1.3801969698302332, 0.4722723544994613, 0.005922275042843664, -0.9661180203029339, 0.4812403416269784, 0.0, 0.0, 0.0, 1.5486187701353127, -0.2847805145421023, -1.6074091494924299, -5.227606116283378, -1.8428453772318627, -2.7758731599960287, -0.8518701876412322, -1.3940035290086215, -0.33897712919383105]}
```
