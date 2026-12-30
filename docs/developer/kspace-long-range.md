# KSpace long-range electrostatics

How `CoulLong` and a reciprocal style (`KSpaceEwald`, `KSpacePME`, `KSpacePPPM`) work
together: pairing, stress, a changing cell, and MPI. The text is about the CPU unless it says
CUDA.

## Layout

| Layer | Path | Owns |
|---|---|---|
| Reciprocal solvers + their math | `include/atomiverse/cpu/longrange/`, `src/cpu/longrange/` | `KSpaceEwald` / `KSpacePME` (complex c2c SPME) / **`KSpacePPPM` (real brick + r2c/c2r, Hockney–Eastwood ik G(k), centred stencil)**, together with `EwaldSum` and the PME B-spline / moduli / influence helpers; the PPPM stencil, G(k) and mesh-size laws both backends call are `core/pppm_ik.h` |
| CUDA counterpart | `include/atomiverse/cuda/longrange/`, `src/cuda/longrange/` | the same split on device (cuFFT); single-GPU only |
| Build flag | `ATV_BUILD_KSPACE` | Gates FFTW3 / mesh reciprocal |
| Tests | `tests/cpu/longrange/` | `test_ewald_sum.cpp`, `test_pme_spline.cpp`, `test_pme_influence.cpp` for the math; `test_ewald.cpp`, `test_pme.cpp`, `test_pppm.cpp` for the styles |
| Accuracy → (α, mesh) | `core/pppm_accuracy.h`, `src/core/pppm_accuracy.cpp` | mesh size and Ewald parameter from a relative or absolute RMS force target (ik error estimate of Hockney and Eastwood), used by `cpu::KSpacePPPM::from_accuracy`, `cuda::KSpacePPPM::from_accuracy` and Python `KSpacePPPM.from_accuracy`; gate `tests/core/test_pppm_accuracy.cpp` (reference values) |

A backend does not reach into another backend's `longrange/`. References:
Ewald 1921 (DOI: 10.1002/andp.19213690304); Essmann et al. 1995
(DOI: 10.1063/1.470117).

## Selecting a PPPM split

`PppmAccuracyRequest::kind` defaults to `PppmAccuracyKind::relative`.
The selector converts a relative fraction to a force once with
`UnitSystem::two_charge_force()`. With `PppmAccuracyKind::absolute` it uses
the supplied force directly. Both paths use the dielectric-scaled Coulomb
constant in \(Q = k_e \sum_i q_i^2\).

For cutoff \(R\), atom count \(N\) and volume \(V\), the real-space RMS
estimate is \(B = 2 Q \exp(-\alpha^2 R^2)/\sqrt{N R V}\). The initial split
sets the scale for the Deserno–Holm ik mesh search. Each count rounds up
to a product of powers of 2, 3 and 5 and spans at least order plus one
points. At fixed counts the selector balances \(B\) against the RMS of
the three axis estimates \(K\) unless the caller supplied α. An explicit
mesh skips the search. The reported estimate \(\sqrt{B^2+K^2}\) omits a
table term because the screened pair uses analytic erfc. No FFT or MD
step is needed to select the parameters.

## Pairing (fail closed)

Real-space and reciprocal-space halves are ordinary components that implement
`LongRangeParticipant` and declare:

| Field | Meaning |
|---|---|
| `role` | `RealSpace` (`CoulLong`) or `ReciprocalSpace` (`KSpaceEwald` / `KSpacePME` / `KSpacePPPM`) |
| `alpha` | Ewald splitting α (1/Å) — **must match** between the pair |
| cutoff / accuracy | cold metadata only |

`Driver` validation at `build()` accepts **exactly one** real-space plus
**exactly one** reciprocal partner with matching `alpha`. Missing, duplicate,
or mismatched partners throw before launch with component names and α values.
There is no short-range or energy-only fallback.

NPT / any component with `requires_system_stress()` further needs the
reciprocal style to **write** its complete stress into the system meta.

## Stress (system virial)

Stress is the **system** 6-component virial in `frame.meta` under key
`"stress"` (`f.meta.get(kStress)`), Voigt order xx,yy,zz,xy,xz,yz, units eV
(force·distance). It is **not** a per-atom column.

- Real-space: `CoulLong` accumulates pair virial `r·F`.
- Reciprocal: Ewald and PME write the influence-function geometric factor
  `V_ab = ug · (δ_ab + vt · k_a k_b)` (m-space form for PME).
- Kinetic: MD's `KineticEnergy` (end_of_step) → `kStressKinetic`.
- Barostat pressure: `P = tr(σ_virial + σ_kinetic) / (3V)`, positive compressive.

## Cell refresh vs capacity rebuild

`KSpace` owns a lifecycle ledger (`lifecycle_stats()`):

| Event | When | Cost |
|---|---|---|
| `builds` | first `build()` | allocate atom/grid scratch, create FFT plans (PME) |
| `cell_refreshes` | Box identity or revision changes, **same** FFT/grid shape | update reciprocal basis / influence; overwrite persistent spline scratch (`fill`, not re-`assign`) |
| `capacity_rebuilds` | atom capacity growth **or** FFT mesh dimensions change | replan FFT, reallocate grid |

Caches key on `(Box*, revision)`. Replica frames with equal revisions but
distinct Box identities still refresh.

Unit tests: `KSpacePME.LaunchKeepsMemoryOnStableGridRefresh` and
`KSpacePME.LaunchSeparatesCellRefreshFromCapacityRebuild`.

## MPI: PME vs PPPM FFT

| Style | Multi-rank (default) | Optional / debug |
|---|---|---|
| **PME** | Replicated-grid: `MPI_Allreduce` full charge mesh; rank-0 FFT; `MPI_Bcast` potential | — |
| **PPPM** | **Brick arm**: per-rank brick + mesh reverse/forward ghost plans + pencil FFT (`PencilFft`: 1-D FFTW transforms on pencils along z, y, x, joined by point-to-point remap plans; r2c, so the spectrum is the half spectrum). Every rank holds pencils; `KSpacePPPM{…, fft_ranks}` confines them to cart ranks `[0, fft_ranks)` (subgroup arm). No FFTW-MPI and no derived communicator. Each rank banks its own share of the reciprocal energy and virial. Selection: `pppm_select_mesh_arm`. Tests: the suites `PencilFft` and `KSpacePPPM` of `tests/mpi/longrange/`. | `ATV_PPPM_BRICK=1` forces the world brick arm; `ATV_PPPM_ALLREDUCE=1` forces the replicated arm (dens_full Allreduce, every rank runs the serial FFT). Both are debug/compare paths. |

Self-energy partitions over owned atoms. The reciprocal energy and virial
are banked as per-rank shares on the PPPM brick arms and on rank 0 on the
replicated arms; the net-charge term is on rank 0. `Reduce` all-reduces
frame energy/stress.

The brick's ghost extents allow for half the neighbor skin: an owned atom may sit half the neighbor skin outside
its subdomain until the next exchange. The skin is the active
`NeighborProvider::validated_skin()`, which the Runtime publishes as
`Context::md.neighbor_skin` with the provider's views; the extents (and the
grid plans) are re-derived when the mesh, the processor grid or the skin
changes. Drift beyond that throws. CUDA PPPM runs on one device with a
replicated mesh and wraps each atom, so it has no such bound.

The halo reaches as many ranks along an axis as `cutoff + skin` needs (`Halo::derive_hops`).

## Atom spatial sort

Order: **exchange → sort → borders**.

The Runtime sorts the owned atoms inside the rebuild, on any number of ranks, before the ghost
rows are created (`Runtime::comm_rebuild_`).

After a successful reorder, `notify_sorted` bumps `neighbor_generation`
so that `BondedTupleCache` looks up the rows of the tags again.

Cadence: first sort after `nfreq` steps (default 1000), not on step 0.

## Build

Build with `-DATV_BUILD_KSPACE=ON` (FFTW3). MPI tests also need `-DATV_USE_MPI=ON`.
