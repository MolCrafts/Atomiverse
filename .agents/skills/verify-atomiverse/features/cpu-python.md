# CPU Python replays

Check [prerequisites](public-api-prerequisites.md) first. Use the [backend lookup](#backend-lookup)
at the product revision under test for CPU and CUDA state, scope and live rows. A C++ row
alone cannot establish Python coverage. Unless a row cites paired evidence, the Python replay covers CPU only.
Deferred Python work uses the ledger
key `cuda-<slug>`.

Use the product worktree as the working directory in the testbox job.
Use the item's CPU build with Python enabled and its existing domain flags.
Run the clients with `/opt/atv-venv/bin/python -B` and the matching extension
in `src/atomiverse` of a scratch copy of the entire `python/` tree. Put the copy's `src` and then
the main checkout's `.tack/deps/python` on PYTHONPATH. Check the import
paths before replay. Run pytest on the copied tests. If the selection includes
the SQM monomer in `test_semiempirical.py`, link the product's `tools/sqm_oracle`
at `tools/sqm_oracle` beside the copied `python/` directory. The test resolves
the fixture relative to its own path. The [wheel smoke
check](../SKILL.md#launch) can load an older API.

## Landed on dev

Paths in the client column start at `regressions/` unless marked pytest.
For each slug, the last column is relative to
`/mdata/lijichen/molcrafts/atv-wt/.tack-autodev-evidence/atomiverse-capability/<slug>/final/`.
If archived, read the member from `<slug>.tar.gz`.

| Slug and catalogue ID | CPU entry point and client | Reference and evidence |
| --- | --- | --- |
| rhf-cis-python · `excited-states.rhf.cis` | After RHF convergence, call `TDA(rhf).run(k, channel)`. Pipe `scf/tddft/cis/cis.py` into the same directory's `check.py` with pipefail enabled. | PySCF 2.15.1, four spectra. See `commands.jsonl` and `drive2.log`. |
| hf-stability-python · `hf.stability` | `Stability(rhf).run()` after `rhf.run(frame)`. Run `scf/rhf/check_stability.py` for the real internal and external modes. | PySCF 2.15.1, five fixtures. See `results.jsonl`. |
| hf-spin-python · `hf.spin_square` | Read `UHF.spin_square()` or `UKS.spin_square()` after convergence. Run pytest `tests/test_scf.py::TestSpinSquare`. The diagnostic uses the cached determinant. | PySCF 2.15.1, eight pins. See `confirm-08b018217.jsonl`. |
| rks-tddft-python · `excited-states.rks-tddft` | Run `scf/tddft/rks-tddft.py` for `TDDFT(mf).run(n, channel)` after RKS. TDA changes the spectrum. | PySCF 2.15.1, PBE and B3LYP. See `confirm-0a4adaf6c.jsonl`. |
| selected-ci-python · `post-hf.selected-ci.energy` | `SelectedCI(rhf, select_cutoff=..., ci_coeff_cutoff=...).run(frame)`. Follow `scf/selected-ci/REFERENCE.md` to feed native `SCI` records from `check.cpp` to `replay.py` on stdin. | PySCF 2.15.1, 18 cases. See `confirm-f119b376.jsonl`. |
| widom-python · `sampling.widom.snapshot` | `Widom.sample(frame)` in `mc/metropolis/widom_snapshot.py`. Check exact attempt counts and the wrong-diameter control. | Analytic free volume, 500,000 trials. See `confirm-7cd19a805.jsonl`. |
| damped-coulomb-python · `forcefield.coulomb.dsf`, `forcefield.coulomb.wolf` | `PairCoulDSF` and `PairCoulWolf` through Evaluate and zero-step MD. Run `forcefield/damped-coulomb/replay.py`. Preserve its tag-based bond remapping after sorting. | LAMMPS 20250722, 68 cases. See `confirm.jsonl`. |
| charging-work-python · [electrode observables](../../../../docs/roadmap/electrodes.md) | No dedicated catalogue ID at `fcff6e792`. Attach `ChargingWork(electrode_types, potential_V)` with `set_evaluator`. Run pytest `tests/test_charging_work.py` for Evaluate and MD. | MetalWalls equation (6), three energies. See `confirmed.jsonl`. |
| fr-cg-python · `optimization.fr-cg-python` | Use `Minimize.set_optimizer(CG(alpha, fixed_fletcher_reeves=True))` on a fixed cell. Run `minimizer/fr-cg/replay.py`. | OpenMM and analytic directions, ten records. See `confirm.jsonl`. |
| adc-ip-python · `excited-states.ip-adc2`, `excited-states.cvs-ip-adc2` | After `rhf.run(frame)`, use `ADC(rhf).ip_adc2(n)` or `cvs_ip_adc2(core_count, n)`. Run `scf/adc/ip_adc2.py`. The catalogue also covers native CUDA roots. | PySCF 2.15.1, six cases including 114 formaldehyde roots. See `compare.stdout` and `verify-pyscf.jsonl`. |
| efield-force-continuation · [Oscillating E-field](../../../../docs/roadmap/molecular-dynamics.md) | No dedicated catalogue ID. Attach `FixOscillatingEfield` with local `MD.set_evaluator`. Run pytest `tests/test_md_oscillating_efield.py`. Keep the driver and charged Frame across edits. The integrator sets the timestep. | LAMMPS 20250722 via `md/electric-fields/continuation.cpp`. See `confirm.jsonl`. The older CUDA replay covers native trajectories only. |
| wb97m-python · `dft.rks.energy`, `dft.rks.gradient`, `dft.uks.energy`, `dft.uks.gradient` | Set `xc="WB97M"` on molecular RKS or UKS and call `run(frame)` and `forces(frame)`. Select the `wb97m.def2tzvppd` rows in `benchmarks/scf/bench_rks.py` and `bench_uks.py` from the product root. Exclude VV10 and dispersion. | PySCF 2.15.1, water and peroxide with their cations. See `confirm-c0ee24d1a.jsonl`. |
| pimd · `md.pimd` | Run `path/pimd/check_harmonic.py` for `atomiverse.path.Pimd.run(frame, 2)`. Use equal masses and free or harmonic motion. | Four closed forms, 4,096 draws each. See `confirm.jsonl`. |
| resp · `resp` | Run `scf/properties/resp/replay.py` for `atomiverse.scf.RESPCharges.fit_potential`. Supply the archived ESP samples and match the hydrogen exemption. | AmberTools 26.0, six single-stage fits. See `confirm-a45d2d2c.jsonl`. |
| virtual-sites-force-order · `md.virtual-sites` | Run `md/virtual-sites-force-order/replay.py`. Register `VirtualSites` with `MD.set_observer`, the field with `on("post_force").add` and the wall as an observer. Check parent forces after redistribution. | LAMMPS 20250722 and virtual work in `confirm.jsonl`. The catalogue's CUDA snapshots cover site mechanics only. |
| gb-obc2-python · `multiscale.gb-obc2` | From `multiscale/gb_obc2/`, run `python3 -B compare.py ./evaluate_python.py` with the staged interpreter first on PATH. The executable reads the comparator's stdin and uses `Evaluate(units="real").set_evaluator(gb)` with `GbObc2`. | OpenMM Reference, 13 systems and three energy channels in `confirm.jsonl`. See the [native comparison](README.md#paired-field-solvent-and-electronic-structure-runs) for CUDA. |
| qeq-population · `multiscale.qeq-population` | Run `multiscale/qeq_population/check.py`. Set each force-field type with `QEq.set_type`, then call `run(frame, units="metal")` at fixed geometry. Check total charge and constrained energy. | Analytic pairs and LAMMPS 20250722 step zero in `confirm-2469ebdf2.jsonl`. |
| angle-charmm · `forcefield.angle-charmm` | Run `forcefield/angle-charmm/proof.py`. Pass radians and the Urey–Bradley spring and distance arrays to `atomiverse.potentials.angle.Charmm`. Use Evaluate and zero-step MD. | Nine LAMMPS 20250722 cases and the omitted-spring control in `confirm-7ff371f91.jsonl`. |
| phonon-python · `fd-phonons` | Run pytest `tests/test_phonon.py`. Set `path.qfrac` on `PhononDispersion`, then read `path.compute(phonon.run(frame), frame).frequencies_cm`. `response/phonons/analytic_chain.py` generates the reference only. | Carbon and alternating carbon–silicon spectra. See `public.command` for the comparison and `public.stdout` for results. |
| electrode-response-python · `electrodes.response` | From `md/electrode-observables/` with the staged interpreter first on PATH and pipefail enabled, run `python3 -B pin_electrode_response.py \| python3 -B check_electrode_response.py`. Attach `ConstPotBO` before `ElastanceObserver` and `ChargeChargeAutocorr` via `MD.set_observer`. | Closed forms for 27 records including truncated history in `accuracy.stdout`. |
| ipea-polar · `semiempirical.ipea` | Run `semiempirical/ipea-xtb/polar.py`. Set `frame.meta["units_style"] = "electronic"` and `method.with_forces = True` on `IPEA()` before `single_point(frame, method)`. | Eight xtb 6.8.0 records in `drive.log` and methane controls in `methane.log`. For timing, the seconds field after xtb's minutes omits whole minutes. Use elapsed process time. |
| ewald-2d-python · `longrange.ewald-2d` | Run `longrange/ewald-2d/ewald-2d.py`. Use `Ewald2D(alpha, cutoff, accuracy)` with a covering neighbor list on a neutral xy-periodic slab. Keep the MD cell fixed and z open. | Parry comparisons in `confirm.jsonl`. See the [native comparison](README.md#paired-field-solvent-and-electronic-structure-runs) for CUDA. |
| wall-lj-python · `forcefield.wall.lj93`, `forcefield.wall.lj126` | Run `forcefield/wall-lj/replay_python.py`. Attach `FixWallLJ93` or `FixWallLJ126` via `set_evaluator` on Evaluate or MD. Read `wall.last_reaction` and six virials from `frame.meta["stress"]`. | LAMMPS 20250722, 41 cases per style including the cutoff control. See `capture.jsonl` and `verify.stdout`. |
| neb-python · `optimization.path.ci-neb` | Run `path/chain-of-states/replay_double_well.py`. Pass the end Frame to `atomiverse.path.NEB`, attach BondClass2 and call `band.run(start, budget)`. Inspect the last evaluated `band.images`. | Analytic ordinary and climbing projections and a six-image 1 eV barrier in `confirm-6781d59.jsonl`. The pin generator records the Python patch version. Report version differences separately and compare every physics field. |
| remd-python · `sampling.remd-python` | Run `path/replica-exchange/check_remd.py`. Call `atomiverse.Remd.run(frame, rounds)` with BondHarmonic. Each run starts fresh and writes the cold slot back by tag. | Analytic dimer probabilities, exchange counts and cold energy in `final.jsonl` and `verify.out`. |
| pw-lsda-mp1-tail-energy · [PW density boundary](../../../../docs/roadmap/dft.md) | Run pytest `tests/test_pw.py -k lsda_mp1_signed_minority_free_energy` for spin-polarized LSDA `PW.run(frame)` with first-order Methfessel–Paxton smearing. Stage `regressions/pw/empty-spin/pins` beside the copied Python tree at the same relative path. | QE 7.6 in `confirm.jsonl`. For the ten native cases, pass the compiled `probe.cpp` executable, each absolute pin path and a scratch log directory to `pw/empty-spin/check.py`. |
| ewald-proof · `longrange.ewald` | Run `longrange/ewald/replay.py` with CoulLong and KSpaceEwald on Evaluate. Retain the charged-cell background correction on the three diagonal reference virials. | 36 LAMMPS 20250722 pins in the comparison recorded by `confirm-12915fffa.jsonl`. The catalogue's CUDA implementation has separate replay requirements. |
| bond-harmonic-coincident-zero-rest · [Harmonic bond / angle](../../../../docs/roadmap/force-fields.md) | Run pytest `tests/test_evaluate_mirrors.py::test_harmonic_bond_force_and_virial`. Use `bond.Harmonic([0, 3], [0, rest])` in LJ units. At coincidence require zero force and virial and energy `3 * rest**2`. | Four LAMMPS 20250722 pins through Evaluate and zero-step MD in `confirm-58f4b2c0a.jsonl`. Use the defective kernel at `38a4e74e3` for the historical control. The merge parent already contained the fix. |
| hf-ecp · `hf.ecp` | Run pytest `tests/test_scf.py::TestEcp`. Set `rhf.ecp = "def2-ECP"` before `rhf.run(frame)` with spherical def2-SVP. Read `rhf.electron_count` after the solve. | PySCF 2.15.1 energies and valence counts for I₂ (50) and AuH (20) in `verification.jsonl`. This comparison covers energy and counts only. |

At product revision `72c6ad65f`, the MP1 density boundary and harmonic
coincidence cases have no dedicated catalogue IDs. Use the linked roadmap
sections for scope. For concurrent replays, give each process its own
scratch package copy so another job cannot replace its loaded extension.

For live WB97M comparisons in one interpreter, use the adapter command in
the confirmation record with the current product and scratch paths. Append
the electronic oracle's Python 3.12 site-packages to PYTHONPATH. For that
command only, prepend its `lib` directory to LD_LIBRARY_PATH and preload
its `lib/libcrypto.so.3`. Python can find PySCF while its loader still
cannot find `libcint.so.6`.

The global benchmark CLI checks all catalogue mappings before running a
selected method. If it reports `pw.si2-rks.pw86pbe`, record that failure
separately. A direct replay above checks its observable only.

## Backend lookup

For **split-benchmarks-roadmap-toml**, dev reads one file per ID in
`benchmarks/roadmap/`. The [legacy catalogue](../../../../benchmarks/roadmap.toml)
in the verification checkout predates the split. In the product root, run
`python -B -m benchmarks catalog` with the benchmark dependencies available.
The command checks both directions of the row mapping and the chapter files.
Compare the returned capabilities by ID. Filename order can differ from ID
order when one ID prefixes another. A scratch copy of just the benchmark
package loses repository data dependencies. See
`split-benchmarks-roadmap-toml/verification.jsonl` under the evidence root.
This change has no separate CPU or CUDA workload.

From the product checkout, set `id` to the entry in the table and read
`git show "HEAD:benchmarks/roadmap/$id.toml"`. For local dev from the
verification worktree use `git show "dev:benchmarks/roadmap/$id.toml"`.
On revisions before the split, find that ID in `benchmarks/roadmap.toml`.
Check both `cpu` and `cuda`, their row lists when present, and the scope.
A live campaign and an archived replay can cover different inputs.
Where there is no dedicated ID, the linked roadmap chapter names the
capability. Read its row at the same product revision.

## Round 9 replays

These CPU entries landed by dev `1cfac1ed8`. Use the [same evidence root](#landed-on-dev)
and the staged interpreter above. Client paths start at `regressions/` unless
they start with `benchmarks/` or specify pytest. Use the adjacent `REFERENCE.md`
for pin generation. Keep generated inputs and standalone clients in item scratch.

| Slug and catalogue ID or chapter | Public call and replay | Reference and file under final/ |
| --- | --- | --- |
| uks-tda-python · `excited-states.uks-tda` | Run `scf/tddft/uks-tda.py`. Converge UKS before `UKSTDA(mf).run(5)`. Check the five lowest roots in order. | PySCF O₂ and H₂O⁺, `confirm.jsonl` |
| molpy-sorted-type-writeback · `multiscale.gb-obc2` | Run `multiscale/gb_obc2/repeated_evaluate.py` with GbObc2. Reuse the sorted Frame and compare types and connectivity by tag after each Evaluate call. | OpenMM Reference, `confirm.jsonl` |
| basin-hopping · `optimization.basin-hopping` | Run `minimizer/basin-hopping/replay.py`. Check rejected quenches and restoration of the best fixed-cell state after `BasinHopping.run`. | Analytic double well, `results.jsonl` |
| gw-exact-python · `excited-states.g0w0-spectral` | Run pytest `tests/test_hf_bindings.py -k cpu_g0w0`. Call `scf.G0W0(rhf).run()` after RHF convergence. Check occupied and virtual roots against `scf/green-function/`. | PySCF GWExact, `confirmation.jsonl` |
| fep-public · `sampling.fep.public` | Run `sampling/free-energy/fep_public.py`. Reverse the endpoints of `SoftCorePerturbation.run(frame, a, b)` and check tagged coordinates. | OpenMM Reference, `verify-results.jsonl` |
| brownian-proof · `md.brownian` | Run `md/brownian/check.py` with Brownian as the MD integrator. Keep a force source even for free diffusion, using zero FixEfield. | LAMMPS 20250722, `confirm-674eb5c5c.jsonl` |
| cbmc · `cbmc-growth`, `cbmc-endpoint` | Pass the regenerated OpenMM JSONL and the compiled trace executable to `mc/cbmc/replay.py`, in that order. Check terminal and bridge proposals with stationary branches. For bulk runs pass the compiled scores client and then `terminal` or `bridge` to `benchmarks/compare/cbmc-openmm/compare.py`. Omitting the mode selects bridge. | OpenMM Reference and Hastings ratios, `verify-replay.jsonl` |
| ri-mp2 · `post-hf.ri-mp2.energy` | Use `benchmarks/scf/bench_ri_mp2.py` via method `ri_mp2`. Set `rhf.ri = "JK"` with def2-universal-jkfit and call `scf.MP2(rhf).run(frame)`. Check both spin contributions and the frozen-core pins in `scf/ri-mp2/`. | PySCF DFRMP2, `live.jsonl` |
| bond-fene-expand · `forcefield.bond-fene-expand` | Run `benchmarks/compare/bond-fene-expand/replay.py` through Evaluate and MD. Keep WCA neighbors in the bulk case. | LAMMPS 20250722, `dimer.jsonl` |
| gaussian-coul-python · [Gaussian electrode charge](../../../../docs/roadmap/electrodes.md) | Pipe stdout from `pin_gaussian_coul.py cases.json` in the MetalWalls input directory into `md/constant-potential/gaussian-coul-python.py`. The pin interpreter needs mpmath. Check PairGaussianCoul with and without self energy. | Analytic E2, `run.out` |
| mtk-proof · [diagonal MTK and chains](../../../../docs/roadmap/molecular-dynamics.md) | Run `benchmarks/compare/lammps-units/mtk.py` and pytest `tests/test_md.py -k npt_chain_lengths_and_continuation`. Preserve both chain lengths across MD calls. | LAMMPS 20250722, `public.out` |
| gfn0-python · `semiempirical.gfn0` | Pass the five xTB case directories from `semiempirical/gfn0-xtb/REFERENCE.md` to `semiempirical/gfn0-xtb/public.py`. Reuse Evaluate after displacement. | xTB 6.8.0, `stdout.txt` |
| potential-profile-python · [Potential profile](../../../../docs/roadmap/electrodes.md) | Run pytest `tests/test_potential_profile.py`. Retain the MD observer through one stationary step and compare all bins in both unit styles. | Two-sheet solution in `md/electrode-observables/`, `confirm-e9b49453.jsonl` |
| identity-exchange · [Atom identity exchange](../../../../docs/roadmap/sampling.md) | Run `mc/metropolis/identity_exchange/identity_exchange.py` with AtomIdentityExchangeMove. Check equivalent terminals, image flags and rejected swaps. | OpenMM, `confirm.jsonl` |
| kmc-clock-proof · `sampling.kmc.clock` | Pass the sibling `pin.jsonl` to `mc/kmc-clock-proof/replay.py`. Use absolute rates with LinearKineticSolver. Normalizing preserves channel probabilities but changes waiting times. | Exponential clock and channel probabilities, `confirmation.jsonl` |
| angle-cosine-squared · `forcefield.angle-cosine-squared` | Run `forcefield/angle-cosine-squared/proof.py` through Evaluate and zero-step MD, including collinear geometries. | LAMMPS 20250722, `results.jsonl` |
| lbfgs-stationary-roundoff · [L-BFGS](../../../../docs/roadmap/optimization.md) | Run `minimizer/lbfgs-stationary-roundoff/replay.py`. Require force convergence at the stationary origin without moving the dimer. | Rational dimer, `confirm-b0abb29a.jsonl` |
| tip4p-cut-python · `forcefield.tip4p.cut` | Run `forcefield/tip4p-cut/replay.py`. Give Evaluate a NeighborList using `pair.neighbor_cutoff()` and preserve hydrogen tags. | LAMMPS 20250722, `confirm-543e61297.jsonl` |
| berendsen-proof · `md.berendsen` | Run `md/berendsen/replay.py` with BerendsenBarostat. Compare split and continuous cell histories in LJ and metal units. | LAMMPS 20250722, `verified-history.jsonl` |
| pw-berry-python · [PW Berry / MLWF](../../../../docs/roadmap/dft.md) | Run `pw/berry-phase/replay.py`. Check branch wrapping and ionic terms with insulating 0.01 displacements. Preserve the metallic 0.02 rejection cases. | QE 7.6, `confirm.jsonl` |
| verlet-proof · `md.velocity-verlet` | Run `md/nve/replay.py`. Check initial forces, both kicks and continuation across wrapped images by tag. | LAMMPS 20250722, `confirm-50bd8c869.jsonl` |
| conrot-local-proof · `mc-local-closure` | Pipe the compiled sibling `draws.cpp` client's stdout into `mc/metropolis/local_closure/replay.py`. Exercise ConRotMove and ParallelRotationMove on the reversible local branch. | Analytic Jacobians, `confirm.jsonl` |
| pw86pbe-python · `dft.rks.energy`, `dft.rks.gradient`, `dft.uks.energy`, `dft.uks.gradient` | Use molecular RKS and UKS with `xc="PW86PBE"` in `benchmarks/scf/dft.py`. Select the molecular rows containing `pw86pbe` and check energies and forces. | PySCF and LibXC, `head7-public.log` |

The KMC, stationary L-BFGS and local closure replays above check accuracy.
None implements `--benchmark`. A successful replay alone supplies no bulk timing.

## Round 10 Morse bonds

Dev `1d45afaa2` adds **bond-morse**. Use the [backend lookup](#backend-lookup)
with `forcefield.bond-morse` for the CPU and CUDA entries. The CPU replay at
`f9f385362` covers single-rank Python. The [radial Morse replay](morse.md)
covers `atomiverse.potentials.pair.Morse` and supplies no CUDA bond evidence.

From the product root, compare the regenerated LAMMPS 20250722 pins with
the archive, then run the public client with the staged Atomiverse package.
Use the LAMMPS interpreter only for pin generation.

```bash
set -eo pipefail
R=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
L=$R/.tack/oracles/lammps
D=regressions/forcefield/bond-morse
(
  export LD_LIBRARY_PATH="$L/lib:${LD_LIBRARY_PATH:-}"
  "$L/bin/python" -B -c 'import lammps
sim = lammps.lammps(cmdargs=["-screen", "none", "-log", "none"])
assert sim.version() == 20250722 and sim.has_style("bond", "morse")
sim.close()'
  "$L/bin/python" -B tools/lammps_oracle/pin_bond_morse.py |
    cmp - "$D/lammps-20250722.jsonl"
)
/opt/atv-venv/bin/python -B "$D/proof.py"
```

Use `atomiverse.potentials.bond.Morse` with per-type depth, inverse length
and equilibrium distance. The client converts the deck's one-based bond
types and endpoints to zero-based type IDs and Frame rows. Check all seven
cases through both `Evaluate.run(frame)` and `MD.run(frame, 0)` for energy,
bond energy, tag-ordered forces and virial. Doubling the second depth must
fail the mixed case. See `bond-morse/final/replay.jsonl` and `replay.log`
under the [evidence root](#landed-on-dev).

## Round 11 replays

Use the [backend lookup](#backend-lookup) for each ID at the product revision
(checked on dev `c3e6f7f1b`). Read both backend fields and the applicable row
lists. These runs supply CPU evidence only. In particular, the HF clean run
does not qualify the separate CUDA rows. Evidence paths below start at the
[archive root](#landed-on-dev) under each slug, **before** `final/`.

Run from the product root with the staged Python above. For both Monte Carlo
clients set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` and keep the same Frame
and sampler across calls.

| Slug and catalogue IDs | Public call and replay | Reference and evidence |
| --- | --- | --- |
| voronoi-volume-python · `electrodes.voronoi-volume-python` | Run pytest on the copied `tests/test_voronoi_volume.py`. Compare `VoronoiVolume().volumes(frame)` in input row order, including all six permutations of the unequal slabs. | FCC and slab volumes in `regressions/md/thomas-fermi/REFERENCE.md`, `verify-head21915.jsonl` |
| electrode-charge-python · `electrodes.charge` | In `regressions/md/electrode-observables/`, pipe `python -B pin_electrode_charge.py` into `python -B check_electrode_charge.py` with pipefail. Attach `ElectrodeChargeObserver(order)` via `MD.set_observer` and run one step. Check all of `obs.total_charges` separately from the three metadata slots. | Four fixed-charge sums, `verify-5a379b2e.jsonl` |
| hf-ghf-public · `hf.ghf.energy`, `hf.ghf.gradient` | Run the example in `docs/tutorial/methods/scf-ghf.md` and the five rows in `benchmarks/scf/bench_ghf.py`. After `scf.GHF.forces(frame)`, check the H₃ off-diagonal spin density. A collinear solution can converge too. | PySCF 2.15.1, `final/compare.jsonl` and `final/confirmation.jsonl` |
| hf-clean · `hf.rhf.energy`, `hf.rhf.gradient`, `hf.uhf.energy`, `hf.uhf.gradient` | Follow the receipt procedure in `benchmarks/scf/README.md` for `python -m benchmarks.scf.hf_clean --build-receipt "$E/receipt.json" --out "$E/results"`. Use the extension from that build. Keep both O₂ starts and both ZnH₂ basis conventions. | PySCF 2.15.1, `final/accept.jsonl` and `final/receipt.json` |
| npt-volume-proof · `mc-npt` | Run `python -B regressions/mc/metropolis/npt_volume.py` for `NptMC.run`, volume statistics and final energy. For bytewise pin regeneration match the archived Python version. The first replay used 3.12.3 against 3.12.16 and differed only in the version field. | Finite-N volume and width, `verify-68a134457-output` |
| gcmc-population-proof · `sampling.gcmc.population` | Run `python -B regressions/mc/metropolis/gcmc_population.py` for `GCMC.run`. At each activity the exchange chain must pass and the frozen population control must fail. | Mayer activity expansion, `verify-f9e3be7f9.jsonl` |
| se-bomd · `se-bomd` | Run `python -B -m regressions.semiempirical.dftb2.bomd` so the oracle inputs import from the checkout. Use `MD.set_evaluator` with `DFTB2(DftbSkSet.mio).predictor(1)`. Convert fs to ps for metal units and check split runs. | DFTB+ 26.1, 59 states in `verify-states.jsonl`, commands in `verify-commands.jsonl` |

## Branch handoffs

These checks describe the indicated CPU revisions only. Evidence paths
start at the slug directory above, outside `final/`.

- **dampxh** at `1c55c464c` uses `dftb3-dampxh` in that branch’s [legacy catalogue](../../../../benchmarks/roadmap.toml). Run `regressions/semiempirical/dftb3/dampxh.py` with `DFTB3(DftbSkSet.threeob)` and the 3ob Hubbard derivatives. Check energy, charges and forces against DFTB+ 26.1 in `verify-1c55c464.jsonl`. The undamped MioSketch path on dev does not exercise this handoff.

- **td-dftb-pin** at `63d67b96` has no dedicated catalogue ID. See the
  [TD-DFTB row](../../../../docs/roadmap/semiempirical.md) on that branch.
  Follow `regressions/semiempirical/td-dftb/REFERENCE.md` to pipe both
  DFTB+ 26.1 mio-1-1 decks and spin channels from `pin_td_dftb.py` into
  `public.py` for `DFTB2.td_casida`. See `verify-63d67b96.jsonl`.
- **ks-hessian-python** uses `dft.rks.hessian` and `dft.uks.hessian`.
  For `RKS.hessian(frame)` and `UKS.hessian(frame)`, use the PySCF 2.15.1
  environment in `verifyf5.command` and run `python -m benchmarks.compare.ks_hessian --system water`
  and again with `--system o2_triplet`. See `verifyf5.jsonl`.
- **lj-pme-python** at `004c18a` extends `forcefield.lj-pme`. Enable KSPACE
  and run `regressions/longrange/lj-pme/lj-pme-proof.py` for `PairLJPME`,
  `LJMix` and `LJPart` in Evaluate and local MD. Check all three mixing
  modes and the deforming cell against LAMMPS 20250722. See `verified.jsonl`.

## Round 12 replays

Use the [backend lookup](#backend-lookup) for both CPU and CUDA at the product
revision. The IDs below select the split files on dev. For gravity and signed
MP1 use the named chapter rows. The last column identifies what was exercised
in this round. Evidence paths start at the [slug directory](#landed-on-dev)
itself, without `final/`.

Run each Python client with the staged interpreter above from the product
root. Paths start at `regressions/` unless they begin with `benchmarks/`.
Keep assertions enabled. Use HF for TDDFT and CCSD, and PW for both QE cases.

| Slug and catalogue ID | Public entry point and replay | Reference and evidence |
| --- | --- | --- |
| triclinic-relax-proof · `cell-triclinic` | Run `minimizer/triclinic-cell-relax/check.py`. Use `Minimize.set_optimizer(TriclinicCellRelax(...))`. Check both signs of all three shears at fixed fractional coordinates. | OpenMM and analytic derivatives, 25 checks in `verify-fddb12b38.jsonl`. |
| string-method-python · `optimization.path.fixed-image-simplified-string` | Run `path/chain-of-states/replay_string_muller_brown.py` for `StringMethod.run(start, end)`. This is a fixed string. The 21 images used all 80 updates without convergence. | Analytic Müller–Brown energies and shifted control in `verify-35a032a87.jsonl`. |
| electrode-conq-python · `electrodes.conq-python` | In a subshell with pipefail, change to `regressions/md/constant-charge` and run `python -B pin_conq.py \| python -B check_conq.py`. Register each target with `ConstPotBO.add_electrode_charge` and attach via `MD.set_observer`. | Gaussian closed forms, split and contiguous runs in `recheck-43f83d55.jsonl`. |
| uks-tddft-python · `excited-states.uks-tddft` | Run `scf/tddft/uks-tddft.py`. Converge triplet O₂ with UKS, then call `TDDFT(mf).run(5)` for full response. | PySCF 2.15.1, five roots and ground energy in `verify5f.log`. |
| pw-dfpt-gamma-python · `dft.pw.dfpt-gamma` | Run `response/dfpt/gamma_si.py` for `DfptPhonon.compute(pw, frame)` with fixed occupations at Γ. Check the Cartesian matrix and optical triplet separately. | QE 7.6 Si₂ in `recheck-e04bc6d5.jsonl`. |
| spring-self · `md.spring-self` | Run `benchmarks/compare/spring-self/replay.py`. Keep the same `FixSpringSelf` evaluator across Verlet runs. Compare unwrapped origins by tag after crossings and row reversal. | LAMMPS 20250722, 22 observations in `head-652e1666.jsonl`. |
| fire-trajectory-proof · `optimization.fire-python` | Run `minimizer/fire-quadratic/replay.py` for `Minimize.set_optimizer(FIRE(...))`. Check mixing, reset and early stops. [Native CUDA FIRE](public-replays.md#minimization) has separate evidence. | Analytic harmonic prefixes and stops in `4fb74dd5b/cpu.out`. |
| pw-gga-signed-minority · [Metallic smearing](../../../../docs/roadmap/dft.md) | Set `d=regressions/pw/empty-spin`. Run `python -B "$d/replay.py" "$d/pins/pbe-mp-atom-gamma-0.04/pin.json"` for `PW.run`, `forces` and `stress`. Pass one pin per invocation. Resolve absolute paths before changing directories for the native probe. | QE 7.6, 26 public replays using the commands in `verify-public.txt`. The separate native classification check still misses three 0.002 Ry tails. See `verify-28fbc5983.jsonl`. |
| rccsd-python · `post-hf.rccsd.energy` | Run `scf/coupled-cluster/ccsd-python.py` for `scf.CCSD(rhf, diis=diis).run(frame)`. The CUDA catalogue evidence comes from native `scf/coupled-cluster/ccsd-cuda.cpp`. | PySCF 2.15.1, Jacobi and DIIS in `verify-71eefe1d.jsonl`. |
| gravity · [Uniform gravity](../../../../docs/roadmap/molecular-dynamics.md) | Run `md/gravity/proof.py` with `MD.set_evaluator(FixGravity(...))`. Check stored-coordinate energy. Removing the sole force source triggers a driver build error before any numerical assertion. | LAMMPS 20250722, ten snapshots in `verify-beab6c2-1798349694.jsonl`. |
| gb-obc1 · `multiscale.gb-obc1` | Set `d=regressions/multiscale/gb_obc2` and run `ATV_LOG_LEVEL=error python "$d/compare.py" "$d/evaluate_python.py" --model obc1` for Evaluate with GbObc1. Repeat with `GB_PERMUTE=1`. Omitting the model selects OBC-II. | OpenMM Reference, 14 pins in `verify-2ac72e6.jsonl`. |
| langevin-proof · `md.langevin` | Attach `FixLangevin` via `MD.set_thermostat` with Velocity Verlet. Run `benchmarks/compare/langevin/replay.py --device cpu` and repeat with `--device cuda` in the GPU job. Use `bulk.py` beside it for timing. Temperature ramps are outside this replay. | LAMMPS 20250722 and free diffusion. See `recheck-a49b1/replay.jsonl` for CPU, `recheck-a49b1/gpu.jsonl` for RTX 5090 and `recheck-a49b1/parity.jsonl` for both. |

## Round 14 replays

Use the [backend lookup](#backend-lookup) for each ID and the [round 12
table](#round-12-replays) for the other reverified clients. Run from the
product root with the staged Python environment. Client paths below start
at `regressions/`. Evidence paths start at the slug directory under
`/mdata/lijichen/molcrafts/atv-wt/.tack-autodev-evidence/atomiverse-capability/`.
The electronic clients require HF. The Python evidence covers CPU unless
a row identifies a separate device replay.

| Slug and catalogue ID | Public entry point and replay | Reference and evidence |
| --- | --- | --- |
| cpcm-python · `multiscale.cpcm` | Run `scf/solvation/cpcm.py` for `scf.CPCM("6-31G*", eps=78.4, radii_scale=1.2, tol=1e-10, max_iter=100).run(frame)`. Compare with gas and unit dielectric. Compare `e_solvent()` in Ha after conversion to kcal/mol. The Frame stores total energy in eV. | PySCF water solvation shift in `verify-0e3a7dfff-final.jsonl`. |
| angle-fourier · `forcefield.angle-fourier` | Run `forcefield/angle-fourier/proof.py`. Import `Fourier` from `atomiverse.potentials.angle`. Exercise both `Evaluate.run(frame)` and `MD.run(frame, 0)`. | Eleven LAMMPS 20250722 pins and two coefficient controls in `verify-5082f972.jsonl`. |
| polymer-pivot-proof · [Local polymer rotations, pivot, reptation](../../../../docs/roadmap/sampling.md) | Set `d=regressions/mc/polymer-pivot-proof` and run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B "$d/replay.py" "$d/pin.jsonl"`. Attach `PivotMove` via `MC.set_mover`. Check rollback on rejection. | Analytic geometry and canonical acceptance in `verification-d7d7e7779.jsonl`. |
| joint-relax-proof · `cell-joint` | Set `d=regressions/minimizer/cell-relax`. With pipefail enabled run `ATV_LOG_LEVEL=warn OMP_NUM_THREADS=1 python -B "$d/replay.py" \| python -B "$d/check.py"` for CPU `Minimize.set_optimizer(JointIsotropicRelax(...))`. For CUDA compile `replay.cpp` as CUDA C++20 with `CELL_CUDA`. | OpenMM Reference and paired native checks in `verify-65c6e5f0b.jsonl`. The exact combined step reaches 2.53125. CUDA evidence covers C++ only. |
| rattle-proof · `md.rattle` | Run `dynamics/rattle/replay.py` for `MD.set_observer(FixRattle(...))`. The script selects CPU explicitly. Passing `--shake` changes the constraint. For the CUDA replay see the device selection in the archived commands. | LAMMPS 20250722 in `verify66/results.jsonl`. CPU matched all 526 states. CUDA matched 525 and missed off-manifold startup at zero steps (`cuda-rattle-startup`). |
| hf-x2c · `hf.x2c` | Use `scf.RHF("STO-3G", x2c=True)` with `run(frame)` and `forces(frame)`. Run pytest on the copied `tests/test_hf_bindings.py -k x2c`. Use the `x2c` method in `benchmarks/scf/bench_x2c.py` for the comparison. | Contracted PySCF with `xuncontract=False` in `review-2d513296c.jsonl`. Iodine ECP must be rejected. |
| rks-tda-python · `excited-states.rks-tda` | Run `scf/tddft/rks-tda.py` after staging HF. Converge RKS before `RKSTDA(mf).run(n, channel)`. Check the lowest benzene singlet as well as both methane channels. | Seven PySCF pin sets in `recheck-60cdc21a1.jsonl`. |

### Molecular KS campaign

For **ks-campaign**, look up `dft.rks.energy`, `dft.rks.gradient`,
`dft.uks.energy` and `dft.uks.gradient` separately. Check that MolCI imports
in the job interpreter before requesting snapshots. Use the attested extension
and the acceptance commands in `1bd722877/commands.txt` with fresh scratch
output paths. The CPU adapters in `benchmarks/scf/dft.py` exercise `run(frame)`
and `forces(frame)` against PySCF. See `1bd722877/one.jsonl` and
`1bd722877/attested.jsonl` for the one- and eight-thread checks.
The RTX 5090 replay in `1bd722877/v-device.jsonl` covers RKS LSDA/STO-3G
energy and diagnostics only. Accuracy passed. The 48-atom device run missed
the CPU speed target. See `1bd722877/v-summary.jsonl` for the profile.
