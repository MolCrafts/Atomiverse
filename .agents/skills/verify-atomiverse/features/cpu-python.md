# CPU Python replays

Check [prerequisites](public-api-prerequisites.md) first. Read each ID in
[benchmarks/roadmap.toml](../../../../benchmarks/roadmap.toml) at the product
revision under test for CPU and CUDA state, scope and live rows. A C++ row
alone cannot establish Python coverage. These records cover CPU only.
There is no CUDA measurement here. Deferred Python work uses the ledger
key `cuda-<slug>`.

Use the product worktree as the working directory in the testbox job.
Use the item's CPU build with Python enabled and its existing domain flags.
Run the clients with `/opt/atv-venv/bin/python -B` and the matching extension
in `src/atomiverse` of a scratch copy of the entire `python/` tree. Put the copy's `src` and then
the main checkout's `.tack/deps/python` on PYTHONPATH. Check the import
paths before replay. Run pytest on the copied tests. The [wheel smoke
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

## Branch handoffs

These checks describe the indicated CPU revisions only. Evidence paths
start at the slug directory above, outside `final/`.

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
