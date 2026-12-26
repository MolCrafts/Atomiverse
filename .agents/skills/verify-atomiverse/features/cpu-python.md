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
in a scratch copy of `python/src/atomiverse`. Put the copy's `src` and then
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
