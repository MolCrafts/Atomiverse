# Public API prerequisites

On every resumed verification, identify the exact public call and observable
the acceptance check needs. Use the [feature map](README.md) to locate the
replay. Read the wrapper, binding, native method and consuming checker at the
item's current commit. A native result can pass while the public call is missing.

## Decide before launching work

1. Resolve the product branch to a full SHA. Read the latest owner instructions
   and dated ledger decisions alongside proposals, handoffs and findings.
   Search by symbol as well as slug to catch proposals filed under another name.
2. List each required change separately. Apply an explicit decision only within
   its scope, even when an older proposal still says open. A recommendation,
   roadmap state, implementation or successful timing cannot grant approval.
3. Inventory evidence by path and check. One file can span builds, so match
   each record's product SHA or linked run to HEAD. Label older results
   historical and unverified associations unknown. A filename, verifier
   commit or oracle revision alone cannot identify the product build.
   Record missing evidence explicitly.
4. If any required choice remains unresolved or conflicting, report blocked
   with `waits_for=["owner"]`. Name just the outstanding choices and stop
   before submitting work. Otherwise resume the ordinary implementation or
   verification step at the first unmet requirement. Missing or stale evidence
   alone calls for verification after approval. Keep all accuracy, negative
   control, timing and performance gates. Recheck decisions and HEAD on return.

Use this record in the item's handoff, keeping evidence under its existing slug.

```text
Item and product HEAD:
Required public call and acceptance observable:
Decision for each prerequisite, with dated source or unresolved proposal:
Evidence paths, revision association and checks covered:
Remaining acceptance check:
Next action and waits_for if blocked:
```

## Read-only replay

Run from the verification worktree. Compare with the cases below only at the
listed revisions and decision snapshot. For each JSONL row, check the listed
revision fields against the original record. If the object is empty, look
for a linked run. If evidence has expired, record the gap and continue
the decision review. If the ledger or a product revision cannot be read,
report the failed lookup and leave the decision unverified. No job is part of this exercise.

```bash
(
  set -e
  W=/mdata/lijichen/molcrafts/atv-wt
  L=$W/.tack-autodev-ledgers/atomiverse-capability.md
  E=$W/.tack-autodev-evidence/atomiverse-capability
  R=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
  rg -n 'cpu-sd|casci-python|normal-modes-live|respa-fixes|OWNER DECISIONS|unresolved-public-api-prerequisite|SteepestDescent|atoms\.fixed|e_cas\b|run_from_cartesian' "$L"
  declare -A revisions
  for slug in cpu-sd casci-python normal-modes-live; do
    revisions[$slug]=$(git rev-parse --verify "autodev/$slug^{commit}") || exit 1
    echo "$slug ${revisions[$slug]}"
    wc -l "$E/$slug"/*.jsonl || echo "Incomplete evidence inventory for $slug"
    for file in "$E/$slug"/*.jsonl; do
      [[ -f "$file" ]] || continue
      jq -c '[input_filename, input_line_number,
              (with_entries(select(.key | IN("head", "commit", "sha"))))]' "$file"
    done
  done
  wc -l "$R/.tack/tmp/normal-modes-live/external.jsonl" || echo "Temporary evidence unavailable"
  git grep -nE 'SteepestDescent|validate_columns\(src, "atoms"|def check' "${revisions[cpu-sd]}" -- \
    python/src/atomiverse/minimizer/__init__.py python/src/bindings/bind_minimizer.cpp \
    src/cpu/frame/molpy_exchange.cpp regressions/minimizer/sd/check.py
  git grep -nE 'return CASCIResult|CASCI::run|result\.e_' "${revisions[casci-python]}" -- \
    src/cpu/scf/fci.cpp src/cpu/scf/post_hf.cpp regressions/scf/multireference/casci.py
  git grep -nE 'Hessian::run_from_cartesian|def (replay|verify)' "${revisions[normal-modes-live]}" -- \
    src/cpu/vibration/hessian.cpp regressions/response/vibrations/check_normal_modes.py
  git grep -n 'CASCIResult\|e_cas' "${revisions[casci-python]}" -- include/atomiverse/cpu/scf/casci.h python/src/bindings/bind_scf.cpp
  git grep -n 'run_from_cartesian\|"run"' "${revisions[normal-modes-live]}" -- include/atomiverse/cpu/vibration/hessian.h python/src/bindings/bind_vib.cpp
)
```

### Expected decisions at the 2026-12-27 snapshot

The first three cases each require an owner hold. Paths below are relative
to the item's evidence directory unless stated otherwise.

- **cpu-sd at `f2fcce022`**. Compare the ledger's `cpu-sd` and `cpu-sd-python`
  proposals. Decide whether Minimize alone imports scalar int32 `atoms.fixed`
  values of 0 or 1 and whether CPU `SteepestDescent` with optional `max_step`
  is serialized or in-process only. Approval of the mask alone still leaves
  the selector blocked. `native-f2fcce022.jsonl` confirms nine tests, 13
  OpenMM states, both convergences and failures for the constructor, keyword
  and mask. All three records match HEAD. As a negative control, check
  `native-56d7b684f.jsonl`. Its four records belong to `38a4e74e3`,
  `d3e259cb5` and `56d7b684f`. All are historical. Public replay of both
  decks through `regressions/minimizer/sd/check.py` remains open.
- **casci-python at `1ed50f98b`**. Decide whether to append
  `e_cas = e_casci - e_core` in Hartree to `CASCIResult`, changing its layout.
  The H₂ and water checks in `regressions/scf/multireference/casci.py` cover
  total and correlation energies. Neither establishes active energy.
  `1ed50f98-timing.jsonl` is labeled for this revision and `timing.jsonl` is
  unversioned (20 rows each). Neither embeds the product SHA. After approval, compare
  public active energies to PySCF within 1e-8 Ha and reject substituted correlation.
- **normal-modes-live at `0fff66127`**. Decide whether to expose the native
  `Hessian.run_from_cartesian(frame, hessian_ev_ang2)` in Python with finite
  symmetric float64 3N × 3N input in eV/Å², owned results and caching only
  on success. Python exposes force-driven `run`. The seven `normal_modes.jsonl`
  records and 98 temporary OpenMM rows in
  `$R/.tack/tmp/normal-modes-live/external.jsonl` lack verified product SHAs.
  After approval, check signed frequencies and invariant subspaces through the public call
  with `regressions/response/vibrations/check_normal_modes.py`.
- **respa-fixes (read-only control)**. The second set of owner decisions on
  2026-12-25 explicitly selects A over the older blanket rejection proposal.
  The dated decision alone supplies this control even if the reserved branch
  has been retired. Proceed to ordinary verification of outer-level FixLangevin acceptance and
  separate rejections for wrong placement and unsupported thermostats.
  Do not request approval or start work on this reserved item.

### Check the decision boundaries

Repeat the review on paper with one change at a time. Leave the ledger and
evidence files untouched.

- Approve only the SD mask. Hold for the selector decision and record the
  mask as settled. Do not repeat the native tests.
- Hide the temporary OpenMM file. Record it as missing. The Python Hessian
  decision still blocks the public check.
- Assume both SD choices are approved and only the older native file remains.
  Resume implementation at the missing binding, then verify the resulting
  commit. The old file cannot satisfy a check on that commit.
