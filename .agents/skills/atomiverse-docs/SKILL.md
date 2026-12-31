---
name: atomiverse-docs
description: >-
  Update and validate the Atomiverse Zensical manual, C++ API comments and scientific roadmap.
  Use for docs/ pages, navigation, missing API symbols or evidence for a backend capability.
compatibility: >-
  Use an Atomiverse checkout with uv and Doxygen on PATH. The docs check installs Zensical
  and molcrafts-zensical-theme in an isolated environment. Roadmap operations need molci.
---

# Maintain the Atomiverse manual

Run from the repository root. Choose the steps that apply to the change.

## Hard rules

- **Only `docs/roadmap/` states what works on which backend.** Other pages, the README and
  comments link to it.
- **Every page has a `nav` entry** in `zensical.toml`, added in the same change.
- **The shared theme is the only styling:** no custom CSS, JavaScript, raw HTML, template
  overrides, `extra_css`, `extra_javascript`, `custom_dir` or `molcrafts-*` classes. Fix a
  missing style in the theme. Keep the theme accent and the interactive map.
- **Public C++ symbols are documented in their header** with `@brief`, `@param` with units and
  `@return`, and appear once in the reference.
- **The strict build has no warnings.**

## Pages and API symbols

1. For a page, edit the Markdown under `docs/` and its `nav` entry in
   `zensical.toml`. For a move, update incoming links too.
   Follow the neighbouring page's audience and terminology.
2. For a public C++ symbol, describe the behaviour with `@brief` in its header
   under `include/atomiverse/`. Document parameters and units with `@param` and
   the result with `@return` where applicable. Register a new entry once as
   `::: ATV::<qualified name>` in the relevant `docs/api/<page>-symbols.txt`
   or directly on the page if the prose introduces it.
3. For example, if CPU RHF is missing from the reference, check
   `docs/api/electronic.md` for the include and
   `docs/api/electronic-symbols.txt` for
   `::: ATV::cpu::scf::RHF`. Confirm the symbol renders exactly once. The theme's
   `cpp` handler runs Doxygen directly.

## Backend capability changes

Read `docs/roadmap/index.md` before planning work on a method.
Use `molci roadmap` for changes. Never edit the marks or drawings by hand.

1. Search first, for example `molci roadmap find "RHF molecular energy"`.
   Compare the returned names, sections and IDs. Reuse a matching row.
2. Check whether an existing method serves the same purpose at equal or lower
   cost in every regime. Omit a strictly dominated method with no advantage.
   For a genuine gap use `molci roadmap add "<name>" --chapter <file> --section "<heading>"`.
   If it finds a similar row, inspect that row before proceeding.
3. When code, tests and documentation are ready, mark only the evidenced backends
   in the same change. For example, `molci roadmap mark <id> cpu=done --evidence <test-file>`
   leaves CUDA unchanged. Keep `partial` until the corresponding chapter's Gaps
   entry is resolved. Require public API access, a unit test with independent
   evidence and a regression row for methods with energies or forces. A CUDA
   claim also requires the principal computation to run on the device. A CPU
   fallback leaves the CUDA gap open.
4. Run `molci roadmap verify` and check the affected ID again. Leave the
   generated assets and the README map alone: every merge into `master` draws them
   there (`.github/workflows/readme.yml`).

## Verify the result

- Preview changed pages with `uv run --with zensical --with molcrafts-zensical-theme zensical serve`.
  Check navigation, links and rendered symbols.
- Run `python3 .github/check.py docs`. Require a clean, strict build with no warnings.
  The check reads the docs dependencies from `python/pyproject.toml`.
- Report pages, symbols or row IDs changed and the strict build result. Identify
  missing tools, unresolved references and warnings explicitly. A preview alone
  cannot establish that the strict build passed.
