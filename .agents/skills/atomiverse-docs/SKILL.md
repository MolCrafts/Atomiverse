---
name: atomiverse-docs
description: Writes or updates the Atomiverse Zensical manual, roadmap pages and the API comments of public headers, and builds the manual locally. Use when a page under docs/, a backend capability claim or a public C++ symbol's documentation changes.
---

# atomiverse-docs

The manual is Zensical with the shared MolCrafts theme (`zensical.toml`);
the C++ reference is rendered from the header comments by the theme's `cpp`
mkdocstrings handler and needs `doxygen` on PATH. The rules are in AGENTS.md,
"Documentation"; mechanism detail lives in `docs/developer/`.

## Steps

1. **Add a page with both edits.** Write the markdown under `docs/` and add
   its entry to `nav` in `zensical.toml`.
2. **Write plain Markdown.** No CSS, no HTML, no theme class names.
3. **Change a capability with `molci roadmap`** (`find`, `add`, `mark`), never by editing
   the tables under `docs/roadmap/` by hand.
4. **Document public C++ symbols** in the header: `@brief`, `@param` with units,
   `@return`. Add a new entry point to `docs/api/<page>-symbols.txt`.
5. **Preview the manual.**
   `uv run --with zensical --with molcrafts-zensical-theme zensical serve`.
6. **Build strictly.** `.github/check.py docs` must finish without warnings.

## Done when

- every new page is in `nav` and renders in the preview
- new public symbols carry `@brief`/`@param`/`@return`
- the strict build passes
