# Maintaining the Markdown manual

## Source files

The chapters are the Markdown files in `docs/tutorial/`. Method reports are in
`docs/tutorial/methods/`, one page per method; their rules are in the
[method handbook](methods/README.md). The navigation is the `nav` list of
`zensical.toml`: a page is published in the menu only if that list names it.
Capability and backend status belongs in the [roadmap](../roadmap/index.md),
not in a chapter.

Keep the `chNN-*.md` names stable: they are identifiers, not chapter numbers.
New subjects use descriptive, unnumbered filenames. Link by subject title and
relative path rather than by chapter number. When the order of chapters in
`zensical.toml` changes, change the tables in [`index.md`](index.md) too.

## Chapter contract

Introduce a physical question, learning goals, prerequisites, and theory
before the practice plan and code. Define symbols, state theorem assumptions,
and distinguish numerical error from model error. Practice starts from a
small typical physical system and explains inputs, observable outputs,
validation, and limitations. Finish with questions for reflection.

Compare every code block with the public headers in `include/atomiverse/` or
the Python package in `python/src/atomiverse/`. Label incomplete fragments
rather than silently calling them runnable. Every number needs its program,
version, and input. Version-dependent support belongs in the
roadmap and method reference, not in a timeless physical explanation.

## Topic boundaries

- Basis sets precede HF; numerical SCF follows open-shell theory.
- Pair and many-body potentials belong with classical motion.
- AM1 belongs with molecular electronic models.
- Hessians, including the analytic Hessian, belong in `ch14-vibrations.md`.
- `ch20-hf-properties-environment.md` owns charges and multipoles only.
- TDHF/TDA belong in `electronic-excitations.md`.
- Fields, continuum solvent, and QM/MM belong in `molecular-environment.md`.
- Scalar relativity accompanies effective core potentials in `ch04-basis-sets.md`.
- Driver composition is introduced early; fair model comparison is the final project.

## Reference ownership

- `ch00-architecture.md` owns the introductory distinction between energy,
  geometry, and motion. `../developer/cpu-workflow-reference.md` owns the
  detailed execution fragments.
- `ch16-many-body-potentials.md` owns the physical models and validation
  exercises. `methods/md-manybody-potentials.md` owns implementation scope and validation.
- Keep interpretation beside numerical tables, but do not present
  a source listing as a validation.
- State theorem assumptions beside the theorem. Distinguish a sufficient
  condition, a necessary condition, and a heuristic expectation.
- Check relative links whenever a section moves to another directory.

## Build and verify

From the repository root, build the site in strict mode:

```sh
python3 .github/check.py docs
```

A site build does not compile or run the code blocks.

## Mathematical notation

Use `$...$` or `\(...\)` for inline mathematics, and `$$...$$` or
`\[...\]` for displayed equations. MathJax renders them, so standard
`amsmath` constructs such as `aligned` and `pmatrix` are supported.
Place program expressions in backticks or fenced code blocks. A `molplot`
fence draws a chart from the data it contains.
