# Steele 10-4-3 wall

The external reference is LAMMPS stable_22Jul2025 (20250722), single rank,
metal units. From the repository root, run
`python tools/lammps_oracle/pin_steele.py` with that LAMMPS module.
It fills `tools/lammps_oracle/inputs/steele/in.wall` and prints
[lammps-20250722.jsonl](lammps-20250722.jsonl). Each line includes the wall
parameters, coordinates in creation order (Å), run-zero PE (eV) and force
triples in increasing tag order (eV/Å). The first line reproduces the Ar
point at 4 Å with PE −0.03524796569990036 and Fz −0.02516225881385955.

In LAMMPS `src/fix_wall_lj1043.cpp`, `FixWallLJ1043::precompute` stores
the offset at the cutoff. `wall_particle` includes the point at exactly
12 Å. Its shifted energy is zero and the normal force on a low face is
−0.00024924894798222536 eV/Å (line 5). A high face reverses the sign.
The six slabs each contain repulsive, attractive, just-inside, cutoff and
exterior atoms. The last two records document LAMMPS skipping atoms on and
behind the wall. Atomiverse requires positive separation and throws
`std::runtime_error` for either configuration.

## Public replay

Compile [steele.cpp](steele.cpp) as a C++20 client linked with `atomiverse`
(MD and Evaluate enabled, FP64). Feed the valid records to the executable
from this directory.

```sh
python - <<'PY' | ATV_LOG_LEVEL=off ./steele
import json
for line in open("lammps-20250722.jsonl"):
    p = json.loads(line)
    if p["case"] not in ("on", "behind"):
        print(p["face"], p["plane"], p["epsilon"], p["sigma"], p["cutoff"],
              len(p["xyz"]), *sum(p["xyz"], []))
PY
```

Each of the 37 output arrays contains PE, tag-ordered force triples and the
six Frame stress components. Require finite results and relative error at
most 1e-8 for each nonzero LAMMPS energy and force component. Require exact
zeros for zero references, including tangential forces. The wall adds no
virial to Frame, so the deck uses `fix_modify surface energy yes virial no`
and all six stress components must vanish. For a second FP64 backend use
1e-9 relative to CPU component by component with the same zero rule.

Define `STEELE_CUDA` when compiling the same client to use CUDA Evaluate.
Both paths evaluate the same shifted potential and signed normal force in
`core/steele.h`. For side s = ±1 the separation is d = s (plane − coordinate)
and the force is s V′(d). The first CUDA pass takes the minimum owned index
with d ≤ 0. The second sees the completed minimum through stream ordering.
On contact it saves the original coordinate once and skips all wall writes
until retrieval reports the error. Otherwise each thread adds its own normal
force and each block sums its energies, with zero from inactive lanes.
This costs two linear passes and constant persistent storage per wall.
