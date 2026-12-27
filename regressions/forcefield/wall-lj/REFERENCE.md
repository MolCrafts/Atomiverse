# Fixed LJ 9-3 and 12-6 walls

## External reference

Run `python tools/lammps_oracle/pin_wall_lj.py` from the repository root
with single-rank LAMMPS 22 Jul 2025 Update 4 (20250722). The script uses
the face geometries from `pin_steele.py` and fills
`tools/lammps_oracle/inputs/wall-lj/in.wall`. Its stdout is
[lammps-20250722.jsonl](lammps-20250722.jsonl). Lines 1–41 cover LJ 9-3,
lines 42–82 LJ 12-6. For example, line 2 reports PE −0.010472723893850398 eV,
Fx 0.0034726597115904007 eV/Å and Pxx 0.5093823653326646 bar.

Each style includes six displaced faces, isolated points and slabs at
3, 5, 11.9999, 12 and 12.25 Å, two contact errors, a two-face corner and
one NVE step from rest (0.001 ps). The pressure tensor comes from
`compute tensor all pressure NULL fix`. Multiply each component by
volume in Å³ and divide by 1602176.5 (LAMMPS metal, `src/update.cpp`)
to recover the extensive virial in eV. Only the fixed walls contribute.

## Algorithm

See LAMMPS `src/fix_wall.cpp` (post_force), `src/fix_wall_lj93.cpp` and
`src/fix_wall_lj126.cpp` (precompute, wall_particle), and `Fix::v_tally`
in `src/fix.cpp`. For side s = −1 (low) or +1 (high), the signed distance
is d = s(plane − x). Reject d ≤ 0 before depositing any part of that face.
Ignore d ≥ cutoff. For the remaining atoms use

- V(d) = A/dᵖ − B/dᑫ with (p,q) = (9,3) and (A,B) = (2εσ⁹/15, εσ³),
  or (12,6) and (4εσ¹², 4εσ⁶).
- U = V(d) − V(cutoff). With g = −V′(d), the atom receives −s g and the
  plane receives s g. The axial virial is (x − plane) F = d g.

Both exponent pairs differ by six, so energy and force share the same
inverse sixth power. Validation and accumulation take two linear scans
per face with constant scratch per thread.

## Public replay

With the FP64 Python extension and matching molpy installed, run
`python regressions/forcefield/wall-lj/replay_python.py` from the repository
root. The [Python client](replay_python.py) checks all 82 records through
`Evaluate` and `MD`, including the last reaction on each borrowed face.
Python `set_thermo(1)` prints step 1 with the default energy columns.
MD exports the extensive virial directly in `frame.meta["stress"]` on
that step. The comparison uses the six LAMMPS pressure components converted
as above. As a negative control the client increases the cutoff by one
floating-point increment and requires the exact-cutoff force check to fail
for each style.

Compile [wall_lj.cpp](wall_lj.cpp) as a C++20 client linked with
`atomiverse` (MD, Evaluate, FP64). From this directory run

```sh
python - <<'PY' | ATV_LOG_LEVEL=off ./wall_lj
import json
for line in open("lammps-20250722.jsonl"):
    p = json.loads(line)
    print(p["style"], p["case"], len(p["walls"].split()) // 5, p["walls"],
          len(p["xyz"]), *([p["ftm2v"]] if "ftm2v" in p else []), *sum(p["xyz"], []))
PY
```

Each line returns the diagnostic string or an array containing PE, force
triples in tag order, six virials (xx, yy, zz, xy, xz, yz), then axial
reactions in face order. MD appends the final position and velocity
(Å, Å/ps). To match acceleration units exactly, the client multiplies
39.948 by the ratio of Atomiverse's metal velocity impulse factor to the
recorded LAMMPS ftm2v. This preserves the force-to-acceleration ratio
for both Verlet kicks without changing the wall potential.

Require finite values, relative error ≤ 1e-8 per nonzero component and
exact zeros elsewhere. The on-plane and behind-plane records require
the recorded error. Including the cutoff in the contact loop must fail
the xlo/cut comparison for each style.

For the CUDA replay compile the same client as CUDA C++20 with
`WALL_LJ_CUDA` defined. Compare each FP64 output with the CPU replay
at 1e-9 relative error, retaining exact zeros. A first kernel selects
the lowest offending local row by atomic minimum. A second kernel on
the same stream records the first failed step's coordinate or assigns
one atom per thread and reduces the reaction, energy and axial virial
per block. Tail lanes contribute zeros. Both passes are linear in local
atom count, with one persistent record per face.
