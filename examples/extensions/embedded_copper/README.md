# Restart a copper cluster on a thermoplastic solid

Build this standalone example against an installation from the same checkout
with double precision, MD, FEM and IO. It uses the internal CPU
`EmbeddedStep` interface, which may change across builds. The commands below
assume little-endian Linux, Python 3.11 or later and a local filesystem with
directory locks, atomic rename and directory synchronization.
It is not built on Apple silicon, where `long double` has no more digits than `double`.

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/install
cmake --build build
export OMP_NUM_THREADS=1
mkdir job
python3 run.py build/embedded-copper job 0
python3 run.py build/embedded-copper job 8
python3 run.py build/embedded-copper job 16
python3 run.py build/embedded-copper job 16
```

The target is an **absolute macro step**. Step zero fits the solid. Each
subsequent step brackets four fast Verlet increments with slow solid kicks
and finishes with heat exchange and diffusion. At the default 0.5 fs fast
step, the third command that runs the solver ends at 32 fs. The last call
checks the saved endpoint again without advancing or writing another record.
The output gives cumulative heat into the atoms, cumulative plastic loss
(including any initial projection loss) and the temperature of the last node.

## Model and optional input

The synthetic initial state stretches a 446-site FCC crystal by 0.6% along
z. A fixed seed draws velocities with nominal widths for 450 K above the
interface and 300 K below it. The bottom plane is fixed. Projection changes
the temperature. This initial state has not been equilibrated.

The nonperiodic model retains 243 explicit atoms. The lower 203 sites move
with a 2 by 2 by 2 Hex8 solid. The fast interaction uses a switched
Sutton–Chen potential and an objective preload. Each brick carries eight
small-strain J2 histories. The thermal patch tracks 24 selected atoms.
Use this small example to explore continuation. Large rotations, material
calibration and long-time stability are outside its scope.

To use another initial state, pass the same `--input initial.bin` on **every**
call in a new job. Keep the lattice, species, mesh, tags and selection from
`crystal()`. The file contains exactly 3975 little-endian binary64 values.
Coordinates are in Å and velocities in Å/fs. All vectors are xyz triples.

| Count | Fields per row |
|---|---|
| 1 | Fast step in fs, 0.5 or 0.25 |
| 203 | Tag, reference position, current position, velocity |
| 243 | Tag, thermal selection (0 or 1), current position, velocity |

## Checkpoint ownership

Use a dedicated, trusted directory. Keep the same machine, executable,
Python and floating-point environment. The caller locks the directory for
one writer and keeps the initial state separate. The C++ process projects
this origin on each call and checks the saved model, fields, checksum and
step before continuing. It emits one endpoint only after reaching the target.
A failed run can lose progress since the previous published endpoint.

The caller writes and syncs a new immutable `endpoint-*` file, syncs the
directory, then writes and syncs a temporary index. It atomically replaces
`CURRENT` and syncs the directory again. A reader opens `CURRENT` once
and follows the named file. Old and interrupted files remain in place.
An absent index starts a fresh run. Never delete the index to resume.

If the last sync fails, the new index is visible but its durability is
uncertain. Retry the same absolute target. A lower target is rejected.
Protect the index independently. It binds the input and executable hashes
to a step, filename, length and CRC-64. These checks detect accidental
damage. They cannot authenticate a modified index or detect rollback of
the whole directory. No power-loss or network filesystem guarantee is implied.
