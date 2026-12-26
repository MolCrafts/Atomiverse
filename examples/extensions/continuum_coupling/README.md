# Three-dimensional atomistic–continuum coupling

Exchange three-component motion and reactions with an external solid
solver while Atomiverse advances a persistent MD trajectory. Build this
standalone example against a double-precision CPU MD installation.
Python 3 and its standard library suffice for the reference partners.

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/install
cmake --build build
ctest --test-dir build -V
OMP_NUM_THREADS=1 python3 elastic_block.py build/surface-3d
```

## Connecting a solid solver

1. Select boundary atoms by tag. Locate each reference site on the solid
   mesh and evaluate its shape functions there. Supply one sparse row per
   site. The partner owns geometry search and mesh connectivity.
2. Start one surface-3d process. Write the setup below and flush. Read the
   greeting before sending the first frame. Use zero-based indices and
   reduced LJ units throughout.
3. At each sample send current node positions X (reference plus displacement).
   Read the forces on those same nodes. Apply them once as external loads.
   To reproduce the reference integration, complete the preceding velocity
   half-step, start the next one and drift the solid nodes. The MD process
   applies the opposite kicks around its velocity Verlet step.
4. Close after the final reply. A failed process invalidates that step.
   Restart from the initial state to replay. There is no rollback command.

### Setup and frames

Separate ASCII fields with whitespace. End every record with a newline.
Each setup row and each step uses exactly one line, without blank lines.
Missing or extra fields cause the endpoint to close the connection.
A, N, S, B and L denote atom, node, coupled site, bond and time-step counts.

```text
ATV-SOLID 1 lj 3
A N S B L dt stiffness
x y z vx vy vz mass                      (A rows in atom tag order)
tag_a tag_b                              (B rows)
tag degree node_0 weight_0 ...           (S rows, distinct atom tags)
```

The greeting is `ATV-SOLID-READY 1 lj 3`. For steps 0 through L inclusive,
write the step index and N xyz triples in node order. Each one-line reply
contains that index, total interface spring energy, N force triples in
node order, then A diagnostic sextuples (x y z vx vy vz) in tag order.
Velocities are measured at the integer time. Flush before waiting for a
reply. Invalid records return exit code 1. Inputs are trusted local data.

### Mechanics and limits

`coupling_interface.h` provides a reusable, example-local C++20 map.
`Interface::interpolate` applies H to vectors. `Interface::reactions`
applies its transpose to site forces. The map accepts different row sizes
and noncoplanar nodes. Rows must sum to one. With boundary atom positions
x and positive scalar stiffness k the chosen contact law is

    gap = x - H X
    U = k/2 sum |gap|²
    F_solid = Hᵀ (k gap)       F_atom = -k gap

This preserves virtual work, total force and torque. Coincident reference
sites give zero initial spring forces. Weights are fixed throughout the
run. The mapping can be reused with other force laws. The executable uses
harmonic bonds with unit stiffness and rest length, a finite cluster in a
64-unit box, and atom coordinates strictly inside (−15,15) to keep short
bonds away from periodic images. Use distinct bonded positions, positive
masses, at least one bond and a stable step below one. The client selects
the step for both systems. No remeshing, fracture, thermal reservoir or
time-step negotiation is implemented by this mechanical endpoint.

### Reference cases

`elastic_block.py` uses one small-strain linear tetrahedron of unit density
and unit Lamé coefficients. One vertex is fixed. Four contact atoms follow
three free face nodes through barycentric interpolation. A fifth atom is
only bonded to the cluster. A separate trajectory advances both the
cluster and the tetrahedron without using any endpoint replies. Halving the step checks second-order energy
convergence. `check_interface.py` exercises a second topology, virtual
work, resultant, torque and malformed input.

## One-dimensional regression

The driven-chain endpoint retains its own scalar protocol. The reference
partner is one clamped bar element with unit stiffness and lumped end mass
1/2. It checks the response against a monolithic Verlet update.

Try a prescribed displacement directly.

```sh
OMP_NUM_THREADS=1 ./build/driven-chain <<'INPUT'
ATV-FEA-COUPLING 1 lj 1
2 2 0.25
0 0
0
0.01
0
INPUT
```

### Scalar exchange

Use reduced units throughout. The first line is the versioned handshake
`ATV-FEA-COUPLING 1 lj 1`. The next line contains the atom count, number of
steps and time step, followed by one initial axial velocity per atom in tag
order. Atomiverse replies with `ATV-FEA-COUPLING-READY 1 lj 1` before sending
frames. At equilibrium the atoms are one unit apart. The free left end has
half mass and all other atoms have unit mass. Internal bonds
and the link from the last atom to the external face have unit stiffness.

For each step from zero through the final step, send one face displacement
and read one line of output. The first two fields are the step index and
the signed force **on the face**, equal to the last atom's displacement
minus the face displacement. The rest are displacement and velocity pairs
in tag order for diagnostics. Flush each request before reading.

At time zero the program reports the initial state. At each subsequent
exchange it completes the preceding velocity Verlet step with the new
boundary force before reporting the state. The chain receives the opposite
force. A partner using the same scheme can predict its new displacement
from the previous force, then complete its velocity update on receipt of
the new force. The displacement sequence above moves the boundary to the
right for a single sample. The middle response has force -0.01 on the
face and velocity +0.00125 on the terminal atom.
