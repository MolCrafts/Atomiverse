# Three-dimensional atomistic–continuum coupling

Exchange three-component motion and reactions with an external solid
solver while Atomiverse advances a persistent MD trajectory. If the finite
elements of Atomiverse will do, use `ElasticSolid` instead, without a second
process ([guide](../../../docs/user-guide/finite-elements.md#tie-atoms-to-a-moving-solid)).
Build this standalone example against a double-precision CPU installation with
MD and FEM. Python 3 and its standard library suffice for the reference partners.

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

The springs are `cpu::ContinuumTie`, whose rows in the block `ties` are the rows
of H above. `SolidMotion` sets the nodes before each force evaluation and
`SolidReply` sends the forces on them after each step. Rows may differ in size
and nodes need not be coplanar. Rows must sum to one. With boundary atom
positions x and positive scalar stiffness k the contact law is

    gap = x - H X
    U = k/2 sum |gap|²
    F_solid = Hᵀ (k gap)       F_atom = -k gap

This preserves virtual work, total force and torque. Coincident reference
sites give zero initial spring forces. Weights are fixed throughout the
run. The executable uses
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

## In one dimension

`elastic_bar.py` speaks the same protocol with one node on the x axis. Its solid
is one clamped bar element with unit stiffness and lumped end mass 1/2, tied to
the last atom of a two-atom chain. The free atom has half mass. It checks every
step against a monolithic Verlet update and the work done at the interface.
