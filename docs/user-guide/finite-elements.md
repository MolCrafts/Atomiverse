# Finite elements

`StaticProblem` solves the static problem `K u = f` on a mesh: how a body
deforms under a load, or how heat spreads through it. There is no time step and
no driver loop. [`ElasticModes`](#find-the-vibration-modes) computes natural
frequencies and mode shapes. [`ElasticSolid`](#tie-atoms-to-a-moving-solid) moves an elastic
mesh together with atoms. What is available on which backend is on the
[roadmap page](../roadmap/finite-elements.md).

## Assemble a problem

A static problem has three required parts. Each has its own setter and can be replaced without
touching the other two.

| Setter | Part | Choices |
|---|---|---|
| `set_element` | shape functions, quadrature points, faces | `LinearSegment`, `LinearTriangle`, `LinearTetrahedron`, `QuadraticTetrahedron`, `LinearHexahedron`, `QuadraticHexahedron` |
| `set_weak_form` | unknowns at a node, material | `AxialBar`, `EulerBernoulliBeam`, `Elasticity`, `ThinShell`, `Conduction` |
| `set_linear_solver` | solution of `K u = f` | `ConjugateGradient`, `BandCholesky`, `SparseCholesky` |

=== "Python"

    ```python
    from atomiverse.finite_element import (
        BandCholesky,
        Elasticity,
        QuadraticTetrahedron,
        StaticProblem,
    )

    problem = StaticProblem()
    problem.set_element(QuadraticTetrahedron())
    problem.set_weak_form(Elasticity(youngs_modulus=70e9, poisson_ratio=0.33))
    problem.set_linear_solver(BandCholesky())
    residual = problem.run(frame)
    ```

=== "C++"

    ```cpp
    using namespace ATV::cpu::fem;

    StaticProblem problem;
    problem.set_element(std::make_shared<QuadraticTetrahedron>());
    problem.set_weak_form(std::make_shared<Elasticity>(70e9, 0.33));
    problem.set_linear_solver(std::make_shared<BandCholesky>());
    const double residual = problem.run(frame);
    ```

`run` writes the solution to the frame and returns the relative residual, which
it computes itself. It throws when the residual exceeds the tolerance given to
`StaticProblem`; the usual cause is a body that is still free to move.

Linear tetrahedra can be too stiff in bending. Use quadratic elements or,
for nearly incompressible materials, try the
[nodal rule](#nearly-incompressible-linear-tetrahedra).

### Bending with eight nodes

Standard linear hexahedra can predict too little bending because the
trilinear displacement field introduces spurious shear. For an eight-node
mesh, choose enhanced strain with `Elasticity` to reduce this effect.

```python
import atomiverse as atv

fem = atv.finite_element
element = fem.LinearHexahedron(strain=fem.HexahedronStrain.Enhanced)
problem = fem.StaticProblem()
problem.set_element(element)
problem.set_weak_form(fem.Elasticity(youngs_modulus=12e9, poisson_ratio=0.0))
problem.set_linear_solver(fem.BandCholesky())
```

Use the same mesh, displacements [m] and forces [N] as for the standard
brick. Read the choice from `element.strain`. The default
`HexahedronStrain.Standard` also supports conduction. Quadratic elements
remain an option for bending, especially on tetrahedral meshes.

The enhanced brick integrates eight Gauss points. Three vector modes
supply the missing changes of slope within each cell. Their gradients
are proportional to the centered reference coordinates, with the
center Jacobian determinant divided by the local determinant. This makes
their volume averages zero even for warped cells, so a uniform stress
does no work on them. Eliminating the nine amplitudes in each cell
leaves the same 24 nodal unknowns. The modes change only the stiffness.
Mass and interpolation at ties still use the trilinear shape functions.

For a rectangular beam under a pure end moment $M$ with Poisson ratio
zero, the exact tip deflection is $M L^2/(2 E I)$. The
[cantilever example](https://github.com/MolCrafts/Atomiverse/blob/dev/examples/python/cantilever.py)
uses a transverse force instead, so its reference includes shear deflection.
Run `python examples/python/cantilever.py` to compare both brick formulations
on the same meshes.

### Choosing a solver

`BandCholesky` needs memory in proportion to the bandwidth, so number the nodes
along the longest side of the body. `ConjugateGradient` needs memory for the
nonzero entries only.

Use `SparseCholesky()` for a direct solve when connected nodes can be far
apart in the Frame. For example, the middle of this two-segment bar is
stored last. The end displacements give a linear field, and the unit
point load adds another 0.5 m at the middle.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
nodes, elements = molpy.Block(), molpy.Block()
nodes["x"] = np.array([0.0, 2.0, 1.0])
nodes["y"] = np.zeros(3)
nodes["z"] = np.zeros(3)
nodes["ux"] = np.array([2.0, 3.0, 0.0])
nodes["ux_held"] = np.array([1, 1, 0], dtype=np.int32)
nodes["ux_load"] = np.array([0.0, 0.0, 1.0])
elements["nodes"] = np.array([[0, 2], [2, 1]], dtype=np.uint64)
frame["nodes"], frame["elements"] = nodes, elements

fem = atv.finite_element
problem = fem.StaticProblem(tol=1e-10)
problem.set_element(fem.LinearSegment())
problem.set_weak_form(fem.AxialBar(axial_stiffness=1.0))
problem.set_linear_solver(fem.SparseCholesky())
residual = problem.run(frame)
np.testing.assert_allclose(frame["nodes"]["ux"], [2.0, 3.0, 3.0])
```

The solver reorders only the free equations. In each connected component
it eliminates the two sides of a breadth-first level before that level
(George, 1973, nested dissection). It factors $P K P^T = L D L^T$ with
unit lower triangular $L$ and diagonal $D$ (Davis, 2005, Algorithm 849).
Triangular solves and inverse permutation restore the original node order.
For $n$ equations and $c_j$ entries below the diagonal in factor column
$j$, storage and substitution cost $O(n + \sum_j c_j)$ and numerical
factorization costs $O(n + \sum_j c_j^2)$. Elimination can create new
entries (fill), so a heavily connected mesh can still need substantial memory.

Constrain every component to remove rigid motion or an arbitrary temperature
offset. The reduced matrix must be positive definite. For example, fixing
one bar still leaves any disconnected, unsupported bar free to translate.
`SparseCholesky` accounts for roundoff in earlier pivots when checking each
diagonal update. A nonpositive pivot or one indistinguishable from roundoff
raises `RuntimeError` even at zero load and leaves the Frame unchanged.
The solver applies no regularization. `StaticProblem` checks the reduced
residual before writing any solution.

## Nearly incompressible linear tetrahedra

When Poisson's ratio approaches 0.5, the bulk modulus grows large. Penalizing
every tetrahedron's change of volume separately can make a bent mesh much too
stiff (volumetric locking). With `LinearTetrahedron`, select
`VolumetricStrain.Nodal` to average volume change at shared vertices.

```python
import atomiverse as atv

fe = atv.finite_element
problem = fe.StaticProblem(tol=1e-10)
problem.set_element(fe.LinearTetrahedron())
material = fe.Elasticity(2.998, 0.499, volumetric_strain=fe.VolumetricStrain.Nodal)
problem.set_weak_form(material)
problem.set_linear_solver(fe.BandCholesky())
print(material.bulk_modulus)  # 1499 / 3 in the units of Young's modulus
```

The default `VolumetricStrain.Element` integrates the entire elastic energy
within each element. The nodal rule keeps the deviatoric strain local. For
each vertex $p$ it averages the dilation $\theta_e=\nabla\cdot u_e$ of
incident tetrahedra with weights $w_e=V_e/4$. The total strain energy is

$$
W_p=\sum_{e\ni p}w_e,\qquad
\bar\theta_p=\frac{1}{W_p}\sum_{e\ni p} w_e\theta_e,\qquad
U=\mu\sum_e V_e\,\mathrm{dev}\,\varepsilon_e:\mathrm{dev}\,\varepsilon_e
+\frac{B}{2}\sum_p W_p\bar\theta_p^2 .
$$

The bulk modulus is $B=E/[3(1-2\nu)]$. Computing it directly from Young's
modulus and Poisson's ratio avoids cancellation in $\lambda+2\mu/3$ near
$\nu=-1$. The nodal rule uses the small-strain average nodal pressure
formulation of Bonet and Burton (1998). For affine displacements all dilations
agree, so both rules give the same forces. Otherwise the bulk energy decreases
by the weighted variance $B\sum_p\sum_{e\ni p}w_e(\theta_e-\bar\theta_p)^2/2$.
Nodes on different elements sharing a vertex can now couple, increasing the
matrix bandwidth. The rule requires a finite bulk modulus ($-1<\nu<0.5$)
and only accepts four-node tetrahedra.

Run [`python examples/python/tet4_bending.py`](https://github.com/MolCrafts/Atomiverse/blob/dev/examples/python/tet4_bending.py)
from the repository root. The example builds the Frame and compares both
rules on successive meshes at $\nu=0.499$. For curvature $\kappa=0.001$,
the exact displacement $\kappa(-xy,(x^2-z^2)/2,yz)$ gives a tip displacement
of $2\kappa$ and load work of $\mu\kappa^2/3$. The example checks both
errors against 2% on the finest nodal mesh. A small linear solver residual
alone gives no bound on the discretization error.

## The mesh is a Frame

Python takes a `molpy.Frame`, C++ a `cpu::Frame`, with the same blocks and
columns. All columns of the chosen weak form are required.

| Block | Column | molpy dtype | Content |
|---|---|---|---|
| `nodes` | `x`, `y`, `z` | float64 | position |
| | `X` | float64 | the unknown: input where held, solution elsewhere |
| | `X_load` | float64 | applied load |
| | `X_held` | int32 | nonzero where the unknown is held |
| `elements` | `nodes` | uint64 | node rows, shape (elements, nodes per element) |

| Weak form | `X` | Load |
|---|---|---|
| `Elasticity` | `ux`, `uy`, `uz` [m] | force [N] |
| `ThinShell` | `ux`, `uy`, `uz` [m], `slope_x`, `slope_y` [dimensionless] | force [N] on displacement, moment [N m] on slope |
| `AxialBar` | `ux` [m] | force [N] |
| `EulerBernoulliBeam` | `ux`, `uy` [m], `rotation_z` [rad] | force [N] on displacement, moment [N m] on rotation |
| `Conduction` | `temperature` [K] | heat flow [W] |

SI units are named here, but any consistent unit system works.

The nodes of an element follow the order of `element.nodes()`, which is that of
VTK. A pressure becomes node loads through `element.faces()`: every node of a
loaded face takes its share of pressure × area.

## Prescribe heat flux on a solid

With `Conduction(k)`, supply conductivity $k$ in W/(m K) and hold at least
one temperature in each connected solid. Keep `nodes.temperature_load` in
watts, using zeros where no nodal source acts. To prescribe a uniform heat
flux on each selected face, add a `heat_flux` block with one row per face.

| Column | dtype | Meaning |
|---|---|---|
| `element_row` | int32 | Zero-based row in `elements` |
| `face` | int32 | Zero-based index in `element.faces()` |
| `flux` | float64 | Power per physical area [W/m²], positive into the solid |

Omit the block when there are no loaded faces. Unlisted faces are insulated
unless you supply another load or hold the temperature. Use a conforming mesh
of linear or quadratic tetrahedra or hexahedra. Each selected face must be
exterior and appear once, even for zero flux. Triangles must be flat and
quadrilaterals must be parallelograms, with quadratic nodes at edge midpoints.
The solver checks distortion against the local face edges. On refined meshes,
a midpoint may fall exactly halfway between two representable coordinates.
Either rounded value is valid. Translating the mesh does not increase the
tolerance for a misplaced corner. If a large offset costs precision, build
the mesh near the origin.
Tetrahedral face $i$ is opposite corner $i$. Brick faces follow the low and
high sides of each reference axis in order, so face 1 is at reference $x=1$.

On each face of area $A$, the solver adds $q\int_A N_i\,dA$ to each nodal
load before eliminating held temperatures. Linear nodes share $qA$ equally.
Quadratic triangle corners receive zero and quadratic brick corners receive
$-qA/12$ each. Each midside node receives $qA/3$. These are the integrals
of the shape functions on an affine face. The powers sum to $qA$ and the
input loads stay unchanged on repeated solves.

Tilt a 2 m slab and put 12 W/m² into its 6 m² end. Fourier's law gives
$T(s)=300+qs/k$ along the slab, so the heated face reaches 306 K.

```python
import atomiverse as atv
import molpy
import numpy as np

fe = atv.finite_element
element = fe.QuadraticHexahedron()
frame = molpy.Frame()
fe.add_brick_mesh(frame, element, (1, 1, 1), (0, 0, 0), (2, 3, 2))
nodes = frame["nodes"]
xyz = np.column_stack([nodes[d] for d in "xyz"])
s = xyz[:, 0]
tilted = xyz @ np.array([[2, 2, 1], [-2, 1, 2], [1, -2, 2]]) / 3
for d, values in zip("xyz", tilted.T, strict=True):
    nodes[d] = values.copy()
nodes["temperature"] = np.where(s == 0, 300.0, 0.0)
nodes["temperature_held"] = (s == 0).astype(np.int32)
nodes["temperature_load"] = np.zeros(len(s))
boundary = molpy.Block()
boundary["element_row"] = np.array([0], dtype=np.int32)
boundary["face"] = np.array([1], dtype=np.int32)
boundary["flux"] = np.array([12.0])
frame["heat_flux"] = boundary

problem = fe.StaticProblem(tol=1e-10)
problem.set_element(element)
problem.set_weak_form(fe.Conduction(4.0))
problem.set_linear_solver(fe.BandCholesky())
assert problem.run(frame) < 1e-10
np.testing.assert_allclose(frame["nodes"]["temperature"] - 300, 3 * s, rtol=1e-8, atol=0)
```

## Load, unload and reload a plastic solid

Use `J2Plasticity` for a small-strain solid with associative von Mises flow
and linear isotropic hardening. Set a standard tetrahedron or hexahedron and
a linear solver. The material takes Young's modulus $E$, Poisson's ratio
$-1 < \nu < 1/2$, initial yield stress $Y$ and hardening modulus $H$.
The three stress parameters must be positive. The yield strength is
$Y+H\alpha$ at accumulated equivalent plastic strain $\alpha$. With free
lateral contraction the axial slope during plastic loading is $EH/(E+H)$.
Elastic unloading has slope $E$.

Here a unit tetrahedron is stretched along x. The y and z tips can
contract freely. Lengths are in mm, forces in N and stresses in MPa.
The second increment unloads the solid to zero stress at a permanent
axial strain of 0.002. Reloading then raises the stress to 250 MPa.

```python
import atomiverse as atv
import molpy
import numpy as np

fe = atv.finite_element
element = fe.LinearTetrahedron()
problem = fe.J2Plasticity(200000, 0.3, 200, 20000)
problem.set_element(element)
problem.set_linear_solver(fe.BandCholesky())

frame = molpy.Frame()
nodes = molpy.Block()
for axis, coord in zip("xyz", element.nodes().T, strict=True):
    nodes[axis] = coord.copy()
    nodes["u" + axis] = np.zeros(4)
    nodes[f"u{axis}_held"] = ((coord == 0) | (axis == "x")).astype(np.int32)
    nodes[f"u{axis}_load"] = np.zeros(4)
frame["nodes"] = nodes
frame["elements"] = {"nodes": np.array([[0, 1, 2, 3]], dtype=np.uint64)}
points = molpy.Block()
for suffix in ("xx", "yy", "zz", "xy", "yz", "xz"):
    points["plastic_" + suffix] = np.zeros(element.points_per_element)
points["equivalent_plastic_strain"] = np.zeros(element.points_per_element)
frame["j2"] = points

for strain in (0.0032, 0.002, 0.00375):
    frame["nodes"]["ux"] = strain * frame["nodes"]["x"]
    residual = problem.run(frame)
    print(strain, frame["j2"]["stress_xx"][0], residual)
```

Supply **total** loads and prescribed displacements at each target.
Keep the reference coordinates, connectivity, material and quadrature
order fixed. The `j2` block has one float64 scalar per field and point.
For element row $e$ and local point $i$ in `Element::points()` order, use
row $e$ times `element.points_per_element` plus $i$. Both plastic strain
and equivalent strain are dimensionless. Shear entries are tensor components
(half the engineering shear strain). Start with zero history or restart
from a saved Frame. Each successful call writes free displacements, updates
the seven history fields and supplies six `stress_*` columns with the same
suffixes as plastic strain. Read the updated block from the Frame.

At fixed committed plastic strain $\varepsilon^p_n$, the trial deviator is
$s_t=2G\,\mathrm{dev}(\mathrm{sym}\nabla u-\varepsilon^p_n)$ with shear
modulus $G=E/[2(1+\nu)]$. If $q=\sqrt{3s_t:s_t/2}$ exceeds $Y+H\alpha_n$,
the radial return gives $\Delta\alpha=(q-Y-H\alpha_n)/(3G+H)$ and
$\Delta\varepsilon^p=3\Delta\alpha\,s_t/(2q)$. Otherwise history stays
fixed. The [consistent tangent](https://doi.org/10.1016/0045-7825(85)90070-2)
retains the elastic bulk modulus. During plastic flow its deviatoric
eigenvalues are $2GH/(3G+H)$ along $s_t$ and $2G(1-3G\Delta\alpha/q)$
in perpendicular directions.

The first correction uses the elastic stiffness to avoid choosing a
loading direction from roundoff at yield. Later Newton corrections use
the consistent tangent. Every trial uses the same committed history
and the actual returned stress. The solver halves a correction if it
fails to reduce the free force imbalance sufficiently. The returned residual is the norm of the free
force imbalance divided by the norm of the applied free loads. When those
loads vanish, the denominator is $Y V^{2/3}$ for reference volume $V$.
Support reactions are excluded. Even a fully prescribed mesh updates its
history. After at most `max_iter` corrections (default 30), the reassembled
residual must be strictly below `tol` (default `1e-12`). If a solve fails,
the submitted Frame is unchanged. Retry with smaller increments if needed.
Use adequate supports and resolve changes in loading direction with separate
increments. This formulation excludes enhanced strain, large deformation,
perfect plasticity and contact.

## Press a bar against a rigid plane

Use `set_contact` to add one frictionless plane to a small-strain
`Elasticity` problem in three dimensions or to an `AxialBar` of
`LinearSegment` elements parallel to x. For the bar the normal must
point along positive or negative x. The plane normal is normalized once.
The offset $h$ is a signed distance along that unit normal $n$.

Here the tip starts 0.01 m from the plane. Moving the other end by
−0.03 m compresses the 2 m bar by 0.02 m and produces a 2 N contact force.

```python
import atomiverse as atv
import molpy
import numpy as np

fe = atv.finite_element
frame = molpy.Frame()
nodes, elements = molpy.Block(), molpy.Block()
nodes["x"] = np.array([0.0, 1.0, 2.0])
nodes["y"] = np.zeros(3)
nodes["z"] = np.zeros(3)
nodes["ux"] = np.array([0.0, 0.0, -0.03])
nodes["ux_load"] = np.zeros(3)
nodes["ux_held"] = np.array([0, 0, 1], dtype=np.int32)
nodes["contact_candidate"] = np.array([1, 0, 0], dtype=np.int32)
elements["nodes"] = np.array([[0, 1], [1, 2]], dtype=np.uint64)
frame["nodes"], frame["elements"] = nodes, elements

problem = fe.StaticProblem(tol=1e-11)
problem.set_element(fe.LinearSegment())
problem.set_weak_form(fe.AxialBar(200.0))
problem.set_linear_solver(fe.BandCholesky())
problem.set_contact(fe.RigidPlane((1, 0, 0), -0.01))
residual = problem.run(frame)
print(frame["nodes"]["ux"])  # [-0.01, -0.02, -0.03]
print(frame["nodes"]["contact_fx"])  # [2, 0, 0]
print(frame["nodes"]["support_fx"])  # [0, 0, -2]
```

Only nodes marked 1 in the scalar int32 `contact_candidate` column
obey the Signorini conditions

$$
g_i = n\cdot(X_i+u_i)-h \ge 0,\qquad
\lambda_i \ge 0,\qquad g_i\lambda_i=0 .
$$

Mark every other node 0. Leave a component along the normal free at each
candidate. Prescribed displacements must remove all rigid motion even
when the contact opens. Each run starts with a fresh contact set.
Read `problem.contact` to inspect the plane. With `set_contact(None)`
(the default), the solve ignores all contact columns and leaves any
previous reactions untouched.

All seven output columns are float64. `contact_gap` gives $g_i$ in metres
at every node, including unmarked nodes, which may cross the plane.
`contact_fx`, `contact_fy`, `contact_fz` give $\lambda_i n$ in newtons on
the body, zero off contact. `support_fx`, `support_fy`, `support_fz` give
$Ku-f-\lambda n$ on held components and zero elsewhere. Loads are unchanged.

The active set minimizes $u^T K u/2-f^T u$ under these constraints.
A sparse Cholesky pivot check verifies the open stiffness, including
when using an iterative solver. For each closed node, eliminate the
largest free normal component to obtain $u=b+Ty$ on free coordinates.
The chosen solver solves $T^TKT y = T^T(f-Kb)$. Each row of $T$ has at
most two entries, so each stored stiffness entry contributes to at most
four transformed entries. Move to the first blocking plane constraint
and activate simultaneous hits together. At a feasible minimum release
the most tensile contact, repeating until all reactions are admissible.

With contact, `run` checks the largest component of free equilibrium error,
net force imbalance, penetration, tension and complementarity before
writing results. It returns their maximum after scaling lengths by the
largest mesh extent and forces by the largest of applied force components,
reaction magnitudes and maximum absolute stiffness entry times largest
prescribed displacement. For zero force scale use stiffness times mesh
extent. Divide complementarity by the product of the scales. An error
above `tol`, a singular system or failure of the active set to converge
raises an exception.

## Generate a brick mesh and solve for temperature

Use `atv.finite_element.add_brick_mesh(frame, element, counts, lower, upper)`
to divide an axis-aligned box into uniform cells. Give three positive cell
counts and two finite corners in x, y, z order. Each upper coordinate must
exceed the lower one, with enough precision to distinguish adjacent nodes.
`LinearHexahedron` shares corners and `QuadraticHexahedron` also shares edge
midpoints. The generator computes each midpoint from the stored endpoints
so that rounding on refined meshes preserves the geometry required for
face heat flux. Both strain options of the linear brick give the same mesh.

The call returns `None` and adds positions and connectivity in place. It
requires both mesh blocks to be absent and preserves atoms, box, metadata
and other blocks. Select boundaries by coordinate. The generator numbers
nodes in layers along the axis with the most cells to keep the band solver's
memory use small.

For steady conduction with constant conductivity and no sources, the
temperature $T = 10 + 2x + 3y + 5z$ satisfies Laplace's equation. Prescribe it
on all six faces and solve for the 35 interior temperatures.

```python
import atomiverse as atv
import molpy
import numpy as np

fe = atv.finite_element
frame = molpy.Frame()
element = fe.QuadraticHexahedron()
lower, upper = (1, 2, 3), (5, 11, 19)
fe.add_brick_mesh(frame, element, (2, 3, 4), lower, upper)
nodes = frame["nodes"]
xyz = np.column_stack([nodes[d] for d in "xyz"])
boundary = np.any((xyz == lower) | (xyz == upper), axis=1)
exact = 10 + xyz @ [2, 3, 5]
nodes["temperature"] = np.where(boundary, exact, 0.0)
nodes["temperature_held"] = boundary.astype(np.int32)
nodes["temperature_load"] = np.zeros(len(xyz))

problem = fe.StaticProblem(tol=1e-10)
problem.set_element(element)
problem.set_weak_form(fe.Conduction(1.0))
problem.set_linear_solver(fe.BandCholesky())
assert problem.run(frame) < 1e-10
np.testing.assert_allclose(frame["nodes"]["temperature"], exact, rtol=1e-8, atol=0)
```

For the eight-node version, use `fe.LinearHexahedron()` with the default
strain option. The same boundary conditions leave six interior nodes.

## Bend a planar beam

Pair `LinearSegment` with `EulerBernoulliBeam(axial_stiffness, flexural_rigidity)`
for static extension and bending of slender beams in the xy plane. Supply
positive, finite $EA$ [N] and $EI$ [N m²], where $A$ is the cross-sectional
area and $I$ its second moment about the bending axis. The model assumes small
strains and rotations and neglects transverse shear.

Each joint shares `ux`, `uy` and `rotation_z` across all incident segments, so
it transmits a moment even if a segment's node order is reversed. A positive
`rotation_z_load` turns the joint counterclockwise about +z. Set a field's
`_held` column to 1 to prescribe its value. A clamp holds all three fields.
`StaticProblem` requires at least one held value of each field, so it cannot
solve a beam with every rotation free.

This 5 m cantilever has a joint 2 m from the clamp. A 0.6 N tip force points
along the transverse normal $(-4/5,3/5)$. The tip deflection is
$PL^3/(3EI)=0.025$ m and the tip rotation is $PL^2/(2EI)=0.0075$ rad.

```python
import atomiverse as atv
import molpy
import numpy as np

fem = atv.finite_element
frame = molpy.Frame()
nodes, elements = molpy.Block(), molpy.Block()
nodes["x"] = np.array([0.0, 1.2, 3.0])
nodes["y"] = np.array([0.0, 1.6, 4.0])
nodes["z"] = np.zeros(3)
for name, load in [("ux", -0.48), ("uy", 0.36), ("rotation_z", 0.0)]:
    nodes[name] = np.zeros(3)
    nodes[name + "_held"] = np.array([1, 0, 0], dtype=np.int32)
    nodes[name + "_load"] = np.array([0.0, 0.0, load])
elements["nodes"] = np.array([[0, 1], [2, 1]], dtype=np.uint64)
frame["nodes"], frame["elements"] = nodes, elements

problem = fem.StaticProblem(tol=1e-10)
problem.set_element(fem.LinearSegment())
problem.set_weak_form(fem.EulerBernoulliBeam(axial_stiffness=30000, flexural_rigidity=1000))
problem.set_linear_solver(fem.BandCholesky())
residual = problem.run(frame)
solution = frame["nodes"]
w = -0.8 * solution["ux"][2] + 0.6 * solution["uy"][2]
print(w, solution["rotation_z"][2])
```

The segment geometry and axial displacement are linear. The transverse
displacement is a cubic Hermite polynomial fixed by the transverse displacement
and rotation at each end. This represents the exact bending field under an end
force or couple on a straight uniform cantilever, even with unequal segments.

## Stretch and bend a flat shell

Pair `LinearTriangle` with `ThinShell(youngs_modulus, poisson_ratio, thickness)`
for a flat, isotropic midsurface parallel to the xy plane. Use small strains
and small slopes. Each triangle has constant membrane strain and discrete
Kirchhoff bending. The slopes $\beta=(\partial_x u_z,\partial_y u_z)$ are
positive derivatives. A positive `slope_x_load` does positive work as
`slope_x` increases. The slopes do not represent rotations about the named
axes. This model omits transverse shear, initial curvature and large rotations.

For modulus $E>0$, Poisson ratio $-1<\nu<1/2$ and thickness $h>0$, the
plane-stress law in engineering shear coordinates is

$$
C=\frac{E}{1-\nu^2}
\begin{pmatrix}1&\nu&0\\\nu&1&0\\0&0&(1-\nu)/2\end{pmatrix}.
$$

Integrating through the thickness gives membrane stiffness $hC$ and bending
stiffness $h^3C/12$. Symmetry cancels the coupling. For an edge with outward
unit normal $n$, apply the traction $Nn$ and slope-conjugate moment $Mn$ per
unit length. Split each uniform load equally between the two endpoints.

`StaticProblem` requires at least one held node for each of the five fields.
Set `slope_x_held` and `slope_y_held` to 1 at one or more nodes each. The two
supports can be at different nodes. Fully free slopes are unsupported even
when holding `uz` at three noncollinear nodes prevents both rigid tilts.

This unit square carries tension $N_{xx}=0.225$ and bends cylindrically under
$M_{xx}=8\times10^{-6}$. The transverse moment $M_{yy}=\nu M_{xx}$ keeps the
transverse curvature zero. Hold all five unknowns at the origin and `uy` at
$(1,0)$ to remove the six rigid motions. The remaining values are free.

```python
import atomiverse as atv
import molpy
import numpy as np

fem = atv.finite_element
frame = molpy.Frame()
nodes, elements = molpy.Block(), molpy.Block()
x = np.array([0.0, 1.0, 1.0, 0.0])
y = np.array([0.0, 0.0, 1.0, 1.0])
nodes["x"], nodes["y"], nodes["z"] = x, y, np.zeros(4)
nu, moment = 0.25, 8e-6
loads = {
    "ux": 0.225 * (x - 0.5),
    "uy": np.zeros(4),
    "uz": np.zeros(4),
    "slope_x": moment * (x - 0.5),
    "slope_y": nu * moment * (y - 0.5),
}
for name, load in loads.items():
    nodes[name] = np.zeros(4)
    nodes[name + "_load"] = load
    nodes[name + "_held"] = np.array([1, name == "uy", 0, 0], dtype=np.int32)
elements["nodes"] = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint64)
frame["nodes"], frame["elements"] = nodes, elements

problem = fem.StaticProblem(tol=1e-10)
problem.set_element(fem.LinearTriangle())
shell = fem.ThinShell(11250, nu, 0.02)
problem.set_weak_form(shell)
problem.set_linear_solver(fem.BandCholesky())
residual = problem.run(frame)
print(frame["nodes"]["ux"][2], frame["nodes"]["uz"][2])  # 0.001, 0.0005
```

Read the supplied parameters through the read-only properties
`shell.youngs_modulus`, `shell.poisson_ratio` and `shell.thickness`.
Here $u_x=N_{xx}x/(Eh)$ and $u_z=M_{xx}x^2/(2D)$ with
$D=Eh^3/[12(1-\nu^2)]$. Doubling the thickness halves the extension and
reduces the deflection by a factor of eight. The discrete Kirchhoff triangle
uses the [edge conditions of Batoz, Bathe and Ho (1980)](https://doi.org/10.1002/nme.1620151205).

## Find the vibration modes

Use `ElasticModes` to find the natural frequencies and displacement shapes
of an undamped mesh. For a straight bar along x, pair `LinearSegment` with
`AxialBar` and give mass per length in kg/m. For a solid, pair a volume
element with `Elasticity` and give mass per volume in kg/m³.

This bar has eight equal segments, one fixed end and a free tip.

```python
import atomiverse as atv
import molpy
import numpy as np

fem = atv.finite_element
nodes = molpy.Block()
nodes["x"] = 0.5 * np.arange(9)
for key in ("y", "z", "ux", "ux_load"):
    nodes[key] = np.zeros(9)
nodes["ux_held"] = (np.arange(9) == 0).astype(np.int32)
elements = molpy.Block()
j = np.arange(8, dtype=np.uint64)
elements["nodes"] = np.column_stack((j, j + 1))
frame = molpy.Frame()
frame["nodes"] = nodes
frame["elements"] = elements

problem = fem.ElasticModes(density=4.0)
problem.set_element(fem.LinearSegment())
problem.set_weak_form(fem.AxialBar(axial_stiffness=18.0))
omega, modes = problem.run(frame)
print(omega[0])  # about 0.831703 rad/s
print(modes[0])  # nine displacements, starting with zero
```

A nonzero `X_held` fixes the increment of that component to zero. Leave at
least one component free. The displacement and load columns are required
but their values do not enter the linear vibration problem. The mesh stays
unchanged. You can change the holds and call `run` again.

For $f$ free components out of $D$ total, `omega` has shape `(f,)` and
`modes` has shape `(f, D)`. Rows follow increasing angular frequency
(rad/s in SI), including zero-frequency rigid motions. Each row lists the
components of each node in order (`ux` for bars or `ux, uy, uz` for solids).
The rows have unit modal mass and units of kg⁻¹ᐟ² in SI. Their signs
are arbitrary and a repeated frequency can have different orthonormal bases.

The solver assembles the full stiffness and lumped nodal masses before
restricting to free components. Each component shares its node's mass.
For the reduced matrices $K_f$ and $M_f$, it diagonalizes
$A=M_f^{-1/2}K_f M_f^{-1/2}$. An orthonormal eigenvector $q$ gives
$\phi_f=M_f^{-1/2}q$ with $K_f\phi_f=\omega^2 M_f\phi_f$.
These are continuous-time frequencies of the discrete mesh.
Squared frequencies within $8 f \epsilon \lVert A\rVert_\infty$ of zero
are set to zero, where $\epsilon$ is double-precision machine epsilon.
Larger negative values raise an error. The dense eigensolve takes
$O(f^3)$ time and $O(f^2)$ workspace, plus $O(fD)$ storage for the result.

With 32-bit LAPACK integers, the workspace length $1 + 6f + 2f^2$ limits
the solve to **32,766 free displacement components**, even if more memory
is available. Count one component per bar node or three per solid node,
then subtract each held component. For example, a solid with 10,923 nodes
and three held components has exactly 32,766 free components.

## Tie atoms to a moving solid

Two components join molecular dynamics to a solid, and each works without the
other. `ContinuumTie` holds atoms to points of the solid with springs. A point is
known by the weights `w` of the nodes that carry it, so atoms and nodes need not
match:

$$U_\text{tie}=\sum_t \frac k2\Bigl|x_t-\sum_a w_{ta}\,(X_a+u_a)\Bigr|^2$$

`ElasticSolid` moves the nodes with finite elements. They carry lumped masses,
take the velocity Verlet step of the atoms and add
`uᵀKu/2 − f·u` to the energy. Atoms and nodes feel the exact gradient of the
total, which conserves energy and total force. Both run on the CPU.

=== "Python"

    ```python
    from atomiverse.finite_element import Elasticity, QuadraticHexahedron
    from atomiverse.multiscale import ContinuumTie, ElasticSolid, add_ties

    element = QuadraticHexahedron()
    add_ties(frame, element, atom_tags, points)  # weights from the mesh

    tie = ContinuumTie(stiffness=50)
    solid = ElasticSolid(density=1)
    solid.set_element(element)
    solid.set_weak_form(Elasticity(youngs_modulus=100, poisson_ratio=0.25))

    sim.set_observer(solid)
    sim.set_observer(tie)
    ```

=== "C++"

    ```cpp
    using namespace ATV;
    namespace fem = cpu::fem;

    const auto element = std::make_shared<fem::QuadraticHexahedron>();
    cpu::add_ties(frame, *element, atom_tags, points); // weights from the mesh

    cpu::ContinuumTie tie{/*stiffness=*/50};
    cpu::ElasticSolid solid{/*density=*/1};
    solid.set_element(element);
    solid.set_weak_form(std::make_shared<fem::Elasticity>(100, 0.25));

    sim.set_observer_ref(solid);
    sim.set_observer_ref(tie);
    ```

The Frame of the atoms also holds the mesh and the ties:

| Block | Column | Content |
|---|---|---|
| `nodes` | as above | position, `ux` `uy` `uz` with their `_load` and `_held` |
| | `vx`, `vy`, `vz` | velocity |
| | `fx`, `fy`, `fz` | combined tie and contact force, written at every force evaluation |
| `elements` | `nodes` | node rows |
| `ties` | `atom` | tag of the tied atom |
| | `nodes`, `weights` | nodes that carry its point, and their weights |

`add_ties` writes the block `ties` from the shape functions of the element around
each point. For points on a specified surface, use `add_surface_ties` instead.
List the node rows around each face in either cyclic direction. A triangle
uses linear interpolation and a four-corner face uses bilinear interpolation
even when its corners are out of plane.

```python
from atomiverse.multiscale import add_surface_ties

faces = [[0, 1, 2, 3], [1, 4, 2]]
add_surface_ties(frame, faces, atom_tags, points)
```

Supply one reference point on the surface per distinct atom tag. Python
uses nonnegative 32-bit signed tags. If you supply atoms, give each one an explicit tag. A quadrilateral needs a regular
projection along the center normal or the bilinear cross term. You can
prepare the table from `nodes` alone before loading the atoms. With atoms
present, build the table before domain decomposition. Where faces meet, the
weights must agree on every global node. A point off the surface or a
conflicting match leaves the frame unchanged. Both static and moving solids
read the same table. For a different interpolation, write the table by hand.
The weights of each tie must add up to one. Pad short rows with a node of
weight zero.

- Everything is in the units of the run. Moduli are energies per volume: in
  `metal` units 1 GPa is 0.00624 eV/Å³.
- In one dimension use `LinearSegment` with `AxialBar` along x. The stiffness is
  then a force (modulus times cross-section) and the density a mass per length.
  Across the bar the ties are rigid.
- The time step must also resolve the solid. `ElasticSolid` refuses a step that
  is certain to be unstable. The bound is not sharp, so check the energy.
- Total energy is `kEnergy + kKinetic + solid.last_kinetic_energy()`. The motion of
  the solid does not count towards the temperature of the atoms.
- Between two runs on the same Frame you may change the loads, the held nodes
  and the velocities. A new mesh or displacement needs a new trajectory; Python
  starts one by itself.
- With a barostat the solid, held nodes included, follows the box affinely like
  the atoms. The springs, the elastic forces and the motion of the nodes enter
  the pressure; the loads do not. The change of the box strains the solid.
- Under MPI (from C++) every rank carries the whole solid and evaluates the
  ties of its own atoms. This suits a solid that is small next to the atoms.
  The Python launcher does not carry the coupling.

[`12_continuum_1d.cpp`](https://github.com/MolCrafts/Atomiverse/blob/dev/examples/cpp/12_continuum_1d.cpp)
follows an exact vibration through the junction of a chain and a bar;
[`13_continuum_3d.cpp`](https://github.com/MolCrafts/Atomiverse/blob/dev/examples/cpp/13_continuum_3d.cpp)
strikes a crystal that stands on a block.

### Constrain the mean motion of a group of atoms

To let atoms vibrate relative to a moving surface while keeping their
mass-weighted motion consistent with the mesh, use the same `ties` table
and register just the solid. The default `SolidCoupling.ExternalForces`
retains the spring and contact interfaces.

```python
from atomiverse.multiscale import ElasticSolid, SolidCoupling

solid = ElasticSolid(density=1.0, coupling=SolidCoupling.MassProjection)
solid.set_element(atv.finite_element.LinearTetrahedron())
solid.set_weak_form(atv.finite_element.Elasticity(2.5, 0.25))
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.01))
sim.set_observer(solid)
sim.run(frame, 0)  # project the initial state before measuring its energy
sim.run(frame, 100)
```

In C++, construct `cpu::ElasticSolid solid{1.0, cpu::SolidCoupling::MassProjection}`.
Use a fixed cell and a complete frame on each rank. Use ordinary velocity
Verlet with a single time step. Omit contact, springs, thermostats and
additional updates to the forces after projection.

Let $H$ interpolate the positions of the participating nodes to the tied
atoms, and let $A$ be the diagonal matrix of atom masses. Supply positions
that satisfy $H^T A [x-H(X+u)]=0$ in the nearest periodic image. Individual
gaps can be nonzero. The nearest-image condition must also hold after
each drift. Atoms can wrap across the box. If a relative image changes
and violates the mean constraint, the run stops before evaluating forces.
In long runs, accumulated roundoff can also exceed the position tolerance
and stop the run even when the relative image stays the same.
Restart from a valid state on a fresh frame. Choose the element and weak
form before the first run and keep them fixed while the projection is active.
Give each live driver its own projected solid. You can reuse an instance
after releasing the driver.

All participating nodes must move freely in all three
directions. A zero padding weight leaves a node out. Use small groups with
at least as many atoms as participating nodes and independent columns of
$H$. A mass-scaled constraint with a smallest-to-largest singular value
ratio of $10^{-5}$ or less, including a roundoff allowance, is rejected.

The initial velocity correction minimizes the sum of mass times squared
velocity change subject to the same equation for velocities. It can remove
kinetic energy. Each force evaluation then projects accelerations, including
the applied loads, and writes the node reactions to `fx`, `fy`, `fz`. Their
power cancels the power of the atom reactions. A change of load between
runs refreshes the forces before the next half step. Editing velocities
also requests a new velocity projection. To change the mesh, the ties or
the prescribed displacements, start a new trajectory on a fresh Frame.
Editing these fields on a live projected Frame raises an error and leaves
the simulation clock unchanged.

### Hold the atoms fixed and equilibrate the solid

Use `StaticContinuumTie` to find the displacement and the force on each
prescribed atom in one static solve. This bar of length 2 Å has axial
stiffness $EA=8$ eV/Å. A spring of stiffness 12 eV/Å² connects its tip to an
atom 0.25 Å beyond it.

```python
import atomiverse as atv
import molpy
import numpy as np

fem = atv.finite_element
frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(20.0)
atoms, nodes, elements = molpy.Block(), molpy.Block(), molpy.Block()
atoms["tag"] = np.array([17], dtype=np.int32)
for axis, x in zip("xyz", (2.25, 0.0, 0.0), strict=True):
    atoms[axis] = np.array([x])
    nodes[axis] = np.array([0.0, 2.0 if axis == "x" else 0.0])
nodes["ux"] = np.zeros(2)
nodes["ux_load"] = np.zeros(2)
nodes["ux_held"] = np.array([1, 0], dtype=np.int32)
elements["nodes"] = np.array([[0, 1]], dtype=np.uint64)
frame["atoms"], frame["nodes"], frame["elements"] = atoms, nodes, elements

segment = fem.LinearSegment()
atv.multiscale.add_ties(frame, segment, [17], [[2.0, 0.0, 0.0]])
problem = fem.StaticProblem()
problem.set_element(segment)
problem.set_weak_form(fem.AxialBar(8.0))
problem.set_linear_solver(fem.BandCholesky())
tie = atv.multiscale.StaticContinuumTie(problem, stiffness=12.0)
print(tie.calc_energy(frame))  # 0.09375 eV
print(tie.calc_forces(frame))  # [[-0.75  0.  0.]] eV/Å
print(frame["nodes"]["ux"])  # [0.  0.1875] Å
```

Each call solves afresh and writes all results. Use either call when you
need both energy and forces. The method copies the configured problem,
including its solver and residual tolerance. The linear tie solve requires
a problem without rigid-plane contact. Call `problem.set_contact(None)`
before constructing the tie to remove a plane. Use `AxialBar` along x or
`Elasticity` in three dimensions, with the usual supports and all atoms
on one rank. Supply one consistent unit system for mesh, loads and atoms.
No velocity, mass or time step is needed.

Let $N_t$ interpolate the reference nodes $X$ at attachment $t$.
Choose the nearest image of $d_t=x_{i(t)}-N_t X$ and keep it fixed.
With $g_t=d_t-N_t u$, the stored energy and potential are

$$
U=\tfrac12 u^T K u+\tfrac k2\sum_t |g_t|^2,
\qquad \Pi=U-f^T u .
$$

Stationarity adds $k N_t^T N_t$ to the stiffness and $k N_t^T d_t$ to
the load on each displacement axis. Held displacements move to the right
hand side. For a row of width $W$ with $m$ nonzero weights on free nodes,
assembly scans $O(W + mW)$ weights per axis, including padding, and
makes $m^2$ matrix updates. All rows share one sparse solve.
An image change at equilibrium
raises an error. Keep the reference points fixed between calls and move
the atoms to probe another configuration.

- `frame.meta["stored_energy"]` holds $U$ and `frame.meta["energy"]` holds
  $\Pi$, the return value of `calc_energy`.
- `calc_forces` returns the atom forces in row order, also in `atoms.fx`,
  `fy` and `fz`. Each tie contributes $-k g_t$ to its atom by tag and
  $N_t^T k g_t$ to the node forces $q$ in `nodes.fx`, `fy` and `fz`.
- `nodes.reaction_x`, `reaction_y` and `reaction_z` give the forces of the
  supports on the mesh, $K u-f-q$. Free rows vanish to solver accuracy.
  The transverse axes of a bar are rigid and their reactions equal $-q$.

### Use another solid solver

Leave out `ElasticSolid`. A component of your own sets `ux`, `uy`, `uz` in the
force phase, before the tie (`add_ref(motion, /*order=*/-1)`), and reads the
forces on the nodes from `fx`, `fy`, `fz`. No elements are needed. With a
barostat it must also move the nodes with the box, and on several ranks it must
set the same displacements on each.
[`continuum_coupling/`](https://github.com/MolCrafts/Atomiverse/tree/dev/examples/extensions/continuum_coupling)
does this for a solver in another process, over a small text protocol.

## Add a part

In C++, derive from `WeakForm` or `LinearSolver` and pass the object to its
setter; nothing else changes. A new element is only a table: its nodes, the
monomials that its shape functions span, quadrature points, faces and sides.
`Element` works out the shape functions. The
[API reference](../api/finite-elements.md) lists what each has to provide.

## Slide over a moving surface

Use `atv.multiscale.ContinuumContact(stiffness=k)` for frictionless point
contact. Give a closed, conforming mesh of positively oriented linear
tetrahedra and all three displacements. Faces shared by two elements are
internal. The mesh and atoms must be in the same periodic image. Use one
rank and a single Verlet timestep short enough to resolve the penalty.

At every force evaluation an interior atom at $x$ projects onto the closest
exterior point $q$ of the displaced mesh, including edges and vertices.
The read-only property `contact.stiffness` gives $k>0$ in energy per length
squared. The energy is $k|q-x|^2/2$ and the atom feels $F=k(q-x)$.
A face node with barycentric weight $w_a$ receives
$-w_a F$. Sliding changes the weights. An atom on or outside the surface
has zero contact energy and force. There is no radius or adhesion.
When several closest points exist, the gradient can jump. The first face
in lexicographic order of sorted node indices supplies the force.

The nodal `fx`, `fy`, `fz` include any tie reactions. With no external
loads or supports the combined momentum of the atoms and nodes is conserved.
The contact virial is $(x-q)\otimes F$. Omit `ElasticSolid` to hold the
mesh fixed and read the reactions after `run(frame, 0)`.

Here the atom starts 1/8 below the top of a square pyramid. The two
triangles meet directly above it, so it pushes on their common edge once.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
atoms, nodes, elements = molpy.Block(), molpy.Block(), molpy.Block()
vertices = np.array([[4, 4, 10], [8, 4, 10], [8, 8, 10], [4, 8, 10], [6, 6, 6]], dtype=float)
for d, axis in enumerate("xyz"):
    atoms[axis] = np.array([(6.0, 6.0, 9.875)[d]])
    atoms["v" + axis] = np.zeros(1)
    nodes[axis] = vertices[:, d].copy()
    nodes["u" + axis] = np.zeros(5)
    nodes["u" + axis + "_load"] = np.zeros(5)
    nodes["u" + axis + "_held"] = np.zeros(5, dtype=np.int32)
atoms["mass"] = np.ones(1)
atoms["type_id"] = np.zeros(1, dtype=np.uint64)
elements["nodes"] = np.array([[0, 2, 1, 4], [0, 3, 2, 4]], dtype=np.uint64)
frame["atoms"], frame["nodes"], frame["elements"] = atoms, nodes, elements
frame.box = molpy.Box.cube(20.0)
frame.meta["units_style"] = "lj"

solid = atv.multiscale.ElasticSolid(density=0.375)
solid.set_element(atv.finite_element.LinearTetrahedron())
solid.set_weak_form(atv.finite_element.Elasticity(2.0, 0.25))
contact = atv.multiscale.ContinuumContact(stiffness=8.0)
assert contact.stiffness == 8.0
sim = atv.md.MD(units="lj")
sim.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
sim.set_neighbor(atv.neighbor.NeighborList(2.5, 0.5))
sim.set_evaluator(atv.potentials.pair.LJCut(0.0, 1.0, 2.5))
sim.set_observer(solid)
sim.set_observer(contact)
sim.run(frame, 0)
print(contact.last_energy, frame["atoms"]["fz"][0])  # 0.0625 1.0
sim.run(frame, 100)
```
