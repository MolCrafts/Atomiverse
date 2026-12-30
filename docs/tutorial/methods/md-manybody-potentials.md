# Many-body classical potentials (EAM, Stillinger–Weber, Tersoff, AGNI)

Classical force styles whose energy does not decompose into independent pairs:
the analytic embedded-atom method (Sutton–Chen, a long-range Finnis–Sinclair
form), Stillinger–Weber and the Tersoff bond-order potential. AGNI predicts forces directly. Derivations and
exercises live in [Many-Body Potentials](../ch16-many-body-potentials.md);
backend availability is the [force-field roadmap](../../roadmap/force-fields.md).

EAM and Stillinger–Weber are mounted in a force slot and parameterized by
lookup constructors that throw on an untabulated `(element, name)` pair:

```cpp
cpu::Evaluate eval;
eval.set_units("metal");
eval.set_neighbor(cpu::NeighborList<>{cutoff, 0.3, 1, 0, true});
eval.on(evaluate::Phase::evaluate)
    .add(cpu::EAM{cpu::EAMPotential{molrs::Element::Cu, "sutton-chen"}, cutoff});
// or: .add(cpu::StillingerWeber{cpu::SWPotential{molrs::Element::Si, "stillinger-weber"}});
eval.build();
eval.run(frame);                       // writes kEnergy [eV]
```

Record of the comparison with the reference program: [`regressions/md/manybody-potentials/`](https://github.com/MolCrafts/Atomiverse/tree/b8e7e3a61c7e7d728ffbca18fa51aeee999a79e7/regressions/md/manybody-potentials). The
references of the two sections below are the fit targets of the published
parameterizations. The unit tests check the forces against finite differences
of the energies.

## Scope

- **EAM** is single-element analytic Sutton–Chen. Density contributions
  accumulate onto both endpoints of a half list; reverse communication sums
  ghost densities onto their owners, and forward communication returns the
  embedding derivative to ghosts before the force pass, so the coordinate halo
  needs one cutoff and no ghost-centred rows. The style runs under MPI.
- **Stillinger–Weber** needs every neighbour of a centre for the angular term,
  so it requests a full neighbour list and selects each two-body pair once by
  tag. The style runs under MPI.
- **EAM** and **Stillinger–Weber** use built-in parameter tables. The
  constructors do not read potential files.

## Evaluate a Stillinger–Weber cluster in Python

Stillinger–Weber requires metal units (Å and eV) and rejects other styles at build time. The silicon table treats every atom as Si.
For GaN, set `atomic_number` to 31 for Ga and 7 for N on every row.
The force-field index `type_id` does not select the species.

```python
import atomiverse as atv
import molpy
import numpy as np

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(12)
atoms = molpy.Block()
xyz = np.array([[4.0, 4.0, 4.0], [5.7, 4.4, 4.3], [3.5, 6.1, 4.7]])
for key, column in zip("xyz", xyz.T):
    atoms.insert(key, column.copy())
atoms.insert("tag", np.arange(3, dtype=np.int32))
atoms.insert("type_id", np.array([0, 1, 0], dtype=np.uint64))
atoms.insert("atomic_number", np.array([31, 7, 31], dtype=np.uint64))
frame["atoms"] = atoms

sw = atv.potentials.StillingerWeber("GaN")
driver = atv.Evaluate(device="cpu", units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(sw.neighbor_cutoff, 0.3))
driver.set_evaluator(sw)
driver.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"], frame.meta["stress"])
```

Use `atv.potentials.StillingerWeber("Si")` for silicon. `atv.md.MD` on the CPU
takes the same object with `set_evaluator`; both drivers need metal units. Its equilibrium cosine is
−0.333333333333, as distributed in LAMMPS `Si.sw`. Both tables include angles by
default. Pass `threebody=False` for the pair term alone. The neighbour
cutoff must cover `sw.neighbor_cutoff` before adding the skin. Forces
are in eV/Å. The six stress entries are extensive virials in eV, ordered
xx, yy, zz, xy, xz, yz. Reusing the frame preserves the input row order.

## Evaluate original Tersoff parameters

Pass the contents of an original LAMMPS `tersoff` file and map each
`atomic_number` to its file label. The example uses illustrative parameters
to show the format. For a material calculation use a fitted table, for
example `atv.potentials.Tersoff(Path("SiC.tersoff").read_text(), {14: "Si", 6: "C"})`
with `Path` from `pathlib`. Each ordered triple of selected labels must
appear once. Comments start with `#` and records can span lines.
The constructor assumes metal units (eV and Å) for untagged files and
rejects any `UNITS:` declaration other than `UNITS: metal`. Convert the
energy coefficients A and B to eV before using a real-units file and
update its header accordingly.

```python
import atomiverse as atv
import molpy
import numpy as np

text = """# i j k m gamma lambda3 c d h n beta lambda2 B R D lambda1 A
Si Si Si 3 1 0.6 2 1 -0.4 1
         1 1 5 3 0.25 2 30
"""
term = atv.potentials.Tersoff(text, {14: "Si"}, shift=0.0)
frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(12)
atoms = molpy.Block()
xyz = np.array([[4.0, 4.0, 4.0], [6.0, 4.0, 4.0], [4.3, 6.1, 4.5]])
for key, column in zip("xyz", xyz.T):
    atoms.insert(key, column.copy())
atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
atoms.insert("atomic_number", np.full(3, 14, dtype=np.uint64))
frame["atoms"] = atoms
driver = atv.Evaluate(device="cpu", units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
driver.set_evaluator(term)
driver.run(frame)
print(frame.meta["energy"], frame["atoms"]["fx"], frame.meta["stress"])
```

For a local MD run, add velocities and masses to the same frame. Zero
steps evaluates the initial forces and virial without moving the atoms.
The MPI launcher cannot transport this evaluator.

```python
for key in ("vx", "vy", "vz"):
    frame["atoms"].insert(key, np.zeros(3))
frame["atoms"].insert("mass", np.full(3, 28.085))
md = atv.md.MD(device="cpu", units="metal")
md.set_integrator(atv.md.integrator.VelocityVerlet(0.001))
md.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
md.set_evaluator(term)
md.run(frame, 0)
print(frame.meta["energy"], frame["atoms"]["fx"], frame.meta["stress"])
```

The optional shift adds a distance in Å to the radial arguments. Both
physical and shifted distances must stay positive. The cutoff accounts
for the shift and the largest environment radius. Add the skin separately.
Use metal units only. Energy is in eV, forces in eV/Å and the extensive
virial in eV follows xx, yy, zz, xy, xz, yz. The original form accepts
m = 1 or 3 with positive d and D and positive n for radial records.
Modified and ZBL variants require different equations.

## Evaluate modified Tersoff parameters

Use `atv.potentials.TersoffModified` for the bond order of Kumagai,
Izumi, Hara and Sakai (Comput. Mater. Sci. **39**, 457, 2007).
This silicon example includes a bond across a periodic boundary.

```python
import atomiverse as atv
import molpy
import numpy as np

text = """Si Si Si 1 2.3890327 -.365 1 1 1.345797 121.00047 3.0 .3
          3.2300135 3281.5905 .93810551 .20173476 730418.72 1000000 1 26"""
term = atv.potentials.TersoffModified(text, {14: "Si"}, shift=0.0)

frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(12)
atoms = molpy.Block()
xyz = np.array([[0.35, 4.2, 4.5], [10.04, 4.44, 4.21], [1.03, 7.03, 4.92]])
for key, column in zip("xyz", xyz.T, strict=True):
    atoms.insert(key, column.copy())
atoms.insert("tag", np.arange(1, 4, dtype=np.int32))
atoms.insert("type_id", np.zeros(3, dtype=np.uint64))
atoms.insert("atomic_number", np.full(3, 14, dtype=np.uint64))
frame["atoms"] = atoms

driver = atv.Evaluate(units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
driver.set_evaluator(term)
driver.run(frame)
print(frame.meta["energy"])  # -4.648541897 eV
```

Supply the text of a `tersoff/mod` table in metal units. Each ordered
triple of selected labels occurs once, with fields in this order.

```text
i j k m alpha h eta beta_ters lambda2 B R D lambda1 A n c1 c2 c3 c4 c5
```

The file may call the first exponent $m$ “beta”. It must be 1 or 3.
The independent exponents $\eta$ and $n=1/(2\delta)$ must be positive
on bond records $(i,j,j)$. Use $c_3>0$ and $R\ge D>0$ throughout.
Comments start with `#` and records can span lines.

For `tersoff/mod/c` (MODC), append a signed constant $c_0$ in eV to
every record. The 17-coefficient form sets $c_0=0$. Use one width
throughout the table. The reader infers the width from the entire
token stream before matching element labels. It rejects even a uniform
table if the tokens fit both the 17- and 18-coefficient formats.
Use nonnumeric labels such as `Si` and `C` to avoid this ambiguity.

To apply an illustrative offset to the silicon example,
replace the line that constructs `term` with

```python
term = atv.potentials.TersoffModified(text + " -0.35", {14: "Si"})
```

Each pair contributes the repulsion $(A e^{-\lambda_1 r_j}+c_0)f(r_j)$ once.
The offset changes the force on $j$ by $-c_0 f'(r_j)\hat{r}_{ij}$,
where the unit vector points from $i$ to $j$. Inside the plateau it
changes only the energy. It applies to every mapped species and leaves
the bond order and neighbour range unchanged.

For unlike species, the atom tags determine which record supplies it,
$(i,j,j)$ or $(j,i,i)$. Give both records the same repulsive function,
usually by matching $A$, $\lambda_1$, $c_0$, $R$ and $D$. Otherwise, renumbering
the atoms can change the repulsion.

The attraction and environment terms are directional. Each directed bond
contributes half the attraction $-b_{ij} B e^{-\lambda_2 r_j} f(r_j)$
using its own $(i,j,j)$ record. With $t=(\cos\theta_{ijk}-h)^2$, each
other neighbour adds

$$
f(r_k)\left[c_1+\frac{c_2t(1+c_4 e^{-c_5t})}{c_3+t}\right]
\exp\left([\alpha(r_j-r_k)]^m\right)
$$

to $\zeta_{ij}$ using the $(i,j,k)$ record. The bond order is
$b_{ij}=[1+(\beta_{\rm ters}\zeta_{ij})^\eta]^{-1/(2n)}$.
The switch $f$ is one up to $R-D$ and zero from $R+D$. In between,
$f=(1-s)^2(2+s)/4$ with $s=\sin[\pi(r-R)/(2D)]$.

The optional `shift` in Å adds to each distance in the radial functions.
Both physical and shifted lengths must be positive. Angles and virial
arms use the physical displacements. The neighbour cutoff is the largest
$R+D$ minus the shift, before adding the skin. The local MD setup above
also accepts this term. Use metal units for both drivers. Forces are in
eV/Å and `frame.meta["stress"]` holds the extensive virial in eV in
xx, yy, zz, xy, xz, yz order.

## Predict elemental AGNI forces

Use `atv.potentials.AGNI(text, mapping)` with one fitted element and metal
units. Each atom needs the mapped `atomic_number`. Register a neighbour list
that covers `term.neighbor_cutoff` before skin. This illustrative two-row
table gives opposite forces along the shortest periodic separation.

```python
import atomiverse as atv
import molpy
import numpy as np

text = """# UNITS: metal
n_elements 1
element Al
interaction Al
generation 1
eta 0.125 0.6
Rc 5
n_train 2
sigma 1
b 0
endVar
0 0.5 0 0 1
1 -0.5 0 0 -1
"""
term = atv.potentials.AGNI(text, {13: "Al"})
frame = molpy.Frame()
frame.meta["units_style"] = "metal"
frame.box = molpy.Box.cube(20)
atoms = molpy.Block()
for key, values in zip("xyz", ([0.5, 18.0], [4.0, 4.0], [5.0, 5.0])):
    atoms.insert(key, np.array(values))
atoms.insert("tag", np.array([1, 2], dtype=np.int32))
atoms.insert("type_id", np.zeros(2, dtype=np.uint64))
atoms.insert("atomic_number", np.full(2, 13, dtype=np.uint64))
frame["atoms"] = atoms
driver = atv.Evaluate(units="metal")
driver.set_neighbor(atv.neighbor.NeighborList(term.neighbor_cutoff, 0.3))
driver.set_evaluator(term).run(frame)
print(frame["atoms"]["fx"])  # approximately [0.19721, -0.19721] eV/Å
```

For production, pass the contents of a fitted AGNI file. Each row after
`endVar` contains an optional numeric index, one feature per `eta`, a
training target and a weight. Prediction ignores the target and the
training metadata `Rs`, `neighbors` and `lambda`. Untagged files use metal
units. A declared `UNITS:` must specify `metal`.

For displacement $d=x_i-x_j$ to a listed image and $0<r=|d|<R_c$,
accumulate $V_{uk}=\sum_j (d_u/r)[1+\cos(\pi r/R_c)]\phi_k(r)/2$.
Generation 1 uses $\phi_k=\exp(-\eta_k r^2)$ with the stored inverse
squared lengths. Generation 2 uses radial centres in Å and a positive
`gwidth` $g$ in Å, with
$\phi_k=\exp[-(r-\eta_k)^2/(2g^2)]/(\eta_k^2 g\sqrt{2\pi})$.
Each Cartesian component adds
$F_{iu}=b+\sum_t\alpha_t\exp[-\lVert V_u-U_t\rVert^2/(2\sigma^2)]$.
With $D$ features, $M$ neighbours and $T$ rows the fingerprint and fit cost
$O((M+T)D)$ per centre, plus ordering the neighbours in bounded tiles.
The three components share the training data and sum in file order.
Large opposite weights can amplify roundoff in the input and sums.

Local MD accepts the same term with `md.set_evaluator(term)` and a covering
neighbour list. Supply masses, velocities and an integrator as usual.
The MD memory summary counts the fitted model, including padded training
rows, and the per-thread fingerprint buffers under **Pair**.
The fit adds forces only. It supplies no energy or virial, and even a
centre without neighbours can receive a force. Net force, torque and
energy conservation are not guaranteed. Avoid using the reported energy
or stress of other terms as a total for this model.

See [Botu and Ramprasad (2015)](https://doi.org/10.1103/PhysRevB.92.094306)
and [Tran et al. (2019)](https://doi.org/10.1021/acs.jpcc.9b04207).

## eam_cu — EAM copper: lattice constant and cohesive energy {#eam_cu}

Sutton–Chen copper (\(n=9\), \(m=6\), \(\varepsilon = 1.2382\times10^{-2}\) eV,
\(c = 39.432\), \(a = 3.61\) Å; Sutton & Chen, *Philos. Mag. Lett.* **61**, 139
(1990), DOI 10.1080/09500839008206493). A lattice scan of 864-atom fcc Cu at a
10 Å cutoff, with parabolic refinement of the minimum, must reproduce the two
fit targets within 2 %: \(a_0 = 3.61\) Å (measured 3.6121 Å) and
\(E_{\mathrm{coh}} = 3.54\) eV/atom (measured 3.4828 eV). The cohesive energy
is low by construction: the power-law form has no intrinsic range, so a finite
cutoff truncates density and binding. The linked record gives the cutoff
convergence.

## sw_si — Stillinger–Weber silicon {#sw_si}

Stillinger & Weber, *Phys. Rev. B* **31**, 5262 (1985), DOI
10.1103/PhysRevB.31.5262; both terms vanish identically at
\(a\sigma = 3.7712\) Å, so there is no truncation tail. A 216-atom
diamond-cubic lattice scan must reproduce \(a_0 = 5.431\) Å (measured 5.4312 Å)
and \(E_{\mathrm{coh}} = 4.3363\) eV/atom (measured 4.3364 eV) within 1 %, and
fcc silicon at the same number density must lie higher in energy
(−3.4520 vs −4.3364 eV/atom) — the check that only an angular three-body term
can pass.
