# LINCS distance projections

## External reference

Run from the repository root with OpenMM 8.6.1 and NumPy.

```sh
python -B tools/openmm_oracle/pin_lincs.py --input tools/openmm_oracle/inputs/lincs.json --platform Reference > lincs.jsonl
```

Each row uses tags 1 through 4 in array order. The image case translates the
chain by 11.4 nm along x. Only the Atomiverse client wraps x into the box
of side 16 and sets the corresponding image flag. All bonds are shorter
than half the box. The angle case constrains the separation of tags 1 and 3
through centre 2 in addition to the three chain bonds.

OpenMM Reference uses CCMA for these connected four-site groups. In
`platforms/reference/src/SimTKReference`, see `ReferenceConstraints.cpp`
for dispatch, `ReferenceCCMAAlgorithm.cpp` for `applyConstraints` and
`ReferenceVerletDynamics.cpp` for `update`. The force-free Verlet step
keeps the old bond directions during projection and reconstructs the
intermediate velocity from the displacement. Calling
`Context.applyVelocityConstraints` at the new positions gives the
tangent velocity after the final kick. The pin script checks distance
and velocity residuals at 1e-13. The independent LINCS algorithm follows
Hess et al., J. Comput. Chem. **18**, 1463–1472 (1997).

## Public driver replay

Compile `client.cpp` as C++20 linked to `atomiverse` for CPU. Compile the
same file as CUDA C++20 for the single-GPU driver. Compare the two outputs
component by component at the tolerances below.

For unit bond directions B,
endpoint signs c and S = (1/mᵢ + 1/mⱼ)⁻¹ᐟ², the off-diagonal entry
Aₖₘ sums −Sₖ Sₘ cₖ cₘ (Bₖ · Bₘ)/m over shared endpoints of mass m.
With the diagonal normalized to one, the truncated inverse of I − A
is the sum of Aⁿ from zero through the requested order. Each sweep costs
O(order × (constraints + CSR entries)). For clusters of at most 32 constraints, one GPU thread owns a cluster and follows CPU
order. Position impulses accumulate along the old unit directions, so
the multiplier for the unnormalized reference vector is −Σμ/|r| before
the Verlet virial scale. Velocity projection uses the new directions.

If any cluster exceeds 32 constraints, a cooperative grid projects the
whole table. Each edge computes its coefficient in parallel. Sparse rows
of more than 32 entries use a CUB block sum per power. Each
atom gathers signed contributions from its incident constraints to apply
−M⁻¹Bᵀμ once. At high-degree endpoints CUB reduces tiles of up to 256
contributions, then atomic additions combine the tile sums. Grid barriers
separate powers and updates. A cluster needs another correction exactly
when a tile maximum exceeds tolerance. The MD graph embeds a WHILE node
controlled by the union of these device flags. Eager launches use the same
sweeps inside the resident grid. At step zero the same solve projects
accelerations using r·Δa + |Δv|²/ftm2v = 0, the second derivative of the
distance constraint in run units. The extra incidence storage is linear
in constrained atoms and constraints.

With LJ units choose
one length unit = 1 nm, one time unit = 1 ps and one mass unit = 1 Da.
Thus the numerical energy unit is 1 kJ/mol and the force unit is
1 kJ/mol/nm. Use zero LJ well depth. Compare potential energy and physical
forces separately from the constraint virial. For example, pipe this
conversion of the first pin into the client.

```sh
python - <<'PY' | ./lincs_client
import json
with open("lincs.jsonl") as pins:
    c = json.loads(next(pins))
print(len(c["mass"]), len(c["constraints"]), c["dt"], 4, 1)
for m, x, v in zip(c["mass"], c["x"], c["v"]):
    print(m, *x, *v)
for i, j, center, d in c["constraints"]:
    print(i, j, center, d)
PY
```

The last two header fields are expansion order and step count. A zero
centre denotes a bond. The first output row is potential energy followed
by xx, yy, zz, xy, xz, yz of the configurational virial. Each remaining
row gives unwrapped position, projected velocity and force for one tag.

For orders 1, 4 and 8 use FP64, 500 maximum corrections and tolerance
1e-12. Check each component against the pins or formulas to 1e-9 relative,
1e-9 absolute for exact zeros, including conservation of total momentum.
For every edge check both |r·r − d²|/d² and |r·Δv|/d² at most 1e-12
with r and Δv the final endpoint differences.

## Analytic virial and rotating square

Let X, V and Y denote the printed initial positions, initial velocities
and constrained positions. A Verlet half kick produces a position change
of F Δt²/(2m). The constraint force at each old endpoint is therefore
2m(Y − X − V Δt)/Δt². Summing its moment gives

    W = 2 Σᵢ mᵢ Xᵢ ⊗ (Yᵢ − Xᵢ − Vᵢ Δt) / Δt².

Each bond contributes equal and opposite impulses along its old
direction. This makes W symmetric and independent of a common translation.
Use unwrapped X and Y throughout. The tangent projection leaves W unchanged.

For the square use mass 2, Δt = 0.25, centre C = (6,6,6), unit normal
n = (1,2,2)/3 and offsets u in cyclic order e, f, −e, −f with
e = (2,−2,1)/3 and f = (2,1,−2)/3. Constrain all four sides to √2.
Set X = C + u, a = ω Δt = 0.6 and V = ω n × u. The tangential drift
has length a. Symmetry makes the correction radial, so preservation
of radius requires b = √(1 − a²) = 0.8. Thus Y = C + b u + a n × u.
Projecting the displacement velocity along the new tangent gives
ω n × (Y − C). With Q = Σᵢ mᵢ uᵢ ⊗ uᵢ, the step virial is
2(b − 1) Q / Δt². At step zero centripetal acceleration −ω²u instead
gives W = −ω² Q, with X and V unchanged.

## Raw Reference output

```jsonl
{"name": "chain", "version": "8.6.1", "platform": "Reference", "units": "nm ps Da kJ/mol", "dt": 0.25, "tolerance": 1e-13, "mass": [2, 3, 4, 5], "constraints": [[1, 2, 0, 1.0630145812734648], [2, 3, 0, 1.3601470508735447], [3, 4, 0, 1.2529964086141672]], "x": [[4.0, 5.0, 6.0], [5.0, 5.2, 6.3], [5.5, 6.4, 6.7], [4.3, 6.1, 6.5]], "v": [[0.6, 0.5, -0.7], [-0.8, 0.7, 0.4], [0.4, -0.9, 0.6], [-0.7, -0.6, -0.8]], "positions": [[3.9558273103282597, 5.086165462065653, 5.766748193098478], [4.8329030735163325, 5.169180764920643, 6.361598228922484], [5.422348250860962, 6.286266498067279, 6.866250433619288], [4.325048631070128, 6.000012157767532, 6.333341438511688]], "intermediate": [[-0.17669075868696105, 0.3446618482626107, -0.9330072276060868], [-0.6683877059346699, -0.12327694031742809, 0.24639291568993826], [-0.3106069965561531, -0.4549340077308841, 0.6650017344771513], [0.10019452428051423, -0.3999513689298695, -0.6666342459532473]], "velocities": [[-0.06557357968829493, 0.3551790996268904, -0.8576453709886379], [-0.7378432362998856, -0.12152795189907889, 0.2001092974206762], [-0.4056563515977657, -0.4853956281584444, 0.6175560672497631], [0.1734604549334677, -0.3808383661845428, -0.631052283856759]], "potential": 0.0, "forces": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
{"name": "image", "version": "8.6.1", "platform": "Reference", "units": "nm ps Da kJ/mol", "dt": 0.25, "tolerance": 1e-13, "mass": [2, 3, 4, 5], "constraints": [[1, 2, 0, 1.0630145812734633], [2, 3, 0, 1.3601470508735447], [3, 4, 0, 1.2529964086141663]], "x": [[15.4, 5.0, 6.0], [16.4, 5.2, 6.3], [16.9, 6.4, 6.7], [15.7, 6.1, 6.5]], "v": [[0.6, 0.5, -0.7], [-0.8, 0.7, 0.4], [0.4, -0.9, 0.6], [-0.7, -0.6, -0.8]], "positions": [[15.355827310328257, 5.086165462065651, 5.766748193098476], [16.232903073516326, 5.169180764920644, 6.3615982289224835], [16.82234825086096, 6.286266498067277, 6.866250433619288], [15.725048631070127, 6.000012157767532, 6.333341438511687]], "intermediate": [[-0.17669075868697348, 0.3446618482626036, -0.9330072276060974], [-0.6683877059346912, -0.12327694031742453, 0.2463929156899347], [-0.3106069965561602, -0.45493400773089476, 0.6650017344771513], [0.10019452428051068, -0.3999513689298695, -0.6666342459532508]], "velocities": [[-0.06557357968830782, 0.3551790996268836, -0.8576453709886483], [-0.7378432362999074, -0.12152795189907595, 0.20010929742067218], [-0.40565635159777186, -0.4853956281584544, 0.6175560672497635], [0.17346045493346327, -0.3808383661845433, -0.6310522838567627]], "potential": 0.0, "forces": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
{"name": "ring", "version": "8.6.1", "platform": "Reference", "units": "nm ps Da kJ/mol", "dt": 0.25, "tolerance": 1e-13, "mass": [2, 3, 4, 5], "constraints": [[1, 2, 0, 1.0630145812734648], [2, 3, 0, 1.3601470508735447], [3, 4, 0, 1.2529964086141672], [4, 1, 0, 1.244989959798873]], "x": [[4.0, 5.0, 6.0], [5.0, 5.2, 6.3], [5.5, 6.4, 6.7], [4.3, 6.1, 6.5]], "v": [[0.6, 0.5, -0.7], [-0.8, 0.7, 0.4], [0.4, -0.9, 0.6], [-0.7, -0.6, -0.8]], "positions": [[3.96950602387759, 5.004920324110375, 5.737743959977983], [4.814081910404518, 5.179602459247072, 6.35917595429548], [5.434774577523451, 6.278975440094297, 6.865258617471817], [4.320928782187489, 6.032090042732171, 6.347189949454062]], "intermediate": [[-0.12197590448963957, 0.01968129644150096, -1.0490241600880665], [-0.7436723583819287, -0.08159016301171107, 0.23670381718192246], [-0.2609016899061949, -0.4840982396228135, 0.6610344698872659], [0.08371512874995801, -0.2716398290713151, -0.6112402021837511]], "velocities": [[0.008685379609511422, 0.024417611419160132, -0.9610778496543555], [-0.8160983292162304, -0.06504421656707078, 0.18501668959227355], [-0.3485461186067047, -0.5269449656898694, 0.6149760433319571], [0.1450217405712861, -0.24918454207551877, -0.5785597085591982]], "potential": 0.0, "forces": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
{"name": "angle", "version": "8.6.1", "platform": "Reference", "units": "nm ps Da kJ/mol", "dt": 0.25, "tolerance": 1e-13, "mass": [2, 3, 4, 5], "constraints": [[1, 2, 0, 1.0630145812734648], [2, 3, 0, 1.3601470508735447], [3, 4, 0, 1.2529964086141672], [1, 3, 2, 2.1679483388678804]], "x": [[4.0, 5.0, 6.0], [5.0, 5.2, 6.3], [5.5, 6.4, 6.7], [4.3, 6.1, 6.5]], "v": [[0.6, 0.5, -0.7], [-0.8, 0.7, 0.4], [0.4, -0.9, 0.6], [-0.7, -0.6, -0.8]], "positions": [[3.960169491689412, 5.108358153175202, 5.772897269060757], [4.843631380521512, 5.158648724721461, 6.361935425205806], [5.418270262066575, 6.284604015696912, 6.8639462204490025], [4.320137165358067, 5.9987842913395175, 6.33252286089301]], "intermediate": [[-0.1593220332423524, 0.433432612700809, -0.9084109237569713], [-0.6254744779139507, -0.16540510111415685, 0.247741700823223], [-0.326918951733699, -0.46158393721235313, 0.6557848817960092], [0.08054866143226747, -0.4048628346419285, -0.6699085564279592]], "velocities": [[-0.05301195326912413, 0.4117880987122395, -0.8405415043536306], [-0.710359634967804, -0.1500431789352176, 0.19334133363422035], [-0.41582013866685574, -0.4881573470219171, 0.6145426141429757], [0.1600766732218134, -0.38416345450621325, -0.6314222897534674]], "potential": 0.0, "forces": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]}
```
